"""Shared helpers for the LPIS mapping experiments (Tasks 1 and 2).

LLM and embedding calls go to any OpenAI-compatible endpoint, configured
through environment variables or a dotenv file passed with --env-file:

    LLM_BASE_URL       e.g. https://generativelanguage.googleapis.com/v1beta/openai
                       (Gemini) or the base URL of a vLLM / other server
    LLM_API_KEY        API key for that endpoint
    LLM_MODEL          model name, e.g. gemini-3.5-flash-lite or gpt-oss-120b
    LLM_MAX_TOKENS     output budget per call (default 8192; reasoning models
                       need a large budget)
    EMBEDDING_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_MODEL
                       only for Task 2 "retrieve" when candidates_k15.json has
                       to be rebuilt; default to the LLM_* values

The results in results/ were produced with the same prompts, models and
temperature 0 through an earlier internal client; this module reproduces
those calls without it.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"


# ── Provider setup ────────────────────────────────────────────────────────────

def load_env_file(path: str | None) -> None:
    """Load a dotenv file into os.environ, overriding existing values."""
    if not path:
        return
    try:
        from dotenv import dotenv_values
    except ImportError:  # minimal fallback parser
        values = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    else:
        values = dotenv_values(path)
    if not values:
        raise SystemExit(f"Env file {path} is empty or unreadable.")
    for key, value in values.items():
        if value is not None:
            os.environ[key] = value


def model_name() -> str:
    """Name of the model the configured endpoint will call."""
    name = os.getenv("LLM_MODEL")
    if not name:
        raise SystemExit("Set LLM_MODEL (and LLM_BASE_URL, LLM_API_KEY), e.g. with --env-file.")
    return name


def _post(base_url: str, api_key: str, path: str, payload: dict, retries: int = 5) -> dict:
    import requests

    url = base_url.rstrip("/") + path
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=300)
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(min(60, 5 * 2 ** attempt))  # rate limit or overload: back off
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


def _chat(prompt: str, temperature: float, max_tokens: int) -> str:
    data = _post(
        os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], "/chat/completions",
        {"model": model_name(), "temperature": temperature, "max_tokens": max_tokens,
         "messages": [{"role": "user", "content": prompt}]},
    )
    return (data["choices"][0]["message"].get("content") or "")


def call_llm(prompt: str, *, temperature: float = 0.0) -> str:
    """One completion; an empty answer is retried once with twice the budget."""
    budget = int(os.getenv("LLM_MAX_TOKENS", "8192"))
    text = _chat(prompt, temperature, budget)
    if not text.strip():
        text = _chat(prompt, temperature, 2 * budget)
    if not text.strip():
        raise RuntimeError(f"empty completion from {model_name()}")
    return text


EMBED_BATCH = 100


def embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL") or model_name()


def embed(texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"):
    """Embeddings (numpy array, one row per text). task_type is ignored."""
    import numpy as np

    base = os.getenv("EMBEDDING_BASE_URL") or os.environ["LLM_BASE_URL"]
    key = os.getenv("EMBEDDING_API_KEY") or os.environ["LLM_API_KEY"]
    rows = []
    for i in range(0, len(texts), EMBED_BATCH):
        data = _post(base, key, "/embeddings",
                     {"model": embedding_model_name(), "input": texts[i:i + EMBED_BATCH]})
        rows.extend(item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"]))
    return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 0), dtype=np.float32)


# ── JSON and file helpers ─────────────────────────────────────────────────────

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Return the first JSON object or array found in an LLM reply."""
    if text is None:
        raise ValueError("empty reply")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for chunk in candidates:
        for start, ch in enumerate(chunk):
            if ch not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(chunk[start:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in reply: {text[:200]!r}")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "unknown"


# ── Geometry (pure Python, no shapely/pyproj needed) ──────────────────────────

_EARTH_RADIUS_M = 6378137.0


def _ring_area_m2(ring: list[list[float]]) -> float:
    """Signed area of a lon/lat ring on a sphere (Chamberlain & Duquette)."""
    if len(ring) < 3:
        return 0.0
    total = 0.0
    for i in range(len(ring)):
        lon1, lat1 = ring[i][0], ring[i][1]
        lon2, lat2 = ring[(i + 1) % len(ring)][0], ring[(i + 1) % len(ring)][1]
        total += math.radians(lon2 - lon1) * (
            2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2))
        )
    return total * _EARTH_RADIUS_M ** 2 / 2.0


def _polygon_area_m2(rings: list) -> float:
    if not rings:
        return 0.0
    outer = abs(_ring_area_m2(rings[0]))
    holes = sum(abs(_ring_area_m2(r)) for r in rings[1:])
    return max(0.0, outer - holes)


def _swap(coords: Any) -> Any:
    if coords and isinstance(coords[0], (int, float)):
        return [coords[1], coords[0], *coords[2:]]
    return [_swap(c) for c in coords]


def geometry_area_ha(geometry: dict | None, bbox: tuple | None = None) -> float | None:
    """Area in hectares of a GeoJSON (Multi)Polygon in WGS-84.

    Some WFS servers return lat/lon instead of lon/lat for EPSG:4326. When a
    query bbox (south, west, north, east) is given, the axis order is detected
    by checking which interpretation falls inside it.
    """
    if not geometry or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        return None
    coords = geometry.get("coordinates") or []
    if bbox:
        first = _first_point(coords)
        if first is not None:
            south, west, north, east = bbox
            x, y = first[0], first[1]
            inside_lonlat = west - 1 <= x <= east + 1 and south - 1 <= y <= north + 1
            inside_latlon = south - 1 <= x <= north + 1 and west - 1 <= y <= east + 1
            if inside_latlon and not inside_lonlat:
                coords = _swap(coords)
    if geometry["type"] == "Polygon":
        area = _polygon_area_m2(coords)
    else:
        area = sum(_polygon_area_m2(poly) for poly in coords)
    return area / 10_000.0


def _first_point(coords: Any) -> list | None:
    while isinstance(coords, list) and coords and isinstance(coords[0], list):
        coords = coords[0]
    if isinstance(coords, list) and len(coords) >= 2 and isinstance(coords[0], (int, float)):
        return coords
    return None


def median(values: Iterable[float]) -> float | None:
    vals = sorted(v for v in values if v is not None and not math.isnan(v))
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
