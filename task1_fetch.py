"""Task 1, step 1: download schema descriptions and sample features.

For every source in task1_sources.py this saves data/task1/inputs/<key>.json
with:
  - schema_text: DescribeFeatureType (WFS) or collection metadata and
    queryables (OGC API Features), truncated;
  - features: up to --count GeoJSON features from the test bounding box.

The models only ever see this cached file, so every method and every model is
evaluated on exactly the same input.

Usage:
    python task1_fetch.py
    python task1_fetch.py --sources nl,fr --count 30
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

from common import DATA_DIR, write_json
from task1_sources import get_sources
from xml.sax.saxutils import escape

HEADERS = {"User-Agent": "lpis-llm-mapping/1.0 (research)"}
SCHEMA_MAX_CHARS = 20_000
TIMEOUT_S = 60


def _get(url: str, params: dict | None = None):
    import requests

    resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT_S)
    resp.raise_for_status()
    return resp


def fetch_wfs(src: dict, count: int) -> dict:
    south, west, north, east = src["bbox"]
    schema = _get(src["url"], {
        "service": "WFS", "version": "2.0.0", "request": "DescribeFeatureType",
        "typeNames": src["layer"], "typeName": src["layer"],
    }).text
    base = {
        "service": "WFS", "version": "2.0.0", "request": "GetFeature",
        "typeNames": src["layer"], "typeName": src["layer"],
        "outputFormat": "application/json", "count": count, "srsName": "EPSG:4326",
    }
    features: list = []
    errors: list[str] = []
    # Same axis-order fallback as the production adapter.
    for bbox in (f"{west},{south},{east},{north},EPSG:4326",
                 f"{south},{west},{north},{east},urn:ogc:def:crs:EPSG::4326"):
        try:
            params = {**base, "bbox": bbox}
            year_filter = src.get("year_filter")

            if year_filter:
                x1, y1, x2, y2, crs = bbox.split(",", 4)
                field = escape(str(year_filter["field"]))
                year = escape(str(year_filter["value"]))

                # Put both conditions inside FILTER instead of sending
                # a separate BBOX parameter together with FILTER.
                params.pop("bbox")
                params["filter"] = (
                    '<fes:Filter xmlns:fes="http://www.opengis.net/fes/2.0" '
                    'xmlns:gml="http://www.opengis.net/gml/3.2">'
                    '<fes:And>'
                    '<fes:PropertyIsEqualTo>'
                    f'<fes:ValueReference>{field}</fes:ValueReference>'
                    f'<fes:Literal>{year}</fes:Literal>'
                    '</fes:PropertyIsEqualTo>'
                    '<fes:BBOX>'
                    '<fes:ValueReference>geom</fes:ValueReference>'
                    f'<gml:Envelope srsName="{crs}">'
                    f'<gml:lowerCorner>{x1} {y1}</gml:lowerCorner>'
                    f'<gml:upperCorner>{x2} {y2}</gml:upperCorner>'
                    '</gml:Envelope>'
                    '</fes:BBOX>'
                    '</fes:And>'
                    '</fes:Filter>'
                )

            data = _get(src["url"], params).json()
            features = data.get("features") or []
            if features:
                break
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            errors.append(str(exc))
    return {"schema_text": schema[:SCHEMA_MAX_CHARS], "features": features, "errors": errors}


def fetch_ogcapi(src: dict, count: int) -> dict:
    south, west, north, east = src["bbox"]
    base = f"{src['url'].rstrip('/')}/{src['layer']}"
    parts = []
    for suffix in ("", "/queryables"):
        try:
            parts.append(f"## {base}{suffix}\n{_get(base + suffix, {'f': 'json'}).text}")
        except Exception as exc:  # noqa: BLE001 - queryables is optional
            parts.append(f"## {base}{suffix}\n(unavailable: {exc})")
    data = _get(f"{base}/items", {
        "bbox": f"{west},{south},{east},{north}", "limit": count, "f": "json",
    }).json()
    return {
        "schema_text": "\n\n".join(parts)[:SCHEMA_MAX_CHARS],
        "features": (data.get("features") or [])[:count],
        "errors": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", default="all", help="comma-separated keys, or 'all'")
    parser.add_argument("--include-held-out", action="store_true",
                        help="also fetch held-out sources whose layer is set")
    parser.add_argument("--count", type=int, default=20, help="features per source")
    args = parser.parse_args()

    failed = []
    for src in get_sources(args.sources, include_held_out=args.include_held_out):
        if src["layer"] == "TODO":
            print(f"[skip] {src['key']}: layer not chosen yet (edit task1_sources.py)")
            continue
        try:
            count = src.get("count", args.count)
            fetched = (fetch_wfs if src["protocol"] == "wfs" else fetch_ogcapi)(src, count)
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {src['key']}: {exc}")
            failed.append(src["key"])
            continue
        record = {
            **{k: v for k, v in src.items()},
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            **fetched,
        }
        write_json(DATA_DIR / "task1" / "inputs" / f"{src['key']}.json", record)
        print(f"[ok]   {src['key']}: {len(fetched['features'])} features, "
              f"{len(fetched['schema_text'])} schema chars")
        if not fetched["features"]:
            failed.append(src["key"])
    if failed:
        print("Sources without features:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
