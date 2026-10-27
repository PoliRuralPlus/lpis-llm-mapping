"""Task 2, step 1: build the crop-label test set from EuroCrops.

Reads the EuroCrops country mapping tables (national code and label ->
curated HCAT3 class) and the HCAT3 taxonomy, either from a local clone
(--eurocrops-dir) or directly from GitHub, and writes:

    data/task2/items.csv   one row per sampled national label
    data/task2/hcat3.csv   the candidate classes

Sampling is stratified by HCAT level-1 group (first 4 digits of the code) so
that rare groups (permanent crops, grassland, fallow...) are represented.

Source: https://github.com/maja601/EuroCrops (CC BY-SA 4.0). Cite Schneider
et al. (2023), Scientific Data 10, doi:10.1038/s41597-023-02517-0.

Usage:
    python task2_build.py
    python task2_build.py --countries at,cz,dk,es,pt,si --per-country 100
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from collections import defaultdict
from pathlib import Path

from common import DATA_DIR

RAW = "https://raw.githubusercontent.com/maja601/EuroCrops/main"

# country key -> (mapping file, language of original labels)
COUNTRY_FILES = {
    "at": ("at_2021.csv", "German"),
    "be_vlg": ("be_vlg_2021.csv", "Dutch"),
    "cz": ("cz_2023.csv", "Czech"),
    "dk": ("dk_2019.csv", "Danish"),
    "ee": ("ee_2021.csv", "Estonian"),
    "es": ("es_2023.csv", "Spanish"),
    "fi": ("fi_2020.csv", "Finnish"),
    "fr": ("fr_2018.csv", "French"),
    "hr": ("hr_2020.csv", "Croatian"),
    "lt": ("lt_2021.csv", "Lithuanian"),
    "lv": ("lv_2021.csv", "Latvian"),
    "nl": ("nl_2020.csv", "Dutch"),
    "pt": ("pt_2021.csv", "Portuguese"),
    "se": ("se_2021.csv", "Swedish"),
    "si": ("si_2021.csv", "Slovenian"),
    "sk": ("sk_2021.csv", "Slovak"),
}
DEFAULT_COUNTRIES = "at,cz,dk,ee,es,fr,nl,pt,se,si"


def _read_text(rel_path: str, local_dir: str | None) -> str:
    if local_dir:
        return (Path(local_dir) / rel_path).read_text(encoding="utf-8-sig")
    import requests

    resp = requests.get(f"{RAW}/{rel_path}", timeout=60)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.text.lstrip("﻿")


def _rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--countries", default=DEFAULT_COUNTRIES,
                        help=f"comma-separated keys from: {', '.join(COUNTRY_FILES)}")
    parser.add_argument("--per-country", type=int, default=100,
                        help="labels per country (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eurocrops-dir", help="local clone of maja601/EuroCrops (optional)")
    args = parser.parse_args()

    hcat = _rows(_read_text("hcat_core/HCAT3.csv", args.eurocrops_dir))
    hcat_names = {r["HCAT3_code"]: r["HCAT3_name"] for r in hcat}

    rng = random.Random(args.seed)
    items: list[dict] = []
    for key in [c.strip() for c in args.countries.split(",") if c.strip()]:
        if key not in COUNTRY_FILES:
            print(f"[skip] unknown country key {key!r}")
            continue
        filename, language = COUNTRY_FILES[key]
        rows = _rows(_read_text(f"csvs/country_mappings/{filename}", args.eurocrops_dir))
        usable = []
        seen = set()
        for r in rows:
            code = (r.get("HCAT3_code") or "").strip()
            name = (r.get("original_name") or "").strip()
            if not code or not name or code not in hcat_names or name.lower() in seen:
                continue
            seen.add(name.lower())
            usable.append(r)

        chosen = usable
        if args.per_country and len(usable) > args.per_country:
            groups: dict[str, list[dict]] = defaultdict(list)
            for r in usable:
                groups[r["HCAT3_code"][:4]].append(r)
            chosen = []
            # proportional allocation, at least one per group
            for group_rows in groups.values():
                share = max(1, round(args.per_country * len(group_rows) / len(usable)))
                chosen.extend(rng.sample(group_rows, min(share, len(group_rows))))
            rng.shuffle(chosen)
            chosen = chosen[: args.per_country]

        for i, r in enumerate(chosen):
            items.append({
                "item_id": f"{key}-{i:04d}",
                "country": key,
                "language": language,
                "source_file": filename,
                "original_code": (r.get("original_code") or "").strip(),
                "original_name": r["original_name"].strip(),
                "eurocrops_translation": (r.get("translated_name") or "").strip(),
                "gold_code": r["HCAT3_code"].strip(),
                "gold_name": hcat_names[r["HCAT3_code"].strip()],
            })
        print(f"[ok]   {key}: {len(chosen)} of {len(usable)} usable labels ({language})")

    out_dir = DATA_DIR / "task2"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(items[0].keys()))
        writer.writeheader()
        writer.writerows(items)
    with (out_dir / "hcat3.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["HCAT3_code", "HCAT3_name"])
        writer.writeheader()
        writer.writerows(hcat)
    print(f"Wrote {len(items)} items and {len(hcat)} HCAT3 classes to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
