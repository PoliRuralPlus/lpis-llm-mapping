"""Task 2, step 3: score crop-label predictions and export the expert sample.

HCAT3 codes are 10 digits with two digits per level (e.g. 33 01 01 04 02 =
crop type / arable / cereal / barley / spring barley). We report:
    exact        predicted code == gold code
    level-2      first 6 digits agree (e.g. both "cereal")
    level-1      first 4 digits agree (e.g. both "arable crops")
overall, per country and per language.

Outputs
    results/task2/summary.csv        one row per result file
    results/task2/per_country.csv    exact and level-2 accuracy per country
    results/task2/review_sample.csv  random disagreements for the expert review

Usage:
    python task2_score.py --review 100
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR, read_jsonl


def load_gold() -> dict[str, dict]:
    with (DATA_DIR / "task2" / "items.csv").open(encoding="utf-8") as handle:
        return {r["item_id"]: r for r in csv.DictReader(handle)}


def prefix_match(pred: str, gold: str, digits: int) -> bool:
    return bool(pred) and pred[:digits] == gold[:digits]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--review", type=int, default=100,
                        help="disagreements to sample for the expert review")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gold = load_gold()
    files = sorted((RESULTS_DIR / "task2").glob("*__*.jsonl"))
    if not files:
        print("No result files in results/task2/. Run task2_run.py first.")
        return 1

    summary, per_country, disagreements = [], [], []
    for path in files:
        stats = defaultdict(lambda: [0, 0, 0, 0])  # exact, l2, l1, n
        for rec in read_jsonl(path):
            g = gold.get(rec["item_id"])
            if not g:
                continue
            pred, gc = rec.get("predicted_code", ""), g["gold_code"]
            exact = pred == gc
            l2, l1 = prefix_match(pred, gc, 6), prefix_match(pred, gc, 4)
            for key in ("ALL", g["country"]):
                s = stats[key]
                s[0] += exact; s[1] += l2; s[2] += l1; s[3] += 1
            if not exact:
                disagreements.append({
                    "result_file": path.name, "item_id": rec["item_id"],
                    "country": g["country"], "language": g["language"],
                    "original_code": g["original_code"], "original_name": g["original_name"],
                    "eurocrops_translation": g["eurocrops_translation"],
                    "gold": g["gold_name"], "predicted": rec.get("predicted_name", ""),
                    "verdict (model / gold / both / ambiguous)": "", "notes": "",
                })
        e, l2, l1, n = stats["ALL"]
        summary.append({
            "result_file": path.name, "n": n,
            "exact_pct": _pct(e, n), "level2_pct": _pct(l2, n), "level1_pct": _pct(l1, n),
        })
        for country, (e, l2, l1, n) in sorted(stats.items()):
            if country != "ALL":
                per_country.append({"result_file": path.name, "country": country, "n": n,
                                    "exact_pct": _pct(e, n), "level2_pct": _pct(l2, n)})

    rng = random.Random(args.seed)
    sample = rng.sample(disagreements, min(args.review, len(disagreements)))

    out = RESULTS_DIR / "task2"
    _write(out / "summary.csv", summary)
    _write(out / "per_country.csv", per_country)
    _write(out / "review_sample.csv", sample)

    print(f"{'result file':55} {'n':>5} {'exact':>7} {'level2':>7} {'level1':>7}")
    for r in summary:
        print(f"{r['result_file']:55} {r['n']:>5} {r['exact_pct']:>6}% {r['level2_pct']:>6}% "
              f"{r['level1_pct']:>6}%")
    print(f"\nWritten: {out / 'summary.csv'}, per_country.csv, review_sample.csv "
          f"({len(sample)} disagreements)")
    return 0


def _pct(a: int, n: int) -> float | str:
    return round(100 * a / n, 1) if n else ""


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
