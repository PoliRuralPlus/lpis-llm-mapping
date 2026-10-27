"""Blind second review of the Task 2 disagreements, and agreement with the first.

The first review (review_task2_labelled.csv) knew which class came from the
model and which from EuroCrops. For the second review the two classes are
shown as A and B in random order, so the annotator cannot tell them apart.

Step 1 (run by whoever keeps the key, NOT by the second annotator):
    python blind_review.py make
  writes review_task2_blind.csv      -> send this file to the annotator
         review_task2_blind_key.csv  -> keep it; do not share it

  The annotator fills "verdict" with A, B, both or ambiguous, using the
  original label (no EuroCrops translation is shown, so it cannot hint at the
  reference class) and the HCAT path of each class.

Step 2, when the filled sheet comes back (same file name):
    python blind_review.py score
  prints raw agreement and Cohen's kappa with the first review and writes
  review_task2_agreement.csv (one row per item, both verdicts).
"""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = HERE / "review_task2_labelled.csv"
BLIND = HERE / "review_task2_blind.csv"
KEY = HERE / "review_task2_blind_key.csv"
AGREEMENT = HERE / "review_task2_agreement.csv"
HCAT = HERE / "data" / "task2" / "hcat3.csv"
SEED = 2026
CATEGORIES = ["model", "gold", "both", "ambiguous"]


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _hcat_paths() -> dict[str, str]:
    """HCAT3 class name -> 'level-1 > level-2 > ... > class' from the codes."""
    rows = _read(HCAT)
    by_code = {r["HCAT3_code"]: r["HCAT3_name"] for r in rows}
    paths = {}
    for code, name in by_code.items():
        parts = []
        for cut in range(4, len(code) + 1, 2):  # 33 01 06 12 00 -> 3301..., 330106...
            parent = code[:cut].ljust(len(code), "0")
            if parent in by_code and by_code[parent] not in parts:
                parts.append(by_code[parent])
        paths[name] = " > ".join(parts)
    return paths


def make() -> int:
    if BLIND.exists():
        print(f"{BLIND.name} already exists; delete it first to make a new one.")
        return 1
    paths = _hcat_paths()
    rng = random.Random(SEED)
    blind, key = [], []
    for row in _read(FIRST):
        model_first = rng.random() < 0.5
        a, b = ((row["model_prediction"], row["eurocrops_gold_class"]) if model_first
                else (row["eurocrops_gold_class"], row["model_prediction"]))
        blind.append({
            "item_id": row["item_id"], "country": row["country"], "language": row["language"],
            "original_code": row["original_code"], "original_name": row["original_name"],
            "A": a, "A_path": paths.get(a, "(not an HCAT3 class)"),
            "B": b, "B_path": paths.get(b, "(not an HCAT3 class)"),
            "verdict": "", "notes": "",
        })
        key.append({"item_id": row["item_id"], "A_is": "model" if model_first else "gold"})
    _write(BLIND, blind)
    _write(KEY, key)
    print(f"Written {BLIND.name} ({len(blind)} items) -> send to the annotator")
    print(f"Written {KEY.name} -> keep it, do not share")
    return 0


def _unblind(verdict: str, a_is: str) -> str | None:
    v = verdict.strip().lower()
    if v in {"both", "ambiguous"}:
        return v
    if v in {"a", "b"}:
        is_a = v == "a"
        return a_is if is_a else ("gold" if a_is == "model" else "model")
    return None


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    observed = sum(1 for x, y in pairs if x == y) / n
    c1, c2 = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(c1[c] * c2[c] for c in CATEGORIES) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def score(filled: Path = BLIND) -> int:
    first = {r["item_id"]: r["verdict"].strip().lower() for r in _read(FIRST)}
    key = {r["item_id"]: r["A_is"] for r in _read(KEY)}
    rows, pairs, missing = [], [], []
    for row in _read(filled):
        second = _unblind(row["verdict"], key[row["item_id"]])
        if second is None:
            missing.append(row["item_id"])
            continue
        pairs.append((first[row["item_id"]], second))
        rows.append({"item_id": row["item_id"], "first_review": first[row["item_id"]],
                     "second_review": second, "agree": int(first[row["item_id"]] == second),
                     "second_notes": row.get("notes", "")})
    if missing:
        print(f"{len(missing)} items without a valid verdict (A, B, both, ambiguous): "
              f"{', '.join(missing[:10])}")
    if not pairs:
        return 1
    _write(AGREEMENT, rows)
    agree = sum(r["agree"] for r in rows)
    print(f"Items compared: {len(pairs)}")
    print(f"Raw agreement:  {agree}/{len(pairs)} = {100 * agree / len(pairs):.1f} %")
    print(f"Cohen's kappa:  {cohen_kappa(pairs):.3f}")
    print("\nfirst \\ second " + " ".join(f"{c:>10}" for c in CATEGORIES))
    table = Counter(pairs)
    for c1 in CATEGORIES:
        print(f"{c1:>14} " + " ".join(f"{table[(c1, c2)]:>10}" for c2 in CATEGORIES))
    second_counts = Counter(y for _, y in pairs)
    print("\nSecond review counts:", dict(second_counts))
    print(f"Written {AGREEMENT.name}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in {"make", "score"}:
        print(__doc__)
        sys.exit(2)
    if sys.argv[1] == "make":
        sys.exit(make())
    sys.exit(score(Path(sys.argv[2]) if len(sys.argv) == 3 else BLIND))
