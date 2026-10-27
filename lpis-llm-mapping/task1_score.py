"""Task 1, step 3: score predicted mappings against the ground truth.

A field is correct when its transform matches and its attributes match
(order-insensitive for composite identifiers, case-insensitive). Fields marked
"TODO" in the ground truth are skipped and reported.

Outputs
    results/task1/summary.csv          one row per result file
    results/task1/per_field.csv        accuracy per target field and result file
    results/task1/disagreements.csv    every wrong field, for the expert review
    results/task1/escalation.csv       methods that flag fields for a person
                                       (single2, agent2): accuracy on accepted
                                       fields, share escalated, whether the
                                       escalated fields contain the errors, cost

Usage:
    python task1_score.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from common import HERE, RESULTS_DIR, read_json, read_jsonl
from task1_mapping import TARGET_FIELDS, normalise_entry

GT_PATH = HERE / "task1_ground_truth.json"


def entry_matches(pred: dict, gold: dict) -> bool:
    pred, gold = normalise_entry(pred), normalise_entry(gold)
    if pred["transform"] != gold["transform"]:
        return False
    if gold["transform"] == "constant":
        return str(pred.get("value")) == str(gold.get("value"))
    p = [a.lower() for a in pred["attributes"]]
    g = [a.lower() for a in gold["attributes"]]
    if gold["transform"] == "concat":
        return sorted(p) == sorted(g)
    return p == g


def field_correct(pred: dict, gold) -> bool:
    options = gold if isinstance(gold, list) else [gold]
    return any(entry_matches(pred, option) for option in options)


def main() -> int:
    gt = {k: v for k, v in read_json(GT_PATH).items() if not k.startswith("_")}
    files = sorted((RESULTS_DIR / "task1").glob("*__*.jsonl"))
    if not files:
        print("No result files in results/task1/. Run task1_run.py first.")
        return 1

    summary, per_field_rows, disagreements, escalation = [], [], [], []
    skipped_todo: set[tuple[str, str]] = set()
    for path in files:
        records = read_jsonl(path)
        field_hits = defaultdict(lambda: [0, 0])
        sources_all_correct, sources_scored = 0, 0
        esc = defaultdict(int)
        has_review = any("needs_review" in rec for rec in records)
        for rec in records:
            gold_src = gt.get(rec["key"])
            if not gold_src:
                continue
            all_ok, scored_any = True, False
            for field in TARGET_FIELDS:
                gold = gold_src.get(field, "TODO")
                if gold == "TODO":
                    skipped_todo.add((rec["key"], field))
                    continue
                scored_any = True
                pred = rec["mapping"].get(field, {})
                ok = field_correct(pred, gold)
                field_hits[field][0] += int(ok)
                field_hits[field][1] += 1
                escalated = field in (rec.get("needs_review") or [])
                esc["fields"] += 1
                esc["escalated"] += int(escalated)
                esc["accepted_correct"] += int(ok and not escalated)
                esc["accepted_wrong"] += int(not ok and not escalated)
                esc["escalated_wrong"] += int(not ok and escalated)
                esc["escalated_correct"] += int(ok and escalated)
                if not ok:
                    all_ok = False
                    disagreements.append({
                        "result_file": path.name, "source": rec["key"], "field": field,
                        "predicted": json.dumps(pred, ensure_ascii=False),
                        "ground_truth": json.dumps(gold, ensure_ascii=False),
                        "escalated": int(escalated) if has_review else "",
                        "verdict": "", "notes": "",
                    })
            if scored_any:
                sources_scored += 1
                sources_all_correct += int(all_ok)
        if has_review:
            accepted = esc["accepted_correct"] + esc["accepted_wrong"]
            errors = esc["accepted_wrong"] + esc["escalated_wrong"]
            scored_recs = [r for r in records if gt.get(r["key"])]
            escalation.append({
                "result_file": path.name,
                "fields": esc["fields"],
                "escalated": esc["escalated"],
                "escalated_pct": _pct(esc["escalated"], esc["fields"]),
                "accepted": accepted,
                "accuracy_on_accepted_pct": _pct(esc["accepted_correct"], accepted),
                "errors": errors,
                "errors_escalated": esc["escalated_wrong"],
                "errors_caught_pct": _pct(esc["escalated_wrong"], errors),
                "correct_but_escalated": esc["escalated_correct"],
                "accuracy_after_review_pct": _pct(esc["fields"] - esc["accepted_wrong"],
                                                   esc["fields"]),
                "llm_calls_per_source": _mean(r.get("llm_calls") for r in scored_recs),
                "approx_tokens_per_source": _mean(r.get("approx_tokens") for r in scored_recs),
                "seconds_per_source": _mean(r.get("seconds") for r in scored_recs),
            })
        hits = sum(h for h, _ in field_hits.values())
        total = sum(t for _, t in field_hits.values())
        summary.append({
            "result_file": path.name,
            "fields_correct": hits, "fields_scored": total,
            "field_accuracy_pct": round(100 * hits / total, 1) if total else "",
            "sources_all_correct": sources_all_correct, "sources_scored": sources_scored,
            "source_accuracy_pct": round(100 * sources_all_correct / sources_scored, 1) if sources_scored else "",
        })
        for field, (h, t) in field_hits.items():
            per_field_rows.append({
                "result_file": path.name, "field": field, "correct": h, "scored": t,
                "accuracy_pct": round(100 * h / t, 1) if t else "",
            })

    out_dir = RESULTS_DIR / "task1"
    _write_csv(out_dir / "summary.csv", summary)
    _write_csv(out_dir / "per_field.csv", per_field_rows)
    _write_csv(out_dir / "disagreements.csv", disagreements)
    if escalation:
        _write_csv(out_dir / "escalation.csv", escalation)

    print(f"{'result file':55} {'fields':>12} {'sources':>12}")
    for row in summary:
        print(f"{row['result_file']:55} {row['field_accuracy_pct']!s:>11}% "
              f"{row['source_accuracy_pct']!s:>11}%")
    if escalation:
        print(f"\n{'result file (with escalation)':45} {'escal.':>7} {'acc.acc':>8} "
              f"{'caught':>7} {'calls':>6} {'tokens':>8}")
        for row in escalation:
            print(f"{row['result_file']:45} {row['escalated_pct']!s:>6}% "
                  f"{row['accuracy_on_accepted_pct']!s:>7}% {row['errors_caught_pct']!s:>6}% "
                  f"{row['llm_calls_per_source']!s:>6} {row['approx_tokens_per_source']!s:>8}")
    if skipped_todo:
        print(f"\nSkipped {len(skipped_todo)} ground-truth fields still marked TODO, e.g.:",
              ", ".join(f"{k}.{f}" for k, f in sorted(skipped_todo)[:6]))
    print(f"\nWritten: {out_dir / 'summary.csv'}, per_field.csv, disagreements.csv")
    return 0


def _pct(a: int, b: int):
    return round(100 * a / b, 1) if b else ""


def _mean(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 1) if vals else ""


def _write_csv(path: Path, rows: list[dict]) -> None:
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
