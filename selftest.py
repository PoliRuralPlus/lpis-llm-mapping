"""Offline self-test: runs both pipelines with a fake LLM and synthetic data.

Checks that parsing, execution, the agentic revision loop and scoring work
before spending provider time. Writes only to a temporary directory.

Usage:
    python selftest.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import common


def _square(lon: float, lat: float, d: float = 0.001) -> dict:
    ring = [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
    return {"type": "Polygon", "coordinates": [ring]}


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="lpis_selftest_"))
    common.DATA_DIR = tmp / "data"
    common.RESULTS_DIR = tmp / "results"

    import task1_run
    import task1_score
    from task1_mapping import execute, plausibility_checks

    task1_run.DATA_DIR = common.DATA_DIR
    task1_run.RESULTS_DIR = common.RESULTS_DIR
    task1_score.RESULTS_DIR = common.RESULTS_DIR

    # Synthetic "es"-like source: area in m², composite identifier.
    feats = []
    for i in range(10):
        geom = _square(-4.958 + i * 0.0002, 41.951)
        area_ha = common.geometry_area_ha(geom)
        feats.append({
            "type": "Feature", "id": f"f{i}", "geometry": geom,
            "properties": {
                "provincia": 34, "municipio": 48, "agregado": 0, "zona": 0,
                "poligono": 13, "parcela": 28, "recinto": i,
                "parc_supcult": round(area_ha * 10_000, 1), "parc_producto": 1,
            },
        })
    record = {"key": "es", "country": "Spain", "protocol": "ogcapi", "url": "x",
              "layer": "cultivo_declarado", "bbox": [41.950, -4.960, 41.953, -4.955],
              "schema_text": "(synthetic)", "features": feats}
    common.write_json(common.DATA_DIR / "task1" / "inputs" / "es.json", record)

    wrong = {"parcel_id": {"attributes": ["recinto"], "transform": "identity"},
             "area_ha": {"attributes": ["parc_supcult"], "transform": "identity"},
             "crop_or_land_use": {"attributes": ["parc_producto"], "transform": "identity"},
             "campaign_year": {"attributes": [], "transform": "not_available"}}
    right = dict(wrong, area_ha={"attributes": ["parc_supcult"], "transform": "m2_to_ha"},
                 parcel_id={"attributes": ["provincia", "municipio", "agregado", "zona",
                                           "poligono", "parcela", "recinto"],
                            "transform": "concat"})
    replies = iter([f"```json\n{json.dumps(wrong)}\n```", json.dumps(right)])
    common.call_llm = lambda prompt, **kw: next(replies)
    common.model_name = lambda: "fake-model"

    checks = plausibility_checks(task1_run.normalise_mapping(wrong), execute(
        task1_run.normalise_mapping(wrong), feats, tuple(record["bbox"])))
    assert any("square metres" in c for c in checks), checks

    result = task1_run.run_source(record, "agentic", k=5)
    assert result["first_failures"], "agentic loop should have seen a failed check"
    assert result["mapping"]["area_ha"]["transform"] == "m2_to_ha", result["mapping"]
    assert not result["final_failures"], result["final_failures"]
    common.append_jsonl(common.RESULTS_DIR / "task1" / "agentic__fake-model.jsonl",
                        {**result, "model": "fake-model"})
    assert task1_score.main() == 0
    summary = (common.RESULTS_DIR / "task1" / "summary.csv").read_text()
    assert "100.0" in summary, summary
    print("Task 1 pipeline: OK (agentic loop fixed the m² error; scorer matched ground truth)")

    # ── agent2: field-level revision, persistence check, escalation ──────────
    # Previous campaign: same parcels, but the server renumbered feature ids.
    prev_feats = [dict(f, id=f"old{i}") for i, f in enumerate(feats)]
    previous = dict(record, key="es_prev", features=prev_feats)
    first = dict(wrong, parcel_id={"attributes": [], "transform": "feature_id"},
                 needs_review=[])
    fix = {"parcel_id": right["parcel_id"], "area_ha": right["area_ha"],
           # campaign_year did not fail, so this change must be ignored:
           "campaign_year": {"attributes": [], "transform": "constant", "value": 2020},
           "needs_review": []}
    replies = iter([json.dumps(first), json.dumps(fix)])
    common.call_llm = lambda prompt, **kw: next(replies)
    result = task1_run.run_source(record, "agent2", k=5, previous=previous)
    first_failed = result["rounds"][0]["failures"]
    assert "parcel_id" in first_failed and "area_ha" in first_failed, first_failed
    assert "not persistent" in first_failed["parcel_id"][0], first_failed
    assert result["mapping"]["parcel_id"]["transform"] == "concat", result["mapping"]
    assert result["mapping"]["campaign_year"]["transform"] == "not_available", result["mapping"]
    assert result["persistence"]["status"] == "persistent", result["persistence"]
    assert result["needs_review"] == [], result["needs_review"]
    assert result["llm_calls"] == 2, result["llm_calls"]

    # Without a previous campaign the identifier cannot be validated: escalate it.
    replies = iter([json.dumps(dict(right, needs_review=[]))])
    common.call_llm = lambda prompt, **kw: next(replies)
    result2 = task1_run.run_source(record, "agent2", k=5, previous=None)
    assert result2["needs_review"] == ["parcel_id"], result2["needs_review"]
    common.append_jsonl(common.RESULTS_DIR / "task1" / "agent2__fake-model.jsonl",
                        {**result2, "model": "fake-model"})
    assert task1_score.main() == 0
    esc = (common.RESULTS_DIR / "task1" / "escalation.csv").read_text()
    assert "agent2__fake-model.jsonl,4,1,25.0,3,100.0,0" in esc, esc
    print("agent2: OK (only failed fields revised, 'not available' kept, "
          "persistence check passed, unvalidated identifier escalated)")

    # ── Task 2 with a fake LLM that answers the gold class for every label ──
    import csv
    import task2_run
    import task2_score

    task2_run.DATA_DIR = task2_score.DATA_DIR = common.DATA_DIR
    task2_run.RESULTS_DIR = task2_score.RESULTS_DIR = common.RESULTS_DIR
    d2 = common.DATA_DIR / "task2"
    d2.mkdir(parents=True, exist_ok=True)
    hcat = [("spring_barley", "3301010402"), ("winter_barley", "3301010401"), ("oats", "3301010500")]
    with (d2 / "hcat3.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["HCAT3_code", "HCAT3_name"])
        w.writerows([(c, n) for n, c in hcat])
    items = [("dk-0000", "Vårbyg", "spring_barley", "3301010402"),
             ("dk-0001", "Havre", "oats", "3301010500"),
             ("dk-0002", "Vinterbyg", "winter_barley", "3301010401")]
    with (d2 / "items.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["item_id", "country", "language", "source_file", "original_code",
                    "original_name", "eurocrops_translation", "gold_code", "gold_name"])
        for iid, name, gname, gcode in items:
            w.writerow([iid, "dk", "Danish", "dk_2019.csv", "1", name, "", gcode, gname])
    # The fake model gets the last label wrong (spring instead of winter barley).
    answer = [{"item_id": "dk-0000", "hcat3": "spring_barley"},
              {"item_id": "dk-0001", "hcat3": "oats"},
              {"item_id": "dk-0002", "hcat3": "spring_barley"}]
    common.call_llm = lambda prompt, **kw: json.dumps(answer)
    sys.argv = ["task2_run.py", "--method", "single"]
    assert task2_run.main() == 0
    sys.argv = ["task2_score.py", "--review", "5"]
    assert task2_score.main() == 0
    summary = (common.RESULTS_DIR / "task2" / "summary.csv").read_text()
    assert "66.7" in summary and "100.0" in summary, summary  # exact 2/3, level-2 3/3
    print("Task 2 pipeline: OK (exact 2/3, level-2 3/3 as expected)")

    print(f"Self-test passed. Temporary files in {tmp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
