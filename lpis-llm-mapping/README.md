# Large Language Models as Adapters for Heterogeneous Public Registries — code and data

Code, cached inputs, model outputs and reviews for the paper submitted to
ICAART 2027 (anonymised for double-blind review). Everything needed to
recompute the tables is included; re-running the models needs an API key.

## Contents

| Path | What |
|---|---|
| `task1_*.py` | Task 1, schema mapping of nine national parcel services to a common record |
| `task2_*.py` | Task 2, mapping of national crop labels to HCAT3 |
| `blind_review.py` | blind second review of the Task-2 disagreements and agreement (Cohen's kappa) |
| `common.py` | OpenAI-compatible LLM/embedding client, file and geometry helpers |
| `selftest.py` | offline test of both pipelines with a fake LLM |
| `task1_ground_truth.json` | Task-1 ground truth (from the authors' adapters) |
| `task1_previous_campaigns.md` | which services serve a previous campaign |
| `data/task1/inputs/` | cached schema and sample features per service; `<key>_prev.json` = previous campaign |
| `data/task2/` | test set (977 labels, 10 countries), HCAT3 classes, retrieved candidates |
| `results/` | raw model outputs (`<method>__<model>[__tag].jsonl`) and score tables |
| `review_*.csv` | first review (labelled) and blind second review of the disagreements |

Model A = `gpt-oss-120b` (open weights), model B = `gemini-3.5-flash-lite`.
Temperature 0, one run per configuration.

## Reproduce the tables from the stored outputs (no API key)

```bash
pip install -r requirements.txt
python selftest.py                     # offline check of both pipelines
python task1_score.py                  # Table 5: summary.csv, escalation.csv
python task2_score.py                  # Table 6: summary.csv, per_country.csv
python blind_review.py score review_task2_blind_second_annotator.csv
```

## Re-run the models

Copy `.env.example` to one file per model (e.g. `.env.modelA`, `.env.modelB`)
and fill in an OpenAI-compatible endpoint. Gemini offers one at
`https://generativelanguage.googleapis.com/v1beta/openai`.

Task 1 methods: `lexical`, `single`, `agentic` (one revision), `single2`
(identifier definition), `agent2` (field-level revision, campaign comparison
and escalation; `--no-previous --tag noprev` for the ablation).

```bash
python task1_fetch.py                                  # optional: refresh the cached inputs
python task1_run.py --method single2 --env-file .env.modelB
python task1_run.py --method agent2  --env-file .env.modelB
python task1_run.py --method agent2  --env-file .env.modelB --no-previous --tag noprev
python task1_score.py
```

Task 2 methods: `lexical`, `single`, `retrieve` (top-15 candidates from
`data/task2/candidates_k15.json`, built with qwen3-embedding-4b).

```bash
python task2_build.py                                  # optional: rebuild the test set from EuroCrops
python task2_run.py --method single   --env-file .env.modelB
python task2_run.py --method retrieve --env-file .env.modelB --k 15
python task2_score.py --review 100
```

Result files are appended and skip items already done, so delete or rename a
result file before re-running that configuration. Registries change between
campaigns: `task1_fetch.py` downloads the current state, which may differ
from the cached inputs used in the paper.

## Agent details (Task 1, `agent2`)

Up to three revision rounds change only the fields that failed a check; the
loop stops when all checks pass or a revision changes nothing. Checks:
attributes exist, identifier non-empty and unique (>= 95 % distinct), median
mapped/geometric area in [0.7, 1.4], crop values present, plausible year,
and identifier persistence: sample parcels are matched to the previous
campaign by geometry (centroid inside, area within 20 %) and the mapped
identifier must keep its value for at least 50 % of at least 5 matched
parcels. Fields the model flags, fields that still fail, and identifiers
whose persistence could not be shown are escalated to a person.

## Data sources and licences

- Code: MIT licence (see `LICENSE`).
- Crop labels and HCAT3 classes: EuroCrops, https://github.com/maja601/EuroCrops,
  CC BY-SA 4.0 (Schneider et al., 2023, Scientific Data 10). `data/task2/` is a
  derived sample under the same licence.
- `data/task1/inputs/`: small samples from the public services listed in
  `task1_sources.py`, redistributed for reproducibility under the publishers'
  open-data terms.
