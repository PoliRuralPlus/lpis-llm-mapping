"""Task 1, step 2: map each source schema to the common parcel record.

Methods
    lexical   string similarity between target-field synonyms and attribute
              names (no LLM)
    single    one LLM call with the schema and k sample features
    agentic   single, then execute the mapping on the cached features, run
              plausibility checks and, if any fails, ask the LLM to revise once
    single2   single with a prompt that defines the identifier (persistent
              across campaign years, unique across holdings) and lets the model
              flag fields it cannot decide ("needs_review")
    agent2    single2, then up to --max-rounds revisions that touch only the
              fields that failed a check (a correct "not available" is kept).
              Adds an identifier-persistence check against the previous
              campaign (data/task1/inputs/<key>_prev.json) when it exists.
              Fields that still fail, that the model flags, or whose
              identifier cannot be validated are escalated to a person.

Output: results/task1/<method>__<model>.jsonl (one record per source).

Usage:
    python task1_run.py --method lexical
    python task1_run.py --method single --env-file .env.modelA
    python task1_run.py --method agentic --env-file .env.modelA
    python task1_run.py --method agent2 --env-file .env.modelA
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import time

from common import (
    DATA_DIR, RESULTS_DIR, append_jsonl, extract_json, load_env_file,
    read_json, read_jsonl, slug,
)
from task1_mapping import (
    TARGET_FIELDS, TRANSFORMS, attribute_names, execute, failures_by_field,
    identifier_persistence, normalise_entry, normalise_mapping,
    persistence_message, plausibility_checks, sample_properties, validate_mapping,
)

SCHEMA_PROMPT_CHARS = 6_000

# ── Lexical baseline ──────────────────────────────────────────────────────────

SYNONYMS = {
    "parcel_id": ["parcel id", "id", "identifier", "parcel number", "code"],
    "area_ha": ["area", "area ha", "surface", "hectares", "size"],
    "crop_or_land_use": ["crop", "crop name", "culture", "land use", "crop code"],
    "campaign_year": ["year", "campaign", "campaign year", "reference year"],
}
LEXICAL_THRESHOLD = 0.6


def lexical_mapping(attrs: set[str]) -> dict:
    def score(attr: str, words: list[str]) -> float:
        a = attr.lower().replace("_", " ")
        return max(difflib.SequenceMatcher(None, a, w).ratio() for w in words)

    mapping = {}
    for field, words in SYNONYMS.items():
        best = max(attrs, key=lambda a: score(a, words), default=None)
        if best is None or score(best, words) < LEXICAL_THRESHOLD:
            mapping[field] = {"attributes": [], "transform": "not_available"}
        else:
            mapping[field] = {"attributes": [best], "transform": "identity"}
    return mapping


# ── LLM prompts ───────────────────────────────────────────────────────────────

PROMPT = """You are mapping a national agricultural parcel dataset (EU LPIS/GSAA) \
to a common parcel record.

TARGET FIELDS
{targets}

ALLOWED TRANSFORMS PER FIELD
{transforms}
- identity: take the single attribute as it is (for area_ha only if it is already in hectares)
- concat: join several attributes into one composite identifier, in the given order
- feature_id: use the GeoJSON feature id (no attribute)
- m2_to_ha: the attribute is in square metres; divide by 10,000
- from_geometry: no area attribute exists; compute the area from the polygon
- constant: a fixed value, e.g. a campaign year that appears only in the layer name; give it in "value"
- not_available: the dataset does not provide this field

DATASET
Country: {country}
Service: {protocol} {url}
Layer: {layer}

SCHEMA DESCRIPTION (truncated)
{schema}

SAMPLE FEATURES (properties only)
{samples}

Answer ONLY with JSON of this form:
{{"parcel_id": {{"attributes": [...], "transform": "..."}},
  "area_ha": {{"attributes": [...], "transform": "..."}},
  "crop_or_land_use": {{"attributes": [...], "transform": "..."}},
  "campaign_year": {{"attributes": [...], "transform": "...", "value": null}},
  "notes": "one sentence on any uncertainty"}}
Use attribute names exactly as they appear in the samples."""

REVISE = """{original}

Your previous mapping was:
{mapping}

It was executed on {n} sample features and failed these checks:
{failures}

Revise the mapping. Answer ONLY with JSON in the same form."""


IDENTIFIER_RULE = """
PARCEL IDENTIFIER
- parcel_id must identify the same parcel in every campaign year and be unique
  across all holdings in the dataset, not only within one farm.
- Prefer an identifier published by the registry (a parcel, block or field
  number, possibly composed of several attributes) over the GeoJSON feature id,
  which servers often regenerate every year.
- Use feature_id only if the data contain no such identifier.

FIELDS YOU CANNOT DECIDE
If the data do not let you decide a field with confidence (above all which
attribute identifies a parcel), still give your best mapping but list the field
in "needs_review" and say why in "notes". A person will check those fields.
"""

ANSWER_V2 = """Answer ONLY with JSON of this form:
{{"parcel_id": {{"attributes": [...], "transform": "..."}},
  "area_ha": {{"attributes": [...], "transform": "..."}},
  "crop_or_land_use": {{"attributes": [...], "transform": "..."}},
  "campaign_year": {{"attributes": [...], "transform": "...", "value": null}},
  "needs_review": ["<field>", ...],
  "notes": "one sentence per uncertain field"}}
Use attribute names exactly as they appear in the samples."""

REVISE_V2 = """{original}

Your current mapping is:
{mapping}

It was executed on {n} sample features. These fields failed checks:
{failures}

Revise ONLY these fields: {fields}. The other fields are fixed and will not
change. If a field cannot be fixed with the data shown (for example, no
attribute keeps the same identifier across campaign years), keep your best
mapping for it and list it in "needs_review".
Answer ONLY with JSON containing the revised fields, plus "needs_review" and
"notes"."""


def build_prompt(record: dict, k: int) -> str:
    targets = "\n".join(f"- {f}: {d}" for f, d in TARGET_FIELDS.items())
    transforms = "\n".join(f"- {f}: {', '.join(sorted(t))}" for f, t in TRANSFORMS.items())
    samples = json.dumps(sample_properties(record["features"], k), ensure_ascii=False, indent=1)
    return PROMPT.format(
        targets=targets, transforms=transforms, country=record["country"],
        protocol=record["protocol"].upper(), url=record["url"], layer=record["layer"],
        schema=record["schema_text"][:SCHEMA_PROMPT_CHARS], samples=samples,
    )


def build_prompt_v2(record: dict, k: int) -> str:
    base = build_prompt(record, k)
    head, _, _ = base.partition("Answer ONLY with JSON")
    return head.rstrip() + "\n" + IDENTIFIER_RULE + "\n" + ANSWER_V2.format()


class Counter:
    """LLM calls, characters sent and received (tokens ~ characters / 4)."""

    def __init__(self) -> None:
        self.calls = self.prompt_chars = self.reply_chars = 0

    def ask_raw(self, prompt: str) -> tuple[dict | None, str, str | None]:
        from common import call_llm

        raw = call_llm(prompt)
        self.calls += 1
        self.prompt_chars += len(prompt)
        self.reply_chars += len(raw or "")
        try:
            value = extract_json(raw)
            return (value if isinstance(value, dict) else None), raw, None
        except ValueError as exc:
            return None, raw, str(exc)

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "prompt_chars": self.prompt_chars,
                "reply_chars": self.reply_chars,
                "approx_tokens": (self.prompt_chars + self.reply_chars) // 4}


def _flagged(raw: dict | None) -> set[str]:
    if not raw:
        return set()
    value = raw.get("needs_review") or []
    if isinstance(value, str):
        value = [value]
    return {str(f) for f in value if str(f) in TARGET_FIELDS}


def field_checks(mapping: dict, record: dict, previous: dict | None) -> tuple[dict, dict]:
    """Failed checks per field, and the identifier-persistence result."""
    attrs = attribute_names(record["features"])
    bbox = tuple(record["bbox"])
    messages = validate_mapping(mapping, attrs)
    if not messages:
        messages = plausibility_checks(mapping, execute(mapping, record["features"], bbox))
    persistence = {"status": "skipped_structural_problems"}
    if not any(m.startswith("parcel_id") for m in messages):
        persistence = identifier_persistence(
            mapping, record["features"], (previous or {}).get("features"), bbox)
        msg = persistence_message(persistence)
        if msg:
            messages.append(msg)
    return failures_by_field(messages), persistence


def run_agent2(record: dict, previous: dict | None, k: int, max_rounds: int,
               counter: Counter) -> dict:
    prompt = build_prompt_v2(record, k)
    raw_dict, raw, parse_error = counter.ask_raw(prompt)
    mapping = normalise_mapping(raw_dict or {})
    flagged = _flagged(raw_dict)
    out: dict = {"first_mapping": dict(mapping), "first_raw": raw, "parse_error": parse_error,
                 "first_flagged": sorted(flagged), "rounds": []}

    for round_no in range(1, max_rounds + 1):
        failures, persistence = field_checks(mapping, record, previous)
        failed_fields = [f for f in TARGET_FIELDS if f in failures]
        out["rounds"].append({"round": round_no, "failures": failures,
                              "persistence": persistence})
        if not failed_fields:
            break
        revise = REVISE_V2.format(
            original=prompt, n=len(record["features"]),
            mapping=json.dumps(mapping, ensure_ascii=False, indent=1),
            failures="\n".join(f"- {m}" for f in failed_fields for m in failures[f]),
            fields=", ".join(failed_fields),
        )
        new_raw, raw, parse_error = counter.ask_raw(revise)
        changed = False
        for field in failed_fields:
            if new_raw and field in new_raw:
                entry = normalise_entry(new_raw[field])
                if entry != mapping[field]:
                    mapping[field] = entry
                    changed = True
        flagged |= _flagged(new_raw)
        out["rounds"][-1].update(revised_fields=failed_fields, changed=changed,
                                 raw=raw, parse_error=parse_error)
        if not changed:
            break

    failures, persistence = field_checks(mapping, record, previous)
    escalate = {f: "flagged by the model" for f in flagged}
    for field in failures:
        if field in TARGET_FIELDS:
            escalate[field] = "still fails: " + "; ".join(failures[field])
    if persistence.get("status") in {"no_previous_campaign", "too_few_matches",
                                     "not_persistent", "skipped_structural_problems"}:
        escalate.setdefault("parcel_id", f"identifier not validated ({persistence['status']})")
    out.update(mapping=mapping, persistence=persistence,
               needs_review=sorted(escalate), escalation_reasons=escalate,
               has_previous_campaign=bool(previous and previous.get("features")))
    return out


def ask(prompt: str) -> tuple[dict, str, str | None]:
    from common import call_llm

    raw = call_llm(prompt)
    try:
        return normalise_mapping(extract_json(raw)), raw, None
    except ValueError as exc:
        return normalise_mapping({}), raw, str(exc)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_source(record: dict, method: str, k: int, previous: dict | None = None,
               max_rounds: int = 3) -> dict:
    attrs = attribute_names(record["features"])
    bbox = tuple(record["bbox"])
    out: dict = {"key": record["key"], "method": method}

    if method == "lexical":
        mapping = normalise_mapping(lexical_mapping(attrs))
        out.update(mapping=mapping)
    elif method in {"single2", "agent2"}:
        counter = Counter()
        if method == "single2":
            raw_dict, raw, parse_error = counter.ask_raw(build_prompt_v2(record, k))
            out.update(mapping=normalise_mapping(raw_dict or {}), first_raw=raw,
                       parse_error=parse_error, needs_review=sorted(_flagged(raw_dict)))
        else:
            out.update(run_agent2(record, previous, k, max_rounds, counter))
        out.update(counter.as_dict())
    else:
        prompt = build_prompt(record, k)
        mapping, raw, parse_error = ask(prompt)
        out.update(first_mapping=mapping, first_raw=raw, parse_error=parse_error)
        if method == "agentic":
            problems = validate_mapping(mapping, attrs)
            if not problems:
                problems = plausibility_checks(mapping, execute(mapping, record["features"], bbox))
            out["first_failures"] = problems
            if problems:
                revise = REVISE.format(
                    original=prompt, n=len(record["features"]),
                    mapping=json.dumps(mapping, ensure_ascii=False, indent=1),
                    failures="\n".join(f"- {p}" for p in problems),
                )
                mapping, raw, parse_error = ask(revise)
                out.update(revised_raw=raw, revised_parse_error=parse_error)
        out["mapping"] = mapping

    out["structural_problems"] = validate_mapping(out["mapping"], attrs)
    out["final_failures"] = plausibility_checks(
        out["mapping"], execute(out["mapping"], record["features"], bbox)
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["lexical", "single", "agentic", "single2", "agent2"], required=True)
    parser.add_argument("--env-file", help="dotenv file selecting the LLM provider and model")
    parser.add_argument("--sources", default="all", help="comma-separated keys, or 'all'")
    parser.add_argument("--k", type=int, default=5, help="sample features shown to the model")
    parser.add_argument("--tag", default="", help="extra label for the output file")
    parser.add_argument("--max-rounds", type=int, default=3,
                        help="agent2: maximum revision rounds")
    parser.add_argument("--no-previous", action="store_true",
                        help="agent2: ignore <key>_prev.json (ablation without the "
                             "campaign comparison); use with --tag noprev")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="seconds to wait between sources (provider rate limits)")
    args = parser.parse_args()

    load_env_file(args.env_file)
    model = "none" if args.method == "lexical" else __import__("common").model_name()
    out_path = RESULTS_DIR / "task1" / f"{args.method}__{slug(model)}{('__' + args.tag) if args.tag else ''}.jsonl"
    done = {r["key"] for r in read_jsonl(out_path)}

    inputs = sorted((DATA_DIR / "task1" / "inputs").glob("*.json"))
    if not inputs:
        print("No inputs found. Run task1_fetch.py first.")
        return 1
    wanted = None if args.sources == "all" else set(args.sources.split(","))
    for path in inputs:
        record = read_json(path)
        if record["key"].endswith("_prev"):
            continue  # previous campaigns are evidence for agent2, not test items
        if (wanted and record["key"] not in wanted) or record["key"] in done:
            continue
        if not record.get("features"):
            print(f"[skip] {record['key']}: no features cached")
            continue
        t0 = time.monotonic()
        prev_path = path.with_name(f"{record['key']}_prev.json")
        previous = (read_json(prev_path)
                    if prev_path.exists() and not args.no_previous else None)
        result = run_source(record, args.method, args.k, previous, args.max_rounds)
        result.update(model=model, k=args.k, seconds=round(time.monotonic() - t0, 1))
        append_jsonl(out_path, result)
        print(f"[done] {record['key']} ({result['seconds']} s) "
              f"failures={len(result['final_failures'])}")
        if args.sleep and args.method != "lexical":
            time.sleep(args.sleep)
    print(f"Results: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
