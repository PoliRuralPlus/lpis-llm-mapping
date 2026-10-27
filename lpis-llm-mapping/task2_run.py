"""Task 2, step 2: map national crop labels to HCAT3 classes.

Methods
    lexical    string similarity between the EuroCrops English translation and
               HCAT3 names (no LLM; a "translate, then match" baseline)
    single     one LLM call per batch of labels, with the full HCAT3 list
    retrieve   multilingual embeddings pick the top-k HCAT3 candidates per
               label, then the LLM chooses among them

By default the model sees only the national code and the original-language
label. --with-translation also shows the EuroCrops English translation.

Output: results/task2/<method>__<model>[__translated].jsonl, one line per label.

Usage:
    python task2_run.py --method lexical
    python task2_run.py --method single --env-file .env.modelA
    python task2_run.py --method retrieve --env-file .env.modelA --k 15
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import sys
import time

from common import (
    DATA_DIR, RESULTS_DIR, append_jsonl, extract_json, load_env_file,
    read_jsonl, slug,
)

NONE_LABEL = "none"

PROMPT = """You map national crop labels from EU agricultural parcel declarations \
to the Hierarchical Crop and Agriculture Taxonomy (HCAT3).

{candidates_block}

For each label below choose exactly one HCAT3 class name from {which}. \
Prefer the most specific class that is correct; use a more general class when \
the label is general. Answer "{none}" only if no class fits at all.

LABELS
{labels}

Answer ONLY with a JSON array, one object per label, in the same order:
[{{"item_id": "...", "hcat3": "<class name>"}}, ...]"""


def load_items() -> list[dict]:
    path = DATA_DIR / "task2" / "items.csv"
    if not path.exists():
        raise SystemExit("Run task2_build.py first.")
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_hcat() -> dict[str, str]:
    with (DATA_DIR / "task2" / "hcat3.csv").open(encoding="utf-8") as handle:
        return {r["HCAT3_name"]: r["HCAT3_code"] for r in csv.DictReader(handle)}


def readable(name: str) -> str:
    return name.replace("_", " ")


def label_line(item: dict, with_translation: bool) -> dict:
    line = {"item_id": item["item_id"], "country": item["country"],
            "language": item["language"], "code": item["original_code"],
            "label": item["original_name"]}
    if with_translation:
        line["english"] = item["eurocrops_translation"]
    return line


# ── Methods ───────────────────────────────────────────────────────────────────

def lexical(items: list[dict], hcat: dict[str, str]) -> dict[str, str]:
    names = list(hcat)
    out = {}
    for item in items:
        query = (item["eurocrops_translation"] or item["original_name"]).lower()
        best = max(names, key=lambda n: difflib.SequenceMatcher(None, query, readable(n)).ratio())
        out[item["item_id"]] = best
    return out


def ask_batch(lines: list[dict], candidates_block: str, which: str) -> tuple[dict[str, str], str]:
    from common import call_llm

    prompt = PROMPT.format(
        candidates_block=candidates_block, which=which, none=NONE_LABEL,
        labels="\n".join(json.dumps(l, ensure_ascii=False) for l in lines),
    )
    raw = call_llm(prompt)
    try:
        parsed = extract_json(raw)
    except ValueError:
        return {}, raw
    answers = {}
    for entry in parsed if isinstance(parsed, list) else []:
        if isinstance(entry, dict) and entry.get("item_id"):
            answers[str(entry["item_id"])] = str(entry.get("hcat3", "")).strip()
    return answers, raw


def topk_candidates(items: list[dict], hcat: dict[str, str], k: int) -> dict[str, list[str]]:
    import numpy as np

    from common import embed

    from common import embedding_model_name

    names = list(hcat)
    # Cache per embedding model, so different back-ends never share vectors.
    cache = DATA_DIR / "task2" / f"hcat3_embeddings__{slug(embedding_model_name())}.npy"
    queries = embed([f"{i['original_name']} ({i['language']} crop label)" for i in items],
                    task_type="RETRIEVAL_QUERY")
    doc = np.load(cache) if cache.exists() else None
    if doc is None or doc.shape != (len(names), queries.shape[1]):
        doc = embed([readable(n) for n in names], task_type="RETRIEVAL_DOCUMENT")
        np.save(cache, doc)
    doc = doc / np.linalg.norm(doc, axis=1, keepdims=True)
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    sims = queries @ doc.T
    out = {}
    for row, item in zip(sims, items):
        out[item["item_id"]] = [names[j] for j in np.argsort(-row)[:k]]
    return out


def load_or_build_candidates(items: list[dict], hcat: dict[str, str], k: int) -> dict[str, list[str]]:
    """Top-k candidates per label, computed once and shared by every LLM.

    Using the same retriever output for all models isolates the effect of the
    LLM. The file shipped with the paper was built with qwen3-embedding-4b;
    delete it only if you want to rebuild the candidates.
    """
    import json as _json

    path = DATA_DIR / "task2" / f"candidates_k{k}.json"
    cached = _json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [i for i in items if i["item_id"] not in cached]
    if missing:
        print(f"Embedding {len(missing)} labels to build {path.name} ...")
        cached.update(topk_candidates(missing, hcat, k))
        path.write_text(_json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    return cached


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["lexical", "single", "retrieve"], required=True)
    parser.add_argument("--env-file", help="dotenv file selecting the LLM provider and model")
    parser.add_argument("--batch", type=int, default=20, help="labels per LLM call")
    parser.add_argument("--k", type=int, default=15, help="candidates per label (retrieve)")
    parser.add_argument("--with-translation", action="store_true",
                        help="also show the EuroCrops English translation")
    parser.add_argument("--countries", help="restrict to these country keys")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="seconds to wait between LLM calls (provider rate limits)")
    args = parser.parse_args()

    load_env_file(args.env_file)
    items = load_items()
    if args.countries:
        keep = set(args.countries.split(","))
        items = [i for i in items if i["country"] in keep]
    hcat = load_hcat()

    model = "none" if args.method == "lexical" else __import__("common").model_name()
    suffix = "__translated" if args.with_translation else ""
    out_path = RESULTS_DIR / "task2" / f"{args.method}__{slug(model)}{suffix}.jsonl"
    done = {r["item_id"] for r in read_jsonl(out_path)}
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{len(todo)} labels to map ({len(done)} already done) -> {out_path}")

    def record(item: dict, predicted: str, extra: dict | None = None) -> None:
        code = hcat.get(predicted, "")
        append_jsonl(out_path, {
            "item_id": item["item_id"], "country": item["country"],
            "method": args.method, "model": model,
            "with_translation": args.with_translation,
            "predicted_name": predicted, "predicted_code": code,
            "valid_class": bool(code) or predicted == NONE_LABEL,
            **(extra or {}),
        })

    if args.method == "lexical":
        for item in todo:
            record(item, lexical([item], hcat)[item["item_id"]])
        return 0

    candidates = load_or_build_candidates(items, hcat, args.k) if args.method == "retrieve" else None
    full_block = "HCAT3 CLASSES\n" + "\n".join(hcat)
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        lines = [label_line(i, args.with_translation) for i in batch]
        if candidates is not None:
            for line in lines:
                line["candidates"] = candidates[line["item_id"]]
            block, which = "Each label comes with its own candidate HCAT3 classes.", "its candidates"
        else:
            block, which = full_block, "the HCAT3 CLASSES list"
        t0 = time.monotonic()
        try:
            answers, raw = ask_batch(lines, block, which)
        except Exception as exc:  # noqa: BLE001 - provider failure; resume later
            print(f"[fail] batch at {start}: {exc}. Re-run to resume.")
            return 1
        for item in batch:
            extra = {"raw_batch_reply": raw[:2000]} if item is batch[0] else {}
            if candidates is not None:
                extra["candidates"] = candidates[item["item_id"]]
            record(item, answers.get(item["item_id"], ""), extra)
        print(f"[done] {start + len(batch)}/{len(todo)} ({time.monotonic() - t0:.1f} s)")
        if args.sleep:
            time.sleep(args.sleep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
