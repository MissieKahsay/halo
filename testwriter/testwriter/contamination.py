"""Check training rows against the eval items for exact and near-duplicate overlap, as the judges will.

    python -m testwriter.contamination --rows runs/sft/rows.jsonl \\
        --items runs/sets/test.jsonl runs/sets/dev.jsonl [fresh.jsonl] --out runs/sft/contamination.json

Exit 1 on any hit. Standard library only, like the scorer.

What is compared. An eval item is the part of its prompt that belongs to it alone: the signature and the
contract. The rest of the prompt is the same template for every item. A training row is compared through two
texts:
- its prompt's signature and contract;
- that plus the assistant's final reply, or with --with-reasoning its reasoning too.

The checks:
- **exact**: the same normalised signature and contract: lowercased, whitespace collapsed, digits kept.
- **ngram13**: the share of an eval item's 13-word shingles found in the row's text (containment), computed
  exactly for every pair through an inverted index on the eval shingles.
- **jaccard**: near-duplicate prompts that survive small edits: the Jaccard similarity of the two prompts' sets of
  5-word shingles, computed exactly for every pair that shares a shingle, through an inverted index on the eval
  shingles. A pair that shares none has Jaccard 0.
- **structural**: no row comes from a held-out family, and no row's item id or item seed belongs to an eval item.

Thresholds and the natural similarity behind them. These were measured 2026-12-04 on the registered sets, every
pair brute force. Pseudo-rows were made from the items' own prompts.

| Rows vs items | Families | exact pairs | ngram13 containment, largest per row | Jaccard (5-word), largest per row |
|---|---|---|---|---|
| train-0 (1,000) vs test + dev (462) | disjoint (the real case) | 0 | max 0.000 | max 0.038, median 0.005 |
| train-0 vs train-1 (1,000) | the same 31 | 1,064 | max 1.000, median 1.000 | max 1.000, median 1.000 |
| dev (165) vs test (297) | the same 11 held-out | 5 | max 1.000, median 0.980 | max 1.000, median 0.964 |

Dev's 5 exact pairs are mask_digits contracts that differ only in the mask character ('#' or '*'), which
normalisation drops: it keeps words only. No dev prompt is a test prompt (testwriter.devset).

Two items of one family, from different seeds, often have the very same signature and contract: a family's
parameters take few values. So no text measure can tell same-family items apart. The family boundary is held by
the structural check, which fails any held-out family whatever its text.

The text checks guard the boundary's other side. Eval content must not reach training rows by any other road: a
teacher quoting a contract, or rows from another source. Across disjoint families the generator's own overlap
peaks at 0.000 (13-grams) and 0.038 (Jaccard), so NGRAM13 = 0.5 and JACCARD = 0.5 sit far above that noise.
Both are still met by a copy: a pasted contract keeps containment 1.0, and a contract with three words changed
keeps a Jaccard near 0.65 (tests/test_contamination.py).

`max_seen` reports the largest score of each measure over every pair, hit or not: a pair it does not name shares no
13-gram, or no 5-word shingle, and scores 0. Scores are kept unrounded in the report, so a number stated from one can be
rounded against us; the printout rounds them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from . import prompt
from .families import split_of

NGRAM, SHINGLE = 13, 5
NGRAM13 = 0.5  # containment of an eval item's 13-word shingles in a row's text
JACCARD = 0.5  # Jaccard of 5-word shingle sets between prompts
_SPECIFIC = re.compile(r"```python\n(.*?)\n```\s*Contract: (.*?)\n\nYour tests will be run", re.DOTALL)


def specific(user_text: str) -> str:
    """The signature and contract of a prompt; the whole text if it is not in the task's template."""
    m = _SPECIFIC.search(user_text)
    return f"{m.group(1)}\n{m.group(2)}" if m else user_text


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def normalised(text: str) -> str:
    return " ".join(tokens(text))


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def shingles(text: str, n: int) -> set[int]:
    t = tokens(text)
    if len(t) < n:
        return {_h(" ".join(t))} if t else set()
    return {_h(" ".join(t[i : i + n])) for i in range(len(t) - n + 1)}


def _row_texts(row: dict, with_reasoning: bool) -> tuple[str, str]:
    """A row's prompt text, and that with its replies. An SFT row holds one chat in `messages`; an offline-GRPO
    group holds its prompt in `prompt` and its replies in `completions`. A row with no user prompt is an error, never
    a pass: an empty prompt matches nothing."""
    msgs = row.get("messages") or row.get("prompt") or []
    user = next((m.get("content") or "" for m in msgs if m.get("role") == "user"), "")
    if not user.strip():
        raise ValueError(f"row has no user prompt to check (keys: {sorted(row)})")
    asst = [m for m in msgs if m.get("role") == "assistant"]
    asst += [m for c in row.get("completions") or [] for m in c if m.get("role") == "assistant"]
    extra = " ".join(
        (m.get("content") or "") + (" " + (m.get("thinking") or "") if with_reasoning else "") for m in asst
    )
    p = specific(user)
    return p, f"{p}\n{extra}"


def check(rows: list[dict], items: list[tuple[str, dict]], with_reasoning: bool = False) -> dict:
    """Every hit, and the largest overlap seen on each measure, hit or not."""
    hits: list[dict] = []
    evals = []
    by_exact, by_shingle, by_s5 = {}, defaultdict(list), defaultdict(list)
    ids, seeds = {}, {}
    for k, (source, it) in enumerate(items):
        text = specific(prompt.messages(it)[1]["content"])
        s13, s5 = shingles(text, NGRAM), shingles(text, SHINGLE)
        evals.append({"id": it["id"], "file": source, "s13": s13, "s5": s5})
        by_exact.setdefault(normalised(text), k)
        for x in s13:
            by_shingle[x].append(k)
        for x in s5:
            by_s5[x].append(k)
        ids[it["id"]] = k
        seeds[int(it["seed"])] = k
    top = {"ngram13": (0.0, None), "jaccard": (0.0, None)}
    for n, row in enumerate(rows):
        meta = row.get("meta") or {}
        where = {"row": n, "row_item": meta.get("item")}
        fam = meta.get("family")
        if fam and split_of(fam) != "train":
            hits.append({"kind": "structural", **where, "why": f"family {fam} is held out"})
        if meta.get("item") in ids:
            hits.append({"kind": "structural", **where, "eval": meta["item"], "why": "item id is an eval item"})
        if meta.get("item_seed") is not None and int(meta["item_seed"]) in seeds:
            e = evals[seeds[int(meta["item_seed"])]]
            hits.append({"kind": "structural", **where, "eval": e["id"], "why": "item seed is an eval item's seed"})
        p, full = _row_texts(row, with_reasoning)
        k = by_exact.get(normalised(p))
        if k is not None:
            hits.append({"kind": "exact", **where, "eval": evals[k]["id"], "file": evals[k]["file"], "score": 1.0})
        shared = defaultdict(int)
        for x in shingles(full, NGRAM):
            for e in by_shingle.get(x, ()):
                shared[e] += 1
        for e, c in shared.items():
            score = c / len(evals[e]["s13"])
            if score > top["ngram13"][0]:
                top["ngram13"] = (score, {"row": n, "eval": evals[e]["id"]})
            if score >= NGRAM13:
                hits.append(
                    {
                        "kind": "ngram13",
                        **where,
                        "eval": evals[e]["id"],
                        "file": evals[e]["file"],
                        "score": score,
                    }
                )
        s5 = shingles(p, SHINGLE)
        common = defaultdict(int)
        for x in s5:
            for e in by_s5.get(x, ()):
                common[e] += 1
        for e, c in common.items():
            j = c / (len(s5) + len(evals[e]["s5"]) - c)
            if j > top["jaccard"][0]:
                top["jaccard"] = (j, {"row": n, "eval": evals[e]["id"]})
            if j >= JACCARD:
                hits.append(
                    {
                        "kind": "jaccard",
                        **where,
                        "eval": evals[e]["id"],
                        "file": evals[e]["file"],
                        "score": j,
                    }
                )
    return {
        "rows": len(rows),
        "items": len(items),
        "with_reasoning": with_reasoning,
        "thresholds": {
            "ngram13_containment": NGRAM13,
            "jaccard": JACCARD,
            "jaccard_shingle_words": SHINGLE,
        },
        "max_seen": {k: {"score": v[0], "at": v[1]} for k, v in top.items()},
        "hits_by_kind": {k: sum(h["kind"] == k for h in hits) for k in ("exact", "ngram13", "jaccard", "structural")},
        "hits": hits,
    }


def _jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="SFT rows or GRPO groups (testwriter.sft's output)")
    ap.add_argument("--items", nargs="+", required=True, help="eval item files: test, dev, fresh")
    ap.add_argument("--with-reasoning", action="store_true", help="also search the assistant's reasoning")
    ap.add_argument("--out", help="the full report as JSON")
    args = ap.parse_args(argv)
    rows = _jsonl(args.rows)
    items = [(p, it) for p in args.items for it in _jsonl(p)]
    rep = check(rows, items, args.with_reasoning)
    rep["files"] = {
        "rows": args.rows,
        "items": args.items,
        "sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [args.rows, *args.items]},
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(
        f"{rep['rows']} rows against {rep['items']} eval items{' (reasoning included)' if args.with_reasoning else ''}"
    )
    for k, v in rep["max_seen"].items():
        print(f"  largest {k}: {round(v['score'], 4)} at {v['at']}")
    print(f"  hits: {rep['hits_by_kind']}")
    for h in rep["hits"][:10]:
        print("  HIT", h)
    return 1 if rep["hits"] else 0


if __name__ == "__main__":
    sys.exit(main())
