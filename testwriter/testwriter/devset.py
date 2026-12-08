"""Build the dev set: held-out items from dev's seed range whose prompt appears neither in test nor earlier in dev.

    python -m testwriter.devset --test runs/sets/test.jsonl --out runs/sets/dev.jsonl

A family varies its contract over a few variants, so two seeds often give the same prompt. Dev chooses between
candidates, and choosing on test's own prompts would leak test into selection. So dev scans items 2,000,000 + k for
k < 4,400 in the generator's order, 400 per held-out family. It keeps an item when its user prompt is new: in no
test item, in no item already kept. It stops a family at 20. A family whose prompts test already holds gives fewer,
or none.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import generate, prompt

SEED0, SCAN, PER_FAMILY = 2_000_000, 4_400, 20


def user_prompt(item: dict) -> str:
    return prompt.messages(item)[-1]["content"]


def build(test_items: list[dict], seed0: int = SEED0, scan: int = SCAN, per_family: int = PER_FAMILY) -> list[dict]:
    taken = {user_prompt(i) for i in test_items}
    kept, count = [], Counter()
    for item in generate.generate("heldout", seed0, scan):
        p = user_prompt(item)
        if p in taken or count[item["family"]] >= per_family:
            continue
        taken.add(p)
        count[item["family"]] += 1
        kept.append(item)
    return kept


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", required=True, help="the registered test set")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    test = [json.loads(x) for x in Path(args.test).read_text().splitlines() if x.strip()]
    items = build(test)
    text = "".join(json.dumps(i) + "\n" for i in items)
    Path(args.out).write_text(text)
    per = Counter(i["family"] for i in items)
    print(f"{len(items)} items, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    for fam in sorted({i["family"] for i in test}):
        print(f"  {fam:18} {per.get(fam, 0)}")


if __name__ == "__main__":
    main()
