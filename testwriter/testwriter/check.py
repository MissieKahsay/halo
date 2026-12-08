"""Accept or reject a module of new families before it is registered.

    python -m testwriter.check testwriter.families.numbers

Builds twelve items per family and holds each to the bar in FAMILIES.md. Prints one line per family and every
failure; exits non-zero if any family fails.
"""

from __future__ import annotations

import ast
import importlib
import json
import random
import sys

from .core import Family
from .families import _families
from .generate import FamilyBug, build_item

SEEDS = range(4000, 4012)
JSON_NATIVE = (int, str, bool, type(None))


def _native(v) -> bool:
    if isinstance(v, JSON_NATIVE):
        return True
    if isinstance(v, list | tuple):
        return all(_native(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _native(x) for k, x in v.items())
    return False


def check_family(fam: Family) -> list[str]:
    bad: list[str] = []
    if len(fam.aliases.get(fam.entry, [])) < 3:
        bad.append("fewer than 3 aliases for the entry")
    items = []
    for seed in SEEDS:
        try:
            items.append(build_item(fam, seed))
        except FamilyBug as exc:
            bad.append(f"seed {seed}: {str(exc)[:400]}")
    if not items:
        return bad
    if json.dumps(build_item(fam, SEEDS[0])) != json.dumps(items[0]):
        bad.append("not deterministic: the same seed gave a different item")
    if len({it["doc"] for it in items}) < 2:
        bad.append("parameters never change the contract across 12 seeds")
    n_mut = [len(it["mutants"]) for it in items]
    n_mis = [sum(m["name"].startswith("misread:") for m in it["mutants"]) for it in items]
    if sum(n_mut) / len(n_mut) < 6 or min(n_mut) < 4:
        bad.append(f"too few mutants survive: mean {sum(n_mut) / len(n_mut):.1f}, min {min(n_mut)}")
    if sum(n_mis) / len(n_mis) < 2:
        bad.append(f"too few misreadings survive: mean {sum(n_mis) / len(n_mis):.1f}")
    for it in items:
        doc = it["doc"]
        if not 120 <= len(doc) <= 1400:
            bad.append(f"{it['id']}: doc length {len(doc)} outside 120..1400")
        try:
            ast.parse(it["signature"] + ":\n    pass\n")
        except SyntaxError:
            bad.append(f"{it['id']}: signature does not parse: {it['signature']}")
        ns: dict = {}
        exec(compile(it["reference"], "<ref>", "exec"), ns)  # noqa: S102 - our own generated reference
        fn = ns[it["entry"]]
        rng = random.Random(it["seed"])
        raised = set()
        p = it["params"]
        for args in [a for a in fam.inputs(rng, p, 120) if fam.valid(p, a)]:
            try:
                out = fn(*json.loads(json.dumps(args)))
            except Exception as exc:  # noqa: BLE001
                raised.add(type(exc).__name__)
                continue
            if not _native(out) or isinstance(out, float):
                bad.append(f"{it['id']}: reference returns a non-JSON value {out!r} for {args}")
                break
        for name in raised:
            if name not in doc:
                bad.append(f"{it['id']}: the reference raises {name}, which the doc never names")
        if any(not fam.valid(p, json.loads(json.dumps(c["args"]))) for c in it["witness"]):
            bad.append(f"{it['id']}: a witness case is not valid after a JSON round trip")
    return bad


def main(argv: list[str] | None = None) -> None:
    names = argv if argv is not None else sys.argv[1:]
    failed = 0
    for module_name in names:
        module = importlib.import_module(module_name)
        for fam in _families(module):
            bad = check_family(fam)
            items = [build_item(fam, s) for s in SEEDS[:3]] if not bad else []
            stats = (
                (
                    f"mutants {sum(len(i['mutants']) for i in items) / 3:.1f}  "
                    f"witness {sum(len(i['witness']) for i in items) / 3:.1f}"
                )
                if items
                else ""
            )
            print(f"{'PASS' if not bad else 'FAIL'}  {fam.name:24s} {stats}")
            for line in bad[:8]:
                print("      ", line)
            failed += bool(bad)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
