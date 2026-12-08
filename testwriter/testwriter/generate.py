"""Make items: a contract the model reads, and the implementations its tests are run against.

    python -m testwriter.generate --split heldout --seed 10000000 --n 200 --out fresh.jsonl

The same seed always gives the same items. Every implementation is checked by running it before it is used:
correct variants must agree with the reference on every probe input, and each kept mutant must differ from it
on at least one, so no item asks a test to catch a bug that is not there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys

from . import mutate, sandbox, score, surface
from .families import FAMILIES, split_of

N_PROBE = 240
MAX_MUTANTS = 10
BUDGET = 8


class FamilyBug(RuntimeError):
    """A family's own implementations disagree: the family is wrong, not the item."""


class NoMutant(FamilyBug):
    """No mutant behaves differently from the reference on any probe input, so no test could be asked to catch one."""


def _same(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def build_item(family, seed: int, max_mutants: int = MAX_MUTANTS, hard: float = 0.5, rename: bool = True) -> dict:
    rng = random.Random(seed)
    p = family.sample_params(rng)
    ref = family.reference(p)
    variants = family.variants(p)
    misread = family.misreadings(p)
    for name, source in misread:
        if source == ref:
            raise FamilyBug(f"{family.name} {p}: misreading {name} is the reference unchanged (its edit missed)")
    generated = family.mutants(p, ref, mutate.mutants)
    calls = [a for a in family.inputs(rng, p, N_PROBE) if family.valid(p, a)]
    sources = [ref] + variants + [s for _, s in misread] + [s for _, s in generated]
    results = sandbox.run(family.entry, sources, calls)
    ref_out = results[0]
    if any("timeout" in r or "error" in r for r in ref_out):
        raise FamilyBug(f"{family.name} {p}: the reference times out or fails to load")
    for k, out in enumerate(results[1 : 1 + len(variants)]):
        bad = [i for i, (x, y) in enumerate(zip(out, ref_out, strict=False)) if not _same(x, y)]
        if bad:
            raise FamilyBug(
                f"{family.name} {p}: variant {k} disagrees with the reference on {calls[bad[0]]}: "
                f"{out[bad[0]]} != {ref_out[bad[0]]}"
            )
    named = [("misread:" + n, s) for n, s in misread] + list(generated)
    candidates, signatures = [], set()
    for (name, source), out in zip(named, results[1 + len(variants) :], strict=False):
        if out and "error" in out[0]:
            continue
        diff = [i for i, (x, y) in enumerate(zip(out, ref_out, strict=False)) if not _same(x, y)]
        if not diff:
            continue  # equivalent on every probe input: not a bug a test could be asked to catch
        sig = hashlib.sha1(json.dumps(out, sort_keys=True).encode()).hexdigest()
        if sig in signatures:
            continue  # behaves exactly like a mutant already kept
        signatures.add(sig)
        candidates.append(
            {"name": name, "source": source, "p_kill": round(len(diff) / len(calls), 4), "_diff": set(diff)}
        )
    # Keep every misreading, then fill with generated mutants, a share `hard` of them subtle (caught by few inputs).
    chosen = [c for c in candidates if c["name"].startswith("misread:")][:max_mutants]
    rest = [c for c in candidates if not c["name"].startswith("misread:")]
    rng.shuffle(rest)
    subtle = sorted([c for c in rest if c["p_kill"] < 0.1], key=lambda c: c["p_kill"])
    plain = [c for c in rest if c["p_kill"] >= 0.1]
    room = max_mutants - len(chosen)
    n_subtle = min(len(subtle), round(room * hard))
    chosen += subtle[:n_subtle] + plain[: room - n_subtle]
    chosen += subtle[n_subtle : n_subtle + (max_mutants - len(chosen))]
    if not chosen:
        raise NoMutant(f"{family.name} {p}: no mutant differs from the reference on a probe input")
    witness, chosen = _witness(chosen, calls, ref_out)
    item = {
        "id": f"{family.name}-{seed}",
        "family": family.name,
        "split": split_of(family.name),
        "seed": seed,
        "params": p,
        "entry": family.entry,
        "signature": family.signature(p),
        "doc": family.contract(p),
        "budget": BUDGET,
        "reference": ref,
        "variants": variants,
        "mutants": chosen,
        "witness": witness,
        "n_probe": len(calls),
        "n_candidates": len(candidates),
    }
    if rename:
        names = surface.choose(
            family.aliases, [ref] + variants + [m["source"] for m in chosen], random.Random(f"{seed}-names")
        )
        item = surface.apply(item, names)
    check = score.score(item, "```json\n" + json.dumps(witness) + "\n```", family)
    if check["strict"] != 1.0:
        raise FamilyBug(f"{item['id']}: the witness scores {check} after renaming {item.get('names')}")
    return item


def _witness(chosen: list[dict], calls: list, ref_out: list[dict]) -> tuple[list[dict], list[dict]]:
    """A suite of at most BUDGET cases, built from the reference's own answers, that catches every kept mutant.

    Greedy cover over the probe inputs. A mutant no budget-sized suite catches is dropped, so every item can be
    solved in full: its best strict score is 1.0, and the witness proves it."""
    left = set(range(len(chosen)))
    picks = []
    while left and len(picks) < BUDGET:
        best = max(range(len(calls)), key=lambda i: (sum(i in chosen[m]["_diff"] for m in left), -i))
        caught = {m for m in left if best in chosen[m]["_diff"]}
        if not caught:
            break
        picks.append(best)
        left -= caught
    kept = [{k: v for k, v in c.items() if k != "_diff"} for m, c in enumerate(chosen) if m not in left]
    witness = []
    for i in picks:
        out = ref_out[i]
        witness.append(
            {"args": calls[i], "raises": out["raise"]} if "raise" in out else {"args": calls[i], "expected": out["ok"]}
        )
    return witness, kept


def generate(split: str, seed: int, n: int, families: list[str] | None = None) -> list[dict]:
    names = sorted(families or [f for f in FAMILIES if split_of(f) == split])
    if not names:
        raise SystemExit(f"no families in split {split}")
    items = []
    for k in range(n):
        family = FAMILIES[names[k % len(names)]]
        items.append(build_item(family, seed + k))
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["train", "heldout"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--out", default="-")
    args = ap.parse_args(argv)
    items = generate(args.split, args.seed, args.n, args.families)
    out = sys.stdout if args.out == "-" else open(args.out, "w")  # noqa: SIM115
    for item in items:
        out.write(json.dumps(item) + "\n")
    if out is not sys.stdout:
        out.close()


if __name__ == "__main__":
    main()
