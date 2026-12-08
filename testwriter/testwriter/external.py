"""Items from functions someone else wrote: EvalPlus's HumanEval+, under rules fixed before any item was built.

    python -m testwriter.external --source HumanEvalPlus-v0.1.10.jsonl.gz --out external.jsonl

One item per problem, made by generate.build_item from the problem's own solution, contract and inputs. The
contract's asserts open every implementation and no mutant changes them, so an input outside the contract raises
AssertionError everywhere: it never catches a bug, and a case on it counts as wrong (score.py). A probe is dropped when
its answer cannot be written in a JSON case (a set, an integer past Python's 4,300-digit limit). A problem is left
out, with its reason printed, when a probe's answer is or holds a float (the scorer compares exactly), when fewer
than 20 probe inputs are left, when no mutant is kept, when the witness does not score 1.0, when the sandbox
cannot return an implementation's output, or when it is one of the four in NEAR_LIMIT.
"""

from __future__ import annotations

import argparse
import ast
import copy
import gzip
import json
import math
import os
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor

from . import sandbox
from .core import Contracted
from .generate import FamilyBug, NoMutant, build_item

SEED0 = 4_000_000
MIN_PROBE = 20
MARK = "# $_CONTRACT_$"
# Measured before any model ran: in these problems the reference or a kept mutant takes between 0.05 s and 3 s on
# some probe (one mutant of /31 took 0.34 s on one pass and 2.9 s on another), so a host's load can change which
# mutants time out under the sandbox's 0.5 s timer, at building and at scoring. Named here, not measured at each
# build, so that leaving them out does not itself depend on the host. In the other problems no call took 0.05 s.
NEAR_LIMIT = frozenset({"HumanEval/15", "HumanEval/31", "HumanEval/36", "HumanEval/59"})
KIND = "_answer_kind_"
# Called in the sandbox in place of the entry: what kinds of value the reference's answer holds, none of them a value
# a JSON case could not state ("big": an integer past the 4,300 digits Python's JSON writes; "other": anything the
# sandbox would write as its repr, such as a set).
_KIND_SOURCE = """
_BIG_ = 10 ** 4300


def {kind}(*args):
    seen = set()

    def walk(v):
        if v is None or isinstance(v, bool | str):
            return
        if isinstance(v, int):
            if abs(v) >= _BIG_:
                seen.add("big")
        elif isinstance(v, float):
            seen.add("float")
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, bool) or not isinstance(k, str | int):
                    seen.add("other")
                walk(x)
        else:
            seen.add("other")

    walk({entry}(*args))
    return sorted(seen)
"""


class Excluded(Exception):
    """The problem is left out under one of the registered rules: Excluded(rule, detail)."""


def plain(v) -> bool:
    """v survives a JSON round trip with the same value and the same type."""
    if v is None or isinstance(v, bool | int | str):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, list):
        return all(plain(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and plain(x) for k, x in v.items())
    return False


def has_float(v) -> bool:
    if isinstance(v, float):
        return True
    if isinstance(v, list):
        return any(has_float(x) for x in v)
    if isinstance(v, dict):
        return any(has_float(x) for x in v.values())
    return False


def _entry(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


class Problem(Contracted):
    """One HumanEval+ problem as a family with no parameters."""

    def __init__(self, row: dict):
        self.task, self.entry, self.row = row["task_id"], row["entry_point"], row
        tree = ast.parse(row["prompt"] + row["canonical_solution"])
        fn = _entry(tree, self.entry)
        self._doc = ast.get_docstring(fn, clean=True) or ""
        head = fn.body[0]
        if isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant) and isinstance(head.value.value, str):
            fn.body = fn.body[1:]
        returns = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
        self._signature = f"def {self.entry}({ast.unparse(fn.args)}){returns}"
        lines = [line.split(MARK)[0].rstrip() for line in row["contract"].splitlines() if line.strip()]
        self._checks = textwrap.dedent("\n".join(lines)).strip()
        self._contract = ast.parse(self._checks).body if self._checks else []
        self._bare = ast.unparse(tree) + "\n"
        args = ", ".join(a.arg for a in fn.args.args)
        self._checker = self._with_contract(f"def {self.entry}({args}):\n    return None\n")

    def _with_contract(self, source: str) -> str:
        tree = ast.parse(source)
        fn = _entry(tree, self.entry)
        fn.body = copy.deepcopy(self._contract) + fn.body
        return ast.unparse(tree) + "\n"

    def sample_params(self, rng):
        return {}

    def signature(self, p):
        return self._signature

    def doc(self, p):
        return self._doc + (f"\nValid inputs pass these checks:\n{self._checks}" if self._checks else "")

    def reference(self, p):
        return self._with_contract(self._bare)

    def mutants(self, p, ref, make):
        return [(name, self._with_contract(source)) for name, source in make(self._bare)]

    def inputs(self, rng, p, n):
        calls = [a for a in self.row["base_input"] + self.row["plus_input"] if isinstance(a, list) and plain(a)]
        valid = sandbox.run(self.entry, [self._checker], calls)[0] if calls else []
        calls = [a for a, r in zip(calls, valid, strict=True) if "ok" in r]
        probe = self.reference(p) + _KIND_SOURCE.format(kind=KIND, entry=self.entry)
        kinds = sandbox.run(KIND, [probe], calls)[0] if calls else []
        kept = [(a, r.get("ok", [])) for a, r in zip(calls, kinds, strict=True) if "raise" in r or _stated(r)]
        if len(kept) > n:
            kept = rng.sample(kept, n)
        if any("float" in k for _, k in kept):
            raise Excluded("float answer", "a probe's answer is or holds a float")
        if len(kept) < MIN_PROBE:
            raise Excluded("too few probes", f"{len(kept)} probe inputs, fewer than {MIN_PROBE}")
        return [a for a, _ in kept]


def _stated(r: dict) -> bool:
    """The reference answered, with a value a JSON case can state."""
    return "ok" in r and not {"big", "other"} & set(r["ok"])


def build(row: dict) -> dict:
    """The item for one problem, or Excluded with the rule that leaves it out."""
    n = int(row["task_id"].split("/")[1])
    if row["task_id"] in NEAR_LIMIT:
        raise Excluded("near the time limit", "a call took between 0.05 s and 3 s when measured")
    try:
        item = build_item(Problem(row), SEED0 + n, rename=False)
    except NoMutant as exc:
        raise Excluded("no mutant", str(exc)) from exc
    except FamilyBug as exc:
        raise Excluded("witness or reference fails", str(exc)) from exc
    except sandbox.SandboxError as exc:
        raise Excluded("sandbox fails", str(exc)[-300:]) from exc
    return item | {"id": f"humaneval-{n}", "source": row["task_id"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="HumanEvalPlus jsonl.gz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with gzip.open(args.source, "rt") as f:
        rows = [json.loads(line) for line in f]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as ex:
        built = list(ex.map(_attempt, rows))
    items = [it for it in built if "id" in it]
    left_out = {row["task_id"]: it["excluded"] for row, it in zip(rows, built, strict=True) if "excluded" in it}
    with open(args.out, "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    reasons: dict[str, int] = {}
    for rule, _ in left_out.values():
        reasons[rule] = reasons.get(rule, 0) + 1
    print(json.dumps({"problems": len(rows), "items": len(items), "left_out": reasons}, indent=1))
    for task, (rule, detail) in left_out.items():
        print(f"{task}: {rule}: {detail}", file=sys.stderr)


def _attempt(row: dict) -> dict:
    try:
        return build(row)
    except Excluded as exc:
        return {"excluded": list(exc.args)}


if __name__ == "__main__":
    main()
