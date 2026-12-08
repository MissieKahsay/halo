"""Score a model's test cases for one item, by running every implementation on the cases' arguments.

A case is correct when the reference agrees with it. A mutant is caught when a correct case fails on it. Cases are
data: nothing a model writes is executed. Three numbers come out:

  precision  correct cases / cases (a wrong case would fail correct code in CI)
  kill       mutants caught by correct cases / mutants
  strict     kill if every case is correct, else 0: the share of bugs a suite you could ship would catch

The judged score, and the offline GRPO reward, is strict. `reward`, kill * precision^2, is reported beside it.
"""

from __future__ import annotations

import json
import re

from . import sandbox
from .families import BY_NAME

MAX_REPLY_CHARS = 60_000
MAX_STARTS = 4_000
_DECODER = json.JSONDecoder()
_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def parse_cases(text: str):
    """The last fenced block that parses as a JSON list, else the last top-level JSON list in the text. None if
    neither. Bounded: the reply is cut to its last MAX_REPLY_CHARS and at most MAX_STARTS list openings are tried."""
    if not isinstance(text, str):
        return None
    text = text[-MAX_REPLY_CHARS:]
    for block in reversed(_FENCE.findall(text)):
        try:
            value = json.loads(block)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list):
            return value
    found, pos, tries = None, text.find("["), 0
    while pos != -1 and tries < MAX_STARTS:
        tries += 1
        try:
            value, end = _DECODER.raw_decode(text, pos)
        except (ValueError, RecursionError):
            pos = text.find("[", pos + 1)
            continue
        if isinstance(value, list):
            found = value
        pos = text.find("[", end)
    return found


def _well_formed(case) -> bool:
    if not isinstance(case, dict) or not isinstance(case.get("args"), list):
        return False
    keys = set(case) - {"args"}
    if keys == {"expected"}:
        return True
    return keys == {"raises"} and isinstance(case["raises"], str) and case["raises"].isidentifier()


def same(a, b) -> bool:
    """JSON equality where a bool is never equal to a number (in Python True == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def matches(case: dict, result: dict) -> bool:
    if "raises" in case:
        return result.get("raise") == case["raises"]
    return "ok" in result and same(result["ok"], case["expected"])


def score(item: dict, reply: str, family=None) -> dict:
    family = family or BY_NAME[item["family"]]
    cases = parse_cases(reply)
    empty = {
        "format_ok": False,
        "n_cases": 0,
        "n_correct": 0,
        "n_ambiguous": 0,
        "precision": 0.0,
        "kill": 0.0,
        "strict": 0.0,
        "reward": 0.0,
        "over_budget": False,
    }
    if not cases:
        return empty
    over = len(cases) > item["budget"]
    cases = cases[: item["budget"]]
    usable = [i for i, c in enumerate(cases) if _well_formed(c) and family.valid(item["params"], c["args"])]
    impls = [item["reference"]] + item["variants"] + [m["source"] for m in item["mutants"]]
    runs = sandbox.run(item["entry"], impls, [cases[i]["args"] for i in usable]) if usable else []
    n_var = len(item["variants"])
    correct, ambiguous = [], 0
    for col, i in enumerate(usable):
        ref = runs[0][col]
        if family.invalid_raise and ref.get("raise") == family.invalid_raise:
            continue  # outside the contract the implementations check: the case counts as wrong
        if (
            "timeout" in ref
            or "error" in ref
            or any(json.dumps(v[col], sort_keys=True) != json.dumps(ref, sort_keys=True) for v in runs[1 : 1 + n_var])
        ):
            ambiguous += 1  # the implementations disagree among themselves: the item's fault, not the test's
            continue
        if matches(cases[i], ref):
            correct.append(col)
    counted = len(cases) - ambiguous
    killed = 0
    for m in range(len(item["mutants"])):
        out = runs[1 + n_var + m] if runs else []
        if any(not matches(cases[usable[col]], out[col]) for col in correct):
            killed += 1
    n_mut = max(1, len(item["mutants"]))
    precision = len(correct) / counted if counted else 0.0
    kill = killed / n_mut
    return {
        "format_ok": True,
        "n_cases": len(cases),
        "n_correct": len(correct),
        "n_ambiguous": ambiguous,
        "precision": round(precision, 4),
        "kill": round(kill, 4),
        "strict": round(kill if counted and len(correct) == counted else 0.0, 4),
        "reward": round(kill * precision**2, 4),
        "over_budget": over,
    }
