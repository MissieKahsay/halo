"""Items from functions written elsewhere: the contract opens every implementation and no mutant changes it, a case
outside the contract counts as wrong whatever it expects, and the registered exclusions fire."""

from __future__ import annotations

import ast
import json
import random

import pytest

from testwriter import external, sandbox, score
from testwriter.external import Excluded, Problem, build, plain

PROMPT = '''from typing import List


def clip_sum(xs: List[int], cap: int) -> int:
    """ Sum the values of xs, each first clipped to at most cap.
    >>> clip_sum([1, 5, 2], 3)
    6
    """
'''
SOLUTION = "    return sum(min(x, cap) for x in xs)\n"
CONTRACT = (
    '\n    assert isinstance(xs, list), "invalid inputs" # $_CONTRACT_$\n'
    '    assert isinstance(cap, int) and cap >= 0, "invalid inputs" # $_CONTRACT_$\n'
)
INPUTS = [[[k, k + 3, 2 * k], c] for k in range(-4, 30) for c in (0, 1, 3, 7)]


def row(**over) -> dict:
    base = {
        "task_id": "HumanEval/7",
        "entry_point": "clip_sum",
        "prompt": PROMPT,
        "canonical_solution": SOLUTION,
        "contract": CONTRACT,
        "base_input": [[[1, 5, 2], 3], [(1, 2), 3], [[1], -1]],
        "plus_input": INPUTS,
    }
    return base | over


def _checks(source: str) -> list[str]:
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "clip_sum")
    return [ast.unparse(s) for s in fn.body if isinstance(s, ast.Assert)]


def test_the_contract_opens_every_implementation_and_no_mutant_changes_it():
    item = build(row())
    assert item["id"] == "humaneval-7" and item["family"] == "external" and item["split"] == "external"
    assert item["signature"] == "def clip_sum(xs: List[int], cap: int) -> int"
    assert "Valid inputs pass these checks:\nassert isinstance(xs, list)" in item["doc"]
    assert "$_CONTRACT_$" not in item["doc"] and '"""' not in item["reference"]
    want = _checks(item["reference"])
    assert len(want) == 2
    assert item["mutants"] and all(_checks(m["source"]) == want for m in item["mutants"])


def test_probes_are_plain_and_inside_the_contract():
    p = Problem(row())
    calls = p.inputs(random.Random(0), {}, 240)
    assert [(1, 2), 3] not in calls and [[1, 2], 3] not in calls  # the tuple does not survive JSON
    assert all(c[1] >= 0 for c in calls)  # cap -1 fails the contract
    assert all(plain(c) for c in calls)


def test_a_probe_whose_answer_no_json_case_can_state_is_dropped():
    odd = (
        "    if cap == 7:\n        return {x for x in xs}\n"  # a set: the sandbox would write its repr
        "    if cap == 3:\n        return 10 ** 5000\n"  # past the 4,300 digits Python's JSON writes
        "    return sum(min(x, cap) for x in xs)\n"
    )
    calls = Problem(row(canonical_solution=odd)).inputs(random.Random(0), {}, 240)
    assert calls and {c[1] for c in calls} == {0, 1}


def test_a_problem_the_sandbox_cannot_run_is_left_out(monkeypatch):
    def broken(*_a, **_k):
        raise sandbox.SandboxError("the child failed (exit 1)")

    monkeypatch.setattr(external, "build_item", broken)
    with pytest.raises(Excluded) as exc:
        build(row())
    assert exc.value.args[0] == "sandbox fails"


def test_a_case_outside_the_contract_counts_as_wrong_whatever_it_expects():
    item = build(row())
    witness = json.dumps(item["witness"])
    assert score.score(item, f"```json\n{witness}\n```")["strict"] == 1.0
    for bad in ({"args": [[1], -1], "raises": "AssertionError"}, {"args": [[1], -1], "expected": 0}):
        got = score.score(item, "```json\n" + json.dumps([*item["witness"][:7], bad]) + "\n```")
        assert got["strict"] == 0.0 and got["n_correct"] == got["n_cases"] - 1, bad


def test_exclusions_fire():
    with pytest.raises(Excluded) as exc:
        build(row(canonical_solution="    return sum(min(x, cap) for x in xs) / 2\n"))
    assert exc.value.args[0] == "float answer"
    with pytest.raises(Excluded) as exc:
        build(row(plus_input=INPUTS[:10]))
    assert exc.value.args[0] == "too few probes"
    with pytest.raises(Excluded) as exc:  # HumanEval/23's shape: nothing in `len(xs)` a mutant can change
        build(row(canonical_solution="    return len(xs)\n"))
    assert exc.value.args[0] == "no mutant"
    with pytest.raises(Excluded) as exc:
        build(row(task_id="HumanEval/31"))
    assert exc.value.args[0] == "near the time limit"


def test_plain_is_a_json_round_trip():
    assert plain([1, "a", None, True, 1.5, [2], {"k": 3}])
    assert not plain([(1, 2)]) and not plain([{1, 2}]) and not plain([float("inf")]) and not plain([{1: 2}])
