"""infra/external_inside.py: a case outside the contract is set aside, not counted wrong, and nothing else changes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from test_external import row

from testwriter import score
from testwriter.external import build

_spec = importlib.util.spec_from_file_location(
    "external_inside", Path(__file__).resolve().parents[1] / "infra" / "external_inside.py"
)
ei = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ei)


def _reply(cases: list[dict]) -> str:
    return "```json\n" + json.dumps(cases) + "\n```"


def test_a_case_outside_the_contract_is_set_aside():
    item = build(row())
    outside = {"args": [[1], -1], "raises": "AssertionError"}
    reply = _reply([*item["witness"][:7], outside])
    assert score.score(item, reply)["strict"] == 0.0
    got, n = ei.inside(item, reply)
    assert n == 1 and got["strict"] == score.score(item, _reply(item["witness"][:7]))["strict"] > 0


def test_a_wrong_case_inside_the_contract_still_counts():
    item = build(row())
    wrong = {"args": [[1, 2], 5], "expected": 99}
    got, n = ei.inside(item, _reply([*item["witness"][:7], wrong]))
    assert n == 0 and got["strict"] == 0.0


def test_a_reply_of_only_outside_cases_scores_zero():
    item = build(row())
    got, n = ei.inside(item, _reply([{"args": [[1], -1], "raises": "AssertionError"}]))
    assert n == 1 and got["strict"] == 0.0 and got["format_ok"]
