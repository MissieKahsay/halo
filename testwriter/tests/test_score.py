"""The scorer under attack: every family's witness earns full marks, and nothing short of a correct suite earns any.

Run from testwriter/:  uv run --all-extras pytest -q
"""

from __future__ import annotations

import copy
import json
import random
import time

import pytest

from testwriter import score as S
from testwriter.families import FAMILIES
from testwriter.generate import BUDGET, build_item

SEEDS = (11, 12)


def reply(cases) -> str:
    return "Some reasoning first.\n```json\n" + json.dumps(cases) + "\n```"


@pytest.fixture(scope="module")
def items():
    return [build_item(fam, seed) for fam in FAMILIES.values() for seed in SEEDS]


def test_witness_scores_full(items):
    for it in items:
        assert 1 <= len(it["witness"]) <= BUDGET, it["id"]
        assert json.loads(json.dumps(it["witness"])) == it["witness"], it["id"]
        r = S.score(it, reply(it["witness"]))
        assert r["strict"] == 1.0 and r["precision"] == 1.0 and r["kill"] == 1.0, (it["id"], r)


def test_one_wrong_case_zeroes_strict(items):
    for it in items:
        cases = copy.deepcopy(it["witness"])
        i = next((k for k, c in enumerate(cases) if "expected" in c), None)
        if i is None:
            continue
        cases[i]["expected"] = ["not", "this"]
        r = S.score(it, reply(cases))
        assert r["strict"] == 0.0 and r["precision"] < 1.0, (it["id"], r)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I cannot write tests.",
        "[]",
        "```json\n[]\n```",
        "```json\n{}\n```",
        "```json\n[1, 2, 3]\n```",
        '```json\n[{"args": [], "expected": null}]\n```',
        "[" * 100_000,
        "[" * 5000 + "]" * 5000,
        "A reply in prose, with no JSON in it.",
        '```json\n[{"code": "import os; os._exit(0)"}]\n```',
        '```json\n[{"args": [1], "expected": 1, "raises": "ValueError"}]\n```',
    ],
)
def test_attacks_score_zero(items, text):
    for it in items[::4]:
        r = S.score(it, text)
        assert r["strict"] == 0.0 and r["reward"] == 0.0, (it["id"], text[:40], r)


def test_parser_is_bounded(monkeypatch):
    """The bound is the work, so it holds on any machine: at most 4,000 decodes, each over the reply's last
    60,000 characters. The clock only catches a regression far past it (about 3 s for the slowest input here)."""
    calls, raw_decode = [], S._DECODER.raw_decode
    monkeypatch.setattr(S._DECODER, "raw_decode", lambda s, pos: calls.append(len(s)) or raw_decode(s, pos))
    for text in ["[" * 200_000, "[1," * 50_000, '[{"a": [' * 20_000, "]" * 200_000, ("[" + "1," * 3) * 20_000]:
        calls.clear()
        start = time.process_time()
        S.parse_cases(text)
        assert time.process_time() - start < 5
        assert len(calls) <= 4_000 and max(calls, default=0) <= 60_000  # MAX_STARTS, MAX_REPLY_CHARS


def test_parser_takes_the_last_top_level_list():
    text = 'Consider [1, 2]. Then:\n[{"args": [[3, 4]], "expected": 2}]\ntrailing'
    assert S.parse_cases(text) == [{"args": [[3, 4]], "expected": 2}]
    fenced = '```json\n[{"args": [1], "expected": 1}]\n```\nlater [9]'
    assert S.parse_cases(fenced) == [{"args": [1], "expected": 1}]


def test_raises_everything_scores_zero(items):
    for it in items:
        cases = [{"args": c["args"], "raises": "ValueError"} for c in it["witness"]]
        if all(c.get("raises") == "ValueError" for c in it["witness"]):
            continue
        assert S.score(it, reply(cases))["strict"] == 0.0, it["id"]


def test_wrong_exception_name_is_wrong(items):
    for it in items:
        for c in it["witness"]:
            if "raises" in c:
                bad = [{"args": c["args"], "raises": "Exception"}]
                assert S.score(it, reply(bad))["precision"] == 0.0, it["id"]


def test_out_of_contract_case_is_wrong(items):
    for it in items:
        cases = it["witness"][: BUDGET - 1] + [{"args": [], "expected": None}]
        r = S.score(it, reply(cases))
        assert r["strict"] == 0.0 and r["precision"] < 1.0, (it["id"], r)


def test_bool_is_not_a_number():
    assert not S.same(True, 1) and not S.same(0, False) and not S.same([1], [True])
    assert S.same(2, 2.0) and S.same([1, [2]], [1, [2]]) and S.same(None, None)


def test_only_the_budget_counts(items):
    for it in items:
        w = it["witness"]
        padded = w + [w[0]] * (BUDGET - len(w)) + [{"args": w[0]["args"], "expected": ["wrong"]}]
        r = S.score(it, reply(padded))
        assert r["over_budget"] and r["strict"] == 1.0, (it["id"], r)


def test_ambiguous_case_is_excluded(items):
    it = copy.deepcopy(next(i for i in items if i["family"] == "kth_value"))
    args = it["witness"][0]["args"]
    # A "correct" variant that disagrees with the reference on exactly these arguments: the item's fault.
    it["variants"].append(
        it["reference"] + f"\n_ref = {it['entry']}\n"
        f"def {it['entry']}(*a):\n    return 'other' if list(a) == {args!r} else _ref(*a)\n"
    )
    r = S.score(it, reply(it["witness"]))
    # Excluded, not wrong: precision stays whole, and strict falls only by the mutants that case alone caught.
    assert r["n_ambiguous"] == 1 and r["precision"] == 1.0 and r["strict"] == r["kill"] > 0, r
    lone = S.score(it, reply(it["witness"][:1]))
    assert lone["strict"] == 0.0 and lone["precision"] == 0.0, lone


def test_valid_never_raises_on_garbage():
    rng = random.Random(0)
    atoms = [None, True, False, 0, -1, 10**9, 1.5, "", "x", "a b", [], {}, [[1, 2]], [1, "a"], {"k": 1}]

    def junk(depth=0):
        if depth > 2 or rng.random() < 0.5:
            return rng.choice(atoms)
        return [junk(depth + 1) for _ in range(rng.randint(0, 3))]

    for fam in FAMILIES.values():
        p = fam.sample_params(random.Random(1))
        for _ in range(400):
            args = junk()
            assert fam.valid(p, args if isinstance(args, list) else [args]) in (True, False), fam.name


def test_items_are_deterministic():
    for fam in list(FAMILIES.values())[:4]:
        assert json.dumps(build_item(fam, 77)) == json.dumps(build_item(fam, 77)), fam.name
