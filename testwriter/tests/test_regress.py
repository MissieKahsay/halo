"""The general check scores what it should: each scorer passes a right reply and fails a wrong one, the BFCL check
fires on each rule it holds, a run sends the tools and the judged sampling, and compare flags a drop only when its
interval lies below zero."""

import json
import types

import pytest

from tests.test_evaluate_http import _serve
from testwriter import regress as R

FN = {
    "name": "geo.distance",
    "description": "Distance between two cities.",
    "parameters": {
        "type": "dict",
        "required": ["origin", "dest"],
        "properties": {
            "origin": {"type": "string"},
            "dest": {"type": "string"},
            "unit": {"type": "string"},
            "exact": {"type": "boolean"},
            "via": {"type": "dict", "properties": {"city": {"type": "string"}}},
            "speed": {"type": "float"},
        },
    },
}
GOLD = [
    {
        "geo.distance": {
            "origin": ["New York", "NYC"],
            "dest": ["Boston"],
            "unit": ["km", ""],
            "exact": [True, ""],
            "via": [{"city": ["Hartford"]}, ""],
            "speed": [60.0, ""],
        }
    }
]
BFCL = {"id": "bfcl-simple_0", "bench": "bfcl", "functions": [FN], "gold": GOLD}


def call(args, name="geo_distance", n=1):
    return {"content": "", "tool_calls": [{"name": name, "arguments": json.dumps(args)}] * n}


def test_raw_sources_become_fixed_subsets():
    raw = {
        "ifeval": [[{"key": 1, "prompt": "Say hi.", "instruction_id_list": [], "kwargs": []}]],
        "mmlu_pro": [
            [
                {"question_id": q, "category": c, "question": "Q?", "options": ["x", "y"], "answer": "B"}
                for q in range(120)
                for c in ("law",)
            ]
        ],
        "gsm8k": [[{"question": f"q{i}", "answer": f"work\n#### 1,00{i % 10}"} for i in range(600)]],
        "bfcl": [
            [{"id": "simple_0", "question": [[{"role": "user", "content": "How far?"}]], "function": [FN]}],
            [{"id": "simple_0", "ground_truth": GOLD}],
        ],
    }
    items = R.items_from(raw)
    count = {b: sum(i["bench"] == b for i in items) for b in R.BENCHES}
    assert count == {"ifeval": 1, "mmlu_pro": R.MMLU_PER_CATEGORY, "gsm8k": R.GSM8K_N, "bfcl": 1}
    assert items == R.items_from(raw)
    gsm = next(i for i in items if i["bench"] == "gsm8k")
    assert gsm["gold"] == f"100{int(gsm['id'].split('-')[1]) % 10}"
    tool = next(i for i in items if i["bench"] == "bfcl")["tools"][0]["function"]
    assert tool["name"] == "geo_distance" and tool["parameters"]["type"] == "object"
    assert tool["parameters"]["properties"]["speed"]["type"] == "number"


@pytest.mark.parametrize(
    "reply,ok",
    [
        ("so\n#### 1,234", True),
        ("It is 12, then 1234.", True),
        ("#### 1234 (from 99)", True),
        ("#### 1233", False),
        ("no number", False),
    ],
)
def test_gsm8k(reply, ok):
    assert R.score_gsm8k({"gold": "1234"}, {"content": reply}) is ok


@pytest.mark.parametrize(
    "reply,ok",
    [
        ("so the answer is (C).", True),
        ("Answer: C", True),
        ("... C", True),
        ("the answer is (D)", False),
        ("No idea.", False),
    ],
)
def test_mmlu_pro(reply, ok):
    assert R.score_mmlu_pro({"gold": "C"}, {"content": reply}) is ok


@pytest.mark.parametrize(
    "args,ok",
    [
        ({"origin": "New York", "dest": "Boston"}, True),
        ({"origin": "nyc", "dest": "boston", "unit": "KM", "exact": True, "via": {"city": "Hartford"}}, True),
        ({"origin": "NYC", "dest": "Boston", "speed": 60}, True),  # an int is a float's value
        ({"origin": "NYC"}, False),  # a required argument missing
        ({"origin": "NYC", "dest": "Boston", "colour": "red"}, False),  # an unknown argument
        ({"origin": "NYC", "dest": "Chicago"}, False),  # a value not allowed
        ({"origin": "NYC", "dest": "Boston", "exact": 1}, False),  # 1 is not True
        ({"origin": "NYC", "dest": "Boston", "via": {"city": "Albany"}}, False),  # a nested value not allowed
        ({"origin": "NYC", "dest": "Boston", "via": {"town": "Hartford"}}, False),  # a nested unknown key
    ],
)
def test_bfcl_rules(args, ok):
    assert R.score_bfcl(BFCL, call(args)) is ok


def test_bfcl_wants_one_call_to_the_offered_name():
    good = {"origin": "NYC", "dest": "Boston"}
    assert R.score_bfcl(BFCL, call(good, name="geo.distance")) is False
    assert R.score_bfcl(BFCL, call(good, n=2)) is False
    assert R.score_bfcl(BFCL, {"content": '{"origin": "NYC"}', "tool_calls": []}) is False
    assert R.score_bfcl(BFCL, {"content": "", "tool_calls": [{"name": "geo_distance", "arguments": "{oops"}]}) is False


def test_ifeval_uses_lm_evals_checkers():
    pytest.importorskip("lm_eval")
    gold = {
        "key": 1,
        "prompt": "Answer in all lowercase letters.",
        "instruction_id_list": ["change_case:english_lowercase"],
        "kwargs": [{}],
    }
    assert R.score_ifeval({"gold": gold}, {"content": "all lower here"}) is True
    assert R.score_ifeval({"gold": gold}, {"content": "Not Lower"}) is False


def test_run_sends_tools_and_the_judged_sampling(tmp_path):
    item = {
        "id": "bfcl-simple_0",
        "bench": "bfcl",
        "messages": [{"role": "user", "content": "How far?"}],
        "tools": [R._tool(FN)],
        "functions": [FN],
        "gold": GOLD,
    }
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item) + "\n")
    reply = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "geo_distance", "arguments": '{"origin": "NYC", "dest": "Boston"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"completion_tokens": 9},
    }
    srv, seen = _serve([(500, {"error": "busy"}), (200, reply)])
    try:
        args = R.parser().parse_args(
            [
                "run",
                "--items",
                str(items),
                "--out",
                str(tmp_path / "out"),
                "--model",
                "m",
                "--base-url",
                f"http://127.0.0.1:{srv.server_port}/v1",
                "--seeds",
                "1",
            ]
        )
        rows = [json.loads(x) for x in R.run(args).read_text().splitlines()]
    finally:
        srv.shutdown()
    body = seen[-1]
    assert body["tools"][0]["function"]["name"] == "geo_distance"
    assert (body["temperature"], body["top_p"], body["max_tokens"]) == (1.0, 1.0, 16384)
    assert (
        body["chat_template_kwargs"]
        == {"reasoning_effort": "medium"}
        == {"reasoning_effort": body["reasoning_effort"]}
    )
    assert R.score_bfcl(item, rows[0]) is True


def _scored(tmp_path, name, oks):
    d = tmp_path / name
    d.mkdir()
    (d / "scored.jsonl").write_text(
        "".join(
            json.dumps({"id": f"g{i}", "bench": "gsm8k", "seed": 0, "ok": ok, "finish_reason": "stop"}) + "\n"
            for i, ok in enumerate(oks)
        )
    )
    (d / "regress_summary.json").write_text(
        json.dumps({"items_sha256": "x", "benches": {"gsm8k": {"accuracy": sum(oks) / len(oks)}}})
    )
    return str(d)


def test_compare_flags_a_drop_only_when_its_interval_is_below_zero(tmp_path):
    base = _scored(tmp_path, "base", [True] * 200)
    same = _scored(tmp_path, "same", [True] * 198 + [False] * 2)
    worse = _scored(tmp_path, "worse", [True] * 150 + [False] * 50)
    ns = types.SimpleNamespace
    assert R.compare(ns(base=base, trained=same))["gsm8k"]["regressed"] is False
    out = R.compare(ns(base=base, trained=worse))["gsm8k"]
    assert out["regressed"] is True and out["delta"] == -0.25
