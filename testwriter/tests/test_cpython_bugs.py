"""infra/cpython_bugs.py on one hand-made case: the old def replaces the current one and nothing else, and an old
body is a real bug only when it runs in the closure and answers differently on a probe."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cpython_bugs", Path(__file__).resolve().parents[1] / "infra" / "cpython_bugs.py"
)
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

REFERENCE = """import re
_WS = re.compile('\\\\s+')

def squash(text):
    \"\"\"Collapse runs of whitespace and trim the ends.\"\"\"
    return _WS.sub(' ', text).strip()
"""
NO_STRIP = "def squash(text):\n    # the ends were left as they were\n    return _WS.sub(' ', text)\n"
FIRST = "def squash(text):\n    return _WS.sub(' ', text).strip()[0]\n"
OLD_CACHE = "def squash(text):\n    return _CACHE.get(text) or _WS.sub(' ', text).strip()\n"


def test_the_old_def_replaces_the_current_one_and_keeps_the_rest_of_the_closure():
    out = cb.substitute(REFERENCE, "squash", NO_STRIP)
    assert "import re" in out and "_WS = re.compile" in out
    assert ".strip()" not in out and out.count("def squash") == 1
    assert '"""' not in cb.defn(REFERENCE, "squash")  # the reference's form: no docstring
    bare = cb.substitute(REFERENCE, "squash", cb.defn(REFERENCE, "squash"))
    assert cb.substitute(bare, "squash", cb.defn(bare, "squash")) == bare
    ns: dict = {}
    exec(out, ns)
    assert ns["squash"](" a  b ") == " a b "


def test_a_body_is_a_real_bug_only_when_it_differs_on_a_probe():
    kept = cb.judge("squash", REFERENCE, NO_STRIP, [["a  b"], [" a"]])
    assert kept["kept"] and kept["n_differ"] == 1 and kept["example"]["args"] == [" a"]
    assert kept["example"]["reference"] == {"ok": "a"} and kept["example"]["old"] == {"ok": " a"}
    assert cb.judge("squash", REFERENCE, NO_STRIP, [["a  b"], ["x"]]) == {
        "kept": False,
        "reason": "same on every probe",
    }


def test_raising_where_the_reference_answers_is_a_difference():
    kept = cb.judge("squash", REFERENCE, FIRST, [[""]])
    assert kept["kept"] and kept["example"]["old"] == {"raise": "IndexError"}


def test_a_body_that_reads_a_name_the_closure_does_not_bind_does_not_run():
    out = cb.judge("squash", REFERENCE, OLD_CACHE, [["a"]])
    assert out == {"kept": False, "reason": "reads a name the closure does not bind: _CACHE"}


def test_the_commit_filter():
    assert cb.qualifies("gh-1234: tidy") and cb.qualifies("Issue #18200: x") and cb.qualifies("issue 3301 y")
    assert cb.qualifies("this fixes it") and cb.qualifies("x (#99)")
    assert not cb.qualifies("remove duplicate code (GH-1270)") and not cb.qualifies("strip the prefix")
    assert cb.issue("bpo-4356: Add key (GH-20556)") == "bpo-4356"


HELPER = """def _clean(text):
    return text.strip()

def squash(text):
    return _clean(text)
"""


def test_a_body_written_against_another_interface_does_not_run():
    old_helper = "def squash(text):\n    return _clean(text, True)\n"
    out = cb.judge("squash", HELPER, old_helper, [["a"]])
    assert out == {
        "kept": False,
        "reason": "calls a closure function with arguments it does not take: _clean(text, True)",
    }
    narrower = "def squash():\n    return ''\n"
    out = cb.judge("squash", HELPER, narrower, [["a"]])
    assert out == {"kept": False, "reason": 'its signature does not take a probe call: ["a"]'}


def test_the_primary_measure_counts_only_replies_whose_every_case_is_right():
    assert cb._all_correct({"n_cases": 3, "n_ambiguous": 1, "n_correct": 2})
    assert not cb._all_correct({"n_cases": 3, "n_ambiguous": 0, "n_correct": 2})
    assert not cb._all_correct({"n_cases": 2, "n_ambiguous": 2, "n_correct": 0})


def test_score_writes_the_result_unrounded_and_prints_it_rounded(tmp_path, monkeypatch, capsys):
    items, bugs, out = tmp_path / "items.jsonl", tmp_path / "bugs.jsonl", tmp_path / "score.json"
    items.write_text("{}\n")
    bugs.write_text("{}\n")
    monkeypatch.setattr(cb, "score_runs", lambda *a: {"delta": 1 / 3})
    monkeypatch.setattr(cb.sys, "version_info", (3, 12, 0))  # main refuses any other Python; nothing here runs items
    cb.main(["score", "--items", str(items), "--bugs", str(bugs), "--out", str(out)])
    assert json.loads(out.read_text())["delta"] == 1 / 3
    assert json.loads(capsys.readouterr().out)["delta"] == 0.3333
