"""Checks no other test exercises, each given a planted fault here and shown to refuse it."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from testwriter import check, core, evaluate, generate, regress, sandbox
from testwriter.families import FAMILIES

ROOT = Path(__file__).resolve().parent.parent
FAM = next(iter(FAMILIES.values()))


def wrong(fam):
    return f"def {fam.entry}(*args):\n    return 'wrong'\n"


# The judged eval scores only the registered test set.


def test_judged_eval_refuses_a_test_set_with_another_hash(tmp_path):
    (tmp_path / "test.jsonl").write_text('{"id": "planted"}\n')
    env = {k: v for k, v in os.environ.items() if k not in ("ITEMS", "VLLM_SERVER_URL")}
    # were the hash to pass, the eval would reach this dead server, never a real one
    env |= {"WORK": str(tmp_path), "VLLM_SERVER_URL": "http://127.0.0.1:9/v1"}
    # the refusal comes before any serving: a run that gets past it fails here at 60 s instead of waiting
    r = subprocess.run(
        ["bash", "infra/judged_eval.sh", "org/model"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 1 and "expected 7a10c06733b8" in r.stdout, r.stdout + r.stderr


# The generator keeps no item whose own implementations disagree (FamilyBug).


@pytest.mark.parametrize(
    "planted,why",
    [
        ({"variants": lambda fam, p: [wrong(fam)]}, "variant 0 disagrees with the reference"),
        ({"misreadings": lambda fam, p: [("same", fam.reference(p))]}, "misreading same is the reference unchanged"),
        # misreadings are edits of the reference, so they go too, or that gate fires first
        (
            {"reference": lambda fam, p: "raise RuntimeError('planted')\n", "misreadings": lambda fam, p: []},
            "the reference times out or fails to load",
        ),
    ],
)
def test_a_family_whose_implementations_disagree_is_refused(monkeypatch, planted, why):
    fam = type(FAM)()
    for method, make in planted.items():
        monkeypatch.setattr(fam, method, lambda p, make=make: make(type(FAM)(), p))
    with pytest.raises(generate.FamilyBug, match=why):
        generate.build_item(fam, 3_000_000)


def test_an_item_whose_witness_does_not_score_full_is_refused(monkeypatch):
    monkeypatch.setattr(generate.score, "score", lambda *a: {"strict": 0.5})
    with pytest.raises(generate.FamilyBug, match="the witness scores"):
        generate.build_item(type(FAM)(), 3_000_000)


def test_the_family_check_fails_a_module_with_a_broken_family(tmp_path, monkeypatch, capsys):
    cls = type(FAM)
    (tmp_path / "planted_family.py").write_text(
        f"from {cls.__module__} import {cls.__name__}\n\n\n"
        f"class Broken({cls.__name__}):\n"
        f"    name = 'broken'\n\n"
        f"    def variants(self, p):\n"
        f"        return [{wrong(FAM)!r}]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        check.main(["planted_family"])
    assert exc.value.code == 1 and "FAIL  broken" in capsys.readouterr().out


def test_a_template_marker_left_unfilled_is_refused():
    assert core.src("def f():\n    return @X@\n", X="1") == "def f():\n    return 1\n"
    with pytest.raises(ValueError, match="unsubstituted marker"):
        core.src("def f():\n    return @X@ + @Y@\n", X="1")


# The sandbox: a failure of the machinery is an error, never a score.


def test_a_child_that_dies_is_a_sandbox_error():
    with pytest.raises(sandbox.SandboxError, match="the child failed"):
        sandbox.run("f", ["import os\nos._exit(3)\n"], [[1]])


def test_a_child_that_outlives_its_budget_is_a_sandbox_error():
    # loading is not under the per-call timer, so a source that loops while loading meets the whole budget (10 s)
    with pytest.raises(sandbox.SandboxError, match="outlived its"):
        sandbox.run("f", ["while True:\n    pass\n"], [[1]], per_call_s=0.01)


# Compare refuses two runs over different item files.


@pytest.mark.parametrize(
    "compare,summary,rows",
    [(evaluate.compare, "summary.json", "rows.jsonl"), (regress.compare, "regress_summary.json", "scored.jsonl")],
)
def test_compare_refuses_runs_over_different_items(tmp_path, compare, summary, rows):
    for name, sha in (("base", "a" * 64), ("trained", "b" * 64)):
        (tmp_path / name).mkdir()
        (tmp_path / name / summary).write_text(json.dumps({"items_sha256": sha}))
        (tmp_path / name / rows).write_text("")
    with pytest.raises(SystemExit, match="different item files"):
        compare(SimpleNamespace(base=tmp_path / "base", trained=tmp_path / "trained"))
