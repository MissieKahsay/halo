"""train.sh, the training command, run against a stand-in `halo` that records its calls and saves fake models."""

import os
import subprocess
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parent.parent / "train.sh"
FAKE_HALO = """#!/usr/bin/env bash
echo "$*" >> "$HALO_CALLS"
out=$(printf '%s\\n' "$@" | sed -n 's/^--output_dir=//p')
case "$2" in *sft*) [ -n "${NO_SFT_MODEL:-}" ] && exit 0 ;; esac
for n in 51 102 371; do mkdir -p "$out/checkpoint-$n"; done
for n in 51 102 371; do echo '{}' > "$out/checkpoint-$n/config.json"; done
"""


def run(tmp_path, out, *flags, **env):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "halo").write_text(FAKE_HALO)
    (bin_dir / "halo").chmod(0o755)
    calls = tmp_path / "calls"
    full_env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HALO_CALLS": str(calls), **env}
    args = [str(out)] if out is not None else []
    res = subprocess.run(["bash", str(TRAIN), *args, *flags], capture_output=True, text=True, env=full_env)
    return res, calls.read_text().splitlines() if calls.exists() else []


def test_both_stages_run_and_stage_two_starts_from_the_published_stage_one_model(tmp_path):
    out = tmp_path / "out"
    res, calls = run(tmp_path, out)
    assert res.returncode == 0, res.stderr
    assert len(calls) == 2
    assert calls[0].startswith("launch sft ") and f"--output_dir={out}/sft" in calls[0]
    assert calls[1].startswith("launch grpo/offline ") and f"--output_dir={out}/grpo" in calls[1]
    assert "--model_name_or_path" not in calls[1], "stage 2 trains the model its groups were sampled from"
    assert f"the trained model is {out}/grpo/checkpoint-371" in res.stdout


def test_further_arguments_reach_both_stages(tmp_path):
    res, calls = run(tmp_path, tmp_path / "out", "--max_steps=2", "--logging_steps=1")
    assert res.returncode == 0, res.stderr
    assert all(c.endswith("--max_steps=2 --logging_steps=1") for c in calls) and len(calls) == 2


def test_without_out_a_new_directory_is_used(tmp_path):
    res, calls = run(tmp_path, None, "--max_steps=2", TMPDIR=str(tmp_path))
    assert res.returncode == 0, res.stderr
    assert f"--output_dir={tmp_path}/testwriter." in calls[0] and calls[0].endswith("--max_steps=2")


def test_a_used_out_is_refused(tmp_path):
    out = tmp_path / "out"
    (out / "sft").mkdir(parents=True)
    res, calls = run(tmp_path, out)
    assert res.returncode == 2 and "absent or empty" in res.stderr and calls == []


def test_a_stage_that_saves_no_model_stops_the_command(tmp_path):
    res, calls = run(tmp_path, tmp_path / "out", NO_SFT_MODEL="1")
    assert res.returncode == 1 and "no saved model" in res.stderr
    assert len(calls) == 1, "stage 2 must not start without a stage-1 model"


@pytest.mark.parametrize("out", ["relative/out", str(TRAIN.parent), str(TRAIN.parent.parent / "x")])
def test_out_inside_the_repository_or_relative_is_refused(tmp_path, out):
    res, calls = run(tmp_path, out)
    assert res.returncode == 2 and calls == []
