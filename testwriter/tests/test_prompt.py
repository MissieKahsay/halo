"""The prompt-only baselines change only the eval's prompt, and the standard prompt is the one every result used."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from testwriter import generate, prompt
from testwriter.families import FAMILIES, split_of

TW = Path(__file__).resolve().parents[1]
ITEM = {"signature": "def f(x: int) -> int", "doc": "Return x.", "budget": 8}


def test_the_standard_prompt_is_unchanged():
    assert hashlib.sha256(prompt.VARIANTS["standard"].encode()).hexdigest() == (
        "60a95791a554db51c2b4ee086ca200744345f4362c9397b886903fd88cb67005"
    )
    assert prompt.messages(ITEM) == prompt.messages(ITEM, "standard")


def test_each_variant_keeps_the_standard_text_and_adds_to_it():
    standard = prompt.messages(ITEM)[1]["content"]
    head, last = standard.rsplit("\n\n", 1)
    for name in ("examples", "checklist", "both"):
        text = prompt.messages(ITEM, name)[1]["content"]
        assert text != standard and text.startswith(head) and text.endswith(last)
    assert "```json" in prompt.messages(ITEM, "examples")[1]["content"]


def test_the_examples_are_the_first_train_items_of_the_first_three_train_families():
    names = [n for n in FAMILIES if split_of(n) == "train"][:3]
    rows = generate.generate("train", 1_000_000, 20)  # the start of train-0.jsonl, rebuilt by its seeds
    for fam in names:
        item = next(r for r in rows if r["family"] == fam)
        assert item["signature"] in prompt.EXAMPLES and json.dumps(item["witness"]) in prompt.EXAMPLES


def test_the_eval_refuses_an_unknown_variant():
    done = subprocess.run(
        [sys.executable, "-c", "import testwriter.evaluate"],
        cwd=TW,
        env={"TESTWRITER_PROMPT": "nope", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0 and "not one of" in done.stderr
