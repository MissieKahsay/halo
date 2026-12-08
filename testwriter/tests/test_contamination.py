"""The contamination check passes clean rows and fires on each kind of overlap it is there to catch."""

import hashlib
import json

import pytest

from testwriter import contamination as C
from testwriter import generate, prompt
from testwriter.families import FAMILIES, split_of

TRAIN = sorted(f for f in FAMILIES if split_of(f) == "train")
HELD = sorted(f for f in FAMILIES if split_of(f) == "heldout")
EVAL = generate.build_item(FAMILIES["bucket"], 3_000_000)  # the registered test set's first item
TRAIN_ITEMS = [generate.build_item(FAMILIES[f], 1_000_000 + k) for k, f in enumerate(TRAIN[:4])]


def _row(item, user=None, content="```json\n[]\n```", family=None, seed=None, item_id=None):
    msgs = prompt.messages(item)
    if user is not None:
        msgs[1] = {"role": "user", "content": user}
    return {
        "messages": msgs + [{"role": "assistant", "content": content, "thinking": "reasoning"}],
        "reasoning_effort": "medium",
        "meta": {
            "item": item_id or item["id"],
            "family": family or item["family"],
            "item_seed": item["seed"] if seed is None else seed,
        },
    }


def _kinds(rows):
    return C.check(rows, [("test.jsonl", EVAL)])["hits_by_kind"]


def test_clean_rows_pass():
    rep = C.check([_row(it) for it in TRAIN_ITEMS], [("test.jsonl", EVAL)])
    assert rep["hits"] == [], rep["hits"]


def test_exact_duplicate_is_caught():
    planted = _row(TRAIN_ITEMS[0], user=prompt.messages(EVAL)[1]["content"])
    k = _kinds([planted])
    assert k["exact"] == 1 and k["jaccard"] == 1 and k["ngram13"] == 1, k


def test_near_duplicate_with_a_few_words_changed_is_caught():
    user = prompt.messages(EVAL)[1]["content"]
    edited = user.replace("strictly increasing list", "sorted list", 1).replace(
        "Return the index", "Give the index", 1
    )
    edited = edited.replace("Raise ValueError", "Throw ValueError", 1)
    assert edited != user
    p, q = C.specific(user), C.specific(edited)
    s1, s2 = C.shingles(p, C.SHINGLE), C.shingles(q, C.SHINGLE)
    jaccard = len(s1 & s2) / len(s1 | s2)
    assert C.JACCARD <= jaccard < 1.0, jaccard
    k = _kinds([_row(TRAIN_ITEMS[0], user=edited)])
    assert k["exact"] == 0 and k["jaccard"] == 1, k


def test_contract_pasted_into_a_reply_is_caught():
    contract = EVAL["signature"] + "\n" + EVAL["doc"]
    k = _kinds([_row(TRAIN_ITEMS[1], content="As in this spec:\n" + contract + "\n```json\n[]\n```")])
    assert k["ngram13"] == 1 and k["exact"] == 0, k


def test_reasoning_is_searched_only_when_asked():
    row = _row(TRAIN_ITEMS[2])
    row["messages"][-1]["thinking"] = "Recall: " + EVAL["doc"]
    assert C.check([row], [("test.jsonl", EVAL)])["hits"] == []
    assert C.check([row], [("test.jsonl", EVAL)], with_reasoning=True)["hits_by_kind"]["ngram13"] == 1


def test_held_out_family_and_eval_seed_and_id_are_caught():
    held = generate.build_item(FAMILIES[HELD[1]], 77)
    k = _kinds([_row(held)])
    assert k["structural"] == 1, k
    k = _kinds([_row(TRAIN_ITEMS[3], seed=EVAL["seed"])])
    assert k["structural"] == 1, k
    k = _kinds([_row(TRAIN_ITEMS[3], item_id=EVAL["id"])])
    assert k["structural"] == 1, k


def test_cli_exit_codes_and_report(tmp_path):
    items = tmp_path / "test.jsonl"
    items.write_text(json.dumps(EVAL) + "\n")
    clean, dirty = tmp_path / "clean.jsonl", tmp_path / "dirty.jsonl"
    clean.write_text("".join(json.dumps(_row(it)) + "\n" for it in TRAIN_ITEMS))
    dirty.write_text(
        clean.read_text() + json.dumps(_row(TRAIN_ITEMS[0], user=prompt.messages(EVAL)[1]["content"])) + "\n"
    )
    out = tmp_path / "report.json"
    assert C.main(["--rows", str(clean), "--items", str(items), "--out", str(out)]) == 0
    assert C.main(["--rows", str(dirty), "--items", str(items), "--out", str(out)]) == 1
    rep = json.loads(out.read_text())
    assert rep["hits_by_kind"]["exact"] == 1
    assert rep["files"]["sha256"][str(items)] == hashlib.sha256(items.read_bytes()).hexdigest()


def test_registered_sets_regenerate_from_their_seeds():
    """The judges' fresh items come from the same generator: a set is fixed by its split, first seed and count.
    The first five items at the test set's first seed and at dev's, rebuilt, are byte for byte what those seeds gave
    when the sets were made (the full test set's rebuild matched its sha256 7a10c067… on 2026-12-03). Dev keeps,
    from its seeds, only items whose prompt is new (testwriter.devset)."""
    for seed, digest in (
        (3_000_000, "0d4fce7bd63578862de4a509f5de218b1a63b99736a9b5fc129382ba87e9f990"),
        (2_000_000, "f3868ee96e00382bec2ab8a878a4ab62f1a6dd05f4e803ca937cf72bef561cd9"),
    ):
        text = "".join(json.dumps(it) + "\n" for it in generate.generate("heldout", seed, 5))
        assert hashlib.sha256(text.encode()).hexdigest() == digest, seed


def _group(item, user=None, content="```json\n[]\n```"):
    msgs = prompt.messages(item)
    if user is not None:
        msgs[1] = {"role": "user", "content": user}
    return {
        "prompt": msgs,
        "rewards": [1.0, 0.0],
        "reasoning_effort": "medium",
        "completions": [
            [{"role": "assistant", "content": "```json\n[]\n```", "thinking": "r"}],
            [{"role": "assistant", "content": content, "thinking": "r"}],
        ],
        "meta": {"item": item["id"], "family": item["family"], "samplers": ["m"], "seeds": [0, 1]},
    }


def test_grpo_groups_are_read():
    assert C.check([_group(it) for it in TRAIN_ITEMS], [("test.jsonl", EVAL)])["hits"] == []
    assert _kinds([_group(TRAIN_ITEMS[0], user=prompt.messages(EVAL)[1]["content"])])["exact"] == 1
    contract = EVAL["signature"] + "\n" + EVAL["doc"]
    assert _kinds([_group(TRAIN_ITEMS[1], content="As in:\n" + contract)])["ngram13"] == 1


def test_a_row_with_no_prompt_is_an_error_not_a_pass():
    with pytest.raises(ValueError):
        C.check([{"text": "anything", "meta": {}}], [("test.jsonl", EVAL)])


def test_a_partial_overlap_below_the_bar_is_measured_exactly_and_passes():
    # half the eval contract pasted into a train prompt: no hit, and max_seen states its true Jaccard
    user = prompt.messages(EVAL)[1]["content"]
    contract = C.specific(user)
    half = " ".join(C.tokens(contract)[: len(C.tokens(contract)) // 3])
    own = prompt.messages(TRAIN_ITEMS[1])[1]["content"]
    row = _row(TRAIN_ITEMS[1], user=own.replace("Contract: ", f"Contract: {half} ", 1))
    rep = C.check([row], [("test.jsonl", EVAL)])
    s1, s2 = C.shingles(C.specific(row["messages"][1]["content"]), C.SHINGLE), C.shingles(contract, C.SHINGLE)
    truth = len(s1 & s2) / len(s1 | s2)
    assert 0 < truth < C.JACCARD and rep["hits_by_kind"]["jaccard"] == 0
    assert rep["max_seen"]["jaccard"]["score"] == truth  # unrounded: prose rounds it against us
