"""The SFT builder keeps only replies the scorer passed in full, caps rows per distinct prompt, and refuses held-out
items."""

import json

import pytest

from testwriter import generate, prompt, score, sft
from testwriter.families import FAMILIES, split_of

TRAIN = next(f for f in sorted(FAMILIES) if split_of(f) == "train")
HELD = next(f for f in sorted(FAMILIES) if split_of(f) == "heldout")


def _row(item, seed, strict=1.0, finish="stop", reasoning="think", tokens=100, **kw):
    base = {
        "id": item["id"],
        "family": item["family"],
        "seed": seed,
        "strict": strict,
        "format_ok": True,
        "over_budget": False,
        "finish_reason": finish,
        "reasoning": reasoning,
        "content": "```json\n[]\n```",
        "kill": 1.0,
        "n_cases": 3,
        "usage": {"completion_tokens": tokens},
    }
    base.update(kw)
    return base


SUMMARY = {"model": "m", "sampling": {"reasoning_effort": "medium"}}


def test_keeps_only_full_verified_complete_replies():
    item = generate.build_item(FAMILIES[TRAIN], 11)
    rows = [
        _row(item, 0),
        _row(item, 1, strict=0.0),
        _row(item, 2, finish="length"),
        _row(item, 3, reasoning=""),
        _row(item, 4, over_budget=True),
        _row(item, 5, format_ok=False),
        _row(item, 6, content=""),
    ]
    out, stats = sft.build([item], [(SUMMARY, rows)], "test: teacher", per_item=5, items_sha={})
    assert [r["meta"]["sample_seed"] for r in out] == [0]
    assert stats["replies"] == 7 and stats["rows"] == 1
    assert out[0]["meta"]["sampler"] == "m" and stats["rows_by_sampler"] == {"m": 1}


def test_caps_per_item_in_seed_order_never_shortest_first_and_row_shape():
    item = generate.build_item(FAMILIES[TRAIN], 12)
    rows = [_row(item, 2, tokens=300), _row(item, 0, tokens=900), _row(item, 1, tokens=500)]
    out, _ = sft.build([item], [(SUMMARY, rows)], "test: teacher", per_item=2, items_sha={})
    assert [r["meta"]["sample_seed"] for r in out] == [0, 1]
    msgs = out[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[-1]["thinking"] == "think" and out[0]["reasoning_effort"] == "medium"


def test_refuses_heldout_items():
    item = generate.build_item(FAMILIES[HELD], 13)
    with pytest.raises(SystemExit):
        sft.build([item], [(SUMMARY, [_row(item, 0)])], "test: teacher", per_item=2, items_sha={})


def test_cap_is_per_prompt_across_items():
    """Two items with the same prompt (another seed, the same contract variant) share one cap."""
    fam = FAMILIES[TRAIN]
    a = generate.build_item(fam, 11)
    b = next(
        it
        for it in (generate.build_item(fam, s) for s in range(12, 400))
        if prompt.messages(it)[-1]["content"] == prompt.messages(a)[-1]["content"]
    )
    rows = [_row(a, 0, tokens=300), _row(a, 1, tokens=400), _row(b, 0, tokens=100), _row(b, 1, tokens=900)]
    out, stats = sft.build([a, b], [(SUMMARY, rows)], "test: teacher", per_item=2, items_sha={}, siblings=0)
    assert [(r["meta"]["item"], r["meta"]["completion_tokens"]) for r in out] == sorted(
        [(a["id"], 300), (b["id"], 100)]
    )
    assert stats["prompts_with_a_row"] == 1 and stats["items_with_a_row"] == 2


def _pair():
    """Two items of one family with the same prompt: their probes and mutants differ."""
    fam = FAMILIES[TRAIN]
    a = generate.build_item(fam, 11)
    b = next(
        it
        for it in (generate.build_item(fam, s) for s in range(12, 400))
        if prompt.messages(it)[-1]["content"] == prompt.messages(a)[-1]["content"]
    )
    return a, b


def test_a_reply_must_pass_the_items_that_share_its_prompt():
    """A reply that claims strict 1.0 on its own item is dropped when a sibling's scoring fails it; the witness of
    the item is kept exactly when the sibling's own scoring passes it."""
    a, b = _pair()
    empty = _row(a, 0, tokens=50)  # "[]" scores 0 on any item
    witness = _row(a, 1, tokens=60, content="```json\n" + json.dumps(a["witness"]) + "\n```")
    out, stats = sft.build([a, b], [(SUMMARY, [empty, witness])], "test: teacher", per_item=2, items_sha={})
    passes_b = score.score(b, witness["content"])["strict"] == 1.0
    assert [r["meta"]["sample_seed"] for r in out] == ([1] if passes_b else [])
    assert stats["replies_failed_on_a_sibling"] == (1 if passes_b else 2)
    if out:
        assert out[0]["meta"]["siblings_passed"] == 1


def test_prompts_keeps_the_first_item_of_each_prompt():
    a, b = _pair()
    second = [f for f in sorted(FAMILIES) if split_of(f) == "train"][1]
    other = generate.build_item(FAMILIES[second], 11)
    assert [r["id"] for r in sft.representatives([a, b, other, a])] == [a["id"], other["id"]]


def test_a_hinted_reply_trains_under_the_plain_prompt():
    item = generate.build_item(FAMILIES[TRAIN], 12)
    hinted = {"sampling": {"reasoning_effort": "medium", "teacher_hint": True}}
    out, _ = sft.build([item], [(hinted, [_row(item, 0)])], "test: teacher", per_item=2, items_sha={})
    assert out[0]["meta"]["teacher_hint"] is True
    assert out[0]["messages"][:2] == prompt.messages(item)


@pytest.mark.parametrize(
    "raw,text,fix",
    [
        ("analysisWe need tests.", "We need tests.", "cut analysis"),  # Halo's vLLM leaves the channel name
        ("analysis of the contract first.", "analysis of the contract first.", ""),
        ("We need tests.", "We need tests.", ""),
    ],
)
def test_reasoning_is_stored_as_the_model_wrote_it(raw, text, fix):
    assert sft.reasoning_text(raw) == (text, fix)


def test_groups_keep_every_whole_reply_and_drop_groups_without_an_advantage():
    a = generate.build_item(FAMILIES[TRAIN], 21)
    b = generate.build_item(FAMILIES[TRAIN], 22)
    rows = [
        _row(a, 0, strict=1.0, reasoning="analysisWe need tests."),
        _row(a, 1, strict=0.4),
        _row(a, 2, strict=0.0, finish="length"),
        _row(a, 3, strict=0.0, reasoning=""),
        _row(b, 0, strict=1.0),
        _row(b, 1, strict=1.0),
    ]
    out, stats = sft.groups([a, b], [(SUMMARY, rows)])
    assert len(out) == 1 and out[0]["rewards"] == [1.0, 0.4]
    assert out[0]["completions"][0][0]["thinking"] == "We need tests." and out[0]["meta"]["seeds"] == [0, 1]
    assert out[0]["prompt"][-1]["role"] == "user" and out[0]["reasoning_effort"] == "medium"
    assert stats["left_out"] == {"group_all_solved": 1, "reply_cut_failed_or_without_reasoning": 2}


def test_groups_refuse_heldout_items():
    item = generate.build_item(FAMILIES[HELD], 11)
    with pytest.raises(SystemExit):
        sft.groups([item], [(SUMMARY, [_row(item, 0)])])


def test_the_length_term_costs_a_quarter_at_the_limit_and_nothing_up_to_4000_tokens():
    assert sft.length_cost({"usage": {"completion_tokens": 4_000}}) == 0.0
    assert sft.length_cost({"usage": {"completion_tokens": 16_384}}) == pytest.approx(0.25)
    assert sft.length_cost({"usage": {"completion_tokens": 10_192}}) == pytest.approx(0.125)


def test_with_the_length_term_a_solved_group_of_unequal_lengths_has_an_advantage():
    b = generate.build_item(FAMILIES[TRAIN], 22)
    rows = [_row(b, 0, strict=1.0, tokens=2_000), _row(b, 1, strict=1.0, tokens=16_384)]
    plain, _ = sft.groups([b], [(SUMMARY, rows)])
    shorter, stats = sft.groups([b], [(SUMMARY, rows)], length_penalty=True)
    assert plain == [] and shorter[0]["rewards"] == [1.0, 0.75] and stats["length_penalty"] is True


def test_real_code_items_carry_their_split_and_only_train_ones_pass():
    item = generate.build_item(FAMILIES[TRAIN], 23)
    assert split_of("code-train") == "train" and split_of("code-dev") == split_of("code-test") == "heldout"
    sft.train_only([item | {"family": "code-train"}])
    for fam in ("code-dev", "code-test"):
        with pytest.raises(SystemExit):
            sft.train_only([item | {"family": fam}])
