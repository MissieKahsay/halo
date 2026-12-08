# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: modal
- Team lead: @MissieKahsay
- Branch of the public fork that holds the final code: work

## What changed and why

gpt-oss-20b, post-trained with Halo to write unit tests that catch bugs. Given a Python function's signature and its
contract in words, the model writes test cases as JSON. A reply scores 0 if any case is wrong for a correct
implementation, else the share of the item's mutants (plausible bugs) its cases catch. The item's own implementations
run the cases, so no model judges. Both stages train on the model's own samples through Halo's entry points, with
no change to Halo: SFT on replies that scored 1.0 (`testwriter/recipes/sft-lora.yaml`), then offline GRPO on groups of
the SFT model's replies, rewarded by their score (`testwriter/recipes/grpo-offline-lora.yaml`). Every test item comes
from function families that no training item comes from.

## Result

Strict score: the mean over the 297 test items from the 11 held-out families, each sampled with seeds 0, 1 and 2 at
medium reasoning effort, temperature 1.0, top_p 1.0, max_tokens 16384. The base and trained model were measured in
one job on one B200 in Halo's vLLM image, by `bash testwriter/infra/judged_eval.sh MODEL`. Training seed 42.

- Test set: base **0.6952**, trained **0.7869**. Paired by item, +0.0918 (95 % interval +0.0668 to +0.1173).
- Most of the gain is correctness: an entirely correct suite in 798 of 891 replies, the base's 714.
- Per family: ten of the eleven gain, eight beyond noise; page_bounds is lower (0.9309 → 0.9160).
- New items from the generator at an unused seed: 0.6843 → 0.7759, +0.0916 (+0.0625 to +0.1210).
- 122 functions from six open-source packages: 0.5446 → 0.6014, +0.0569 (+0.0083 to +0.1033).
- Against the base with the best prompt found on dev, in one job: 0.7371 → 0.7787, +0.0417 (+0.0158 to +0.0680).
- Against the base at high effort with twice the token limit, in one job: 0.7502 → 0.7724, +0.0223 (−0.0087 to
  +0.0491), within noise, at 4,803 tokens a reply against 17,484. Both at high effort: 0.7407 → 0.8240, +0.0833
  (+0.0601 to +0.1069).
- Two more training seeds, in one job with the base and the submitted model: +0.0880 and +0.0167, against the
  submitted model's +0.1012 there.
- 62 functions of Python's standard library: an entirely correct suite in 0.3764 → 0.4569 of replies, +0.0806
  (0.0000 to +0.1612): the gain there is not shown.
- Dev set, 165 items, 3 seeds: base 0.6124, after SFT 0.6670, after GRPO 0.7377.
- The model retrained by `run.command` from a fresh clone, on dev: 0.7378 → 0.7290, within noise.
- The eval rerun from a fresh clone with this eval code: 0.7296 → 0.7832, +0.0536 (+0.0275 to +0.0784). The base's
  score moves between runs more than ours, so over four such jobs the gain ranged from +0.0536 to +0.1160.

Every number is rounded against the claim it supports. The runs behind them are under `artifacts/`.

## How to reproduce

```bash
bash testwriter/train.sh
bash testwriter/infra/judged_eval.sh openai/gpt-oss-20b
bash testwriter/infra/judged_eval.sh missiekahsay/gpt-oss-20b-testwriter
```

Training takes up to 71 minutes on one B200 in Halo's image `blackwell-1.3.0`; the eval runs in `vllm-0.32.0-1.3.0`.

## What it builds on

Halo and openai/gpt-oss-20b, as the track gives them; unsloth/gpt-oss-20b-BF16, whose BF16 weights training starts
from (the base's weights, dequantized); EvalPlus's HumanEval+ v0.1.10, CPython's standard library and six open-source
packages, which the external items are built from (`builds_on` names each; their notices are in `artifacts/sets/`).
The writeup lists what was only read.

## Limits

It costs length: replies average 4,717 tokens against the base's 2,800, so 1.4 % are cut off at max_tokens (base
0.4 %). A rerun's gain can land anywhere in the range above. At high effort with twice the token limit, the base
comes within noise of the trained model. One of three training seeds gained within noise of zero; the submitted model
is the best of the three. The general check shows no regression but cannot tell a drop under about 2.5 points from
noise. Not tested: a whole project's suite in place, other languages, functions with state or side effects, low
reasoning effort.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MissieKahsay, 2026-12-04
