# testwriter: gpt-oss-20b that writes unit tests that catch bugs

The model reads a Python function's signature and its contract in words, and writes at most 8 test cases as JSON.
Each item carries a reference implementation, other correct implementations and mutants (bugs a careful reader of
the contract would test for). A reply scores **strict**: 0 if any case is wrong for a correct implementation, else the
share of mutants its cases catch. No model and no judge score anything: the item's own implementations run the cases.

42 families of functions (`testwriter/families/`, how to write one in `FAMILIES.md`): 31 train, 11 held out. Every
test and dev item comes from a held-out family, so no training contract is a test or dev contract. Checkpoints were
chosen on a dev set, items from the held-out families with prompts no test item shares (`testwriter/devset.py`),
never on the test set.

## The commands

| What | Command, from the repository root | Where |
|---|---|---|
| Train (`run.command`) | `bash testwriter/train.sh [OUT]`; add `--max_steps=2 --logging_steps=1` for a check of about 13 minutes, mostly loading | Halo's image `blackwell-1.3.0`, one B200, up to 71 minutes (60 and 70 in two full runs with the models cached) |
| Evaluate (`finetune.eval_command`) | `bash testwriter/infra/judged_eval.sh MODEL [SEED]` | Halo's image `vllm-0.32.0-1.3.0`, one GPU |
| New items | `(cd testwriter && uv run python -m testwriter.generate --split heldout --seed S --n 297 --out /tmp/fresh.jsonl)`, then `ITEMS=/tmp/fresh.jsonl bash testwriter/infra/judged_eval.sh MODEL` | any machine; the eval as above |
| Standard-library items | `(cd testwriter && python3.12 infra/stdlib_items.py --out /tmp/stdlib.jsonl --report /tmp/stdlib.json)`, then `ITEMS=/tmp/stdlib.jsonl bash testwriter/infra/judged_eval.sh MODEL` | Python 3.12, the eval image's, whose standard library it reads; about 30 minutes on 18 cores. `artifacts/sets/external-stdlib.jsonl` is the set the writeup reports, its sources, rules and licence in `artifacts/sets/external-stdlib.NOTICE` |
| Open-source items | the lines under this table build them, then `ITEMS=$PWD/testwriter/runs/sets/code/code-test.jsonl bash testwriter/infra/judged_eval.sh MODEL` | Linux under Python 3.12.13 with git (`python:3.12.13-slim-bookworm`), 16 CPUs and 32 GB: the sandbox's memory limit holds only on Linux. `artifacts/sets/code-test.jsonl` and `code-dev.jsonl` are the sets the writeup reports, `code-report.json` their build's report, their sources, rules and licences in `artifacts/sets/external-code.NOTICE` |
| Real bugs from CPython's history | a full clone of [CPython](https://github.com/python/cpython), then `(cd testwriter && python3.12 -I infra/cpython_bugs.py mine --repo CLONE --items STDLIB_ITEMS --out /tmp/bugs.jsonl)`; `python3.12 -I testwriter/infra/cpython_bugs.py score --items STDLIB_ITEMS --bugs /tmp/bugs.jsonl --base RUN --trained RUN` scores two runs of the standard-library items against them, each RUN a folder holding its `rows.jsonl` | Python 3.12; `artifacts/sets/cpython-bugs.jsonl` is the list the writeup reports |
| HumanEval+ items | download [EvalPlus's HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz) (sha256 `272720b9…`), then `(cd testwriter && uv run python -m testwriter.external --source HumanEvalPlus.jsonl.gz --out /tmp/external.jsonl)` and `ITEMS=/tmp/external.jsonl bash testwriter/infra/judged_eval.sh MODEL`; `python testwriter/infra/external_inside.py --items /tmp/external.jsonl --run RUN --out OUT` rescores a run of those items, RUN its folder, with the cases outside the contract set aside, into OUT | any machine; under Python 3.13 the file equals `artifacts/sets/external-humanevalplus.jsonl` byte for byte (under 3.12, 5 mutants differ only in `p_kill`, a field the scorer does not read) |
| Statistics | `(cd testwriter && uv run python infra/stats.py ../artifacts/test/openai_gpt-oss-20b ../artifacts/test/missiekahsay_gpt-oss-20b-testwriter)`: any two run folders under `artifacts/`, base first; `--items FILE` adds the interval with whole prompts resampled, `--by-module` the one by module | any machine. It recomputes the evaluations' intervals and shares the writeup states (the general check's come from `python -m testwriter.regress compare`). A run whose rows are split into `rows.1.jsonl.gz`, `rows.2.jsonl.gz`, … is read in order: their decompressed parts, in order, are its `rows.jsonl` |
| Tests | `cd testwriter && uv run --all-extras pytest -q` | any machine, Python 3.12 |

The open-source items, from `testwriter/` (each package and sdist is checked against its sha256 in the lock):

```bash
python3.12 -m pip install --no-deps --require-hashes --target runs/pkgs/site -r infra/pkg_requirements.txt
python3.12 -m pip download --no-deps --no-binary :all: --require-hashes -d runs/pkgs/sdist -r infra/pkg_requirements.txt
python3.12 -c "import pathlib, shutil; [shutil.unpack_archive(p, 'runs/pkgs/src') for p in sorted(pathlib.Path('runs/pkgs/sdist').iterdir())]"
git clone https://github.com/TheAlgorithms/Python runs/pkgs/TheAlgorithms-Python
git -C runs/pkgs/TheAlgorithms-Python checkout 30507bbe41397065728167fb09aa820f9fce8dc7
mkdir -p runs/sets && cp ../artifacts/sets/external-stdlib.jsonl runs/sets/
python3.12 infra/pkg_items.py --out-dir runs/sets/code --report runs/sets/code/report.json --workers 16
```

The published build ran these 16 workers with 16 CPUs reserved on Modal, in a container that showed 32. A function
whose calls run near the sandbox's time limit is left out, so a slower or busier machine can leave out a few more: a
rebuild held to 16 CPUs gave the same train and dev sets, and swapped one of the 122 test items (`maths.karatsuba` out,
the next function from TheAlgorithms/Python in). `artifacts/sets/` holds the sets as published.

`train.sh` runs two Halo recipes: `recipes/sft-lora.yaml` (stage 1, SFT from gpt-oss-20b, which made
[missiekahsay/gpt-oss-20b-testwriter-sft](https://huggingface.co/missiekahsay/gpt-oss-20b-testwriter-sft)) and
`recipes/grpo-offline-lora.yaml` (stage 2, offline GRPO, which made
[missiekahsay/gpt-oss-20b-testwriter](https://huggingface.co/missiekahsay/gpt-oss-20b-testwriter)). Stage 2 starts
from the published stage-1 model, because its groups are that model's own samples; stage 1 retrains that model from
the base. `judged_eval.sh`'s header says how the judges pass the model and seed, and which seeds give new items.

## The data, and how it was made

Published: [missiekahsay/testwriter-train](https://huggingface.co/datasets/missiekahsay/testwriter-train), configs
`sft` and `grpo`, the exact files the two stages trained on (each stage holds out 2 % of its file as its eval split).
From `testwriter/`:

```bash
for k in 0 1 2 3 4 5 6 7; do                      # train items: 8 blocks of 1,000 from the 31 train families
  python -m testwriter.generate --split train --seed $((1000000 + 1000 * k)) --n 1000 --out runs/sets/train-$k.jsonl
done
python -m testwriter.sft prompts --items runs/sets/train-{0..7}.jsonl --out runs/sets/train-prompts.jsonl
# gpt-oss-20b answers each of the 1,616 distinct prompts 8 times, at medium effort, on Modal in Halo's vLLM image
modal run infra/modal_eval.py --items runs/sets/train-prompts.jsonl --model openai/gpt-oss-20b --effort medium \
    --seeds 8 --gpu B200 --out runs/student/r1
# stage 1's rows: replies that scored 1.0 on their item and on up to 8 items sharing its prompt, 2 per prompt
python -m testwriter.sft rows --items runs/sets/train-{0..7}.jsonl --runs runs/student/r1/openai_gpt-oss-20b-medium \
    --teacher "self: openai/gpt-oss-20b, Halo vLLM image, B200" --per-item 2 --siblings 8 --out runs/sft/sft.jsonl
# stage 2's groups: the stage-1 model answers the same prompts 8 times; each reply is rewarded by its strict score
modal run infra/modal_eval.py --items runs/sets/train-prompts.jsonl --model <stage-1 model> --effort medium \
    --seeds 8 --gpu B200 --out runs/student/e2
python -m testwriter.sft groups --items runs/sets/train-{0..7}.jsonl --runs runs/student/e2/<run dir> \
    --out runs/grpo/grpo.jsonl
```

The generator and the selection are deterministic: the same seeds give the same items, and the same replies give
the same rows. The sampling is not; the published files are the samples the models were trained on. Built by this
code from the same replies, `sft.jsonl` gains a `meta.sampler` field the published file predates, so its sha256
differs while every message is the same. `python -m testwriter.contamination` checks training rows against every
evaluation set (exact and near duplicates, held-out families, evaluation ids and seeds).

## How it was run

On [Modal](https://modal.com), one GPU per job, in Halo's own images, mostly on a B200: the training data's sampling,
training, the dev evaluations, and the test-set evaluation with the base and trained model in one job.
`infra/modal_eval.py` serves a model with vLLM and samples it; `infra/modal_train.py` trains from the same recipes.
`testwriter/regress.py` is the general check (IFEval, MMLU-Pro, GSM8K, BFCL), base against trained, paired by item;
its header gives the commands. The open-source items were built on Modal's CPUs, in Linux. `artifacts/` holds the runs
behind the writeup's numbers: each evaluation's rows and summary, the training logs, the contamination reports and the
item sets. Inside these files, run names were replaced by the folder names, except in a few log lines (the stage-1
model's sampling path, which the GRPO data also carries, and the sinks check's own runs), and two logs lost a cost
figure; no result changed. The rows of the prompt, effort, seed, open-source, final-rerun and version-2 runs
(`prompts-*`, `effort-high-32768`, `both-high-32768`, `code-test`, `seeds-test`, `test-final`, `v2`) leave out the
models' reasoning text, to keep the changed files under the competition's 100 MB; every number reported is computed
from what they keep.

## License

Apache-2.0 (`LICENSE`), except `infra/halo/gpt-oss-harmony.jinja`: Halo's own template, copied unchanged, under the
Halo License (`infra/halo/SOURCE`).
