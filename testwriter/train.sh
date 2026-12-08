#!/usr/bin/env bash
# The training command (run.command): trains both published models again, each from what it was trained on, on one
# B200 inside Halo's public image (public.ecr.aws/whitecircle/halo:blackwell-1.3.0). From the repository root:
#
#   bash testwriter/train.sh [OUT] [--field=value ...]
#
#   1. SFT from unsloth/gpt-oss-20b-BF16 on the verified replies    -> OUT/sft/checkpoint-102
#      (the published stage-1 model, missiekahsay/gpt-oss-20b-testwriter-sft)
#   2. offline GRPO from the published stage-1 model on its groups  -> OUT/grpo/checkpoint-371, the trained model
#      (missiekahsay/gpt-oss-20b-testwriter)
#
# Stage 2 starts from the published stage-1 model, not from stage 1's output here. Offline GRPO learns from replies
# one model sampled, and the groups were sampled from that model, so the trained model descends from it: this is the
# run that made it. Stage 1 here retrains that model from the base, to show the first stage reproduces too.
#
# OUT must be absent or empty, outside the repository; by default a new directory under $TMPDIR. Further arguments
# are field overrides for both stages: `--max_steps=2 --logging_steps=1` checks the whole command in a few minutes of
# GPU instead of 60 (measured from a fresh clone, rounded up). Every model and dataset it reads is public: it needs
# no token, uploads nothing and installs nothing.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
case "${1:-}" in
  "" | --*) out=$(mktemp -d "${TMPDIR:-/tmp}/testwriter.XXXXXX") ;;
  *) out=$1; shift ;;
esac
case "$out" in
  "$root" | "$root"/*) echo "train.sh: OUT must be outside the repository: $out" >&2; exit 2 ;;
  /*) ;;
  *) echo "train.sh: OUT must be an absolute path: $out" >&2; exit 2 ;;
esac
if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then echo "train.sh: OUT must be absent or empty: $out" >&2; exit 2; fi
last() {  # the highest-numbered save, which must be a whole model
  local dir
  dir=$(find "$1" -maxdepth 1 -name 'checkpoint-*' 2>/dev/null | awk -F'checkpoint-' '{print $NF "\t" $0}' \
        | sort -n | tail -1 | cut -f2)
  [ -n "$dir" ] && [ -f "$dir/config.json" ] || { echo "train.sh: no saved model in $1" >&2; exit 1; }
  echo "$dir"
}

halo launch sft "$here/recipes/sft-lora.yaml" --output_dir="$out/sft" "$@"
sft=$(last "$out/sft")
echo "train.sh: stage 1 retrained the stage-1 model as $sft"
halo launch grpo/offline "$here/recipes/grpo-offline-lora.yaml" --output_dir="$out/grpo" "$@"
model=$(last "$out/grpo")
echo "train.sh: the trained model is $model"
