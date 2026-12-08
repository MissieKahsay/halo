#!/usr/bin/env bash
# The judged eval: serve MODEL with Halo's vLLM image, sample every test item once per seed, score each reply
# against the item's implementations, and print the mean strict score (the headline) with its spread over seeds.
#
#   bash infra/judged_eval.sh MODEL [SEED]
#
# Arguments:
# - MODEL: a Hugging Face id or a local path. Use openai/gpt-oss-20b for the base, and the published checkpoint for
#   the trained model.
# - SEED: run that one seed. Without it, seeds SEED0 to SEED0+SEEDS-1 run (default 0, 1, 2).
#
# Environment:
# - VLLM_SERVER_URL: use a vLLM server already serving MODEL instead of starting one. It must be launched as below,
#   with this repository's template and the image's reasoning parser:
#     vllm serve MODEL --dtype auto --max-model-len 20480 --gpu-memory-utilization 0.92 \
#       --chat-template infra/halo/gpt-oss-harmony.jinja \
#       --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
#   The name it serves the model under is read from its /v1/models.
# - ITEMS: another item file, such as fresh items (below). The default is the registered test set, checked by hash.
# - WORK: where outputs go (default $TMPDIR/testwriter-eval).
#
# Fresh items, new items of the same kind that nobody has seen: the generator makes them for any seed, and the
# same seed always gives the same items. Our own sets used seeds below 10,000,000: the training items
# (1,000,000-1,007,999), the dev set we chose checkpoints on and hold back (2,000,000-2,004,399), the test set
# published as testwriter-eval (3,000,000-3,000,296), and our probes. Every seed from 10,000,000 up gives new
# items. A family's contract text can repeat across seeds, since its parameters take few values; the probe inputs
# and the mutants kept are drawn anew.
#   python3 -m testwriter.generate --split heldout --seed 10000000 --n 297 --out /tmp/fresh.jsonl
#   ITEMS=/tmp/fresh.jsonl bash infra/judged_eval.sh MODEL
#
# Inside Halo's vLLM image (vllm on PATH) it runs `vllm serve` itself; elsewhere it starts that image with Docker.
# The scorer is standard-library Python. It downloads public files only, uploads nothing, and writes only under
# WORK (default $TMPDIR/testwriter-eval), outside the repository tree.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?usage: judged_eval.sh MODEL [SEED]}
SEEDS=${SEEDS:-3}
SEED0=${SEED0:-0}
if [ -n "${2:-}" ]; then SEED0=$2; SEEDS=1; fi
PORT=${PORT:-8000}
IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
TEMPLATE=$PWD/infra/halo/gpt-oss-harmony.jinja
ITEMS=${ITEMS:-}
ITEMS_URL=${ITEMS_URL:-https://huggingface.co/datasets/missiekahsay/testwriter-eval/resolve/main/test.jsonl}
ITEMS_SHA256=7a10c06733b8324c6409df2325a71f054206442adb7a082f4c1c8ec46948d05e
WORK=${WORK:-${TMPDIR:-/tmp}/testwriter-eval}
OUT=${OUT:-$WORK/$(echo "$MODEL" | tr '/' '_')}
PY=$(command -v python3 || command -v python)
mkdir -p "$WORK"

if [ -z "$ITEMS" ]; then
  ITEMS=$WORK/test.jsonl
  [ -f "$ITEMS" ] || "$PY" -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
    "${ITEMS_URL:?set ITEMS or ITEMS_URL}" "$ITEMS"     # Python, which the image has, not curl, which it may not
  got=$("$PY" -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$ITEMS")
  [ "$got" = "$ITEMS_SHA256" ] || { echo "test set hash $got, expected $ITEMS_SHA256"; exit 1; }
fi

SERVE_ARGS=(--port "$PORT" --served-model-name m --dtype auto --max-model-len 20480 --gpu-memory-utilization 0.92
            --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss)
BASE_URL=http://localhost:$PORT/v1
NAME=m
if [ -n "${VLLM_SERVER_URL:-}" ]; then
  BASE_URL=${VLLM_SERVER_URL%/}
  case "$BASE_URL" in */v1) ;; *) BASE_URL=$BASE_URL/v1 ;; esac
  stop() { :; }
elif command -v vllm >/dev/null 2>&1 && [ -f /opt/gpt_oss_reasoning_parser.py ]; then
  vllm serve "$MODEL" "${SERVE_ARGS[@]}" --chat-template "$TEMPLATE" > "$WORK/vllm.log" 2>&1 &
  server=$!
  stop() { kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; }
else
  name=testwriter-eval-$$
  docker run -d --rm --name "$name" --gpus all --ipc=host -p "$PORT:$PORT" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" -v "$TEMPLATE:/tw/harmony.jinja:ro" \
    "$IMAGE" "$MODEL" "${SERVE_ARGS[@]}" --chat-template /tw/harmony.jinja > /dev/null
  stop() { docker rm -f "$name" > /dev/null 2>&1 || true; }
fi
trap stop EXIT

for _ in $(seq 1 360); do    # up to 30 minutes for the download and load
  if "$PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=5)" \
      "${BASE_URL%/v1}/health" 2>/dev/null; then break; fi
  sleep 5
done
if [ -n "${VLLM_SERVER_URL:-}" ]; then
  NAME=$("$PY" -c "import json,sys,urllib.request; print(json.load(urllib.request.urlopen(sys.argv[1]))['data'][0]['id'])" \
         "$BASE_URL/models")
fi

"$PY" -m testwriter.evaluate run --items "$ITEMS" --out "$OUT" --model "$NAME" \
  --base-url "$BASE_URL" --seeds "$SEEDS" --seed0 "$SEED0" \
  --temperature 1.0 --top-p 1.0 --max-tokens 16384 --reasoning-effort medium --concurrency 64
