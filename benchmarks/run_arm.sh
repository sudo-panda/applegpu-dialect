#!/bin/zsh
# Serves Qwen3-0.6B on one arm of the benchmark (one of the platforms that it
# compares) and runs three `vllm bench serve` workloads against it, as
# vllm-metal's docs/benchmarking-macos.md describes (in deps/vllm-metal/ after
# utils/setup.sh --with-vllm).
#
# Usage: benchmarks/run_arm.sh [-o DIR] <mps|applegpu|mlx> <rep> [smoke]
#   mps       arm A: vllm-metal with VLLM_METAL_BACKEND=mps (its hand-written
#             Metal attention)
#   applegpu  arm B: our vLLM platform (VLLM_PLUGINS=applegpu), which compiles
#             vLLM's Triton attention with the Triton plugin of this checkout's
#             build (APPLEGPU_TRITON_PLUGIN, read from build/test/lit.site.cfg.py)
#             and imports triton_applegpu from this checkout's triton-plugin/
#             (PYTHONPATH); it refuses a plugin that `ninja -n` finds older
#             than its sources, since the numbers would name the wrong code
#   mlx       arm C: vllm-metal's default MLX backend
#   rep       repetition number; outputs go into DIR/<arm>-r<rep>/, which must
#             not exist yet (summarize.py reads repetitions 1 and 2; 0 is for
#             smoke tests)
#   smoke     start the server, send one request, stop (no benchmark)
#   -o DIR    the run's folder (default: benchmarks/runs/<YYYY-MM-DD>-<chip>,
#             e.g. 2026-12-19-m4; git ignores benchmarks/runs/)
#
# Every arm gets the same `vllm serve` flags, so only the platform differs.
# Arms A and C unset VLLM_PLUGINS, so that vllm-metal's platform is active.
#
# Workloads, random prompts with greedy decoding and EOS ignored, after two
# warmup requests:
#   W1-chat-512in-256out-c1    8 requests, one at a time
#   W2-long-4096in-128out-c1   8 requests, one at a time
#   W3-batch-512in-256out-c8   16 requests, 8 at a time
# Each writes <workload>.json (`vllm bench serve --save-detailed`) and
# <workload>.log; the exit status is 1 if any of them failed. The folder also
# gets server.log, startup.txt (seconds until the server answered), smoke.json
# in smoke mode, machine-before.txt (date, macOS, chip, memory, power source,
# thermal state, GPU utilization, the arm's VLLM_*, PYTORCH_*, APPLEGPU_* and
# PYTHONPATH variables, the model's snapshot, and the repository's commit,
# marked when the tree has uncommitted changes outside benchmarks/results/)
# and machine-after.txt.
#
# Python: the repository's .venv/bin/python (utils/setup.sh --with-vllm), or the
# one the PYTHON environment variable names. A worktree has no .venv: run with
# PYTHON=<main checkout>/.venv/bin/python. vLLM reads Qwen/Qwen3-0.6B from the
# Hugging Face cache (HF_HUB_OFFLINE=1). PORT sets the server's port (default
# 8123).
set -u
SELF=${0:A}
usage() {
  sed -n '2,/^[^#]/s/^# \{0,1\}//p' $SELF >&2
  exit 2
}
typeset -a opt_out
zparseopts -D -F -- o:=opt_out || usage
(( $# == 2 )) || [[ $# == 3 && $3 == smoke ]] || usage
ARM=$1
REP=$2
MODE=${3:-bench}

BENCH=${SELF:h}
REPO=${BENCH:h}
PY=${PYTHON:-$REPO/.venv/bin/python}
if ! command -v $PY >/dev/null; then
  echo "no Python at $PY: set PYTHON to one with vLLM and vllm-metal" >&2
  exit 2
fi
VLLM=($PY -P -m vllm.entrypoints.cli.main)
MODEL=Qwen/Qwen3-0.6B
chip=$(sysctl -n machdep.cpu.brand_string)
chip=${${chip#Apple }:l}
RUN=${${opt_out[2]:-$BENCH/runs/$(date +%F)-${chip// /-}}:a}
OUT=$RUN/$ARM-r$REP
PORT=${PORT:-8123}

export VLLM_ENABLE_V1_MULTIPROCESSING=1
export HF_HUB_OFFLINE=1
if [[ $ARM == mps ]]; then
  unset VLLM_PLUGINS
  export VLLM_METAL_BACKEND=mps
  export PYTORCH_ENABLE_MPS_FALLBACK=0
elif [[ $ARM == applegpu ]]; then
  site=$REPO/build/test/lit.site.cfg.py
  plugin=$(sed -n 's/^config\.apple_triton_plugin = "\(.*\)"$/\1/p' $site 2>/dev/null)
  if [[ ! -f $plugin ]]; then
    echo "no Triton plugin named in $site: build this checkout with Triton" >&2
    exit 2
  fi
  if ! command -v ninja >/dev/null; then
    echo "no ninja on PATH to check that the Triton plugin is up to date" >&2
    exit 2
  fi
  # The outer build always lists the plugin's own external-project steps, so
  # only its other steps (the applegpu libraries) and the plugin's build count.
  if { ninja -C $REPO/build -n apple-triton-plugin | grep -v "'apple-triton-plugin'"
       ninja -C $REPO/build/triton-plugin -n; } 2>&1 | grep -q '^\['; then
    echo "the Triton plugin is older than its sources: run" \
      "ninja -C $REPO/build apple-triton-plugin" >&2
    exit 2
  fi
  export VLLM_PLUGINS=applegpu
  export APPLEGPU_TRITON_PLUGIN=$plugin
  export PYTHONPATH=$REPO/triton-plugin
elif [[ $ARM == mlx ]]; then
  unset VLLM_PLUGINS
else
  echo "unknown arm $ARM" >&2
  exit 2
fi

if [[ -e $OUT ]]; then
  echo "$OUT exists: choose another repetition or run folder (-o)" >&2
  exit 1
fi
if lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port $PORT is busy" >&2
  exit 1
fi
mkdir -p $OUT

{
  date
  sw_vers -productVersion
  sysctl -n machdep.cpu.brand_string hw.memsize
  pmset -g batt | head -1
  pmset -g therm
  ioreg -r -c AGXAccelerator -d 1 | grep -oE '"Device Utilization %"=[0-9]+'
  env | grep -E '^((VLLM|PYTORCH|APPLEGPU)_|PYTHONPATH=)' | sort
  $PY -I -c 'import os, sys, huggingface_hub as h
path = h.snapshot_download(sys.argv[1], local_files_only=True)
print(sys.argv[1], os.path.basename(path))' $MODEL
  if rev=$(git -C $REPO rev-parse --short HEAD 2>/dev/null); then
    dirty=$(git -C $REPO status --porcelain -- . ':(exclude)benchmarks/results')
    echo "commit $rev${dirty:+ with uncommitted changes}"
  fi
} > $OUT/machine-before.txt 2>&1

$VLLM serve $MODEL \
  --host 127.0.0.1 --port $PORT --served-model-name bench \
  --dtype bfloat16 --max-model-len 4608 --max-num-seqs 8 \
  --max-num-batched-tokens 2048 --block-size 16 \
  --kv-cache-memory-bytes 2147483648 \
  --no-enable-prefix-caching --generation-config vllm \
  > $OUT/server.log 2>&1 &
SERVER=$!

stop_server() {
  kill -INT $SERVER 2>/dev/null
  for _ in {1..60}; do
    kill -0 $SERVER 2>/dev/null || break
    sleep 1
  done
  if kill -0 $SERVER 2>/dev/null; then
    pkill -9 -P $SERVER  # the engine core, which holds the model and KV cache
    kill -9 $SERVER
  fi
  wait $SERVER 2>/dev/null
}
trap stop_server EXIT

ready=0
for i in {1..300}; do
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "server exited; see $OUT/server.log" >&2
    exit 1
  fi
  sleep 1
done
if (( ! ready )); then
  echo "server not ready after ${i}s; see $OUT/server.log" >&2
  exit 1
fi
echo "server ready after ${i}s" | tee $OUT/startup.txt

if [[ $MODE == smoke ]]; then
  curl -s http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"bench","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
    | tee $OUT/smoke.json
  echo
  exit 0
fi

bench() {
  local name=$1 input=$2 output=$3 prompts=$4 conc=$5
  $VLLM bench serve --model $MODEL --served-model-name bench \
    --backend openai --base-url http://127.0.0.1:$PORT --endpoint /v1/completions \
    --dataset-name random --random-input-len $input --random-output-len $output \
    --random-range-ratio 0 --num-prompts $prompts --num-warmups 2 \
    --request-rate inf --max-concurrency $conc --ignore-eos --temperature 0 --seed 713 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir $OUT --result-filename $name.json \
    > $OUT/$name.log 2>&1
  local rc=$?
  echo "$name exit $rc"
  (( rc == 0 )) || failed=1
}
failed=0

bench W1-chat-512in-256out-c1 512 256 8 1
bench W2-long-4096in-128out-c1 4096 128 8 1
bench W3-batch-512in-256out-c8 512 256 16 8

{
  date
  pmset -g therm
  ioreg -r -c AGXAccelerator -d 1 | grep -oE '"Device Utilization %"=[0-9]+'
} > $OUT/machine-after.txt 2>&1
exit $failed
