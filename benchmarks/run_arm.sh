#!/bin/zsh
# Serves Qwen3-0.6B on one arm of the benchmark, and runs three
# `vllm bench serve` workloads against it.
#
# Usage: benchmarks/run_arm.sh [-o DIR] <mps|applegpu|mlx> <rep> [smoke]
#   mps              arm A: vllm-metal's MPS backend
#   applegpu         arm B: our vLLM platform, with this checkout's Triton
#                    plugin and triton-plugin/
#   mlx              arm C: vllm-metal's default MLX backend
#   rep              the repetition number; summarize.py reads 1 and 2, and 0
#                    is for smoke tests
#   smoke            starts the server, sends one request and stops
#   -o DIR           the run's folder (default:
#                    benchmarks/runs/<YYYY-MM-DD>-<chip>); the outputs go into
#                    DIR/<arm>-r<rep>/, which must not exist yet
#   PYTHON=<python>  a Python with vLLM and vllm-metal (default: the
#                    repository's .venv/bin/python; a worktree has none, so
#                    give the main checkout's)
#   PORT=<port>      the port of the server (default 8123)
# The model must be in the Hugging Face cache.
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

# Sets the environment of the arm. Arms A and C unset VLLM_PLUGINS, so that
# vllm-metal's platform is active.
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
  # Refuses a plugin that `ninja -n` finds older than its sources, since the
  # numbers would then name the wrong code. The outer build always lists the
  # plugin's own external-project steps, so only its other steps count.
  if { ninja -C $REPO/build -n apple-triton-plugin | grep -v "'apple-triton-plugin'"
       ninja -C $REPO/build/triton-plugin -n; } 2>&1 | grep -q '^\['; then
    echo "the Triton plugin is older than its sources: run" \
      "ninja -C $REPO/build apple-triton-plugin" >&2
    exit 2
  fi
  export VLLM_PLUGINS=applegpu
  export APPLEGPU_TRITON_PLUGIN=$plugin
  export PYTHONPATH=$REPO/triton-plugin
  # Builds the GPU error check, because the platform runs a slower one without it.
  $PY -P -m triton_applegpu.vllm_plugin.gpu_error >/dev/null || exit 2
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

# Records the machine's state, the arm's environment, the model's snapshot and
# the commit, marked when the tree has changes outside benchmarks/results/.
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

# Serves with the same flags on every arm, so that only the platform differs.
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

# Runs one workload after two warmup requests, with random prompts, greedy
# decoding and EOS ignored, into <name>.json and <name>.log. Sets failed=1 when
# it fails.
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
