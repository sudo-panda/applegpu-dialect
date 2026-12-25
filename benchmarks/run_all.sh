#!/bin/zsh
# Runs the whole benchmark: the attention ablation on arms A (mps) and B
# (applegpu) with ablate_attention.py, then the serving benchmark for arms A,
# B and C (mlx) with run_arm.sh, then summarize.py.
#
# Usage: benchmarks/run_all.sh [-o DIR]
#   -o DIR   the run's folder, which must not exist yet (default:
#            benchmarks/runs/<YYYY-MM-DD>-<chip>, e.g. 2026-12-19-m4)
#
# Each part runs its arms in alternating order, so that a slow phase of the
# machine does not fall on one arm only: the ablation runs mps full, mps skip,
# applegpu full, applegpu skip, twice; the serving benchmark runs A, B, C,
# twice (repetitions 1 and 2).
#
# Checks the power source (`pmset -g batt`) before it starts, before each
# ablation process, before each run_arm.sh call and before the summary. On
# battery power it stops there and writes no summary, since every arm runs
# slower on battery than on AC power.
#
# The raw outputs go into DIR (git ignores benchmarks/runs/):
# ablation/<arm>-<full|skip>-<n>.json and .log, <arm>-r<rep>/ (see
# run_arm.sh) and run_all.log, this script's output with the exit status of
# each part (its own is 1 if any failed). When every part succeeded,
# summarize.py writes this machine's summary,
# benchmarks/results/<chip>-<memory>gb.md, over the one there. That is the
# only file a run changes in the working tree: commit it to publish the
# numbers, or drop it (`git restore` it, or delete it if it is new).
#
# Python: as for run_arm.sh, the repository's .venv/bin/python or the one the
# PYTHON environment variable names. A worktree has no .venv: run with
# PYTHON=<main checkout>/.venv/bin/python.
set -u
setopt pipe_fail
SELF=${0:A}
usage() {
  sed -n '2,/^[^#]/s/^# \{0,1\}//p' $SELF >&2
  exit 2
}
typeset -a opt_out
zparseopts -D -F -- o:=opt_out || usage
(( $# == 0 )) || usage

BENCH=${SELF:h}
export PYTHON=${PYTHON:-${BENCH:h}/.venv/bin/python}
if ! command -v $PYTHON >/dev/null; then
  echo "no Python at $PYTHON: set PYTHON to one with vLLM and vllm-metal" >&2
  exit 2
fi
# Fails, with the reason, when the Mac draws from battery power.
check_power() {
  [[ $(pmset -g batt) != *"'Battery Power'"* ]] && return 0
  echo "the Mac draws from battery power, which slows every arm:" \
    "connect it to AC power and run again" >&2
  return 1
}
check_power || exit 1
chip=$(sysctl -n machdep.cpu.brand_string)
chip=${${chip#Apple }:l}
RUN=${${opt_out[2]:-$BENCH/runs/$(date +%F)-${chip// /-}}:a}
if [[ -e $RUN ]]; then
  echo "$RUN exists: choose another run folder with -o" >&2
  exit 1
fi
mkdir -p $RUN/ablation

# Runs the parts in a subshell, the first command of the pipeline. So each
# `exit 1` in it stops the run, and pipe_fail makes the script's exit status 1.
{
  failed=0
  for n in 1 2; do
    for arm in mps applegpu; do
      for mode in full skip; do
        check_power || exit 1
        run=$arm-$mode-$n
        $PYTHON -I $BENCH/ablate_attention.py $arm $mode $RUN/ablation/$run.json \
          > $RUN/ablation/$run.log 2>&1
        rc=$?
        echo "ablation $run exit $rc"
        (( rc == 0 )) || failed=1
      done
    done
  done
  for rep in 1 2; do
    for arm in mps applegpu mlx; do
      check_power || exit 1
      $BENCH/run_arm.sh -o $RUN $arm $rep
      rc=$?
      echo "serve $arm r$rep exit $rc"
      (( rc == 0 )) || failed=1
    done
  done
  check_power || exit 1
  if (( failed )); then
    echo "a part failed, so the summary was not written;" \
      "to write it anyway: python3 -I $BENCH/summarize.py $RUN"
  else
    $PYTHON -I $BENCH/summarize.py $RUN || failed=1
  fi
  (( ! failed ))
} 2>&1 | tee $RUN/run_all.log
