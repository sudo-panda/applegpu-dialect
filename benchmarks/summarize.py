"""Summarize one benchmark run as this machine's summary in Markdown,
benchmarks/results/<chip>-<memory>gb.md (e.g. m4-16gb.md), over the one there.

Serving: for each workload and metric, the median of repetitions 1 and 2 per
arm with their range, and the ratio of arm C to arm A. Attention ablation: the
median of all full and all skip times, and attention's share of the full time.
The header names the chip and memory, the run's date and macOS version, and
the commit it measured when the run recorded one (run_arm.sh's
machine-before.txt).

Usage: python3 -I benchmarks/summarize.py <run-dir>
  <run-dir> is a run's folder of raw outputs, e.g.
  benchmarks/runs/2026-12-19-m4. Prints the summary's path. Any Python 3 runs
  it: it needs only the standard library.
"""

import glob
import json
import os
import re
import statistics
import sys

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    sys.exit(__doc__)
RUN = sys.argv[1]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def med(xs):
    return statistics.median(xs)


def spread(xs):
    return f"{med(xs):.1f} ({min(xs):.1f}–{max(xs):.1f})"


def machine():
    """Chip, memory in GB, macOS version and the commits from machine-before.txt."""
    chip = mem = macos = None
    commits = set()
    for p in sorted(glob.glob(f"{RUN}/*-r*/machine-before.txt")):
        with open(p) as f:
            for line in f.read().splitlines():
                if line.startswith("Apple ") and not chip:
                    chip = line.removeprefix("Apple ")
                elif line.isdigit() and not mem:
                    mem = int(line) >> 30
                elif re.fullmatch(r"\d+(\.\d+)+", line) and not macos:
                    macos = line
                elif line.startswith("commit "):
                    commits.add(line.removeprefix("commit "))
    return chip, mem, macos, sorted(commits)


def commit(c):
    """`abc1234`, followed by " with uncommitted changes" when recorded."""
    rev, _, rest = c.partition(" ")
    return f"`{rev}` {rest}".rstrip()


chip, mem, macos, commits = machine()
if not chip or not mem:
    sys.exit(f"no chip and memory in {RUN}/*-r*/machine-before.txt")

# Serving benchmark: {(arm, workload): [result of each repetition]}.
serving = {}
for p in sorted(glob.glob(f"{RUN}/*-r[12]/W*.json")):
    arm = os.path.basename(os.path.dirname(p)).rsplit("-r", 1)[0]
    with open(p) as f:
        serving.setdefault((arm, os.path.basename(p)[:-5]), []).append(json.load(f))
workloads = sorted({w for _, w in serving})
dates = sorted(r["date"] for runs in serving.values() for r in runs if "date" in r)

about = "Run"
if dates:
    about += f" of {dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:8]}"
if macos:
    about += f" on macOS {macos}"
if commits:
    about += f", at commit{'s' if len(commits) > 1 else ''} " + ", ".join(map(commit, commits))
lines = [f"# Qwen3-0.6B on vllm-metal ({chip}, {mem} GB)", "", about + ".", ""]

metrics = [
    ("median_ttft_ms", "TTFT p50 (ms)"),
    ("p99_ttft_ms", "TTFT p99 (ms)"),
    ("median_tpot_ms", "TPOT p50 (ms)"),
    ("p99_tpot_ms", "TPOT p99 (ms)"),
    ("output_throughput", "output tok/s"),
]
lines += ["## Serving (`vllm serve` + `vllm bench serve`; median of repetitions, range in brackets)", ""]
for w in workloads:
    lines += [f"### {w}", "", "| metric | A: vllm-metal MPS | C: vllm-metal MLX | C/A |", "|---|---|---|---|"]
    per_arm = {arm: serving.get((arm, w), []) for arm in ("mps", "mlx")}
    for key, label in metrics:
        a = [r[key] for r in per_arm["mps"] if key in r]
        c = [r[key] for r in per_arm["mlx"] if key in r]
        if not a or not c:
            continue
        lines.append(f"| {label} | {spread(a)} | {spread(c)} | {med(c) / med(a):.2f}× |")
    failed = sum(r.get("failed", 0) for rs in per_arm.values() for r in rs)
    lines += ["", f"Runs: A {len(per_arm['mps'])}, C {len(per_arm['mlx'])}; failed requests: {failed}", ""]

# Attention ablation.
abl = {"full": [], "skip": []}
for p in sorted(glob.glob(f"{RUN}/ablation/*.json")):
    with open(p) as f:
        d = json.load(f)
    abl[d["mode"]].append(d)
if abl["full"] and abl["skip"]:
    lines += [
        "## Attention's share on arm A (offline, one process; attention kernel and KV write skipped)",
        "",
        "| measurement | full | attention skipped | attention share |",
        "|---|---|---|---|",
    ]

    def pooled(mode, key):
        return [x for d in abl[mode] for x in d[key]]

    rows = [
        ("prefill 4096 tokens, batch 1 (s)", "prefill_4096_b1"),
        ("decode step, batch 1 (ms)", "decode_step_ms_b1"),
        ("decode step, batch 8 (ms)", "decode_step_ms_b8"),
    ]
    for label, key in rows:
        f_, s_ = med(pooled("full", key)), med(pooled("skip", key))
        lines.append(f"| {label} | {f_:.3f} | {s_:.3f} | {(f_ - s_) / f_ * 100:.0f}% |")
    lines += ["", f"Processes: full {len(abl['full'])}, skip {len(abl['skip'])}; {abl['full'][0]['reps']} timed repetitions each after one warmup.", ""]

os.makedirs(RESULTS, exist_ok=True)
out = os.path.join(RESULTS, f"{chip.lower().replace(' ', '-')}-{mem}gb.md")
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
print(os.path.relpath(out))
