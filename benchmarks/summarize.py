"""Summarizes one benchmark run as this machine's summary in Markdown,
benchmarks/results/<chip>-<memory>gb.md (e.g. m4-16gb.md), over the one there.

Serving: for each workload and metric, the median of repetitions 1 and 2 per
arm with their range, and the ratio of each other arm to arm A. Only the arms
in the run get a column, in the order A (mps), B (applegpu), C (mlx); so a
run of arms A and C has no column for arm B. Attention ablation: for each arm
in the run, the median of all full and all skip times, and attention's share
of the full time. The header names the chip and memory, the run's date and
macOS version, and the commit it measured when the run recorded one
(run_arm.sh's machine-before.txt).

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

# The arms, in the order of the columns: (run_arm.sh's name, letter, label).
ARMS = [
    ("mps", "A", "vllm-metal MPS"),
    ("applegpu", "B", "applegpu"),
    ("mlx", "C", "vllm-metal MLX"),
]

# Serving benchmark: {(arm, workload): [result of each repetition]}.
serving = {}
for p in sorted(glob.glob(f"{RUN}/*-r[12]/W*.json")):
    arm = os.path.basename(os.path.dirname(p)).rsplit("-r", 1)[0]
    with open(p) as f:
        serving.setdefault((arm, os.path.basename(p)[:-5]), []).append(json.load(f))
workloads = sorted({w for _, w in serving})
dates = sorted(r["date"] for runs in serving.values() for r in runs if "date" in r)
arms = [a for a in ARMS if any(arm == a[0] for arm, _ in serving)]

# Attention ablation: {arm: {mode: [result of each process]}}. A JSON without
# "arm" counts as arm A, since older runs measured only arm A.
abl = {}
for p in sorted(glob.glob(f"{RUN}/ablation/*.json")):
    with open(p) as f:
        d = json.load(f)
    abl.setdefault(d.get("arm", "mps"), {"full": [], "skip": []})[d["mode"]].append(d)

# The platforms that the run measured, for the title.
names = {arm for arm, _ in serving} | set(abl)
title = "vllm-metal"
if "applegpu" in names:
    title = "applegpu and vllm-metal" if names - {"applegpu"} else "applegpu"
about = "Run"
if dates:
    about += f" of {dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:8]}"
if macos:
    about += f" on macOS {macos}"
if commits:
    about += f", at commit{'s' if len(commits) > 1 else ''} " + ", ".join(map(commit, commits))
lines = [f"# Qwen3-0.6B on {title} ({chip}, {mem} GB)", "", about + ".", ""]

metrics = [
    ("median_ttft_ms", "TTFT p50 (ms)"),
    ("p99_ttft_ms", "TTFT p99 (ms)"),
    ("median_tpot_ms", "TPOT p50 (ms)"),
    ("p99_tpot_ms", "TPOT p99 (ms)"),
    ("output_throughput", "output tok/s"),
]
# The ratio of each other arm to arm A, when the run has arm A.
ratios = [a for a in arms if a[0] != "mps"] if any(a[0] == "mps" for a in arms) else []
header = ["metric"] + [f"{letter}: {label}" for _, letter, label in arms]
header += [f"{letter}/A" for _, letter, _ in ratios]
lines += ["## Serving (`vllm serve` + `vllm bench serve`; median of repetitions, range in brackets)", ""]
for w in workloads:
    lines += [f"### {w}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    per_arm = {arm: serving.get((arm, w), []) for arm, _, _ in arms}
    for key, label in metrics:
        values = {arm: [r[key] for r in per_arm[arm] if key in r] for arm, _, _ in arms}
        if not any(values.values()):
            continue
        cells = [spread(values[arm]) if values[arm] else "–" for arm, _, _ in arms]
        a = values.get("mps")
        cells += [f"{med(values[arm]) / med(a):.2f}×" if a and values[arm] else "–"
                  for arm, _, _ in ratios]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    failed = sum(r.get("failed", 0) for rs in per_arm.values() for r in rs)
    runs = ", ".join(f"{letter} {len(per_arm[arm])}" for arm, letter, _ in arms)
    lines += ["", f"Runs: {runs}; failed requests: {failed}", ""]

rows = [
    ("prefill 4096 tokens, batch 1 (s)", "prefill_4096_b1"),
    ("decode step, batch 1 (ms)", "decode_step_ms_b1"),
    ("decode step, batch 8 (ms)", "decode_step_ms_b8"),
]
for arm, letter, _ in ARMS:
    modes = abl.get(arm)
    if not modes or not modes["full"] or not modes["skip"]:
        continue
    lines += [
        f"## Attention's share on arm {letter} (offline, one process; attention kernel and KV write skipped)",
        "",
        "| measurement | full | attention skipped | attention share |",
        "|---|---|---|---|",
    ]
    for label, key in rows:
        f_ = med([x for d in modes["full"] for x in d[key]])
        s_ = med([x for d in modes["skip"] for x in d[key]])
        lines.append(f"| {label} | {f_:.3f} | {s_:.3f} | {(f_ - s_) / f_ * 100:.0f}% |")
    lines += ["", f"Processes: full {len(modes['full'])}, skip {len(modes['skip'])}; {modes['full'][0]['reps']} timed repetitions each after one warmup.", ""]

os.makedirs(RESULTS, exist_ok=True)
out = os.path.join(RESULTS, f"{chip.lower().replace(' ', '-')}-{mem}gb.md")
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
print(os.path.relpath(out))
