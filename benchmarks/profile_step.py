"""Profiles one case of Qwen3-0.6B on one arm of the benchmark. Prints the
GPU's time by kernel and its idle time, and the CPU's time in the launch paths.

Usage: <python> -I benchmarks/profile_step.py <mps|applegpu> <decode1|decode8|prefill> [<run-dir>]
       <python> -I benchmarks/profile_step.py --analyze <mps|applegpu> <case> <run-dir>
       <python> -I benchmarks/profile_step.py --compare <case> <run-dir>...
  decode1    a decode step of 1 request after a 512-token prompt
  decode8    a decode step of 8 requests after 512-token prompts
  prefill    a prefill of one 4096-token prompt
  <run-dir>  gets the traces and <arm>-<case>.summary.json; the default is
             benchmarks/runs/<YYYY-MM-DD>-<chip>-profile
  --analyze  prints the breakdown of an earlier run again
  --compare  prints applegpu - mps for each part, as the mean over the run folders
  <python> and arm B's build are as in ablate_attention.py. xctrace needs Xcode.
"""

import bisect
import collections
import cProfile
import ctypes
import datetime
import functools
import glob
import json
import os
import pstats
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

ARMS = ("mps", "applegpu")
# Gives each case: requests, prompt tokens, output tokens.
CASES = {"decode1": (1, 512, 257), "decode8": (8, 512, 257), "prefill": (1, 4096, 1)}
MODEL = "Qwen/Qwen3-0.6B"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Gives the measured decode steps: STEPS steps from decode step FIRST_STEP
# (counted from 0), and COUNT_STEPS of them for the operation count.
FIRST_STEP, STEPS, COUNT_STEPS = 2, 200, 10
PLAIN_RUNS = 3
TRACED_RUNS = {"decode1": 1, "decode8": 1, "prefill": 2}
# Gives the instruments that each trace adds to the Metal System Trace: the
# light trace measures busy and idle time; the counters trace's shader
# profiler splits the busy time by shader, but can change the GPU's speed.
TRACES = {"light": [], "counters": ["--instrument", "Metal GPU Counters"]}
# Gives the seconds that each process waits for the other's next file, and
# the seconds that the worker waits to cool down before each measured pass.
LOAD_TIMEOUT, COOL_TIMEOUT = 900, 900
# Names the values of NSProcessInfo's thermalState.
THERMAL = ("nominal", "fair", "serious", "critical")


def clock():
    """Returns CLOCK_UPTIME_RAW in ns, the clock of the trace."""
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


@functools.cache
def objc():
    """Returns send(obj, selector), which sends an Objective-C message with
    no arguments and returns the result as an int, and objc_getClass."""
    lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    lib.objc_getClass.restype = lib.sel_registerName.restype = ctypes.c_void_p
    lib.objc_getClass.argtypes = lib.sel_registerName.argtypes = [ctypes.c_char_p]
    msg_send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
        ctypes.cast(lib.objc_msgSend, ctypes.c_void_p).value)
    return lambda obj, selector: msg_send(obj, lib.sel_registerName(selector)), lib.objc_getClass


def thermal_state():
    """Returns the Mac's thermal state, a name in THERMAL. A Mac that is not
    nominal can slow its CPU and GPU, by a different amount in each run."""
    send, get_class = objc()
    return THERMAL[send(send(get_class(b"NSProcessInfo"), b"processInfo"), b"thermalState")]


def cool_down():
    """Waits until the thermal state is nominal, for at most COOL_TIMEOUT
    seconds. Returns the thermal state."""
    deadline = time.time() + COOL_TIMEOUT
    while thermal_state() != "nominal" and time.time() < deadline:
        time.sleep(5)
    return thermal_state()


# ---------------------------------------------------------------- worker --

TIME = collections.Counter()   # region -> ns, inclusive
CALLS = collections.Counter()  # region or "kernel <name>" -> calls
TRITON_KERNELS = set()         # the kernels that triton_applegpu's driver loaded
RUN = None                     # the Run of the case in progress


def timed(region, fn):
    """Returns `fn`, which also adds its time to TIME[region] and its calls
    to CALLS[region]."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            TIME[region] += time.perf_counter_ns() - start
            CALLS[region] += 1
    return wrapper


class CountedKernel:
    """Calls a kernel of torch.mps.compile_shader or load_metallib, and
    counts each call in CALLS["kernel <name>"]. Passes other attributes
    through."""

    def __init__(self, kernel, name):
        self._kernel, self._key = kernel, "kernel " + name

    def __call__(self, *args, **kwargs):
        CALLS[self._key] += 1
        return self._kernel(*args, **kwargs)

    def __getattr__(self, attr):
        return getattr(self._kernel, attr)


class CountedLibrary:
    """Gives each kernel of a shader library as a CountedKernel."""

    def __init__(self, library):
        self._library = library

    def __getattr__(self, name):
        attr = getattr(self._library, name)
        return CountedKernel(attr, name) if callable(attr) else attr


def count_metal_kernels():
    """Makes torch.mps.compile_shader and load_metallib return a
    CountedLibrary. Counts only the kernels loaded after this call."""
    import torch
    for name in ("compile_shader", "load_metallib"):
        original = getattr(torch.mps, name)
        setattr(torch.mps, name, functools.wraps(original)(
            lambda *args, _load=original, **kwargs: CountedLibrary(_load(*args, **kwargs))))


def install_timers(arm):
    """Puts timers (timed) around the runner, Triton's launch, the attention
    backend and the driver's launch functions. Calls Run.step at each
    execute_model that is not a dummy run. Records in TRITON_KERNELS the name
    of each kernel that the driver loads."""
    from triton.runtime.jit import JITFunction
    from triton_applegpu import driver
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    execute_model = timed("execute_model", GPUModelRunner.execute_model)

    @functools.wraps(execute_model)
    def step(self, scheduler_output, *args, **kwargs):
        if RUN is not None and not kwargs.get("dummy_run"):
            RUN.step(scheduler_output.total_num_scheduled_tokens)
        return execute_model(self, scheduler_output, *args, **kwargs)

    GPUModelRunner.execute_model = step
    GPUModelRunner.sample_tokens = timed("sample_tokens", GPUModelRunner.sample_tokens)
    JITFunction.run = timed("triton", JITFunction.run)
    driver.AppleGPULauncher.__call__ = timed("launcher", driver.AppleGPULauncher.__call__)
    for name in ("bind", "dispatch", "make_resident"):
        setattr(driver, name, timed(name, getattr(driver, name)))
    load = driver.load

    def load_and_record(msl, name):
        TRITON_KERNELS.add(name)
        return load(msl, name)

    driver.load = load_and_record
    if arm == "applegpu":
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
        TritonAttentionImpl.forward = timed("attention", TritonAttentionImpl.forward)
        TritonAttentionImpl.do_kv_cache_update = timed(
            "kv_cache_update", TritonAttentionImpl.do_kv_cache_update)
    else:
        from vllm_metal.pytorch_backend.attention import MPSAttentionImpl
        MPSAttentionImpl.forward = timed("attention", MPSAttentionImpl.forward)


def snapshot():
    """Returns the clock, TIME and CALLS. Sets TIME["main thread CPU"] to the
    CPU time of the main thread, which runs vLLM's engine and runner here, or
    counts CALLS["snapshot off the main thread"]."""
    if threading.current_thread() is threading.main_thread():
        TIME["main thread CPU"] = time.thread_time_ns()
    else:
        CALLS["snapshot off the main thread"] += 1
    return clock(), dict(TIME), dict(CALLS)


class Run:
    """Records one run of the case: for each engine step, the clock at the
    start of execute_model, the tokens that it schedules, and TIME and CALLS
    then. Starts `hook` at decode step FIRST_STEP and stops it `hook_steps`
    decode steps later. A decode step schedules one token for each request."""

    def __init__(self, case, hook=None, hook_steps=STEPS):
        self.case, self.requests = case, CASES[case][0]
        self.hook, self.hook_steps = hook, hook_steps
        self.steps, self.decode_steps = [], 0

    def step(self, tokens):
        self.steps.append((tokens, snapshot()))
        if tokens != self.requests:
            return
        if self.hook and self.decode_steps == FIRST_STEP:
            self.hook.start()
        if self.hook and self.decode_steps == FIRST_STEP + self.hook_steps:
            self.hook.stop()
            self.hook = None
        self.decode_steps += 1

    def window(self, begin, end, steps=STEPS):
        """Returns the measured steps: their start and end on the clock, their
        number, and the TIME and CALLS in them. A prefill counts as one step.
        Raises RuntimeError when other engine steps come between them."""
        if self.case == "prefill":
            first, last, steps = begin, end, 1
        else:
            decode = [i for i, (tokens, _) in enumerate(self.steps) if tokens == self.requests]
            if len(decode) <= FIRST_STEP + steps:
                raise RuntimeError(f"only {len(decode)} decode steps")
            i, j = decode[FIRST_STEP], decode[FIRST_STEP + steps]
            if j - i != steps:
                raise RuntimeError("other steps came between the measured decode steps")
            first, last = self.steps[i][1], self.steps[j][1]
        return {"start": first[0], "end": last[0], "steps": steps,
                "time": {k: v - first[1].get(k, 0) for k, v in last[1].items()},
                "calls": {k: v - first[2].get(k, 0) for k, v in last[2].items()}}


def run_case(llm, batch, case, hook=None, hook_steps=STEPS):
    """Generates the case's output tokens for `batch`, and returns the
    measured steps (Run.window). Runs `hook` over the measured steps."""
    global RUN
    from vllm import SamplingParams
    max_tokens = CASES[case][2]
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, temperature=0)
    RUN = run = Run(case, None if case == "prefill" else hook, hook_steps)
    begin = snapshot()
    if hook and case == "prefill":
        hook.start()
    outs = llm.generate(batch, params, use_tqdm=False)
    if hook and case == "prefill":
        hook.stop()
    end = snapshot()
    RUN = None
    assert all(len(o.outputs[0].token_ids) == max_tokens for o in outs)
    if run.hook:
        raise RuntimeError("the run ended before the measured steps did")
    return run.window(begin, end, hook_steps)


class Profiler:
    """Runs cProfile while started."""

    def __init__(self):
        self.profile = cProfile.Profile()

    def start(self):
        self.profile.enable()

    def stop(self):
        self.profile.disable()


def op_counter():
    """Returns a hook that counts each PyTorch operation on an MPS tensor that
    is not a view, by name and by its caller in vLLM, "<file>:<function>".
    While it runs, vLLM's IR ops such as rms_norm call their implementation
    directly, so that each operation inside them counts."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from vllm.ir import op as ir_op
    TO = torch.Tensor.to

    class OpCounter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops, self.callers = collections.Counter(), collections.Counter()
            self.in_to = 0

        def count(self, name):
            self.ops[name] += 1
            frame = sys._getframe(2)
            while frame and not re.search(r"/vllm(_metal)?/", frame.f_code.co_filename):
                frame = frame.f_back
            code = frame and frame.f_code
            self.callers[f"{os.path.basename(code.co_filename)}:{code.co_name}"
                         if code else "(no vLLM caller)"] += 1

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if not self.in_to and not func.is_view and any(
                    isinstance(x, torch.Tensor) and x.device.type == "mps"
                    for x in tree_leaves((args, kwargs))):
                self.count(func.name())
            return func(*args, **kwargs)

        def counted_to(self, tensor, *args, **kwargs):
            self.in_to += 1
            try:
                out = TO(tensor, *args, **kwargs)
            finally:
                self.in_to -= 1
            if out is not tensor and "mps" in (tensor.device.type, out.device.type):
                self.count("aten::to (copy)")
            return out

        def start(self):
            self.no_wrap = ir_op.enable_torch_wrap(False)
            self.no_wrap.__enter__()
            torch.Tensor.to = lambda tensor, *args, **kwargs: self.counted_to(
                tensor, *args, **kwargs)
            self.__enter__()

        def stop(self):
            self.__exit__(None, None, None)
            torch.Tensor.to = TO
            self.no_wrap.__exit__(None, None, None)

    return OpCounter()


# Names the CPU categories of cProfile's functions.
LAUNCH, TRITON = "our launch path (driver.py)", "Triton's launch code"
TORCH_CPP, TORCH_SYNC = "PyTorch C++ ops", "PyTorch C++ waits and copies to the CPU"


def cpu_categories(profile):
    """Returns cProfile's own time in each CPU category, in ns, and the 20
    functions with the most own time. A Python function's category comes from
    its file. A C function splits its time among its callers' categories."""
    stats = pstats.Stats(profile).stats
    me = os.path.abspath(__file__)

    def own(func):
        path = func[0]
        if path == "~" or os.path.abspath(path) == me:
            return None
        if path.endswith("triton_applegpu/driver.py"):
            return LAUNCH
        if "/triton/" in path or path == "<string>":
            return TRITON
        for part, name in (("/vllm_metal/", "vllm-metal Python"), ("/vllm/", "vLLM Python"),
                           ("/torch/", "PyTorch Python")):
            if part in path:
                return name
        return "other Python"

    memo, busy = {}, set()

    def shares(func):
        if func in memo:
            return memo[func]
        category = own(func)
        if category:
            return {category: 1.0}
        callers = stats[func][4]
        total = sum(v[2] for v in callers.values())
        if func in busy or not total:
            return {"other Python": 1.0}
        busy.add(func)
        out = collections.Counter()
        for caller, v in callers.items():
            for category, share in shares(caller).items():
                out[category] += share * v[2] / total
        busy.discard(func)
        memo[func] = out
        return out

    totals = collections.Counter()
    for func, (_, _, tt, _, _) in stats.items():
        name = func[2]
        torch_c = func[0] == "~" and re.search(r"torch|Tensor|PyCapsule", name)
        for category, share in shares(func).items():
            if torch_c and category not in (LAUNCH, TRITON):
                waits = re.search(r"synchronize|'item'|'tolist'|'cpu'|wait", name, re.I)
                category = TORCH_SYNC if waits else TORCH_CPP
            totals[category] += tt * share * 1e9
    top = sorted(stats.items(), key=lambda kv: -kv[1][2])[:20]
    return dict(totals), [[f"{os.path.basename(f[0])}:{f[1]}({f[2]})", v[2] * 1e9, v[1]]
                          for f, v in top]


def plugin_library():
    """Returns the path of the Triton plugin that build/test/lit.site.cfg.py
    names. Exits when it is missing or older than its sources, since the
    numbers would then name the wrong code."""
    build = os.path.join(REPO, "build")
    site = os.path.join(build, "test", "lit.site.cfg.py")
    try:
        with open(site) as f:
            found = re.search(r'^config\.apple_triton_plugin = "(.*)"$', f.read(), re.M)
    except OSError:
        found = None
    if not found or not os.path.isfile(found.group(1)):
        sys.exit(f"no Triton plugin named in {site}: build this checkout with Triton")
    if not shutil.which("ninja"):
        sys.exit("no ninja on PATH to check that the Triton plugin is up to date")
    for cmd in (["ninja", "-C", build, "-n", "apple-triton-plugin"],
                ["ninja", "-C", os.path.join(build, "triton-plugin"), "-n"]):
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        # Skips the plugin's own external-project steps, which the outer build always lists.
        if any(line.startswith("[") and "'apple-triton-plugin'" not in line
               for line in out.splitlines()):
            sys.exit(f"the Triton plugin is older than its sources: run "
                     f"ninja -C {build} apple-triton-plugin")
    return found.group(1)


def case_prompts(case):
    """Returns the case's prompts: the draws of ablate_attention.py's
    generator, which draws, in order, the prefill prompt and two batches each
    for 1 and 8 requests. A decode case takes the second batch of its size,
    the one of the 257-token runs."""
    import random
    from vllm.inputs import TokensPrompt
    rng = random.Random(713)
    draws = {}
    for name, n, length in (("prefill", 1, 4096), (None, 1, 512), ("decode1", 1, 512),
                            (None, 8, 512), ("decode8", 8, 512)):
        batch = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(length)])
                 for _ in range(n)]
        if name:
            draws[name] = batch
    return draws[case]


def wait_for(path, timeout):
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            sys.exit(f"timed out waiting for {path}")
        time.sleep(0.05)


def worker(arm, case, out, sync):
    """Runs the case on the arm and writes its numbers to `out`. Before the
    runs of each trace in TRACES, writes `sync`/<trace>.ready and waits for
    `sync`/<trace>.go. After them, writes `sync`/<trace>.done and waits for
    `sync`/<trace>.stopped."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if arm == "mps":
        os.environ.pop("VLLM_PLUGINS", None)
        os.environ["VLLM_METAL_BACKEND"] = "mps"
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    else:
        os.environ["VLLM_PLUGINS"] = "applegpu"
        os.environ["APPLEGPU_TRITON_PLUGIN"] = plugin_library()
        sys.path.insert(0, os.path.join(REPO, "triton-plugin"))
    count_metal_kernels()
    from vllm import LLM
    install_timers(arm)
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4608, max_num_seqs=8,
              max_num_batched_tokens=2048, block_size=16, kv_cache_memory_bytes=2 << 30,
              enable_prefix_caching=False, generation_config="vllm")
    config = llm.llm_engine.vllm_config
    batch = case_prompts(case)
    result = {"arm": arm, "case": case, "pid": os.getpid(),
              "async_scheduling": bool(config.scheduler_config.async_scheduling),
              "enforce_eager": bool(config.model_config.enforce_eager)}
    run_case(llm, batch, case)  # warmup
    result["thermal"] = {"plain": [cool_down()]}
    result["plain"] = [run_case(llm, batch, case) for _ in range(PLAIN_RUNS)]
    result["thermal"]["plain"].append(thermal_state())
    for trace in TRACES:
        result["thermal"][trace] = [cool_down()]
        open(os.path.join(sync, trace + ".ready"), "w").close()
        wait_for(os.path.join(sync, trace + ".go"), LOAD_TIMEOUT)
        result[trace] = [run_case(llm, batch, case) for _ in range(TRACED_RUNS[case])]
        result["thermal"][trace].append(thermal_state())
        open(os.path.join(sync, trace + ".done"), "w").close()
        wait_for(os.path.join(sync, trace + ".stopped"), LOAD_TIMEOUT)
    profiler = Profiler()
    window = run_case(llm, batch, case, profiler)
    categories, top = cpu_categories(profiler.profile)
    result["cprofile"] = {"window": window, "categories": categories, "top": top}
    counter = op_counter()
    window = run_case(llm, batch, case, counter, COUNT_STEPS)
    result["ops"] = {"window": window, "counts": dict(counter.ops),
                     "callers": dict(counter.callers)}
    result["triton_kernels"] = sorted(TRITON_KERNELS - {"resident"})
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


# ---------------------------------------------------------------- parent --

def on_ac_power():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in out


def record(arm, case, run_dir):
    """Runs the worker, and records each trace of TRACES with xctrace while
    the worker runs the case for it. Exits when the worker or xctrace fails.
    Deletes the instruments*.ktrace files that xctrace leaves in the
    temporary folder, since each can take more than a GB."""
    if not on_ac_power():
        print("warning: the Mac runs on battery, which can slow the GPU", file=sys.stderr)
    base = os.path.join(run_dir, f"{arm}-{case}")
    sync = base + ".sync"
    for path in [f"{base}.{trace}.trace" for trace in TRACES] + [sync]:
        shutil.rmtree(path, ignore_errors=True)
    for path in glob.glob(glob.escape(base) + ".*.xml"):
        os.remove(path)
    os.makedirs(sync)
    ktrace = os.path.join(tempfile.gettempdir(), "instruments*.ktrace")
    with open(base + ".log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--worker",
                                 arm, case, base + ".json", sync], stdout=log, stderr=log)

    def wait(name):
        # Allows two cool-downs, since the worker cools down twice before the first trace.
        deadline = time.time() + LOAD_TIMEOUT + 2 * COOL_TIMEOUT
        while not os.path.exists(os.path.join(sync, name)):
            if proc.poll() is not None or time.time() > deadline:
                sys.exit(f"the worker stopped before {name}: see {base}.log")
            time.sleep(0.2)

    try:
        for trace, instruments in TRACES.items():
            wait(trace + ".ready")
            before = set(glob.glob(ktrace))
            xctrace = subprocess.Popen(
                ["xcrun", "xctrace", "record", "--template", "Metal System Trace", *instruments,
                 "--attach", str(proc.pid), "--output", f"{base}.{trace}.trace", "--no-prompt"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if not any("Ctrl-C to stop" in line for line in xctrace.stdout):
                sys.exit("xctrace stopped before it recorded")
            time.sleep(1)
            open(os.path.join(sync, trace + ".go"), "w").close()
            try:
                wait(trace + ".done")
            finally:
                xctrace.send_signal(signal.SIGINT)
                rest = xctrace.stdout.read()
                status = xctrace.wait()
                for path in set(glob.glob(ktrace)) - before:
                    os.remove(path)
                if status != 0:
                    sys.exit(f"xctrace failed: {rest}")
            open(os.path.join(sync, trace + ".stopped"), "w").close()
        if proc.wait() != 0:
            sys.exit(f"the worker failed: see {base}.log")
    finally:
        if proc.poll() is None:
            proc.kill()
    shutil.rmtree(sync)


def rows(trace, schema):
    """Yields each row of the table `schema` of the trace <name>.trace as a
    dict from column to (text, fmt). Exports the table to <name>.<schema>.xml
    first, unless that file exists. xctrace writes a repeated value once with
    an id, and then as a ref to that id."""
    path = f"{trace[:-len('.trace')]}.{schema}.xml"
    if not os.path.exists(path):
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        subprocess.run(["xcrun", "xctrace", "export", "--input", trace, "--xpath", xpath,
                        "--output", path], check=True, capture_output=True)
    ids, cols = {}, []

    def value(el):
        if el.get("ref") is not None:
            return ids[el.get("ref")]
        v = (el.text, el.get("fmt"))
        if el.get("id") is not None:
            ids[el.get("id")] = v
        for child in el:
            value(child)
        return v

    for _, el in ET.iterparse(path):
        if el.tag == "schema":
            cols = [c.findtext("mnemonic") for c in el.findall("col")]
        elif el.tag == "row":
            yield {c: None if child.tag == "sentinel" else value(child)
                   for c, child in zip(cols, el)}
            el.clear()


def pid_of(process):
    """Returns the pid in a process column, "python (20272)"."""
    found = process and re.search(r"\((\d+)\)$", process[1] or "")
    return int(found.group(1)) if found else None


def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def gpu_timeline(trace, pid, shaders=True):
    """Returns the worker's GPU timeline in trace ns: its busy intervals,
    merged, and, if `shaders`, its shader intervals (start, end, shader
    name), sorted. Also returns the clock's value at trace time 0, in ns.
    Only the worker's GPU submissions count, since other processes' shaders
    can have the same addresses."""
    info = next(rows(trace, "time-info"))
    numer, denom = map(int, info["timebase-info"][1].split("/"))
    epoch = int(info["mabs-epoch"][0]) * numer // denom
    busy, submissions = [], set()
    for r in rows(trace, "metal-gpu-intervals"):
        if pid_of(r["process"]) == pid:
            start = int(r["start"][0])
            busy.append((start, start + int(r["duration"][0])))
            submissions.add(int(r["gpu-submission-id"][0]))
    if not shaders:
        return merge(busy), [], epoch
    for r in rows(trace, "metal-gpu-submission-to-command-buffer-id"):
        if r["pid"] and int(r["pid"][0]) == pid:
            submissions.add(int(r["gpu-submission-id"][0]))
    listed = sorted((int(r["pc-start"][0]), int(r["pc-end"][0]),
                     re.sub(r" \(\d+\)$", "", r["name"][1]))
                    for r in rows(trace, "metal-shader-profiler-shader-list")
                    if pid_of(r["process"]) == pid)
    starts = [s[0] for s in listed]
    samples = []
    for r in rows(trace, "gpu-shader-profiler-interval"):
        if int(r["submission-id"][0]) not in submissions:
            continue
        pc, start = int(r["pc"][0]), int(r["start"][0])
        i = bisect.bisect_right(starts, pc) - 1
        name = listed[i][2] if i >= 0 and pc <= listed[i][1] else "(unknown shader)"
        samples.append((start, start + int(r["duration"][0]), name))
    samples.sort()
    return merge(busy), samples, epoch


def attribute(busy, samples, lo, hi):
    """Returns the busy time in [lo, hi), each shader's part of it, and the
    part that shader intervals cover. Each moment of busy time counts for the
    shader of the last interval at or before it in its busy interval, or for
    the first interval's shader before that."""
    longest = max((e - s for s, e, _ in samples), default=0)
    starts = [s[0] for s in samples]
    total, covered, shares = 0, 0, collections.Counter()
    for start, end in busy:
        start, end = max(start, lo), min(end, hi)
        if start >= end:
            continue
        total += end - start
        cursor, current = start, None
        k = bisect.bisect_left(starts, start - longest)
        while k < len(samples) and samples[k][0] < end:
            s, e, name = samples[k]
            k += 1
            s, e = max(s, start), min(e, end)
            if e <= cursor:
                continue
            if s > cursor:
                shares[current or name] += s - cursor
                cursor = s
            shares[name] += e - cursor
            covered += e - cursor
            cursor, current = e, name
        if cursor < end:
            shares[current or "(no shader interval)"] += end - cursor
    return total, covered, shares


def traced(result, base, trace, shaders):
    """Returns, for the runs under `trace`, per step: the wall time, the busy
    time, the part that shader intervals cover and each shader's part, all
    in ms."""
    busy, samples, epoch = gpu_timeline(f"{base}.{trace}.trace", result["pid"], shaders)
    wall = total = covered = steps = 0
    shares = collections.Counter()
    for w in result[trace]:
        t, c, s = attribute(busy, samples, w["start"] - epoch, w["end"] - epoch)
        total, covered, wall, steps = total + t, covered + c, wall + w["end"] - w["start"], \
            steps + w["steps"]
        shares.update(s)
    ms = 1e-6 / steps
    return wall * ms, total * ms, covered * ms, {k: v * ms for k, v in shares.items()}


# Gives the GPU category of each shader, by name: the first pattern that
# matches. A pattern of None matches the Triton kernels that are not
# attention and not the KV-cache write: the runner's. Busy time with no
# shader interval, or at an address in no listed shader, is unattributed.
GPU_CATEGORIES = (
    ("attention", r"^kernel_unified_attention|^reduce_segments$|attention"),
    ("KV-cache write", r"reshape_and_cache"),
    ("residency dispatches", r"^resident$"),
    ("runner Triton kernels", None),
    ("matmul", r"mmul|matmul|gemm|gemv|MatrixMultipl"),
    ("fused RMSNorm and RoPE", r"rms_norm|rope"),
    ("unattributed", r"^\((no shader interval|unknown shader)\)$"),
    ("PyTorch other kernels", r""),
)


def gpu_category(name, triton):
    for category, pattern in GPU_CATEGORIES:
        if (name in triton) if pattern is None else re.search(pattern, name):
            return category
    return GPU_CATEGORIES[-1][0]


def analyze(arm, case, run_dir):
    """Prints the breakdown of a recorded run, writes it to
    <arm>-<case>.summary.json and returns it. The busy and idle time come
    from the light trace, split by shader as in the counters trace."""
    base = os.path.join(run_dir, f"{arm}-{case}")
    with open(base + ".json") as f:
        result = json.load(f)
    wall, busy, _, _ = traced(result, base, "light", False)
    c_wall, c_busy, c_covered, c_shares = traced(result, base, "counters", True)
    triton = set(result["triton_kernels"])
    shaders = {k: v * busy / c_busy for k, v in c_shares.items()}
    gpu = collections.Counter()
    for name, v in shaders.items():
        gpu[gpu_category(name, triton)] += v
    # The CPU view comes from the plain run with the median wall time.
    plain = sorted(result["plain"], key=lambda w: w["end"] - w["start"])[len(result["plain"]) // 2]
    steps, t, calls = plain["steps"], plain["time"], collections.Counter(plain["calls"])
    ms = 1e-6 / steps
    runner = t.get("execute_model", 0) + t.get("sample_tokens", 0)
    cpu = {"model runner (execute_model + sample_tokens)": runner * ms,
           "outside the runner (engine and waits)": (plain["end"] - plain["start"] - runner) * ms}
    if "main thread CPU" in t and not calls["snapshot off the main thread"]:
        cpu["main thread busy (CPU time)"] = t["main thread CPU"] * ms
    for region, label in (("attention", "attention backend (forward)"),
                          ("kv_cache_update", "KV-cache write (do_kv_cache_update)"),
                          ("triton", "Triton launches (JITFunction.run)"),
                          ("launcher", "our launcher (AppleGPULauncher)"),
                          ("bind", "bind"), ("dispatch", "dispatch"),
                          ("make_resident", "make_resident")):
        if calls[region]:
            cpu[label] = t[region] * ms
    kernels = sum(v for k, v in calls.items() if k.startswith("kernel "))
    ops = result["ops"]
    launches = {"Triton launches": calls["triton"] / steps,
                "residency dispatches": calls["kernel resident"] / steps,
                "torch.mps kernel calls (all)": kernels / steps,
                "attention backend calls": calls["attention"] / steps,
                "PyTorch operations (not views)":
                    sum(ops["counts"].values()) / ops["window"]["steps"]}
    prof = result["cprofile"]
    summary = {
        "arm": arm, "case": case, "steps": steps, "async_scheduling": result["async_scheduling"],
        "thermal": result.get("thermal", {}),
        "wall_plain_ms": (plain["end"] - plain["start"]) * ms,
        "wall_ms": wall, "gpu_busy_ms": busy, "gpu_idle_ms": wall - busy, "gpu_ms": dict(gpu),
        "counters_wall_ms": c_wall, "counters_busy_ms": c_busy,
        "covered": c_covered / c_busy if c_busy else 0.0,
        "cpu_ms": cpu, "launches_per_step": launches,
        "us_per_call": {region: t[region] / calls[region] / 1000
                        for region in ("triton", "launcher", "bind", "dispatch")
                        if calls[region]},
        "cprofile_ms": {k: v / 1e6 / prof["window"]["steps"]
                        for k, v in prof["categories"].items()},
        "cprofile_wall_ms": (prof["window"]["end"] - prof["window"]["start"]) / 1e6
                            / prof["window"]["steps"],
        "shaders_ms": dict(sorted(shaders.items(), key=lambda kv: -kv[1])[:30]),
        "top_ops": [[k, v / ops["window"]["steps"]]
                    for k, v in collections.Counter(ops["counts"]).most_common(30)],
        "op_callers": [[k, v / ops["window"]["steps"]]
                       for k, v in collections.Counter(ops.get("callers", {})).most_common(30)],
        "top_functions": prof["top"],
    }
    with open(base + ".summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    show(summary)
    return summary


def show(s):
    unit = "prefill" if s["case"] == "prefill" else "step"
    print(f"{s['arm']} {s['case']}: {s['steps']} {unit}s, ms per {unit}; async scheduling "
          f"{'on' if s['async_scheduling'] else 'off'}")
    print(f"  wall: {s['wall_plain_ms']:.2f} plain, {s['wall_ms']:.2f} in the light trace, "
          f"{s['counters_wall_ms']:.2f} in the counters trace")
    print("  thermal state at the start and end of each pass: "
          + ", ".join(f"{k} {' to '.join(v)}" for k, v in s["thermal"].items()))
    print(f"GPU in the light trace (split as in the counters trace, whose shader intervals "
          f"cover {s['covered']:.0%} of its busy time):")
    for k, v in sorted(s["gpu_ms"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<44} {v:8.3f}")
    print(f"  {'busy':<44} {s['gpu_busy_ms']:8.3f}")
    print(f"  {'idle':<44} {s['gpu_idle_ms']:8.3f}")
    print("CPU in the plain run, inclusive:")
    for k, v in s["cpu_ms"].items():
        print(f"  {k:<44} {v:8.3f}")
    print(f"CPU under cProfile ({s['cprofile_wall_ms']:.2f} ms per {unit}), own time:")
    for k, v in sorted(s["cprofile_ms"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<44} {v:8.3f}")
    print(f"Launches per {unit}:")
    for k, v in s["launches_per_step"].items():
        print(f"  {k:<44} {v:8.1f}")
    for k, v in s["us_per_call"].items():
        print(f"  CPU µs per call of {k:<25} {v:8.2f}")
    print("Top shaders:")
    for k, v in list(s["shaders_ms"].items())[:15]:
        print(f"  {k[:60]:<60} {v:8.3f}")


def compare(case, run_dirs):
    """Prints, for the case, each arm's mean over the run folders and
    applegpu - mps. The rows above "outside the sum" add up to the plain wall
    time."""
    s = {arm: [] for arm in ARMS}
    for run_dir in run_dirs:
        for arm in ARMS:
            with open(os.path.join(run_dir, f"{arm}-{case}.summary.json")) as f:
                s[arm].append(json.load(f))

    def values(arm, get):
        out = [get(x) for x in s[arm]]
        return [v for v in out if v is not None] or [0.0]

    def mean(arm, get):
        return statistics.fmean(values(arm, get))

    def spread(arm, get):
        return max(values(arm, get)) - min(values(arm, get))

    keys = sorted({k for arm in ARMS for x in s[arm] for k in x["gpu_ms"]},
                  key=lambda k: -abs(mean("applegpu", lambda x: x["gpu_ms"].get(k, 0))
                                     - mean("mps", lambda x: x["gpu_ms"].get(k, 0))))
    lines = [(f"GPU: {k}", lambda x, k=k: x["gpu_ms"].get(k, 0)) for k in keys]
    lines += [("GPU idle", lambda x: x["gpu_idle_ms"]),
              ("tracing (plain wall - light-trace wall)",
               lambda x: x["wall_plain_ms"] - x["wall_ms"]),
              ("wall, plain", lambda x: x["wall_plain_ms"]),
              None,
              ("GPU busy", lambda x: x["gpu_busy_ms"]),
              ("wall in the light trace", lambda x: x["wall_ms"])]
    for key, label in (("cpu_ms", "CPU"), ("launches_per_step", "per step")):
        names = dict.fromkeys(k for arm in ARMS for x in s[arm] for k in x[key])
        lines += [(f"{label}: {k}", lambda x, k=k, key=key: x[key].get(k)) for k in names]
    unit = "prefill" if case == "prefill" else "step"
    print(f"{case}: ms per {unit}, mean of {len(run_dirs)} (range)")
    print(f"  {'':<48}{'A mps':>16}{'B applegpu':>16}{'B - A':>9}")
    for line in lines:
        if line is None:
            print("  outside the sum:")
            continue
        name, get = line
        a, b = mean("mps", get), mean("applegpu", get)
        print(f"  {name[:48]:<48}{a:9.3f} ({spread('mps', get):4.2f}){b:9.3f} "
              f"({spread('applegpu', get):4.2f}){b - a:+9.3f}")


def main(argv):
    if len(argv) >= 2 and argv[1] == "--worker":
        return worker(*argv[2:])
    if len(argv) == 5 and argv[1] == "--analyze" and argv[2] in ARMS and argv[3] in CASES:
        return analyze(argv[2], argv[3], argv[4])
    if len(argv) >= 4 and argv[1] == "--compare" and argv[2] in CASES:
        return compare(argv[2], argv[3:])
    if len(argv) not in (3, 4) or argv[1] not in ARMS or argv[2] not in CASES:
        sys.exit(__doc__)
    if len(argv) == 4:
        run_dir = argv[3]
    else:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.split()[-1].lower()
        run_dir = os.path.join(REPO, "benchmarks", "runs",
                               f"{datetime.date.today().isoformat()}-{chip}-profile")
    os.makedirs(run_dir, exist_ok=True)
    record(argv[1], argv[2], run_dir)
    analyze(argv[1], argv[2], run_dir)


if __name__ == "__main__":
    main(sys.argv)
