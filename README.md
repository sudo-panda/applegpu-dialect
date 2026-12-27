# AppleGPU: An MLIR Dialect and Backend for Apple GPUs

AppleGPU is an out-of-tree [MLIR](https://mlir.llvm.org/) dialect and backend for Apple GPUs. Upstream MLIR supports NVIDIA, AMD and Intel GPUs through dedicated dialects, but has no equivalent for Apple silicon. This project aims to provide one: a reusable backend that any MLIR-based compiler can target, exposing Apple-specific features such as SIMD-group operations and `simdgroup_matrix`.

It provides two tools: `applegpu-opt`, which runs the lowering and optimization passes, and `applegpu-translate`, which emits Metal Shading Language (MSL).

## Why a separate dialect

- **No direct path today:** MLIR reaches Apple GPUs only indirectly, through SPIR-V and a translator, and upstream Triton has no Apple backend.
- **Apple-specific operations:** SIMD-group operations and `simdgroup_matrix` need their own ops, as NVIDIA's do in NVGPU.
- **Decisions in passes:** Apple-specific choices live in the IR, so MSL and AIR get the same optimizations.
- **One target for every frontend:** Triton and standard MLIR lower to the same operations.
- **Learning MLIR:** building a dialect, its passes and its emitters end to end is how I am learning MLIR.

## Design

![AppleGPU compilation pipeline](docs/applegpu-pipeline.svg)

Triton and standard MLIR share the same dialect, passes and emitters. Standard MLIR is lowered by `applegpu-opt`. A Triton kernel goes through Triton's own target-independent layout passes in Triton's process, together with a Triton plugin of ours: it gives matrix multiplications Apple's `simdgroup_matrix` layout and lowers the kernel to per-thread `applegpu` IR, using Triton's own analyses. The plugin then runs our passes and MSL emitter in the same process, so a Triton kernel compiles without a subprocess, and our tools never link Triton. Triton support is optional and off unless you ask for it; without it, the only trace of Triton is the LLVM version, which is Triton's so that the plugin can share it. All performance decisions are made before the emitters so that every output format benefits from them. The reason behind each design decision is in the [design FAQ](docs/design-faq.md).

## What works today

- **Dialect:** pointers in MSL's `device` and `threadgroup` address spaces with loads, stores, atomics, fences and casts between pointee types, threadgroup allocation, and `simdgroup_matrix` fragments. `applegpu-opt` parses, verifies and prints them together with upstream's `gpu`, `arith`, `math`, `scf` and `vector`.
- **Passes:** `applegpu-expand-subgroup-reduce` expands the `gpu.subgroup_reduce` ops MSL has no function for, reductions over clusters smaller than the SIMD-group and the NaN-propagating `minimumf` and `maximumf`, into `gpu.shuffle` and arithmetic, with upstream MLIR's patterns. `applegpu-opt` runs it, and so does the Triton plugin on each kernel it lowers.
- **MSL emitter:** `applegpu-translate --mlir-to-msl` prints kernels with integer and float arithmetic, casts between integer types, between `float`, `half` and `bfloat`, and from 32-bit and 64-bit integers to these three, minima and maxima (those of floats skip NaN), `math` functions, comparisons, pointers (also from and to their 64-bit GPU addresses), atomics (on 32-bit integers, `float` add and exchange, and 64-bit unsigned maxima and minima, as MSL has them) and fences, vector loads, stores and constants, threadgroup memory, the thread's and threadgroup's positions and the grid's size in threadgroups (`gpu.thread_id`, `gpu.block_id` and `gpu.grid_dim`), `gpu.barrier`, `gpu.shuffle` and `gpu.subgroup_reduce` across the whole SIMD-group (sums, products, minima and maxima that skip NaN, and bitwise reductions; clustered ones of `float`, `half` and 32-bit integers once expanded), `simdgroup_matrix` loads, stores and multiply-accumulates, and each thread's two elements of a `simdgroup_matrix`, `scf.if`, `scf.for` and `scf.while`. Its output is compiled with Apple's Metal compiler and run on the GPU in the tests. `applegpu-translate --mlir-to-msl-metadata` prints, as JSON, what a launcher needs: each argument's buffer slot, name and type, the threads per threadgroup and the threadgroup memory. The Triton plugin stores the MSL and this JSON on the module, as `applegpu.msl` and `applegpu.metadata`.
- **Triton:** a plugin running inside Triton gives `tt.dot` Apple's `simdgroup_matrix` layout and lowers kernels to per-thread IR: program ids and the number of programs along each axis (`tl.program_id` and `tl.num_programs`), elementwise operations, tensors of one value (`tl.zeros`, `tl.full`), `expand_dims` and `broadcast` (as in 2-D offsets, `rows[:, None] * stride + cols[None, :]`), `reshape` (as in `tl.sum(x)` and `tl.max(x)` without an axis), masked and vector loads and stores (also of bool tensors, one byte for each element), pointers made from 64-bit GPU addresses (`tt.int_to_ptr`, as in vLLM's pointer tables), reductions (across SIMD-groups through threadgroup memory), layout conversions (through threadgroup memory unless each thread keeps its elements; a pointer goes through it as its 64-bit GPU address), buffers in threadgroup memory written from and read into tensors (`ttg.local_alloc` and `ttg.local_load`, swizzled or not), matrix multiplications on `simdgroup_matrix` (f16, bf16 or f32 operands into f32, sizes multiples of 8), as one multiply-accumulate per 8x8 block of the result and 8 of K, matrix multiplications that do not use `simdgroup_matrix`, as one `fma` per product in each thread (operands and result all f32 or all f16, or f16 or bf16 operands extended to f32 for an f32 result), `for` loops that carry tensors, such as an accumulator and its pointers, early returns (`if ...: return`), lifted to `scf.if`, and atomics (`tl.atomic_add`, `tl.atomic_or`, `tl.atomic_max` and the others, on i32, i64 and f32), one per element, with the fences and barriers that the order needs. Triton's vector add, a 2-D transpose, FMA dots of f32, f16 and bf16, `simdgroup_matrix` dots of f32, f16 and bf16, a loop that adds up a row's tiles, a tile's column sums and row maxima, and a kernel whose programs return early compile to MSL in Triton's process and run on the GPU. A plain GEMM (Triton's matmul tutorial, with bf16 or f16 inputs and an f32 accumulator) runs on MPS tensors through Triton's own launch, on `simdgroup_matrix` and on FMA dots, and matches `torch.matmul` within its rounding, also for sizes that are not multiples of its blocks. A test harness, `test/runners/run_kernel.py`, loads a compiled kernel's MSL with `torch.mps.compile_shader`, runs it on PyTorch's MPS tensors with the arguments bound as the JSON says, and compares the results with torch on the CPU; vector add passes through it in f32, f16 and bf16, a logical not passes on bool tensors, and vLLM's attention (`kernel_unified_attention` in its 2-D and 3-D modes, the 3-D mode followed by `reduce_segments`, with Qwen3-0.6B's shapes in bf16) matches a torch attention over the same paged KV cache within its rounding to bf16. vLLM's KV-cache write (`reshape_and_cache_kernel_flash`, with Qwen3-0.6B's shapes in bf16 and f16) puts each token's key and value into its slot of the paged KV cache, skips padding tokens, and matches torch's copy exactly.
- **Triton backend:** Tritonite, the Python package `tritonite` in `triton-plugin/`, makes Triton itself compile and launch kernels for Apple GPUs. A plain `kernel[grid](...)` call on PyTorch's MPS tensors compiles the kernel in Triton's process and stores it in Triton's cache. Then it loads the MSL with `torch.mps.compile_shader` and runs the kernel on PyTorch's MPS stream. Vector add runs this way in f32, f16 and bf16. So does a kernel that stores `tl.num_programs` of a 3-D grid. So do atomics: a masked histogram, the bit mask of vLLM's `_bincount_kernel`, signed maxima and minima, f32 sums, one add per program, and the old values that an add returns all equal torch. vLLM's own `bincount`, which launches `_bincount_kernel` on blocks of 1024 tokens, gives torch's prompt bit masks and output token counts. A kernel also reads and writes MPS tensors through a table of their GPU addresses, which `pointer_table` in `tritonite/driver.py` builds. Each launch makes those tensors resident first, so Metal's shader validation reports nothing. vLLM's own attention wrapper, `unified_attention`, also runs this way, called with MPS tensors as vLLM's Triton attention backend calls it: its 2-D and 3-D modes, with Qwen3-0.6B's shapes in bf16, match a torch attention over the same paged KV cache within their rounding to bf16. Triton's autotuner cannot run yet, since the backend has no benchmarker.
- **vLLM platform:** Tritonite is also a vLLM platform plugin, named `tritonite`. With it, vLLM serves Qwen3-0.6B on PyTorch's MPS device, without vllm-metal. vLLM's own Triton attention, its KV-cache write and 10 of its model runner's Triton kernels compile with this backend; the rest is vLLM's PyTorch code. Greedy output agrees with Hugging Face transformers in f32. When vllm-metal is installed too, pick this platform with `VLLM_PLUGINS=tritonite`. Requests with penalties (repetition, presence or frequency) run too, and then the sampler's `_bincount_kernel` and `_penalties_kernel` also compile with this backend. **Tested** by hand: with a repetition penalty, greedy output agrees with Hugging Face transformers in f32 with the same penalty. Requests with a logit bias, allowed tokens or a minimum number of tokens run too, and then the sampler's `_bias_kernel` also compiles with this backend. **Tested** by hand: with greedy decoding, each request keeps to its bias, its allowed tokens or its minimum length.
- **Not yet:** printing the NaN-propagating `minimumf` and `maximumf` of `arith` in MSL, and so the reductions that use them. The steps are in the [plan](docs/plan.md).

## Roadmap

We support MSL first, since it is readable and validated by Apple's Metal compiler. AIR will follow once the Triton and generic paths are ready.

1. **MSL foundation:** the dialect, its first operations and an MSL emitter, tested end to end on an Apple GPU.
2. **Triton and generic MLIR:** lowering Triton kernels and standard MLIR GPU code to the dialect, checked against CPU references and NVIDIA GPUs.
3. **AIR:** a second emitter that produces AIR directly, validated against the MSL path.

Performance work, such as `simdgroup_matrix` support, runs alongside phases 2 and 3. The first whole-model benchmark is a small LLM (Qwen3-0.6B) served by vLLM with vLLM's own Triton attention compiled by this backend. It is compared with vllm-metal's hand-written Metal attention and with MLX. The [plan](docs/plan.md) lists the steps in detail.

## Requirements

- **To build and run the non-GPU tests:** Git, CMake 3.20 or newer, Ninja, a C++17 compiler, and Python at the version `PYTHON_VERSION` in `utils/pins.txt`, from python.org, a package manager or pyenv. Python runs lit (the test runner) and the Triton build. It is pinned to a version that vllm-metal, the vLLM plug-in for Apple silicon, supports.
- **For the GPU tests:** an Apple silicon Mac with full Xcode and the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

## Setup

One script sets up LLVM, Triton and this project, then runs the tests:

```sh
git clone https://github.com/sudo-panda/applegpu-dialect.git
cd applegpu-dialect
utils/setup.sh
```

- **Dependencies** go into `deps/` and the Python venv into `.venv/`, both ignored by git, at the versions in [`utils/pins.txt`](utils/pins.txt). LLVM is the one Triton uses, prebuilt by the Triton project, so nothing of LLVM is built.
- **The first run** builds Triton from source, which takes tens of minutes depending on the machine. **Rerunning** is fast: every step is skipped or incremental when already done.
- **`--no-triton`** builds without Triton support, and **`--with-vllm`** also installs PyTorch, [vLLM](https://github.com/vllm-project/vllm) and [vllm-metal](https://github.com/vllm-project/vllm-metal).
- **Tests that cannot run** on a machine are reported as unsupported rather than failed: the GPU tests without the Metal toolchain, and the Triton tests without Triton.

After setup, rebuild and test with:

```sh
ninja -C build check-applegpu
```

[Build and test](docs/build-and-test.md) gives every option of the script, the folders it makes, the build without the script, Triton support, the sanitizers and the known failures. **Careful with `git clean -fdx`:** it deletes `deps/` and `.venv/`, and with them hours of builds; that guide says how to keep them.

## Layout

```text
include/applegpu/
  Hardware.h               hardware facts for each Apple GPU family
  Dialect/AppleGPU/IR/     AppleGPUDialect.td, AppleGPUOps.td, AppleGPUTypes.td
                           and headers
  Conversion/              Passes.td, and one folder for each pass
  Target/MSL/              MSLEmitter.h
lib/                       the same structure as include/
tools/
  applegpu-opt/
  applegpu-translate/      only main(): registers the translations
triton-plugin/             the Triton plugin (only with APPLEGPU_ENABLE_TRITON): the Apple
                           matrix layout, apple-accelerate-matmul and convert-triton-to-applegpu.
                           It links the applegpu libraries. applegpu-opt never links it.
  tritonite/               the Triton backend (compiler.py, driver.py), installed through
                           pyproject.toml
    vllm_plugin/           the vLLM platform plugin "tritonite": platform, worker, and the
                           check for GPU errors
    inactive_cpu/          a Triton backend named "cpu" that is never active; it keeps
                           Triton on in vLLM's macOS wheel
test/
  Dialect/AppleGPU/        ops.mlir, invalid.mlir, commandline.mlir
  Conversion/              one folder for each pass
  Target/MSL/              tests of the emitter output
  Triton/                  needs Triton, no GPU (plugin loading, TTGIR capture)
  TritonPlugin/            tests of triton-plugin/, in Triton's tools
  Integration/             runs on the GPU (Triton/ for Triton kernels, .py tests;
                           Inputs/ for tests that only other tests run)
  runners/                 run_grid.mm, triton_to_ttgir.py, run_kernel.py and paged_attention.py
                           (helpers, not tests)
benchmarks/                vLLM serves Qwen3-0.6B on our platform and on vllm-metal: run_all.sh,
                           run_arm.sh, ablate_attention.py, profile_step.py, serve_memory.py,
                           summarize.py (usage in each header), and arms.py, which sets up an
                           arm for the Python scripts
  runs/                    the raw outputs of each run, <date>-<chip>, and of profile_step.py,
                           <date>-<chip>-profile (git ignores it)
  results/                 one summary for each machine, <chip>-<memory>gb.md
utils/                     setup.sh, pins.txt and other workflow scripts
docs/                      plan.md, design-faq.md, build-and-test.md, applegpu-pipeline.svg
.github/workflows/         ci.yml: GitHub Actions runs utils/setup.sh --no-triton on Linux
                           and macOS
```

Planned: `runtime/`, a Metal runtime library with a C interface of `applegpu_*` functions.

Contributors and coding agents start with [`AGENTS.md`](AGENTS.md): the rules, the everyday commands and where to find everything else.

## Terms

- **MLIR**: a framework in LLVM that builds compilers from reusable parts.
- **Dialect**: a named set of MLIR operations and types, for example `arith` or `gpu`.
- **IR** (intermediate representation): the program as the compiler holds it, between the input and the output.
- **Pass**: one step of the compiler that reads IR and changes it.
- **Lower**: to change IR into a form that is closer to the hardware.
- **Kernel**: a function that runs on the GPU, in many threads at the same time.
- **Per-thread IR**: IR that says what one GPU thread does.
- **Frontend**: a source of kernels for this project, for example Triton.
- **Backend**: the part of a compiler that makes code for one kind of hardware.
- **Emitter**: code that prints lowered IR as text in another language.
- **MSL** (Metal Shading Language): Apple's C++-based language for GPU programs.
- **AIR**: the LLVM-based IR that Apple's Metal compiler makes from MSL.
- **Upstream**: the official LLVM, MLIR or Triton code, without our changes.
- **TableGen**: an LLVM tool that makes C++ code and documents from `.td` files.
- **Triton**: a Python language for GPU kernels, and its compiler.
- **TTIR and TTGIR**: Triton's IR before and after Triton gives each tensor a layout.
- **Layout**: the rule that says which thread holds which element of a tensor.
- **Plugin**: our library in `triton-plugin/`, which Triton loads when it runs.
- **Triton backend**: Tritonite, the Python package `tritonite` in `triton-plugin/`. Through it, Triton compiles and launches kernels for Apple GPUs.
- **Platform plugin**: a package that tells vLLM how to run models on one kind of hardware.
- **SIMD-group**: 32 threads that run the same instruction together. Triton calls it a warp.
- **Threadgroup**: a group of threads that share fast threadgroup memory. Triton calls it a program.
- **`simdgroup_matrix`**: an MSL type for an 8x8 matrix that one SIMD-group holds and multiplies.
- **Fragment**: the part of a `simdgroup_matrix` that one thread holds.
- **Unified memory**: the CPU and the GPU use the same memory.
- **Command buffer**: a list of GPU work that Metal sends to the GPU as one unit.
- **MPS**: PyTorch's backend for Apple GPUs. Its stream is the queue of GPU work that PyTorch uses.
