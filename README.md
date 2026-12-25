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
- **Triton backend:** `triton-applegpu`, a Python package in `triton-plugin/`, makes Triton itself compile and launch kernels for Apple GPUs. A plain `kernel[grid](...)` call on PyTorch's MPS tensors compiles the kernel in Triton's process and stores it in Triton's cache. Then it loads the MSL with `torch.mps.compile_shader` and runs the kernel on PyTorch's MPS stream. Vector add runs this way in f32, f16 and bf16. So does a kernel that stores `tl.num_programs` of a 3-D grid. So do atomics: a masked histogram, the bit mask of vLLM's `_bincount_kernel`, signed maxima and minima, f32 sums, one add per program, and the old values that an add returns all equal torch. vLLM's own `bincount`, which launches `_bincount_kernel` on blocks of 1024 tokens, gives torch's prompt bit masks and output token counts. A kernel also reads and writes MPS tensors through a table of their GPU addresses, which `pointer_table` in `triton_applegpu/driver.py` builds. Each launch makes those tensors resident first, so Metal's shader validation reports nothing. vLLM's own attention wrapper, `unified_attention`, also runs this way, called with MPS tensors as vLLM's Triton attention backend calls it: its 2-D and 3-D modes, with Qwen3-0.6B's shapes in bf16, match a torch attention over the same paged KV cache within their rounding to bf16. Triton's autotuner cannot run yet, since the backend has no benchmarker.
- **vLLM platform:** `triton-applegpu` is also a vLLM platform plugin, `applegpu`. With it, vLLM serves Qwen3-0.6B on PyTorch's MPS device, without vllm-metal. vLLM's own Triton attention, its KV-cache write and 10 of its model runner's Triton kernels compile with this backend; the rest is vLLM's PyTorch code. Greedy output agrees with Hugging Face transformers in f32. When vllm-metal is installed too, pick this platform with `VLLM_PLUGINS=applegpu`. Requests with penalties (repetition, presence or frequency) run too, and then the sampler's `_bincount_kernel` and `_penalties_kernel` also compile with this backend. **Tested** by hand: with a repetition penalty, greedy output agrees with Hugging Face transformers in f32 with the same penalty.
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

Dependencies go into `deps/` and the Python venv into `.venv/`, both ignored by git, at the versions in [`utils/pins.txt`](utils/pins.txt):

```text
applegpu-dialect/
  build/              this project's build
  deps/llvm-<hash>-<platform>-<build>/
                      Triton's prebuilt LLVM and MLIR, if ~/.triton has no copy
  deps/triton/        Triton at the pinned tag (about 7 GB)
  deps/vllm-metal/    vllm-metal at the pinned tag, with --with-vllm
  .venv/              Python venv: lit, and, unless --no-triton, Triton and our
                      Triton backend triton-applegpu (both editable)
```

- **LLVM** is the one Triton uses: the commit in Triton's `cmake/llvm-info.json` for the Triton tag in `utils/pins.txt`, prebuilt by the Triton project. The script uses Triton's own copy in `~/.triton/llvm/` (or `$TRITON_HOME/.triton/llvm/`) when it is there, otherwise downloads it (about 400 MB) and checks it against the checksum in `llvm-info.json`. Nothing of LLVM is built.
- **The first run** builds Triton from source, which takes tens of minutes depending on the machine.
- **Rerunning** is fast: every step is skipped or incremental when already done. To move to a newer Triton, and with it its LLVM, change [`utils/pins.txt`](utils/pins.txt) and rerun.
- **`--no-triton`** skips Triton and builds without Triton support: no Triton code is built and no Triton test is run. Only Triton's `llvm-info.json` is fetched, to find the LLVM.
- **`--with-vllm`** also installs PyTorch, [vLLM](https://github.com/vllm-project/vllm) and [vllm-metal](https://github.com/vllm-project/vllm-metal) into `.venv`, for running Triton kernels on MPS tensors and, later, vLLM itself. It needs macOS on Apple silicon and the Metal toolchain.
- **`--llvm-build DIR`** uses an LLVM/MLIR build of your own instead. It must be built from the commit Triton uses, with MLIR; the script checks its `include/llvm/Support/VCSRevision.h`.
- **`--jobs N`** sets the parallel jobs for the Triton build. Without it, the script uses `MAX_JOBS`, or else one job for each 4 GB of memory, at most twice the number of cores. Triton's own default, twice the number of cores, can run a 16 GB machine out of memory.
- **Python:** the venv uses `python<PYTHON_VERSION>` from `PATH`; set `PYTHON` to use another interpreter of that version. The script stops if the version is wrong.
- `lit` comes from [`requirements.txt`](requirements.txt), installed into `.venv`, because Triton's LLVM does not ship `llvm-lit`.

Tests that cannot run on a machine are reported as unsupported rather than failed: the GPU tests without the Metal toolchain or with `lit -D applegpu_gpu=0` (as in CI), and, with Triton support on, the Triton tests when Triton is not found.

**Careful with `git clean -fdx`:** it deletes ignored files, including `deps/` and `.venv/`, and with them hours of builds. Use `git clean -fdx -e deps/ -e .venv/`. Editors that watch files (VS Code, clangd) should exclude `deps/` too.

**After setup**, rebuild and test with:

```sh
ninja -C build check-applegpu
```

To run every test under Metal's shader validation, set `LIT_OPTS='-D applegpu_metal_validation=shader'`. Then a report from one of our kernels fails its test, but a report from PyTorch's own kernels does not. `=api` turns on Metal's API validation instead, which stops the process at an error.

`ninja -C build mlir-doc` builds the dialect documentation from its TableGen description.

To launch Triton kernels through our Triton backend, set `APPLEGPU_TRITON_PLUGIN` to the plugin that the build makes, then use the venv's Python:

```sh
export APPLEGPU_TRITON_PLUGIN=$PWD/build/triton-plugin/libAppleTritonPlugin.dylib
.venv/bin/python my_kernel.py
```

The `cmake` output includes the lines `Triton build: '...'` and `Triton for tests: python='...' triton-opt='...' plugin='...'`. Empty paths mean Triton was not found in `.venv` and `deps/triton`. When Triton is found, the build also compiles our Triton plugin (`triton-plugin/`) with Triton's own LLVM and compiler. To use a Triton somewhere else, pass `-DAPPLEGPU_TRITON_BUILD_DIR=<Triton's CMake build folder>`, `-DAPPLEGPU_TRITON_PYTHON=<python that can import triton>` and, if needed, `-DAPPLEGPU_TRITON_OPT=<triton-opt from the same build>`.

## Without the script

To build against an LLVM/MLIR build of your own, from the LLVM commit Triton uses (`llvm_hash` in Triton's `cmake/llvm-info.json`), with `lit` from `pip install -r requirements.txt`:

```sh
cmake -G Ninja -S . -B build \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=<path to lit> \
    -DMLIR_INCLUDE_TESTS=ON
ninja -C build check-applegpu
```

This builds without Triton support; add `-DAPPLEGPU_ENABLE_TRITON=ON` for the Triton plugin and its tests, which need a Triton build in `deps/triton/build/` (or `-DAPPLEGPU_TRITON_BUILD_DIR=<dir>`). `utils/setup.sh --llvm-build <llvm-build>` does the same and sets up Triton too, with Triton support on unless `--no-triton`. Without `-DMLIR_INCLUDE_TESTS=ON` the `check-applegpu` target is not created.
