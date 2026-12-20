# AGENTS.md

Guidance for coding agents, and for people, working in this repository: what the project is, its rules, how to build and test it, and where everything else is. Paths are relative to the repository root.

## AppleGPU

An out-of-tree MLIR dialect and backend for Apple GPUs. Frontends are lowered to per-thread IR in the `gpu`, `applegpu` and standard dialects (standard MLIR by `applegpu-opt`, Triton kernels by our Triton plugin inside Triton's process), which an emitter prints as Metal Shading Language (MSL). Triton support is optional: without it, nothing of Triton is fetched, built or tested. MSL is the main output; AIR comes later, as a learning exercise checked against the MSL path. The first goal is vLLM's own Triton attention running on this backend for a small LLM, measured against vllm-metal. Overview: `README.md` and `docs/applegpu-pipeline.svg`.

## Where to find things

- What works today: `README.md`. The plan, step by step, with the findings behind it: `docs/plan.md`. The reason for each design decision: `docs/design-faq.md`.
- Ops, types, attributes and passes: their TableGen descriptions (`include/applegpu/Dialect/AppleGPU/IR/*.td`, `include/applegpu/Conversion/Passes.td`, `triton-plugin/AppleTT.td`), rendered by `ninja -C build mlir-doc`.
- The MSL emitter: the header of `lib/Target/MSL/TranslateToMSL.cpp`, and the comments on how it prints each kind of op.
- How `convert-triton-to-applegpu` lowers each Triton op: the comment on its conversion pattern in `triton-plugin/ConvertTritonToAppleGPU.cpp`.
- Test helpers: their usage text (`test/runners/run_grid.mm`, `test/runners/triton_to_ttgir.py`).
- Tests: each file's header says what it checks. `test/Target/MSL/` shows what the emitter prints, `test/TritonPlugin/convert_*.mlir` what `convert-triton-to-applegpu` converts.

## Rules

- Never edit `deps/`: it holds LLVM and Triton as set up by `utils/setup.sh`.
- Use `git mv` for every move or rename, so history is kept.
- A refactor must not change behavior. The same tests must pass before and after, except tests deleted together with the code they cover.
- Every commit that adds or changes behavior includes its test, or the test lands in an earlier commit (test first, then the feature). Never a feature in one commit and its test in a later one; when a feature cannot be tested before other wiring exists, they go in one commit.
- Try to keep the feature added in a commit as tiny as possible without adding too much scaffolding. And only one feature per new commit.
- Document a change where it is read: an op's or pass's behavior in its TableGen description (how a conversion lowers each op at its pattern, not in the pass's description), a tool's in its usage text, a test's in its header, a finished or changed step in `docs/plan.md`, a new reason in `docs/design-faq.md`, and what a user would notice in `README.md`'s "What works today". Change this file only when a rule, a command or a folder changes.

## Design rules

The reasons are in `docs/design-faq.md`.

- The backend never depends on a frontend: `include/`, `lib/` and `tools/` never include, link or mention Triton. Triton code may depend on the `applegpu` dialect, never the other way round.
- Triton is optional. The CMake option `APPLEGPU_ENABLE_TRITON` (off by default; `utils/setup.sh` turns it on unless `--no-triton`) decides whether `triton-plugin/` is built and whether lit sees the Triton tests at all. With it off, Triton affects a user only through the LLVM version.
- One LLVM: Triton's, the `llvm_hash` in Triton's `cmake/llvm-info.json` at `TRITON_TAG`, never pinned separately. Use only APIs that this LLVM has; where newer LLVMs renamed something, use the name both have (`mlir/Dialect/Arith/IR/Arith.h`, `mlir/Dialect/Func/IR/FuncOps.h`).
- All decisions, including performance ones, happen in passes. For Triton kernels, Triton's reused passes and our plugin choose layouts, the plugin's `convert-triton-to-applegpu` lowers them to per-thread IR with Triton's own analyses, and `applegpu` passes do the rest. Emitters only print already-lowered IR.
- An emitter reports unsupported operations with `emitError`. It never prints a guess.
- Per-thread IR uses upstream MLIR's ops wherever they exist: `gpu` for threads, barriers, shuffles and SIMD-group reductions, and `arith`, `math`, `scf` and `vector`. The `applegpu` dialect holds only what is Apple-specific (pointers in MSL's address spaces and their ops, threadgroup allocation, `simdgroup_matrix`, MSL SIMD-group operations upstream lacks), as `nvgpu` and `amdgpu` do beside `gpu`. Variants MSL has no single operation for are expanded by upstream passes before the emitter (`SubgroupReduceLowering` for clustered reductions).
- `applegpu-opt` and `applegpu-translate` never link Triton. A Triton kernel compiles entirely inside Triton's process: the plugin runs Triton's passes, our lowering, our passes and the MSL emitter, and stores the MSL and the kernel's metadata on the module as string attributes. Nothing crosses as text; text is for tests, debugging and other frontends.
- Reuse Triton's passes instead of rewriting them: the TTIR and TTGIR passes in `make_ttir` and `make_ttgir` of `test/runners/triton_to_ttgir.py`, run in Triton's process with target `apple:<family>` and 32 threads per warp. Never use NVIDIA's or AMD's `accelerate_matmul` (it asserts with an Apple target), pipelining (it emits async copies), `prefetch`, or the cluster, TMA, tensor-memory and warp-specialization passes.
- Pointer arguments need `tt.divisibility = 16`, and unit strides specialized to a constexpr 1; otherwise `coalesce` keeps one element per thread.
- Everything Apple-specific on the Triton side lives in `triton-plugin/`, never in patches to Triton. The plugin is tied to the exact Triton release and needs Triton built with `TRITON_EXT_ENABLED=1`: rebuild it, and expect small fixes, with every Triton update. It links our `applegpu` libraries but takes MLIR and LLVM from the process that loads it (`libtriton` or `triton-opt`): a second copy of MLIR in one process breaks its global registries.
- Triton IR is printed, for tests and debugging only, with `--mlir-print-op-generic --mlir-print-local-scope --mlir-print-debuginfo`, so that tools without Triton's dialects read and reprint it unchanged.
- Launching: never copy data (unified memory), encode on the caller's stream (PyTorch's MPS stream), and never commit or wait per kernel.
- Hardware facts (SIMD-group width, threadgroup memory, matrix shapes, atomics, `bfloat` support, tile sizes) come from one table keyed by Apple GPU family (`include/applegpu/Hardware.h`), never from constants spread across passes.
- `simdgroup_matrix<T, 8, 8>` fragments are a known layout, measured on the GPU and given in the description of `#apple_tt.simdgroup_mma` (`triton-plugin/AppleTT.td`); a GPU test fails if it ever changes. M5's `cooperative_tensor` fragments (Metal 4 tensor ops) are opaque and device specific and get a separate, opaque layout.

## Build and test

`utils/setup.sh` sets up LLVM, Triton and this project, then runs the tests. Versions come from `utils/pins.txt`; LLVM is the prebuilt one Triton's `TRITON_TAG` names in its `cmake/llvm-info.json`, reused from Triton's own copy in `~/.triton/llvm/` or downloaded and checked against that file's checksum. With `--no-triton` only that one file of Triton is fetched. Every step is skipped or incremental when already done, so rerunning it after changing a pin updates only what changed. Options: `--no-triton`, `--with-vllm` (PyTorch, vLLM and vllm-metal in `.venv`; macOS only), `--llvm-build DIR` (an LLVM/MLIR build of your own, which must be from that commit; the script reads `include/llvm/Support/VCSRevision.h`), `--jobs N`, and `PYTHON=<python3.13>` for the venv.

```text
build/              this project's build (ignored by git)
deps/llvm-<hash>-<platform>-<build>/  Triton's prebuilt LLVM and MLIR, when ~/.triton/llvm has no copy
deps/triton/        Triton sources and build at the pinned tag
deps/vllm-metal/    vllm-metal sources at the pinned tag (--with-vllm)
.venv/              Python venv: lit (requirements.txt), and Triton (editable) unless --no-triton
```

After setup, rebuild and test with `ninja -C build check-applegpu`. By hand:

```sh
cmake -G Ninja -S . -B build \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=$PWD/.venv/bin/lit \
    -DMLIR_INCLUDE_TESTS=ON
ninja -C build check-applegpu
```

Run one test (build the tools first):

```sh
ninja -C build applegpu-opt applegpu-translate
.venv/bin/lit -v build/test/Target/MSL/msl_emit.mlir
```

- Without `-DMLIR_INCLUDE_TESTS=ON` the `check-applegpu` target does not exist.
- Triton support is off by default: add `-DAPPLEGPU_ENABLE_TRITON=ON` to build the Triton plugin and run the Triton tests. It needs a Triton build, in `deps/triton/build/*` or given as `APPLEGPU_TRITON_BUILD_DIR`, and `cmake` fails without one. With it off, nothing of Triton is looked for or built, and lit lists no test in `test/Triton`, `test/TritonPlugin` or `test/Integration/Triton` (`test/triton_support.mlir` checks both cases with `lit --show-tests`; `lit -D applegpu_enable_triton=0|1` overrides the build's setting).
- With Triton support on, the top-level `CMakeLists.txt` builds `triton-plugin/` as an `ExternalProject` into `build/triton-plugin/` (ninja target `apple-triton-plugin`), with Triton's LLVM and compiler, and `check-applegpu` rebuilds it.
- Re-run `cmake` after moving files or changing any `CMakeLists.txt`.
- Removing a target leaves its old binary in `build/bin`. Delete `build/` and re-run `cmake` when that matters.
- `ninja -C build mlir-doc` builds the dialect docs from TableGen.
- The top-level `CMakeLists.txt` has an untested branch for monolithic LLVM builds (`LLVM_EXTERNAL_PROJECTS`), inherited from MLIR's `standalone` example. It is not documented or supported, and may be removed.
- `docs/applegpu-pipeline.svg` is the pipeline diagram used by `README.md`, and `docs/design-faq.md` gives the reason for each design decision in short answers. Keep both in step with the design rules and `docs/plan.md`.
- Tests use only `FileCheck` and `not` of LLVM's tools: Triton's LLVM ships no `count`, and no `lit`, which comes from `requirements.txt`.
- `test/Target/MSL/` tests also compile the emitter's output with `xcrun metal` when lit has the `metal` feature. `test/Integration/` runs kernels on the GPU: `applegpu-translate`, `xcrun metal` and `metallib`, then `%run_grid`, checked with FileCheck or `diff`. It needs full Xcode and the Metal toolchain, and is reported as unsupported otherwise.
- With Triton support on, the Triton tests use two optional CMake cache variables, `APPLEGPU_TRITON_PYTHON` (a Python that can `import triton`) and `APPLEGPU_TRITON_OPT` (`triton-opt` from the same build). When unset, `test/CMakeLists.txt` looks for `.venv/bin/python` and `triton-opt` in `APPLEGPU_TRITON_BUILD_DIR`. The `cmake` output prints the paths it found (`Triton build: ...`, `Triton for tests: ...`). Lit features: `metal` (the Metal toolchain works), `triton`, `apple-triton-plugin` and `vllm` (the Triton Python finds `vllm`); substitutions `%triton_python`, `%triton_opt`, `%triton_tensor_layout`, `%triton_to_ttgir`, `%apple_triton_plugin` and `%vllm_dir`. Without them, the Triton tests are unsupported. With them, `test/Triton/plugin_extend_with.py` fails if Triton was built without `TRITON_EXT_ENABLED=1`. The Triton test folders also take `.py` tests.
- The venv uses Python 3.13, because vllm-metal requires `>=3.12,<3.14`. Triton's build is tied to one Python version (`build/cmake.<platform>-cpython-3.13`), so changing Python means a new `.venv` and a full Triton rebuild. Keep only one build folder in `deps/triton/build/`: the tests take the first `build/*/bin/triton-opt`.
- With 16 GB of memory or less, pass `--jobs 4`: Triton's default (2 × cores) can run the machine out of memory.
- `git clean -fdx` deletes `deps/` and `.venv/` with it; use `git clean -fdx -e deps/ -e .venv/`.

## Layout

```text
include/applegpu/
  Hardware.h               hardware facts by Apple GPU family
  Dialect/AppleGPU/IR/     AppleGPUDialect.td, AppleGPUOps.td, AppleGPUTypes.td
                           and headers
  Conversion/              Passes.td, one folder per pass
  Target/MSL/              MSLEmitter.h
lib/                       mirrors include/
  Dialect/AppleGPU/IR/
  Conversion/
  Target/MSL/
tools/
  applegpu-opt/
  applegpu-translate/      only main(): registers translations
runtime/                   later: Metal runtime library (C interface, applegpu_* functions)
triton-plugin/             Triton plugin (only with APPLEGPU_ENABLE_TRITON): Apple matrix layout,
                           apple-accelerate-matmul and convert-triton-to-applegpu; links the
                           applegpu libraries, never linked into applegpu-opt
test/
  Dialect/AppleGPU/        ops.mlir, invalid.mlir, commandline.mlir
  Conversion/              one folder per pass
  Target/MSL/              emitter output tests
  Triton/                  needs Triton, no GPU (plugin loading, TTGIR capture)
  TritonPlugin/            tests of triton-plugin/, in Triton's tools
  Integration/             GPU runs (Triton/ for Triton kernels, .py tests)
  runners/                 run_grid.mm, triton_to_ttgir.py, run_kernel.py (helpers, not tests)
benchmarks/                Qwen3-0.6B served by vLLM on vllm-metal: run_all.sh, run_arm.sh,
                           ablate_attention.py, summarize.py (usage in each header)
  runs/                    each run's raw outputs, <date>-<chip> (ignored by git)
  results/                 one summary per machine, <chip>-<memory>gb.md
utils/                     setup.sh, pins.txt and other workflow scripts
docs/                      plan.md, design-faq.md, applegpu-pipeline.svg
```

Conventions:

- C++ is formatted with `clang-format` in LLVM style (`.clang-format` at the root), as MLIR and Triton are.
- A literal argument (a number, `true`/`false`, `nullptr`) gets its parameter's name, LLVM style; variables and named constants need none, since their names already say what they are: `getMatrixOrder(rank, /* rowMajor= */ true)`, `DotOperandEncodingAttr::get(ctx, /* opIdx= */ 0, mma, /* kWidth= */ 0)`, with a space inside each side of the comment.
- Includes use the full path, for example `#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"`.
- The C++ namespace is `mlir::applegpu`. Library names are `MLIRAppleGPU...`.
- Dialect libraries use `add_mlir_dialect_library`, passes `add_mlir_conversion_library` and emitters `add_mlir_translation_library`.
- Capitalized test folders mirror code layers. Lowercase folders hold helpers, not tests.
- The `--show-dialects` check lives in `test/Dialect/AppleGPU/commandline.mlir`, named after upstream's `mlir/test/mlir-opt/commandline.mlir`.
- Version numbers live only in `utils/pins.txt`. Scripts read the pins, and whatever a pinned project names (vllm-metal names its vLLM and torch) is derived from it, not pinned again. Comments, `README.md` and the FAQ name a pin (`TRITON_TAG`, `PYTHON_VERSION`) instead of its value, so that changing a pin changes no text. This file and `docs/plan.md`, which record what was checked with which version, are the exception.
- Comments, docstrings and test headers describe what exists now: no future steps, plan step numbers or names of things not yet written. Make the code general enough that a later step needs only a small edit instead.

Upstream MLIR (`mlir/` in LLVM) is the reference for structure: `lib/Target/Cpp` for the emitter, and `NVGPU`, `GPUToNVVM` and `test/Integration/GPU/CUDA` for the NVIDIA equivalents of each layer.
