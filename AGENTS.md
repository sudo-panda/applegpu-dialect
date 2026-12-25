# AGENTS.md

This file is for coding agents and for people who work in this repository. It tells you what the project is, which rules to follow, and how to build and test the project. It also tells you where to find other information. All paths are relative to the root of the repository.

## The project

AppleGPU is an MLIR dialect and a compiler backend for Apple GPUs. It is "out of tree": it builds against LLVM, but it is not part of the LLVM repository.

How a kernel goes through the project:

1. A frontend gives the kernel. Today there are two frontends: standard MLIR and Triton.
2. The kernel is lowered to per-thread IR in the `gpu`, `applegpu` and standard MLIR dialects.
   - `applegpu-opt` lowers standard MLIR.
   - Our Triton plugin lowers Triton kernels, inside Triton's process.
3. An emitter prints the per-thread IR as Metal Shading Language (MSL).

More facts:

- Triton support is optional. Without it, the build does not fetch, build or test any part of Triton.
- MSL is the main output. An AIR emitter comes later, as a learning exercise. We will check it against the MSL path.
- The first goal: vLLM's own Triton attention runs on this backend for a small LLM, and we measure it against vllm-metal.
- For an overview, read `README.md` and look at `docs/applegpu-pipeline.svg`.

## Terms

Each term has one meaning in this file.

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
- **Triton backend**: the Python package `triton_applegpu` in `triton-plugin/`. Through it, Triton compiles and launches kernels for Apple GPUs.
- **Entry point**: a name that an installed Python package registers, so that another package can find it. Triton finds backends this way.
- **Platform plugin**: a package that tells vLLM how to run models on one kind of hardware. vLLM finds it through an entry point.
- **SIMD-group**: 32 threads that run the same instruction together. Triton calls it a warp.
- **Threadgroup**: a group of threads that share fast threadgroup memory. Triton calls it a program.
- **`simdgroup_matrix`**: an MSL type for an 8x8 matrix that one SIMD-group holds and multiplies.
- **Fragment**: the part of a `simdgroup_matrix` that one thread holds.
- **Opaque layout**: a layout that the program cannot see. Only the hardware knows which thread holds which element.
- **`coalesce`**: a Triton pass that gives each thread adjacent elements, so that the thread can load them together.
- **Unified memory**: the CPU and the GPU use the same memory.
- **Command buffer**: a list of GPU work that Metal sends to the GPU as one unit.
- **MPS**: PyTorch's backend for Apple GPUs. Its stream is the queue of GPU work that PyTorch uses.
- **lit and FileCheck**: LLVM's test runner, and its tool that compares output with expected text.
- **API validation**: Metal's checks of the calls that a program makes to Metal on the CPU.
- **Shader validation**: Metal's checks of each memory access that a kernel makes on the GPU.
- **Lit feature**: a name that lit sets when a tool is available. A test that needs a missing feature is reported as unsupported.
- **Lit substitution**: a name such as `%triton_opt` that lit replaces with a command or a path in a test.
- **Pin**: a fixed version of a dependency, written in `utils/pins.txt`.
- **CI** (continuous integration): GitHub Actions builds and tests each push to `main` and each pull request.
- **venv**: the Python environment in `.venv/`.
- **ASan and UBSan**: AddressSanitizer and UndefinedBehaviorSanitizer. The compiler adds checks for memory errors and undefined behavior to the code.
- **Refactor**: a change to the structure of code that does not change what the code does.

## Where to find information

| What you need | Where it is |
|---|---|
| What works today | `README.md` |
| The plan, step by step, with the findings behind each step | `docs/plan.md` |
| The reason for each design decision | `docs/design-faq.md` |
| Operations, types, attributes and passes | Their TableGen descriptions: `include/applegpu/Dialect/AppleGPU/IR/*.td`, `include/applegpu/Conversion/Passes.td` and `triton-plugin/AppleTT.td`. `ninja -C build mlir-doc` makes documents from them. |
| How the emitter prints each kind of operation | The header and the comments of `lib/Target/MSL/TranslateToMSL.cpp` |
| How `convert-triton-to-applegpu` lowers each Triton operation | The comment on each conversion pattern in `triton-plugin/ConvertTritonToAppleGPU.cpp` |
| How the Triton backend compiles and launches kernels | The usage texts of `triton-plugin/triton_applegpu/compiler.py` and `driver.py` |
| How to use a test helper | The docstring of each function, or the usage text of a command-line tool: `test/runners/run_grid.mm`, `test/runners/triton_to_ttgir.py`, `test/runners/run_kernel.py`, `test/runners/paged_attention.py` |
| What a test checks | The header of the test file. `test/Target/MSL/` shows what the emitter prints. `test/TritonPlugin/convert_*.mlir` shows what `convert-triton-to-applegpu` converts. |

## Rules

### Changes and commits

- Do not edit `deps/`. `utils/setup.sh` puts LLVM, Triton and vllm-metal there.
- Use `git mv` to move or rename a file. Then git keeps the history of the file.
- A refactor must not change behavior. The same tests must pass before and after the refactor. Exception: you can delete tests together with the code that they test.
- A commit that adds or changes behavior must include its test. Or the test can come in an earlier commit: first the test, then the feature.
- Do not put a feature in one commit and its test in a later commit.
- Sometimes a feature cannot have a test before other code exists. Then put the feature, the other code and the test in one commit.
- Put only one feature in each commit. Make the feature as small as possible, but do not add much temporary support code to do this.
- Document each change where people read about it:
  - The behavior of an operation or a pass: in its TableGen description.
  - How a conversion lowers each operation: at the conversion pattern, not in the description of the pass.
  - How to run a tool: in its usage text.
  - What a test checks: in its header.
  - A step that is complete or that changed: in `docs/plan.md`.
  - A new reason for a design decision: in `docs/design-faq.md`.
  - A change that users can see: in "What works today" in `README.md`.
- Change this file only when a rule, a command or a folder changes.

### Design rules

`docs/design-faq.md` gives the reason for each design rule.

Some rules state facts. A label shows the status of a fact:

- **Tested**: a test or a measurement shows it.
- **Not tested**: it still needs a test.
- **Expected**: a guess, not yet shown.

#### Dependencies

- The backend does not depend on a frontend. Code in `include/`, `lib/` and `tools/` must not include, link or name Triton.
- Triton code can depend on the `applegpu` dialect. The `applegpu` dialect must not depend on Triton code.
- Triton is optional. The CMake option `APPLEGPU_ENABLE_TRITON` controls it:
  - The option is off by default. `utils/setup.sh` turns it on, unless you give `--no-triton`.
  - The option decides if CMake builds `triton-plugin/`, and if lit sees the Triton tests.
  - When the option is off, the only effect of Triton on a user is the LLVM version.
- The project uses one LLVM: the LLVM of Triton. This is the `llvm_hash` in Triton's `cmake/llvm-info.json` at the `TRITON_TAG` pin. Do not pin LLVM separately.
- Use only the APIs that this LLVM has. Newer LLVM versions renamed some of them. In those cases, use the name that both versions have, for example `mlir/Dialect/Arith/IR/Arith.h` and `mlir/Dialect/Func/IR/FuncOps.h`.

#### Where decisions happen

- Passes make all decisions, including decisions about performance.
- Emitters only print IR that passes lowered.
- For Triton kernels:
  1. Triton's own passes and our plugin choose the layouts.
  2. The pass `convert-triton-to-applegpu` in the plugin lowers the kernel to per-thread IR. It uses Triton's own analyses.
  3. The `applegpu` passes do the rest.
- An emitter reports each operation that it cannot print, with `emitError`. It never prints a guess.

#### Which operations to use

- Per-thread IR uses upstream MLIR operations wherever they exist:
  - `gpu` for threads, barriers, shuffles and SIMD-group reductions;
  - `arith`, `math`, `scf` and `vector` for the rest.
- The `applegpu` dialect holds only what is specific to Apple GPUs:
  - pointers in the MSL address spaces, and their operations;
  - threadgroup memory allocation;
  - `simdgroup_matrix`;
  - MSL SIMD-group operations that upstream MLIR does not have.
- The `nvgpu` and `amdgpu` dialects have the same role next to `gpu`.
- Some operations have variants that MSL cannot do in one operation. Upstream passes expand these variants before the emitter. Example: `SubgroupReduceLowering` expands clustered reductions.

#### Triton

- `applegpu-opt` and `applegpu-translate` do not link Triton.
- A Triton kernel compiles fully inside Triton's process. The plugin runs these parts, in this order: Triton's passes, our lowering, our passes and the MSL emitter.
- The plugin stores the MSL and the kernel metadata on the module, as string attributes. Nothing goes from one process to another as text. Text is only for tests, debugging and other frontends.
- Use Triton's passes. Do not write them again. The passes are the TTIR and TTGIR passes in `make_ttir` and `make_ttgir` in `triton-plugin/triton_applegpu/compiler.py`. They run in Triton's process, with the target `apple:<family>` and 32 threads per warp.
- The Triton backend and the test helpers compile with the same stages. Change the passes only in `compiler.py`.
- Do not use these Triton passes:
  - NVIDIA's or AMD's `accelerate_matmul`: it fails an assertion with an Apple target;
  - pipelining: it makes asynchronous copies;
  - `prefetch`;
  - the cluster, TMA, tensor-memory and warp-specialization passes.
- Give each pointer argument `tt.divisibility = 16`. Make each unit stride a constant 1 (a constexpr). If you do not, `coalesce` gives each thread only one element.
- Put all Apple-specific Triton code in `triton-plugin/`. Do not patch Triton.
- The plugin works only with the exact Triton release that it was built for. It needs a Triton that was built with `TRITON_EXT_ENABLED=1`.
- Rebuild the plugin after each Triton update. **Expected**: each update needs small fixes.
- The plugin links our `applegpu` libraries. It takes MLIR and LLVM from the process that loads it (`libtriton` or `triton-opt`). The reason: two copies of MLIR in one process break the global registries of MLIR.
- Print Triton IR only for tests and debugging. Use `--mlir-print-op-generic --mlir-print-local-scope --mlir-print-debuginfo`. Then tools without Triton's dialects can read the IR and print it again without changes.

#### Launching kernels

- Do not copy data. Apple GPUs have unified memory.
- Encode each kernel on the stream of the caller, which is PyTorch's MPS stream.
- Do not commit the command buffer, or wait for it, after each kernel.

#### Hardware facts

- Hardware facts come from one table in `include/applegpu/Hardware.h`. The table has one entry for each Apple GPU family.
- Examples of hardware facts: the SIMD-group width, threadgroup memory, matrix shapes, atomics, `bfloat` support and tile sizes.
- Do not put these values as constants in passes.
- The fragments of `simdgroup_matrix<T, 8, 8>` have a known layout. The description of `#apple_tt.simdgroup_mma` in `triton-plugin/AppleTT.td` gives it.
  - **Tested** on M4, for `float`, `half` and `bfloat`. `test/TritonPlugin/simdgroup_mma_hardware.metal` checks the layout on the GPU, and fails if it changes.
  - **Not tested** on M1, M2, M3 and M5 (plan step 1.7).
- M5's `cooperative_tensor` fragments (Metal 4 tensor operations) are opaque and specific to the device. They get a separate, opaque layout. **Not tested**: no M5 has run the tests.

## Build and test

### Setup

`utils/setup.sh` installs LLVM, Triton and this project. Then it runs the tests.

- The versions come from `utils/pins.txt`.
- LLVM is the prebuilt LLVM that Triton's `TRITON_TAG` names in its `cmake/llvm-info.json`.
  - The script uses Triton's own copy in `~/.triton/llvm/`.
  - If there is no copy, the script downloads LLVM. It checks the download against the checksum in that file.
- With `--no-triton`, the script fetches only that one file of Triton.
- The script skips each step that is already done, or it does only the part that changed. So after you change a pin, a new run updates only what changed.

| Option | What it does |
|---|---|
| `--no-triton` | Builds without Triton. |
| `--with-vllm` | Also installs PyTorch, vLLM and vllm-metal in `.venv`. macOS only. |
| `--llvm-build DIR` | Uses your own LLVM and MLIR build. It must be from the same LLVM commit. The script reads the commit from `include/llvm/Support/VCSRevision.h`. |
| `--jobs N` | Builds with N jobs at the same time. |
| `PYTHON=<python3.13>` | An environment variable: the Python for the venv. |

With 16 GB of memory or less, use `--jobs 4`. Triton's default (2 × the number of cores) can use all the memory.

The script makes these folders:

```text
build/              the build of this project (git ignores it)
deps/llvm-<hash>-<platform>-<build>/  Triton's prebuilt LLVM and MLIR, when ~/.triton/llvm has no copy
deps/triton/        Triton sources and build, at the pinned tag
deps/vllm-metal/    vllm-metal sources, at the pinned tag (--with-vllm)
.venv/              the venv: lit (requirements.txt), and, unless --no-triton, Triton
                    and the Triton backend triton-applegpu (both editable)
```

### Build and run the tests

After the setup, rebuild and test with `ninja -C build check-applegpu`.

To build by hand:

```sh
cmake -G Ninja -S . -B build \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=$PWD/.venv/bin/lit \
    -DMLIR_INCLUDE_TESTS=ON
ninja -C build check-applegpu
```

To run one test, build the tools first:

```sh
ninja -C build applegpu-opt applegpu-translate
.venv/bin/lit -v build/test/Target/MSL/msl_emit.mlir
```

### Sanitizers

To run the tests under ASan and UBSan, build in a separate folder, `build-asan/` (git ignores it):

```sh
cmake -G Ninja -S . -B build-asan \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=$PWD/.venv/bin/lit \
    -DMLIR_INCLUDE_TESTS=ON -DAPPLEGPU_ENABLE_TRITON=ON \
    -DLLVM_USE_SANITIZER="Address;Undefined"
ninja -C build-asan check-applegpu
```

- `LLVM_USE_SANITIZER` instruments our libraries, our tools, `run-grid` and the plugin.
- LLVM, MLIR and Triton are prebuilt, so they are not instrumented.
- The plugin runs in `triton-opt` and in Python, which do not link the sanitizer runtime. So lit loads the runtime into each test process with `DYLD_INSERT_LIBRARIES`. This works only on macOS.
- With Triton support, `cmake` accepts only `Address`, `Undefined` or both, on macOS. Triton must be built with the same compiler as this project.
- The first error stops the test and prints its stack.
- `ASAN_OPTIONS` and `UBSAN_OPTIONS` in the environment override the defaults in `test/lit.cfg.py`.
- ASan cannot check for leaks on Apple silicon: it rejects `detect_leaks=1`. Use `leaks --atExit -- <command>` instead.

### CMake

- Without `-DMLIR_INCLUDE_TESTS=ON`, there is no `check-applegpu` target.
- Run `cmake` again after you move files or change a `CMakeLists.txt`.
- When you remove a target, its old binary stays in `build/bin`. If that causes a problem, delete `build/` and run `cmake` again.
- `ninja -C build mlir-doc` makes the documents of the dialect from TableGen.
- The top-level `CMakeLists.txt` has a branch for monolithic LLVM builds (`LLVM_EXTERNAL_PROJECTS`). A monolithic build builds LLVM and this project together. The branch comes from MLIR's `standalone` example. **Not tested.** It is not documented or supported, and we can remove it.
- `git clean -fdx` also deletes `deps/` and `.venv/`. To keep them, use `git clean -fdx -e deps/ -e .venv/`.

### Triton support

- Triton support is off by default. To build the Triton plugin and run the Triton tests, add `-DAPPLEGPU_ENABLE_TRITON=ON`.
- Triton support needs a Triton build, in `deps/triton/build/*` or in the folder that `APPLEGPU_TRITON_BUILD_DIR` gives. Without one, `cmake` fails.
- When Triton support is off:
  - The build does not look for any part of Triton, and does not build any.
  - lit lists no tests in `test/Triton`, `test/TritonPlugin` or `test/Integration/Triton`.
- `test/triton_support.mlir` checks both cases with `lit --show-tests`. `lit -D applegpu_enable_triton=0` (or `=1`) overrides the setting of the build.
- When Triton support is on, the top-level `CMakeLists.txt` builds `triton-plugin/` as an `ExternalProject` into `build/triton-plugin/`.
  - An `ExternalProject` is a CMake feature that builds a separate project as one step of this build.
  - The ninja target is `apple-triton-plugin`.
  - It uses Triton's LLVM and compiler.
  - `check-applegpu` rebuilds it.
- The Triton tests use two optional CMake cache variables:
  - `APPLEGPU_TRITON_PYTHON`: a Python that can `import triton`;
  - `APPLEGPU_TRITON_OPT`: `triton-opt` from the same Triton build.
- If you do not set them, `test/CMakeLists.txt` looks for `.venv/bin/python`, and for `triton-opt` in `APPLEGPU_TRITON_BUILD_DIR`.
- The output of `cmake` shows the paths that it found: `Triton build: ...` and `Triton for tests: ...`.
- Without that Python and `triton-opt`, lit reports the Triton tests as unsupported.
- With them, `test/Triton/plugin_extend_with.py` fails if Triton was built without `TRITON_EXT_ENABLED=1`.
- The Triton test folders also accept `.py` tests.

Lit features:

| Feature | lit sets it when |
|---|---|
| `metal` | the Metal toolchain works |
| `gpu` | the Metal toolchain works, and lit has no `-D applegpu_gpu=0` |
| `triton` | Triton support is on, and the Triton Python and `triton-opt` work |
| `apple-triton-plugin` | the build has the Triton plugin |
| `triton-applegpu` | the Triton Python finds the entry point of the Triton backend |
| `vllm` | the Triton Python can find `vllm` |
| `mps` | the Triton Python has PyTorch, and PyTorch's MPS backend works |
| `vllm-applegpu` | the Triton Python finds the entry point of the vLLM platform plugin |
| `qwen3-0.6b` | Hugging Face's cache has the weights of `Qwen/Qwen3-0.6B` |

Lit substitutions for the Triton tests: `%triton_python`, `%triton_opt`, `%triton_tensor_layout`, `%triton_to_ttgir`, `%apple_triton_plugin` and `%vllm_dir`.

### Tests

- Tests use only `FileCheck` and `not` from the LLVM tools. The reason: Triton's LLVM does not include `count` or `lit`. lit comes from `requirements.txt`.
- When lit has the `metal` feature, the tests in `test/Target/MSL/` also compile the output of the emitter with `xcrun metal`.
- `test/Integration/` runs kernels on the GPU:
  1. `applegpu-translate` prints the MSL.
  2. `xcrun metal` and `metallib` compile it.
  3. `%run_grid` runs it.
  4. FileCheck or `diff` checks the output.
- Some tests in `test/Integration/Triton/` use `test/runners/run_kernel.py` instead. It runs the kernel on MPS tensors and compares the results with torch.
  - These tests need the lit feature `mps`.
- Tests whose names end in `_launch.py` launch kernels through Triton itself, with the Triton backend.
  - They need the lit feature `triton-applegpu`.
  - They give the backend the plugin in the environment variable `APPLEGPU_TRITON_PLUGIN`.
- lit puts `test/runners/` and `triton-plugin/` on `PYTHONPATH` for the Triton tests. So they import the `triton_applegpu` of their own checkout, not the installed one.
- `test/Integration/` needs the full Xcode, the Metal toolchain and a GPU. It runs only when lit has the feature `gpu`. Without it, lit reports these tests as unsupported, not as failed.
- `lit -D applegpu_gpu=0` turns off `gpu`. `test/gpu_support.mlir` checks this.
- CI gives `-D applegpu_gpu=0`. **Expected**: the virtual GPU of a hosted macOS runner cannot run the GPU tests.

### Metal validation

`lit -D applegpu_metal_validation=shader` runs every test under shader validation. `=api` runs them under API validation instead.

- Shader validation drops each invalid write, and each invalid read gives 0.
- A shader validation report from one of our kernels fails its test. `test/lit_metal_validation.py` finds the reports in the stderr that lit captures.
- Reports from PyTorch's own kernels do not fail a test. `TORCH_KERNELS` in that file lists them by name.
- lit never sees the reports of a RUN line that redirects stderr.
- An API validation error stops the process, so its test fails.
- Do not turn on both kinds of validation in one run.
  - Under shader validation, the API validation counts twice the threadgroup memory of a kernel.
  - **Tested** on 2026-12-25 on an M4: it then rejects `kernel_unified_attention`, which uses 20 KB of the 32 KB limit.
- `test/metal_validation.mlir` checks the parameter on a kernel that reads past the end of a buffer.

To give the parameter to `check-applegpu`, run:

```sh
LIT_OPTS='-D applegpu_metal_validation=shader' ninja -C build check-applegpu
```

### Python and the Triton build

- The venv uses Python 3.13, because vllm-metal needs a Python from 3.12 up to, but not including, 3.14.
- Each Triton build works with only one Python version (`build/cmake.<platform>-cpython-3.13`). So if you change the Python version, you need a new `.venv` and a full Triton rebuild.
- Keep only one build folder in `deps/triton/build/`. The tests use the first `build/*/bin/triton-opt`.

### Known failures

- If `xcrun metal` fails, run `xcodebuild -downloadComponent MetalToolchain`.
  - **Tested** on 2026-12-19: an Xcode update removed the Metal toolchain, and this command installed it again.
- If the MLX backend of vllm-metal fails at startup with `as_strided(): incompatible function arguments`, install the nanobind version that vllm-metal pins.
  - This failure came after a pip change.
  - **Tested**: `pip install nanobind==3.1.0` and a rebuild of the Metal kernels of vllm-metal fixed it.
  - **Expected**: `utils/setup.sh --with-vllm --jobs 4` does the same. The `[build]` extra of vllm-metal pins nanobind, and the script always rebuilds the kernels.

### Documents

- `docs/applegpu-pipeline.svg` is the pipeline diagram in `README.md`.
- `docs/design-faq.md` gives the reason for each design decision, in short answers.
- Keep both up to date with the design rules and `docs/plan.md`.

## Layout

```text
include/applegpu/
  Hardware.h               hardware facts for each Apple GPU family
  Dialect/AppleGPU/IR/     AppleGPUDialect.td, AppleGPUOps.td, AppleGPUTypes.td
                           and headers
  Conversion/              Passes.td, and one folder for each pass
  Target/MSL/              MSLEmitter.h
lib/                       the same structure as include/
  Dialect/AppleGPU/IR/
  Conversion/
  Target/MSL/
tools/
  applegpu-opt/
  applegpu-translate/      only main(): registers the translations
triton-plugin/             the Triton plugin (only with APPLEGPU_ENABLE_TRITON): the Apple
                           matrix layout, apple-accelerate-matmul and convert-triton-to-applegpu.
                           It links the applegpu libraries. applegpu-opt never links it.
  triton_applegpu/         the Triton backend (compiler.py, driver.py), installed through
                           pyproject.toml
    vllm_plugin/           the vLLM platform plugin "applegpu": platform, worker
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
docs/                      plan.md, design-faq.md, applegpu-pipeline.svg
.github/workflows/         ci.yml: GitHub Actions runs utils/setup.sh --no-triton on Linux
                           and macOS
```

Planned, not in the repository yet:

- `runtime/`: a Metal runtime library, with a C interface of `applegpu_*` functions.

## Conventions

- Format C++ with `clang-format` in LLVM style. The settings are in `.clang-format` at the root. MLIR and Triton use the same style.
- Give each literal argument the name of its parameter, in LLVM style. A literal is a number, `true`, `false` or `nullptr`. Put a space inside each side of the comment. Example: `getMatrixOrder(rank, /* rowMajor= */ true)`.
- Variables and named constants do not need a parameter name, because their own names already say what they are. Example: `DotOperandEncodingAttr::get(ctx, /* opIdx= */ 0, mma, /* kWidth= */ 0)`.
- Write each include with the full path, for example `#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"`.
- The C++ namespace is `mlir::applegpu`. Library names start with `MLIRAppleGPU`.
- Use `add_mlir_dialect_library` for dialect libraries, `add_mlir_conversion_library` for passes and `add_mlir_translation_library` for emitters.
- A test folder with a capital letter mirrors a layer of the code. A folder with a lowercase name holds helpers, not tests.
- The `--show-dialects` check is in `test/Dialect/AppleGPU/commandline.mlir`. The name comes from upstream's `mlir/test/mlir-opt/commandline.mlir`.
- Version numbers are only in `utils/pins.txt`:
  - Scripts read the pins.
  - A pinned project can name other versions. For example, vllm-metal names its vLLM and torch versions. Scripts get these versions from the pinned project. Do not pin them again.
  - Comments, `README.md` and the FAQ use the name of a pin (`TRITON_TAG`, `PYTHON_VERSION`), not its value. Then a change to a pin changes no text.
  - Exception: this file and `docs/plan.md` give values, because they record which version we checked.
- Write comments as "Comments" below says.
- Use upstream MLIR (`mlir/` in LLVM) as the model for the structure:
  - `lib/Target/Cpp` for the emitter;
  - `NVGPU`, `GPUToNVVM` and `test/Integration/GPU/CUDA` for the NVIDIA version of each layer.

## Comments

This section is the only place where the comment style is written. It applies to code comments, docstrings, TableGen descriptions and test headers. People read them with the code in front of them.

Write each comment in this order:

1. What the code does, in plain words. Start with a verb: "Prints an `arith.constant`.", "Finds, for each 8x8 fragment ...". Start a test header with "Checks ...".
2. The rule that the code follows, in concrete terms. Example: "its position in thread 0 rounded down to multiples of 8". Do not give the derivation. In a test, say why the expected values are correct. A small table of registers or coordinates is fine.
3. The limits, and what the code rejects. Give the reason for each in a clause.

Also:

- Show the output when there is one, for example the MSL that the code prints: `float4(1.5f)`, not `float4(...)`.
- Define each term that a comment introduces, for example "8x8 fragment (one `simdgroup_matrix`)" or "top-left corner".
- Write one idea in each sentence.
- Use "it", "which" and "each" only when the noun that they refer to is clear.
- Keep comments to a few lines.
- Put each comment at the code that it describes: a function, a class, a constant or a conversion pattern.
- Start a file with one or two sentences that say what the file is for. Do not describe its functions there, and do not give an example. A command-line tool also has a usage text: its command line and its options.
- Write only what a reader needs to use or change the code. Leave out what the code already shows.
- Do not argue that the code is correct, for example by saying that Triton's other backends do the same. The reasons for limits, rejections and hardware facts stay. A test still says why its expected values are correct.
- Do not refer to other documents, such as `docs/design-faq.md` or `docs/plan.md`.
- Do not name a chip, such as M4, in a comment. State what you expect on every Apple GPU, with the reason in one clause.
  - Example: "Every Apple GPU is expected to round to nearest, since Apple's compiler fixes the rounding in AIR."
  - Put the evidence in `docs/plan.md`: measurements on one chip, and sources such as Mesa.
- When a test has several cases, put the reason for each case just above its code. Put its CHECK lines just below that code. Keep only the general rule in the header.
- Describe only what exists now. Do not name future steps, plan step numbers or things that do not exist yet. Make the code general enough that a later step needs only a small edit.
- When you change a comment, rewrite all of it in this style, even for a small addition.

Example: `fragmentRegisters` in `triton-plugin/ConvertTritonToAppleGPU.cpp`.

```cpp
// Finds, for each 8x8 fragment of `type` (one simdgroup_matrix), the two
// registers this thread holds in it: fragments[top-left corner of the
// fragment] = {left element, right element}.
//
// Each thread holds two side-by-side elements of every fragment. So a
// register's fragment is its position in thread 0 rounded down to
// multiples of 8, and an odd column means the right element.
//
// Correct only when both sizes of `type` are multiples of 8, as
// SimdgroupDotOpConversion checks: below 8, toLinearLayout gives some lanes
// a zero basis, and a fragment repeats elements.
```
