# AGENTS.md

This file is for coding agents and for people who work in this repository. It gives the rules, the everyday commands and where to find everything else. All paths are relative to the root of the repository.

Two folders have their own guide. Read it, together with this file, when you work in that folder:

- `test/AGENTS.md`: the kinds of tests, the lit features and Metal validation.
- `triton-plugin/AGENTS.md`: the rules for the Triton plugin, the Triton backend and the vLLM platform plugin.

## Terms

`docs/terms.md` defines the general terms, for example dialect, pass, kernel and SIMD-group. Each term has one meaning in this file.

- **Opaque layout**: a layout that the program cannot see. Only the hardware knows which thread holds which element.
- **Pin**: a fixed version of a dependency, written in `utils/pins.txt`.
- **Refactor**: a change to the structure of code that does not change what the code does.

## Where to find information

| What you need | Where it is |
|---|---|
| The highlights of what works today | `README.md` |
| The folders of the repository | `docs/layout.md` |
| The general terms | `docs/terms.md` |
| Every supported operation, type and tested kernel, and what is missing | `docs/supported.md` |
| The plan, step by step, with the findings behind each step | `docs/plan.md` |
| The reason for each design decision | `docs/design-faq.md` |
| The options of `utils/setup.sh`, the build without it, Triton support, the sanitizers and the known failures | `docs/build-and-test.md` |
| The kinds of tests, the lit features and Metal validation | `test/AGENTS.md` |
| Operations, types, attributes and passes | Their TableGen descriptions: `include/applegpu/Dialect/AppleGPU/IR/*.td`, `include/applegpu/Conversion/Passes.td` and `triton-plugin/AppleTT.td`. `ninja -C build mlir-doc` makes documents from them. |
| How the emitter prints each kind of operation | The comment on each function in `lib/Target/MSL/TranslateToMSL.cpp` |
| How `convert-triton-to-applegpu` lowers each Triton operation | The comment on each conversion pattern in `triton-plugin/ConvertTritonToAppleGPU.cpp` |
| How the Triton backend compiles and launches kernels | The docstrings in `triton-plugin/tritonite/compiler.py` and `driver.py` |
| How to use a test helper | The docstring of each function, or the usage text of a command-line tool: `test/runners/run_grid.mm`, `test/runners/triton_to_ttgir.py`, `test/runners/run_kernel.py`, `test/runners/paged_attention.py` |
| What a test checks | The header of the test file. `test/Target/MSL/` shows what the emitter prints. `test/TritonPlugin/convert_*.mlir` shows what `convert-triton-to-applegpu` converts. |

## Everyday commands

| Task | Command |
|---|---|
| Set up LLVM, Triton and this project, and run the tests | `utils/setup.sh` |
| Rebuild and run all tests | `ninja -C build check-applegpu` |
| Run one test | `ninja -C build applegpu-opt applegpu-translate`, then `.venv/bin/lit -v build/test/Target/MSL/msl_emit.mlir` |
| Run all tests under shader validation | `LIT_OPTS='-D applegpu_metal_validation=shader' ninja -C build check-applegpu` |
| Make the documents of the dialect | `ninja -C build mlir-doc` |

- Run `cmake` again after you move files or change a `CMakeLists.txt`.
- If `xcrun metal` fails, run `xcodebuild -downloadComponent MetalToolchain`.

## Rules

### Changes and commits

- Do not edit `deps/`. `utils/setup.sh` puts LLVM, Triton and vllm-metal there.
- Do not run `git clean -fdx` without `-e deps/ -e .venv/`. It deletes hours of builds.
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
  - How to build or test the project: in `docs/build-and-test.md`, or in `test/AGENTS.md` for the tests.
  - A new folder: in `docs/layout.md`.
  - A step that is complete or that changed: in `docs/plan.md`.
  - A new reason for a design decision: in `docs/design-faq.md`.
  - A change to the pipeline: in `docs/applegpu-pipeline.svg`.
  - A change that users can see: in `docs/supported.md`.
  - A change to a highlight or to a listed limit: also in "What works today" in `README.md`.
- Change an `AGENTS.md` file only when a rule or an everyday command changes.
- Put a rule for one folder only in the `AGENTS.md` of that folder.

### Design rules

`docs/design-faq.md` gives the reason for each design rule.

Some rules state facts. A label shows the status of a fact:

- **Tested**: a test or a measurement shows it.
- **Not tested**: it still needs a test.
- **Expected**: a guess, not yet shown.

#### Dependencies

- The backend does not depend on a frontend. Code in `include/`, `lib/` and `tools/` must not include, link or name Triton.
- Triton code can depend on the `applegpu` dialect. The `applegpu` dialect must not depend on Triton code.
- Put all Apple-specific Triton code in `triton-plugin/`. Do not patch Triton.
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

## Conventions

- Format C++ with `clang-format` in LLVM style. The settings are in `.clang-format` at the root. MLIR and Triton use the same style.
- Give each literal argument the name of its parameter, in LLVM style. A literal is a number, `true`, `false` or `nullptr`. Put a space inside each side of the comment. Example: `getMatrixOrder(rank, /* rowMajor= */ true)`.
- Variables and named constants do not need a parameter name, because their own names already say what they are. Example: `DotOperandEncodingAttr::get(ctx, /* opIdx= */ 0, mma, /* kWidth= */ 0)`.
- Write each include with the full path, for example `#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"`.
- The C++ namespace is `mlir::applegpu`. Library names start with `MLIRAppleGPU`.
- Use `add_mlir_dialect_library` for dialect libraries, `add_mlir_conversion_library` for passes and `add_mlir_translation_library` for emitters.
- Version numbers are only in `utils/pins.txt`:
  - Scripts read the pins.
  - A pinned project can name other versions. For example, vllm-metal names its vLLM and torch versions. Scripts get these versions from the pinned project. Do not pin them again.
  - Comments, `README.md` and the FAQ use the name of a pin (`TRITON_TAG`, `PYTHON_VERSION`), not its value. Then a change to a pin changes no text.
  - Exception: `docs/build-and-test.md` and `docs/plan.md` give values, because they record which version we checked.
- Use upstream MLIR (`mlir/` in LLVM) as the model for the structure:
  - `lib/Target/Cpp` for the emitter;
  - `NVGPU`, `GPUToNVVM` and `test/Integration/GPU/CUDA` for the NVIDIA version of each layer.

## Comments

This section is the only place where the comment style is written. It covers code comments, docstrings, TableGen descriptions and test headers.

When to comment:

- Comment only what the code does not show: what a file or function is for, a rule that is not obvious, a limit or a hardware fact.
- Do not restate the code, for example "Increments the counter".
- Do not describe your change, for example "Now uses X". Describe the code as it is.
- Do not edit comments away from the code that you change.

What to write:

- Say what the code does and why, not how it works line by line. Start with a verb: "Prints an `arith.constant`."
- Give the reason for each limit or rejection in one clause.
- Show the real output: `float4(1.5f)`, not `float4(...)`.
- Define each new term in a few words, for example "8x8 fragment (one `simdgroup_matrix`)".

What to leave out:

- Derivations, measurements and evidence that the code is correct. Put them in `docs/plan.md`.
- References to other documents, names of chips and future steps. Instead of a chip, state what you expect on every Apple GPU.

Length:

- Start a file with one or two sentences that say what the file is for. A command-line tool adds a usage text: its command lines and its options.
- Keep every other comment and docstring to at most 5 lines.
- Usage texts, TableGen descriptions, and tables or sample output in test headers do not count.

Tests:

- Start a test header with "Checks ...". Say why the expected values are correct.
- Put the reason for each case just above its code, and its CHECK lines just below that code.

When you change a comment, rewrite all of it in this style.
