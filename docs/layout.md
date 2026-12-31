# Layout

The folders of the repository, and what each one holds.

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
    vllm_plugin/           the vLLM platform plugin "tritonite": platform, worker, the
                           RMSNorm and RoPE kernels, and the check for GPU errors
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
  runners/                 run_grid.mm, triton_to_ttgir.py, run_kernel.py, paged_attention.py and
                           check_simdgroup_fragments.py (helpers, not tests)
benchmarks/                vLLM serves Qwen3-0.6B on our platform and on vllm-metal: run_all.sh,
                           run_arm.sh, ablate_attention.py, profile_step.py, serve_memory.py,
                           summarize.py (usage in each header), and arms.py, which sets up an
                           arm for the Python scripts
  runs/                    the raw outputs of each run, <date>-<chip>, and of profile_step.py,
                           <date>-<chip>-profile (git ignores it)
  results/                 one summary for each machine, <chip>-<memory>gb.md
utils/                     setup.sh, pins.txt and other workflow scripts
docs/                      supported.md, plan.md, design-faq.md, build-and-test.md, layout.md,
                           terms.md, applegpu-pipeline.svg
.github/workflows/         ci.yml: GitHub Actions runs utils/setup.sh --no-triton on Linux
                           and macOS
```

Planned: `runtime/`, a Metal runtime library with a C interface of `applegpu_*` functions.
