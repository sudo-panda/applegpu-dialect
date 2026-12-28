# AppleGPU: An MLIR Dialect and Backend for Apple GPUs

MLIR has dialects for NVIDIA, AMD and Intel GPUs, but none for Apple's. This repository adds one, `applegpu`, and a backend that turns it into Metal.

On top of it sits **Tritonite**, a [Triton](https://github.com/triton-lang/triton) backend. With Tritonite, vLLM serves Qwen3-0.6B on a Mac with its own Triton attention kernel, unchanged.

## Example

Write a Triton kernel as usual, and launch it on PyTorch's `mps` tensors:

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    tl.store(out_ptr + i, tl.load(x_ptr + i, mask=mask) + tl.load(y_ptr + i, mask=mask), mask=mask)

x, y = torch.rand(2, 4096, device="mps")
out = torch.empty_like(x)
kernel = add[(4,)](x, y, out, 4096, BLOCK=1024)
print(kernel.asm["msl"].decode())  # the generated Metal
```

Or serve a model with vLLM:

```sh
VLLM_PLUGINS=tritonite vllm serve Qwen/Qwen3-0.6B --max-model-len 4096 --generation-config vllm
```

## How it works

![AppleGPU compilation pipeline](docs/applegpu-pipeline.svg)

Triton's own passes choose which thread holds which data. Our plugin gives matrix multiplications Apple's `simdgroup_matrix` layout, and lowers the kernel to the `applegpu` dialect. The last step only prints Metal, because the passes make every decision before it.

The dialect does not depend on Triton, so standard MLIR can use it too, through `applegpu-opt` and `applegpu-translate`. The [design FAQ](docs/design-faq.md) gives the reasons.

## What works today

- **vLLM:** attention, the KV-cache write, RMSNorm, rotary position embeddings and 10 of the model runner's Triton kernels compile with this backend. Greedy output agrees with Hugging Face transformers in f32.
- **Triton:** loads and stores, reductions, loops, atomics and matrix multiplications, launched on PyTorch's MPS stream.
- **Speed:** on an M4, Tritonite takes 1.15 to 1.38 times as long per output token as vllm-metal on the same PyTorch backend. See the [benchmark results](benchmarks/results/m4-16gb.md).

Not yet:

- Requests with `top_k` or `top_p` fail. The model's defaults set both, so the server needs `--generation-config vllm`.
- Triton's autotuner does not run.
- Some types and operations are missing.

[What is supported](docs/supported.md) has the full lists. Next come faster kernels, more models, and an emitter for AIR, the IR of Apple's own compiler. The [plan](docs/plan.md) has the steps.

## Setup

You need an Apple silicon Mac with Xcode, CMake, Ninja and the Python version in [`utils/pins.txt`](utils/pins.txt). The first run builds Triton from source, which takes tens of minutes.

```sh
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/sudo-panda/applegpu-dialect.git
cd applegpu-dialect
utils/setup.sh --with-vllm    # without the flag: no PyTorch and vLLM
source .venv/bin/activate
export TRITONITE_PLUGIN=$PWD/build/triton-plugin/libAppleTritonPlugin.dylib
```

Run the tests with `ninja -C build check-applegpu`. [Build and test](docs/build-and-test.md) has every option, and the build on Linux or without Triton.

## More

- [Layout](docs/layout.md): the folders of the repository.
- [Terms](docs/terms.md): what each term means.
- [`AGENTS.md`](AGENTS.md): the rules and everyday commands, for contributors and coding agents.
