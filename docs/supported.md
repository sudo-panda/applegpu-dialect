# What is supported

The full lists of what the dialect, the passes, the MSL emitter, the Triton plugin, Tritonite and the vLLM platform support today. [`README.md`](../README.md) gives the highlights, [`terms.md`](terms.md) the terms, and [`plan.md`](plan.md) the next steps and the evidence.

## Dialect

`applegpu-opt` parses, verifies and prints the dialect together with upstream's `gpu`, `arith`, `math`, `scf` and `vector`. The dialect has:

- pointers in MSL's `device` and `threadgroup` address spaces, with loads, stores, atomics, fences and casts between pointee types;
- threadgroup allocation;
- `simdgroup_matrix` fragments.

## Passes

`applegpu-expand-subgroup-reduce` expands the `gpu.subgroup_reduce` ops that MSL has no function for into `gpu.shuffle` and arithmetic, with upstream MLIR's patterns. These are:

- reductions over clusters smaller than the SIMD-group;
- the NaN-propagating `minimumf` and `maximumf`.

`applegpu-opt` runs the pass, and so does the Triton plugin on each kernel it lowers.

## MSL emitter

`applegpu-translate --mlir-to-msl` prints kernels with:

| Kind | What it prints |
|---|---|
| Arithmetic | arithmetic and comparisons on i32, i64, `index`, f32, f16 and bf16; comparisons also on i8 and i16 |
| `math` functions | on f32 and f16 |
| Casts | between i32, i64 and `index`; from i1 to wider integers; between `float`, `half` and `bfloat`; between these three and 32-bit and 64-bit integers |
| Minima and maxima | of i32, i64 and `index`, and of f32 and f16; those of floats skip NaN |
| Pointers | loads and stores, and casts from and to their 64-bit GPU addresses |
| Atomics | on 32-bit integers, `float` add and exchange, and 64-bit unsigned maxima and minima that return nothing, as MSL has them. The last two work only in `device` memory. |
| Memory | fences, threadgroup memory and `gpu.barrier` |
| Vectors | loads, stores and constants |
| Positions | the thread's and threadgroup's positions and the grid's size in threadgroups (`gpu.thread_id`, `gpu.block_id` and `gpu.grid_dim`) |
| SIMD-groups | `gpu.shuffle`, and `gpu.subgroup_reduce` across the whole SIMD-group: sums, products, minima and maxima that skip NaN, and bitwise reductions. Both take f32, f16 and integers of 8 to 32 bits. |
| Clustered reductions | of `float`, `half` and 32-bit integers, once `applegpu-expand-subgroup-reduce` has expanded them |
| `simdgroup_matrix` | loads, stores and multiply-accumulates, and each thread's two elements |
| Control flow | `scf.if`, `scf.for` and `scf.while` |

The tests compile its output with Apple's Metal compiler and run it on the GPU.

`applegpu-translate --mlir-to-msl-metadata` prints, as JSON, what a launcher needs:

- each argument's buffer slot, name and type;
- the threads per threadgroup;
- the threadgroup memory.

The Triton plugin stores the MSL and this JSON on the module, as `applegpu.msl` and `applegpu.metadata`.

## Triton operations

The plugin runs inside Triton. It gives `tt.dot` Apple's `simdgroup_matrix` layout and lowers kernels to per-thread IR. It supports:

- **Program ids**: `tl.program_id`, and `tl.num_programs` along each axis.
- **Elementwise operations**, on the types that the MSL emitter prints, and tensors of one value (`tl.zeros`, `tl.full`).
- **Shapes**:
  - `expand_dims` and `broadcast`, as in 2-D offsets: `rows[:, None] * stride + cols[None, :]`;
  - `reshape`, as in `tl.sum(x)` and `tl.max(x)` without an axis.
- **Loads and stores**: masked and vector ones, also of bool tensors, with one byte for each element.
- **Pointers from addresses**: pointers made from 64-bit GPU addresses (`tt.int_to_ptr`), as in vLLM's pointer tables.
- **Reductions**: inside a SIMD-group, and across SIMD-groups through threadgroup memory. Inside a SIMD-group they take the types of the MSL emitter's SIMD-group reductions.
- **Scans**: `tl.cumsum` and `tl.associative_scan` of one tensor, from the first element to the last, inside a SIMD-group and across SIMD-groups. They take the types of the MSL emitter's shuffles.
- **Layout conversions**: through threadgroup memory, unless each thread keeps its elements. A pointer goes through it as its 64-bit GPU address, and a boolean as one byte.
- **Buffers in threadgroup memory**: written from and read into tensors (`ttg.local_alloc` and `ttg.local_load`), swizzled or not.
- **Matrix multiplications on `simdgroup_matrix`**: f16, bf16 or f32 operands into f32, with sizes that are multiples of 8. Each is one multiply-accumulate per 8x8 block of the result and 8 of K.
- **Other matrix multiplications**: one `fma` per product in each thread. The operands and the result are all f32 or all f16, or f16 or bf16 operands are extended to f32 for an f32 result.
- **Control flow**: `for` loops that carry tensors, such as an accumulator and its pointers, and early returns (`if ...: return`), lifted to `scf.if`. "Not supported yet" gives the one form of early return that fails.
- **Atomics**: one per element, with the fences and barriers that the order needs:
  - on i32: add, and, or, xor, exchange, and signed and unsigned maxima and minima;
  - on f32: add and exchange;
  - on i64: unsigned maxima and minima, when the kernel does not use the old value.

## Triton kernels that the tests run

These compile to MSL in Triton's process and run on the GPU:

- Triton's vector add;
- a 2-D transpose;
- FMA dots, and `simdgroup_matrix` dots, of f32, f16 and bf16;
- a loop that adds up a row's tiles;
- a tile's column sums and row maxima;
- a kernel whose programs return early.

The test harness `test/runners/run_kernel.py` loads a compiled kernel's MSL with `torch.mps.compile_shader`. It runs the kernel on PyTorch's MPS tensors, with the arguments bound as the JSON says, and compares the results with torch on the CPU. These pass through it:

- vector add in f32, f16 and bf16;
- a logical not on bool tensors;
- vLLM's attention, with Qwen3-0.6B's shapes in bf16: `kernel_unified_attention` in its 2-D and 3-D modes, the 3-D mode followed by `reduce_segments`. It matches a torch attention over the same paged KV cache within its rounding to bf16.

vLLM's KV-cache write, `reshape_and_cache_kernel_flash`, runs with Qwen3-0.6B's shapes in bf16 and f16. It puts each token's key and value into its slot of the paged KV cache, skips padding tokens, and matches torch's copy exactly.

## Tritonite, the Triton backend

Tritonite makes Triton itself compile and launch kernels for Apple GPUs. A plain `kernel[grid](...)` call on PyTorch's MPS tensors does these steps:

1. It compiles the kernel in Triton's process and stores it in Triton's cache.
2. It loads the MSL with `torch.mps.compile_shader`.
3. It runs the kernel on PyTorch's MPS stream.

These kernels run this way:

- **Vector add** in f32, f16 and bf16.
- **A kernel that stores `tl.num_programs`** of a 3-D grid.
- **A plain GEMM**, Triton's matmul tutorial, with bf16 or f16 inputs and an f32 accumulator. It runs on `simdgroup_matrix` and on FMA dots. It matches `torch.matmul` within its rounding, also for sizes that are not multiples of its blocks.
- **Atomics**: a masked histogram, the bit mask of vLLM's `_bincount_kernel`, and signed maxima and minima. Also f32 sums, one add per program, and the old values that an add returns. All equal torch.
- **vLLM's `bincount`**, which launches `_bincount_kernel` on blocks of 1024 tokens. It gives torch's prompt bit masks and output token counts.
- **A kernel that uses a table of GPU addresses** to read and write MPS tensors. `pointer_table` in `tritonite/driver.py` builds the table. Each launch makes those tensors resident first, so Metal's shader validation reports nothing.
- **vLLM's attention wrapper**, `unified_attention`, called with MPS tensors as vLLM's Triton attention backend calls it. Its 2-D and 3-D modes, with Qwen3-0.6B's shapes in bf16, match a torch attention over the same paged KV cache within their rounding to bf16.

## vLLM platform

Tritonite is also a vLLM platform plugin, named `tritonite`. With it, vLLM serves Qwen3-0.6B on PyTorch's MPS device, without vllm-metal. When vllm-metal is installed too, pick this platform with `VLLM_PLUGINS=tritonite`.

- **What compiles with this backend**: vLLM's own Triton attention, its KV-cache write and 10 of its model runner's Triton kernels. So do the platform's own two Triton kernels, for RMSNorm and for rotary position embeddings (RoPE). The rest is vLLM's PyTorch code.
- **Attention**: the platform launches vLLM's kernel with its own sizes for two kinds of batches. Both need 16-bit types and a head size of at most 128. All other batches keep vLLM's sizes.
  - When each sequence has one new token: 8 query rows, tiles of 32 KV tokens and at most 4 segments. This needs at most 8 query heads per KV head. With `VLLM_BATCH_INVARIANT=1`, these batches keep these sizes, because the output of a request does not depend on them.
  - When the new tokens fill at least 4 programs of 32 query rows per sequence, as a mean: 32 query rows and tiles of 16 KV tokens. With 2 query heads per KV head, this is a mean of 64 new tokens. With `VLLM_BATCH_INVARIANT=1`, these batches keep vLLM's sizes.
- **RMSNorm**: the kernel serves vLLM's `rms_norm` and `fused_add_rms_norm`, on tensors of 2 or 3 dimensions with a weight of the same type, in bf16, f16 and f32. The width can be any size. Norms without a weight, and norms that take the variance of a part of the row, use vLLM's PyTorch code.
- **RoPE**: the kernel serves vLLM's plain `RotaryEmbedding`, for whole heads whose size is a power of two, in bf16, f16 and f32. Its scaled variants, such as Llama 3's, and all other cases use vLLM's PyTorch code. When the kernel is on, the platform rejects a `max_model_len` above the number of positions in the model's RoPE cache. When it is off, the platform only warns.
- **Output**: greedy output agrees with Hugging Face transformers in f32.

Requests also use the sampler's Triton kernels, which compile with this backend too. The server compiles them when it starts. `test/Integration/Triton/vllm_sampler_launch.py` compares the results of vLLM's sampler functions with a torch reference on the CPU. Two kernels have a test of their own.

| Requests with | Sampler kernels | Check |
|---|---|---|
| Any temperature | `_temperature_kernel`, `_gumbel_sample_kernel` and `_gumbel_combine_kernel` | The scaled logits, and the sampled tokens for given seeds and positions. |
| `min_p` | `_min_p_kernel` | The kept logits. |
| Penalties (repetition, presence or frequency) | `_bincount_kernel` and `_penalties_kernel` | The changed logits, also with draft tokens. `bincount_launch.py` checks the token counts. |
| `top_k` or `top_p`, which the defaults of Qwen3-0.6B set | `_topk_topp_kernel` | `vllm_top_k_top_p_launch.py` compares the kept logits with an f64 reference, also under a grammar mask. |
| A logit bias, allowed tokens or a minimum number of tokens | `_bias_kernel` | The changed logits. |
| Bad words | `_bad_words_kernel` | The masked tokens, also with draft tokens. |
| Log probabilities | `_topk_log_softmax_kernel`, `_ranks_kernel` and `_fill_logprob_token_ids_kernel` | The log probabilities and the ranks, from f32 and bf16 logits. |

The platform launches vLLM's top-k and top-p kernel with tiles of 4096 logits. vLLM's own tiles of 8192 need 64 KB of threadgroup memory, and Apple GPUs allow 32 KB.

Top-p without top-k can keep a few more or fewer tokens than an exact top-p. This comes from vLLM's algorithm, which stops its search for the cutoff after 18 steps. The tokens in question have probabilities close to the cutoff.

## Not supported yet

- **Triton's autotuner** cannot run, because the backend has no benchmarker.
- **An early return inside an `if` whose other path goes on** does not compile.
- **Matrix multiplications** whose result is not f32 or f16 do not compile.
- **Other atomics on i64 and f32** do not compile, because MSL has none.
- **`tl.atomic_cas`** has no lowering.
- **Reverse scans**, and scans of several tensors at once, do not compile.
- **An atomic with `scope="sys"`** does not compile, because MSL's fences do not reach that far.
- **The old value of an atomic** cannot be used when several threads hold the element, because only one of them gets it. This is always so for a scalar atomic.
- **The MSL emitter** cannot print:
  - `arith.minimumf` and `arith.maximumf`, which propagate NaN, and so the reductions that use them;
  - arithmetic on i8 and i16;
  - casts between floats and i8 or i16, and between i8 or i16 and other integers, except from i1;
  - `math` functions, minima and maxima on `bf16`, because MSL has none for `bfloat`;
  - `math.erf` (`tl.math.erf`);
  - shuffles and SIMD-group reductions of `bf16` and of 64-bit integers, because MSL has none.

"Gaps to fix when a kernel needs them" in the [plan](plan.md) has more about some of these.
