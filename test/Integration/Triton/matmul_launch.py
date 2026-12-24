# Checks that Triton's matmul tutorial runs on MPS tensors through Triton's
# own launch, kernel[grid](...), on both dot paths, and matches torch.matmul.
# Also prints the time per call of each case next to torch.matmul's on MPS.
#
# The reference is torch.matmul on the CPU in f32, from the same 16-bit
# inputs. Products of 16-bit floats are exact in f32, so only the f32 sums
# and the rounding of the output differ. A sum of K terms in f32, in any
# order, is within g * sum_k |a_ik| |b_kj| of the exact sum, with
# g = K u / (1 - K u) and u = 2^-24. Rounding to nearest adds at most u16
# times the value. So each element is within u16 |ref| + (1 + u16) 2 g
# (|A| |B|)_ij of the reference, where 2 g covers both sums.
#
# No CHECK line tests the times. Run this file alone to measure them,
# because lit runs other GPU tests at the same time.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  GROUP_M: tl.constexpr):
    # Programs in groups of GROUP_M rows of blocks, so that neighbours reuse B.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size)
    pid_n = (pid % (GROUP_M * num_pid_n)) // group_size

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_left, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(rows[:, None] < M) & (cols[None, :] < N))


# Gives each dot path its launch options, and whether its MSL multiplies on
# simdgroup_matrix. apple-accelerate-matmul picks the path from the block
# sizes: blocks of 64x64x32 are multiples of 8, so the dot takes the
# simdgroup_matrix layout; blocks of 4x64x32 are not, so it stays an FMA dot.
PATHS = {
    "simdgroup_matrix": (dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4), True),
    "FMA": (dict(BLOCK_M=4, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4), False),
}
# Lists the sizes (M, N, K): square ones, one that is not a multiple of the
# blocks, and Qwen3-0.6B's linear layers for 1, 16 and 512 tokens (gate and
# up: N = 3072, K = 1024; down: N = 1024, K = 3072). Triton compiles M = 1
# with M as a constant, and 300x500x700 without tt.divisibility on its
# strides.
SIZES = [(512, 512, 512), (1024, 1024, 1024), (300, 500, 700),
         (1, 3072, 1024), (16, 3072, 1024), (512, 3072, 1024),
         (1, 1024, 3072), (16, 1024, 3072), (512, 1024, 3072)]
# Gives each type its torch dtype and u16, the largest relative error of a
# rounding to it.
DTYPES = {"bf16": (torch.bfloat16, 2.0**-8), "f16": (torch.float16, 2.0**-11)}


def launch(a, b, c, options):
    """Launches matmul_kernel for c = a @ b and returns the compiled kernel."""
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, options["BLOCK_M"]) * triton.cdiv(N, options["BLOCK_N"]), )
    return matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0),
                               b.stride(1), c.stride(0), c.stride(1), **options)


def run(path, dtype_name, M, N, K):
    """Checks one case, prints its times, and returns True when it passes."""
    options, simdgroup = PATHS[path]
    dtype, u16 = DTYPES[dtype_name]
    label = f"{path} {dtype_name} {M}x{N}x{K}"
    a = torch.randn(M, K, dtype=dtype)
    b = torch.randn(K, N, dtype=dtype)
    a_mps, b_mps = a.to("mps"), b.to("mps")
    # NaN, so that an element that no program stores fails the check.
    c = torch.full((M, N), float("nan"), dtype=dtype, device="mps")
    msl = launch(a_mps, b_mps, c, options).asm["msl"].decode("utf-8")
    if ("simdgroup_multiply_accumulate(" in msl) != simdgroup:
        print(f"{label}: FAIL, the MSL does not take the {path} path")
        return False
    expected = a.float() @ b.float()
    g = K * 2.0**-24 / (1 - K * 2.0**-24)
    bound = u16 * expected.abs() + (1 + u16) * 2 * g * (a.float().abs() @ b.float().abs())
    # check compares each error, divided by its bound, with 0 within 1.
    error = (c.cpu().float() - expected).abs()
    ok = run_kernel.check(label, error / bound, torch.zeros_like(bound), atol=1.0)
    out = torch.empty(M, N, dtype=dtype, device="mps")
    ours = run_kernel.time_per_call(lambda: launch(a_mps, b_mps, c, options))
    torch_time = run_kernel.time_per_call(lambda: torch.matmul(a_mps, b_mps, out=out))
    print(f"{label}: {ours * 1e3:.3f} ms per call, torch.matmul {torch_time * 1e3:.3f} ms, "
          f"ratio {ours / torch_time:.2f}")
    return ok


torch.manual_seed(0)
passed = True
for path in PATHS:
    for dtype_name in DTYPES:
        count = sum(run(path, dtype_name, *size) for size in SIZES)
        print(f"{path} {dtype_name}: {count} of {len(SIZES)} sizes ok")
        passed &= count == len(SIZES)
# CHECK: simdgroup_matrix bf16: 9 of 9 sizes ok
# CHECK: simdgroup_matrix f16: 9 of 9 sizes ok
# CHECK: FMA bf16: 9 of 9 sizes ok
# CHECK: FMA f16: 9 of 9 sizes ok
sys.exit(0 if passed else 1)
