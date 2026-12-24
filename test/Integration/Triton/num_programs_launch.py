# Checks, on the GPU, that tl.num_programs(0), (1) and (2) give the sizes of
# a 3-D grid, launched through Triton's own kernel[grid](...).
#
# On a (2, 3, 4) grid, each of the 24 programs stores 2, 3, 4 in its own row.
# The row index also uses the sizes, so a wrong size gives a wrong value or
# leaves a row at -1. The extra last row stays -1, so no program writes past
# the grid.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s
# CHECK: num_programs: ok

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def num_programs_kernel(out_ptr):
    nx = tl.num_programs(0)
    ny = tl.num_programs(1)
    nz = tl.num_programs(2)
    row = tl.program_id(0) + nx * (tl.program_id(1) + ny * tl.program_id(2))
    tl.store(out_ptr + row * 3, nx)
    tl.store(out_ptr + row * 3 + 1, ny)
    tl.store(out_ptr + row * 3 + 2, nz)


GRID = (2, 3, 4)
PROGRAMS = GRID[0] * GRID[1] * GRID[2]
out = torch.full((PROGRAMS + 1, 3), -1, dtype=torch.int32, device="mps")
num_programs_kernel[GRID](out)
expected = torch.full((PROGRAMS + 1, 3), -1, dtype=torch.int32)
expected[:PROGRAMS] = torch.tensor(GRID, dtype=torch.int32)
sys.exit(0 if run_kernel.check("num_programs", out, expected) else 1)
