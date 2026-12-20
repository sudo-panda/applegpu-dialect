//===- Passes.td - AppleGPU pass definitions ---------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_CONVERSION_PASSES
#define APPLEGPU_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// ExpandSubgroupReduce
//===----------------------------------------------------------------------===//

def ExpandSubgroupReducePass : Pass<"applegpu-expand-subgroup-reduce"> {
  let summary = "Expand the gpu.subgroup_reduce ops MSL has no function for "
                "into gpu.shuffle";
  let description = [{
    Expands the scalar `gpu.subgroup_reduce` ops that MSL has no single
    `simd_*` function for: clustered ones smaller than the SIMD-group (a size
    below 32, or a stride other than 1), and every `minimumf` and `maximumf`,
    since `simd_min` and `simd_max` skip NaN lanes. Upstream MLIR's
    `SubgroupReduceLowering` patterns turn each into a butterfly of
    `gpu.shuffle xor`, each followed by the reduction's `arith` op; offsets
    are the stride times 1, 2, 4, ... below the stride times the size.

    Values of 8, 16 and 32 bits are shuffled in their own type, not packed
    into `i32`. Vectors and wider scalars are left for the emitter. A cluster
    that does not fit in a SIMD-group (a stride of 32 or more, or size times
    stride above 32) fails the pass.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

#endif // APPLEGPU_CONVERSION_PASSES
