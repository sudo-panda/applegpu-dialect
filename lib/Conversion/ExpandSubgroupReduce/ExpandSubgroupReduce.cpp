//===- ExpandSubgroupReduce.cpp - Expand gpu.subgroup_reduce ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Expands the gpu.subgroup_reduce ops that MSL has no function for into
// gpu.shuffle, by applying upstream's SubgroupReduceLowering patterns to those
// ops only. Which ops, and what they become, is in the pass's description in
// Passes.td.
//
//===----------------------------------------------------------------------===//

#include "applegpu/Conversion/ExpandSubgroupReduce/ExpandSubgroupReduce.h"
#include "applegpu/Hardware.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::applegpu {
#define GEN_PASS_DEF_EXPANDSUBGROUPREDUCEPASS
#include "applegpu/Conversion/Passes.h.inc"
} // namespace mlir::applegpu

using namespace mlir;

namespace {

using applegpu::simdgroupWidth;

// Whether the MSL emitter cannot print `op` as one simd_* function: its
// cluster is not the whole SIMD-group, or its kind is minimumf or maximumf,
// which simd_min and simd_max do not compute, since they skip NaN lanes.
bool needsExpansion(gpu::SubgroupReduceOp op) {
  std::optional<uint32_t> size = op.getClusterSize();
  if ((size && *size != simdgroupWidth) || op.getClusterStride() != 1)
    return true;
  return op.getOp() == gpu::AllReduceOperation::MINIMUMF ||
         op.getOp() == gpu::AllReduceOperation::MAXIMUMF;
}

struct ExpandSubgroupReducePass
    : applegpu::impl::ExpandSubgroupReducePassBase<ExpandSubgroupReducePass> {
  void runOnOperation() override {
    SmallVector<Operation *> ops;
    bool fits = true;
    getOperation()->walk([&](gpu::SubgroupReduceOp op) {
      if (!needsExpansion(op))
        return;
      // Upstream's patterns miss a cluster wider than the SIMD-group (size *
      // stride above it) and repeat their errors; one check here.
      uint64_t size = op.getClusterSize().value_or(simdgroupWidth);
      uint64_t stride = op.getClusterStride();
      if (stride >= simdgroupWidth || size * stride > simdgroupWidth) {
        op.emitOpError() << "cluster of size " << size << " and stride "
                         << stride << " does not fit in a SIMD-group of "
                         << simdgroupWidth << " lanes";
        fits = false;
        return;
      }
      // Vectors are left for the emitter: upstream would pack them with
      // vector.bitcast, which the emitter does not print.
      if (!isa<VectorType>(op.getType()))
        ops.push_back(op);
    });
    if (!fits)
      return signalPassFailure();
    if (ops.empty())
      return;

    // MSL shuffles 8-, 16- and 32-bit values as they are, so the patterns
    // are added for each width, the narrowest at the highest benefit, rather
    // than packing values into i32 with arith.bitcast, which the emitter
    // does not print.
    constexpr unsigned shuffleWidths[] = {8, 16, 32};
    RewritePatternSet patterns(&getContext());
    for (auto [i, bits] : llvm::enumerate(shuffleWidths)) {
      PatternBenefit benefit(std::size(shuffleWidths) - i);
      populateGpuLowerSubgroupReduceToShufflePatterns(patterns, simdgroupWidth,
                                                      bits, benefit);
      populateGpuLowerClusteredSubgroupReduceToShufflePatterns(
          patterns, simdgroupWidth, bits, benefit);
    }
    // Only the collected ops are rewritten; the shuffles and arith ops that
    // replace them are left as the patterns build them.
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingOps);
    if (failed(applyOpPatternsGreedily(ops, std::move(patterns), config)))
      signalPassFailure();
  }
};

} // namespace
