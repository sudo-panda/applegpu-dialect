//===- MSLEmitter.h - Metal Shading Language emitter ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_TARGET_MSL_MSLEMITTER_H
#define APPLEGPU_TARGET_MSL_MSLEMITTER_H

#include "mlir/Support/LLVM.h"

namespace mlir {
class Operation;

namespace applegpu {

/// Writes the gpu.func kernels nested in `op` to `os` as Metal Shading
/// Language. Fails with an error on what it cannot print exactly, and on a
/// kernel with more arguments than Metal's [[buffer(i)]] slots.
LogicalResult translateToMSL(Operation *op, raw_ostream &os);

/// Writes, as JSON, what a launcher needs to run each gpu.func kernel nested
/// in `op`: {"kernels": [{"name", "threads_per_threadgroup",
/// "threadgroup_memory_bytes", "arguments": [{"slot", "name", "kind",
/// "type"}]}]}. emitKernelMetadata in TranslateToMSL.cpp gives each field.
/// Fails, and writes nothing, on arguments that translateToMSL rejects.
LogicalResult translateToMSLMetadata(Operation *op, raw_ostream &os);

/// Registers the `mlir-to-msl` translation.
void registerToMSLTranslation();

/// Registers the `mlir-to-msl-metadata` translation.
void registerToMSLMetadataTranslation();

} // namespace applegpu
} // namespace mlir

#endif // APPLEGPU_TARGET_MSL_MSLEMITTER_H
