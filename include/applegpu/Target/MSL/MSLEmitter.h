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

/// Translates the gpu.func kernels nested in `op` to Metal Shading Language
/// and writes the result to `os`.
///
/// Fails with an error on what it cannot print exactly, and on a kernel with
/// more arguments than Metal's [[buffer(i)]] slots (`maxBufferSlots` in
/// Hardware.h).
LogicalResult translateToMSL(Operation *op, raw_ostream &os);

/// Writes, as JSON, what a launcher needs to run each gpu.func kernel nested
/// in `op` once translateToMSL has printed it:
///
///   {"kernels": [{"name": "add_kernel",
///                 "threads_per_threadgroup": [128, 1, 1],
///                 "threadgroup_memory_bytes": 0,
///                 "arguments": [{"slot": 0, "name": "x_ptr",
///                                "kind": "buffer", "type": "f32"}, ...]}]}
///
/// - `name` is the kernel's name in the MSL.
/// - `threads_per_threadgroup` is the kernel's `known_block_size`, or null
///   without one.
/// - `threadgroup_memory_bytes` is the sum of the kernel's
///   `applegpu.threadgroup_alloc` sizes, each rounded up to its 32-byte
///   alignment. Metal is expected to use at most this, since it places each
///   array at a multiple of 32 bytes and rounds only the end up to 16.
/// - `arguments` lists the kernel's arguments in order. `slot` is the
///   argument's `[[buffer(slot)]]`, which is its position. `kind` is `buffer`
///   (a device pointer) or `scalar` (one value). `type` is the MLIR name of
///   the buffer's element type or of the scalar's type, with index as i32,
///   its width in MSL. `name` is the argument's name location, such as
///   `loc("x_ptr")` from Triton, or null without one.
///
/// Fails, and writes nothing, on kernel arguments that translateToMSL
/// rejects: an argument type it cannot print, or more arguments than slots.
LogicalResult translateToMSLMetadata(Operation *op, raw_ostream &os);

/// Registers the `mlir-to-msl` translation.
void registerToMSLTranslation();

/// Registers the `mlir-to-msl-metadata` translation.
void registerToMSLMetadataTranslation();

} // namespace applegpu
} // namespace mlir

#endif // APPLEGPU_TARGET_MSL_MSLEMITTER_H
