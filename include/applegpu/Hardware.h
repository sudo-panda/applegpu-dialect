//===- Hardware.h - Hardware facts of Apple GPU families --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Holds the hardware facts that passes and emitters use, so that none of them
// keeps its own copy. Each fact is the same on every Apple GPU family that
// Metal supports, so each is one constant.
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_HARDWARE_H
#define APPLEGPU_HARDWARE_H

namespace mlir::applegpu {

/// The threads in a SIMD-group, the lanes that gpu.shuffle and
/// gpu.subgroup_reduce work across: 32 on every Apple GPU family Metal
/// supports.
constexpr unsigned simdgroupWidth = 32;

/// The rows and columns of a simdgroup_matrix, the matrix a SIMD-group
/// multiplies: 8 x 8 on every Apple GPU family Metal supports.
constexpr unsigned simdgroupMatrixSize = 8;

/// The [[buffer(i)]] slots of a kernel, which hold its device buffers and
/// its scalar arguments: 31, buffer(0) to buffer(30), on every Apple GPU
/// family Metal supports, since Metal's compiler rejects buffer(31) before
/// it knows the GPU.
constexpr unsigned maxBufferSlots = 31;

} // namespace mlir::applegpu

#endif // APPLEGPU_HARDWARE_H
