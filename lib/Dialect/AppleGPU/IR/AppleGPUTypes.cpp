//===- AppleGPUTypes.cpp - AppleGPU dialect types -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUTypes.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::applegpu;

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOpsEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOpsTypes.cpp.inc"

void AppleGPUDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOpsTypes.cpp.inc"
      >();
}

LogicalResult PtrType::verify(function_ref<InFlightDiagnostic()> emitError,
                              Type pointee, AddressSpace addressSpace) {
  // The scalars MSL keeps in memory: no i1 (Triton stores booleans as i8)
  // and no f64 (Metal has no double).
  if (auto i = dyn_cast<IntegerType>(pointee)) {
    if (llvm::is_contained({8u, 16u, 32u, 64u}, i.getWidth()))
      return success();
  } else if (pointee.isF16() || pointee.isBF16() || pointee.isF32()) {
    return success();
  }
  return emitError() << "pointee must be i8, i16, i32, i64, f16, bf16 or f32, "
                        "got "
                     << pointee;
}
