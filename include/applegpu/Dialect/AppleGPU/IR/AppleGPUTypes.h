//===- AppleGPUTypes.h - AppleGPU dialect types ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_APPLEGPUTYPES_H
#define APPLEGPU_APPLEGPUTYPES_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Types.h"

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOpsEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOpsTypes.h.inc"

#endif // APPLEGPU_APPLEGPUTYPES_H
