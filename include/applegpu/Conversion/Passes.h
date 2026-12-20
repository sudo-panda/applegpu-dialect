//===- Passes.h - AppleGPU pass registration --------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_CONVERSION_PASSES_H
#define APPLEGPU_CONVERSION_PASSES_H

#include "applegpu/Conversion/ExpandSubgroupReduce/ExpandSubgroupReduce.h"

namespace mlir::applegpu {

/// Generate the code for registering the passes.
#define GEN_PASS_REGISTRATION
#include "applegpu/Conversion/Passes.h.inc"

} // namespace mlir::applegpu

#endif // APPLEGPU_CONVERSION_PASSES_H
