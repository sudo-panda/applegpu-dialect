//===- ExpandSubgroupReduce.h - Expand gpu.subgroup_reduce ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_CONVERSION_EXPANDSUBGROUPREDUCE_EXPANDSUBGROUPREDUCE_H
#define APPLEGPU_CONVERSION_EXPANDSUBGROUPREDUCE_EXPANDSUBGROUPREDUCE_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::applegpu {

#define GEN_PASS_DECL_EXPANDSUBGROUPREDUCEPASS
#include "applegpu/Conversion/Passes.h.inc"

} // namespace mlir::applegpu

#endif // APPLEGPU_CONVERSION_EXPANDSUBGROUPREDUCE_EXPANDSUBGROUPREDUCE_H
