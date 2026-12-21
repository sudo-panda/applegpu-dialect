//===- AppleGPUTypes.cpp - AppleGPU dialect types -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUTypes.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "applegpu/Hardware.h"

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

// No i1 (Triton stores booleans as i8) and no f64 (Metal has no double).
bool PtrType::isValidPointee(Type type) {
  if (auto i = dyn_cast<IntegerType>(type))
    return llvm::is_contained({8u, 16u, 32u, 64u}, i.getWidth());
  return type.isF16() || type.isBF16() || type.isF32();
}

LogicalResult PtrType::verify(function_ref<InFlightDiagnostic()> emitError,
                              Type pointee, AddressSpace addressSpace) {
  if (isValidPointee(pointee))
    return success();
  return emitError() << "pointee must be i8, i16, i32, i64, f16, bf16 or f32, "
                        "got "
                     << pointee;
}

// <rows x cols x elementType>, as for shaped types: <8x8xf32>.
Type SimdgroupMatrixType::parse(AsmParser &parser) {
  SmallVector<int64_t, 2> shape;
  Type elementType;
  if (parser.parseLess() ||
      parser.parseDimensionList(shape, /* allowDynamic= */ false) ||
      parser.parseType(elementType) || parser.parseGreater())
    return {};
  if (shape.size() != 2) {
    parser.emitError(parser.getNameLoc(), "expected rows x cols, got ")
        << shape.size() << " dimensions";
    return {};
  }
  return SimdgroupMatrixType::getChecked(
      [&] { return parser.emitError(parser.getNameLoc()); },
      parser.getContext(), shape[0], shape[1], elementType);
}

void SimdgroupMatrixType::print(AsmPrinter &printer) const {
  printer << "<" << getRows() << "x" << getCols() << "x" << getElementType()
          << ">";
}

LogicalResult
SimdgroupMatrixType::verify(function_ref<InFlightDiagnostic()> emitError,
                            int64_t rows, int64_t cols, Type elementType) {
  if (rows != simdgroupMatrixSize || cols != simdgroupMatrixSize)
    return emitError() << "simdgroup_matrix is " << simdgroupMatrixSize << "x"
                       << simdgroupMatrixSize << ", got " << rows << "x"
                       << cols;
  if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32())
    return emitError() << "element type must be f16, bf16 or f32, got "
                       << elementType;
  return success();
}
