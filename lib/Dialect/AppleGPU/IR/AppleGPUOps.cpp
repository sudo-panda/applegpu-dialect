//===- AppleGPUOps.cpp - AppleGPU dialect ops ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/GPU/IR/GPUDialect.h"

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "mlir/IR/BuiltinTypes.h"

#define GET_OP_CLASSES
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.cpp.inc"

mlir::LogicalResult mlir::applegpu::SimdgroupSumOp::verify() {
  if (!(*this)->getParentOfType<mlir::gpu::GPUFuncOp>())
    return emitOpError("must be inside a gpu.func kernel");
  return mlir::success();
}

unsigned mlir::applegpu::getAccessWidth(uint64_t limit) {
  if (limit >= 4)
    return 4;
  if (limit >= 2)
    return 2;
  return 1;
}

namespace {

// A load or store moves the pointee type, or a vector of it as wide as
// getAccessWidth allows.
mlir::LogicalResult verifyAccessType(mlir::Operation *op,
                                     mlir::applegpu::PtrType ptr,
                                     mlir::Type type, llvm::StringRef what) {
  mlir::Type pointee = ptr.getPointee();
  if (type == pointee)
    return mlir::success();
  auto vec = llvm::dyn_cast<mlir::VectorType>(type);
  if (vec && vec.getRank() == 1 && !vec.isScalable() &&
      vec.getElementType() == pointee) {
    int64_t size = vec.getDimSize(0);
    if (size > 1 && mlir::applegpu::getAccessWidth(size) == size)
      return mlir::success();
  }
  return op->emitOpError() << what << " must be the pointee type " << pointee
                           << " or a vector of 2 or 4 of it, got " << type;
}

} // namespace

mlir::LogicalResult mlir::applegpu::LoadOp::verify() {
  return verifyAccessType(*this, getPtr().getType(), getResult().getType(),
                          "result");
}

mlir::LogicalResult mlir::applegpu::StoreOp::verify() {
  return verifyAccessType(*this, getPtr().getType(), getValue().getType(),
                          "value");
}

namespace {

// Only device memory has 64-bit GPU addresses.
mlir::LogicalResult verifyHasAddress(mlir::Operation *op,
                                     mlir::applegpu::PtrType ptr) {
  if (ptr.getAddressSpace() == mlir::applegpu::AddressSpace::Device)
    return mlir::success();
  return op->emitOpError() << "needs a device pointer, got " << ptr;
}

} // namespace

mlir::LogicalResult mlir::applegpu::IntToPtrOp::verify() {
  return verifyHasAddress(*this, getResult().getType());
}

mlir::LogicalResult mlir::applegpu::PtrToIntOp::verify() {
  return verifyHasAddress(*this, getPtr().getType());
}

mlir::LogicalResult mlir::applegpu::PtrCastOp::verify() {
  PtrType from = getPtr().getType(), to = getResult().getType();
  if (from.getAddressSpace() == to.getAddressSpace())
    return mlir::success();
  return emitOpError() << "must keep the address space, got " << from << " -> "
                       << to;
}

mlir::LogicalResult mlir::applegpu::AtomicRMWOp::verify() {
  mlir::Type pointee = getPtr().getType().getPointee();
  if (pointee.isF32()) {
    if (getKind() == AtomicRMWKind::Add || getKind() == AtomicRMWKind::Exch)
      return mlir::success();
    return emitOpError() << "'" << stringifyAtomicRMWKind(getKind())
                         << "' needs an integer pointee, got " << pointee;
  }
  if (pointee.isInteger(32) || pointee.isInteger(64))
    return mlir::success();
  return emitOpError() << "pointee must be i32, i64 or f32, got " << pointee;
}

mlir::LogicalResult mlir::applegpu::ThreadgroupAllocOp::verify() {
  if (getResult().getType().getAddressSpace() != AddressSpace::Threadgroup)
    return emitOpError() << "must return a threadgroup pointer, got "
                         << getResult().getType();
  auto func = llvm::dyn_cast<mlir::gpu::GPUFuncOp>((*this)->getParentOp());
  if (!func || !func.isKernel())
    return emitOpError("must be directly in a gpu.func kernel's body");
  return mlir::success();
}

namespace {

// simdgroup_load and simdgroup_store move the matrix's element type.
mlir::LogicalResult
verifyMatrixMemory(mlir::Operation *op, mlir::applegpu::PtrType ptr,
                   mlir::applegpu::SimdgroupMatrixType matrix) {
  if (ptr.getPointee() == matrix.getElementType())
    return mlir::success();
  return op->emitOpError() << "pointee " << ptr.getPointee()
                           << " must be the matrix's element type "
                           << matrix.getElementType();
}

} // namespace

mlir::LogicalResult mlir::applegpu::SimdgroupLoadOp::verify() {
  return verifyMatrixMemory(*this, getPtr().getType(), getResult().getType());
}

mlir::LogicalResult mlir::applegpu::SimdgroupStoreOp::verify() {
  return verifyMatrixMemory(*this, getPtr().getType(), getValue().getType());
}

namespace {

// A thread holds 2 elements of the matrix's element type.
mlir::LogicalResult
verifyThreadElements(mlir::Operation *op,
                     mlir::applegpu::SimdgroupMatrixType matrix,
                     mlir::VectorType elements) {
  if (elements.getElementType() == matrix.getElementType())
    return mlir::success();
  return op->emitOpError() << "elements " << elements
                           << " must be of the matrix's element type "
                           << matrix.getElementType();
}

} // namespace

mlir::LogicalResult mlir::applegpu::ThreadElementsOp::verify() {
  return verifyThreadElements(*this, getMatrix().getType(),
                              getResult().getType());
}

mlir::LogicalResult mlir::applegpu::FromThreadElementsOp::verify() {
  return verifyThreadElements(*this, getResult().getType(),
                              getElements().getType());
}
