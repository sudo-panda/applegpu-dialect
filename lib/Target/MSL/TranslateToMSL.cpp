//===- TranslateToMSL.cpp - Metal Shading Language emitter ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"
#include "applegpu/Target/MSL/MSLEmitter.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace {

// Walks gpu.func kernels and prints them as Metal Shading Language.
class MSLEmitter {
public:
  explicit MSLEmitter(raw_ostream &os) : os(os) {}

  LogicalResult emitModule(Operation *top) {
    os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    LogicalResult result = success();
    top->walk([&](gpu::GPUFuncOp func) {
      if (func.isKernel() && failed(emitKernel(func)))
        result = failure();
    });
    return result;
  }

private:
  raw_ostream &os;
  llvm::DenseMap<Value, std::string> names; // MLIR value -> MSL variable name
  unsigned counter = 0;

  // Gives an MLIR value a fresh MSL variable name: v0, v1, v2, ...
  std::string newName(Value v) {
    std::string name = "v" + std::to_string(counter++);
    names[v] = name;
    return name;
  }

  // Maps an MLIR type to the matching MSL type. Signless integers are MSL's
  // unsigned types, whose arithmetic wraps as arith's does; MSL leaves signed
  // overflow undefined.
  FailureOr<std::string> mslType(Type t) {
    if (t.isF32())
      return std::string("float");
    if (t.isF16())
      return std::string("half");
    if (t.isBF16())
      return std::string("bfloat");
    if (t.isSignlessInteger(1))
      return std::string("bool");
    if (t.isSignlessInteger(8))
      return std::string("uchar");
    if (t.isSignlessInteger(16))
      return std::string("ushort");
    if (t.isSignlessInteger(32) || t.isIndex())
      return std::string("uint");
    if (t.isSignlessInteger(64))
      return std::string("ulong");
    return failure();
  }

  // The element type of a kernel argument passed as a device buffer: a
  // device pointer's pointee or a 1-D memref's element type; null otherwise.
  static Type bufferElementType(Type type) {
    if (auto ptr = dyn_cast<applegpu::PtrType>(type))
      if (ptr.getAddressSpace() == applegpu::AddressSpace::Device)
        return ptr.getPointee();
    if (auto memref = dyn_cast<MemRefType>(type))
      if (memref.getRank() == 1)
        return memref.getElementType();
    return Type();
  }

  // Declares the kernel argument `arg` in the [[buffer(i)]] slot of its
  // position i: a buffer as a device pointer, and a scalar as a constant
  // reference, since MSL takes no scalar by value from a buffer slot.
  LogicalResult emitArgument(BlockArgument arg) {
    unsigned i = arg.getArgNumber();
    Type buffer = bufferElementType(arg.getType());
    FailureOr<std::string> type = mslType(buffer ? buffer : arg.getType());
    if (failed(type))
      return emitError(arg.getLoc())
             << "unsupported kernel argument type " << arg.getType();
    std::string name;
    if (buffer) {
      name = "buf" + std::to_string(i);
      os << "    device " << *type << "* " << name;
    } else {
      name = "arg" + std::to_string(i);
      os << "    constant " << *type << "& " << name;
    }
    os << " [[buffer(" << i << ")]],\n";
    names[arg] = name;
    return success();
  }

  LogicalResult emitKernel(gpu::GPUFuncOp func) {
    names.clear();
    counter = 0;

    os << "kernel void " << func.getName() << "(\n";
    for (BlockArgument arg : func.getArguments())
      if (failed(emitArgument(arg)))
        return failure();
    // The thread's position in its threadgroup, for gpu.thread_id, and the
    // threadgroup's in the grid, for gpu.block_id.
    os << "    uint3 tid [[thread_position_in_threadgroup]],\n"
       << "    uint3 bid [[threadgroup_position_in_grid]]) {\n";

    // Body: one MSL line per operation.
    for (Operation &op : func.getBody().front())
      if (failed(emitOp(op)))
        return failure();

    os << "}\n\n";
    return success();
  }

  // Reads one dimension of the kernel's built-in position `builtin`.
  LogicalResult emitId(Value result, StringRef builtin, gpu::Dimension dim) {
    os << "  uint " << newName(result) << " = " << builtin << "."
       << gpu::stringifyDimension(dim) << ";\n";
    return success();
  }

  LogicalResult emitOp(Operation &op) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(&op)
        .Case<gpu::ThreadIdOp>([&](gpu::ThreadIdOp id) {
          return emitId(id.getResult(), "tid", id.getDimension());
        })
        .Case<gpu::BlockIdOp>([&](gpu::BlockIdOp id) {
          return emitId(id.getResult(), "bid", id.getDimension());
        })
        .Case<memref::LoadOp>([&](memref::LoadOp load) -> LogicalResult {
          if (load.getIndices().size() != 1)
            return load.emitError("only 1-D loads are supported");
          FailureOr<std::string> t = mslType(load.getResult().getType());
          if (failed(t))
            return load.emitError("unsupported load type");
          std::string n = newName(load.getResult());
          os << "  " << *t << " " << n << " = " << names[load.getMemRef()]
             << "[" << names[load.getIndices()[0]] << "];\n";
          return success();
        })
        .Case<applegpu::SimdgroupSumOp>(
            [&](applegpu::SimdgroupSumOp sum) -> LogicalResult {
              FailureOr<std::string> t = mslType(sum.getResult().getType());
              if (failed(t))
                return sum.emitError("unsupported simdgroup_sum type");
              std::string n = newName(sum.getResult());
              os << "  " << *t << " " << n << " = simd_sum("
                 << names[sum.getValue()] << ");\n";
              return success();
            })
        .Case<memref::StoreOp>([&](memref::StoreOp store) -> LogicalResult {
          if (store.getIndices().size() != 1)
            return store.emitError("only 1-D stores are supported");
          os << "  " << names[store.getMemRef()] << "["
             << names[store.getIndices()[0]]
             << "] = " << names[store.getValueToStore()] << ";\n";
          return success();
        })
        .Case<gpu::ReturnOp>([&](gpu::ReturnOp) -> LogicalResult {
          os << "  return;\n";
          return success();
        })
        .Default([&](Operation *other) -> LogicalResult {
          return other->emitError(
              "MSL emitter does not support this operation yet");
        });
  }
};

} // namespace

LogicalResult mlir::applegpu::translateToMSL(Operation *op, raw_ostream &os) {
  return MSLEmitter(os).emitModule(op);
}
