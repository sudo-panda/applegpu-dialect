//===- TranslateToMSL.cpp - Metal Shading Language emitter ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prints the gpu.func kernels of a module as Metal Shading Language. The input
// is per-thread IR: the applegpu dialect with upstream's gpu, arith, math, scf,
// vector and 1-D memref. Every decision is already made in the IR, so the
// emitter only prints; what it cannot print exactly fails with emitError,
// never a guess (test/Target/MSL/invalid.mlir). It also prints the kernels'
// metadata as JSON, in the format that MSLEmitter.h gives.
//
// Conventions, each explained where it is printed:
// - A kernel's arguments take the [[buffer(i)]] slots in order, and every
//   kernel declares its thread's position in the threadgroup (tid) and the
//   threadgroup's in the grid (bid).
// - Signless integers are MSL's unsigned types, whose arithmetic wraps as
//   arith's does; operations that read an integer as signed reinterpret it
//   with as_type. index is 32 bits wide.
// - Each result is a new variable (v0, v1, ...). The results of scf.if and the
//   loop-carried values of scf.for and scf.while are declared before the
//   statement and assigned by its scf.yield, and the values scf.while's
//   scf.condition forwards by that scf.condition.
// - Where arith defines a result that MSL leaves undefined, the op prints
//   with a guard (arith.remsi by -1). What arith defines is in each op's
//   getSpeculatability and folder too, not only in its description.
//
// emitOp lists every op it prints; test/Target/MSL/ has a test for each kind.
//
//===----------------------------------------------------------------------===//

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"
#include "applegpu/Hardware.h"
#include "applegpu/Target/MSL/MSLEmitter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/IndentedOstream.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace {

using applegpu::maxBufferSlots;
using applegpu::simdgroupWidth;

// The alignment of each applegpu.threadgroup_alloc array, in bytes, as the op
// promises.
constexpr uint64_t threadgroupAlignment = 32;

// A kernel argument as MSL receives it: in the [[buffer(slot)]] slot, either
// as a device buffer of `type` values or as one `type` scalar.
struct KernelArgument {
  BlockArgument value;
  unsigned slot;
  bool isBuffer;
  Type type;
};

// Walks gpu.func kernels and prints them as Metal Shading Language.
class MSLEmitter {
public:
  explicit MSLEmitter(raw_ostream &out) : os(out) {}

  LogicalResult emitModule(Operation *top) {
    os << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    LogicalResult result = success();
    top->walk([&](gpu::GPUFuncOp func) {
      if (func.isKernel() && failed(emitKernel(func)))
        result = failure();
    });
    return result;
  }

  // Prints the metadata of the kernels in `top` to `out`, in the JSON format
  // that translateToMSLMetadata in MSLEmitter.h gives. It finds every
  // kernel's arguments first, so a failure prints nothing.
  //
  // It writes to `out`, not to the emitter's indenting stream, because that
  // stream drops a write that holds only spaces, such as a JSON indent.
  static LogicalResult emitMetadata(Operation *top, raw_ostream &out) {
    SmallVector<std::pair<gpu::GPUFuncOp, SmallVector<KernelArgument>>> kernels;
    LogicalResult result = success();
    top->walk([&](gpu::GPUFuncOp func) {
      if (!func.isKernel())
        return;
      FailureOr<SmallVector<KernelArgument>> arguments = kernelArguments(func);
      if (failed(arguments))
        result = failure();
      else
        kernels.emplace_back(func, std::move(*arguments));
    });
    if (failed(result))
      return failure();

    llvm::json::OStream json(out, /* IndentSize= */ 2);
    json.object([&] {
      json.attributeArray("kernels", [&] {
        for (auto &kernel : kernels)
          json.object(
              [&] { emitKernelMetadata(json, kernel.first, kernel.second); });
      });
    });
    out << "\n";
    return success();
  }

private:
  // Indents each line by the nesting of the statement it prints.
  raw_indented_ostream os;
  llvm::DenseMap<Value, std::string> names; // MLIR value -> MSL variable name
  unsigned counter = 0;

  // A fresh MSL variable name: v0, v1, v2, ...
  std::string freshName() { return "v" + std::to_string(counter++); }

  // Gives an MLIR value a fresh MSL variable name.
  std::string newName(Value v) {
    std::string name = freshName();
    names[v] = name;
    return name;
  }

  // Maps an MLIR type to the matching MSL type. Signless integers are MSL's
  // unsigned types, whose arithmetic wraps as arith's does; MSL leaves signed
  // overflow undefined. A pointer is a pointer in its address space, a 1-D
  // vector of 2 to 4 scalars MSL's vector type, such as float4, and a
  // SIMD-group matrix MSL's simdgroup_matrix, whose template takes the
  // columns before the rows.
  static FailureOr<std::string> mslType(Type t) {
    if (auto matrix = dyn_cast<applegpu::SimdgroupMatrixType>(t)) {
      FailureOr<std::string> element = mslType(matrix.getElementType());
      if (failed(element))
        return failure();
      return "simdgroup_matrix<" + *element + ", " +
             std::to_string(matrix.getCols()) + ", " +
             std::to_string(matrix.getRows()) + ">";
    }
    if (auto vec = dyn_cast<VectorType>(t)) {
      int64_t size = vec.getRank() == 1 ? vec.getDimSize(0) : 0;
      if (vec.isScalable() || size < 2 || size > 4)
        return failure();
      FailureOr<std::string> element = mslType(vec.getElementType());
      if (failed(element))
        return failure();
      return *element + std::to_string(size);
    }
    if (auto ptr = dyn_cast<applegpu::PtrType>(t)) {
      FailureOr<std::string> pointee = mslType(ptr.getPointee());
      if (failed(pointee))
        return failure();
      return applegpu::stringifyAddressSpace(ptr.getAddressSpace()).str() +
             " " + *pointee + "*";
    }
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

  // Finds how MSL receives each argument of the kernel `func`. The argument
  // at position i takes the [[buffer(i)]] slot. A device pointer or a 1-D
  // memref is a buffer of its element type, and an integer, index or float is
  // a scalar. emitKernel and emitMetadata both call this, so the MSL
  // signature and the metadata give the same slots.
  //
  // Fails on a kernel with more arguments than maxBufferSlots, since Metal
  // has no slot for the rest. Also fails on other argument types, and on
  // types that MSL lacks, such as f64.
  static FailureOr<SmallVector<KernelArgument>>
  kernelArguments(gpu::GPUFuncOp func) {
    unsigned slots = func.getNumArguments();
    if (slots > maxBufferSlots)
      return func.emitError()
             << "kernel needs " << slots
             << " buffer slots, one for each argument, but Metal has only "
             << maxBufferSlots;
    SmallVector<KernelArgument> arguments;
    for (BlockArgument arg : func.getArguments()) {
      Type type = bufferElementType(arg.getType());
      bool isBuffer = static_cast<bool>(type);
      if (!isBuffer && arg.getType().isIntOrIndexOrFloat())
        type = arg.getType();
      if (!type || failed(mslType(type)))
        return emitError(arg.getLoc())
               << "unsupported kernel argument type " << arg.getType();
      arguments.push_back({arg, arg.getArgNumber(), isBuffer, type});
    }
    return arguments;
  }

  // Prints the fields of one kernel's metadata into the open JSON object,
  // with the values that translateToMSLMetadata in MSLEmitter.h describes.
  static void emitKernelMetadata(llvm::json::OStream &json, gpu::GPUFuncOp func,
                                 ArrayRef<KernelArgument> arguments) {
    json.attribute("name", func.getName());
    if (std::optional<ArrayRef<int32_t>> size = func.getKnownBlockSize())
      json.attributeArray("threads_per_threadgroup", [&] {
        for (int32_t threads : *size)
          json.value(threads);
      });
    else
      json.attribute("threads_per_threadgroup", nullptr);
    uint64_t bytes = 0;
    for (auto alloc : func.getBody().getOps<applegpu::ThreadgroupAllocOp>()) {
      Type pointee = alloc.getResult().getType().getPointee();
      bytes +=
          llvm::alignTo(alloc.getCount() * pointee.getIntOrFloatBitWidth() / 8,
                        threadgroupAlignment);
    }
    json.attribute("threadgroup_memory_bytes", bytes);
    json.attributeArray("arguments", [&] {
      for (const KernelArgument &arg : arguments)
        json.object([&] {
          json.attribute("slot", arg.slot);
          if (auto name = dyn_cast<NameLoc>(arg.value.getLoc()))
            json.attribute("name", name.getName().strref());
          else
            json.attribute("name", nullptr);
          json.attribute("kind", arg.isBuffer ? "buffer" : "scalar");
          Type type = arg.type.isIndex()
                          ? IntegerType::get(arg.type.getContext(), 32)
                          : arg.type;
          std::string typeName;
          llvm::raw_string_ostream(typeName) << type;
          json.attribute("type", typeName);
        });
    });
  }

  // Declares the kernel argument `arg` in its [[buffer(i)]] slot: a buffer as
  // a device pointer, and a scalar as a constant reference, since MSL takes
  // no scalar by value from a buffer slot. The MSL name, buf2 or arg2, gives
  // the argument's position.
  void emitArgument(const KernelArgument &arg) {
    std::string type = *mslType(arg.type);
    std::string position = std::to_string(arg.value.getArgNumber());
    std::string name;
    if (arg.isBuffer) {
      name = "buf" + position;
      os << "    device " << type << "* " << name;
    } else {
      name = "arg" + position;
      os << "    constant " << type << "& " << name;
    }
    os << " [[buffer(" << arg.slot << ")]],\n";
    names[arg.value] = name;
  }

  LogicalResult emitKernel(gpu::GPUFuncOp func) {
    names.clear();
    counter = 0;

    FailureOr<SmallVector<KernelArgument>> arguments = kernelArguments(func);
    if (failed(arguments))
      return failure();
    os << "kernel void " << func.getName() << "(\n";
    for (const KernelArgument &arg : *arguments)
      emitArgument(arg);
    // The built-in inputs: tid for gpu.thread_id, bid for gpu.block_id and
    // grid for gpu.grid_dim. Only a kernel that reads gpu.grid_dim declares
    // grid, so other kernels keep their signature.
    bool readsGridDim =
        func.walk([](gpu::GridDimOp) { return WalkResult::interrupt(); })
            .wasInterrupted();
    os << "    uint3 tid [[thread_position_in_threadgroup]],\n"
       << "    uint3 bid [[threadgroup_position_in_grid]]";
    if (readsGridDim)
      os << ",\n    uint3 grid [[threadgroups_per_grid]]";
    os << ") {\n";

    // Body: one MSL line per operation.
    os.indent();
    for (Operation &op : func.getBody().front())
      if (failed(emitOp(op)))
        return failure();
    os.unindent();

    os << "}\n\n";
    return success();
  }

  // Reads one dimension of the kernel's built-in input `builtin`.
  LogicalResult emitId(Value result, StringRef builtin, gpu::Dimension dim) {
    os << "uint " << newName(result) << " = " << builtin << "."
       << gpu::stringifyDimension(dim) << ";\n";
    return success();
  }

  // Starts the declaration of `op`'s result: "<type> <name> = ".
  LogicalResult emitDeclaration(Operation *op) {
    Value result = op->getResult(0);
    FailureOr<std::string> type = mslType(result.getType());
    if (failed(type))
      return op->emitError() << "unsupported result type " << result.getType();
    os << *type << " " << newName(result) << " = ";
    return success();
  }

  // Whether integer arithmetic on `t` is MSL's on the same type: i32 and
  // index (uint) and i64 (ulong). MSL promotes narrower integers to int,
  // whose overflow is undefined.
  static bool isArithmeticInteger(Type t) {
    return t.isSignlessInteger(32) || t.isSignlessInteger(64) || t.isIndex();
  }

  // MSL's signed type with the bits of `t`, an integer of 8 to 64 bits or
  // index, for operations that read an integer as signed.
  static StringRef signedType(Type t) {
    switch (bitWidth(t)) {
    case 8:
      return "char";
    case 16:
      return "short";
    case 64:
      return "long";
    default:
      return "int";
    }
  }

  // The bits of an integer type in MSL, where index is 32 bits wide.
  static unsigned bitWidth(Type t) {
    return t.isIndex() ? 32 : t.getIntOrFloatBitWidth();
  }

  // Returns the MSL literal for an integer constant of type `type`: true or
  // false for i1, and an unsigned literal otherwise, 7u (7ul for 64 bits).
  // index is 32 bits wide in MSL, so an index constant must fit in 32 bits.
  FailureOr<std::string> integerLiteral(Operation *op, Type type,
                                        const APInt &value) {
    if (type.isSignlessInteger(1))
      return std::string(value.isZero() ? "false" : "true");
    unsigned width = bitWidth(type);
    if (!value.isSignedIntN(width) && !value.isIntN(width))
      return op->emitError("index constant does not fit in 32 bits");
    return std::to_string(value.zextOrTrunc(width).getZExtValue()) +
           (width == 64 ? "ul" : "u");
  }

  // Prints an integer op as `lhs symbol rhs`. divsi and remsi read both
  // operands as signed, through as_type<int> (or long), and shrsi its left
  // one; the result goes back into an unsigned variable with the same bits.
  //
  // MSL's / and % on int round toward zero and leave division by zero
  // undefined, as divsi and remsi do. For the most negative value by -1, /
  // and divsi are both undefined, but % is undefined where remsi gives 0, so
  // remsi prints as `b == -1 ? 0 : a % b`.
  //
  // Only i32, i64 and index print, and i1 for and, or and xor, since MSL
  // computes narrower integers as int, whose overflow is undefined.
  LogicalResult emitIntegerOp(Operation *op, StringRef symbol) {
    Type type = op->getResult(0).getType();
    bool isBitwise = isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op);
    if (!isArithmeticInteger(type) && !(isBitwise && type.isSignlessInteger(1)))
      return op->emitError() << "unsupported integer type " << type;
    if (failed(emitDeclaration(op)))
      return failure();
    std::string lhs = names[op->getOperand(0)];
    std::string rhs = names[op->getOperand(1)];
    auto asSigned = [&](const std::string &name) {
      return "as_type<" + signedType(type).str() + ">(" + name + ")";
    };
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::ShRSIOp>(op))
      lhs = asSigned(lhs);
    if (isa<arith::DivSIOp, arith::RemSIOp>(op))
      rhs = asSigned(rhs);
    if (isa<arith::RemSIOp>(op))
      os << rhs << " == -1 ? 0 : ";
    os << lhs << " " << symbol << " " << rhs << ";\n";
    return success();
  }

  // The shortest decimal that reads back as `value` in its own type, with a
  // decimal point or exponent so that it is a floating-point literal.
  static std::string shortestDecimal(const APFloat &value) {
    SmallString<32> digits;
    for (unsigned precision = 1;; ++precision) {
      digits.clear();
      value.toString(digits, precision);
      if (APFloat(value.getSemantics(), digits).bitwiseIsEqual(value))
        break;
    }
    if (StringRef(digits).find_first_of(".eE") == StringRef::npos)
      digits += ".0";
    return std::string(digits);
  }

  // Returns the MSL literal for a float constant of type `type`. A finite
  // float or half is the shortest decimal with suffix f or h, such as 0.1f,
  // which the compiler reads in that type. bfloat has no literal, so its
  // exact value is converted from a float: bfloat(0.100097656f). An infinity
  // or NaN has no decimal, so it keeps its bits through as_type:
  // as_type<float>(0x7F800000u).
  FailureOr<std::string> floatLiteral(Operation *op, Type type, APFloat value) {
    FailureOr<std::string> mslName = mslType(type);
    if (failed(mslName))
      return op->emitError() << "unsupported constant type " << type;
    if (!value.isFinite()) {
      APInt bits = value.bitcastToAPInt();
      std::string hex = "0x" + llvm::utohexstr(bits.getZExtValue(),
                                               /* LowerCase= */ false);
      return "as_type<" + *mslName + ">(" +
             (bits.getBitWidth() == 32 ? hex + "u" : "ushort(" + hex + ")") +
             ")";
    }
    if (type.isF32())
      return shortestDecimal(value) + "f";
    if (type.isF16())
      return shortestDecimal(value) + "h";
    bool losesInfo;
    value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                  &losesInfo);
    return *mslName + "(" + shortestDecimal(value) + "f)";
  }

  // Prints an arith.constant. A scalar prints as its literal, such as 1.5f.
  // A vector prints as MSL's constructor for its type, with one literal per
  // element: float4(1.0f, 2.0f, 3.0f, 4.0f). When all elements are equal,
  // the constructor gets one literal, float4(1.5f), and MSL copies that
  // literal into every element.
  LogicalResult emitConstant(arith::ConstantOp op) {
    Type type = op.getType();
    Type elementType = getElementTypeOrSelf(type);
    auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
    SmallVector<Attribute> elements;
    if (!isa<VectorType>(type))
      elements.push_back(op.getValue());
    else if (dense && dense.isSplat())
      elements.push_back(dense.getSplatValue<Attribute>());
    else if (dense)
      llvm::append_range(elements, dense.getValues<Attribute>());
    else
      return op.emitError() << "unsupported constant " << op.getValue();
    SmallVector<std::string> literals;
    for (Attribute element : elements) {
      FailureOr<std::string> literal = failure();
      if (auto attr = dyn_cast<IntegerAttr>(element))
        literal = integerLiteral(op, elementType, attr.getValue());
      else if (auto attr = dyn_cast<FloatAttr>(element))
        literal = floatLiteral(op, elementType, attr.getValue());
      else
        return op.emitError() << "unsupported constant " << op.getValue();
      if (failed(literal))
        return failure();
      literals.push_back(*literal);
    }
    if (failed(emitDeclaration(op)))
      return failure();
    if (isa<VectorType>(type))
      os << *mslType(type) << "(" << llvm::join(literals, ", ") << ");\n";
    else
      os << literals.front() << ";\n";
    return success();
  }

  // A float op as the MSL operator `symbol`, on f32, f16 or bf16: binary
  // with two operands, negation with one. Fast-math flags are left to the
  // MSL compiler's options.
  LogicalResult emitFloatOp(Operation *op, StringRef symbol) {
    Type type = op->getResult(0).getType();
    if (!isa<FloatType>(type))
      return op->emitError() << "unsupported float type " << type;
    if (failed(emitDeclaration(op)))
      return failure();
    if (op->getNumOperands() == 1)
      os << symbol << names[op->getOperand(0)] << ";\n";
    else
      os << names[op->getOperand(0)] << " " << symbol << " "
         << names[op->getOperand(1)] << ";\n";
    return success();
  }

  // Declares `op`'s result as the MSL function `function` called on the op's
  // operands, in order.
  LogicalResult emitCall(Operation *op, StringRef function) {
    if (failed(emitDeclaration(op)))
      return failure();
    os << function << "(";
    llvm::interleaveComma(op->getOperands(), os,
                          [&](Value v) { os << names[v]; });
    os << ");\n";
    return success();
  }

  // A math op as the MSL function of the same name, on f32 or f16: MSL has
  // no bfloat math functions, nor erf, erfc, expm1, log1p or cbrt, whose math
  // ops fail. Three names differ: math.absf is fabs,
  // math.powf is pow, and math.roundeven is rint (MSL's round, like
  // math.round, rounds halfway cases away from zero). Fast-math flags are
  // left to the MSL compiler's options.
  LogicalResult emitMathFunction(Operation *op) {
    Type type = op->getResult(0).getType();
    if (!type.isF32() && !type.isF16())
      return op->emitError() << "unsupported float type " << type;
    StringRef name = op->getName().stripDialect();
    return emitCall(op, llvm::StringSwitch<StringRef>(name)
                            .Case("absf", "fabs")
                            .Case("powf", "pow")
                            .Case("roundeven", "rint")
                            .Default(name));
  }

  // arith.maxnumf and arith.minnumf as MSL's fmax and fmin, on f32 or f16
  // (MSL has no bfloat fmax or fmin). They skip a NaN operand: MSL promises
  // it outside fast math, and Apple GPUs compute them with a compare-select
  // in which NaN loses, so fast math gives the same. Of +0.0 and -0.0 they
  // give either, as maxnumf and minnumf allow. maximumf and minimumf have no
  // MSL function. Fast-math flags are left to the MSL compiler's options.
  LogicalResult emitFloatMinMax(Operation *op) {
    Type type = op->getResult(0).getType();
    if (!type.isF32() && !type.isF16())
      return op->emitError() << "unsupported float type " << type;
    return emitCall(op, isa<arith::MaxNumFOp>(op) ? "fmax" : "fmin");
  }

  // arith.maxui, arith.minui, arith.maxsi and arith.minsi as MSL's max and
  // min, on isArithmeticInteger types. maxsi and minsi read both operands as
  // signed with as_type, and the result is converted back to unsigned.
  LogicalResult emitIntegerMinMax(Operation *op) {
    Type type = op->getResult(0).getType();
    if (!isArithmeticInteger(type))
      return op->emitError() << "unsupported integer type " << type;
    StringRef function =
        isa<arith::MaxUIOp, arith::MaxSIOp>(op) ? "max" : "min";
    if (!isa<arith::MaxSIOp, arith::MinSIOp>(op))
      return emitCall(op, function);
    if (failed(emitDeclaration(op)))
      return failure();
    auto operand = [&](Value v) {
      return "as_type<" + signedType(type).str() + ">(" + names[v] + ")";
    };
    os << function << "(" << operand(op->getOperand(0)) << ", "
       << operand(op->getOperand(1)) << ");\n";
    return success();
  }

  // Prints arith.cmpi as an MSL comparison, on integers of 8 to 64 bits,
  // index or, for eq and ne, i1. The signed predicates read both operands as
  // signed: `as_type<char>(a) < as_type<char>(b)` for i8. MSL compares uchar
  // and ushort as int, which keeps their values, so i8 and i16 compare
  // exactly.
  LogicalResult emitCmpI(arith::CmpIOp op) {
    using P = arith::CmpIPredicate;
    P predicate = op.getPredicate();
    Type type = op.getLhs().getType();
    bool isEquality = predicate == P::eq || predicate == P::ne;
    bool isNarrow = type.isSignlessInteger(8) || type.isSignlessInteger(16);
    if (!isArithmeticInteger(type) && !isNarrow &&
        !(isEquality && type.isSignlessInteger(1)))
      return op.emitError() << "unsupported integer type " << type;
    StringRef symbol;
    switch (predicate) {
    case P::eq:
      symbol = "==";
      break;
    case P::ne:
      symbol = "!=";
      break;
    case P::slt:
    case P::ult:
      symbol = "<";
      break;
    case P::sle:
    case P::ule:
      symbol = "<=";
      break;
    case P::sgt:
    case P::ugt:
      symbol = ">";
      break;
    case P::sge:
    case P::uge:
      symbol = ">=";
      break;
    }
    bool isSigned = predicate == P::slt || predicate == P::sle ||
                    predicate == P::sgt || predicate == P::sge;
    auto operand = [&](Value v) {
      if (!isSigned)
        return names[v];
      return "as_type<" + signedType(type).str() + ">(" + names[v] + ")";
    };
    if (failed(emitDeclaration(op)))
      return failure();
    os << operand(op.getLhs()) << " " << symbol << " " << operand(op.getRhs())
       << ";\n";
    return success();
  }

  // arith.cmpf as an MSL comparison. MSL's comparisons are false when an
  // operand is NaN, as arith's ordered predicates are; each unordered one is
  // the negation of the opposite ordered one, and one, ord, uno and ueq use
  // MSL's isordered and isunordered.
  LogicalResult emitCmpF(arith::CmpFOp op) {
    using P = arith::CmpFPredicate;
    Type type = op.getLhs().getType();
    if (!isa<FloatType>(type))
      return op.emitError() << "unsupported float type " << type;
    std::string a = names[op.getLhs()];
    std::string b = names[op.getRhs()];
    std::string expression;
    switch (op.getPredicate()) {
    case P::AlwaysFalse:
      expression = "false";
      break;
    case P::OEQ:
      expression = a + " == " + b;
      break;
    case P::OGT:
      expression = a + " > " + b;
      break;
    case P::OGE:
      expression = a + " >= " + b;
      break;
    case P::OLT:
      expression = a + " < " + b;
      break;
    case P::OLE:
      expression = a + " <= " + b;
      break;
    case P::ONE:
      expression = "isordered(" + a + ", " + b + ") && " + a + " != " + b;
      break;
    case P::ORD:
      expression = "isordered(" + a + ", " + b + ")";
      break;
    case P::UEQ:
      expression = "isunordered(" + a + ", " + b + ") || " + a + " == " + b;
      break;
    case P::UGT:
      expression = "!(" + a + " <= " + b + ")";
      break;
    case P::UGE:
      expression = "!(" + a + " < " + b + ")";
      break;
    case P::ULT:
      expression = "!(" + a + " >= " + b + ")";
      break;
    case P::ULE:
      expression = "!(" + a + " > " + b + ")";
      break;
    case P::UNE:
      expression = a + " != " + b;
      break;
    case P::UNO:
      expression = "isunordered(" + a + ", " + b + ")";
      break;
    case P::AlwaysTrue:
      expression = "true";
      break;
    }
    if (failed(emitDeclaration(op)))
      return failure();
    os << expression << ";\n";
    return success();
  }

  // scf.if as an MSL if. Its results are declared before it, and the
  // scf.yield at the end of each branch assigns them.
  LogicalResult emitIf(scf::IfOp op) {
    for (Value result : op.getResults()) {
      FailureOr<std::string> type = mslType(result.getType());
      if (failed(type))
        return op.emitError() << "unsupported result type " << result.getType();
      os << *type << " " << newName(result) << ";\n";
    }
    os << "if (" << names[op.getCondition()] << ") {\n";
    if (failed(emitBody(op.getThenRegion(), op.getResults())))
      return failure();
    if (!op.getElseRegion().empty()) {
      os << "} else {\n";
      if (failed(emitBody(op.getElseRegion(), op.getResults())))
        return failure();
    }
    os << "}\n";
    return success();
  }

  // scf.for as an MSL for. Each loop-carried value is one variable: declared
  // before the loop with its initial value, assigned the scf.yield's value at
  // the end of each iteration, and read after the loop as the loop's result.
  // The induction variable has the bounds' type, i32, i64 or index, and the
  // bounds are compared as signed unless the loop has unsignedCmp.
  LogicalResult emitFor(scf::ForOp op) {
    Type type = op.getInductionVar().getType();
    if (!isArithmeticInteger(type))
      return op.emitError() << "unsupported induction variable type " << type;
    for (auto [init, iterArg, result] :
         llvm::zip(op.getInitArgs(), op.getRegionIterArgs(), op.getResults())) {
      FailureOr<std::string> mslName = mslType(iterArg.getType());
      if (failed(mslName))
        return op.emitError()
               << "unsupported loop-carried type " << iterArg.getType();
      std::string name = newName(iterArg);
      os << *mslName << " " << name << " = " << names[init] << ";\n";
      // The name, not a reference into `names`, which the insert below can
      // reallocate.
      names[result] = name;
    }
    std::string iv = newName(op.getInductionVar());
    auto bound = [&](const std::string &name) {
      if (op.getUnsignedCmp())
        return name;
      return "as_type<" + signedType(type).str() + ">(" + name + ")";
    };
    os << "for (" << *mslType(type) << " " << iv << " = "
       << names[op.getLowerBound()] << "; " << bound(iv) << " < "
       << bound(names[op.getUpperBound()]) << "; " << iv
       << " += " << names[op.getStep()] << ") {\n";
    if (failed(emitBody(op.getRegion(), op.getRegionIterArgs())))
      return failure();
    os << "}\n";
    return success();
  }

  // scf.while as an MSL while (true) whose iteration is the before region,
  // a break when scf.condition's condition is false, and the after region.
  // MSL's while and do-while test only an expression, which cannot hold the
  // before region's operations; this form prints each region once and
  // covers both a test before the first iteration and a do-while (an after
  // region that only yields its arguments).
  // - Each before-region argument is one variable, declared before the loop
  //   with its initial value and assigned the after region's scf.yield
  //   values at the end of each iteration.
  // - Each value scf.condition forwards is one variable, declared before the
  //   loop and assigned before the break: the after region's argument in the
  //   iteration, and the loop's result after it.
  // - A before-region argument that scf.condition forwards at one position
  //   only is read from its own variable instead: the scf.yield assigns that
  //   variable after the after region's last read of it, and nothing assigns
  //   it after the loop. At several positions, each gets its own variable,
  //   so that the targets of scf.condition's assignments stay distinct.
  LogicalResult emitWhile(scf::WhileOp op) {
    Block *before = op.getBeforeBody();
    for (auto [init, arg] : llvm::zip(op.getInits(), before->getArguments())) {
      FailureOr<std::string> type = mslType(arg.getType());
      if (failed(type))
        return op.emitError()
               << "unsupported loop-carried type " << arg.getType();
      os << *type << " " << newName(arg) << " = " << names[init] << ";\n";
    }
    OperandRange forwarded = op.getConditionOp().getArgs();
    for (auto [value, arg, result] :
         llvm::zip(forwarded, op.getAfterArguments(), op.getResults())) {
      // A copy, not a reference into `names`, which the inserts below can
      // reallocate.
      std::string name;
      auto beforeArg = dyn_cast<BlockArgument>(value);
      if (beforeArg && beforeArg.getOwner() == before &&
          llvm::count(forwarded, value) == 1) {
        name = names[value];
      } else {
        FailureOr<std::string> type = mslType(arg.getType());
        if (failed(type))
          return op.emitError() << "unsupported result type " << arg.getType();
        name = freshName();
        os << *type << " " << name << ";\n";
      }
      names[arg] = name;
      names[result] = name;
    }
    os << "while (true) {\n";
    if (failed(emitBody(op.getBefore(), op.getAfterArguments())) ||
        failed(emitBody(op.getAfter(), before->getArguments())))
      return failure();
    os << "}\n";
    return success();
  }

  // The operations of a region's block, one level deeper, then the
  // assignment of the values its terminator passes on to the variables
  // `targets`: an scf.if's results, an scf.for's loop-carried values, or an
  // scf.while's forwarded values (scf.condition, which then breaks out of
  // the loop when its condition is false) or loop-carried values
  // (scf.yield). Values are compared by variable name, since scf.while
  // reads some forwarded values from the before region's arguments'
  // variables. A value already in its target's variable is not assigned. A
  // value in the variable of a target earlier in the list, as when a loop's
  // yield swaps two loop-carried values, is copied before any assignment.
  LogicalResult emitBody(Region &region, ValueRange targets) {
    os.indent();
    Block &block = region.front();
    for (Operation &op : block.without_terminator())
      if (failed(emitOp(op)))
        return failure();
    Operation *terminator = block.getTerminator();
    auto condition = dyn_cast<scf::ConditionOp>(terminator);
    ValueRange passed =
        condition ? condition.getArgs() : terminator->getOperands();
    SmallVector<std::string> values;
    for (auto [i, value] : llvm::enumerate(passed)) {
      values.push_back(names[value]);
      if (llvm::none_of(targets.take_front(i), [&](Value target) {
            return names[target] == values.back();
          }))
        continue;
      values.back() = freshName();
      os << *mslType(value.getType()) << " " << values.back() << " = "
         << names[value] << ";\n";
    }
    for (auto [target, value, name] : llvm::zip(targets, passed, values))
      if (names[value] != names[target])
        os << names[target] << " = " << name << ";\n";
    if (condition)
      os << "if (!" << names[condition.getCondition()] << ") break;\n";
    os.unindent();
    return success();
  }

  // What a load or store of `type` through `ptr` accesses: *ptr, or for a
  // vector, ptr cast to a pointer to the vector type, as in
  // *(device float4*)ptr. The op's verifier has checked the type.
  std::string access(Value ptr, Type type) {
    if (!isa<VectorType>(type))
      return "*" + names[ptr];
    auto space = cast<applegpu::PtrType>(ptr.getType()).getAddressSpace();
    return "*(" + applegpu::stringifyAddressSpace(space).str() + " " +
           *mslType(type) + "*)" + names[ptr];
  }

  // gpu.barrier as MSL's threadgroup_barrier, which waits for every thread of
  // the threadgroup and orders the memory accesses its mem_flags name:
  // mem_device for #gpu.address_space<global>, mem_threadgroup for
  // #gpu.address_space<workgroup>, and mem_none for an empty memfence list.
  // Without memfence, gpu.barrier orders all memory, which for the kernels
  // printed here is device and threadgroup memory: they access no textures,
  // so mem_texture is left out. MSL has no flag for private or constant
  // memory. Only the workgroup scope without a named barrier is printed.
  LogicalResult emitBarrier(gpu::BarrierOp op) {
    if (op.getNamedBarrier())
      return op.emitError("unsupported named barrier");
    if (op.getScope() != gpu::BarrierScope::Workgroup)
      return op.emitError() << "unsupported barrier scope '"
                            << gpu::stringifyBarrierScope(op.getScope()) << "'";
    bool device = true, threadgroup = true;
    if (std::optional<ArrayAttr> spaces = op.getAddressSpaces()) {
      device = threadgroup = false;
      for (auto space : spaces->getAsRange<gpu::AddressSpaceAttr>()) {
        if (space.getValue() == gpu::AddressSpace::Global)
          device = true;
        else if (space.getValue() == gpu::AddressSpace::Workgroup)
          threadgroup = true;
        else
          return op.emitError() << "unsupported memory fence on " << space;
      }
    }
    SmallVector<StringRef, 2> flags;
    if (device)
      flags.push_back("mem_flags::mem_device");
    if (threadgroup)
      flags.push_back("mem_flags::mem_threadgroup");
    if (flags.empty())
      flags.push_back("mem_flags::mem_none");
    os << "threadgroup_barrier(" << llvm::join(flags, " | ") << ");\n";
    return success();
  }

  // Prints an applegpu.atomic_rmw as MSL's atomic function for its kind, on
  // the pointer cast to the atomic type of its pointee, with
  // memory_order_relaxed, the only order those functions take:
  // `uint v2 = atomic_fetch_add_explicit((device atomic_uint*)v0, v1,
  // memory_order_relaxed);`. An unused result gets no variable.
  // - i32 in device or threadgroup memory: atomic_uint, or atomic_int for
  //   max and min, whose value and result pass through as_type<int> and
  //   as_type<uint>. exch is atomic_exchange_explicit, the other kinds
  //   atomic_fetch_<kind>_explicit, with umax and umin as max and min.
  // - f32: add and exch on atomic_float, in device memory only. MSL has a
  //   threadgroup atomic_float only from Metal 4.1, which
  //   torch.mps.compile_shader does not compile.
  // - i64: umax and umin as atomic_max_explicit and atomic_min_explicit on
  //   atomic_ulong, in device memory. They return nothing, so the result
  //   must be unused. MSL has no other 64-bit atomics.
  LogicalResult emitAtomicRMW(applegpu::AtomicRMWOp op) {
    using Kind = applegpu::AtomicRMWKind;
    applegpu::PtrType ptrType = op.getPtr().getType();
    Type pointee = ptrType.getPointee();
    Kind kind = op.getKind();
    bool isDevice = ptrType.getAddressSpace() == applegpu::AddressSpace::Device;
    bool isSigned = kind == Kind::Max || kind == Kind::Min;
    bool isUnsignedMinMax = kind == Kind::UMax || kind == Kind::UMin;
    StringRef atomicType;
    if (pointee.isInteger(32))
      atomicType = isSigned ? "atomic_int" : "atomic_uint";
    else if (pointee.isF32() && isDevice)
      atomicType = "atomic_float";
    else if (pointee.isInteger(64) && isDevice && isUnsignedMinMax)
      atomicType = "atomic_ulong";
    else
      return op.emitError()
             << "MSL has no atomic '" << applegpu::stringifyAtomicRMWKind(kind)
             << "' through " << ptrType;
    bool returnsValue = !pointee.isInteger(64);
    if (!returnsValue && !op.getResult().use_empty())
      return op.emitError("MSL's 64-bit atomics return nothing, but the "
                          "result is used");

    std::string key;
    if (kind == Kind::Exch)
      key = "exchange";
    else if (isSigned || isUnsignedMinMax)
      key = kind == Kind::Max || kind == Kind::UMax ? "max" : "min";
    else
      key = applegpu::stringifyAtomicRMWKind(kind).str();
    std::string function =
        kind == Kind::Exch
            ? "atomic_exchange_explicit"
            : (returnsValue ? "atomic_fetch_" : "atomic_") + key + "_explicit";
    std::string value = names[op.getValue()];
    if (isSigned)
      value = "as_type<int>(" + value + ")";
    std::string call =
        function + "((" +
        applegpu::stringifyAddressSpace(ptrType.getAddressSpace()).str() + " " +
        atomicType.str() + "*)" + names[op.getPtr()] + ", " + value +
        ", memory_order_relaxed)";
    if (op.getResult().use_empty()) {
      os << call << ";\n";
      return success();
    }
    if (failed(emitDeclaration(op)))
      return failure();
    os << (isSigned ? "as_type<uint>(" + call + ")" : call) << ";\n";
    return success();
  }

  // Prints an applegpu.fence as MSL's sequentially consistent fence on
  // device memory, for the threads of its scope:
  // `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
  // thread_scope_device);`.
  LogicalResult emitFence(applegpu::FenceOp op) {
    os << "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, "
          "thread_scope_"
       << applegpu::stringifyThreadScope(op.getScope()) << ");\n";
    return success();
  }

  // Whether MSL's SIMD-group shuffles and reductions take `t`, as a value or
  // as a vector's element: float, half and integers of at most 32 bits, but
  // no bool, bfloat or long.
  static bool isSimdgroupElement(Type t) {
    return t.isF32() || t.isF16() || t.isSignlessInteger(8) ||
           t.isSignlessInteger(16) || t.isSignlessInteger(32);
  }

  // gpu.shuffle as MSL's shuffle across the SIMD-group: xor is
  // simd_shuffle_xor, down simd_shuffle_down, up simd_shuffle_up and idx
  // simd_shuffle, each given the offset's variable as its ushort mask, delta
  // or lane.
  // - The width must be the SIMD-group's, as a constant, and the offset a
  //   constant below it: MSL needs the mask or delta to be the same in every
  //   lane and simd_shuffle's lane to exist, which only a constant shows.
  //   Every source lane is then in the SIMD-group, except with down and up:
  //   there a lane whose source is outside it keeps its own value in MSL,
  //   where gpu.shuffle's value is poison.
  // - The valid result would need the lane's index, which kernels do not
  //   declare, so it must be unused.
  // - The value is an isSimdgroupElement type or a vector of one. MSL's
  //   specification lists simd_shuffle_xor for integers only, but
  //   <metal_simdgroup> declares it for the same types as the other shuffles.
  LogicalResult emitShuffle(gpu::ShuffleOp op) {
    APInt width, offset;
    if (!matchPattern(op.getWidth(), m_ConstantInt(&width)) ||
        width != simdgroupWidth)
      return op.emitError()
             << "only shuffles of constant width " << simdgroupWidth
             << ", the whole SIMD-group, are supported";
    if (!matchPattern(op.getOffset(), m_ConstantInt(&offset)) ||
        offset.uge(simdgroupWidth))
      return op.emitError() << "only constant shuffle offsets from 0 to "
                            << simdgroupWidth - 1 << " are supported";
    if (!op.getValid().use_empty())
      return op.emitError("unsupported use of the shuffle's valid result");
    if (!isSimdgroupElement(getElementTypeOrSelf(op.getValue().getType())))
      return op.emitError()
             << "unsupported shuffle type " << op.getValue().getType();
    StringRef function;
    switch (op.getMode()) {
    case gpu::ShuffleMode::XOR:
      function = "simd_shuffle_xor";
      break;
    case gpu::ShuffleMode::DOWN:
      function = "simd_shuffle_down";
      break;
    case gpu::ShuffleMode::UP:
      function = "simd_shuffle_up";
      break;
    case gpu::ShuffleMode::IDX:
      function = "simd_shuffle";
      break;
    }
    if (failed(emitDeclaration(op)))
      return failure();
    os << function << "(" << names[op.getValue()] << ", "
       << names[op.getOffset()] << ");\n";
    return success();
  }

  // gpu.subgroup_reduce as MSL's reduction across the SIMD-group for its
  // kind: add is simd_sum, mul simd_product, minui, minsi and minnumf
  // simd_min, maxui, maxsi and maxnumf simd_max, and and, or and xor
  // simd_and, simd_or and simd_xor.
  // - The reduction covers the whole SIMD-group: no cluster, or a cluster of
  //   the SIMD-group's width with stride 1. MSL has no smaller clusters;
  //   applegpu-expand-subgroup-reduce expands scalar ones into gpu.shuffle.
  // - Integer reductions wrap in the value's own width, i8 and i16 included,
  //   since the values are unsigned. minsi and maxsi read the value as
  //   signed with as_type, and convert the result back to unsigned.
  // - simd_min and simd_max are expected to skip NaN lanes and to order
  //   +0.0 and -0.0 either way, as minnumf and maxnumf do, since the
  //   hardware's min and max skip a NaN operand (Mesa's agx_fminmax_to).
  //   minimumf and maximumf have no MSL function;
  //   applegpu-expand-subgroup-reduce expands scalar ones too.
  // - The value is an isSimdgroupElement type or a vector of one; the
  //   verifier has checked that the kind takes it. MSL's and, or and xor
  //   take integers only, as these kinds do.
  // - The uniform attribute is a hint, and is ignored.
  LogicalResult emitSubgroupReduce(gpu::SubgroupReduceOp op) {
    std::optional<uint32_t> size = op.getClusterSize();
    if ((size && *size != simdgroupWidth) || op.getClusterStride() != 1)
      return op.emitError()
             << "only reductions over the whole SIMD-group, without a cluster "
                "or with a cluster of size "
             << simdgroupWidth << " and stride 1, are supported";
    using Kind = gpu::AllReduceOperation;
    StringRef function;
    bool isSigned = false;
    switch (op.getOp()) {
    case Kind::ADD:
      function = "simd_sum";
      break;
    case Kind::MUL:
      function = "simd_product";
      break;
    case Kind::MINSI:
      isSigned = true;
      function = "simd_min";
      break;
    case Kind::MINUI:
    case Kind::MINNUMF:
      function = "simd_min";
      break;
    case Kind::MAXSI:
      isSigned = true;
      function = "simd_max";
      break;
    case Kind::MAXUI:
    case Kind::MAXNUMF:
      function = "simd_max";
      break;
    case Kind::AND:
      function = "simd_and";
      break;
    case Kind::OR:
      function = "simd_or";
      break;
    case Kind::XOR:
      function = "simd_xor";
      break;
    default:
      return op.emitError()
             << "unsupported reduction kind '"
             << gpu::stringifyAllReduceOperation(op.getOp()) << "'";
    }
    Type type = op.getValue().getType();
    Type element = getElementTypeOrSelf(type);
    FailureOr<std::string> mslName = mslType(type);
    if (failed(mslName) || !isSimdgroupElement(element))
      return op.emitError() << "unsupported subgroup_reduce type " << type;
    if (failed(emitDeclaration(op)))
      return failure();
    std::string value = names[op.getValue()];
    if (!isSigned) {
      os << function << "(" << value << ");\n";
      return success();
    }
    std::string signedName = signedType(element).str();
    if (auto vec = dyn_cast<VectorType>(type))
      signedName += std::to_string(vec.getDimSize(0));
    os << "as_type<" << *mslName << ">(" << function << "(as_type<"
       << signedName << ">(" << value << ")));\n";
    return success();
  }

  // Declares the SIMD-group matrix `result` without a value, for the MSL
  // functions that fill a matrix through a reference, and returns its name.
  // Every simdgroup_matrix type has an MSL type.
  std::string declareMatrix(Value result) {
    std::string name = newName(result);
    os << *mslType(result.getType()) << " " << name << ";\n";
    return name;
  }

  // applegpu.simdgroup_load and applegpu.simdgroup_store as MSL's functions
  // of the same name. MSL has both for device and threadgroup pointers, and
  // takes the matrix's origin in memory, 0 here, before the transpose flag.
  LogicalResult emitSimdgroupLoad(applegpu::SimdgroupLoadOp op) {
    std::string result = declareMatrix(op.getResult());
    os << "simdgroup_load(" << result << ", " << names[op.getPtr()] << ", "
       << names[op.getStride()] << (op.getTranspose() ? ", 0, true" : "")
       << ");\n";
    return success();
  }

  LogicalResult emitSimdgroupStore(applegpu::SimdgroupStoreOp op) {
    os << "simdgroup_store(" << names[op.getValue()] << ", "
       << names[op.getPtr()] << ", " << names[op.getStride()]
       << (op.getTranspose() ? ", 0, true" : "") << ");\n";
    return success();
  }

  // applegpu.simdgroup_multiply_accumulate as MSL's function of the same
  // name, which takes any float element types.
  LogicalResult
  emitMultiplyAccumulate(applegpu::SimdgroupMultiplyAccumulateOp op) {
    std::string result = declareMatrix(op.getResult());
    os << "simdgroup_multiply_accumulate(" << result << ", " << names[op.getA()]
       << ", " << names[op.getB()] << ", " << names[op.getC()] << ");\n";
    return success();
  }

  // MSL's thread_elements() is a 64-element vector whose elements 0 and 1
  // are the thread's two (test/Integration/simdgroup_matrix_run.mlir), so
  // applegpu.thread_elements and applegpu.from_thread_elements copy those.
  LogicalResult emitThreadElements(applegpu::ThreadElementsOp op) {
    if (failed(emitDeclaration(op)))
      return failure();
    std::string matrix = names[op.getMatrix()];
    os << *mslType(op.getType()) << "(" << matrix << ".thread_elements()[0], "
       << matrix << ".thread_elements()[1]);\n";
    return success();
  }

  LogicalResult emitFromThreadElements(applegpu::FromThreadElementsOp op) {
    std::string elements = names[op.getElements()];
    std::string result = declareMatrix(op.getResult());
    for (int i = 0; i < 2; ++i)
      os << result << ".thread_elements()[" << i << "] = " << elements << "["
         << i << "];\n";
    return success();
  }

  // Prints a cast between index, i32 and i64, or an arith.extui from i1 to
  // an integer of 8 to 64 bits, as MSL's conversion to the result type. The
  // conversion to a wider unsigned type extends a signed value's sign
  // (arith.index_cast, arith.extsi) and an unsigned value's zeros
  // (arith.index_castui, arith.extui; a bool converts to 0 or 1). The
  // conversion to a narrower or equal type keeps the low bits.
  LogicalResult emitIntegerCast(Operation *op) {
    Type from = op->getOperand(0).getType();
    Type to = op->getResult(0).getType();
    bool isBool = isa<arith::ExtUIOp>(op) && from.isSignlessInteger(1) &&
                  llvm::is_contained({8u, 16u, 32u, 64u}, bitWidth(to));
    if (!isBool && (!isArithmeticInteger(from) || !isArithmeticInteger(to)))
      return op->emitError()
             << "unsupported cast from " << from << " to " << to;
    if (failed(emitDeclaration(op)))
      return failure();
    std::string value = names[op->getOperand(0)];
    bool isSigned = isa<arith::IndexCastOp, arith::ExtSIOp>(op);
    if (isSigned && bitWidth(to) > bitWidth(from))
      value = "as_type<" + signedType(from).str() + ">(" + value + ")";
    os << value << ";\n";
    return success();
  }

  // arith.extf and arith.truncf between float, half and bfloat, as MSL's
  // conversion to the result type: half(x), or half4(x) on a vector. The
  // one exception is truncf to bfloat, printed by emitTruncToBfloat.
  //
  // MSL widens exactly and narrows by rounding to nearest, ties to even, in
  // every math mode, which is truncf's default rounding (unless compiled
  // with -fmetal-rtz-fp-conversion). A NaN is expected to stay NaN, and
  // overflow to give infinity, as in IEEE 754.
  //
  // truncf's other rounding modes fail. Fast-math flags only relax the op,
  // so the exact conversion is printed without them.
  LogicalResult emitFloatCast(Operation *op) {
    Type from = op->getOperand(0).getType();
    Type to = op->getResult(0).getType();
    FailureOr<std::string> mslName = mslType(to);
    if (failed(mslType(from)) || failed(mslName))
      return op->emitError()
             << "unsupported cast from " << from << " to " << to;
    if (auto truncf = dyn_cast<arith::TruncFOp>(op)) {
      std::optional<arith::RoundingMode> mode = truncf.getRoundingmode();
      if (mode && *mode != arith::RoundingMode::to_nearest_even)
        return op->emitError() << "unsupported rounding mode '"
                               << arith::stringifyRoundingMode(*mode) << "'";
      if (getElementTypeOrSelf(to).isBF16())
        return emitTruncToBfloat(op);
    }
    if (failed(emitDeclaration(op)))
      return failure();
    os << *mslName << "(" << names[op->getOperand(0)] << ");\n";
    return success();
  }

  // arith.truncf from float to bfloat, rounding the float's bits with
  // integer ops instead of MSL's bfloat(x): Apple's GPU compiler gives
  // bfloat(x) the half's bits when a kernel narrows one value to both.
  //
  // Adding 0x7FFF plus the lowest kept bit carries into the top 16 bits
  // exactly when the dropped bits are above half, or half with the kept
  // ones odd: rounding to nearest, ties to even. A NaN, which the carry
  // could turn into infinity, keeps its top bits and is made quiet. NaN is
  // found from the bits too, so fast math cannot assume it away.
  //
  // NOTE: this can be made faster. bfloat(x) is one conversion instead of
  // about ten integer ops, and is right in kernels that never narrow the
  // same value to half, or once Apple's compiler is fixed.
  LogicalResult emitTruncToBfloat(Operation *op) {
    Value value = op->getOperand(0);
    // The integer type of `width` bits with value's shape, such as uint4.
    auto integerType = [&](unsigned width) {
      Type element = IntegerType::get(op->getContext(), width);
      if (auto vec = dyn_cast<VectorType>(value.getType()))
        return *mslType(vec.clone(element));
      return *mslType(element);
    };
    std::string bitsType = integerType(32);
    std::string bits = freshName();
    os << bitsType << " " << bits << " = as_type<" << bitsType << ">("
       << names[value] << ");\n";
    if (failed(emitDeclaration(op)))
      return failure();
    os << "as_type<" << *mslType(op->getResult(0).getType()) << ">("
       << integerType(16) << "(select((" << bits << " + 0x7FFFu + ((" << bits
       << " >> 16) & 1u)) >> 16, (" << bits << " >> 16) | 0x40u, (" << bits
       << " & 0x7FFFFFFFu) > 0x7F800000u)));\n";
    return success();
  }

  // Prints arith.sitofp and arith.uitofp as MSL's conversion to the result
  // type: float(x), and for sitofp float(as_type<int>(x)), or
  // half4(as_type<int4>(x)) on a vector. uitofp converts an i1 true to 1.0.
  // Its nneg flag is ignored, since an operand that breaks it gives poison.
  //
  // Every Apple GPU is expected to round once, to nearest, ties to even, as
  // arith's folders do, since Apple's compiler fixes this rounding in AIR.
  //
  // i64 to half prints half(float(x)), since Apple's GPU compiler gives
  // half(long) of 65505 to 65519 infinity instead of 65504. Through float
  // gives the same result, since float is exact wherever half does not
  // overflow.
  //
  // Sources are i32, i64 and, for uitofp, i1. sitofp from i1 fails, since
  // arith reads true as -1 and MSL converts it to 1. i8 and i16 fail, since
  // no GPU test checks their conversion.
  LogicalResult emitIntToFloat(Operation *op) {
    Type from = op->getOperand(0).getType();
    Type to = op->getResult(0).getType();
    Type element = getElementTypeOrSelf(from);
    bool isSigned = isa<arith::SIToFPOp>(op);
    bool isBool = !isSigned && element.isSignlessInteger(1);
    FailureOr<std::string> mslName = mslType(to);
    if ((!isArithmeticInteger(element) && !isBool) || failed(mslType(from)) ||
        failed(mslName))
      return op->emitError()
             << "unsupported cast from " << from << " to " << to;
    std::string value = names[op->getOperand(0)];
    if (isSigned) {
      std::string signedName = signedType(element).str();
      if (auto vec = dyn_cast<VectorType>(from))
        signedName += std::to_string(vec.getDimSize(0));
      value = "as_type<" + signedName + ">(" + value + ")";
    }
    if (element.isSignlessInteger(64) && getElementTypeOrSelf(to).isF16()) {
      Type f32 = Float32Type::get(op->getContext());
      if (auto vec = dyn_cast<VectorType>(to))
        f32 = vec.clone(f32);
      value = *mslType(f32) + "(" + value + ")";
    }
    if (failed(emitDeclaration(op)))
      return failure();
    os << *mslName << "(" << value << ");\n";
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
        .Case<gpu::GridDimOp>([&](gpu::GridDimOp dim) {
          return emitId(dim.getResult(), "grid", dim.getDimension());
        })
        .Case([&](gpu::BarrierOp op) { return emitBarrier(op); })
        .Case([&](gpu::ShuffleOp op) { return emitShuffle(op); })
        .Case([&](gpu::SubgroupReduceOp op) { return emitSubgroupReduce(op); })
        .Case([&](arith::ConstantOp op) { return emitConstant(op); })
        .Case([&](arith::AddFOp op) { return emitFloatOp(op, "+"); })
        .Case([&](arith::SubFOp op) { return emitFloatOp(op, "-"); })
        .Case([&](arith::MulFOp op) { return emitFloatOp(op, "*"); })
        .Case([&](arith::DivFOp op) { return emitFloatOp(op, "/"); })
        .Case([&](arith::NegFOp op) { return emitFloatOp(op, "-"); })
        .Case([&](arith::AddIOp op) { return emitIntegerOp(op, "+"); })
        .Case([&](arith::SubIOp op) { return emitIntegerOp(op, "-"); })
        .Case([&](arith::MulIOp op) { return emitIntegerOp(op, "*"); })
        .Case([&](arith::DivUIOp op) { return emitIntegerOp(op, "/"); })
        .Case([&](arith::DivSIOp op) { return emitIntegerOp(op, "/"); })
        .Case([&](arith::RemUIOp op) { return emitIntegerOp(op, "%"); })
        .Case([&](arith::RemSIOp op) { return emitIntegerOp(op, "%"); })
        .Case([&](arith::AndIOp op) { return emitIntegerOp(op, "&"); })
        .Case([&](arith::OrIOp op) { return emitIntegerOp(op, "|"); })
        .Case([&](arith::XOrIOp op) { return emitIntegerOp(op, "^"); })
        .Case([&](arith::ShLIOp op) { return emitIntegerOp(op, "<<"); })
        .Case([&](arith::ShRUIOp op) { return emitIntegerOp(op, ">>"); })
        .Case([&](arith::ShRSIOp op) { return emitIntegerOp(op, ">>"); })
        .Case<arith::MaxNumFOp, arith::MinNumFOp>(
            [&](Operation *op) { return emitFloatMinMax(op); })
        .Case<arith::MaxUIOp, arith::MinUIOp, arith::MaxSIOp, arith::MinSIOp>(
            [&](Operation *op) { return emitIntegerMinMax(op); })
        .Case([&](arith::CmpIOp op) { return emitCmpI(op); })
        .Case([&](arith::CmpFOp op) { return emitCmpF(op); })
        .Case([&](arith::SelectOp op) -> LogicalResult {
          if (!op.getCondition().getType().isSignlessInteger(1))
            return op.emitError() << "unsupported condition type "
                                  << op.getCondition().getType();
          if (failed(emitDeclaration(op)))
            return failure();
          os << names[op.getCondition()] << " ? " << names[op.getTrueValue()]
             << " : " << names[op.getFalseValue()] << ";\n";
          return success();
        })
        .Case<math::AbsFOp, math::AcosOp, math::AcoshOp, math::AsinOp,
              math::AsinhOp, math::Atan2Op, math::AtanOp, math::AtanhOp,
              math::CeilOp, math::CopySignOp, math::CosOp, math::CoshOp,
              math::Exp2Op, math::ExpOp, math::FloorOp, math::FmaOp,
              math::Log10Op, math::Log2Op, math::LogOp, math::PowFOp,
              math::RoundEvenOp, math::RoundOp, math::RsqrtOp, math::SinOp,
              math::SinhOp, math::SqrtOp, math::TanOp, math::TanhOp,
              math::TruncOp>(
            [&](Operation *op) { return emitMathFunction(op); })
        .Case([&](applegpu::AddPtrOp op) -> LogicalResult {
          // The offset is a signed number of elements.
          if (failed(emitDeclaration(op)))
            return failure();
          os << names[op.getPtr()] << " + as_type<"
             << signedType(op.getOffset().getType()) << ">("
             << names[op.getOffset()] << ");\n";
          return success();
        })
        .Case([&](applegpu::LoadOp op) -> LogicalResult {
          if (failed(emitDeclaration(op)))
            return failure();
          os << access(op.getPtr(), op.getResult().getType()) << ";\n";
          return success();
        })
        .Case([&](applegpu::StoreOp op) {
          os << access(op.getPtr(), op.getValue().getType()) << " = "
             << names[op.getValue()] << ";\n";
          return success();
        })
        .Case([&](applegpu::AtomicRMWOp op) { return emitAtomicRMW(op); })
        .Case([&](applegpu::FenceOp op) { return emitFence(op); })
        .Case([&](applegpu::ThreadgroupAllocOp op) -> LogicalResult {
          // An MSL array in threadgroup memory, aligned to 32 bytes as the op
          // promises, then a pointer to its first element as the result.
          // MSL takes alignas before the address space, and declares
          // threadgroup variables only in kernel functions; the verifier
          // keeps the op directly in a kernel's body. Every valid pointee
          // has an MSL type.
          std::string array = freshName();
          os << "alignas(" << threadgroupAlignment << ") threadgroup "
             << *mslType(op.getResult().getType().getPointee()) << " " << array
             << "[" << op.getCount() << "];\n";
          if (failed(emitDeclaration(op)))
            return failure();
          os << array << ";\n";
          return success();
        })
        .Case([&](applegpu::PtrCastOp op) -> LogicalResult {
          // The same address as a pointer to the result's pointee; the
          // verifier has checked that the address space is the same.
          if (failed(emitDeclaration(op)))
            return failure();
          os << "reinterpret_cast<" << *mslType(op.getType()) << ">("
             << names[op.getPtr()] << ");\n";
          return success();
        })
        .Case([&](applegpu::IntToPtrOp op) -> LogicalResult {
          // Reinterprets a 64-bit GPU address (a ulong) as a device pointer:
          // `reinterpret_cast<device float*>(v0)`.
          if (failed(emitDeclaration(op)))
            return failure();
          os << "reinterpret_cast<" << *mslType(op.getType()) << ">("
             << names[op.getAddress()] << ");\n";
          return success();
        })
        .Case([&](applegpu::PtrToIntOp op) -> LogicalResult {
          // Gives the 64-bit GPU address of a device pointer, as a ulong:
          // `reinterpret_cast<ulong>(v0)`.
          if (failed(emitDeclaration(op)))
            return failure();
          os << "reinterpret_cast<ulong>(" << names[op.getPtr()] << ");\n";
          return success();
        })
        .Case(
            [&](applegpu::SimdgroupLoadOp op) { return emitSimdgroupLoad(op); })
        .Case([&](applegpu::SimdgroupStoreOp op) {
          return emitSimdgroupStore(op);
        })
        .Case([&](applegpu::SimdgroupMultiplyAccumulateOp op) {
          return emitMultiplyAccumulate(op);
        })
        .Case([&](applegpu::ThreadElementsOp op) {
          return emitThreadElements(op);
        })
        .Case([&](applegpu::FromThreadElementsOp op) {
          return emitFromThreadElements(op);
        })
        .Case([&](vector::ExtractOp op) -> LogicalResult {
          if (op.getSourceVectorType().getRank() != 1 ||
              op.hasDynamicPosition())
            return op.emitError("only constant positions in 1-D vectors are "
                                "supported");
          if (failed(emitDeclaration(op)))
            return failure();
          os << names[op.getSource()] << "[" << op.getStaticPosition()[0]
             << "];\n";
          return success();
        })
        .Case([&](vector::FromElementsOp op) -> LogicalResult {
          if (failed(emitDeclaration(op)))
            return failure();
          os << *mslType(op.getType()) << "(";
          llvm::interleaveComma(op.getElements(), os,
                                [&](Value v) { os << names[v]; });
          os << ");\n";
          return success();
        })
        .Case([&](vector::BroadcastOp op) -> LogicalResult {
          // Copies a scalar into every element of a 1-D vector with MSL's
          // one-argument vector constructor: float4(v0). A vector source
          // fails, since that constructor converts a vector element by
          // element. A result of rank above 1 fails, since MSL's vectors
          // have one dimension.
          if (isa<VectorType>(op.getSourceType()) ||
              op.getResultVectorType().getRank() != 1)
            return op.emitError(
                "only broadcasts of a scalar into a 1-D vector are supported");
          if (failed(emitDeclaration(op)))
            return failure();
          os << *mslType(op.getType()) << "(" << names[op.getSource()]
             << ");\n";
          return success();
        })
        .Case<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
              arith::ExtUIOp, arith::TruncIOp>(
            [&](Operation *op) { return emitIntegerCast(op); })
        .Case<arith::ExtFOp, arith::TruncFOp>(
            [&](Operation *op) { return emitFloatCast(op); })
        .Case<arith::SIToFPOp, arith::UIToFPOp>(
            [&](Operation *op) { return emitIntToFloat(op); })
        .Case<memref::LoadOp>([&](memref::LoadOp load) -> LogicalResult {
          if (load.getIndices().size() != 1)
            return load.emitError("only 1-D loads are supported");
          FailureOr<std::string> t = mslType(load.getResult().getType());
          if (failed(t))
            return load.emitError("unsupported load type");
          std::string n = newName(load.getResult());
          os << *t << " " << n << " = " << names[load.getMemRef()] << "["
             << names[load.getIndices()[0]] << "];\n";
          return success();
        })
        .Case<memref::StoreOp>([&](memref::StoreOp store) -> LogicalResult {
          if (store.getIndices().size() != 1)
            return store.emitError("only 1-D stores are supported");
          os << names[store.getMemRef()] << "[" << names[store.getIndices()[0]]
             << "] = " << names[store.getValueToStore()] << ";\n";
          return success();
        })
        .Case([&](scf::IfOp op) { return emitIf(op); })
        .Case([&](scf::ForOp op) { return emitFor(op); })
        .Case([&](scf::WhileOp op) { return emitWhile(op); })
        .Case<gpu::ReturnOp>([&](gpu::ReturnOp) -> LogicalResult {
          os << "return;\n";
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

LogicalResult mlir::applegpu::translateToMSLMetadata(Operation *op,
                                                     raw_ostream &os) {
  return MSLEmitter::emitMetadata(op, os);
}
