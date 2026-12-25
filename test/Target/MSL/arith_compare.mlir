// Checks that arith.cmpi and arith.cmpf print as MSL's comparisons, and
// arith.select as MSL's ?:. Integers are MSL's unsigned types, so signed
// predicates read their operands as signed with as_type.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @compare(%a: i32, %b: i32, %c: i64, %p: i1, %x: f32, %y: f32, %h: f16) kernel {
      %eq = arith.cmpi eq, %a, %b : i32
      %ne = arith.cmpi ne, %a, %b : i32
      %slt = arith.cmpi slt, %a, %b : i32
      %sle = arith.cmpi sle, %a, %b : i32
      %sgt = arith.cmpi sgt, %a, %b : i32
      %sge = arith.cmpi sge, %a, %b : i32
      %ult = arith.cmpi ult, %a, %b : i32
      %ule = arith.cmpi ule, %a, %b : i32
      %ugt = arith.cmpi ugt, %a, %b : i32
      %uge = arith.cmpi uge, %a, %b : i32
      %slt64 = arith.cmpi slt, %c, %c : i64
      %bne = arith.cmpi ne, %p, %eq : i1
      // CHECK-LABEL: kernel void compare(
      // CHECK: uint3 bid
      // CHECK-NEXT: bool v0 = arg0 == arg1;
      // CHECK-NEXT: bool v1 = arg0 != arg1;
      // CHECK-NEXT: bool v2 = as_type<int>(arg0) < as_type<int>(arg1);
      // CHECK-NEXT: bool v3 = as_type<int>(arg0) <= as_type<int>(arg1);
      // CHECK-NEXT: bool v4 = as_type<int>(arg0) > as_type<int>(arg1);
      // CHECK-NEXT: bool v5 = as_type<int>(arg0) >= as_type<int>(arg1);
      // CHECK-NEXT: bool v6 = arg0 < arg1;
      // CHECK-NEXT: bool v7 = arg0 <= arg1;
      // CHECK-NEXT: bool v8 = arg0 > arg1;
      // CHECK-NEXT: bool v9 = arg0 >= arg1;
      // CHECK-NEXT: bool v10 = as_type<long>(arg2) < as_type<long>(arg2);
      // CHECK-NEXT: bool v11 = arg3 != v0;

      // MSL's comparisons are false for NaN, except !=, so they give the
      // ordered predicates. An unordered predicate is true for NaN: the
      // negation of the opposite ordered one, or a test with isunordered.
      %false = arith.cmpf false, %x, %y : f32
      %oeq = arith.cmpf oeq, %x, %y : f32
      %ogt = arith.cmpf ogt, %x, %y : f32
      %oge = arith.cmpf oge, %x, %y : f32
      %olt = arith.cmpf olt, %x, %y : f32
      %ole = arith.cmpf ole, %x, %y : f32
      %one = arith.cmpf one, %x, %y : f32
      %ord = arith.cmpf ord, %x, %y : f32
      %ueq = arith.cmpf ueq, %x, %y : f32
      %ugtf = arith.cmpf ugt, %x, %y : f32
      %ugef = arith.cmpf uge, %x, %y : f32
      %ultf = arith.cmpf ult, %x, %y : f32
      %ulef = arith.cmpf ule, %x, %y : f32
      %une = arith.cmpf une, %x, %y : f32
      %uno = arith.cmpf uno, %x, %y : f32
      %true = arith.cmpf true, %x, %y : f32
      %hlt = arith.cmpf olt, %h, %h : f16
      // CHECK-NEXT: bool v12 = false;
      // CHECK-NEXT: bool v13 = arg4 == arg5;
      // CHECK-NEXT: bool v14 = arg4 > arg5;
      // CHECK-NEXT: bool v15 = arg4 >= arg5;
      // CHECK-NEXT: bool v16 = arg4 < arg5;
      // CHECK-NEXT: bool v17 = arg4 <= arg5;
      // CHECK-NEXT: bool v18 = isordered(arg4, arg5) && arg4 != arg5;
      // CHECK-NEXT: bool v19 = isordered(arg4, arg5);
      // CHECK-NEXT: bool v20 = isunordered(arg4, arg5) || arg4 == arg5;
      // CHECK-NEXT: bool v21 = !(arg4 <= arg5);
      // CHECK-NEXT: bool v22 = !(arg4 < arg5);
      // CHECK-NEXT: bool v23 = !(arg4 >= arg5);
      // CHECK-NEXT: bool v24 = !(arg4 > arg5);
      // CHECK-NEXT: bool v25 = arg4 != arg5;
      // CHECK-NEXT: bool v26 = isunordered(arg4, arg5);
      // CHECK-NEXT: bool v27 = true;
      // CHECK-NEXT: bool v28 = arg6 < arg6;

      %fsel = arith.select %slt, %x, %y : f32
      %isel = arith.select %p, %a, %b : i32
      gpu.return
      // CHECK-NEXT: float v29 = v2 ? arg4 : arg5;
      // CHECK-NEXT: uint v30 = arg3 ? arg0 : arg1;
      // CHECK-NEXT: return;
    }

    // i8 and i16 compare exactly, because MSL promotes uchar and ushort to
    // int, which keeps their values. A signed predicate reads them as char or
    // short.
    gpu.func @narrow_compare(%a: i8, %b: i8, %s: i16) kernel {
      %ne = arith.cmpi ne, %a, %b : i8
      %slt = arith.cmpi slt, %a, %b : i8
      %ugt = arith.cmpi ugt, %a, %b : i8
      %sge = arith.cmpi sge, %s, %s : i16
      gpu.return
    }
    // CHECK-LABEL: kernel void narrow_compare(
    // CHECK: uint3 bid
    // CHECK-NEXT: bool v0 = arg0 != arg1;
    // CHECK-NEXT: bool v1 = as_type<char>(arg0) < as_type<char>(arg1);
    // CHECK-NEXT: bool v2 = arg0 > arg1;
    // CHECK-NEXT: bool v3 = as_type<short>(arg2) >= as_type<short>(arg2);
    // CHECK-NEXT: return;
  }
}
