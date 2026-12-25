// Checks how integer arith prints on i32, i64, index and i1. Integers are
// MSL's unsigned types: i32 and index are uint, i64 ulong, i1 bool. So the
// ops that read them as signed wrap them in as_type<int> or as_type<long>.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @integers(%a: i32, %b: i32, %c: i64, %p: i1, %q: i1) kernel {
      // A negative constant prints as its unsigned value.
      %c7 = arith.constant 7 : i32
      %m1 = arith.constant -1 : i32
      %big = arith.constant 5000000000 : i64
      %true = arith.constant true
      %m2 = arith.constant -2 : index
      // CHECK-LABEL: kernel void integers(
      // CHECK: uint3 bid
      // CHECK-NEXT: uint v0 = 7u;
      // CHECK-NEXT: uint v1 = 4294967295u;
      // CHECK-NEXT: ulong v2 = 5000000000ul;
      // CHECK-NEXT: bool v3 = true;
      // CHECK-NEXT: uint v4 = 4294967294u;

      // Each op is MSL's operator. shrsi reads its operand as signed, so that
      // the shift copies the sign bit.
      %add = arith.addi %a, %b : i32
      %sub = arith.subi %a, %b : i32
      %mul = arith.muli %a, %c7 : i32
      %and = arith.andi %a, %b : i32
      %or = arith.ori %a, %b : i32
      %xor = arith.xori %a, %m1 : i32
      %shl = arith.shli %a, %b : i32
      %shru = arith.shrui %a, %b : i32
      %shrs = arith.shrsi %a, %b : i32
      %add64 = arith.addi %c, %big : i64
      %shrs64 = arith.shrsi %c, %big : i64
      %not = arith.xori %p, %true : i1
      %both = arith.andi %p, %q : i1
      %tid = gpu.thread_id x
      %index = arith.addi %tid, %m2 : index
      // CHECK-NEXT: uint v5 = arg0 + arg1;
      // CHECK-NEXT: uint v6 = arg0 - arg1;
      // CHECK-NEXT: uint v7 = arg0 * v0;
      // CHECK-NEXT: uint v8 = arg0 & arg1;
      // CHECK-NEXT: uint v9 = arg0 | arg1;
      // CHECK-NEXT: uint v10 = arg0 ^ v1;
      // CHECK-NEXT: uint v11 = arg0 << arg1;
      // CHECK-NEXT: uint v12 = arg0 >> arg1;
      // CHECK-NEXT: uint v13 = as_type<int>(arg0) >> arg1;
      // CHECK-NEXT: ulong v14 = arg2 + v2;
      // CHECK-NEXT: ulong v15 = as_type<long>(arg2) >> v2;
      // CHECK-NEXT: bool v16 = arg3 ^ v3;
      // CHECK-NEXT: bool v17 = arg3 & arg4;
      // CHECK-NEXT: uint v18 = tid.x;
      // CHECK-NEXT: uint v19 = v18 + v4;

      // Each cast is MSL's conversion to the result type. The widening
      // index_cast and extsi first read the value as signed, so that it
      // extends its sign. A narrower result keeps the low bits.
      %i32 = arith.index_cast %tid : index to i32
      %idx = arith.index_cast %a : i32 to index
      %wide = arith.index_cast %tid : index to i64
      %wideu = arith.index_castui %tid : index to i64
      %narrow = arith.index_cast %c : i64 to index
      %extsi = arith.extsi %a : i32 to i64
      %extui = arith.extui %a : i32 to i64
      %trunci = arith.trunci %c : i64 to i32
      %bool = arith.extui %p : i1 to i32
      // CHECK-NEXT: uint v20 = v18;
      // CHECK-NEXT: uint v21 = arg0;
      // CHECK-NEXT: ulong v22 = as_type<int>(v18);
      // CHECK-NEXT: ulong v23 = v18;
      // CHECK-NEXT: uint v24 = arg2;
      // CHECK-NEXT: ulong v25 = as_type<int>(arg0);
      // CHECK-NEXT: ulong v26 = arg0;
      // CHECK-NEXT: uint v27 = arg2;
      // CHECK-NEXT: uint v28 = arg3;

      // maxsi and minsi read their operands as signed.
      %maxui = arith.maxui %a, %b : i32
      %minui = arith.minui %a, %m1 : i32
      %maxsi = arith.maxsi %a, %m1 : i32
      %minsi = arith.minsi %a, %b : i32
      %maxui64 = arith.maxui %c, %big : i64
      %minsi64 = arith.minsi %c, %big : i64
      %maxsi_index = arith.maxsi %tid, %m2 : index
      %minui_index = arith.minui %tid, %m2 : index
      // CHECK-NEXT: uint v29 = max(arg0, arg1);
      // CHECK-NEXT: uint v30 = min(arg0, v1);
      // CHECK-NEXT: uint v31 = max(as_type<int>(arg0), as_type<int>(v1));
      // CHECK-NEXT: uint v32 = min(as_type<int>(arg0), as_type<int>(arg1));
      // CHECK-NEXT: ulong v33 = max(arg2, v2);
      // CHECK-NEXT: ulong v34 = min(as_type<long>(arg2), as_type<long>(v2));
      // CHECK-NEXT: uint v35 = max(as_type<int>(v18), as_type<int>(v4));
      // CHECK-NEXT: uint v36 = min(v18, v4);

      // divsi and remsi read their operands as signed. remsi prints as
      // `b == -1 ? 0 : a % b`, since arith gives 0 for the most negative
      // value by -1 and MSL's % leaves it undefined.
      %divsi = arith.divsi %a, %b : i32
      %remsi = arith.remsi %a, %c7 : i32
      %divui = arith.divui %a, %b : i32
      %remui = arith.remui %a, %m1 : i32
      %divsi64 = arith.divsi %c, %big : i64
      %remsi64 = arith.remsi %c, %big : i64
      %divui_index = arith.divui %tid, %m2 : index
      %remsi_index = arith.remsi %tid, %m2 : index
      gpu.return
      // CHECK-NEXT: uint v37 = as_type<int>(arg0) / as_type<int>(arg1);
      // CHECK-NEXT: uint v38 = as_type<int>(v0) == -1 ? 0 : as_type<int>(arg0) % as_type<int>(v0);
      // CHECK-NEXT: uint v39 = arg0 / arg1;
      // CHECK-NEXT: uint v40 = arg0 % v1;
      // CHECK-NEXT: ulong v41 = as_type<long>(arg2) / as_type<long>(v2);
      // CHECK-NEXT: ulong v42 = as_type<long>(v2) == -1 ? 0 : as_type<long>(arg2) % as_type<long>(v2);
      // CHECK-NEXT: uint v43 = v18 / v4;
      // CHECK-NEXT: uint v44 = as_type<int>(v4) == -1 ? 0 : as_type<int>(v18) % as_type<int>(v4);
      // CHECK-NEXT: return;
    }

    // extui extends i1 to i8 and i16 too, since MSL converts a bool to 0 or
    // 1 in every integer type.
    gpu.func @bool_to_narrow(%p: i1) kernel {
      %byte = arith.extui %p : i1 to i8
      %short = arith.extui %p : i1 to i16
      gpu.return
    }
    // CHECK-LABEL: kernel void bool_to_narrow(
    // CHECK: uint3 bid
    // CHECK-NEXT: uchar v0 = arg0;
    // CHECK-NEXT: ushort v1 = arg0;
    // CHECK-NEXT: return;
  }
}
