// Checks how arith.fptoui and arith.fptosi print, from float, half and bfloat
// to i32 and i64, on scalars and vectors. Each is MSL's conversion, which
// rounds toward zero as the ops do. Integers are MSL's unsigned types, so
// fptosi converts to the signed type and keeps its bits with as_type.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @float_to_int(%x: f32, %h: f16, %g: bf16) kernel {
      // From each float type to i32.
      %u = arith.fptoui %x : f32 to i32
      %s = arith.fptosi %x : f32 to i32
      %uh = arith.fptoui %h : f16 to i32
      %sg = arith.fptosi %g : bf16 to i32
      // CHECK-LABEL: kernel void float_to_int(
      // CHECK: uint3 bid
      // CHECK-NEXT: uint v0 = uint(arg0);
      // CHECK-NEXT: uint v1 = as_type<uint>(int(arg0));
      // CHECK-NEXT: uint v2 = uint(arg1);
      // CHECK-NEXT: uint v3 = as_type<uint>(int(arg2));

      // To i64.
      %ul = arith.fptoui %x : f32 to i64
      %sl = arith.fptosi %h : f16 to i64
      // CHECK-NEXT: ulong v4 = ulong(arg0);
      // CHECK-NEXT: ulong v5 = as_type<ulong>(long(arg1));

      // Vectors convert the same way, through the signed vector type.
      %v = vector.broadcast %x : f32 to vector<4xf32>
      %uv = arith.fptoui %v : vector<4xf32> to vector<4xi32>
      %sv = arith.fptosi %v : vector<4xf32> to vector<4xi32>
      %w = vector.broadcast %g : bf16 to vector<2xbf16>
      %sw = arith.fptosi %w : vector<2xbf16> to vector<2xi64>
      gpu.return
      // CHECK-NEXT: float4 v6 = float4(arg0);
      // CHECK-NEXT: uint4 v7 = uint4(v6);
      // CHECK-NEXT: uint4 v8 = as_type<uint4>(int4(v6));
      // CHECK-NEXT: bfloat2 v9 = bfloat2(arg2);
      // CHECK-NEXT: ulong2 v10 = as_type<ulong2>(long2(v9));
      // CHECK-NEXT: return;
    }
  }
}
