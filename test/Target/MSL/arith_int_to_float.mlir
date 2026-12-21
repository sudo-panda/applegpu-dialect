// Checks how arith.sitofp and arith.uitofp print, from i32, i64 and i1 to
// float, half and bfloat, on scalars and vectors.
//
// Each is MSL's conversion to the result type. uitofp converts the unsigned
// variable as it is: float(arg0). sitofp first reads it as signed with
// as_type: float(as_type<int>(arg0)), or as_type<long2> on a ulong2. uitofp
// from i1 converts a bool, which gives 1 for true, and prints the same with
// the nneg flag. i64 converts to half through float, half(float(arg1)),
// since Apple's GPU compiler rounds half(long) wrongly near 65504.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

// CHECK-LABEL: kernel void int_to_float(
// CHECK: uint3 bid
// CHECK-NEXT: float v0 = float(as_type<int>(arg0));
// CHECK-NEXT: float v1 = float(arg0);
// CHECK-NEXT: half v2 = half(as_type<int>(arg0));
// CHECK-NEXT: bfloat v3 = bfloat(arg0);
// CHECK-NEXT: half v4 = half(arg0);
// CHECK-NEXT: float v5 = float(as_type<long>(arg1));
// CHECK-NEXT: bfloat v6 = bfloat(as_type<long>(arg1));
// CHECK-NEXT: half v7 = half(float(arg1));
// CHECK-NEXT: float v8 = float(arg2);
// CHECK-NEXT: bfloat v9 = bfloat(arg2);
// CHECK-NEXT: uint4 v10 = uint4(arg0);
// CHECK-NEXT: float4 v11 = float4(as_type<int4>(v10));
// CHECK-NEXT: half4 v12 = half4(v10);
// CHECK-NEXT: ulong2 v13 = ulong2(arg1);
// CHECK-NEXT: bfloat2 v14 = bfloat2(as_type<long2>(v13));
// CHECK-NEXT: half2 v15 = half2(float2(as_type<long2>(v13)));
// CHECK-NEXT: bool3 v16 = bool3(arg2);
// CHECK-NEXT: float3 v17 = float3(v16);
// CHECK-NEXT: return;
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @int_to_float(%a: i32, %b: i64, %p: i1) kernel {
      %s = arith.sitofp %a : i32 to f32
      %u = arith.uitofp %a : i32 to f32
      %sh = arith.sitofp %a : i32 to f16
      %ub = arith.uitofp %a : i32 to bf16
      %nn = arith.uitofp %a nneg : i32 to f16
      %sl = arith.sitofp %b : i64 to f32
      %slb = arith.sitofp %b : i64 to bf16
      %ul = arith.uitofp %b : i64 to f16
      %up = arith.uitofp %p : i1 to f32
      %upb = arith.uitofp %p : i1 to bf16
      %v = vector.broadcast %a : i32 to vector<4xi32>
      %sv = arith.sitofp %v : vector<4xi32> to vector<4xf32>
      %uv = arith.uitofp %v : vector<4xi32> to vector<4xf16>
      %w = vector.broadcast %b : i64 to vector<2xi64>
      %sw = arith.sitofp %w : vector<2xi64> to vector<2xbf16>
      %swh = arith.sitofp %w : vector<2xi64> to vector<2xf16>
      %pv = vector.broadcast %p : i1 to vector<3xi1>
      %upv = arith.uitofp %pv : vector<3xi1> to vector<3xf32>
      gpu.return
    }
  }
}
