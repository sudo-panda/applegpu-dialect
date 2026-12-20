// Float arith on float, half and bfloat. A constant is the shortest decimal
// that reads back as its value; infinities and NaNs keep their bits.
// arith.maxnumf and arith.minnumf are MSL's fmax and fmin, on float and half.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

// CHECK-LABEL: kernel void floats(
// CHECK: uint3 bid
// CHECK-NEXT: float v0 = 0.0f;
// CHECK-NEXT: float v1 = -0.0f;
// CHECK-NEXT: float v2 = 0.1f;
// CHECK-NEXT: float v3 = 512.0f;
// CHECK-NEXT: float v4 = 1.0E+30f;
// CHECK-NEXT: float v5 = as_type<float>(0x7F800000u);
// CHECK-NEXT: float v6 = as_type<float>(0x7FC00000u);
// CHECK-NEXT: half v7 = 0.1h;
// CHECK-NEXT: half v8 = as_type<half>(ushort(0xFC00));
// CHECK-NEXT: bfloat v9 = bfloat(0.100097656f);
// CHECK-NEXT: float v10 = arg0 + arg1;
// CHECK-NEXT: float v11 = arg0 - v2;
// CHECK-NEXT: float v12 = arg0 * arg1;
// CHECK-NEXT: float v13 = arg0 / arg1;
// CHECK-NEXT: float v14 = -arg0;
// CHECK-NEXT: float v15 = arg0 + arg1;
// CHECK-NEXT: half v16 = arg2 + v7;
// CHECK-NEXT: bfloat v17 = arg3 * v9;
// CHECK-NEXT: float v18 = fmax(arg0, arg1);
// CHECK-NEXT: float v19 = fmin(arg0, v2);
// CHECK-NEXT: half v20 = fmax(arg2, v7);
// CHECK-NEXT: half v21 = fmin(arg2, v7);
// CHECK-NEXT: return;
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @floats(%a: f32, %b: f32, %h: f16, %g: bf16) kernel {
      %zero = arith.constant 0.0 : f32
      %negzero = arith.constant -0.0 : f32
      %tenth = arith.constant 0.1 : f32
      %c512 = arith.constant 512.0 : f32
      %big = arith.constant 1.0e30 : f32
      %inf = arith.constant 0x7F800000 : f32
      %nan = arith.constant 0x7FC00000 : f32
      %htenth = arith.constant 0.1 : f16
      %hneginf = arith.constant 0xFC00 : f16
      %gtenth = arith.constant 0.1 : bf16
      %add = arith.addf %a, %b : f32
      %sub = arith.subf %a, %tenth : f32
      %mul = arith.mulf %a, %b : f32
      %div = arith.divf %a, %b : f32
      %neg = arith.negf %a : f32
      %fast = arith.addf %a, %b fastmath<fast> : f32
      %hadd = arith.addf %h, %htenth : f16
      %gmul = arith.mulf %g, %gtenth : bf16
      %max = arith.maxnumf %a, %b : f32
      %min = arith.minnumf %a, %tenth : f32
      %hmax = arith.maxnumf %h, %htenth : f16
      %hmin = arith.minnumf %h, %htenth : f16
      gpu.return
    }
  }
}
