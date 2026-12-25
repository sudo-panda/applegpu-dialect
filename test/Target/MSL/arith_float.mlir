// Checks how float arith prints on float, half and bfloat: constants,
// arithmetic, minima and maxima, and casts between the three types. Each op
// prints as the MSL operator, function or conversion that gives the same
// result, except truncf to bfloat.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @floats(%a: f32, %b: f32, %h: f16, %g: bf16) kernel {
      // A constant is the shortest decimal that reads back as its value. An
      // infinity or NaN keeps its bits through as_type.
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

      // A fastmath flag prints nothing: the MSL compiler's options decide
      // fast math.
      %add = arith.addf %a, %b : f32
      %sub = arith.subf %a, %tenth : f32
      %mul = arith.mulf %a, %b : f32
      %div = arith.divf %a, %b : f32
      %neg = arith.negf %a : f32
      %fast = arith.addf %a, %b fastmath<fast> : f32
      %hadd = arith.addf %h, %htenth : f16
      %gmul = arith.mulf %g, %gtenth : bf16
      // CHECK-NEXT: float v10 = arg0 + arg1;
      // CHECK-NEXT: float v11 = arg0 - v2;
      // CHECK-NEXT: float v12 = arg0 * arg1;
      // CHECK-NEXT: float v13 = arg0 / arg1;
      // CHECK-NEXT: float v14 = -arg0;
      // CHECK-NEXT: float v15 = arg0 + arg1;
      // CHECK-NEXT: half v16 = arg2 + v7;
      // CHECK-NEXT: bfloat v17 = arg3 * v9;

      // maxnumf and minnumf are MSL's fmax and fmin, on float and half.
      %max = arith.maxnumf %a, %b : f32
      %min = arith.minnumf %a, %tenth : f32
      %hmax = arith.maxnumf %h, %htenth : f16
      %hmin = arith.minnumf %h, %htenth : f16
      // CHECK-NEXT: float v18 = fmax(arg0, arg1);
      // CHECK-NEXT: float v19 = fmin(arg0, v2);
      // CHECK-NEXT: half v20 = fmax(arg2, v7);
      // CHECK-NEXT: half v21 = fmin(arg2, v7);

      // extf and truncf are MSL's conversion, which rounds as truncf does by
      // default, with to_nearest_even and fast-math flags or without. truncf
      // to bfloat instead rounds the float's bits with integer ops, since
      // Apple's GPU compiler can give bfloat(x) the bits of a half.
      %tohalf = arith.truncf %a : f32 to f16
      %tobfloat = arith.truncf %a : f32 to bf16
      %nearest = arith.truncf %b to_nearest_even : f32 to f16
      %fasttrunc = arith.truncf %b fastmath<fast> : f32 to bf16
      %fromhalf = arith.extf %h : f16 to f32
      %frombfloat = arith.extf %g : bf16 to f32
      %fastext = arith.extf %h fastmath<fast> : f16 to f32
      // CHECK-NEXT: half v22 = half(arg0);
      // CHECK-NEXT: uint v23 = as_type<uint>(arg0);
      // CHECK-NEXT: bfloat v24 = as_type<bfloat>(ushort(select((v23 + 0x7FFFu + ((v23 >> 16) & 1u)) >> 16, (v23 >> 16) | 0x40u, (v23 & 0x7FFFFFFFu) > 0x7F800000u)));
      // CHECK-NEXT: half v25 = half(arg1);
      // CHECK-NEXT: uint v26 = as_type<uint>(arg1);
      // CHECK-NEXT: bfloat v27 = as_type<bfloat>(ushort(select((v26 + 0x7FFFu + ((v26 >> 16) & 1u)) >> 16, (v26 >> 16) | 0x40u, (v26 & 0x7FFFFFFFu) > 0x7F800000u)));
      // CHECK-NEXT: float v28 = float(arg2);
      // CHECK-NEXT: float v29 = float(arg3);
      // CHECK-NEXT: float v30 = float(arg2);

      // Vectors convert the same way.
      %v = vector.from_elements %a, %b, %a, %b : vector<4xf32>
      %vhalf = arith.truncf %v : vector<4xf32> to vector<4xf16>
      %vback = arith.extf %vhalf : vector<4xf16> to vector<4xf32>
      %vbfloat = arith.truncf %v : vector<4xf32> to vector<4xbf16>
      %vbback = arith.extf %vbfloat : vector<4xbf16> to vector<4xf32>
      gpu.return
      // CHECK-NEXT: float4 v31 = float4(arg0, arg1, arg0, arg1);
      // CHECK-NEXT: half4 v32 = half4(v31);
      // CHECK-NEXT: float4 v33 = float4(v32);
      // CHECK-NEXT: uint4 v34 = as_type<uint4>(v31);
      // CHECK-NEXT: bfloat4 v35 = as_type<bfloat4>(ushort4(select((v34 + 0x7FFFu + ((v34 >> 16) & 1u)) >> 16, (v34 >> 16) | 0x40u, (v34 & 0x7FFFFFFFu) > 0x7F800000u)));
      // CHECK-NEXT: float4 v36 = float4(v35);
      // CHECK-NEXT: return;
    }
  }
}
