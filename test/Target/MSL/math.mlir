// Checks that each math op on float and half prints as the MSL function of
// the same name, except three: absf is fabs, powf is pow and roundeven is
// rint, since MSL's round rounds halfway cases away from zero.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @functions(%a: f32, %b: f32, %c: f32, %h: f16) kernel {
      %absf = math.absf %a : f32
      %ceil = math.ceil %a : f32
      %floor = math.floor %a : f32
      %round = math.round %a : f32
      %roundeven = math.roundeven %a : f32
      %trunc = math.trunc %a : f32
      %copysign = math.copysign %a, %b : f32
      %sqrt = math.sqrt %a : f32
      %rsqrt = math.rsqrt %a : f32
      %exp = math.exp %a : f32
      %exp2 = math.exp2 %a : f32
      %log = math.log %a : f32
      %log2 = math.log2 %a : f32
      %log10 = math.log10 %a : f32
      %powf = math.powf %a, %b : f32
      %sin = math.sin %a : f32
      %cos = math.cos %a : f32
      %tan = math.tan %a : f32
      %asin = math.asin %a : f32
      %acos = math.acos %a : f32
      %atan = math.atan %a : f32
      %atan2 = math.atan2 %a, %b : f32
      %sinh = math.sinh %a : f32
      %cosh = math.cosh %a : f32
      %tanh = math.tanh %a : f32
      %asinh = math.asinh %a : f32
      %acosh = math.acosh %a : f32
      %atanh = math.atanh %a : f32
      %fma = math.fma %a, %b, %c : f32
      // CHECK-LABEL: kernel void functions(
      // CHECK: uint3 bid
      // CHECK-NEXT: float v0 = fabs(arg0);
      // CHECK-NEXT: float v1 = ceil(arg0);
      // CHECK-NEXT: float v2 = floor(arg0);
      // CHECK-NEXT: float v3 = round(arg0);
      // CHECK-NEXT: float v4 = rint(arg0);
      // CHECK-NEXT: float v5 = trunc(arg0);
      // CHECK-NEXT: float v6 = copysign(arg0, arg1);
      // CHECK-NEXT: float v7 = sqrt(arg0);
      // CHECK-NEXT: float v8 = rsqrt(arg0);
      // CHECK-NEXT: float v9 = exp(arg0);
      // CHECK-NEXT: float v10 = exp2(arg0);
      // CHECK-NEXT: float v11 = log(arg0);
      // CHECK-NEXT: float v12 = log2(arg0);
      // CHECK-NEXT: float v13 = log10(arg0);
      // CHECK-NEXT: float v14 = pow(arg0, arg1);
      // CHECK-NEXT: float v15 = sin(arg0);
      // CHECK-NEXT: float v16 = cos(arg0);
      // CHECK-NEXT: float v17 = tan(arg0);
      // CHECK-NEXT: float v18 = asin(arg0);
      // CHECK-NEXT: float v19 = acos(arg0);
      // CHECK-NEXT: float v20 = atan(arg0);
      // CHECK-NEXT: float v21 = atan2(arg0, arg1);
      // CHECK-NEXT: float v22 = sinh(arg0);
      // CHECK-NEXT: float v23 = cosh(arg0);
      // CHECK-NEXT: float v24 = tanh(arg0);
      // CHECK-NEXT: float v25 = asinh(arg0);
      // CHECK-NEXT: float v26 = acosh(arg0);
      // CHECK-NEXT: float v27 = atanh(arg0);
      // CHECK-NEXT: float v28 = fma(arg0, arg1, arg2);

      // A fastmath flag prints nothing: the MSL compiler's options decide
      // fast math.
      %fast = math.exp %a fastmath<fast> : f32
      // CHECK-NEXT: float v29 = exp(arg0);

      %hexp = math.exp %h : f16
      %hfma = math.fma %h, %h, %h : f16
      gpu.return
      // CHECK-NEXT: half v30 = exp(arg3);
      // CHECK-NEXT: half v31 = fma(arg3, arg3, arg3);
      // CHECK-NEXT: return;
    }
  }
}
