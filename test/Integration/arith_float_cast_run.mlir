// Checks arith.truncf and arith.extf on the GPU, in fast (the default),
// relaxed and safe math mode. Each loaded input, which nothing can fold, is
// narrowed to half and to bfloat and widened back. Narrowing rounds to
// nearest, ties to even. Narrowing one value to both types makes Apple's GPU
// compiler give MSL's bfloat(x) the half's bits, which the emitter avoids.
// DEFINE: %{inputs} = f32:1:fill=1.00048828125 f32:1:fill=1.00146484375 \
// DEFINE:     f32:1:fill=1.00390625 f32:1:fill=1.01171875 f32:1:fill=65520 \
// DEFINE:     f32:1:fill=3.4028235e+38 f32:1:fill=nan \
// DEFINE:     f32:1:fill=5.9604644775390625e-08 f32:8:fill=-1 f32:8:fill=-1
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=fast -c %t.metal -o %t.fast.air
// RUN: xcrun -sdk macosx metallib %t.fast.air -o %t.fast.metallib
// RUN: %run_grid %t.fast.metallib round_trip 1 1 %{inputs} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=relaxed -c %t.metal -o %t.relaxed.air
// RUN: xcrun -sdk macosx metallib %t.relaxed.air -o %t.relaxed.metallib
// RUN: %run_grid %t.relaxed.metallib round_trip 1 1 %{inputs} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=safe -c %t.metal -o %t.safe.air
// RUN: xcrun -sdk macosx metallib %t.safe.air -o %t.safe.metallib
// RUN: %run_grid %t.safe.metallib round_trip 1 1 %{inputs} | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @round_trip(%x0: memref<1xf32>, %x1: memref<1xf32>, %x2: memref<1xf32>,
                         %x3: memref<1xf32>, %x4: memref<1xf32>, %x5: memref<1xf32>,
                         %x6: memref<1xf32>, %x7: memref<1xf32>,
                         %half: memref<8xf32>, %bfloat: memref<8xf32>) kernel {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c5 = arith.constant 5 : index
      %c6 = arith.constant 6 : index
      %c7 = arith.constant 7 : index
      // 1 + 2^-11, halfway between two halfs, rounds down to the even 1.0.
      %a0 = memref.load %x0[%c0] : memref<1xf32>
      %h0 = arith.truncf %a0 : f32 to f16
      %hw0 = arith.extf %h0 : f16 to f32
      memref.store %hw0, %half[%c0] : memref<8xf32>
      %b0 = arith.truncf %a0 : f32 to bf16
      %bw0 = arith.extf %b0 : bf16 to f32
      memref.store %bw0, %bfloat[%c0] : memref<8xf32>
      // 1 + 3 * 2^-11, halfway between two halfs, rounds up to the even
      // 1 + 2^-9.
      %a1 = memref.load %x1[%c0] : memref<1xf32>
      %h1 = arith.truncf %a1 : f32 to f16
      %hw1 = arith.extf %h1 : f16 to f32
      memref.store %hw1, %half[%c1] : memref<8xf32>
      %b1 = arith.truncf %a1 : f32 to bf16
      %bw1 = arith.extf %b1 : bf16 to f32
      memref.store %bw1, %bfloat[%c1] : memref<8xf32>
      // 1 + 2^-8, halfway between two bfloats, rounds down to the even 1.0.
      %a2 = memref.load %x2[%c0] : memref<1xf32>
      %h2 = arith.truncf %a2 : f32 to f16
      %hw2 = arith.extf %h2 : f16 to f32
      memref.store %hw2, %half[%c2] : memref<8xf32>
      %b2 = arith.truncf %a2 : f32 to bf16
      %bw2 = arith.extf %b2 : bf16 to f32
      memref.store %bw2, %bfloat[%c2] : memref<8xf32>
      // 1 + 3 * 2^-8, halfway between two bfloats, rounds up to the even
      // 1 + 2^-6.
      %a3 = memref.load %x3[%c0] : memref<1xf32>
      %h3 = arith.truncf %a3 : f32 to f16
      %hw3 = arith.extf %h3 : f16 to f32
      memref.store %hw3, %half[%c3] : memref<8xf32>
      %b3 = arith.truncf %a3 : f32 to bf16
      %bw3 = arith.extf %b3 : bf16 to f32
      memref.store %bw3, %bfloat[%c3] : memref<8xf32>
      // 65520, halfway between the largest half (65504) and 2^16, gives
      // infinity in half, and 65536 in bfloat.
      %a4 = memref.load %x4[%c0] : memref<1xf32>
      %h4 = arith.truncf %a4 : f32 to f16
      %hw4 = arith.extf %h4 : f16 to f32
      memref.store %hw4, %half[%c4] : memref<8xf32>
      %b4 = arith.truncf %a4 : f32 to bf16
      %bw4 = arith.extf %b4 : bf16 to f32
      memref.store %bw4, %bfloat[%c4] : memref<8xf32>
      // The largest float gives infinity in half and in bfloat.
      %a5 = memref.load %x5[%c0] : memref<1xf32>
      %h5 = arith.truncf %a5 : f32 to f16
      %hw5 = arith.extf %h5 : f16 to f32
      memref.store %hw5, %half[%c5] : memref<8xf32>
      %b5 = arith.truncf %a5 : f32 to bf16
      %bw5 = arith.extf %b5 : bf16 to f32
      memref.store %bw5, %bfloat[%c5] : memref<8xf32>
      // NaN stays NaN. Its sign is not checked: IEEE 754 does not fix it, so a
      // GPU may give the positive default NaN for every NaN.
      %a6 = memref.load %x6[%c0] : memref<1xf32>
      %h6 = arith.truncf %a6 : f32 to f16
      %hw6 = arith.extf %h6 : f16 to f32
      memref.store %hw6, %half[%c6] : memref<8xf32>
      %b6 = arith.truncf %a6 : f32 to bf16
      %bw6 = arith.extf %b6 : bf16 to f32
      memref.store %bw6, %bfloat[%c6] : memref<8xf32>
      // 2^-24, the smallest denormal half, stays exact in both types.
      %a7 = memref.load %x7[%c0] : memref<1xf32>
      %h7 = arith.truncf %a7 : f32 to f16
      %hw7 = arith.extf %h7 : f16 to f32
      memref.store %hw7, %half[%c7] : memref<8xf32>
      %b7 = arith.truncf %a7 : f32 to bf16
      %bw7 = arith.extf %b7 : bf16 to f32
      memref.store %bw7, %bfloat[%c7] : memref<8xf32>
      gpu.return
    }
  }
}

// arg8 holds the half results and arg9 the bfloat results, in input order.
// CHECK:      arg8[0] = 1.0
// CHECK-NEXT: arg8[1] = 1.0019531
// CHECK-NEXT: arg8[2] = 1.0039062
// CHECK-NEXT: arg8[3] = 1.0117188
// CHECK-NEXT: arg8[4] = inf
// CHECK-NEXT: arg8[5] = inf
// CHECK-NEXT: arg8[6] = {{-?}}nan
// CHECK-NEXT: arg8[7] = 5.9604645e-08
// CHECK-NEXT: arg9[0] = 1.0
// CHECK-NEXT: arg9[1] = 1.0
// CHECK-NEXT: arg9[2] = 1.0
// CHECK-NEXT: arg9[3] = 1.015625
// CHECK-NEXT: arg9[4] = 65536.0
// CHECK-NEXT: arg9[5] = inf
// CHECK-NEXT: arg9[6] = {{-?}}nan
// CHECK-NEXT: arg9[7] = 5.9604645e-08
