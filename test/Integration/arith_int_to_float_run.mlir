// Checks arith.sitofp and arith.uitofp on the GPU, in fast (the default),
// relaxed and safe math mode. Each of 4 threads t converts base + t into
// element t of one output buffer (row argN). Each base is an i32 scalar
// argument (%bN), so nothing folds. The i64 rows extend such a value to 64
// bits and add a constant.
//
// Each conversion rounds to nearest, ties to even, once. A tie is halfway
// between two neighbours of the result type, and goes to the one whose last
// bit is 0. In the kernel, the reason for each row's values is above its
// ops, and its expected values are below them.
//
// Not checked: -fmetal-rtz-fp-conversion, which is expected to change only
// arg10, to -65504.
// DEFINE: %{args} = f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 \
// DEFINE:     f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 \
// DEFINE:     f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 f32:4:fill=-1 \
// DEFINE:     f32:4:fill=-1 f32:16:fill=-1 f32:4:fill=-1 i32:16777217 \
// DEFINE:     i32:-16777220 i32:2049 i32:-65521 i32:-16842754 \
// DEFINE:     i32:-2147483393 i32:-1 i32:65517
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=fast -c %t.metal -o %t.fast.air
// RUN: xcrun -sdk macosx metallib %t.fast.air -o %t.fast.metallib
// RUN: %run_grid %t.fast.metallib int_to_float 1 4 %{args} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=relaxed -c %t.metal -o %t.relaxed.air
// RUN: xcrun -sdk macosx metallib %t.relaxed.air -o %t.relaxed.metallib
// RUN: %run_grid %t.relaxed.metallib int_to_float 1 4 %{args} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=safe -c %t.metal -o %t.safe.air
// RUN: xcrun -sdk macosx metallib %t.safe.air -o %t.safe.metallib
// RUN: %run_grid %t.safe.metallib int_to_float 1 4 %{args} | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @int_to_float(%o0: memref<4xf32>, %o1: memref<4xf32>,
                           %o2: memref<4xf32>, %o3: memref<4xf32>,
                           %o4: memref<4xf32>, %o5: memref<4xf32>,
                           %o6: memref<4xf32>, %o7: memref<4xf32>,
                           %o8: memref<4xf32>, %o9: memref<4xf32>,
                           %o10: memref<4xf32>, %o11: memref<4xf32>,
                           %o12: memref<4xf32>,
                           %o13: !applegpu.ptr<f32, device>,
                           %o14: memref<4xf32>,
                           %b0: i32, %b1: i32, %b3: i32, %b5: i32, %b6: i32,
                           %b7: i32, %b11: i32, %b14: i32) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32

      // arg0: uitofp i32 to float of 2^24 + 1 + t. Neighbours are 2 apart,
      // so the ties 2^24 + 1 and 2^24 + 3 go down and up.
      %x0 = arith.addi %b0, %t : i32
      %f0 = arith.uitofp %x0 : i32 to f32
      memref.store %f0, %o0[%tid] : memref<4xf32>
      // CHECK:      arg0[0] = 16777216.0
      // CHECK-NEXT: arg0[1] = 16777218.0
      // CHECK-NEXT: arg0[2] = 16777220.0
      // CHECK-NEXT: arg0[3] = 16777220.0

      // arg1: sitofp of -2^24 - 4 + t: the same ties, negative.
      %x1 = arith.addi %b1, %t : i32
      %f1 = arith.sitofp %x1 : i32 to f32
      memref.store %f1, %o1[%tid] : memref<4xf32>
      // CHECK-NEXT: arg1[0] = -16777220.0
      // CHECK-NEXT: arg1[1] = -16777220.0
      // CHECK-NEXT: arg1[2] = -16777218.0
      // CHECK-NEXT: arg1[3] = -16777216.0

      // arg2: uitofp of arg1's bits, 2^32 - 2^24 - 4 + t. Neighbours above
      // 2^31 are 256 apart, so all give 2^32 - 2^24.
      %f2 = arith.uitofp %x1 : i32 to f32
      memref.store %f2, %o2[%tid] : memref<4xf32>
      // CHECK-NEXT: arg2[0] = 4278190080.0
      // CHECK-NEXT: arg2[1] = 4278190080.0
      // CHECK-NEXT: arg2[2] = 4278190080.0
      // CHECK-NEXT: arg2[3] = 4278190080.0

      // arg3: uitofp i32 to half of 2049 + t. Neighbours are 2 apart, so the
      // ties 2049 and 2051 go down and up.
      %x3 = arith.addi %b3, %t : i32
      %h3 = arith.uitofp %x3 : i32 to f16
      %f3 = arith.extf %h3 : f16 to f32
      memref.store %f3, %o3[%tid] : memref<4xf32>
      // CHECK-NEXT: arg3[0] = 2048.0
      // CHECK-NEXT: arg3[1] = 2050.0
      // CHECK-NEXT: arg3[2] = 2052.0
      // CHECK-NEXT: arg3[3] = 2052.0

      // arg4: sitofp to bfloat of arg3's values. Neighbours are 16 apart, so
      // all give 2048. Each value is narrowed to both half and bfloat, which
      // Apple's GPU compiler gets wrong for arith.truncf.
      %g4 = arith.sitofp %x3 : i32 to bf16
      %f4 = arith.extf %g4 : bf16 to f32
      memref.store %f4, %o4[%tid] : memref<4xf32>
      // CHECK-NEXT: arg4[0] = 2048.0
      // CHECK-NEXT: arg4[1] = 2048.0
      // CHECK-NEXT: arg4[2] = 2048.0
      // CHECK-NEXT: arg4[3] = 2048.0

      // arg5: sitofp to half of -65521 + t. 65520 is halfway between 65504,
      // the largest half, and 2^16, so -65520 and below give -inf.
      %x5 = arith.addi %b5, %t : i32
      %h5 = arith.sitofp %x5 : i32 to f16
      %f5 = arith.extf %h5 : f16 to f32
      memref.store %f5, %o5[%tid] : memref<4xf32>
      // CHECK-NEXT: arg5[0] = -inf
      // CHECK-NEXT: arg5[1] = -inf
      // CHECK-NEXT: arg5[2] = -65504.0
      // CHECK-NEXT: arg5[3] = -65504.0

      // arg6: sitofp to bfloat of -(2^24 + 2^16) - 2 + t. Neighbours are 2^17
      // apart, so -(2^24 + 2^16) is a tie that goes to -2^24, and -(2^24 +
      // 2^16 + 1) goes to -(2^24 + 2^17). Rounding to float first would make
      // that a tie too, and give -2^24.
      %x6 = arith.addi %b6, %t : i32
      %g6 = arith.sitofp %x6 : i32 to bf16
      %f6 = arith.extf %g6 : bf16 to f32
      memref.store %f6, %o6[%tid] : memref<4xf32>
      // CHECK-NEXT: arg6[0] = -16908288.0
      // CHECK-NEXT: arg6[1] = -16908288.0
      // CHECK-NEXT: arg6[2] = -16777216.0
      // CHECK-NEXT: arg6[3] = -16777216.0

      // arg7: uitofp i64 to float of 2^32 + 2^31 + 255 + t (%b7 is 2^31 +
      // 255 as unsigned). Neighbours are 512 apart, so 256 is a tie that goes
      // down and 257 goes up. Rounding the low word to float first, 256
      // apart, would make 257 a tie.
      %c2p32 = arith.constant 4294967296 : i64
      %low7 = arith.addi %b7, %t : i32
      %wide7 = arith.extui %low7 : i32 to i64
      %x7 = arith.addi %wide7, %c2p32 : i64
      %f7 = arith.uitofp %x7 : i64 to f32
      memref.store %f7, %o7[%tid] : memref<4xf32>
      // CHECK-NEXT: arg7[0] = 6442450944.0
      // CHECK-NEXT: arg7[1] = 6442450944.0
      // CHECK-NEXT: arg7[2] = 6442451456.0
      // CHECK-NEXT: arg7[3] = 6442451456.0

      // arg8: sitofp of arg7's values negated: the same, negative.
      %zero = arith.constant 0 : i64
      %x8 = arith.subi %zero, %x7 : i64
      %f8 = arith.sitofp %x8 : i64 to f32
      memref.store %f8, %o8[%tid] : memref<4xf32>
      // CHECK-NEXT: arg8[0] = -6442450944.0
      // CHECK-NEXT: arg8[1] = -6442450944.0
      // CHECK-NEXT: arg8[2] = -6442451456.0
      // CHECK-NEXT: arg8[3] = -6442451456.0

      // arg9: uitofp of arg8's bits, just below 2^64, where neighbours are
      // 2^40 apart: 2^64.
      %f9 = arith.uitofp %x8 : i64 to f32
      memref.store %f9, %o9[%tid] : memref<4xf32>
      // CHECK-NEXT: arg9[0] = 1.8446744e+19
      // CHECK-NEXT: arg9[1] = 1.8446744e+19
      // CHECK-NEXT: arg9[2] = 1.8446744e+19
      // CHECK-NEXT: arg9[3] = 1.8446744e+19

      // arg10: sitofp i64 to half of arg5's values: the same results. MSL's
      // half(long), which the emitter does not print, gives -inf for all four.
      %x10 = arith.extsi %x5 : i32 to i64
      %h10 = arith.sitofp %x10 : i64 to f16
      %f10 = arith.extf %h10 : f16 to f32
      memref.store %f10, %o10[%tid] : memref<4xf32>
      // CHECK-NEXT: arg10[0] = -inf
      // CHECK-NEXT: arg10[1] = -inf
      // CHECK-NEXT: arg10[2] = -65504.0
      // CHECK-NEXT: arg10[3] = -65504.0

      // arg11: uitofp i64 to bfloat of 2^40 + 2^32 - 1 + t (%b11 is -1,
      // extended as signed). Neighbours are 2^33 apart, so 2^40 + 2^32 is a
      // tie that goes to 2^40, and 2^40 + 2^32 + 1 goes up. Rounding to float
      // first would make that a tie too, and give 2^40.
      %c257p32 = arith.constant 1103806595072 : i64
      %low11 = arith.addi %b11, %t : i32
      %wide11 = arith.extsi %low11 : i32 to i64
      %x11 = arith.addi %wide11, %c257p32 : i64
      %g11 = arith.uitofp %x11 : i64 to bf16
      %f11 = arith.extf %g11 : bf16 to f32
      memref.store %f11, %o11[%tid] : memref<4xf32>
      // CHECK-NEXT: arg11[0] = 1099511627776.0
      // CHECK-NEXT: arg11[1] = 1099511627776.0
      // CHECK-NEXT: arg11[2] = 1108101562368.0
      // CHECK-NEXT: arg11[3] = 1108101562368.0

      // arg12: uitofp of the i1 t < 2: 1.0 for true, 0.0 for false.
      %c2 = arith.constant 2 : i32
      %p12 = arith.cmpi ult, %t, %c2 : i32
      %f12 = arith.uitofp %p12 : i1 to f32
      memref.store %f12, %o12[%tid] : memref<4xf32>
      // CHECK-NEXT: arg12[0] = 1.0
      // CHECK-NEXT: arg12[1] = 1.0
      // CHECK-NEXT: arg12[2] = 0.0
      // CHECK-NEXT: arg12[3] = 0.0

      // arg13: sitofp of vector<4xi32> to vector<4xf32>, holding the values
      // of arg0, arg1, arg3 and arg5, at 4t: the first two as in arg0 and
      // arg1, the other two exact.
      %v13 = vector.from_elements %x0, %x1, %x3, %x5 : vector<4xi32>
      %f13 = arith.sitofp %v13 : vector<4xi32> to vector<4xf32>
      %c4 = arith.constant 4 : i32
      %i13 = arith.muli %t, %c4 : i32
      %p13 = applegpu.addptr %o13, %i13 : !applegpu.ptr<f32, device>, i32
      applegpu.store %f13, %p13 : vector<4xf32>, !applegpu.ptr<f32, device>
      // CHECK-NEXT: arg13[0] = 16777216.0
      // CHECK-NEXT: arg13[1] = -16777220.0
      // CHECK-NEXT: arg13[2] = 2049.0
      // CHECK-NEXT: arg13[3] = -65521.0
      // CHECK-NEXT: arg13[4] = 16777218.0
      // CHECK-NEXT: arg13[5] = -16777220.0
      // CHECK-NEXT: arg13[6] = 2050.0
      // CHECK-NEXT: arg13[7] = -65520.0
      // CHECK-NEXT: arg13[8] = 16777220.0
      // CHECK-NEXT: arg13[9] = -16777218.0
      // CHECK-NEXT: arg13[10] = 2051.0
      // CHECK-NEXT: arg13[11] = -65519.0
      // CHECK-NEXT: arg13[12] = 16777220.0
      // CHECK-NEXT: arg13[13] = -16777216.0
      // CHECK-NEXT: arg13[14] = 2052.0
      // CHECK-NEXT: arg13[15] = -65518.0

      // arg14: uitofp i32 to half of 65517 + t: as in arg5, 65520 is the
      // first value to give inf. MSL's half(long) already gives inf for 65505
      // to 65519.
      %x14 = arith.addi %b14, %t : i32
      %h14 = arith.uitofp %x14 : i32 to f16
      %f14 = arith.extf %h14 : f16 to f32
      memref.store %f14, %o14[%tid] : memref<4xf32>
      // CHECK-NEXT: arg14[0] = 65504.0
      // CHECK-NEXT: arg14[1] = 65504.0
      // CHECK-NEXT: arg14[2] = 65504.0
      // CHECK-NEXT: arg14[3] = inf
      gpu.return
    }
  }
}
