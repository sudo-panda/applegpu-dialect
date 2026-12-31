// Checks arith.fptoui and arith.fptosi on the GPU, in fast (the default),
// relaxed and safe math mode. Each of 4 threads t converts element t of the
// input buffers, which hold 0, k, 2k and 3k, into element t of the output
// buffers (rows arg0 to arg8). Every conversion rounds toward zero. Outputs
// start as -9, which no conversion gives. run_grid prints i32 as signed.
// DEFINE: %{args} = i32:4:fill=-9 i32:4:fill=-9 i32:4:fill=-9 i32:4:fill=-9 \
// DEFINE:     i32:4:fill=-9 i32:4:fill=-9 i32:4:fill=-9 i32:4:fill=-9 \
// DEFINE:     i32:16:fill=-9 f32:4:iota*0.75 f32:4:iota*-0.75 \
// DEFINE:     f32:4:iota*-0.25 f32:4:iota*1200000000 f16:4:iota*-100.75 \
// DEFINE:     bf16:4:iota*-2.5 f32:4:iota*-6442450944 \
// DEFINE:     f32:4:iota*5764607523034234880
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=fast -c %t.metal -o %t.fast.air
// RUN: xcrun -sdk macosx metallib %t.fast.air -o %t.fast.metallib
// RUN: %run_grid %t.fast.metallib float_to_int 1 4 %{args} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=relaxed -c %t.metal -o %t.relaxed.air
// RUN: xcrun -sdk macosx metallib %t.relaxed.air -o %t.relaxed.metallib
// RUN: %run_grid %t.relaxed.metallib float_to_int 1 4 %{args} | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=safe -c %t.metal -o %t.safe.air
// RUN: xcrun -sdk macosx metallib %t.safe.air -o %t.safe.metallib
// RUN: %run_grid %t.safe.metallib float_to_int 1 4 %{args} | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @float_to_int(%o0: memref<4xi32>, %o1: memref<4xi32>,
                           %o2: memref<4xi32>, %o3: memref<4xi32>,
                           %o4: memref<4xi32>, %o5: memref<4xi32>,
                           %o6: memref<4xi32>, %o7: memref<4xi32>,
                           %o8: !applegpu.ptr<i32, device>,
                           %i0: memref<4xf32>, %i1: memref<4xf32>,
                           %i2: memref<4xf32>, %i3: memref<4xf32>,
                           %i4: memref<4xf16>, %i5: memref<4xbf16>,
                           %i6: memref<4xf32>, %i7: memref<4xf32>) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32

      // arg0: fptoui of 0, 0.75, 1.5 and 2.25.
      %x0 = memref.load %i0[%tid] : memref<4xf32>
      %r0 = arith.fptoui %x0 : f32 to i32
      memref.store %r0, %o0[%tid] : memref<4xi32>
      // CHECK:      arg0[0] = 0
      // CHECK-NEXT: arg0[1] = 0
      // CHECK-NEXT: arg0[2] = 1
      // CHECK-NEXT: arg0[3] = 2

      // arg1: fptosi of the same values, negative. Rounding down would give
      // -1, -2 and -3.
      %x1 = memref.load %i1[%tid] : memref<4xf32>
      %r1 = arith.fptosi %x1 : f32 to i32
      memref.store %r1, %o1[%tid] : memref<4xi32>
      // CHECK-NEXT: arg1[0] = 0
      // CHECK-NEXT: arg1[1] = 0
      // CHECK-NEXT: arg1[2] = -1
      // CHECK-NEXT: arg1[3] = -2

      // arg2: fptoui of 0, -0.25, -0.5 and -0.75, which all round to 0, so
      // they fit an unsigned integer.
      %x2 = memref.load %i2[%tid] : memref<4xf32>
      %r2 = arith.fptoui %x2 : f32 to i32
      memref.store %r2, %o2[%tid] : memref<4xi32>
      // CHECK-NEXT: arg2[0] = 0
      // CHECK-NEXT: arg2[1] = 0
      // CHECK-NEXT: arg2[2] = 0
      // CHECK-NEXT: arg2[3] = 0

      // arg3: fptoui of 0, 1.2e9, 2.4e9 and 3.6e9. The last two are above
      // 2^31, so they print less 2^32. A signed conversion cannot give them.
      %x3 = memref.load %i3[%tid] : memref<4xf32>
      %r3 = arith.fptoui %x3 : f32 to i32
      memref.store %r3, %o3[%tid] : memref<4xi32>
      // CHECK-NEXT: arg3[0] = 0
      // CHECK-NEXT: arg3[1] = 1200000000
      // CHECK-NEXT: arg3[2] = -1894967296
      // CHECK-NEXT: arg3[3] = -694967296

      // arg4: fptosi of the halves 0, -100.75, -201.5 and -302.25.
      %x4 = memref.load %i4[%tid] : memref<4xf16>
      %r4 = arith.fptosi %x4 : f16 to i32
      memref.store %r4, %o4[%tid] : memref<4xi32>
      // CHECK-NEXT: arg4[0] = 0
      // CHECK-NEXT: arg4[1] = -100
      // CHECK-NEXT: arg4[2] = -201
      // CHECK-NEXT: arg4[3] = -302

      // arg5: fptosi of the bfloats 0, -2.5, -5 and -7.5.
      %x5 = memref.load %i5[%tid] : memref<4xbf16>
      %r5 = arith.fptosi %x5 : bf16 to i32
      memref.store %r5, %o5[%tid] : memref<4xi32>
      // CHECK-NEXT: arg5[0] = 0
      // CHECK-NEXT: arg5[1] = -2
      // CHECK-NEXT: arg5[2] = -5
      // CHECK-NEXT: arg5[3] = -7

      %c32 = arith.constant 32 : i64
      // arg6: the high word of fptosi to i64 of 0, -1.5, -3 and -4.5 times
      // 2^32. The low word of -1.5 * 2^32 is 2^31, so its high word is -2.
      %x6 = memref.load %i6[%tid] : memref<4xf32>
      %w6 = arith.fptosi %x6 : f32 to i64
      %s6 = arith.shrui %w6, %c32 : i64
      %r6 = arith.trunci %s6 : i64 to i32
      memref.store %r6, %o6[%tid] : memref<4xi32>
      // CHECK-NEXT: arg6[0] = 0
      // CHECK-NEXT: arg6[1] = -2
      // CHECK-NEXT: arg6[2] = -3
      // CHECK-NEXT: arg6[3] = -5

      // arg7: the high word of fptoui to i64 of 0, 5, 10 and 15 times 2^60:
      // the same multiples of 2^28. The last two are above 2^63, so they
      // print less 2^32.
      %x7 = memref.load %i7[%tid] : memref<4xf32>
      %w7 = arith.fptoui %x7 : f32 to i64
      %s7 = arith.shrui %w7, %c32 : i64
      %r7 = arith.trunci %s7 : i64 to i32
      memref.store %r7, %o7[%tid] : memref<4xi32>
      // CHECK-NEXT: arg7[0] = 0
      // CHECK-NEXT: arg7[1] = 1342177280
      // CHECK-NEXT: arg7[2] = -1610612736
      // CHECK-NEXT: arg7[3] = -268435456

      // arg8: fptosi of a vector<4xf32> at 4t, which holds element t of the
      // inputs of arg0, arg1 and arg2, and arg1's again.
      %v8 = vector.from_elements %x0, %x1, %x2, %x1 : vector<4xf32>
      %r8 = arith.fptosi %v8 : vector<4xf32> to vector<4xi32>
      %c4 = arith.constant 4 : i32
      %i8 = arith.muli %t, %c4 : i32
      %p8 = applegpu.addptr %o8, %i8 : !applegpu.ptr<i32, device>, i32
      applegpu.store %r8, %p8 : vector<4xi32>, !applegpu.ptr<i32, device>
      // CHECK-NEXT: arg8[0] = 0
      // CHECK-NEXT: arg8[1] = 0
      // CHECK-NEXT: arg8[2] = 0
      // CHECK-NEXT: arg8[3] = 0
      // CHECK-NEXT: arg8[4] = 0
      // CHECK-NEXT: arg8[5] = 0
      // CHECK-NEXT: arg8[6] = 0
      // CHECK-NEXT: arg8[7] = 0
      // CHECK-NEXT: arg8[8] = 1
      // CHECK-NEXT: arg8[9] = -1
      // CHECK-NEXT: arg8[10] = 0
      // CHECK-NEXT: arg8[11] = -1
      // CHECK-NEXT: arg8[12] = 2
      // CHECK-NEXT: arg8[13] = -2
      // CHECK-NEXT: arg8[14] = 0
      // CHECK-NEXT: arg8[15] = -2
      gpu.return
    }
  }
}
