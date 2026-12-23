// Checks that %run_grid binds f16, bf16 and i32 buffers and prints them
// exactly. Thread t of 4 doubles element t of one buffer of each type into
// a buffer that starts at -1, so a line that is not -1 shows a write. The
// floats are doubled in f32, between arith.extf and arith.truncf, so the GPU
// reads and writes each value as its type. Doubling is exact.
//
// A float prints the fewest digits that read back as it: those less than
// half a spacing (the gap between neighbouring values of its type) away.
// The spacing in [1, 2), [2, 4) and [4, 8) is 2^-10, 2^-9 and 2^-8 in f16,
// and 2^-7, 2^-6 and 2^-5 in bf16. For example:
//   f16 iota*(1 + 2^-9): 1.001953125 prints as 1.002 (f32: 1.0019531),
//     0.00005 away, where 1.00 is 0.002 away. Doubled, 6.01171875 is 6.01.
//   bf16 iota*(1 + 2^-6): 1.015625 prints as 1.016, as 1.02 is 0.0044
//     away, just over 2^-8 (1.02 reads back as 1.0234375).
//   i32 iota*-300000000: doubled, -1800000000 needs all 32 bits; as an
//     unsigned integer it would be 2494967296.
//
// LARGEST fills 32752, 255 * 2^119 (1.6947656946257677e+38) and -2^30, and
// doubles them to the largest f16 (65504) and bf16 (255 * 2^120) and the
// smallest i32 (-2^31). A whole number in the fixed form keeps all its
// digits: 32752.0, though 32750 also reads back. The bf16 spacing is 2^119
// (6.6e+35) in [2^126, 2^127), so 1.695e+38 needs 4 digits: 1.69e+38 is
// 4.8e+35 away. Above 2^127 the spacing is 2^120, and 3.39e+38 needs 3.
//
// NAN checks that a NaN fill keeps its sign. The other RUN lines check that
// run-grid rejects values that the type cannot hold exactly: 0.1 and 65520
// (which rounds to infinity) in f16, iota past 2048 in f16 and past 256 in
// bf16, and 1.5 and -3000000000 in i32.
//
// Not checked: the sign of a doubled NaN. IEEE 754 does not fix the sign of
// a NaN result, so a GPU may give either.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib twice 1 4 'f16:4:iota*1.001953125' \
// RUN:     'bf16:4:iota*1.015625' 'i32:4:iota*-300000000' f16:4:fill=-1 \
// RUN:     bf16:4:fill=-1 i32:4:fill=-1 | FileCheck %s
// RUN: %run_grid %t.metallib twice 1 4 f16:4:fill=32752 \
// RUN:     bf16:4:fill=1.6947656946257677e+38 i32:4:fill=-1073741824 \
// RUN:     f16:4:fill=-1 bf16:4:fill=-1 i32:4:fill=-1 \
// RUN:     | FileCheck %s --check-prefix=LARGEST
// RUN: %run_grid %t.metallib twice 1 4 f16:4:fill=nan bf16:4:fill=-nan \
// RUN:     i32:4:fill=0 f16:4:fill=-1 bf16:4:fill=-1 i32:4:fill=-1 \
// RUN:     | FileCheck %s --check-prefix=NAN
// RUN: not %run_grid %t.metallib twice 1 4 f16:4:fill=0.1 2>&1 \
// RUN:     | FileCheck %s --check-prefix=TENTH
// RUN: not %run_grid %t.metallib twice 1 4 f16:4:fill=65520 2>&1 \
// RUN:     | FileCheck %s --check-prefix=OVERFLOW
// RUN: not %run_grid %t.metallib twice 1 4 f16:2050:iota 2>&1 \
// RUN:     | FileCheck %s --check-prefix=F16-IOTA
// RUN: not %run_grid %t.metallib twice 1 4 bf16:258:iota 2>&1 \
// RUN:     | FileCheck %s --check-prefix=BF16-IOTA
// RUN: not %run_grid %t.metallib twice 1 4 i32:4:fill=1.5 2>&1 \
// RUN:     | FileCheck %s --check-prefix=FRACTION
// RUN: not %run_grid %t.metallib twice 1 4 'i32:4:iota*-1000000000' 2>&1 \
// RUN:     | FileCheck %s --check-prefix=I32-RANGE

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @twice(%h: memref<4xf16>, %b: memref<4xbf16>, %n: memref<4xi32>,
                    %h2: memref<4xf16>, %b2: memref<4xbf16>,
                    %n2: memref<4xi32>) kernel {
      %t = gpu.thread_id x
      %two = arith.constant 2.0 : f32
      %x = memref.load %h[%t] : memref<4xf16>
      %xw = arith.extf %x : f16 to f32
      %x2 = arith.mulf %xw, %two : f32
      %xn = arith.truncf %x2 : f32 to f16
      memref.store %xn, %h2[%t] : memref<4xf16>
      %y = memref.load %b[%t] : memref<4xbf16>
      %yw = arith.extf %y : bf16 to f32
      %y2 = arith.mulf %yw, %two : f32
      %yn = arith.truncf %y2 : f32 to bf16
      memref.store %yn, %b2[%t] : memref<4xbf16>
      %z = memref.load %n[%t] : memref<4xi32>
      %z2 = arith.addi %z, %z : i32
      memref.store %z2, %n2[%t] : memref<4xi32>
      gpu.return
    }
  }
}

// CHECK:      arg0[0] = 0.0
// CHECK-NEXT: arg0[1] = 1.002
// CHECK-NEXT: arg0[2] = 2.004
// CHECK-NEXT: arg0[3] = 3.006
// CHECK-NEXT: arg1[0] = 0.0
// CHECK-NEXT: arg1[1] = 1.016
// CHECK-NEXT: arg1[2] = 2.03
// CHECK-NEXT: arg1[3] = 3.05
// CHECK-NEXT: arg2[0] = 0
// CHECK-NEXT: arg2[1] = -300000000
// CHECK-NEXT: arg2[2] = -600000000
// CHECK-NEXT: arg2[3] = -900000000
// CHECK-NEXT: arg3[0] = 0.0
// CHECK-NEXT: arg3[1] = 2.004
// CHECK-NEXT: arg3[2] = 4.008
// CHECK-NEXT: arg3[3] = 6.01
// CHECK-NEXT: arg4[0] = 0.0
// CHECK-NEXT: arg4[1] = 2.03
// CHECK-NEXT: arg4[2] = 4.06
// CHECK-NEXT: arg4[3] = 6.1
// CHECK-NEXT: arg5[0] = 0
// CHECK-NEXT: arg5[1] = -600000000
// CHECK-NEXT: arg5[2] = -1200000000
// CHECK-NEXT: arg5[3] = -1800000000

// LARGEST: arg0[3] = 32752.0
// LARGEST: arg1[3] = 1.695e+38
// LARGEST: arg2[3] = -1073741824
// LARGEST: arg3[3] = 65504.0
// LARGEST: arg4[3] = 3.39e+38
// LARGEST: arg5[3] = -2147483648

// NAN: arg0[3] = nan
// NAN: arg1[3] = -nan
// NAN: arg3[3] = {{-?}}nan
// NAN: arg4[3] = {{-?}}nan

// TENTH: error: element 0 of 'f16:4:fill=0.1' is 0.1, which f16 cannot hold exactly (nearest: 0.0999755859375)
// OVERFLOW: error: element 0 of 'f16:4:fill=65520' is 65520, which f16 cannot hold exactly (nearest: inf)
// F16-IOTA: error: element 2049 of 'f16:2050:iota' is 2049, which f16 cannot hold exactly (nearest: 2048)
// BF16-IOTA: error: element 257 of 'bf16:258:iota' is 257, which bf16 cannot hold exactly (nearest: 256)
// FRACTION: error: unknown i32 buffer initializer 'fill=1.5'
// I32-RANGE: error: element 3 of 'i32:4:iota*-1000000000' is -3000000000, which does not fit in i32
