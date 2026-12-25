// Checks arith.maxnumf and arith.minnumf on the GPU, in fast (the default),
// relaxed and safe math mode. Of a NaN and a number they give the number, of
// two NaNs NaN, and of +0.0 and -0.0 either zero. Cases 0 to 5 load their
// operands, so nothing folds, and cases 6 to 9 take one constant. Integers
// and half are checked only as printed MSL, in test/Target/MSL/.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=fast -c %t.metal -o %t.fast.air
// RUN: xcrun -sdk macosx metallib %t.fast.air -o %t.fast.metallib
// RUN: %run_grid %t.fast.metallib minmax 1 1 f32:2:iota f32:1:fill=nan \
// RUN:     f32:1:fill=-0 f32:10:fill=-1 f32:10:fill=-1 | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=relaxed -c %t.metal -o %t.relaxed.air
// RUN: xcrun -sdk macosx metallib %t.relaxed.air -o %t.relaxed.metallib
// RUN: %run_grid %t.relaxed.metallib minmax 1 1 f32:2:iota f32:1:fill=nan \
// RUN:     f32:1:fill=-0 f32:10:fill=-1 f32:10:fill=-1 | FileCheck %s
// RUN: xcrun -sdk macosx metal -fmetal-math-mode=safe -c %t.metal -o %t.safe.air
// RUN: xcrun -sdk macosx metallib %t.safe.air -o %t.safe.metallib
// RUN: %run_grid %t.safe.metallib minmax 1 1 f32:2:iota f32:1:fill=nan \
// RUN:     f32:1:fill=-0 f32:10:fill=-1 f32:10:fill=-1 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @minmax(%in: memref<2xf32>, %nan: memref<1xf32>,
                     %negzero: memref<1xf32>, %max: memref<10xf32>,
                     %min: memref<10xf32>) kernel {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c5 = arith.constant 5 : index
      %c6 = arith.constant 6 : index
      %c7 = arith.constant 7 : index
      %c8 = arith.constant 8 : index
      %c9 = arith.constant 9 : index
      %nan_constant = arith.constant 0x7FC00000 : f32
      %zero_constant = arith.constant 0.0 : f32
      %zero = memref.load %in[%c0] : memref<2xf32>
      %one = memref.load %in[%c1] : memref<2xf32>
      %n = memref.load %nan[%c0] : memref<1xf32>
      %nz = memref.load %negzero[%c0] : memref<1xf32>

      %max0 = arith.maxnumf %one, %zero : f32
      memref.store %max0, %max[%c0] : memref<10xf32>
      %max1 = arith.maxnumf %n, %one : f32
      memref.store %max1, %max[%c1] : memref<10xf32>
      %max2 = arith.maxnumf %one, %n : f32
      memref.store %max2, %max[%c2] : memref<10xf32>
      %max3 = arith.maxnumf %n, %n : f32
      memref.store %max3, %max[%c3] : memref<10xf32>
      %max4 = arith.maxnumf %zero, %nz : f32
      memref.store %max4, %max[%c4] : memref<10xf32>
      %max5 = arith.maxnumf %nz, %zero : f32
      memref.store %max5, %max[%c5] : memref<10xf32>
      %max6 = arith.maxnumf %nan_constant, %one : f32
      memref.store %max6, %max[%c6] : memref<10xf32>
      %max7 = arith.maxnumf %one, %nan_constant : f32
      memref.store %max7, %max[%c7] : memref<10xf32>
      %max8 = arith.maxnumf %zero_constant, %nz : f32
      memref.store %max8, %max[%c8] : memref<10xf32>
      %max9 = arith.maxnumf %nz, %zero_constant : f32
      memref.store %max9, %max[%c9] : memref<10xf32>

      %min0 = arith.minnumf %one, %zero : f32
      memref.store %min0, %min[%c0] : memref<10xf32>
      %min1 = arith.minnumf %n, %one : f32
      memref.store %min1, %min[%c1] : memref<10xf32>
      %min2 = arith.minnumf %one, %n : f32
      memref.store %min2, %min[%c2] : memref<10xf32>
      %min3 = arith.minnumf %n, %n : f32
      memref.store %min3, %min[%c3] : memref<10xf32>
      %min4 = arith.minnumf %zero, %nz : f32
      memref.store %min4, %min[%c4] : memref<10xf32>
      %min5 = arith.minnumf %nz, %zero : f32
      memref.store %min5, %min[%c5] : memref<10xf32>
      %min6 = arith.minnumf %nan_constant, %one : f32
      memref.store %min6, %min[%c6] : memref<10xf32>
      %min7 = arith.minnumf %one, %nan_constant : f32
      memref.store %min7, %min[%c7] : memref<10xf32>
      %min8 = arith.minnumf %zero_constant, %nz : f32
      memref.store %min8, %min[%c8] : memref<10xf32>
      %min9 = arith.minnumf %nz, %zero_constant : f32
      memref.store %min9, %min[%c9] : memref<10xf32>
      gpu.return
    }
  }
}

// arg3 holds the maxima and arg4 the minima.
// CHECK:      arg3[0] = 1.0
// CHECK-NEXT: arg3[1] = 1.0
// CHECK-NEXT: arg3[2] = 1.0
// CHECK-NEXT: arg3[3] = {{-?}}nan
// CHECK-NEXT: arg3[4] = {{-?}}0.0
// CHECK-NEXT: arg3[5] = {{-?}}0.0
// CHECK-NEXT: arg3[6] = 1.0
// CHECK-NEXT: arg3[7] = 1.0
// CHECK-NEXT: arg3[8] = {{-?}}0.0
// CHECK-NEXT: arg3[9] = {{-?}}0.0
// CHECK-NEXT: arg4[0] = 0.0
// CHECK-NEXT: arg4[1] = 1.0
// CHECK-NEXT: arg4[2] = 1.0
// CHECK-NEXT: arg4[3] = {{-?}}nan
// CHECK-NEXT: arg4[4] = {{-?}}0.0
// CHECK-NEXT: arg4[5] = {{-?}}0.0
// CHECK-NEXT: arg4[6] = 1.0
// CHECK-NEXT: arg4[7] = 1.0
// CHECK-NEXT: arg4[8] = {{-?}}0.0
// CHECK-NEXT: arg4[9] = {{-?}}0.0
