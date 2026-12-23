// Checks the JSON that --mlir-to-msl-metadata prints for each kernel: its
// threads per threadgroup, its threadgroup memory, and the slot, name, kind
// and type of each argument. The MSL RUN line shows that the MSL signature
// puts each argument in the same slot.
// RUN: applegpu-translate %s --mlir-to-msl-metadata -split-input-file -verify-diagnostics | FileCheck %s
// RUN: applegpu-translate %s --mlir-to-msl -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=MSL

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // Each argument takes the slot of its position. Its name comes from its
    // name location, as Triton gives it, and is null without one. index is
    // i32, its width in MSL. The threadgroup memory rounds 33 bytes and 40
    // bytes each up to 64, the 32-byte alignment of each array.
    gpu.func @add(%x: !applegpu.ptr<f32, device> loc("x_ptr"),
                  %out: memref<?xbf16> loc("out"),
                  %n: i32 loc("n"), %i: index) kernel
        attributes {known_block_size = array<i32: 128, 1, 1>} {
      %bytes = applegpu.threadgroup_alloc 33 : !applegpu.ptr<i8, threadgroup>
      %floats = applegpu.threadgroup_alloc 10 : !applegpu.ptr<f32, threadgroup>
      gpu.return
    }
    // CHECK:      {
    // CHECK-NEXT:   "kernels": [
    // CHECK-NEXT:     {
    // CHECK-NEXT:       "name": "add",
    // CHECK-NEXT:       "threads_per_threadgroup": [
    // CHECK-NEXT:         128,
    // CHECK-NEXT:         1,
    // CHECK-NEXT:         1
    // CHECK-NEXT:       ],
    // CHECK-NEXT:       "threadgroup_memory_bytes": 128,
    // CHECK-NEXT:       "arguments": [
    // CHECK-NEXT:         {
    // CHECK-NEXT:           "slot": 0,
    // CHECK-NEXT:           "name": "x_ptr",
    // CHECK-NEXT:           "kind": "buffer",
    // CHECK-NEXT:           "type": "f32"
    // CHECK-NEXT:         },
    // CHECK-NEXT:         {
    // CHECK-NEXT:           "slot": 1,
    // CHECK-NEXT:           "name": "out",
    // CHECK-NEXT:           "kind": "buffer",
    // CHECK-NEXT:           "type": "bf16"
    // CHECK-NEXT:         },
    // CHECK-NEXT:         {
    // CHECK-NEXT:           "slot": 2,
    // CHECK-NEXT:           "name": "n",
    // CHECK-NEXT:           "kind": "scalar",
    // CHECK-NEXT:           "type": "i32"
    // CHECK-NEXT:         },
    // CHECK-NEXT:         {
    // CHECK-NEXT:           "slot": 3,
    // CHECK-NEXT:           "name": null,
    // CHECK-NEXT:           "kind": "scalar",
    // CHECK-NEXT:           "type": "i32"
    // CHECK-NEXT:         }
    // CHECK-NEXT:       ]
    // CHECK-NEXT:     },

    // MSL-LABEL: kernel void add(
    // MSL-NEXT: device float* buf0 {{\[\[}}buffer(0)]],
    // MSL-NEXT: device bfloat* buf1 {{\[\[}}buffer(1)]],
    // MSL-NEXT: constant uint& arg2 {{\[\[}}buffer(2)]],
    // MSL-NEXT: constant uint& arg3 {{\[\[}}buffer(3)]],

    // A function that is not a kernel gets no entry.
    gpu.func @helper() {
      gpu.return
    }

    // Without known_block_size the threads are null. Without
    // applegpu.threadgroup_alloc the threadgroup memory is 0.
    gpu.func @empty() kernel {
      gpu.return
    }
    // CHECK-NEXT:     {
    // CHECK-NEXT:       "name": "empty",
    // CHECK-NEXT:       "threads_per_threadgroup": null,
    // CHECK-NEXT:       "threadgroup_memory_bytes": 0,
    // CHECK-NEXT:       "arguments": []
    // CHECK-NEXT:     }
    // CHECK-NEXT:   ]
    // CHECK-NEXT: }
  }
}

// -----

// Fails, as the MSL signature does, on an argument that MSL has no type for.
// Nothing is printed for the module.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @takes_f32(%x: f32) kernel {
      gpu.return
    }
    // expected-error @+1 {{unsupported kernel argument type 'f64'}}
    gpu.func @takes_f64(%x: f64) kernel {
      gpu.return
    }
  }
}
// CHECK-NOT: takes_f32

// -----

// 31 arguments fill Metal's 31 [[buffer(i)]] slots: the last one takes slot
// 30.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @most_arguments(
        %a0: i32, %a1: i32, %a2: i32, %a3: i32, %a4: i32, %a5: i32, %a6: i32, %a7: i32,
        %a8: i32, %a9: i32, %a10: i32, %a11: i32, %a12: i32, %a13: i32, %a14: i32, %a15: i32,
        %a16: i32, %a17: i32, %a18: i32, %a19: i32, %a20: i32, %a21: i32, %a22: i32, %a23: i32,
        %a24: i32, %a25: i32, %a26: i32, %a27: i32, %a28: i32, %a29: i32, %a30: i32) kernel {
      gpu.return
    }
    // CHECK:      "name": "most_arguments",
    // CHECK:      "slot": 30,
    // CHECK-NEXT: "name": null,
    // CHECK-NEXT: "kind": "scalar",
    // CHECK-NEXT: "type": "i32"
    // CHECK-NEXT: }
    // CHECK-NEXT: ]
  }
}

// -----

// Fails, as the MSL signature does, on 32 arguments, one more than the
// slots. Nothing is printed for the module.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{kernel needs 32 buffer slots, one for each argument, but Metal has only 31}}
    gpu.func @too_many_arguments(
        %a0: i32, %a1: i32, %a2: i32, %a3: i32, %a4: i32, %a5: i32, %a6: i32, %a7: i32,
        %a8: i32, %a9: i32, %a10: i32, %a11: i32, %a12: i32, %a13: i32, %a14: i32, %a15: i32,
        %a16: i32, %a17: i32, %a18: i32, %a19: i32, %a20: i32, %a21: i32, %a22: i32, %a23: i32,
        %a24: i32, %a25: i32, %a26: i32, %a27: i32, %a28: i32, %a29: i32, %a30: i32, %a31: i32) kernel {
      gpu.return
    }
  }
}
// CHECK-NOT: too_many_arguments
