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
