// Checks each stage of test/runners/triton_to_ttgir.py --emit on vector add,
// compiled in Triton's process with the plugin. Each stage must equal what
// applegpu-opt and applegpu-translate give for the same IR, since the plugin
// runs the same code.

// applegpu: the per-thread IR of convert_triton_to_applegpu, which
// applegpu-opt verifies. n is not known to be a multiple of 16, so the mask
// can change within a thread's 4 elements, and each is loaded and stored
// alone.
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --emit applegpu > %t.mlir
// RUN: FileCheck %s --check-prefix=IR < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null
// IR: gpu.func @add_kernel(%x_ptr: !applegpu.ptr<f32, device>{{.*}}, %y_ptr: !applegpu.ptr<f32, device>{{.*}}, %out_ptr: !applegpu.ptr<f32, device>{{.*}}, %n: i32{{.*}}) kernel attributes {known_block_size = array<i32: 128, 1, 1>}
// IR-COUNT-8: applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// IR-COUNT-4: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, device>
// IR-NOT: vector<

// msl: the MSL of apple_emit_msl, which applegpu-translate prints from that
// IR.
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --emit msl > %t.metal
// RUN: FileCheck %s --check-prefix=MSL < %t.metal
// RUN: applegpu-translate --mlir-to-msl %t.mlir | diff %t.metal -
// MSL: kernel void add_kernel(
// MSL-NEXT: device float* buf0 {{\[\[}}buffer(0)]],
// MSL-NEXT: device float* buf1 {{\[\[}}buffer(1)]],
// MSL-NEXT: device float* buf2 {{\[\[}}buffer(2)]],
// MSL-NEXT: constant uint& arg3 {{\[\[}}buffer(3)]],
// MSL-NOT: float4

// metadata: the JSON of apple_emit_msl, which applegpu-translate also prints
// from that IR. It gives each argument the slot that the MSL gives it, and
// the name that Triton gives it. 4 SIMD-groups of 32 threads are 128 threads
// per threadgroup. Vector add uses no threadgroup memory.
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --emit metadata > %t.json
// RUN: FileCheck %s --check-prefix=META < %t.json
// RUN: applegpu-translate --mlir-to-msl-metadata %t.mlir | diff %t.json -
// META:      "name": "add_kernel",
// META-NEXT: "threads_per_threadgroup": [
// META-NEXT:   128,
// META-NEXT:   1,
// META-NEXT:   1
// META-NEXT: ],
// META-NEXT: "threadgroup_memory_bytes": 0,
// META:      "slot": 0,
// META-NEXT: "name": "x_ptr",
// META-NEXT: "kind": "buffer",
// META-NEXT: "type": "f32"
// META:      "slot": 3,
// META-NEXT: "name": "n",
// META-NEXT: "kind": "scalar",
// META-NEXT: "type": "i32"

// With n a multiple of 16, the mask is the same for a thread's 4 elements,
// so each access is one float4.
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --divisible n --emit msl | FileCheck %s --check-prefix=VEC
// VEC: kernel void add_kernel(
// VEC-COUNT-2: float4 {{v[0-9]+}} = *(device float4*){{v[0-9]+}};
// VEC: *(device float4*){{v[0-9]+}} = {{v[0-9]+}};
