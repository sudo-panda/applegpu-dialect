// Checks that convert-triton-to-applegpu converts a kernel that returns
// early. The pass first lifts each tt.func's cf.cond_br and cf.br to scf.if,
// so each early return shows as an scf.if, converted as any other. The
// canonicalizer runs after the pass, as in triton_to_ttgir.py. Only the
// per-thread IR is checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu --canonicalize > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// The kernel of test/Integration/Triton/early_return.py, as
// triton_to_ttgir.py gives it with BLOCK = 128 and 4 warps. Both cf.cond_br
// go to the one tt.return block, so each becomes an scf.if with an empty
// then region, the second inside the else region of the first. The barrier
// stays in the inner else region, with the partial sums' stores and loads.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "apple:m1", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @early_return_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32, %skip: i32) {
    %c128_i32 = arith.constant 128 : i32
    %c128_f32 = arith.constant 1.280000e+02 : f32
    %pid = tt.get_program_id x : i32
    %past_end = arith.cmpi sge, %pid, %n : i32
    cf.cond_br %past_end, ^return, ^load
  ^return:
    tt.return
  ^load:
    %start = arith.muli %pid, %c128_i32 : i32
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %starts = tt.splat %start : i32 -> tensor<128xi32, #blocked>
    %offsets = arith.addi %starts, %range : tensor<128xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %v = tt.load %xp : tensor<128x!tt.ptr<f32>, #blocked>
    %skipped = arith.cmpi eq, %pid, %skip : i32
    cf.cond_br %skipped, ^return, ^store
  ^store:
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %sum = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128xf32, #blocked>) -> f32
    %mean = arith.divf %sum, %c128_f32 : f32
    %means = tt.splat %mean : f32 -> tensor<128xf32, #blocked>
    %result = arith.subf %v, %means : tensor<128xf32, #blocked>
    tt.store %op, %result : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @early_return_kernel
// CHECK-SAME: (%{{.*}}: !applegpu.ptr<f32, device>, %{{.*}}: !applegpu.ptr<f32, device>, %[[N:.*]]: i32, %[[SKIP:.*]]: i32)
// CHECK:      %[[MEMORY:.*]] = applegpu.threadgroup_alloc 16 : !applegpu.ptr<i8, threadgroup>
// CHECK:      %[[PID:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK-NEXT: %[[PAST_END:.*]] = arith.cmpi sge, %[[PID]], %[[N]] : i32
// CHECK-NEXT: scf.if %[[PAST_END]] {
// CHECK-NEXT: } else {
// CHECK:        %[[X:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT:   %[[SKIPPED:.*]] = arith.cmpi eq, %[[PID]], %[[SKIP]] : i32
// CHECK-NEXT:   scf.if %[[SKIPPED]] {
// CHECK-NEXT:   } else {
// CHECK:          applegpu.ptr_cast %[[MEMORY]]
// CHECK:          gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK:          %[[Y:.*]] = arith.subf %[[X]], %{{.*}} : f32
// CHECK-NEXT:     applegpu.store %[[Y]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK-NEXT: gpu.return

// -----

// A tensor carried through a block argument, as Triton's inliner leaves a
// helper that returns early (`if c: return x + 1.0`, then
// `return x * 2.0`). The block argument becomes the scf.if's result: 4
// floats, one for each register of the thread, in register order.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "apple:m1", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @helper_return(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %twos = arith.constant dense<2.000000e+00> : tensor<512xf32, #blocked>
    %ones = arith.constant dense<1.000000e+00> : tensor<512xf32, #blocked>
    %c512_i32 = arith.constant 512 : i32
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %c512_i32 : i32
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %starts = tt.splat %start : i32 -> tensor<512xi32, #blocked>
    %offsets = arith.addi %starts, %range : tensor<512xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %v = tt.load %xp : tensor<512x!tt.ptr<f32>, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %c = arith.cmpi sge, %pid, %n : i32
    cf.cond_br %c, ^plus_one, ^times_two
  ^plus_one:
    %a = arith.addf %v, %ones : tensor<512xf32, #blocked>
    cf.br ^store(%a : tensor<512xf32, #blocked>)
  ^times_two:
    %m = arith.mulf %v, %twos : tensor<512xf32, #blocked>
    cf.br ^store(%m : tensor<512xf32, #blocked>)
  ^store(%r: tensor<512xf32, #blocked>):
    tt.store %op, %r : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @helper_return
// CHECK:      %[[V:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> vector<4xf32>
// CHECK-NEXT: %[[V0:.*]] = vector.extract %[[V]][0] : f32 from vector<4xf32>
// CHECK-NEXT: %[[V1:.*]] = vector.extract %[[V]][1] : f32 from vector<4xf32>
// CHECK-NEXT: %[[V2:.*]] = vector.extract %[[V]][2] : f32 from vector<4xf32>
// CHECK-NEXT: %[[V3:.*]] = vector.extract %[[V]][3] : f32 from vector<4xf32>
// CHECK:      %[[R:.*]]:4 = scf.if %{{.*}} -> (f32, f32, f32, f32) {
// CHECK-NEXT:   %[[A0:.*]] = arith.addf %[[V0]], %[[ONE:.*]] : f32
// CHECK-NEXT:   %[[A1:.*]] = arith.addf %[[V1]], %[[ONE]] : f32
// CHECK-NEXT:   %[[A2:.*]] = arith.addf %[[V2]], %[[ONE]] : f32
// CHECK-NEXT:   %[[A3:.*]] = arith.addf %[[V3]], %[[ONE]] : f32
// CHECK-NEXT:   scf.yield %[[A0]], %[[A1]], %[[A2]], %[[A3]] : f32, f32, f32, f32
// CHECK-NEXT: } else {
// CHECK-NEXT:   %[[D0:.*]] = arith.mulf %[[V0]], %[[TWO:.*]] : f32
// CHECK-NEXT:   %[[D1:.*]] = arith.mulf %[[V1]], %[[TWO]] : f32
// CHECK-NEXT:   %[[D2:.*]] = arith.mulf %[[V2]], %[[TWO]] : f32
// CHECK-NEXT:   %[[D3:.*]] = arith.mulf %[[V3]], %[[TWO]] : f32
// CHECK-NEXT:   scf.yield %[[D0]], %[[D1]], %[[D2]], %[[D3]] : f32, f32, f32, f32
// CHECK-NEXT: }
// CHECK-NEXT: %[[W:.*]] = vector.from_elements %[[R]]#0, %[[R]]#1, %[[R]]#2, %[[R]]#3 : vector<4xf32>
// CHECK-NEXT: applegpu.store %[[W]], %{{.*}} : vector<4xf32>, !applegpu.ptr<f32, device>
// CHECK-NEXT: gpu.return
