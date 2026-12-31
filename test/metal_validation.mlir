// Checks what lit -D applegpu_metal_validation does to a GPU test whose
// kernel reads past the end of a buffer: =shader fails it, =api and no value
// pass it, and any other value stops lit. Each run takes
// Integration/Inputs/out_of_bounds_run.mlir, which lit does not run by
// itself, since it skips each Inputs folder.
// REQUIRES: gpu

// Without the parameter, nothing checks the read, and the CHECK lines of the
// test skip its result.
// RUN: %lit -v %applegpu_test_dir/Integration/Inputs/out_of_bounds_run.mlir \
// RUN:   | FileCheck %s --check-prefix=OFF
// OFF: PASS: APPLEGPU :: Integration/Inputs/out_of_bounds_run.mlir

// With =shader, the shader validation reports the read of thread 63, at byte
// 256 of the 256-byte input. lit then fails the test, though its CHECK lines
// pass. An output_limit of 10 characters would hide the report, so this also
// checks that lit keeps the whole stderr.
// RUN: not %lit -v -D applegpu_metal_validation=shader -D output_limit=10 \
// RUN:   %applegpu_test_dir/Integration/Inputs/out_of_bounds_run.mlir \
// RUN:   | FileCheck %s --check-prefix=SHADER
// SHADER: FAIL: APPLEGPU :: Integration/Inputs/out_of_bounds_run.mlir
// SHADER: Metal GPU Validation Enabled
// SHADER: Invalid Metal usage: Invalid load in 'device' or 'constant' address space at offset 256, executing compute function: "read_next"
// SHADER: error: shader validation reports by kernel: read_next: 1

// With =api, the API validation is on. It does not check the accesses of a
// kernel, so the test passes. -a prints the output of the passing test.
// RUN: %lit -a -D applegpu_metal_validation=api \
// RUN:   %applegpu_test_dir/Integration/Inputs/out_of_bounds_run.mlir \
// RUN:   | FileCheck %s --check-prefix=API
// API: PASS: APPLEGPU :: Integration/Inputs/out_of_bounds_run.mlir
// API: Metal API Validation Enabled

// Any other value stops lit.
// RUN: not %lit -D applegpu_metal_validation=1 \
// RUN:   %applegpu_test_dir/Integration/Inputs/out_of_bounds_run.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD
// BAD: fatal: applegpu_metal_validation must be shader or api, not '1'
