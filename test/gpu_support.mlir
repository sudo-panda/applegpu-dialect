// Checks when lit runs the tests that need a GPU (lit's gpu feature): only
// when the Metal toolchain works, and never with -D applegpu_gpu=0. Each run
// takes one such test with --no-execute, so lit reports it as unsupported or
// as passed, without running it.

// -D applegpu_gpu=0 turns the feature off on every machine.
// RUN: %lit --no-execute -D applegpu_gpu=0 \
// RUN:   %applegpu_test_dir/Integration/scf_if_run.mlir | FileCheck %s --check-prefix=OFF

// Without it, the feature follows the Metal toolchain.
// RUN: %if metal %{ %lit --no-execute %applegpu_test_dir/Integration/scf_if_run.mlir \
// RUN:   | FileCheck %s --check-prefix=ON %}
// RUN: %if !metal %{ %lit --no-execute %applegpu_test_dir/Integration/scf_if_run.mlir \
// RUN:   | FileCheck %s --check-prefix=OFF %}

// The {{:}} keeps lit from reading the line as its own UNSUPPORTED directive.
// OFF: UNSUPPORTED{{:}} APPLEGPU :: Integration/scf_if_run.mlir
// ON: PASS: APPLEGPU :: Integration/scf_if_run.mlir
