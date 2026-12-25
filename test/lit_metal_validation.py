"""The lit test format of a run under Metal's shader validation.

lit.cfg.py imports it from this file, so that lit's worker processes can
import it too.
"""

import collections
import re

import lit.formats
import lit.Test

# Kernels of PyTorch itself. Their reports do not fail a test, since this
# project does not compile them.
TORCH_KERNELS = {"mmul_kernel_a16_bfloat_bfloat_float"}

REPORT = "Invalid Metal usage:"
KERNEL = re.compile(r'executing compute function: "([^"]*)"')


class MetalValidationTest(lit.formats.ShTest):
    """Fails a test that passes, but whose stderr, as lit captured it, has a
    shader validation report from a kernel outside TORCH_KERNELS.

    A report is the line 'Invalid Metal usage: <access>, executing compute
    function: "<kernel>"'. A report without a kernel name also fails the test.
    A report never reaches lit when a RUN line redirects stderr, as with 2>&1
    into FileCheck.
    """

    def execute(self, test, lit_config):
        result = super().execute(test, lit_config)
        if result.code != lit.Test.PASS:
            return result
        reports = collections.Counter()
        for line in result.output.splitlines():
            if REPORT in line:
                match = KERNEL.search(line)
                reports[match.group(1) if match else "<no kernel name>"] += 1
        ours = {k: n for k, n in sorted(reports.items()) if k not in TORCH_KERNELS}
        if not ours:
            return result
        listed = ", ".join(f"{kernel}: {n}" for kernel, n in ours.items())
        return lit.Test.Result(
            lit.Test.FAIL,
            result.output + f"error: shader validation reports by kernel: {listed}\n")
