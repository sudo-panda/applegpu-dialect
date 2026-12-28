# Checks the number of compute units that vLLM gets from the platform. It must
# equal the number of GPU cores that macOS lists in its IO registry, which does
# not go through PyTorch.
#
# REQUIRES: tritonite, vllm, mps, vllm-tritonite
# RUN: env VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import re
import subprocess

from vllm.utils.platform_utils import num_compute_units

registry = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True,
                          text=True, check=True).stdout
cores = int(re.search(r'"gpu-core-count" = (\d+)', registry)[1])

# CHECK: equal: True
print("equal:", num_compute_units() == cores)
