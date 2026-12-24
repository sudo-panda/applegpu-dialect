# Checks that vLLM's BlockTables, with the platform's pointer tables of GPU
# addresses, writes, gathers and maps block tables on MPS tensors as a torch
# reference does, in every element. Its three kernels read each group's table
# through a pointer table: _apply_write_kernel with two KV-cache groups,
# _gather_block_tables_kernel and _compute_slot_mappings_kernel.
#
# Group 0 has blocks of 16 tokens. Group 1 has blocks of 32 tokens and no
# slot mapping, so each of its slots is PAD_SLOT_ID (-1). Each expected value
# follows vLLM's rule: a token's slot is its block * block size + its offset
# in the block, and each gathered row holds the request's blocks, then zeros.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, vllm, mps, vllm-applegpu
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=applegpu %triton_python %s | FileCheck %s

import sys

import torch
from vllm.v1.worker.gpu.block_table import BlockTables

from triton_applegpu.vllm_plugin import worker

worker.install()

BLOCK_SIZES = [16, 32]
WIDTHS = [8, 4]
# The blocks of each request state, one list per group.
BLOCKS = {0: ([5, 9, 2], [7, 1]), 1: ([4, 6], [8]), 2: ([11], [3])}

tables = BlockTables(BLOCK_SIZES, max_num_reqs=4, max_num_batched_tokens=64,
                     max_num_blocks_per_group=WIDTHS, device=torch.device("mps"),
                     slot_mapping_enabled=[True, False])


def report(label, ok):
    print(f"{label}: {'ok' if ok else 'FAIL'}")
    return ok


def padded(blocks, width):
    return blocks + [0] * (width - len(blocks))


# Each request state's blocks go to its row of each group's table.
for state, blocks in BLOCKS.items():
    tables.append_block_ids(state, blocks, overwrite=False)
tables.apply_staged_writes()
ok = report("write", all(
    tables.block_tables[g].gpu[state].cpu().tolist() == padded(BLOCKS[state][g], WIDTHS[g])
    for g in range(2) for state in BLOCKS))
# CHECK: write: ok

# A batch of states 2 and 0, padded to 3 rows: the padding row is all zeros.
idx_mapping = torch.tensor([2, 0], dtype=torch.int64, device="mps")
gathered = tables.gather_block_tables(idx_mapping, num_reqs_padded=3)
ok &= report("gather", all(
    gathered[g].cpu().tolist() == [padded(BLOCKS[2][g], WIDTHS[g]),
                                   padded(BLOCKS[0][g], WIDTHS[g]), [0] * WIDTHS[g]]
    for g in range(2)))
# CHECK: gather: ok

# State 2 has 3 new tokens at positions 0 to 2, in its block 11. State 0 has
# 5 at positions 20 to 24, in its second block, 9. Tokens 8 and 9 are
# padding, so their slots are -1.
query_start_loc = torch.tensor([0, 3, 8], dtype=torch.int32, device="mps")
positions = torch.zeros(64, dtype=torch.int64)
positions[:3] = torch.arange(3)
positions[3:8] = torch.arange(20, 25)
slots = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions.to("mps"),
                                     num_tokens_padded=10).cpu()
expected = [11 * 16 + p for p in range(3)] + [9 * 16 + p % 16 for p in range(20, 25)] + [-1, -1]
ok &= report("slots", slots[0].tolist() == expected and slots[1].tolist() == [-1] * 10)
# CHECK: slots: ok

sys.exit(0 if ok else 1)
