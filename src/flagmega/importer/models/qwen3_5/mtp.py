# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One Qwen3.5 NextN step; uses the dense full-attention decoder dataflow.

The returned hidden state follows llama.cpp qwen35's post-head-norm h_nextn
contract. It and the independently owned MTP KV state feed the next draft step.
This semantic importer does not add batched verification to the target model.
"""
from flagmega.importer.models.qwen3_5.dense import Qwen35DenseImporter


class Qwen35MTPImporter(Qwen35DenseImporter):
    def __init__(self, checkpoint, *, revision=None, block_size=256, num_blocks=16, hidden_lanes=1,
                 num_tokens=1, kv_sync=False):
        super().__init__(checkpoint, revision=revision, block_size=block_size,
                         num_blocks=num_blocks, _fixed_tokens=num_tokens, _mtp=True, _mtp_kv_sync=kv_sync,
                         _mtp_hidden_lanes=hidden_lanes)


def import_qwen35_mtp(checkpoint, **options):
    return Qwen35MTPImporter(checkpoint, **options).import_module()
