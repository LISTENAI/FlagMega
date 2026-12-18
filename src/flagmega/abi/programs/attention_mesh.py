# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution mesh for context-sharded decode attention."""

from flagmega.ir.schemas.execution_mesh import ExecutionMesh

ATTENTION_HEADS = 16

CONTEXT_SHARDS = 2

HEAD_DIM = 256

ATTENTION_MESH = ExecutionMesh.fixed((CONTEXT_SHARDS, ATTENTION_HEADS), axes=("b0", "block_task"))
