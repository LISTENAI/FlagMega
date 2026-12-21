# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.alias import AliasKind
from flagmega.ir.schemas.pinned_readonly import extract_pinned_readonly_plan
from flagmega.ir.types.chip_sharding import ChipShardingSignature, chip_sharding_signature
from flagmega.options import CompileOptions
from flagmega.passes.core.constants import freeze_constant_islands
from flagmega.passes.core.shape_bucket import refine_shape_bucket
from flagmega.passes.distributed.pass_driver import AutoDistributedPass, extract_constant_chip_sbps
from flagmega.passes.tir.bufferize.plan_builder import BufferizationOptions
from flagmega.passes.tir.bufferize.policy import FttBufferizationPolicy
from tests.artifacts.test_multi_bucket_artifact_v3 import imported_model


def test_single_chip_bucket_views_share_pinned_readonly_bytes():
    module = imported_model()
    declaration = dict(module.metadata["shape_bucket"])
    declaration["buckets"] = ({"id": "decode", "ranges": {"tokens": (1, 1)}},
                              {"id": "range", "ranges": {"tokens": (2, 64)}})
    compiler = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton"))
    compiled = compiler.compile_buckets(replace(module, metadata={**module.metadata, "shape_bucket": declaration}))
    first, second = [ir.verify_buffer_plan(bucket.module) for bucket in compiled.buckets]

    def weight_view(plan):
        view, = [b for b in plan.buffers if b.alias_of == "lookup.packed_weight"]
        assert view.alias.kind is AliasKind.VIEW
        assert view.distributed_storage_kind is ir.DistributedBufferStorageKind.CANONICAL_GLOBAL
        assert view.mem_span.must_alias(plan.buffer_map["lookup.packed_weight"].mem_span)
        return view

    left, right = weight_view(first), weight_view(second)
    assert left.distributed_type.axis_policies != right.distributed_type.axis_policies
    assert chip_sharding_signature(left.distributed_type) == chip_sharding_signature(right.distributed_type)
    assert left.offset == right.offset
    assert all(not signature.mesh for signature in compiled.locked_constant_chip_sbps.values())
    assert second.workspace_bytes > first.workspace_bytes


@pytest.mark.parametrize("chips", [2, 4])
def test_chip_split_lock_and_pinned_plan(chips):
    mesh = ir.Placement((chips, 2), "cx", "cb")
    tensor = ir.tensor_type("bfloat16", (128, 64))
    chip_split = ir.SBP.split_contiguous((0,))
    broadcast = ir.SBP.broadcast()
    weight_type = ir.DistributedType(tensor, (chip_split, broadcast), mesh)
    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True,
        "buckets": [{"id": "decode", "ranges": {"tokens": [1, 1]}},
                    {"id": "range", "ranges": {"tokens": [2, 64]}}],
    }
    compiler = Compiler(CompileOptions(target="nvidia-sm120", placement=mesh))
    builder = ir.IRBuilder(dialect="high_level", stage="packed", metadata={"shape_bucket": declaration})
    weight = builder.weight("weight", weight_type, source="checkpoint", key="w", id="weight")
    ids = builder.var("ids", ir.tensor_type("int32", (ir.DimVar("tokens", 1, 64),)), id="ids")
    builder.function("main", (ids,), (ids, weight))
    source = builder.build(entry="main")

    anchor_input = freeze_constant_islands(refine_shape_bucket(source, bucket="range"))
    other_input = freeze_constant_islands(refine_shape_bucket(source, bucket="decode"))
    anchor = AutoDistributedPass.run(anchor_input, compiler.target)
    locks = extract_constant_chip_sbps(anchor)
    assert locks == {"weight": chip_sharding_signature(weight_type)}
    assert locks["weight"].mesh == (("c", chips),)
    other = AutoDistributedPass.run(other_input, compiler.target, locked_constant_chip_sbps=locks)
    assert extract_constant_chip_sbps(other) == locks
    with pytest.raises(IRVerificationError, match="locked chip SBP"):
        AutoDistributedPass.run(other_input, compiler.target,
                                locked_constant_chip_sbps={"weight": ChipShardingSignature()})

    # Exercise the actual per-chip storage with two different block views.
    options = replace(BufferizationOptions.generic(), rdata_chip_sharding=True)
    base_policy = FttBufferizationPolicy(options)

    def with_view(module, policies):
        view_type = ir.DistributedType(tensor, policies, mesh)
        assert chip_sharding_signature(view_type) == locks["weight"]
        node = ir.Node("view", "distributed.sharded_view", ("weight",), view_type, {"new_type": view_type})
        return replace(module, stage="selected_tir", dialect="tir", nodes=(*module.nodes, node),
                       functions=(replace(module.functions[0], outputs=("ids", "view")),),
                       metadata={**module.metadata, "launch_contract": {"grid_mesh": mesh.to_data()}})

    wide = with_view(anchor, (chip_split, ir.SBP.split_contiguous((1,))))
    narrow = with_view(other, (ir.SBP.split(chip_split.stages[0], ir.SplitStage.contiguous((1,))), broadcast))
    anchor_plan = extract_pinned_readonly_plan(base_policy.bufferize(wide))
    planned = FttBufferizationPolicy(replace(options, pinned_readonly_plan=anchor_plan)).bufferize(narrow)
    pinned = extract_pinned_readonly_plan(planned)
    assert pinned == anchor_plan
    owner, = pinned.owners
    assert owner.storage_kind is ir.DistributedBufferStorageKind.COMPACT_PER_CHIP
    assert owner.buffer.nbytes == 128 * 64 * 2 // chips
    plan = ir.verify_buffer_plan(planned)
    assert plan.buffer_map["view"].mem_span.must_alias(plan.buffer_map["weight"].mem_span)

    bad_owner = replace(owner, buffer=replace(owner.buffer, weight_key="other"))
    bad_plan = replace(pinned, owners=(bad_owner,))
    with pytest.raises(IRVerificationError, match="Pinned readonly layout"):
        FttBufferizationPolicy(replace(options, pinned_readonly_plan=bad_plan)).bufferize(narrow)
