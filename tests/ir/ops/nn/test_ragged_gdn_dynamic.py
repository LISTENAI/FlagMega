# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig


def test_gdn_slot_pool():
    config = GatedDeltaNetStateConfig(2, 1, 2, 8, 8, 3, 16, max_state_slots=8, max_num_seqs=4)
    fields = dict(config.ref_type.fields)
    assert fields["convolution"].shape[:2] == (ir.dim(2), ir.dim(8))
    assert fields["state_slots"].shape == (ir.DimVar("num_seqs", 1, 4),)


GDN_CONFIG = GatedDeltaNetStateConfig(2, 1, 2, 8, 8, 3, 16, max_state_slots=8, max_num_seqs=8)
TOKENS = ir.DimVar("tokens", 2, 64)
GDN_BATCH = (1, 7, 1, 4)
SLOTS = (5, 1, 7, 2)


class RaggedGdn(ir.Module):
    tokens = TOKENS

    def forward(self):
        config = GDN_CONFIG
        qkv = self.input("qkv", ir.tensor_type("bfloat16", (self.tokens, config.conv_dim)))
        z = self.input("z", ir.tensor_type("bfloat16", (self.tokens, 16)))
        projection = self.input("projection", ir.tensor_type("bfloat16", (self.tokens, config.hidden_size)))
        state = self.input("state", config.ref_type)
        layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 1)
        layer_state = ir.F.nn.gated_delta_net_state_slice(state, layer)
        weight = self.input("weight", ir.tensor_type("bfloat16", (config.conv_dim, config.conv_kernel_size)))
        beta = self.input("beta", ir.tensor_type("bfloat16", (2, config.hidden_size)))
        gate = self.input("gate", ir.tensor_type("bfloat16", (2, config.hidden_size)))
        a_log = self.input("a_log", ir.tensor_type("float32", (2,)))
        bias = self.input("bias", ir.tensor_type("float32", (2,)))
        norm = self.input("norm", ir.tensor_type("bfloat16", (8,)))
        result = ir.F.nn.gated_delta_net_convolution(qkv, layer_state, weight, conv_kernel_size=config.conv_kernel_size)
        convolved = ir.F.tensors.get_item(result, index=0)
        conv_state = ir.F.tensors.get_item(result, index=1)
        result = ir.F.nn.gated_delta_net_recurrent_core(
            conv_state, convolved, z, projection, beta, gate, a_log, bias, norm,
            num_key_heads=1, num_value_heads=2, key_head_dim=8, value_head_dim=8, epsilon=1e-5,
        )
        gated = ir.F.tensors.get_item(result, index=0)
        self.function("main", (qkv, z, projection, state, weight, beta, gate, a_log, bias, norm),
                      (gated, convolved))


def gdn_batch(lengths, slots, *, device="cpu"):
    import torch

    from itertools import accumulate

    from flagmega.abi.states.gdn import create_gdn_state

    config = GDN_CONFIG
    generator = torch.Generator().manual_seed(127)

    def rand(*shape, dtype=torch.bfloat16):
        return (0.3 * torch.randn(shape, generator=generator)).to(device=device, dtype=dtype)

    state = create_gdn_state(config, device=device)
    state.convolution.copy_(rand(*state.convolution.shape))
    state.recurrent.copy_(rand(*state.recurrent.shape, dtype=torch.float32))
    state = state.bind_batch(
        state_slots=torch.tensor(slots, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device),
    )
    tokens = sum(lengths)
    return dict(qkv=rand(tokens, config.conv_dim), z=rand(tokens, 16), projection=rand(tokens, config.hidden_size),
                weight=rand(config.conv_dim, config.conv_kernel_size), beta=rand(2, config.hidden_size),
                gate=rand(2, config.hidden_size), a_log=rand(2, dtype=torch.float32),
                bias=rand(2, dtype=torch.float32), norm=rand(8), state=state)


def gdn_independent(module, arguments, evaluator):
    import torch

    reference = RaggedGdn(dialect=module.dialect, stage=module.stage, entry=module.entry)
    reference.tokens = ir.DimVar("tokens", 1, 64)
    module = reference.build()
    state = arguments["state"].clone()
    outputs = []
    for slot, (begin, end) in state.sequence_ranges(arguments["qkv"].shape[0]):
        inputs = {**arguments, **{name: arguments[name][begin:end] for name in ("qkv", "z", "projection")}}
        single = state.bind_batch(state_slots=state.state_slots.new_tensor([slot]),
                                  query_start_loc=state.query_start_loc.new_tensor([0, end - begin]))
        outputs.append(evaluator.run(module, {**inputs, "state": single}))
    return tuple(torch.cat(pieces) for pieces in zip(*outputs, strict=True)), state


def test_mixed_gdn_evaluator(tmp_path):
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type

    assert gdn_state_config_from_type(GDN_CONFIG.ref_type) == GDN_CONFIG
    module = RaggedGdn(dialect="high_level", stage="imported", entry="main").build()
    recovered = ir.load_module(ir.emit_module(module, tmp_path / "imported.py"))
    ir.verify_module(recovered)
    assert recovered.semantic_hash == module.semantic_hash
    evaluator = TorchEvaluator(DictWeightResolver({}))
    arguments = gdn_batch(GDN_BATCH, SLOTS)
    before = arguments["state"].clone()
    expected, expected_state = gdn_independent(module, arguments, evaluator)
    actual = evaluator.run(module, arguments)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for name in ("convolution", "recurrent"):
        pool = getattr(arguments["state"], name)
        torch.testing.assert_close(pool, getattr(expected_state, name), atol=0, rtol=0)
        assert torch.equal(pool[:, (0, 3, 4, 6)], getattr(before, name)[:, (0, 3, 4, 6)])
        assert torch.equal(pool[0], getattr(before, name)[0])


def test_kda_slot_pool_round_trip(tmp_path):
    import torch

    from flagmega.abi.states.kda import create_kda_state
    from flagmega.ir.schemas.states.kda import KdaStateConfig, kda_state_config_from_type

    placement = ir.Placement((2,), "x", "c")
    split, broadcast = ir.SBP.split_contiguous((0,)), ir.SBP.broadcast()
    logical = (
        ir.DistributedType(ir.tensor_type("bfloat16", (16, 2)), (split, broadcast), placement),
        ir.DistributedType(ir.tensor_type("float32", (4, 8, 8)), (split, broadcast, broadcast), placement),
    )
    config = KdaStateConfig((2, 5), ir.tensor_type("bfloat16", (8, 2)), ir.tensor_type("float32", (2, 8, 8)),
                            logical_types=logical, chip_index=1, max_state_slots=8, max_num_seqs=4)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    param = builder.var("state", config.ref_type)
    builder.function("main", (param,), (param,))
    module = ir.load_module(ir.emit_module(builder.build(entry="main"), tmp_path / "kda.py"))
    ir.verify_module(module)
    assert kda_state_config_from_type(module.node_map[param.id].type) == config
    state = create_kda_state(config).bind_batch(state_slots=torch.tensor([5, 1], dtype=torch.int32),
                                               query_start_loc=torch.tensor([0, 1, 8], dtype=torch.int32))
    updated = torch.ones((8, 2), dtype=torch.bfloat16)
    state.slot_view(5).update_convolution_layer(updated, layer_id=5)
    assert torch.equal(state.convolution[1, 5], updated)
    assert torch.count_nonzero(state.convolution) == updated.numel()


def test_gdn_batch_rejects_duplicate_slots():
    import pytest

    from flagmega.errors import EvaluationError

    state = gdn_batch(GDN_BATCH, SLOTS)["state"]
    with pytest.raises(EvaluationError, match="state slots must be distinct"):
        state.bind_batch(state_slots=state.state_slots.new_tensor([5, 1, 5, 2]),
                         query_start_loc=state.query_start_loc)


def test_fused_gdn_mixed_sequences():
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    shapes = {
        "hidden": ("bfloat16", (ir.DimVar("tokens", 1, 64), 16)),
        "qkv_weight": ("float8_e4m3fn", (32, 16)), "qkv_scale": ("float32", (2, 1)),
        "z_weight": ("float8_e4m3fn", (16, 16)), "z_scale": ("float32", (1, 1)),
        "b_weight": ("bfloat16", (2, 16)), "a_weight": ("bfloat16", (2, 16)),
        "conv_weight": ("bfloat16", (32, 3)), "a_log": ("float32", (2,)),
        "dt_bias": ("float32", (2,)), "norm_weight": ("bfloat16", (8,)),
        "output_weight": ("float8_e4m3fn", (16, 16)), "output_scale": ("float32", (1, 1)),
    }

    class FusedGdn(ir.Module):
        def forward(self):
            values = {name: self.input(name, ir.tensor_type(dtype, shape)) for name, (dtype, shape) in shapes.items()}
            hidden = values.pop("hidden")
            state = self.input("state", GDN_CONFIG.ref_type)
            result = ir.F.nn.gated_delta_net(
                hidden, state, **values, num_key_heads=1, num_value_heads=2,
                key_head_dim=8, value_head_dim=8, conv_kernel_size=3, epsilon=1e-5,
                weight_block_n=16, weight_block_k=16,
            )
            self.function("main", (hidden, state, *values.values()), (ir.F.tensors.get_item(result, index=0),))

    module = FusedGdn(dialect="high_level", stage="imported", entry="main").build()
    evaluator = TorchEvaluator(DictWeightResolver({}))
    state = gdn_batch(GDN_BATCH, SLOTS)["state"]
    tokens = sum(GDN_BATCH)
    generator = torch.Generator().manual_seed(881)

    def tensor(dtype, shape):
        extents = tuple(axis if isinstance(axis, int) else tokens for axis in shape)
        return (torch.randn(extents, generator=generator) * 0.2).to(getattr(torch, dtype))

    inputs = {name: tensor(dtype, shape) for name, (dtype, shape) in shapes.items()}
    independent = []
    for slot, (begin, end) in state.sequence_ranges(tokens):
        single = state.clone().bind_batch(state_slots=state.state_slots.new_tensor([slot]),
                                          query_start_loc=state.query_start_loc.new_tensor([0, end - begin]))
        output, = evaluator.run(module, {**inputs, "state": single, "hidden": inputs["hidden"][begin:end]})
        independent.append(output)
    output, = evaluator.run(module, {**inputs, "state": state})
    torch.testing.assert_close(output, torch.cat(independent), rtol=0, atol=0)
