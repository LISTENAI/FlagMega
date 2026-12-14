# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native GGUF GEMVs must store every scalar of a lane-packed result."""

from math import ceil, prod


import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.runtime import load
from flagmega.runtime.module import GeneratedTirCallGraphModule

torch = pytest.importorskip("torch")


def _executable_target():
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return {"gfx1100": "amd-gfx1100", "gfx1201": "amd-gfx1201"}.get(arch)
    return {(9, 0): "nvidia-sm90", (12, 0): "nvidia-sm120"}.get(tuple(torch.cuda.get_device_capability()))


N, K = 64, 512
BLOCK_BYTES = {"IQ4_XS": 136, "Q4_K": 144}


def _module(encoding, output_lanes):

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, K)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (N, K // 256 * BLOCK_BYTES[encoding])), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(N / 128), ceil(K / 128))),
                               id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   weight_encoding=encoding, output_lanes=output_lanes,
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _run(tmp_path, name, module, target, values, shape):
    options = CompileOptions(target=target)
    lowered = Compiler(options).compile(module).module
    path = write_artifact(lowered, tmp_path / name, target=target, emit_executable=True)
    assert "_linear_local_tile(" in (path / "generated_kernels.py").read_text()
    runtime = load(path, device="cuda:0")
    output = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    arguments = tuple(output if spec["role"] == "result" else values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    return output.reshape(1, N).float().cpu()


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("lanes", [(8, ), (2, 4)])
def test_native_quantized_packed_output_stores_every_row(tmp_path, encoding, lanes):
    target = _executable_target()
    if target is None:
        pytest.skip("requires a GPU whose FlagMega target offers the native GGUF block-FP8 kernel")
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture

    packed, dequantized = _packed_fixture(encoding, rows=N, k=K)
    generator = torch.Generator().manual_seed(29)
    value = torch.randn(1, K, generator=generator).bfloat16()
    values = {"value": value.cuda(), "weight": torch.from_numpy(packed).cuda(),
              "weight_scale": torch.ones(ceil(N / 128), ceil(K / 128), device="cuda")}
    expected = value.float() @ torch.from_numpy(dequantized).T
    scalar = _run(tmp_path, "scalar", _module(encoding, ()), target, values, (1, N))
    packed_result = _run(tmp_path, "packed", _module(encoding, lanes), target, values, (1, N // prod(lanes), *lanes))
    assert torch.isfinite(packed_result).all(), "every packed output scalar must be written"
    torch.testing.assert_close(packed_result, scalar, rtol=0, atol=0)
    torch.testing.assert_close(scalar, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
def test_native_quantized_template_masks_in_the_scalar_output_domain(encoding):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    # Five 8-lane output vectors per owner: the loop walks 40 scalar rows, so
    # the mask must be the renderer's scalar-domain predicate, not the vector
    # extent (which would keep only the first five rows).
    call = {"family": "block_fp8", "variant": "simt", "symbol": "linear", "signature": "value, weight, result",
            "weight_encoding": encoding, "local_n_capacity": 40, "tile_n": 16, "active_n": "(5)",
            "n_mask": "(((local_n_offsets) // 8) < (5))", "value": "value", "weight": "weight", "result": "result",
            "weight_row_offset": "local_n_offsets * 136", "destination_offset": "local_n_offsets", "k": 256}
    source = TritonTemplateRegistry().render(
        "kernels/quantized/block_fp8/_function.py.jinja", {
            "render_calls": [call], "block_fp8_variant": "simt", "distributed_entry": False, "mesh_hierarchy": (8, 16),
            "mesh_axis_names": ("block_y", "block_x")
        })
    compile(source, "native_block_fp8.py", "exec")
    assert "n_mask = (((local_n_offsets) // 8) < (5))" in source
    assert "local_n_offsets < ((5))" not in source


def _render_native(tmp_path, monkeypatch, target, encoding, lanes):
    from flagmega.codegen.triton import kernel_call_renderers as renderers

    captured = []
    render = renderers._FAMILY_ENCODERS["block_fp8"]
    monkeypatch.setitem(renderers._FAMILY_ENCODERS, "block_fp8", lambda raw: captured.append(raw) or render(raw))
    lowered = Compiler(CompileOptions(target=target)).compile(_module(encoding, lanes)).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    return (path / "generated_kernels.py").read_text(), captured


class _Pointer(int):
    """A base address standing in for a Triton pointer in rendered expressions."""

    def to(self, _dtype):
        return self


def _shard_env(coordinates):
    """Bind the shard-coordinate spellings a rendered expression may use."""
    names = {2: ("shard_y", "shard_x"), 3: ("shard_c", "shard_y", "shard_x")}[len(coordinates)]
    env = {"block_index": 0}
    for axis, value in enumerate(coordinates):
        env[names[axis]] = env[f"shard_coord{axis}"] = env[f"shard_coord_{axis}"] = value
    return env


def _evaluate(expression, coordinates, local_n, base=0):
    import types

    tl = types.SimpleNamespace(pointer_type=lambda _dtype: None, uint8=None,
                               minimum=torch.minimum, maximum=torch.maximum)
    env = {"tl": tl, "local_n_offsets": local_n, "weight": _Pointer(base), **_shard_env(coordinates)}
    return eval(expression, {}, env)


def _logical_row(weight_abi, coordinates, local_n):
    """The global row an owner's local row holds, from the ABI's own coordinate map."""
    env = {"local_coord_0": local_n, "local_coord_1": 0, **_shard_env(coordinates)}
    return eval(weight_abi["logical_coordinate_expressions"][0], {}, env)


def _native_call(raw, weight_changes=None):
    import copy

    from flagmega.codegen.triton.kernel_call_renderers import _block_fp8_call, _buffer

    raw = copy.deepcopy(raw)
    weight_abi = _buffer(raw, "inputs", "weight")["abi"]
    weight_abi.update(weight_changes or {})
    return _block_fp8_call(raw), weight_abi


@pytest.mark.parametrize("target", ["amd-gfx1201", "nvidia-sm120"])
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("lanes", [(), (8, )])
def test_native_quantized_weight_rows_start_at_their_global_row(tmp_path, monkeypatch, target, encoding, lanes):
    # The weight is canonical-global storage: an owner's row starts at its
    # global row with K = 0, never at a row index recomputed from K.
    source, captured = _render_native(tmp_path, monkeypatch, target, encoding, lanes)
    call, weight_abi = _native_call(captured[0])
    assert weight_abi["coordinate_space"] == "canonical_global"
    row_bytes = K // 256 * BLOCK_BYTES[encoding]
    local_n = torch.arange(weight_abi["local_capacity_shape"][0])
    placement = weight_abi_placement(weight_abi)
    for coordinates in ((0, 0), (1, 3), (placement[0] - 1, placement[1] - 1)):
        expected = _logical_row(weight_abi, coordinates, local_n) * row_bytes
        torch.testing.assert_close(_evaluate(call["weight_row_offset"], coordinates, local_n), expected,
                                   rtol=0, atol=0)
    assert f"({K} // 256) * {BLOCK_BYTES[encoding]}" not in source


def weight_abi_placement(weight_abi):
    return tuple(weight_abi["distributed_type"]["placement"]["hierarchy"])


def test_a_k_sharded_canonical_weight_row_still_starts_at_k0(tmp_path, monkeypatch):
    # N split over y and K split over x on canonical-global storage: owner
    # x = 1 holds the second IQ4_XS block of each row, but the kernel walks the
    # whole row, so it must start at the row's first block, not 136 bytes in.
    _, captured = _render_native(tmp_path, monkeypatch, "nvidia-sm120", "IQ4_XS", ())
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    rows = N // 2
    call, _ = _native_call(captured[0], {
        "local_capacity_shape": [rows, row_bytes // 2],
        "logical_coordinate_expressions": ["(local_coord_0 + (shard_coord_0 * 32))",
                                           f"(local_coord_1 + (shard_coord_1 * {row_bytes // 2}))"],
        "active_shape_expressions": [str(rows), str(row_bytes // 2)],
    })
    local_n = torch.arange(rows)
    for y, x in ((0, 1), (1, 1), (1, 0)):
        torch.testing.assert_close(_evaluate(call["weight_row_offset"], (y, x), local_n),
                                   (y * rows + local_n) * row_bytes, rtol=0, atol=0)


def _compact_raw():
    """A native IQ4_XS GEMV whose readonly weight is stored compact per chip."""
    from flagmega.codegen.triton.call_abi import describe_kernel_call_abis

    placement = fm.Placement((2, 2, 4), "cyx", "cbb")
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    broadcast = fm.SBP.broadcast()
    types = {
        "value": fm.DistributedType(fm.tensor_type("bfloat16", (1, K)), (broadcast, broadcast), placement),
        "weight": fm.DistributedType(fm.tensor_type("uint8", (N, row_bytes)),
                                     (fm.SBP.split_contiguous((0, 1, 2), N // 16), broadcast), placement),
        "weight_scale": fm.DistributedType(fm.tensor_type("float32", (ceil(N / 128), ceil(K / 128))),
                                           (broadcast, broadcast), placement),
    }

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", types["value"], id="value")
            weight = self.weight("weight", types["weight"], source="memory", key="weight", id="weight")
            scale = self.input("weight_scale", types["weight_scale"], id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   weight_encoding="IQ4_XS", name="projection")
            self.function("main", (value, scale), (output, ))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(placement=placement)).compile(graph).module
    raw = next(call for call in describe_kernel_call_abis(module) if call["family"] == "block_fp8")
    for group in ("inputs", "outputs", "workspaces"):
        for argument in raw[group]:
            for binding in argument["buffers"]:
                binding.setdefault("runtime_argument", argument["formal"])
    return raw


def test_compact_per_chip_weight_rows_address_the_owner_component():
    raw = _compact_raw()
    call, weight_abi = _native_call(raw)
    assert weight_abi["storage_kind"] == "compact_per_chip"
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    local_rows = weight_abi["local_capacity_shape"][0]
    assert tuple(weight_abi["local_capacity_shape"]) == (local_rows, row_bytes)
    local_n = torch.arange(local_rows)
    base = 1 << 20
    # Chips hold separate components; block owners (y, x) index them within a chip.
    for chip, y, x in ((0, 0, 0), (1, 1, 3), (0, 1, 2)):
        address = _evaluate(call["weight"], (chip, y, x), local_n, base) + \
            _evaluate(call["weight_row_offset"], (chip, y, x), local_n)
        component = (y * 4 + x) * weight_abi["component_stride_scalar_elements"]
        torch.testing.assert_close(address, base + weight_abi["pool_byte_offset"] + component + local_n * row_bytes,
                                   rtol=0, atol=0)


def test_compact_weight_without_complete_k_rows_is_rejected():
    from flagmega.errors import CodegenError

    raw = _compact_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    with pytest.raises(CodegenError, match="complete K rows"):
        _native_call(raw, {"local_capacity_shape": [4, row_bytes // 2]})


def _compact_local_raw():
    """A native IQ4_XS GEMV on a 2x2 block mesh whose in-graph weight is compact_local."""
    from flagmega.codegen.triton.call_abi import describe_kernel_call_abis

    placement = fm.Placement((2, 2), "yx", "bb")
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    broadcast = fm.SBP.broadcast()

    def typed(dtype, shape, policies=(broadcast, broadcast)):
        return fm.DistributedType(fm.tensor_type(dtype, shape), policies, placement)

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", typed("bfloat16", (1, K)), id="value")
            # Rows split over y and the byte axis block-cyclic over x, as the
            # resharded in-graph weight lands in block-local compact storage.
            raw_weight = self.input("raw_weight", typed("uint8", (N, row_bytes), (fm.SBP.split_contiguous(
                (0, ), N // 2), fm.SBP.split_block_cyclic((1, ), row_bytes))), id="raw_weight")
            weight = fm.F.tensors.cast(raw_weight, "uint8", name="weight")
            scale = self.input("weight_scale", typed("float32", (ceil(N / 128), ceil(K / 128))), id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   weight_encoding="IQ4_XS", name="projection")
            self.function("main", (value, raw_weight, scale), (output, ))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(placement=placement)).compile(graph).module
    raw = next(call for call in describe_kernel_call_abis(module) if call["family"] == "block_fp8")
    for group in ("inputs", "outputs", "workspaces"):
        for argument in raw[group]:
            for binding in argument["buffers"]:
                binding.setdefault("runtime_argument", argument["formal"])
    return raw, placement


def _local_weight_distribution(placement, k_policy):
    """ABI fields of an (N, K-bytes) weight with rows split over y and ``k_policy`` on the byte axis."""
    from flagmega.codegen.triton.dimension_expression import emit_dimension
    from flagmega.ir import local_shard_descriptor

    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    distributed = fm.DistributedType(fm.tensor_type("uint8", (N, row_bytes)),
                                     (fm.SBP.split_contiguous((0, ), N // 2), k_policy), placement)
    shard = local_shard_descriptor(distributed, ("shard_coord_0", "shard_coord_1"))
    return {
        "distributed_type": distributed.to_data(),
        "local_capacity_shape": [N // 2, row_bytes],
        "active_shape_expressions": [emit_dimension(extent) for extent in shard.active_shape],
        "logical_coordinate_expressions": [
            emit_dimension(axis.map_local_to_global(f"local_coord_{index}"))
            for index, axis in enumerate(shard.axes)
        ],
    }


def test_compact_local_weight_with_an_empty_k_shard_is_rejected():
    # Block-cyclic K split with one 272-byte block: owner x = 1 has capacity for
    # the whole row but an active K extent of zero. The kernel would walk the
    # full row there, so capacity alone must not admit the weight.
    from flagmega.errors import CodegenError

    raw, placement = _compact_local_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    changes = _local_weight_distribution(placement, fm.SBP.split_block_cyclic((1, ), row_bytes))
    assert changes["local_capacity_shape"][-1] == row_bytes
    assert _buffer_abi(raw, "weight")["storage_kind"] == "compact_local"
    with pytest.raises(CodegenError, match=r"complete active K row.*owner \(0, 1\) holds 0 of 272"):
        _native_call(raw, changes)


def test_compact_local_weight_with_full_k_rows_on_every_owner_is_accepted():
    raw, placement = _compact_local_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    call, weight_abi = _native_call(raw, _local_weight_distribution(placement, fm.SBP.broadcast()))
    local_n = torch.arange(N // 2)
    for coordinates in ((0, 0), (0, 1), (1, 1)):
        torch.testing.assert_close(_evaluate(call["weight_row_offset"], coordinates, local_n), local_n * row_bytes,
                                   rtol=0, atol=0)
    assert weight_abi["storage_kind"] == "compact_local"


def _buffer_abi(raw, formal):
    from flagmega.codegen.triton.kernel_call_renderers import _buffer

    return _buffer(raw, "inputs", formal)["abi"]


def test_native_quantized_gemv_rejects_a_k_sharded_activation(tmp_path, monkeypatch):
    import copy

    from flagmega.codegen.triton.kernel_call_renderers import _FAMILY_ENCODERS, _buffer
    from flagmega.errors import CodegenError

    _, captured = _render_native(tmp_path, monkeypatch, "amd-gfx1201", "IQ4_XS", (8, ))
    raw = copy.deepcopy(captured[0])
    value = _buffer(raw, "inputs", "value")["abi"]
    value["local_capacity_shape"] = [*value["local_capacity_shape"][:-1], K // 2]
    # The packed kernel walks whole GGUF blocks from K = 0 on every owner.
    with pytest.raises(CodegenError, match="unsharded K axis"):
        _FAMILY_ENCODERS["block_fp8"](raw)
