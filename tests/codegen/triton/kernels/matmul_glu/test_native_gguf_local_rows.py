# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native GGUF MatMulGlu addresses each gate/up weight row from its K = 0 start."""

import copy
from math import ceil

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions

torch = pytest.importorskip("torch")

N, K = 64, 512
BLOCK_BYTES = {"IQ4_XS": 136, "Q4_K": 144}


def _module(encoding, gate_name="gate", up_name="up"):

    class Graph(fm.Module):

        def forward(self):
            row_bytes = K // 256 * BLOCK_BYTES[encoding]
            value = self.input("value", fm.tensor_type("bfloat16", (1, K)), id="value")
            gate = self.input(gate_name, fm.tensor_type("uint8", (N, row_bytes)), id=gate_name)
            up = self.input(up_name, fm.tensor_type("uint8", (N, row_bytes)), id=up_name)
            scale_shape = (ceil(N / 128), ceil(K / 128))
            gate_scale = self.input("gate_scale", fm.tensor_type("float32", scale_shape), id="gate_scale")
            up_scale = self.input("up_scale", fm.tensor_type("float32", scale_shape), id="up_scale")
            output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                        weight_block_k=128, gate_weight_encoding=encoding,
                                        up_weight_encoding=encoding, name="glu")
            self.function("main", (value, gate, up, gate_scale, up_scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _render(tmp_path, monkeypatch, target, encoding):
    from flagmega.codegen.triton import kernel_call_renderers as renderers

    captured = []
    render = renderers._FAMILY_ENCODERS["matmul_glu"]
    monkeypatch.setitem(renderers._FAMILY_ENCODERS, "matmul_glu", lambda raw: captured.append(raw) or render(raw))
    lowered = Compiler(CompileOptions(target=target)).compile(_module(encoding)).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    return (path / "generated_kernels.py").read_text(), captured


class _Pointer(int):
    """A base address standing in for a Triton pointer in rendered expressions."""

    def to(self, _dtype):
        return self


def _shard_env(coordinates):
    names = {2: ("shard_y", "shard_x"), 3: ("shard_c", "shard_y", "shard_x")}[len(coordinates)]
    env = {"block_index": 0}
    for axis, value in enumerate(coordinates):
        env[names[axis]] = env[f"shard_coord{axis}"] = env[f"shard_coord_{axis}"] = value
    return env


def _evaluate(expression, coordinates, local_n, pointers=None):
    import types

    tl = types.SimpleNamespace(pointer_type=lambda _dtype: None, uint8=None,
                               minimum=torch.minimum, maximum=torch.maximum)
    env = {"tl": tl, "local_n_offsets": local_n, **_shard_env(coordinates),
           **{name: _Pointer(base) for name, base in (pointers or {}).items()}}
    return eval(expression, {}, env)


def _logical_row(weight_abi, coordinates, local_n):
    env = {"local_coord_0": local_n, "local_coord_1": 0, **_shard_env(coordinates)}
    return eval(weight_abi["logical_coordinate_expressions"][0], {}, env)


def _glu_call(raw, changes=None):
    from flagmega.codegen.triton.kernel_call_renderers import _FAMILY_ENCODERS, _buffer

    raw = copy.deepcopy(raw)
    abis = {name: _buffer(raw, "inputs", name)["abi"] for name in ("gate_weight", "up_weight")}
    for name, update in (changes or {}).items():
        abis[name].update(update)
    return _FAMILY_ENCODERS["matmul_glu"](raw), abis


@pytest.mark.parametrize("target", ["amd-gfx1201", "nvidia-sm120"])
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
def test_native_glu_weight_rows_start_at_their_global_row(tmp_path, monkeypatch, target, encoding):
    # Canonical-global gate/up weights: each owner's row starts at its global
    # row with K = 0, addressed through that weight's own ABI.
    source, captured = _render(tmp_path, monkeypatch, target, encoding)
    call, abis = _glu_call(captured[0])
    row_bytes = K // 256 * BLOCK_BYTES[encoding]
    hierarchy = tuple(abis["gate_weight"]["distributed_type"]["placement"]["hierarchy"])
    for name, key in (("gate_weight", "weight_row_offset"), ("up_weight", "up_weight_row_offset")):
        abi = abis[name]
        assert abi["coordinate_space"] == "canonical_global"
        local_n = torch.arange(abi["local_capacity_shape"][0])
        for coordinates in ((0, 0), (1, 3), (hierarchy[0] - 1, hierarchy[1] - 1)):
            torch.testing.assert_close(_evaluate(call[key], coordinates, local_n),
                                       _logical_row(abi, coordinates, local_n) * row_bytes, rtol=0, atol=0)
    assert f"({K} // 256) * {BLOCK_BYTES[encoding]}" not in source


def test_a_k_sharded_canonical_glu_weight_row_still_starts_at_k0(tmp_path, monkeypatch):
    # N split over y and K split over x on canonical-global storage: owner
    # x = 1 holds the second IQ4_XS block of each row, but the kernel walks
    # the whole row, so it must start at the row's first block.
    _, captured = _render(tmp_path, monkeypatch, "nvidia-sm120", "IQ4_XS")
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    rows = N // 2
    k_split = {
        "local_capacity_shape": [rows, row_bytes // 2],
        "logical_coordinate_expressions": ["(local_coord_0 + (shard_coord_0 * 32))",
                                           f"(local_coord_1 + (shard_coord_1 * {row_bytes // 2}))"],
        "active_shape_expressions": [str(rows), str(row_bytes // 2)],
    }
    call, _ = _glu_call(captured[0], {"gate_weight": k_split, "up_weight": k_split})
    local_n = torch.arange(rows)
    for key in ("weight_row_offset", "up_weight_row_offset"):
        for y, x in ((0, 1), (1, 1), (1, 0)):
            torch.testing.assert_close(_evaluate(call[key], (y, x), local_n), (y * rows + local_n) * row_bytes,
                                       rtol=0, atol=0)


def _compact_raw():
    """A native IQ4_XS MatMulGlu whose readonly gate/up weights are stored compact per chip."""
    from flagmega.codegen.triton.call_abi import describe_kernel_call_abis

    placement = fm.Placement((2, 2, 4), "cyx", "cbb")
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    broadcast = fm.SBP.broadcast()
    rows = fm.SBP.split_contiguous((0, 1, 2), N // 16)

    def typed(tensor, policy=(broadcast, broadcast)):
        return fm.DistributedType(tensor, policy, placement)

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", typed(fm.tensor_type("bfloat16", (1, K))), id="value")
            gate = self.weight("gate", typed(fm.tensor_type("uint8", (N, row_bytes)), (rows, broadcast)),
                               source="memory", key="gate", id="gate")
            up = self.weight("up", typed(fm.tensor_type("uint8", (N, row_bytes)), (rows, broadcast)),
                             source="memory", key="up", id="up")
            scale = typed(fm.tensor_type("float32", (ceil(N / 128), ceil(K / 128))))
            gate_scale = self.input("gate_scale", scale, id="gate_scale")
            up_scale = self.input("up_scale", scale, id="up_scale")
            output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                        weight_block_k=128, gate_weight_encoding="IQ4_XS",
                                        up_weight_encoding="IQ4_XS", name="glu")
            self.function("main", (value, gate_scale, up_scale), (output, ))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(placement=placement)).compile(graph).module
    raw = next(call for call in describe_kernel_call_abis(module) if call["family"] == "matmul_glu")
    for group in ("inputs", "outputs", "workspaces"):
        for argument in raw[group]:
            for binding in argument["buffers"]:
                binding.setdefault("runtime_argument", argument["formal"])
    return raw


def test_compact_per_chip_glu_rows_address_the_owner_component():
    call, abis = _glu_call(_compact_raw())
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    bases = {"gate_weight": 1 << 20, "up_weight": 1 << 24}
    for name, pointer, key in (("gate_weight", "gate_weight", "weight_row_offset"),
                               ("up_weight", "up_weight", "up_weight_row_offset")):
        abi = abis[name]
        assert abi["storage_kind"] == "compact_per_chip"
        local_rows = abi["local_capacity_shape"][0]
        assert tuple(abi["local_capacity_shape"]) == (local_rows, row_bytes)
        local_n = torch.arange(local_rows)
        for chip, y, x in ((0, 0, 0), (1, 1, 3), (0, 1, 2)):
            address = (_evaluate(call[pointer], (chip, y, x), local_n, bases)
                       + _evaluate(call[key], (chip, y, x), local_n))
            component = (y * 4 + x) * abi["component_stride_scalar_elements"]
            base = bases[name]
            torch.testing.assert_close(address, base + abi["pool_byte_offset"] + component + local_n * row_bytes,
                                       rtol=0, atol=0)


def test_compact_glu_weight_without_complete_k_rows_is_rejected():
    from flagmega.errors import CodegenError

    raw = _compact_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    with pytest.raises(CodegenError, match="complete K rows"):
        _glu_call(raw, {"up_weight": {"local_capacity_shape": [4, row_bytes // 2]}})


def _compact_local_raw():
    """A native IQ4_XS MatMulGlu on a 2x2 block mesh whose in-graph gate/up weights are compact_local."""
    from flagmega.codegen.triton.call_abi import describe_kernel_call_abis

    placement = fm.Placement((2, 2), "yx", "bb")
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    broadcast = fm.SBP.broadcast()
    # Rows split over y and the byte axis block-cyclic over x; the resharded
    # in-graph weights land in block-local compact storage.
    split = (fm.SBP.split_contiguous((0, ), N // 2), fm.SBP.split_block_cyclic((1, ), row_bytes))

    def typed(dtype, shape, policies=(broadcast, broadcast)):
        return fm.DistributedType(fm.tensor_type(dtype, shape), policies, placement)

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", typed("bfloat16", (1, K)), id="value")
            raw_gate = self.input("raw_gate", typed("uint8", (N, row_bytes), split), id="raw_gate")
            raw_up = self.input("raw_up", typed("uint8", (N, row_bytes), split), id="raw_up")
            gate = fm.F.tensors.cast(raw_gate, "uint8", name="gate")
            up = fm.F.tensors.cast(raw_up, "uint8", name="up")
            scale = typed("float32", (ceil(N / 128), ceil(K / 128)))
            gate_scale = self.input("gate_scale", scale, id="gate_scale")
            up_scale = self.input("up_scale", scale, id="up_scale")
            output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                        weight_block_k=128, gate_weight_encoding="IQ4_XS",
                                        up_weight_encoding="IQ4_XS", name="glu")
            self.function("main", (value, raw_gate, raw_up, gate_scale, up_scale), (output, ))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(placement=placement)).compile(graph).module
    raw = next(call for call in describe_kernel_call_abis(module) if call["family"] == "matmul_glu")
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


@pytest.mark.parametrize("empty", ["gate_weight", "up_weight"])
def test_compact_local_glu_weight_with_an_empty_k_shard_is_rejected(empty):
    # Block-cyclic K split with one 272-byte block: owner x = 1 has capacity for
    # the whole row but an active K extent of zero, so it must not be admitted.
    from flagmega.errors import CodegenError

    raw, placement = _compact_local_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    full = _local_weight_distribution(placement, fm.SBP.broadcast())
    empty_shard = _local_weight_distribution(placement, fm.SBP.split_block_cyclic((1, ), row_bytes))
    assert empty_shard["local_capacity_shape"][-1] == row_bytes
    changes = {name: empty_shard if name == empty else full for name in ("gate_weight", "up_weight")}
    with pytest.raises(CodegenError, match=r"complete active K row.*owner \(0, 1\) holds 0 of 272"):
        _glu_call(raw, changes)


def test_compact_local_glu_weights_with_full_k_rows_on_every_owner_are_accepted():
    raw, placement = _compact_local_raw()
    row_bytes = K // 256 * BLOCK_BYTES["IQ4_XS"]
    full = _local_weight_distribution(placement, fm.SBP.broadcast())
    call, abis = _glu_call(raw, {"gate_weight": full, "up_weight": full})
    local_n = torch.arange(N // 2)
    for name, key in (("gate_weight", "weight_row_offset"), ("up_weight", "up_weight_row_offset")):
        assert abis[name]["storage_kind"] == "compact_local"
        for coordinates in ((0, 0), (0, 1), (1, 1)):
            torch.testing.assert_close(_evaluate(call[key], coordinates, local_n), local_n * row_bytes,
                                       rtol=0, atol=0)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
def test_native_glu_template_reads_up_through_its_own_rows(encoding):
    from flagmega.codegen.triton.renderers.quantized.quantized import _MATMUL_GLU_LOCALS
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    # Gate and up may live in different owner-local layouts; the up dot product
    # must use the up offsets rather than reusing the gate rows.
    call = {"family": "matmul_glu", "variant": "simt", "symbol": "glu", "signature": "value, gate, up, result",
            "weight_encoding": encoding, "local_n_capacity": 32, "tile_n": 16, "active_n": "(32)",
            "n_mask": "local_n_offsets < (32)",
            "value": "value", "gate_weight": "gate", "up_weight": "up", "result": "result",
            "weight_row_offset": "(local_n_offsets) * 1000", "up_weight_row_offset": "(local_n_offsets) * 2000",
            "destination_offset": "local_n_offsets", "k": 512,
            "local_names": {name: name for name in _MATMUL_GLU_LOCALS}}
    source = TritonTemplateRegistry().render(
        "kernels/quantized/matmul_glu/_function.py.jinja", {
            "render_calls": [call], "matmul_glu_variant": "simt", "distributed_entry": False,
            "mesh_hierarchy": (8, 16), "mesh_axis_names": ("block_y", "block_x")
        })
    compile(source, "native_glu.py", "exec")
    dot = "_flagmega_iq4_xs_dot" if encoding == "IQ4_XS" else "_flagmega_q4_k_dot"
    assert "up_weight_rows = (local_n_offsets) * 2000" in source
    assert f"{dot}(value, up, up_weight_rows, n_mask, 512)" in source
    assert f"{dot}(value, gate, weight_rows, n_mask, 512)" in source


def test_native_glu_rejects_a_k_sharded_activation(tmp_path, monkeypatch):
    from flagmega.codegen.triton.kernel_call_renderers import _FAMILY_ENCODERS, _buffer
    from flagmega.errors import CodegenError

    _, captured = _render(tmp_path, monkeypatch, "amd-gfx1201", "IQ4_XS")
    raw = copy.deepcopy(captured[0])
    _FAMILY_ENCODERS["matmul_glu"](copy.deepcopy(raw))  # control: the unsharded K axis renders
    value = _buffer(raw, "inputs", "value")["abi"]
    value["local_capacity_shape"] = [*value["local_capacity_shape"][:-1], K // 2]
    # The packed kernel walks whole GGUF blocks from K = 0 on every owner.
    with pytest.raises(CodegenError, match="unsharded K axis"):
        _FAMILY_ENCODERS["matmul_glu"](raw)


# Editable IR value names become the call's parameter names. The first pair is
# the template's own local names, the second main's (gate, up) dot results, the
# third the up offsets local, and the last a name the renderer's expressions use.
_WEIGHT_NAMES = [("glu_gate", "glu_up"), ("gate", "up"), ("gate", "up_weight_rows"),
                 ("local_n_offsets", "n_mask")]


def _call_function(source):
    """The rendered MatMulGlu call function: its parameters and its body's bound names."""
    import ast

    function = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name.endswith("_glu"))
    parameters = [argument.arg for argument in function.args.args]
    bound = {target.id for node in ast.walk(function)
             for target in (node.targets if isinstance(node, ast.Assign) else
                            [node.target] if isinstance(node, (ast.For, ast.AugAssign, ast.AnnAssign)) else [])
             if isinstance(target, ast.Name)}
    return function, parameters, bound


@pytest.mark.parametrize("target", ["amd-gfx1201", "nvidia-sm90", "nvidia-sm120"])
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("gate_name,up_name", _WEIGHT_NAMES)
def test_native_glu_locals_never_rebind_a_parameter(tmp_path, target, encoding, gate_name, up_name):
    import ast

    lowered = Compiler(CompileOptions(target=target)).compile(_module(encoding, gate_name, up_name)).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    function, parameters, bound = _call_function((path / "generated_kernels.py").read_text())
    assert gate_name in parameters and up_name in parameters
    assert not bound & set(parameters), f"locals rebind parameters {sorted(bound & set(parameters))}"
    dot = "_flagmega_iq4_xs_dot" if encoding == "IQ4_XS" else "_flagmega_q4_k_dot"
    calls = [node for node in ast.walk(function)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == dot]
    # Gate and up each read their own weight pointer through their own row offsets.
    weights = [(call.args[1].id, call.args[2].id) for call in calls]
    assert [weight for weight, _ in weights] == [gate_name, up_name]
    assert weights[0][1] != weights[1][1] and not {offset for _, offset in weights} & set(parameters)


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("gate_name,up_name", _WEIGHT_NAMES)
def test_native_glu_with_any_weight_names_compiles_offline_for_sm90(tmp_path, monkeypatch, encoding, gate_name,
                                                                  up_name):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    flagtree_backend = pytest.importorskip("triton._flagtree_backend")
    from tests.codegen.triton.test_kernel_programs import import_source

    # The explicit offline CUDA target has no active GPU to autodetect.
    monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "nvidia")
    lowered = Compiler(CompileOptions(target="nvidia-sm90")).compile(_module(encoding, gate_name, up_name)).module
    path = write_artifact(lowered, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    _, parameters, _ = _call_function((path / "generated_kernels.py").read_text())
    kernel = import_source(path / "generated_kernels.py").flagmega_main
    types = {"value": "*bf16", gate_name: "*u8", up_name: "*u8", "gate_scale": "*fp32", "up_scale": "*fp32"}
    signature = {name: types.get(name, "*bf16") for name in kernel.arg_names}
    assert set(parameters) <= set(signature)
    binary = triton.compile(ASTSource(kernel, signature), target=GPUTarget("cuda", 90, 32),
                            options={"num_warps": 4})
    assert binary.metadata.num_warps == 4


def _executable_target():
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return {"gfx1201": "amd-gfx1201"}.get(arch)
    return {(9, 0): "nvidia-sm90", (12, 0): "nvidia-sm120"}.get(tuple(torch.cuda.get_device_capability()))


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("gate_name,up_name", _WEIGHT_NAMES)
def test_native_glu_matches_the_dequantized_reference(tmp_path, encoding, gate_name, up_name):
    target = _executable_target()
    if target is None:
        pytest.skip("requires a GPU whose FlagMega target offers the native GGUF MatMulGlu kernel")
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture
    from flagmega.runtime import load
    from flagmega.runtime.module import GeneratedTirCallGraphModule

    packed, dequantized = _packed_fixture(encoding, rows=N, k=K)
    gate_packed, gate = torch.from_numpy(packed), torch.from_numpy(dequantized)
    # Distinct gate/up rows, so a row mix-up cannot cancel out.
    up_packed, up = gate_packed.flip(0).contiguous(), gate.flip(0).contiguous()
    value = torch.randn(1, K, generator=torch.Generator().manual_seed(31)).bfloat16()
    scale = torch.ones(ceil(N / 128), ceil(K / 128), device="cuda")
    values = {"value": value.cuda(), gate_name: gate_packed.cuda(), up_name: up_packed.cuda(),
              "gate_scale": scale, "up_scale": scale}

    lowered = Compiler(CompileOptions(target=target)).compile(_module(encoding, gate_name, up_name)).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    runtime = load(path, device="cuda:0")
    output = torch.full((1, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    arguments = tuple(output if spec["role"] == "result" else values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()

    expected = torch.nn.functional.silu(value.float() @ gate.T) * (value.float() @ up.T)
    assert torch.isfinite(output).all(), "every GLU output row must be written"
    torch.testing.assert_close(output.float().cpu(), expected, rtol=2e-2, atol=2e-2)
