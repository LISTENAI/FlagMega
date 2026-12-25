# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR100 target identity survives compiler configuration changes."""

import pytest

from flagmega.ir import Placement
from flagmega.targets import get_target


def test_mr100_target_and_machine_identity():
    target = get_target("iluvatar-mr100")
    placed = target.with_placement(Placement((1,), "x", "b"))
    for current in (target, placed, placed.with_config(placed.machine.config)):
        assert current.name == current.machine.name == "iluvatar-mr100"
        capability = current.machine.capability
        assert capability.to_data()["schema"] == "flagmega.iluvatar-mr100-capability/v1"
        assert type(capability).from_data(capability.to_data()) == capability
        assert current.machine.capability.warp_size == 64
        assert current.machine.capability.compute_capability == (7, 1)
    assert get_target("iluvatar-bi-v150").machine.name == "iluvatar-bi-v150"


@pytest.mark.parametrize(("target", "scaled"), [
    ("iluvatar-mr100", False), ("iluvatar-bi-v150", False), ("iluvatar-mr100", True),
])
def test_stages_only_referenced_gguf_spans(tmp_path, target, scaled):
    import struct
    from types import SimpleNamespace

    from flagmega.artifacts.host_staging import pack_host_staging
    from flagmega.io.file_integrity import hash_file
    from flagmega.ir import tensor_type

    source = tmp_path / "model.gguf"
    row_bytes = 2 if scaled else 4
    data = bytes(range(8 * row_bytes))
    scale = struct.pack("<f", 0.5) if scaled else b""
    source.write_bytes(b"prefix" + data + scale + b"unrelated device weights")
    host_dtype = "float32" if scaled else "bfloat16"
    shard = {"source": 0, "offset": 6, "nbytes": len(data), "row_end": 8}
    if scaled:
        shard["weight_scale"] = {
            "source": 0, "offset": 6 + len(data), "nbytes": len(scale), "per_row": False,
        }
    entry = SimpleNamespace(
        parameters=("token", "gdn", "paged", "index", "rows", "history"),
        outputs=("logits", "next", "gdn", "paged", "index", "history"),
    )
    module = SimpleNamespace(
        entry="main", function_map={"main": entry},
        node_map={
            "logits": SimpleNamespace(type=tensor_type("float32", (1, 16))),
            "rows": SimpleNamespace(type=tensor_type(host_dtype, (1, 4))),
            "history": SimpleNamespace(type=tensor_type("float32", (1, 4))),
        },
        metadata={"target": target, "host_staging_tables": {
            "vocab_size": 16, "eos_token_id": 0, "ngram_size": 3, "ngram_heads": 2, "heads_per_ngram": 1,
            "sources": [{"path": str(source)}],
            "tables": [{
                "multipliers": [2**63 - 1, 3, 9], "sizes": [4, 4], "offsets": [0, 4],
                "host_dtype": host_dtype, "host_shape": [1, 4], "row_bytes": row_bytes,
                "shards": [shard],
                **({"source_dtype": "float8_e4m3fn"} if scaled else {}),
            }],
        }},
    )
    checkpoint = SimpleNamespace(source_file_digest=hash_file)
    descriptor, _ = pack_host_staging(module, checkpoint, tmp_path)
    assert (tmp_path / descriptor["sources"][0]["path"]).read_bytes() == data
    packed = descriptor["tables"][0]["shards"][0]
    assert packed["offset"] == 0
    if scaled:
        packed_scale = packed["weight_scale"]
        assert not packed_scale["per_row"]
        assert (tmp_path / descriptor["sources"][packed_scale["source"]]["path"]).read_bytes() == scale


def test_mr100_rejects_another_card_with_matching_compute_capability():
    from types import SimpleNamespace

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal

    props = SimpleNamespace(name="Iluvatar MR-V100")
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda device: (7, 1),
        get_device_properties=lambda device: props,
    )
    torch = SimpleNamespace(corex=True, device=str, cuda=cuda)
    hal = IluvatarDeviceHal()
    hal.validate_device(torch, "cuda:0", "iluvatar-mr100")
    props.name = "Iluvatar BI-V150"
    with pytest.raises(RuntimeContractError, match="requires an MR100"):
        hal.validate_device(torch, "cuda:0", "iluvatar-mr100")
