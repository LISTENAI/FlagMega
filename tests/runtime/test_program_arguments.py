# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.memory.source_rdata import _MappedBankPointer
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.programs.program_arguments import project_arguments


@pytest.fixture
def mapped_pointer():
    owner = SimpleNamespace(registered=True, device_pointer=0x1000, address=0x2000, nbytes=64)
    return _MappedBankPointer(owner, torch.uint8), owner


def _project(pointer, offset=0, dtype="uint8", *, linear_index=0):
    binding = dict(
        kind="pointer", source=0, dtype=dtype, byte_offset=offset, linear_source=1, linear_stride_bytes=4,
    )
    (projected,) = project_arguments((binding,), (pointer, linear_index))
    return projected


def test_project_mapped_pointer_identity(mapped_pointer):
    pointer, _ = mapped_pointer
    assert _project(pointer) is pointer


@pytest.mark.parametrize(("offset", "dtype"), [(0, "int32"), (4, "uint8"), (4, "int32")])
def test_project_mapped_pointer_rebases_or_retypes(mapped_pointer, offset, dtype):
    pointer, owner = mapped_pointer
    projection = _project(pointer, dtype=dtype, linear_index=offset // 4)
    assert projection.data_ptr() == owner.device_pointer + offset
    assert projection.host_address == owner.address + offset
    assert projection.dtype == getattr(torch, dtype)
    assert projection.nbytes == owner.nbytes - offset
    owner.registered = False
    with pytest.raises(ArtifactError, match="retired"):
        projection.data_ptr()


@pytest.mark.parametrize("offset", [-4, 2, 68])
def test_project_mapped_pointer_rejects_invalid_offset(mapped_pointer, offset):
    pointer, _ = mapped_pointer
    with pytest.raises(RuntimeContractError, match="scalar-aligned"):
        _project(pointer, offset, "int32")


def test_project_pointer_protocol_without_host_address_or_length():
    pointer = SimpleNamespace(data_ptr=lambda: 0x1000, dtype=torch.uint8)
    projection = _project(pointer, 4, "int32")
    assert projection.data_ptr() == 0x1004
    assert projection.dtype == torch.int32
    assert not hasattr(projection, "host_address")


def test_step_graph_key_uses_pointer_address_and_dtype(mapped_pointer):
    pointer, owner = mapped_pointer
    stream = SimpleNamespace(cuda_stream=7)
    tensor = torch.zeros(2)

    def key(value):
        return BaseCallGraphRuntime._step_graph_key(torch, stream, (tensor, value, 3))

    assert key(pointer) == key(_MappedBankPointer(owner, torch.uint8))
    assert key(_project(pointer, 4)) == key(_project(pointer, 4))
    assert key(pointer) != key(_project(pointer, 4))
    assert key(pointer) != key(_project(pointer, dtype="int32"))
