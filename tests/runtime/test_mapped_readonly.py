# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Programs of one model map one copy of their leading weights."""

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from flagmega.errors import ArtifactError
from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool, common_leading_bytes

MIB = 1 << 20


def _index(*entries):
    return {"entries": [{"offset": offset, "nbytes": nbytes} for offset, nbytes in entries]}


def test_common_leading_bytes_stop_at_the_first_difference():
    first = _index((0, 100), (256, 50), (512, 10))
    assert common_leading_bytes([first]) == 522
    assert common_leading_bytes([first, _index((256, 50), (0, 100), (512, 20))]) == 306
    assert common_leading_bytes([first, _index((0, 99))]) == 0


def _artifact(path, leading, tail):
    """The readonly files of an artifact: ``leading`` bytes and ``tail`` bytes."""
    assets = path / "assets"
    assets.mkdir(parents=True)
    image = leading + tail
    (assets / "rdata.bin").write_bytes(image)
    digest = hashlib.sha256(image).hexdigest()
    index = {"schema": "flagmega.rdata-index/v3", "image": "rdata.bin", "nbytes": len(image), "alignment": 256,
             "chip_count": 1, "segment_nbytes": len(image), "digest_kind": "sha256", "sha256": digest,
             "segment_sha256": [digest],
             "entries": [{"buffer": "bank", "key": "bank", "dtype": "uint8", "shape": [len(leading)],
                          "offset": 0, "nbytes": len(leading)},
                         {"buffer": "small", "key": "small", "dtype": "uint8", "shape": [len(tail)],
                          "offset": len(leading), "nbytes": len(tail)}]}
    (assets / "rdata.index.json").write_text(json.dumps(index))
    return index


def _bind(pool, path, index):
    return pool._bind_verified(path / "assets", index, None, chip=0, device="cuda:0",
                               expected_nbytes=index["segment_nbytes"])


requires_hip = pytest.mark.skipif(not torch.cuda.is_available() or not getattr(torch.version, "hip", None),
                                  reason="needs a HIP device")


@pytest.mark.gpu
@pytest.mark.amd
@requires_hip
def test_programs_share_leading_weights_and_keep_their_own_constants(tmp_path):
    leading = torch.randint(0, 256, (8 * MIB,), dtype=torch.uint8)
    tails = [torch.randint(0, 256, (size,), dtype=torch.uint8) for size in (3 * MIB, 5 * MIB)]
    paths = [tmp_path / "a", tmp_path / "b"]
    indices = [_artifact(path, leading.numpy().tobytes(), tail.numpy().tobytes())
               for path, tail in zip(paths, tails, strict=True)]
    pool = MappedReadonlyPool(paths, device="cuda:0")
    assert pool.nbytes == 8 * MIB
    bound = [_bind(pool, path, index) for path, index in zip(paths, indices, strict=True)]
    for tensor, tail in zip(bound, tails, strict=True):
        assert torch.equal(tensor.cpu(), torch.cat((leading, tail)))
    bound[0][5], bound[0][8 * MIB] = leading[5] ^ 1, tails[0][0] ^ 1
    assert int(bound[1][5]) == int(leading[5] ^ 1) and int(bound[1][8 * MIB]) == int(tails[1][0])
    pool.close()


@pytest.mark.gpu
@pytest.mark.amd
@requires_hip
def test_mapped_pool_rejects_wrong_bytes(tmp_path):
    zeros, ones = bytes(4 * MIB), b"\1" * (4 * MIB)
    first, second, unknown = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    indices = [_artifact(first, zeros, b"x" * 64), _artifact(second, ones, b"y" * 64),
               _artifact(unknown, zeros, b"z" * 64)]
    pool = MappedReadonlyPool([first, second], device="cuda:0")
    _bind(pool, first, indices[0])
    with pytest.raises(ArtifactError, match="leading weights differ"):
        _bind(pool, second, indices[1])
    with pytest.raises(ArtifactError, match="binds only the artifacts"):
        _bind(pool, unknown, indices[2])
    pool.close()
    (first / "assets" / "rdata.bin").write_bytes(b"\2" + zeros[1:] + b"x" * 64)
    pool = MappedReadonlyPool([first], device="cuda:0")
    with pytest.raises(ArtifactError, match="hash mismatch"):
        _bind(pool, first, indices[0])
    pool.close()
