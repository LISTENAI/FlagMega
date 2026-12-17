# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy-based assembly must consume staging extents within a bounded disk budget."""

import errno
from pathlib import Path

from flagmega.artifacts import rdata


def test_copy_assembly_needs_only_one_extra_extent(tmp_path, monkeypatch):

    def no_clone(*args):
        raise OSError(errno.EOPNOTSUPP, "test filesystem has no reflinks")

    monkeypatch.setattr(rdata.fcntl, "ioctl", no_clone)
    extent_bytes, total = 4096, 4 * 4096
    payload = bytes(index % 251 for index in range(total))
    destination = tmp_path / "image.bin"
    original_write = rdata._write_all
    with destination.open("w+b") as stream:
        stream.truncate(total)
        with rdata._StripedImage(stream, total) as image:
            image.part_nbytes = extent_bytes
            image.write_at(0, memoryview(payload))

            def bounded_write(target, raw):
                original_write(target, raw)
                staging = sum(path.stat().st_size for path in Path(image.directory.name).glob("*.bin"))
                assert staging + target.tell() <= total + extent_bytes

            monkeypatch.setattr(rdata, "_write_all", bounded_write)
            image.assemble()
        stream.seek(0)
        assert stream.read() == payload


def test_extent_scratch_directory_is_optional(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("FLAGMEGA_RDATA_EXTENT_TMPDIR", str(scratch))
    with (tmp_path / "image.bin").open("w+b") as stream:
        with rdata._StripedImage(stream, 4096) as image:
            assert Path(image.directory.name).parent == scratch
        with rdata._StripedImage(stream, 4096, require_reflink=True) as image:
            assert Path(image.directory.name).parent == tmp_path
