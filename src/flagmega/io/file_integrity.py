# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""File identities, hashes, atomic publication and reflink primitives."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path
from uuid import uuid4

try:
    import fcntl
except ImportError:  # Range-copy assembly is also available without Unix ioctls.
    fcntl = None

FileIdentity = tuple[int, int, int, int, int]
_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_FICLONE = 0x40049409
_FICLONERANGE = 0x4020940D


def stat_identity(stat: os.stat_result) -> FileIdentity:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_identity(path: str | Path) -> FileIdentity:
    return stat_identity(Path(path).stat())


def hash_file(path: str | Path, *, chunk_bytes: int = _HASH_CHUNK_BYTES) -> str:
    """Return the SHA-256 digest using bounded reads."""
    if chunk_bytes <= 0:
        raise ValueError("Hash chunk size must be positive.")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, payload: object, *, indent: int = 2) -> None:
    write_text_atomic(path, json.dumps(payload, indent=indent, sort_keys=True) + "\n")


def write_text_atomic(path: str | Path, content: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=f".{destination.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def clone_file_range(
    src_fd: int, src_offset: int, dst_fd: int, dst_offset: int, nbytes: int, *,
    require_reflink: bool = False,
) -> bool:
    """Clone an exact byte range, or copy it in bounded chunks.

    Return whether a reflink was used. Leave both file positions untouched.
    """
    if min(src_offset, dst_offset, nbytes) < 0:
        raise ValueError("Clone range offsets and length must be non-negative.")
    if nbytes == 0:
        return False  # A length of zero in FICLONERANGE means clone to EOF.
    try:
        if fcntl is None:
            raise OSError(errno.EOPNOTSUPP, "shared extent cloning is unavailable")
        fcntl.ioctl(dst_fd, _FICLONERANGE, struct.pack("qQQQ", src_fd, src_offset, nbytes, dst_offset))
        return True
    except OSError as error:
        if require_reflink or error.errno not in {errno.EOPNOTSUPP, errno.ENOTTY, errno.EXDEV}:
            raise
    remaining = nbytes
    use_pread = hasattr(os, "pread") and hasattr(os, "pwrite")
    saved_src = None if use_pread else os.lseek(src_fd, 0, os.SEEK_CUR)
    saved_dst = None if use_pread else os.lseek(dst_fd, 0, os.SEEK_CUR)
    try:
        while remaining:
            size = min(remaining, _HASH_CHUNK_BYTES)
            if use_pread:
                chunk = os.pread(src_fd, size, src_offset)
            else:
                os.lseek(src_fd, src_offset, os.SEEK_SET)
                chunk = os.read(src_fd, size)
            if not chunk:
                raise OSError(errno.EIO, "Source ended during range copy")
            view = memoryview(chunk)
            while view:
                if use_pread:
                    written = os.pwrite(dst_fd, view, dst_offset)
                else:
                    os.lseek(dst_fd, dst_offset, os.SEEK_SET)
                    written = os.write(dst_fd, view)
                if written <= 0:
                    raise OSError(errno.EIO, "Short write during range copy")
                dst_offset += written
                view = view[written:]
            src_offset += len(chunk)
            remaining -= len(chunk)
    finally:
        if saved_src is not None:
            os.lseek(src_fd, saved_src, os.SEEK_SET)
        if saved_dst is not None:
            os.lseek(dst_fd, saved_dst, os.SEEK_SET)
    return False


def clone_file(source: str | Path, destination: str | Path, *, require_reflink: bool = False) -> bool:
    """Atomically materialize an independent reflink, with copy fallback."""

    source, destination = Path(source), Path(destination)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    with temporary.open("xb"):
        pass
    cloned = True
    try:
        try:
            import fcntl

            with (
                temporary.open("w+b", buffering=0) as output_stream,
                source.open("rb", buffering=0) as input_stream,
            ):
                try:
                    fcntl.ioctl(output_stream.fileno(), _FICLONE, input_stream.fileno())
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    backing = _overlay_clone_source(source, os.fstat(output_stream.fileno()).st_dev)
                    backing = source if backing is None else backing
                    alias = _bind_clone_destination(temporary, backing)
                    if alias is None:
                        raise
                    with (
                        backing.open("rb", buffering=0) as backing_stream,
                        alias.open("r+b", buffering=0) as alias_stream,
                    ):
                        fcntl.ioctl(alias_stream.fileno(), _FICLONE, backing_stream.fileno())
        except (ImportError, OSError):
            temporary.unlink(missing_ok=True)
            if require_reflink:
                raise
            shutil.copyfile(source, temporary)
            cloned = False
        os.replace(temporary, destination)
        return cloned
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _overlay_clone_source(source: Path, destination_device: int, *, mountinfo=None) -> Path | None:
    """Find an exposed upper inode when OverlayFS obscures a same-FS clone.

    This is a filesystem capability check, independent of container paths. Only
    regular upper files with exactly the same inode, size and timestamps are
    accepted. Lower files, metacopy/redirect files and unavailable backing
    mounts retain the ordinary copy implementation.
    """
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            return None
    def unescape(value):
        return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)
    source = source.resolve()
    matches = []
    for line in mountinfo.splitlines():
        fields = line.split()
        try:
            separator = fields.index("-")
            mountpoint = Path(unescape(fields[4]))
            relative = source.relative_to(mountpoint)
        except (ValueError, IndexError):
            continue
        matches.append((len(mountpoint.parts), fields, separator, relative))
    if not matches:
        return None
    _, fields, separator, relative = max(matches, key=lambda item: item[0])
    if fields[separator + 1] != "overlay" or fields[3] != "/":
        return None
    options = dict(part.split("=", 1) for part in fields[separator + 3].split(",") if "=" in part)
    upper = options.get("upperdir")
    if upper is None:
        return None
    candidate = Path(unescape(upper)) / relative
    try:
        actual, underlying = source.stat(), candidate.stat()
        if (not candidate.is_file() or underlying.st_dev != destination_device
                or (actual.st_ino, actual.st_size, actual.st_mtime_ns, actual.st_ctime_ns)
                != (underlying.st_ino, underlying.st_size, underlying.st_mtime_ns, underlying.st_ctime_ns)
                or any(name.endswith(("overlay.metacopy", "overlay.redirect")) for name in os.listxattr(candidate))):
            return None
    except OSError:
        return None
    return candidate


def _bind_clone_destination(destination, source, *, mountinfo=None):
    """Open bind-mounted files through the source mount for VFS remap legality."""
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            return None
    records = []
    for line in mountinfo.splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        def decode(value):
            return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)
        records.append((fields[2], Path(decode(fields[3])), Path(decode(fields[4]))))
    def containing(path):
        # Canonicalize the queried path once, rather than once per mount.
        # Large container mount tables made every source snapshot repeat
        # hundreds of filesystem walks without adding any identity proof.
        path = path.resolve()
        matches = []
        for record in records:
            try:
                relative = path.relative_to(record[2])
            except ValueError:
                continue
            matches.append((len(record[2].parts), record, relative))
        return max(matches, key=lambda item: item[0]) if matches else None
    source_mount, destination_mount = containing(source), containing(destination)
    if source_mount is None or destination_mount is None or source_mount[1][0] != destination_mount[1][0]:
        return None
    _, src, _ = source_mount
    _, dst, relative = destination_mount
    try:
        alias = src[2] / (dst[1] / relative).relative_to(src[1])
        if not alias.samefile(destination):
            return None
    except (ValueError, OSError):
        return None
    return alias


