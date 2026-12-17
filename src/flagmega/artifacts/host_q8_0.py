# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cache checkpoint host tables as interleaved ggml Q8_0 blocks."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.artifacts.manifest import hash_file
from flagmega.artifacts.source_verification import file_identity, remember_snapshot_digest, verified_source_digest
from flagmega.errors import ArtifactError


def _convert(target, paths, records, width, *, fp8):
    import numpy as np
    import torch

    from flagmega.ir.ops.nn.quantized.pack_int8_weight import quantize_int8_blocks

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Bound temporary storage independently of the source shard size.
    chunk = (16 << 20) // width
    digest = hashlib.sha256()
    with target.open("wb") as output:
        for record in records:
            source_dtype = "u1" if fp8 else "<u2"
            rows = record["nbytes"] // (width if fp8 else width * 2)
            raw = np.memmap(paths[record["source"]], dtype=source_dtype, mode="r",
                            offset=record["offset"], shape=(rows, width))
            if fp8:
                scale_span = record["weight_scale"]
                scales = np.memmap(paths[scale_span["source"]], dtype="<f4", mode="r",
                                   offset=scale_span["offset"], shape=(rows if scale_span["per_row"] else 1,))
            for first in range(0, rows, chunk):
                last = min(first + chunk, rows)
                encoded = torch.from_numpy(raw[first:last].copy()).to(device)
                values = encoded.view(torch.float8_e4m3fn if fp8 else torch.bfloat16).float()
                if fp8:
                    factors = scales[first:last] if scale_span["per_row"] else scales
                    values *= torch.from_numpy(factors.copy()).to(device)[:, None]
                codes, scales_f16 = quantize_int8_blocks(values.reshape(-1, 32), torch.float16, "ggml_q8_0")
                packed = torch.cat((scales_f16.view(torch.uint8).reshape(-1, 2), codes.view(torch.uint8)), dim=1)
                payload = memoryview(packed.cpu().numpy()).cast("B")
                output.write(payload)
                digest.update(payload)
    return digest.hexdigest()


def snapshot_q8_0_table(checkpoint, paths, records, width, nbytes, name, target, *, fp8=False):
    """Publish a hard link to a verified, checkpoint-keyed Q8_0 conversion."""
    cache = Path(os.environ.get("FLAGMEGA_HOST_Q8_CACHE_DIR") or target.parent)
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / name
    receipt = cached.with_suffix(".json")
    spans = [span for record in records for span in (record, record.get("weight_scale")) if span is not None]
    sources = {paths[span["source"]] for span in spans}
    identities = {source: file_identity(source) for source in sources}
    digests = {source: checkpoint.source_file_digest(source) for source in sources}
    key = ["q8_0/v1", width, fp8, [
        [digests[paths[span["source"]]], span["offset"], span["nbytes"], span.get("per_row")] for span in spans
    ]]
    with cached.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            proof = json.loads(receipt.read_text())
        except (OSError, ValueError):
            proof = {}
        if not isinstance(proof, dict):
            proof = {}
        digest = proof.get("sha256")
        if (proof.get("key") != key or not isinstance(digest, str) or not cached.is_file()
                or cached.stat().st_size != nbytes or verified_source_digest(cached, digest, hash_file) != digest):
            with TemporaryDirectory(prefix=".q8-0-", dir=cache) as directory:
                packed = Path(directory) / cached.name
                digest = _convert(packed, paths, records, width, fp8=fp8)
                if packed.stat().st_size != nbytes or any(
                        file_identity(source) != identity for source, identity in identities.items()
                ):
                    raise ArtifactError("Q8_0 host table length or checkpoint identity changed during conversion.")
                packed.chmod(0o444)
                os.replace(packed, cached)
                packed.write_text(json.dumps({"key": key, "sha256": digest}))
                os.replace(packed, receipt)
        if any(file_identity(source) != identity for source, identity in identities.items()):
            raise ArtifactError("Q8_0 host table source changed during publication.")
        before = file_identity(cached)
        with TemporaryDirectory(prefix=".host-q8-0-", dir=target.parent) as directory:
            link = Path(directory) / target.name
            os.link(cached, link)
            if not target.exists() or not target.samefile(link):
                os.replace(link, target)
        identity = file_identity(target)
        if identity[:4] != before[:4]:
            raise ArtifactError("Q8_0 host table changed while publishing.")
        remember_snapshot_digest(target, digest, identity)
    return digest
