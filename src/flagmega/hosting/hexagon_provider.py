# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a FlagMega Hexagon build for ggml (the ggml-flagos Hexagon provider): one manifest per part.

    python -m flagmega.hosting.hexagon_provider --gguf MODEL.gguf --build BUILD [--libs LIBDIR] [--kv-layout llama] \
        [--parts 3] [--prefill-sizes 320,256,64,32,8,2]

BUILD holds the part artifacts decode-s<i> and prefill<N>-s<i>; LIBDIR/prefill<first size>-s<i>/libflagmega_programs.so
(default: BUILD) is the part's multi-program library (program 0 = decode, then the prefill sizes in the given order).
Writes BUILD/decode-s<i>/assets/ggml/{manifest.txt, init.bin, derived.bin}: everything the provider reads, so that it
needs neither FlagMega's Python runtime nor the rdata image (rdata.bin) at run time.

manifest.txt (text, one record per line; a reader refuses records it does not know):
    flagmega-ggml-manifest 2
    target <target>                             FlagMega's artifact target (hexagon-v73 or hexagon-v81)
    artifact <flagmega_artifact_version> <semantic_hash of decode-s<i>>
    kv_layout <llama|paged>                     the KV layout the library's attention reads and writes
    block_count <n>                             the GGUF's (llama.cpp splits layers over n + 1)
    capacity <tokens>                           the programs' KV capacity (max_sequence_length): no chunk passes it
    library <crc32> <bytes> <basename>          zlib CRC-32 of the whole library file
    rdata <bytes>                               the rdata pool (padded to 4 KiB)
    chunk <lo> <hi>                             the rdata pieces the library takes as launch arguments, in order
                                                (the chunk table codegen.cpp.hexagon_chunks compiled into the library;
                                                for a library without one, chunks.txt beside it)
    weight <name> <offset> <bytes> <crc32>      a GGUF tensor's raw bytes at rdata offset; CRC-32 of its first and last
                                                4 KiB, then the size as 8 bytes little endian (checked at load)
    derived <offset> <bytes> <derived.bin off>  a constant the compiler computed (bytes in derived.bin)
    program <id> <rows> <artifact>              a program of the library: its index and tokens per call
    flags <feature,...|->                       the launch-flag features the program honors (after its program
                                                line): skip-head/v1, embedding-panels/v1, valid-rows/v1
    arg <name> <kind> <bytes> <init.bin off|-1> <role>
                                                its launch arguments in signature order (after the program line);
                                                kind: input, state, param, result, pool.<storage>; role: a state's
                                                <state type>.<field> (e.g. paged_attention_kv_cache.seq_lens), else -
The weights' names come from the rdata index: a build packed from a GGUFCheckpoint records, per weight, the GGUF byte
range it is (index v5 programs, artifacts/source_layout.py, with the GGUF's SHA-256); every other entry is a derived
constant. An index without programs (v3, older builds) is named by matching each entry's bytes with the GGUF's
tensors instead.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

from flagmega.artifacts.rdata import read_rdata_index
from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST
from flagmega.codegen.cpp.hexagon_chunks import TABLE_MAGIC, chunks_of
from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import GgufStorage
from flagmega.io.file_integrity import hash_file

MANIFEST_VERSION = 2
SAMPLE = 4096
CHUNK_TABLE_MAGIC = TABLE_MAGIC


class GgufFile:
    """GGUF metadata and raw tensor byte ranges backed by ``flagmega.io.checkpoint_storage.GgufStorage``."""

    def __init__(self, path):
        try:
            self.storage = GgufStorage(path)
        except ImporterError as error:
            if "optional 'gguf' package" in str(error):
                raise SystemExit("the export needs the 'gguf' package (llama.cpp's gguf-py)") from error
            raise SystemExit(str(error)) from error
        self.path = self.storage.path
        self.align = self.storage.alignment
        size = self.path.stat().st_size
        spans = {name: self.storage.raw_tensor_range(name) for name in self.storage.keys}
        starts = sorted(span.offset for span in spans.values()) + [size]
        self.tensors, self.nbytes = {}, {}
        for name, span in spans.items():
            off = span.offset
            self.tensors[name] = (off, next(s for s in starts if s > off) - off)
            self.nbytes[name] = span.nbytes

    def sha256(self):
        """The file's SHA-256 (cached and stat-validated by ``GgufStorage``)."""
        return self.storage.source_file_digest(self.path)

    def value(self, key, default=None):
        return self.storage.metadata(key, default)

    def read(self, name, off, n):
        return self.storage.read_raw_bytes(name, off, n)


def sample_crc(read, nbytes):
    k = min(SAMPLE, nbytes)
    crc = zlib.crc32(read(0, k))
    crc = zlib.crc32(read(nbytes - k, k), crc)
    return zlib.crc32(struct.pack("<Q", nbytes), crc) & 0xFFFFFFFF


def file_crc(path):
    crc, size = 0, 0
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            crc = zlib.crc32(block, crc)
            size += len(block)
    return crc & 0xFFFFFFFF, size


def rdata_entries(artifact):
    """(offset, nbytes) of the artifact's rdata entries, sorted; the image path; and the index."""
    index = read_rdata_index(Path(artifact) / "assets")
    entries = sorted((int(e["offset"]), int(e["nbytes"])) for e in index["entries"])
    return entries, Path(artifact) / "assets" / str(index.get("image", "rdata.bin")), index


_IMAGE_SHA = {}


def rdata_identity(artifact, manifest):
    """What the programs of a part must share: the rdata pool's bytes. A v3 index's digest is the image's; a v5
    index's digest also covers the compiler's buffer names, which differ between a part's programs, so its identity
    is the layout (entries, program destinations and source ranges) plus the image's own SHA-256 (derived bytes)."""
    if manifest["rdata"].get("digest_kind") != SOURCE_LAYOUT_DIGEST:
        return manifest["rdata"]["sha256"]
    index = read_rdata_index(Path(artifact) / "assets")
    image = Path(artifact) / "assets" / str(index.get("image", "rdata.bin"))
    st = image.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if key not in _IMAGE_SHA:
        _IMAGE_SHA[key] = hash_file(image)
    sources = index["sources"]
    entries = tuple(sorted((int(e["offset"]), int(e["nbytes"])) for e in index["entries"]))
    programs = tuple(sorted((tuple(tuple(r) for r in p.get("ranges", [])),
                             tuple((sources[o["source"]]["sha256"], int(o["offset"]), int(o["nbytes"]))
                                   for o in p["operands"]),
                             json.dumps(p["transforms"], sort_keys=True)) for p in index["programs"]))
    return entries, programs, _IMAGE_SHA[key]


def _is_identity_transforms(transforms, nbytes):
    for tr in transforms:
        shape = tr.get("shape") or []
        strides = tr.get("source_strides") or []
        if len(shape) != len(strides) or not shape:
            return False
        prod = 1
        for dim, st in zip(reversed(shape), reversed(strides), strict=True):
            if int(st) != prod:
                return False
            prod *= int(dim)
        if prod != nbytes:
            return False
    return True


def _validate_tensor_pieces(gguf, by_tensor, where):
    names = {}
    for name, pieces in by_tensor.items():
        total = gguf.nbytes[name]
        if len(pieces) > 1 and any(p[1] == total for p in pieces):
            raise SystemExit(f"{where}: GGUF tensor {name} declared for two rdata entries")
        pieces.sort(key=lambda p: p[0])
        g_cur, r_base = 0, pieces[0][2]
        for g_off, n, r_off, key in pieces:
            if g_off != g_cur:
                raise SystemExit(
                    f"{where}: rdata entry {key} is GGUF bytes [+{g_off}, +{n}) of {name}, not a whole tensor"
                )
            if r_off != r_base + g_cur:
                raise SystemExit(
                    f"{where}: GGUF tensor {name} slices are not contiguous in rdata "
                    f"(expected {r_base + g_cur}, got {r_off})"
                )
            g_cur += n
        if g_cur != total:
            raise SystemExit(
                f"{where}: rdata entry {pieces[0][3]} covers {g_cur} of {total} bytes of {name}, not a whole tensor"
            )
        names[r_base] = name
    return names


def declared_names(gguf, index, where):
    """rdata offset -> GGUF tensor name for every weight the index declares (v5 programs). Each GGUF tensor must be
    covered exactly once as one whole untransformed tensor (or a set of contiguous slices that partition both the GGUF
    tensor and rdata with no gap), so the provider places llama.cpp's tensor at that offset as is."""
    sources = index["sources"]
    intervals = sorted((off, off + gguf.nbytes[name], name) for name, (off, _) in gguf.tensors.items())
    starts = [x[0] for x in intervals]

    def find_tensor(off, nbytes):
        idx = bisect.bisect_right(starts, off) - 1
        if idx >= 0:
            t_lo, t_hi, t_name = intervals[idx]
            if t_lo <= off and off + nbytes <= t_hi:
                return t_name, t_lo
        return None, 0

    entries = {e["buffer"]: e for e in index["entries"]}
    if len(entries) != len(index["entries"]):
        raise SystemExit(f"{where}: an rdata buffer has two entries")

    by_tensor = {}
    for program in index["programs"]:
        entry = entries.get(program["buffer"])
        operands = program["operands"]
        transforms = program["transforms"]
        bad_transform = transforms and not _is_identity_transforms(transforms, int(entry["nbytes"]))
        if entry is None or len(operands) != 1 or bad_transform:
            raise SystemExit(f"{where}: rdata program for {program['buffer']} is not one untransformed source range")
        o = operands[0]
        if sources[o["source"]]["sha256"] != gguf.sha256():
            raise SystemExit(f"{where}: built from another GGUF (source sha256 {sources[o['source']]['sha256']}, "
                             f"{gguf.path} is {gguf.sha256()})")
        o_off, o_n = int(o["offset"]), int(o["nbytes"])
        r_off, r_n = int(entry["offset"]), int(entry["nbytes"])
        if r_n != o_n:
            raise SystemExit(f"{where}: rdata entry {entry['key']} is GGUF bytes [{o_off}, +{o_n}), "
                             "not a whole tensor")
        if [list(r) for r in program.get("ranges", [])] != [[r_off, r_n]]:
            raise SystemExit(f"{where}: rdata program for {entry['key']} does not write exactly its entry")
        name, t_lo = find_tensor(o_off, o_n)
        if name is None:
            raise SystemExit(f"{where}: rdata entry {entry['key']} is GGUF bytes [{o_off}, +{o_n}), "
                             "not a whole tensor")
        by_tensor.setdefault(name, []).append((o_off - t_lo, o_n, r_off, entry["key"]))

    return _validate_tensor_pieces(gguf, by_tensor, where)


def coalesce_declared(gguf, entries, declared):
    """Combine contiguous virtual-slice rdata entries belonging to the same declared GGUF tensor."""
    named = []
    i = 0
    while i < len(entries):
        o, n = entries[i]
        name = declared.get(o)
        if name is not None and gguf.nbytes[name] > n:
            want = gguf.nbytes[name]
            span = n
            j = i + 1
            while span < want and j < len(entries) and entries[j][0] == o + span:
                span += entries[j][1]
                j += 1
            if span != want:
                raise SystemExit(f"coalesced weight {name} at rdata {o}: expected {want} B, got {span} B")
            named.append((o, want, name))
            i = j
        else:
            named.append((o, n, name))
            i += 1
    return named


def name_entries(gguf, entries, image):
    """Each rdata entry's GGUF tensor (a tensor of that size, within the GGUF's alignment padding, whose bytes equal
    the entry's), else None (a derived constant)."""
    by_room = {}
    for name, (_, room) in gguf.tensors.items():
        by_room.setdefault(room, []).append(name)
    out = []
    with open(image, "rb") as f:
        for off, n in entries:
            f.seek(off)
            raw, found = None, None
            for room in range(n, n + gguf.align):
                for name in by_room.get(room, ()):
                    raw = raw if raw is not None else hashlib.sha256(f.read(n)).digest()
                    if hashlib.sha256(gguf.read(name, 0, n)).digest() == raw:
                        found = name
                        break
                if found:
                    break
            out.append(found)
    return out


def read_chunks(path, total):
    """A recorded chunk list (lines "lo hi"): contiguous from 0 to the padded rdata end (total)."""
    chunks = [tuple(int(v) for v in line.split()) for line in Path(path).read_text().splitlines() if line.strip()]
    if (not chunks or any(len(c) != 2 or c[0] > c[1] for c in chunks) or chunks[0][0] != 0
            or chunks[-1][1] != total or any(a[1] != b[0] for a, b in zip(chunks, chunks[1:], strict=False))):
        raise SystemExit(f"{path}: not contiguous chunks of the {total}-byte rdata")
    return chunks


def library_chunks(library):
    """Return the rdata chunk table compiled into the library (64-bit little-endian words:
    magic, n, lo/hi pairs, ~sum), or None for a library built without one. The runtime's library check reads
    the same table (flagmega_rt check_chunk_tables)."""
    data = Path(library).read_bytes()
    magic = CHUNK_TABLE_MAGIC.to_bytes(8, "little")
    tables, at = set(), data.find(magic)
    while at >= 0:
        def word(i, base=at):
            return int.from_bytes(data[base + 8 * i:base + 8 * i + 8], "little")
        n = word(1) if at + 24 <= len(data) else 0
        if 0 < n <= 4096 and (len(data) - at) // 8 >= 3 + 2 * n and \
                word(2 + 2 * n) == ~sum(word(i) for i in range(2 + 2 * n)) & (1 << 64) - 1:
            tables.add(tuple((word(2 + 2 * i), word(3 + 2 * i)) for i in range(n)))
        at = data.find(magic, at + 1)
    if len(tables) > 1:
        raise SystemExit(f"{library}: {len(tables)} different rdata chunk tables")
    return list(tables.pop()) if tables else None


def _tensor_raw_bytes(tensor) -> bytes:
    import torch

    contiguous = tensor.contiguous()
    return contiguous.view(torch.uint8).numpy().tobytes() if contiguous.numel() else b""


def program_args(artifact):
    """Launch arguments of an artifact in signature order: ``(name, kind, init_bytes_or_none, nbytes, role)``.

    Derived directly from the artifact's typed ``runtime_binding`` and verified buffer plan.
    """
    import torch

    from flagmega.abi.states.paged_attention import create_paged_attention_state
    from flagmega.artifacts import load_artifact
    from flagmega.ir import DistributedType, RefType, verify_buffer_plan
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    manifest, module = load_artifact(artifact, verify_rdata_payload=False)
    plan = verify_buffer_plan(module)
    binding = manifest["codegen"]["runtime_binding"]
    signature = list(binding["signature"])
    pools = {pool["name"]: pool for pool in binding["pools"]}
    arg_by_name = {arg["name"]: arg for arg in binding["arguments"]}
    tokens_per_call = int(module.metadata.get("tokens_per_call", 1))

    ref_cursors: dict[str, int] = {}
    paged_states: dict[str, dict[str, bytes]] = {}
    capacity, blocks = None, None
    args = []
    for index, name in enumerate(signature):
        if name in pools:
            args.append((name, f"pool.{pools[name]['storage']}", None, int(pools[name]["nbytes"]), "-"))
            continue
        arg = arg_by_name.get(name)
        if arg is None:
            raise SystemExit(f"{artifact}: signature argument {name!r} missing from runtime_binding")
        node_id = str(arg["value"])
        raw_type = module.node_map[node_id].type
        value_type = raw_type.tensor if isinstance(raw_type, DistributedType) else raw_type
        buf = plan.buffer_map[str(arg["buffer"])]
        nbytes = int(buf.nbytes)
        if arg["role"] == "result":
            args.append((name, "result", None, nbytes, "-"))
            continue
        if isinstance(value_type, RefType):
            field_idx = ref_cursors.get(node_id, 0)
            ref_cursors[node_id] = field_idx + 1
            field_name, _ = value_type.fields[field_idx]
            role = f"{value_type.name}.{field_name}"
            init = None
            if value_type.name == "paged_attention_kv_cache":
                if node_id not in paged_states:
                    config = paged_attention_state_config_from_type(value_type)
                    capacity = int(config.max_sequence_length)
                    blocks = int(config.num_blocks)
                    state = create_paged_attention_state(config)
                    paged_states[node_id] = {
                        fname: _tensor_raw_bytes(tensor) for fname, tensor in state.tensor_fields().items()
                    }
                raw = paged_states[node_id][field_name]
                nbytes = len(raw)
                init = raw if any(raw) else None
            args.append((name, "state", init, nbytes, role))
            continue
        kind = "input" if index == 0 else "param"
        init = None
        if name == "last_row":
            tensor = torch.full(
                tuple(d.fixed_value for d in value_type.shape),
                tokens_per_call - 1,
                dtype=getattr(torch, value_type.dtype.value),
            )
            raw = _tensor_raw_bytes(tensor)
            nbytes = len(raw)
            init = raw if any(raw) else None
        args.append((name, kind, init, nbytes, "-"))
    return manifest, tokens_per_call, args, (capacity, blocks)


def write_outputs(out, files):
    """Write each file to a .tmp and rename it over the old one, never in place: a build copied with hard links
    (cp -al) shares these inodes with the original."""
    for name, data in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(out / name)


def record_library(manifest, library):
    """Write the library's CRC-32 and size into a manifest exported before the library was built."""
    crc, size = file_crc(library)
    lines = [f"library {crc:08x} {size} {library.name}" if line.startswith("library ") else line
             for line in manifest.read_text().splitlines()]
    write_outputs(manifest.parent, {manifest.name: ("\n".join(lines) + "\n").encode()})


def _resolve_part_chunks(decode, library, chunks_path, named, total):
    recorded = Path(chunks_path) if chunks_path is not None else (library.parent / "chunks.txt")
    table = None if chunks_path is not None else library_chunks(library)
    if table is not None:
        chunks = table
        if (chunks[0][0] != 0 or chunks[-1][1] != total
                or any(a[1] != b[0] for a, b in zip(chunks, chunks[1:], strict=False))):
            raise SystemExit(f"{library}: its chunk table does not cover the {total}-byte rdata")
        if recorded.is_file() and read_chunks(recorded, total) != chunks:
            raise SystemExit(f"{recorded} differs from the chunk table compiled into {library}")
    elif recorded.is_file():
        chunks = read_chunks(recorded, total)
    else:
        print(f"{library.parent}: no chunks.txt beside the library: chunks computed from the weights' names (they "
              "must be the ones codegen.cpp.hexagon_chunks built the library with)", file=sys.stderr)
        chunks, _ = chunks_of(named)
    for lo, hi in chunks:
        for o, n, name in named:
            if name is not None and o < hi and o + n > lo and not (lo <= o and o + n <= hi):
                raise SystemExit(f"{decode}: weight {name} straddles rdata chunk [{lo}, {hi})")
    return chunks


def _collect_program_records(decode, artifacts):
    init = bytearray()
    records = []
    decode_manifest, decode_rdata, capacity, blocks = None, None, None, set()
    for program, (artifact, rows) in enumerate(artifacts):
        manifest, tokens, args, (cap, nblocks) = program_args(artifact)
        blocks.add(nblocks)
        if capacity is None:
            capacity = cap
        elif cap is not None and cap != capacity:
            raise SystemExit(f"{artifact}: KV capacity {cap}, {decode.name}'s {capacity}")
        if tokens != rows:
            raise SystemExit(f"{artifact}: {tokens} tokens per call, expected {rows}")
        if decode_manifest is None:
            decode_manifest, decode_rdata = manifest, rdata_identity(artifact, manifest)
        elif rdata_identity(artifact, manifest) != decode_rdata:
            raise SystemExit(f"{artifact}: its rdata differs from {decode.name}'s (programs of a part share one rdata)")
        records.append(f"program {program} {rows} {artifact.name}")
        artifact_meta = json.loads((artifact / "artifact.json").read_text())
        flags = artifact_meta.get("codegen", {}).get("hexagon_launch_flags") or []
        records.append("flags " + (",".join(flags) if flags else "-"))
        for name, kind, raw, nbytes, role in args:
            off = -1
            if raw is not None:
                off = len(init)
                init += raw
            records.append(f"arg {name} {kind} {nbytes} {off} {role}")
    return decode_manifest, capacity, blocks, init, records


def export_part(gguf, build, libdir, part, sizes, kv_layout, library_path=None, chunks_path=None,
                decode_name=None, prefill_names=None):
    decode = build / (decode_name or f"decode-s{part}")
    if prefill_names is not None:
        artifacts = [(decode, 1)] + [(build / name, n) for name, n in prefill_names]
    else:
        artifacts = [(decode, 1)] + [(build / f"prefill{n}-s{part}", n) for n in sizes]
    library = Path(library_path) if library_path is not None else (
        libdir / f"prefill{sizes[0]}-s{part}" / "libflagmega_programs.so" if sizes else
        libdir / f"decode-s{part}" / "libflagmega_programs.so"
    )
    entries, image, index = rdata_entries(decode)
    total = (max(o + n for o, n in entries) + 4095) & ~4095
    if "programs" in index:
        declared = declared_names(gguf, index, decode)
        named = coalesce_declared(gguf, entries, declared)
    else:
        print(f"{decode}: rdata index without source programs (v3): naming its entries by their bytes", file=sys.stderr)
        names = name_entries(gguf, entries, image)
        named = [(o, n, name) for (o, n), name in zip(entries, names, strict=True)]
    # The chunks are compiled into the library (flagmega.codegen.cpp.hexagon_chunks):
    # the table it carries is authoritative (the runtime refuses a manifest with other chunks), then the list it was
    # built with, chunks.txt beside it (libraries chunked before the table). Computing it again here only matches
    # when the weights are named exactly as hexagon_chunks named them.
    chunks = _resolve_part_chunks(decode, library, chunks_path, named, total)

    lines = [f"flagmega-ggml-manifest {MANIFEST_VERSION}"]
    derived = bytearray()
    decode_manifest, capacity, blocks, init, records = _collect_program_records(decode, artifacts)
    lines.append(f"target {decode_manifest['target']}")
    lines.append(f"artifact {decode_manifest.get('flagmega_artifact_version')} {decode_manifest.get('semantic_hash')}")
    # One KV block of the whole context is llama.cpp's KV layout ([layer][K/V][cell][kv head][dim]) as FlagMega
    # compiles it (build.py --kv-layout llama); a paged build is llama's only when its sources were rewritten for it
    # (FTT_KV_CELL_MAJOR), which only the caller knows.
    native = blocks == {1}
    if kv_layout is None:
        kv_layout = "llama" if native else "paged"
    elif kv_layout == "paged" and native:
        raise SystemExit(f"{decode}: one KV block of the whole context is the llama layout, not paged")
    elif kv_layout == "llama" and not native:
        print(f"{decode}: KV in {sorted(blocks)} blocks declared llama: the sources must have been rewritten for it",
              file=sys.stderr)
    lines.append(f"kv_layout {kv_layout}")
    arch = gguf.value("general.architecture")
    lines.append(f"block_count {gguf.value(f'{arch}.block_count')}")
    if capacity is None:
        raise SystemExit(f"{decode}: no paged attention state (KV capacity unknown)")
    lines.append(f"capacity {capacity}")
    # 0 bytes for a library that is still to be built: record_library fills it in.
    crc, size = (0, 0) if library_path is not None and not library.is_file() else file_crc(library)
    lines.append(f"library {crc:08x} {size} {library.name}")
    lines.append(f"rdata {total}")
    lines += [f"chunk {lo} {hi}" for lo, hi in chunks]
    with open(image, "rb") as f:
        for o, n, name in named:
            if name is None:
                f.seek(o)
                lines.append(f"derived {o} {n} {len(derived)}")
                derived += f.read(n)
            else:
                crc_val = sample_crc(lambda a, k, name=name: gguf.read(name, a, k), n)
                lines.append(f"weight {name} {o} {n} {crc_val:08x}")
    lines += records
    out = decode / "assets" / "ggml"
    out.mkdir(parents=True, exist_ok=True)
    write_outputs(out, {"init.bin": bytes(init), "derived.bin": bytes(derived),
                        "manifest.txt": ("\n".join(lines) + "\n").encode()})
    n_w = sum(1 for _, _, name in named if name is not None)
    print(f"{out}/manifest.txt: {len(artifacts)} programs, {n_w} weights, {len(named) - n_w} derived "
          f"({len(derived)} B), {len(chunks)} chunks, library {crc:08x}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--libs", type=Path, default=None)
    ap.add_argument("--kv-layout", default=None, choices=("llama", "paged"),
                    help="default: from the build (one KV block: llama); llama on a paged build declares sources "
                         "rewritten for llama.cpp's layout (FTT_KV_CELL_MAJOR)")
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="320,256,64,32,8,2")
    args = ap.parse_args(argv)
    gguf = GgufFile(args.gguf)
    sizes = [int(s) for s in args.prefill_sizes.split(",") if s]
    for part in range(args.parts):
        export_part(gguf, args.build, args.libs or args.build, part, sizes, args.kv_layout)


if __name__ == "__main__":
    main()
