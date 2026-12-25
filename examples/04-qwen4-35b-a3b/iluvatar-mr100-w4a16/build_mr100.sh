#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    echo "Usage: $0 [--tuned] <output.so>" >&2
    exit 2
}

tuned=0
output=""
if [ "$#" -eq 1 ]; then
    if [ -z "$1" ] || [ "$1" = "--tuned" ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
        usage
    fi
    output="$1"
elif [ "$#" -eq 2 ] && [ "$1" = "--tuned" ]; then
    if [ -z "$2" ]; then
        usage
    fi
    tuned=1
    output="$2"
else
    usage
fi

case "$output" in
    */)
        echo "Error: output path must be a file path: $output" >&2
        exit 1
        ;;
esac

if [ -e "$output" ] || [ -L "$output" ]; then
    echo "Error: output already exists: $output" >&2
    exit 1
fi

out_dir="$(dirname -- "$output")"
if [ ! -d "$out_dir" ]; then
    echo "Error: output directory does not exist: $out_dir" >&2
    exit 1
fi

script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
render_script="$script_dir/render_mr100.py"
if [ ! -f "$render_script" ]; then
    echo "Error: missing renderer script: $render_script" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 not found in PATH" >&2
    exit 1
fi

tmp_dir="$(mktemp -d "$out_dir/.mr100.XXXXXXXX")"
cleanup() {
    if [ -n "${tmp_dir:-}" ] && [ -d "$tmp_dir" ]; then
        rm -rf -- "$tmp_dir"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 "$render_script" --repo-root "$repo_root" --reference-dir "$tmp_dir"
dense_src="$tmp_dir/q4_dense_exact.cu"
grouped_src="$tmp_dir/q4_grouped_exact.cu"

if [ "$tuned" -eq 0 ]; then
    clang++ \
        -x ivcore \
        --cuda-path=/usr/local/corex \
        --cuda-gpu-arch=ivcore11 \
        -O3 \
        -ffp-contract=off \
        -std=c++17 \
        -shared \
        -fPIC \
        "$dense_src" \
        "$grouped_src" \
        -L/usr/local/corex/lib64 \
        -lcudart \
        -o "$tmp_dir/reference.so"
    ln "$tmp_dir/reference.so" "$output"
    exit 0
fi

tmp_cu="$tmp_dir/mr100_tuned.cu"
python3 "$render_script" --repo-root "$repo_root" --output "$tmp_cu"

clang++ \
    -x ivcore \
    --cuda-path=/usr/local/corex \
    --cuda-gpu-arch=ivcore11 \
    -O3 \
    -ffp-contract=off \
    -std=c++17 \
    -shared \
    -fPIC \
    -I "$tmp_dir" \
    "$tmp_cu" \
    -L/usr/local/corex/lib64 \
    -lcudart \
    -o "$tmp_dir/tuned.so"
python3 - "$tmp_dir/tuned.so" "$output" <<'PYTHON'
import sys
from pathlib import Path
from flagmega.io.file_integrity import hash_file, write_json_atomic

source, dest = map(Path, sys.argv[1:])
stamp = dest.with_suffix(dest.suffix + ".json")
if stamp.exists() or stamp.is_symlink():
    raise FileExistsError(stamp)
digest = hash_file(source)
dest.hardlink_to(source)
write_json_atomic(stamp, {"name": dest.name, "sha256": digest, "target": "iluvatar-mr100"})
PYTHON
