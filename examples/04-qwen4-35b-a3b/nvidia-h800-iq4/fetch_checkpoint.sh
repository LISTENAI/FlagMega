#!/bin/sh
# Fetch the Qwen4-35B-A3B IQ4_XS GGUF checkpoint (3 shards + the separate PLE shard).
# Resumable: re-running continues a partial download.
set -eu

HF=${HF:-hf}
DEST=${DEST:-./Qwen4-35B-A3B-IQ4_XS}
REPO=Chungulus/Qwen4-35B-A3B-IQ4_XS-GGUF

mkdir -p "$DEST"
"$HF" download "$REPO" --local-dir "$DEST" \
  --include "Qwen4-35B-A3B-IQ4_XS-00001-of-00003.gguf" \
            "Qwen4-35B-A3B-IQ4_XS-00002-of-00003.gguf" \
            "Qwen4-35B-A3B-IQ4_XS-00003-of-00003.gguf" \
            "ple-Qwen4-35B-A3B-IQ4_NL.gguf" \
            "quantization.json" "README.md" "LICENSE"

echo "=== files ==="
ls -l "$DEST"
echo "=== sha256 ==="
(cd "$DEST" && sha256sum ./*.gguf quantization.json 2>/dev/null || true)
echo "=== free space ==="
df -h "$DEST" | tail -1
