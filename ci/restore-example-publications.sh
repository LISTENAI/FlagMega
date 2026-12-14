#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Trusted FlagMega revision holding the original example publications.
revision=1fc8128edeeb530d1fc08d611101b3e634db4b7d
sm120=examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti
sm90=examples/04-qwen4-35b-a3b-iq4/nvidia-h800
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 https://github.com/flagos-ai/FlagMega.git "$revision"
fi
git archive "$revision" "$sm120/artifacts" "$sm120/figures" "$sm90/artifacts" |
  tar -x --wildcards --skip-old-files \
    --transform="s|^$sm120/|examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/|" \
    --transform="s|^$sm90/|examples/04-qwen4-35b-a3b/nvidia-h800-iq4/|" \
    '*/artifacts/*.py' '*/figures/*.json'
