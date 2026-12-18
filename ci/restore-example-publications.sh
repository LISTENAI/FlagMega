#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# The ci/example-publications-taxonomy-v1 tag keeps the generated fixtures
# reachable. Pin its commit to match the checked-in manifests and SVGs.
revision=2d6c308e904c7ae3bfa43cf299a7b1da6152f53f
sm120=examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4
sm90=examples/04-qwen4-35b-a3b/nvidia-h800-iq4
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 https://github.com/flagos-ai/FlagMega.git "$revision"
fi
git archive "$revision" "$sm120/artifacts" "$sm120/figures" "$sm90/artifacts" |
  tar -x --wildcards --skip-old-files '*/artifacts/*.py' '*/figures/*.json'
