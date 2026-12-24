#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# The ci/example-publications-taxonomy-v2 tag keeps the generated fixtures
# reachable. Pin its commit to match the checked-in manifests and SVGs.
revision=c2981f3ea571330ae73de7a5a77e885518e1926d
sm120=examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4
sm90=examples/04-qwen4-35b-a3b/nvidia-h800-iq4
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 https://github.com/flagos-ai/FlagMega.git "$revision"
fi
git archive "$revision" "$sm120/artifacts" "$sm120/figures" "$sm90/artifacts" |
  tar -x --wildcards --skip-old-files '*/artifacts/*.py' '*/figures/*.json'
