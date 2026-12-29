#!/usr/bin/env bash
# Runs in the container entrypoint before `vllm serve`. Exits 1 when the patch can't be applied, so
# the slug refuses to boot instead of starting with half its context (see README.md).
set -euo pipefail
python3 "$(dirname -- "${BASH_SOURCE[0]}")/patch_padded_global_blocks.py"
