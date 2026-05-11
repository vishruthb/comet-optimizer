#!/bin/bash
set -euo pipefail

# Convenience launcher for the nanochat local Comet benchmark.
# Set NANOCHAT_DIR if the patched nanochat checkout is not adjacent to this repo.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NANOCHAT_DIR="${NANOCHAT_DIR:-$(cd "$REPO_DIR/../nanochat" && pwd)}"

cd "$NANOCHAT_DIR"
exec bash runs/comet_1080ti_core_smoke.sh
