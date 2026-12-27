#!/bin/bash
set -euo pipefail

# Convenience launcher for the nanochat local Comet benchmark.
# Set NANOCHAT_DIR if the patched nanochat checkout is not adjacent to this repo.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NANOCHAT_DIR="${NANOCHAT_DIR:-$REPO_DIR/../nanochat}"
launcher="runs/comet_1080ti_core_smoke.sh"

if [[ ! -f "$NANOCHAT_DIR/$launcher" ]]; then
    printf 'Missing %s/%s\n' "$NANOCHAT_DIR" "$launcher" >&2
    printf 'Set NANOCHAT_DIR to a patched nanochat checkout containing %s.\n' "$launcher" >&2
    exit 1
fi

cd "$NANOCHAT_DIR"
exec bash "$launcher" "$@"
