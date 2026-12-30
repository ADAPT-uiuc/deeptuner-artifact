#!/usr/bin/env bash
# Tier 3: train the full-data baseline from labels timed here, score it, then run tier 2 against it (ae/README.md).
# usage: ae/tier3/run.sh SYSTEM [--smoke]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/../lib/tier3.py" "$@"
