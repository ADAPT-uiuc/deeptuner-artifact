#!/usr/bin/env bash
# Tier 1: evaluate the shipped models (ae/README.md).
# usage: ae/tier1/run.sh SYSTEM MODE     MODE: kick-tires, quick, quick-infer or full
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/../lib/tier1.py" "$@"
