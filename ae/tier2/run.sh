#!/usr/bin/env bash
# Tier 2: train DT-I and DT-U with live collection and compare them with the shipped baseline (ae/README.md).
# usage: ae/tier2/run.sh SYSTEM [--smoke]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/../lib/tier2.py" "$@"
