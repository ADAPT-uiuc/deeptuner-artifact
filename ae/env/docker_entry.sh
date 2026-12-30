#!/usr/bin/env bash
# The image's entry point: run a script of this repository.
# hnswlib_mod is compiled for the build CPU, so on another CPU setup.sh rebuilds it first (about a minute).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
cpu="$(grep -m1 '^flags' /proc/cpuinfo | sha256sum)"
if [ "$cpu" != "$(cat /opt/env/built-for-cpu)" ]; then
    echo "another CPU than the image was built on: building hnswlib_mod again" >&2
    bash ae/env/setup.sh /opt/env > /tmp/setup.log 2>&1 || { tail -n 20 /tmp/setup.log >&2; exit 1; }
    echo "$cpu" > /opt/env/built-for-cpu
fi
exec bash "$@"
