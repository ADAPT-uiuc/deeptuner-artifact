#!/usr/bin/env bash
# Download the artifact's data, check it, and unpack it.
# usage: ae/data/fetch.sh DEST [--train] [--from DIR] [--tier3 DIR]
#   tier1.tar.zst           always: test matrices, shipped runs, eval DBs, lookup tables, configs' files (tier 1)
#   train-matrices.tar.zst  with --train: the training and validation matrices (tiers 2 and 3)
#   --from DIR              read the bundles from DIR instead of downloading them
#   --tier3 DIR             also tier3.tar.zst (the WACO full-data lists' schedule files) and tier3-matrices.tar.zst
#                           (their matrices), taken from DIR when it holds them (ae/README.md, "Tier 3"); implies
#                           --train
# A bundle listed in ae/data/PARTS is downloaded as that many parts and joined.
# Every bundle is checked against ae/data/BUNDLES.sha256 before it is unpacked, and every unpacked file against
# DEST/MANIFEST.sha256 (and MANIFEST-train, MANIFEST-tier3 and MANIFEST-tier3-matrices).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${1:?usage: fetch.sh DEST [--train] [--from DIR] [--tier3 DIR]}"; shift
bundles=(tier1.tar.zst); from=""; tier3=""; train=0
while [ $# -gt 0 ]; do
    case "$1" in
        --train) train=1; shift ;;
        --from) from="${2:?--from DIR}"; shift 2 ;;
        --tier3) tier3="$(cd "${2:?--tier3 DIR}" && pwd)"; train=1; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[ "$train" = 1 ] && bundles+=(train-matrices.tar.zst)
[ -n "$tier3" ] && bundles+=(tier3.tar.zst tier3-matrices.tar.zst)
for t in zstd tar sha256sum; do command -v "$t" >/dev/null || { echo "$t is needed" >&2; exit 2; }; done
record="$(cat "$here/RECORD" 2>/dev/null || true)"
url="${AE_DATA_URL:-https://zenodo.org/records/$record/files}"
if [ -z "$from" ] && [ -z "$record" ]; then
    echo "ae/data/RECORD names no data record yet; use --from DIR with the bundles" >&2; exit 2
fi
mkdir -p "$dest/.bundles"
for b in "${bundles[@]}"; do
    f="$dest/.bundles/$b"
    want="$(awk -v b="$b" '$2 == b {print $1}' "$here/BUNDLES.sha256")"
    [ -n "$want" ] || { echo "$b is not in ae/data/BUNDLES.sha256" >&2; exit 2; }
    if [ ! -f "$f" ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$want" ]; then
        if [ -n "$tier3" ] && [[ "$b" == tier3* ]] && [ -f "$tier3/$b" ]; then
            cp "$tier3/$b" "$f.part"
        elif [ -n "$from" ]; then
            cp "$from/$b" "$f.part"
        else
            echo "downloading $b"
            parts="$(awk -v b="$b" '$1 == b {print $2}' "$here/PARTS")"
            if [ -n "$parts" ]; then
                for i in $(seq -f '%02g' 0 $((parts - 1))); do
                    [ -f "$f.$i" ] && continue
                    curl -fL --retry 5 -C - -o "$f.$i.part" "$url/$b.$i?download=1"
                    mv "$f.$i.part" "$f.$i"
                done
                cat "$f".[0-9][0-9] > "$f.part"
                rm -f "$f".[0-9][0-9]
            else
                curl -fL --retry 5 -C - -o "$f.part" "$url/$b?download=1"
            fi
        fi
        mv "$f.part" "$f"
    fi
    [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$want" ] || { echo "$b: sha256 differs from ae/data/BUNDLES.sha256" >&2; exit 1; }
    echo "unpacking $b"
    zstd -dc "$f" | tar -x -C "$dest"
done
cd "$dest"
for m in MANIFEST.sha256 MANIFEST-train.sha256 MANIFEST-tier3.sha256 MANIFEST-tier3-matrices.sha256; do
    [ -f "$m" ] || continue
    echo "checking $m ($(wc -l < "$m") files)"
    sha256sum --quiet -c "$m"
done
echo "done: export AE_DATA=$(pwd)"
