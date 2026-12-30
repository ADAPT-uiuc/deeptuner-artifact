"""Build the tile/xla train/valid/test split used by the recorded runs.

The upstream test split (844 files, hashed names) has config_runtime all zeros: its labels are
withheld for the Kaggle competition. The split used here is

    local test  = upstream valid                  (676 files, held-out program families)
    local valid = 676 files taken from upstream train (same size as local test)
    local train = the remaining 5033 upstream train files

The file lists are fixed in tile_xla_split.json (next to this script), so the result is the same
on every machine. Files are copied unchanged.

Usage:
    # 1. extract the upstream archives npz_tile_xla_{train,valid,test}.tar into data/tile_upstream/
    #    (they unpack to data/tile_upstream/npz/tile/xla/{train,valid,test}/)
    python -m deeptuner.tpugraphs.split_tile_dataset --dry-run
    python -m deeptuner.tpugraphs.split_tile_dataset
    python -m deeptuner.tpugraphs.split_tile_dataset --src-dir <dir containing train/ valid/ test/> --out-dir <dir>
"""

import argparse
import json
import shutil
from pathlib import Path

from .paths import data_root

BASE_DIR = Path(__file__).parent
DEFAULT_SRC = Path(data_root()) / "tile_upstream" / "npz" / "tile" / "xla"
DEFAULT_DST = Path(data_root()) / "tile" / "xla"
MANIFEST = BASE_DIR / "tile_xla_split.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC,
                        help=f"extracted upstream archives (default: {DEFAULT_SRC})")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DST,
                        help=f"output directory (default: {DEFAULT_DST})")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--dry-run", action="store_true", help="check inputs, copy nothing")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing output directory")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())["splits"]

    missing = []
    for split, spec in manifest.items():
        src = args.src_dir / spec["from"]
        if not src.is_dir():
            raise SystemExit(f"Missing upstream split directory: {src}")
        present = {p.name for p in src.glob("*.npz")}
        missing += [f"{spec['from']}/{f}" for f in spec["files"] if f not in present]
    if missing:
        raise SystemExit(
            f"{len(missing)} files from the manifest are not in {args.src_dir} "
            f"(e.g. {missing[:3]}). Extract all three upstream tile archives first."
        )

    if args.out_dir.exists() and not args.overwrite and not args.dry_run:
        raise SystemExit(f"{args.out_dir} exists; pass --overwrite to replace it")

    for split, spec in manifest.items():
        dst = args.out_dir / split
        print(f"{split}: {len(spec['files'])} files from upstream '{spec['from']}' -> {dst}")
        if args.dry_run:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for f in spec["files"]:
            shutil.copy2(args.src_dir / spec["from"] / f, dst / f)
    print("Dry run only; nothing copied." if args.dry_run else "Done.")


if __name__ == "__main__":
    main()
