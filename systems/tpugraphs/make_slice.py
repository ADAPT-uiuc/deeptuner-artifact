#!/usr/bin/env python3
"""Link the first N programs (by name) of each split of the prepared tile data into another directory:
the data of the smoke config and of short checks."""
import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="a directory holding train/, valid/ and test/")
    parser.add_argument("dst", help="where the slice goes")
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--valid", type=int, default=8)
    parser.add_argument("--test", type=int, default=8)
    args = parser.parse_args()
    for split in ("train", "valid", "test"):
        src = os.path.abspath(os.path.join(args.src, split))
        names = sorted(n for n in os.listdir(src) if n.endswith(".npz"))[:getattr(args, split)]
        if not names:
            raise SystemExit(f"no .npz programs in {src}")
        dst = os.path.join(args.dst, split)
        os.makedirs(dst, exist_ok=True)
        extra = sorted(set(n for n in os.listdir(dst) if n.endswith(".npz")) - set(names))
        if extra:
            raise SystemExit(f"{dst} holds {len(extra)} other programs; use a new directory")
        for name in names:
            path = os.path.join(dst, name)
            if not os.path.lexists(path):
                os.symlink(os.path.join(src, name), path)
        print(f"{split}: {len(names)} programs")


if __name__ == "__main__":
    main()
