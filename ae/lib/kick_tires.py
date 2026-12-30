"""Kick-tires: the paper's result tables and four plots, drawn from the package's recorded numbers.

usage: python ae/lib/kick_tires.py [SYSTEM|all]
env:   AE_OUT    where results go (default ae/out)

Writes $AE_OUT/kick-tires/: <figure>.pdf and .png, tables.md and figures.json (ae/plots/README.md).
Nothing is downloaded, timed or inferred; no GPU and no AE_DATA are needed.
"""
import os
import sys

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AE, "plots"))
import make  # noqa: E402  (ae/plots/make.py)


def packaged():
    """The systems of ae/systems.yaml in its order; None in a tree without that file."""
    path = os.path.join(AE, "systems.yaml")
    if not os.path.isfile(path):
        return None
    import yaml
    with open(path) as f:
        return list((yaml.safe_load(f) or {}).get("systems") or {})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1 or (argv and argv[0].startswith("-")):
        sys.exit(__doc__)
    system = argv[0] if argv else "all"
    numbers = os.path.join(AE, "expected", "numbers.tsv")
    if not os.path.isfile(numbers):
        sys.exit(f"kick-tires: no {numbers}. This mode draws from the recorded numbers the artifact package holds "
                 "in ae/expected/; a bare checkout of the repository does not have them.")
    out = os.path.join(os.path.abspath(os.environ.get("AE_OUT") or os.path.join(AE, "out")), "kick-tires")
    args = ["--numbers", numbers, "--figure-data", os.path.join(AE, "expected", "figures"), "--out", out, "--strict"]
    names = packaged() if system == "all" else [system]
    status = make.main(args + (["--systems", ",".join(names)] if names else []))
    if status:
        sys.stdout.flush()
        print("kick-tires: failed; the lines above name what is missing", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
