#!/usr/bin/env python3
"""Check the TPUGraphs env: versions, the committed freeze, and the hnswlib fork on CPU.

    ${TPUGRAPHS_PYTHON} scripts/tpugraphs/env/check_env.py

Opens no GPU: the CUDA build of torch is checked by its version strings only.
"""
import argparse
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

failures = []


def check(label, ok, detail=""):
    print(f"  [{'ok ' if ok else 'FAIL'}] {label}{': ' + detail if detail else ''}")
    if not ok:
        failures.append(label)


def pins(text):
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, ver = line.partition("==")
            out[name.lower().replace("_", "-")] = ver
    return out


def check_fork():
    """The fork's 'ip' space scores a pair with the cost model's MLP ($TPUGRAPHS_HOME); upstream returns 1 - dot."""
    import hnswlib
    import numpy as np

    rng = np.random.default_rng(0)
    dim, n = 64, 200
    w = [rng.normal(0, 0.1, s).astype(np.float32) for s in ((64, 64), (64, 64), (64,))]
    b = [rng.normal(0, 0.1, s).astype(np.float32) for s in ((64,), (64,), (1,))]
    configs = rng.normal(0, 1, (n, dim)).astype(np.float32)
    graph = rng.normal(0, 1, (1, dim)).astype(np.float32)

    def leaky(x):
        return np.where(x > 0, x, 0.01 * x)

    with tempfile.TemporaryDirectory() as tmp:
        costmodel = Path(tmp) / "hnswlib" / "TPUGRAPHS_COSTMODEL"
        costmodel.mkdir(parents=True)
        for i in range(3):
            np.savetxt(costmodel / f"weight{i}.txt", w[i].flatten())
            np.savetxt(costmodel / f"bias{i}.txt", b[i].flatten())
        os.environ["TPUGRAPHS_HOME"] = tmp
        l2 = hnswlib.Index(space="l2", dim=dim)
        l2.init_index(max_elements=n, M=16, ef_construction=100)
        l2.add_items(configs, list(range(n)))
        l2.save_index(f"{tmp}/index.bin")
        ip = hnswlib.Index(space="ip", dim=dim)
        ip.load_index(f"{tmp}/index.bin", max_elements=n)
        ip.set_ef(n)
        labels, dist = ip.knn_query(graph, k=10)

    x = configs[labels[0]] + graph[0]
    score = leaky(leaky(x @ w[0].T + b[0]) @ w[1].T + b[1]) @ w[2] + b[2][0]
    check("hnswlib is the fork (ip space is the cost-model MLP)",
          bool(np.allclose(dist[0], score, rtol=1e-4, atol=1e-4)),
          f"max |distance - MLP| = {np.abs(dist[0] - score).max():.2e} over {len(score)} neighbours")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=here / "freeze-cp310-linux_x86_64.txt")
    args = parser.parse_args()

    check("python 3.10", sys.version_info[:2] == (3, 10), platform.python_version())

    import matplotlib
    import numpy
    import pandas
    import scipy
    import torch
    import torch_geometric
    import tqdm
    import yaml

    check("torch 2.5.1", torch.__version__.split("+")[0] == "2.5.1", torch.__version__)
    check("torch built for CUDA 12.4", torch.version.cuda == "12.4", str(torch.version.cuda))
    check("torch-geometric 2.7.0", torch_geometric.__version__ == "2.7.0", torch_geometric.__version__)
    check("numpy 2.2", numpy.__version__.startswith("2.2."), numpy.__version__)
    check("scipy, pandas, matplotlib, PyYAML, tqdm import", True,
          f"{scipy.__version__}, {pandas.__version__}, {matplotlib.__version__}, "
          f"{yaml.__version__}, {tqdm.__version__}")

    listed = subprocess.run([sys.executable, "-I", "-m", "pip", "list", "--format=freeze"],
                            check=True, capture_output=True, text=True).stdout
    have, want = pins(listed), pins(args.freeze.read_text())
    diff = sorted(f"{k}: env {have.get(k)} freeze {want.get(k)}"
                  for k in have.keys() | want.keys() if have.get(k) != want.get(k))
    check(f"every package equals {args.freeze.name}", not diff,
          "; ".join(diff) if diff else f"{len(want)} packages")

    check_fork()

    print("  [not checked] the GPU: no CUDA device is opened; torch's CUDA build is read "
          "from its version strings")
    if failures:
        print(f"  {len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("  All checks passed.")


if __name__ == "__main__":
    main()
