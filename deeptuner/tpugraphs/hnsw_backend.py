"""The vendored hnswlib fork, whose "ip" distance is the runtime predictor's output on weights under $TPUGRAPHS_HOME."""
import logging
import os
import subprocess
import sys
import tempfile
from typing import Any, Callable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_PROBE = """
import os, sys
import numpy as np
import hnswlib
weights = os.path.join(sys.argv[1], "hnswlib", "TPUGRAPHS_COSTMODEL")
os.makedirs(weights)
for name, size, value in (("weight0", 4096, 0.0), ("weight1", 4096, 0.0), ("weight2", 64, 0.0),
                          ("bias0", 64, 0.0), ("bias1", 64, 0.0), ("bias2", 1, 7.0)):
    np.savetxt(os.path.join(weights, name + ".txt"), np.full(size, value))
os.environ["TPUGRAPHS_HOME"] = sys.argv[1]
index = hnswlib.Index(space="ip", dim=64)
index.init_index(max_elements=1, M=4, ef_construction=8)
zero = np.zeros((1, 64), dtype=np.float32)
index.add_items(zero, [0])
print(float(index.knn_query(zero, k=1)[1][0][0]))
"""


def _is_fork_answer(returncode: int, stdout: str) -> bool:
    """True when the probe printed 7, the fork's answer; a NaN from another fork fails the bound test."""
    lines = stdout.split()
    try:
        return returncode == 0 and bool(lines) and abs(float(lines[-1]) - 7.0) <= 1e-6
    except ValueError:
        return False


def require_fork() -> None:
    """Fail unless the installed hnswlib is the fork; probed in a child process, since another fork may exit."""
    with tempfile.TemporaryDirectory() as home:
        proc = subprocess.run([sys.executable, "-c", _PROBE, home], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    if not _is_fork_answer(proc.returncode, proc.stdout):
        said = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(f"the installed hnswlib is missing or is not the TPUGraphs fork "
                           f"({said[-1] if said else 'no output'}); build systems/tpugraphs/hnswlib")


class ForkIndex:
    """One run's search: built in "l2", reloaded and searched as "ip"; a multi-threaded build is not deterministic."""

    def __init__(self, run_dir: str, M: int, ef_construction: int, ef_query: int,
                 index_factory: Optional[Callable[..., Any]] = None):
        self.home = os.path.join(os.path.abspath(run_dir), "hnsw_home")
        self.M = M
        self.ef_construction = ef_construction
        self.ef_query = ef_query
        self._factory = index_factory
        self._reported = False

    def _point_fork_here(self) -> None:
        """The run's directory wins over a TPUGRAPHS_HOME set by anyone else."""
        before = os.environ.get("TPUGRAPHS_HOME")
        if before and before != self.home and not self._reported:
            logger.warning(f"TPUGRAPHS_HOME={before} is replaced by this run's {self.home}")
            self._reported = True
        os.environ["TPUGRAPHS_HOME"] = self.home

    def export(self, runtime_predictor: Any) -> None:
        """Write the predictor's three linear layers where the fork reads them."""
        self._point_fork_here()
        directory = os.path.join(self.home, "hnswlib", "TPUGRAPHS_COSTMODEL")
        os.makedirs(directory, exist_ok=True)
        net = runtime_predictor.network
        for idx, wname, bname in ((0, "weight0", "bias0"), (2, "weight1", "bias1"), (4, "weight2", "bias2")):
            np.savetxt(os.path.join(directory, f"{wname}.txt"), net[idx].weight.detach().cpu().numpy().flatten())
            np.savetxt(os.path.join(directory, f"{bname}.txt"), net[idx].bias.detach().cpu().numpy().flatten())

    def nearest(self, embeddings: np.ndarray, query: np.ndarray, k: int) -> List[int]:
        if self._factory is None:
            import hnswlib
            self._factory = hnswlib.Index
        n, dim = embeddings.shape
        l2 = self._factory(space='l2', dim=dim)
        l2.init_index(max_elements=n, M=self.M, ef_construction=self.ef_construction)
        l2.add_items(embeddings, list(range(n)))

        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as tf:
            path = tf.name
        try:
            l2.save_index(path)
            self._point_fork_here()
            ip = self._factory(space='ip', dim=dim)
            ip.load_index(path, max_elements=n)
        finally:
            if os.path.exists(path):
                os.remove(path)
        ip.set_ef(self.ef_query)

        labels, _ = ip.knn_query(query, k=k)
        return labels[0].tolist()
