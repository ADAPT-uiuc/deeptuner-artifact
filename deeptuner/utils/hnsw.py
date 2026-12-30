"""The HNSW library: WACO's hnswlib_mod, which scores with the cost model's MLP."""
import os
import warnings

try:
    import hnswlib_mod as hnswlib
    MLP_GUIDED = True
except ImportError as err:
    if os.environ.get("DEEPTUNER_ALLOW_PLAIN_HNSWLIB") != "1":
        raise ImportError(
            "hnswlib_mod is not installed: pip install -e deeptuner/systems/waco/hnswlib. "
            "Set DEEPTUNER_ALLOW_PLAIN_HNSWLIB=1 to run with plain hnswlib (inner product, "
            "not the MLP-guided space).") from err
    import hnswlib
    MLP_GUIDED = False
    warnings.warn("HNSW search uses plain hnswlib, not hnswlib_mod: results are not the HNSW arm")
