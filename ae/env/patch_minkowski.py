"""Patch MinkowskiEngine 0.5.4 to compile against torch 1.13 with CUDA 11.6 (usage: patch_minkowski.py SOURCE_DIR)."""
import sys
from pathlib import Path

CHANGES = [
    ("src/spmm.cu", "#include <ATen/cuda/CUDAContext.h>\n",
     "#include <ATen/ATen.h>\n#include <ATen/cuda/CUDAContext.h>\n"),
    ("pybind/extern.hpp", ".def(py::self == py::self)",
     '.def("__eq__",\n'
     "           [](const minkowski::CoordinateMapKey &a,\n"
     "              const minkowski::CoordinateMapKey &b) { return a == b; },\n"
     "           py::is_operator())"),
]

for name, old, new in CHANGES:
    path = Path(sys.argv[1]) / name
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"{path}: expected {old!r} once, found it {text.count(old)} times")
    path.write_text(text.replace(old, new))
    print(f"patched {name}")
