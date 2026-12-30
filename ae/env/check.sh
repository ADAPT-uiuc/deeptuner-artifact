#!/usr/bin/env bash
# Check the env that setup.sh made: imports and versions, MinkowskiEngine on the CPU and, when CUDA is
# visible, on the GPU, and the registered systems. Reports the WACO build if there is one.
# usage: ae/env/check.sh PREFIX
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
prefix="$(cd "$1" && pwd)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
export PATH="$prefix/deeptuner/bin:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
unset PYTHONPATH PYTHONHOME
cd "$repo"

python - <<'PY'
import importlib, os, sys
print("python", sys.version.split()[0])
for name in ("torch", "numpy", "scipy", "sklearn", "pandas", "yaml", "MinkowskiEngine", "hnswlib_mod", "deeptuner"):
    m = importlib.import_module(name)
    print(name, getattr(m, "__version__", ""), m.__file__ if name in ("hnswlib_mod", "deeptuner") else "")
import torch, MinkowskiEngine as ME, deeptuner
if not os.path.realpath(deeptuner.__file__).startswith(os.path.realpath(os.getcwd()) + os.sep):
    sys.exit("deeptuner is imported from outside this checkout: rerun setup.sh")


def convolve(device):
    coords = torch.IntTensor([[0, 0, 0], [0, 1, 1], [0, 2, 3]])
    x = ME.SparseTensor(torch.ones(3, 1), coordinates=coords, device=device)
    y = ME.MinkowskiConvolution(1, 4, kernel_size=3, stride=2, dimension=2).to(device)(x)
    print(f"MinkowskiEngine convolution on {device}: ok, {tuple(y.F.shape)}")


print("torch built with CUDA", torch.version.cuda)
convolve("cpu")
if torch.cuda.is_available():
    print("CUDA visible:", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
    convolve("cuda")
else:
    print("CUDA visible: no (training and the cost model need a GPU)")
PY
python -m deeptuner.cli list-systems
"$prefix/deeptuner-tc/bin/gcc" --version | sed -n 1p
"$prefix/deeptuner-cmake/bin/cmake" --version | sed -n 1p
info="${WACO_HOME:-$repo/build/waco}/executables/BUILD_INFO.json"
if [ -f "$info" ]; then
    python -c 'import json, sys; i = json.load(open(sys.argv[1])); print("WACO build: NUMCORE", i["numcore"], "|", i["platform_class"], "|", i["compiler"])' "$info"
else
    echo "WACO build: none yet (ae/env/build_waco.sh $prefix)"
fi
