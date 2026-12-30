#!/usr/bin/env bash
# Check the stack that build_sparsetir.sh made: import TVM, PyTorch and DGL, build one small SDDMM kernel
# for CUDA, compare its result with DGL's and time it once on the first visible GPU.
# usage: ae/env/check_sparsetir.sh PREFIX
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
prefix="$(cd "$1" && pwd)"
python="$prefix/env/bin/python"
[ -x "$python" ] && [ -f "$prefix/BUILD_INFO.json" ] || {
    echo "no stack under $prefix: run ae/env/build_sparsetir.sh first" >&2; exit 1; }
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cat > "$work/check.py" <<'PY'
import json, os, sys

import numpy as np
import scipy.sparse
import torch
import dgl
import tvm
import tvm.sparse
import tvm.testing
from tvm.contrib import nvcc
from tvm.script import tir as T

prefix = sys.argv[1]
with open(os.path.join(prefix, "BUILD_INFO.json")) as f:
    info = json.load(f)
for key in ("python", "torch", "cuda", "dgl", "tvm", "llvm", "compiler", "sparsetir_commit"):
    print(f"{key}: {info[key]}")
print("nvcc:", info["nvcc"][0])
if not os.path.realpath(tvm.__file__).startswith(os.path.realpath(prefix) + os.sep):
    sys.exit(f"tvm is imported from outside {prefix}: {tvm.__file__}")
if not torch.cuda.is_available():
    sys.exit("no GPU is visible to PyTorch")
major, minor = torch.cuda.get_device_capability(0)
print(f"GPU: {torch.cuda.get_device_name(0)}, compute capability {major}.{minor}")
if (major, minor) > (8, 7):
    sys.exit("nvcc 11.6 cannot compile for this GPU (compute capability above 8.7)")

M = N = 4096
FEAT = 256
rng = np.random.default_rng(0)
csr = scipy.sparse.random(M, N, density=0.005, format="csr", random_state=rng, dtype=np.float32)
csr.sort_indices()
nnz = csr.nnz
a = rng.random((M, FEAT), dtype=np.float32)
b = rng.random((N, FEAT), dtype=np.float32)
graph = dgl.from_scipy(csr).int().to(0)
golden = dgl.ops.u_dot_v(graph, torch.from_numpy(a).to(0), torch.from_numpy(b).to(0))
golden = golden.cpu().numpy().reshape(-1)


@T.prim_func
def sddmm(a: T.handle, b: T.handle, c: T.handle, indptr: T.handle, indices: T.handle) -> None:
    T.func_attr({"global_symbol": "main", "tir.noalias": True, "sparse_tir_level": 2})
    I = T.dense_fixed(4096)
    J = T.sparse_variable(I, (4096, nnz), (indptr, indices), "int32")
    J_detach = T.dense_fixed(4096)
    K = T.dense_fixed(256)
    A = T.match_sparse_buffer(a, (I, K), "float32")
    B = T.match_sparse_buffer(b, (J_detach, K), "float32")
    C = T.match_sparse_buffer(c, (I, J), "float32")

    with T.sp_iter([I, J, K], "SSR", "sddmm") as [i, j, k]:
        with T.init():
            C[i, j] = 0.0
        C[i, j] = C[i, j] + A[i, k] * B[j, k]


schedule = tvm.tir.Schedule(tvm.IRModule.from_expr(sddmm))
iteration = schedule.get_sparse_iteration("sddmm")
i, j, k = schedule.get_sp_iters(iteration)
schedule.sparse_fuse(iteration, [i, j])
lowered = tvm.sparse.lower_sparse_iter(schedule.mod)
preprocess = tvm.tir.transform.ExtractPreprocess()(lowered)
compute = tvm.tir.transform.RemovePreprocess()(lowered)

device = tvm.cuda(0)
zeros = np.zeros(nnz, dtype=np.float32)
args = [
    tvm.nd.array(a.reshape(-1), device),
    tvm.nd.array(b.reshape(-1), device),
    tvm.nd.array(zeros, device),
    tvm.nd.array(csr.indptr.astype(np.int32), device),
    tvm.nd.array(csr.indices.astype(np.int32), device),
    tvm.nd.array(np.zeros(nnz, dtype=np.int32), device),
]

pre = tvm.tir.Schedule(preprocess)
(loop,) = pre.get_loops(pre.get_block("binary_search_block_0_0"))
outer, inner = pre.split(loop, [None, 32])
pre.bind(inner, "threadIdx.x")
pre.bind(outer, "blockIdx.x")
tvm.build(tvm.sparse.lower_sparse_buffer(pre.mod)["main"], target="cuda")(*args)

# The collectors' SDDMM schedule, at one configuration: split 32 in the preprocessing, then
# j_split 16, k_split 1, no unrolling.
sch = tvm.tir.Schedule(compute)
block = sch.get_block("sddmm0")
j, k = sch.get_loops(block)
ko, kio, kii = sch.split(k, [None, 16, 1])
rf = sch.rfactor(kio, 2)
j = sch.get_loops(rf)[0]
joo, joi, ji = sch.split(j, [None, 1, 1])
sch.bind(joo, "blockIdx.x")
sch.bind(joi, "threadIdx.y")
sch.reverse_compute_at(block, joi, True)
sch.set_scope(rf, 0, "local")
read_a = sch.cache_read(rf, 0, "local")
read_b = sch.cache_read(rf, 2, "local")
write_c = sch.cache_write(block, 0, "local")
ko, kio, kii = sch.get_loops(rf)[-3:]
sch.reorder(ko, ji)
for read in (read_a, read_b):
    sch.compute_at(read, ji, True)
    ax0, ax1 = sch.split(sch.get_loops(read)[-1], [16, 1])
    sch.bind(ax0, "threadIdx.x")
    sch.vectorize(ax1)
sch.reverse_compute_at(write_c, joi, True)
ax0, ax1 = sch.get_loops(write_c)[-2:]
sch.vectorize(ax1)
sch.bind(kio, "threadIdx.x")
ax0, ax1, ax2 = sch.get_loops(block)[-3:]
sch.reorder(ax1, ax2, ax0)
sch.bind(ax0, "threadIdx.x")
kernel = tvm.build(tvm.sparse.lower_sparse_buffer(sch.mod)["main"], target="cuda")
kernel(*args)
tvm.testing.assert_allclose(args[2].numpy(), golden, rtol=1e-4)
timer = kernel.time_evaluator(kernel.entry_name, device, number=5)
print(f"SDDMM {M}x{N}, {nnz} nonzeros, {FEAT} features: result equals DGL's, "
      f"{timer(*args).mean * 1000:.5f} ms")
PY
"$python" "$work/check.py" "$prefix"
echo "SparseTIR stack: ok"
