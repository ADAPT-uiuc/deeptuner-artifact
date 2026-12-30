"""Build and time SparseTIR kernels for one matrix: the live measurement worker.

Runs under the SparseTIR env's Python (tvm, torch and DGL), not DeepTuner's, and imports nothing
from deeptuner.

    worker.py info OUT.json               the stack and the GPU, after a test compile
    worker.py run REQUEST.json OUT.jsonl  build and time the request's configurations
    worker.py shard SHARD.json            internal: compile some of a request's kernels

A request is {kernel: spmm|sddmm, matrix: path.csr, configs: [line, ...], build_workers: N,
scratch: dir, arch: "device" or e.g. "80", seed: 42, build_timeout_s: N}. A configuration line is
the tables' own: the eight fields of the SpMM or SDDMM results CSVs, comma separated. OUT.jsonl
gets one JSON event a line, flushed: start, built, measuring, record, matrix_failed, restart, done.
A `record` has a config, a status (ok, compile_failed, wrong_result, crashed, invalid, timeout) and,
when ok, time_ms.

With build_workers N >= 1 the kernels are compiled by N independent processes that see no GPU,
exported as libraries, and timed one at a time by this process; with 0 this process builds each
with tvm.build as it goes (the collectors' serial path).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback

KERNELS = ("spmm", "sddmm")
FEAT_SIZE = 256
CWM = 2
SPMM_COLS = ("loop_1", "loop_2", "loop_3", "loop_4", "bind_1", "bind_2", "unroll", "split")
SDDMM_COLS = ("unroll", "bind", "reorder", "i_split", "j_split", "k_split", "vec_size", "group_size")


def die(msg):
    print(f"sparsetir worker: {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


def prepare_path():
    """[S] run_one: tvm.contrib.nvcc takes nvcc from PATH, and running an env's python by path does not add its bin/."""
    os.environ["PATH"] = os.path.join(sys.prefix, "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("CUDA_HOME", sys.prefix)


def find_ccbin():
    """[P] register_cuda_compile: nvcc's host gcc is SPARSETIR_CCBIN, the env's, or a system gcc <= 11 (CUDA 11.6)."""
    named = os.environ.get("SPARSETIR_CCBIN")
    if named:
        if not os.path.exists(named):
            die(f"SPARSETIR_CCBIN={named} does not exist")
        return named
    for name in ("x86_64-conda-linux-gnu-gcc", "gcc"):
        p = os.path.join(sys.prefix, "bin", name)
        if os.path.exists(p):
            return p
    p = shutil.which("gcc")
    if p:
        major = subprocess.run([p, "-dumpversion"], capture_output=True, text=True).stdout.split(".")[0]
        if major.strip().isdigit() and int(major) <= 11:
            return p
    die("no host compiler nvcc can use: none in the env and no gcc <= 11 on PATH; set SPARSETIR_CCBIN")


def visible_device():
    """The first device this process may use, as nvidia-smi names it."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is None:
        return "0"
    first = v.split(",")[0].strip()
    if not first:
        die("CUDA_VISIBLE_DEVICES is empty: no GPU to time on")
    return first


def smi(query, what="--query-gpu"):
    out = subprocess.run(["nvidia-smi", "-i", visible_device(), f"{what}={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        die(f"nvidia-smi failed: {out.stderr.strip() or out.stdout.strip()}")
    return [[x.strip() for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def gpu_info():
    name, uuid, driver, cap, mem = smi("name,uuid,driver_version,compute_cap,memory.total")[0]
    return {"name": name, "uuid": uuid, "driver": driver, "compute_cap": cap, "memory_mib": int(mem)}


def gpu_state():
    """What else is on the GPU now: a timing taken beside another job is marked with it."""
    util, used = smi("utilization.gpu,memory.used")[0]
    others = [r for r in smi("pid,used_memory", "--query-compute-apps")
              if r and r[0].isdigit() and int(r[0]) != os.getpid()]
    return {"utilization_pct": util, "memory_used_mib": used, "other_processes": len(others),
            "other_memory_mib": sum(int(r[1]) for r in others if len(r) > 1 and r[1].isdigit())}


def device_arch(requested):
    """The kernels' -arch: sm_80 as the collectors pin it ([S] L104) on a major-version-8 GPU, else the GPU's own."""
    if requested and requested != "device":
        return str(requested)
    major, minor = gpu_info()["compute_cap"].split(".")
    return "80" if major == "8" else major + minor


def register_cuda_compile(tvm, nvcc, arch, ccbin):
    """[P] L123-146, [D] L103-118: a fatbin for sm_<arch>, compiled with ccbin."""
    @tvm.register_func("tvm_callback_cuda_compile", override=True)
    def _compile_cuda(code, target=None):
        blob = nvcc.compile_cuda(code, target_format="fatbin", arch=f"sm_{arch}", options=["-ccbin", ccbin])
        first = blob[0] if isinstance(blob[0], int) else ord(blob[0])
        if first == ord("/"):
            raise RuntimeError("expected a fatbin, got PTX text")
        return blob


def load_tvm(arch, ccbin):
    import tvm
    import tvm.sparse
    from tvm.contrib import nvcc
    register_cuda_compile(tvm, nvcc, arch, ccbin)
    return tvm


def spmm_lowered(tvm, m, n, nnz):
    """[P] build_lowered_mod L149-160."""
    import kernels
    mod = tvm.IRModule.from_expr(kernels.csrmm)
    p = mod["main"].params
    mod["main"] = mod["main"].specialize({p[5]: m, p[6]: n, p[7]: FEAT_SIZE // CWM // 32, p[8]: nnz, p[9]: CWM})
    return tvm.sparse.lower_sparse_iter(mod)


def spmm_schedule(tvm, mod0, opt):
    """[P] apply_schedule L100-120, the block of [R] bench_config, which produced the tables."""
    sch = tvm.tir.Schedule(mod0)
    outer_blk = sch.get_block("csrmm0")
    inner_blk = sch.get_block("csrmm1")
    (i,) = sch.get_loops(outer_blk)
    j, foo, foi, fi = sch.get_loops(inner_blk)
    L = {"foo": foo, "foi": foi, "fi": fi, "j": j}
    B = {"foo": foo, "foi": foi, "fi": fi}
    U = {"foo": foo, "foi": foi, "fi": fi, "0": 0}
    sch.reorder(L[opt[0]], L[opt[1]], L[opt[2]], L[opt[3]])
    sch.bind(B[opt[4]], "threadIdx.x")
    sch.bind(B[opt[5]], "blockIdx.y")
    if U[opt[6]] != 0:
        sch.unroll(U[opt[6]])
    io, ii = sch.split(i, [None, int(opt[7])])
    sch.bind(io, "blockIdx.x")
    sch.bind(ii, "threadIdx.y")
    init_blk = sch.decompose_reduction(inner_blk, fi)
    ax0, _ax1 = sch.get_loops(init_blk)[-2:]
    sch.bind(ax0, "threadIdx.x")
    return sch


def sddmm_lowered(tvm, m, n, nnz):
    """[D] main L233-240: the preprocessing module and the compute module."""
    import kernels
    mod = tvm.IRModule.from_expr(kernels.sddmm(m, n, FEAT_SIZE, nnz))
    sch = tvm.tir.Schedule(mod)
    sp_iteration = sch.get_sparse_iteration("sddmm")
    i, j, k = sch.get_sp_iters(sp_iteration)
    sch.sparse_fuse(sp_iteration, [i, j])
    mod = tvm.sparse.lower_sparse_iter(sch.mod)
    return tvm.tir.transform.ExtractPreprocess()(mod), tvm.tir.transform.RemovePreprocess()(mod)


def sddmm_preprocess_schedule(tvm, mod_preprocess, factor):
    """[D] L253-261: the binary-search preprocessing, rebuilt for each i_split factor."""
    psch = tvm.tir.Schedule(mod_preprocess)
    blk = psch.get_block("binary_search_block_0_0")
    (pi,) = psch.get_loops(blk)
    io, ii = psch.split(pi, [None, factor])
    psch.bind(ii, "threadIdx.x")
    psch.bind(io, "blockIdx.x")
    return psch


def sddmm_schedule(tvm, mod_sddmm, unroll, tx, ty, vec_size, group_size):
    """[D] time_one L314-359, up to the build: j_split is tx, k_split is ty."""
    sch = tvm.tir.Schedule(mod_sddmm)
    blk = sch.get_block("sddmm0")
    j, k = sch.get_loops(blk)
    ko, kio, kii = sch.split(k, [None, tx, vec_size])
    rf_blk = sch.rfactor(kio, 2)
    j = sch.get_loops(rf_blk)[0]
    joo, joi, ji = sch.split(j, [None, ty, group_size])
    sch.bind(joo, "blockIdx.x")
    sch.bind(joi, "threadIdx.y")
    if unroll:
        sch.unroll(ji)
    sch.reverse_compute_at(blk, joi, True)
    sch.set_scope(rf_blk, 0, "local")
    read_A = sch.cache_read(rf_blk, 0, "local")
    read_B = sch.cache_read(rf_blk, 2, "local")
    write_C = sch.cache_write(blk, 0, "local")
    ko, kio, kii = sch.get_loops(rf_blk)[-3:]
    sch.reorder(ko, ji)
    sch.compute_at(read_A, ji, True)
    ax0, ax1 = sch.split(sch.get_loops(read_A)[-1], [tx, vec_size])
    sch.bind(ax0, "threadIdx.x")
    sch.vectorize(ax1)
    sch.compute_at(read_B, ji, True)
    ax0, ax1 = sch.split(sch.get_loops(read_B)[-1], [tx, vec_size])
    sch.bind(ax0, "threadIdx.x")
    sch.vectorize(ax1)
    sch.reverse_compute_at(write_C, joi, True)
    ax0, ax1 = sch.get_loops(write_C)[-2:]
    sch.vectorize(ax1)
    sch.bind(kio, "threadIdx.x")
    if unroll:
        sch.unroll(kii)
        sch.unroll(ko)
    ax0, ax1, ax2 = sch.get_loops(blk)[-3:]
    sch.reorder(ax1, ax2, ax0)
    sch.bind(ax0, "threadIdx.x")
    if unroll:
        sch.unroll(ax2)
        sch.unroll(ax1)
    return sch


def parse_config(kernel, line):
    """A table line as the values a schedule takes, or ValueError."""
    parts = [p.strip() for p in line.strip().split(",")]
    cols = SPMM_COLS if kernel == "spmm" else SDDMM_COLS
    if len(parts) != len(cols):
        raise ValueError(f"{len(parts)} fields, expected {len(cols)}: {line!r}")
    if kernel == "spmm":
        loops = ("foo", "foi", "fi", "j")
        if any(p not in loops for p in parts[:4]) or sorted(parts[:4]) != sorted(loops):
            raise ValueError(f"loop_1..4 are not a permutation of {loops}: {line!r}")
        if any(p not in loops[:3] for p in parts[4:6]) or parts[6] not in loops[:3] + ("0",):
            raise ValueError(f"bad bind or unroll axis: {line!r}")
        if int(parts[7]) < 1:
            raise ValueError(f"bad split: {line!r}")
        return parts
    booleans = {"True": True, "False": False}
    unroll, bind, reorder = (booleans[p] for p in parts[:3])
    factor, tx, ty, vec, group = (int(p) for p in parts[3:])
    if not (bind and reorder):
        raise ValueError(f"bind and reorder must be True, the collectors' space: {line!r}")
    if min(factor, tx, ty, vec, group) < 1 or tx * vec > FEAT_SIZE:
        raise ValueError(f"bad split or vector size: {line!r}")
    return unroll, factor, tx, ty, vec, group


def build_keys(kernel, line):
    """The kernels a configuration needs, as (key, spec): for SDDMM also its preprocessing."""
    cfg = parse_config(kernel, line)
    main = (_key("k", line.strip()), {"kind": "kernel", "line": line.strip()})
    if kernel == "spmm":
        return [main]
    return [(f"pre{cfg[1]}", {"kind": "preprocess", "factor": cfg[1]}), main]


def _key(prefix, text):
    return prefix + hashlib.sha1(text.encode()).hexdigest()[:20]


class Builder:
    """The schedules of one matrix shape, built into TVM functions."""

    def __init__(self, tvm, kernel, m, n, nnz, arch):
        self.tvm, self.kernel = tvm, kernel
        self.target = f"cuda -arch=sm_{arch}"
        if kernel == "spmm":
            self.mod0 = spmm_lowered(tvm, m, n, nnz)
        else:
            self.pre, self.compute = sddmm_lowered(tvm, m, n, nnz)

    def build(self, spec, target=None):
        tvm = self.tvm
        if spec["kind"] == "preprocess":
            sch = sddmm_preprocess_schedule(tvm, self.pre, spec["factor"])
        elif self.kernel == "spmm":
            sch = spmm_schedule(tvm, self.mod0, parse_config("spmm", spec["line"]))
        else:
            unroll, _factor, tx, ty, vec, group = parse_config("sddmm", spec["line"])
            sch = sddmm_schedule(tvm, self.compute, unroll, tx, ty, vec, group)
        return tvm.build(tvm.sparse.lower_sparse_buffer(sch.mod)["main"], target=target or self.target)


def error_text(e):
    return f"{type(e).__name__}: {e}"[-1200:]


def run_shard(path):
    """Compile a shard's kernels one by one without a GPU; each leaves <key>.so or <key>.err, <key>.now meanwhile."""
    with open(path) as f:
        job = json.load(f)
    prepare_path()
    tvm = load_tvm(job["arch"], job["ccbin"])
    builder = Builder(tvm, job["kernel"], *job["shape"], job["arch"])
    for key, spec in job["items"]:
        base = os.path.join(job["scratch"], key)
        with open(base + ".now", "w"):
            pass
        t0 = time.time()
        try:
            f = builder.build(spec)
            f.export_library(base + ".tmp.so")
            with open(base + ".ms", "w") as out:
                out.write(f"{(time.time() - t0) * 1000:.1f}")
            os.replace(base + ".tmp.so", base + ".so")
        except Exception as e:                      # recorded, not swallowed
            with open(base + ".tmp.err", "w") as out:
                out.write(error_text(e))
            os.replace(base + ".tmp.err", base + ".err")
        os.remove(base + ".now")
    return 0


def parallel_build(job, items, workers, timeout_s, emit):
    """[P] L229-265: processes, not a pool (5.6x slower); a dead or stalled shard loses one kernel and is replaced."""
    scratch = job["scratch"]
    done = lambda k: os.path.exists(os.path.join(scratch, k + ".so")) or os.path.exists(os.path.join(scratch, k + ".err"))
    todo = [(k, s) for k, s in items if not done(k)]
    if not todo:
        return
    workers = min(workers, len(todo))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    def spawn(n, part):
        p = os.path.join(scratch, f"shard_{n}.json")
        with open(p, "w") as f:
            json.dump(dict(job, items=part), f)
        log = open(os.path.join(scratch, f"shard_{n}.log"), "w")
        proc = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "shard", p], env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        log.close()
        return {"proc": proc, "items": part, "n": n, "seen": 0, "since": time.time()}

    shards = [spawn(i, todo[i::workers]) for i in range(workers)]
    spawned = workers
    seen = set()
    while shards:
        time.sleep(0.2)
        for s in list(shards):
            left = [(k, sp) for k, sp in s["items"] if not done(k)]
            n_done = len(s["items"]) - len(left)
            if n_done != s["seen"]:
                s["seen"], s["since"] = n_done, time.time()
            rc = s["proc"].poll()
            stalled = rc is None and time.time() - s["since"] > timeout_s
            if rc is None and not stalled:
                continue
            if stalled:
                s["proc"].kill()
                s["proc"].wait()
            shards.remove(s)
            left = [(k, sp) for k, sp in s["items"] if not done(k)]
            if not left:
                continue
            current = [k for k, _ in left if os.path.exists(os.path.join(scratch, k + ".now"))]
            if not current:
                with open(os.path.join(scratch, f"shard_{s['n']}.log")) as f:
                    die(f"a build process stopped (exit {s['proc'].returncode}) without compiling: "
                        f"{f.read()[-2000:]}")
            with open(os.path.join(scratch, current[0] + ".err"), "w") as f:
                f.write(f"timeout: no build within {timeout_s} s" if stalled
                        else f"the build process died (exit {s['proc'].returncode})")
            rest = [(k, sp) for k, sp in left if k != current[0]]
            if rest:
                shards.append(spawn(spawned, rest))
                spawned += 1
        for k, _ in todo:
            if k not in seen and done(k):
                seen.add(k)
                emit({"event": "built", "key": k})


def read_graph(path):
    """[R] datapath / [D] load_csr L162-175: a WACO binary CSR as a DGL graph."""
    import dgl
    import numpy as np
    from scipy.sparse import coo_matrix

    csr = np.fromfile(path, dtype="<i4")
    num_row, num_col, nnz = int(csr[0]), int(csr[1]), int(csr[2])
    coo = np.zeros((nnz, 2), dtype=int)
    coo[:, 1] = csr[3 + num_row + 1:]
    bins = np.array(csr[4:num_row + 4]) - np.array(csr[3:num_row + 3])
    coo[:, 0] = np.repeat(range(num_row), bins)
    mat = coo_matrix((np.ones(nnz, dtype=int), (coo[:, 0], coo[:, 1])), shape=(num_row, num_col))
    return dgl.from_scipy(mat).int()


def set_seed(seed):
    """[K] L69-77."""
    import numpy as np
    import torch as th
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
        th.cuda.manual_seed_all(seed)
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


class SpmmRun:
    """The operands of one matrix on the GPU and the timing of one SpMM kernel on them."""

    def __init__(self, tvm, g):
        import dgl
        import numpy as np
        import torch as th
        self.tvm, self.th = tvm, th
        indptr, indices, _ = g.adj_sparse("csc")
        m, n, nnz = g.num_dst_nodes(), g.num_src_nodes(), g.num_edges()
        self.shape = (m, n, nnz)
        x = th.rand((n, FEAT_SIZE))
        golden = dgl.ops.copy_u_sum(g, x)
        dev = self.dev = tvm.cuda(0)
        nd = lambda a: tvm.nd.array(a, device=dev)
        indptr_nd = nd(indptr.numpy().astype("int32"))
        indices_nd = nd(indices.numpy().astype("int32"))
        b_nd = nd(x.numpy().reshape(-1).astype("float32"))
        a_nd = nd(np.ones((nnz,)).astype("float32"))
        self.c_nd = nd(np.zeros((n * FEAT_SIZE,), dtype="float32"))
        self.args = [a_nd, b_nd, self.c_nd, indptr_nd, indices_nd]
        self.golden = golden.to("cuda")
        self.c_dev = th.utils.dlpack.from_dlpack(self.c_nd.to_dlpack()).view(-1, FEAT_SIZE)

    def prepare(self, spec, load):
        pass

    def time(self, f, name):
        """[P] L311-329: zero C, run once, check against DGL's result, then time_evaluator(number=5)."""
        self.c_dev.zero_()
        f(*self.args)
        t0 = time.time()
        if not self.th.allclose(self.c_dev, self.golden, rtol=1e-4, atol=1e-7):
            raise AssertionError("wrong_result: the output does not match DGL's")
        return time.time() - t0

    def evaluate(self, holder, name):
        return holder.time_evaluator(name, self.dev, number=5)(*self.args).mean * 1000


class SddmmRun:
    """The operands of one matrix on the GPU and the timing of one SDDMM kernel on them."""

    def __init__(self, tvm, g):
        import dgl
        import numpy as np
        import torch as th
        self.tvm = tvm
        m, n, nnz = g.num_src_nodes(), g.num_dst_nodes(), g.number_of_edges()
        self.shape = (m, n, nnz)
        aa = th.rand(m, FEAT_SIZE).to(th.float32)
        bb = th.rand(n, FEAT_SIZE).to(th.float32)
        cc = th.zeros(nnz).to(th.float32)
        g_gpu = g.to(0)
        with th.no_grad():
            self.golden = dgl.ops.u_dot_v(g_gpu, aa.to(0), bb.to(0)).view(-1).cpu()
        dev = self.dev = tvm.cuda(0)
        nd = lambda a: tvm.nd.array(a, device=dev)
        a_nd = nd(aa.view(-1).numpy())
        b_nd = nd(bb.view(-1).numpy())
        self.c_nd = nd(cc.numpy())
        indptr, indices, _ = g.adj_sparse("csr")
        indptr_nd = nd(indptr.cpu().numpy())
        indices_nd = nd(indices.cpu().numpy())
        mid_nd = nd(np.zeros((nnz,), np.int32))
        self.args = [a_nd, b_nd, self.c_nd, indptr_nd, indices_nd, mid_nd]
        self.mid_factor = None

    def prepare(self, spec, load):
        """Fill the binary-search array the factor's kernels read ([D] L253-266)."""
        if spec["factor"] != self.mid_factor:
            f, _ = load()
            f(*self.args)
            self.mid_factor = spec["factor"]

    def time(self, f, name):
        """[D] time_one L360-365: run once, check with rtol 1e-5, then time_evaluator(number=5)."""
        f(*self.args)
        t0 = time.time()
        self.tvm.testing.assert_allclose(self.c_nd.numpy(), self.golden, rtol=1e-5)
        return time.time() - t0

    def evaluate(self, holder, name):
        return round(holder.time_evaluator(name, self.dev, number=5)(*self.args).mean * 1000, 5)


def is_fatal(text):
    """An error after which the CUDA context is not to be trusted."""
    return any(w in text for w in ("CUDA_ERROR", "cudaError", "CUDA error", "out of memory", "cuda runtime"))


def gpu_taken(text):
    """What to say when an out-of-memory error is other processes' doing (over a tenth of the GPU is theirs)."""
    if "out of memory" not in text.lower():
        return None
    held, total = gpu_state()["other_memory_mib"], gpu_info()["memory_mib"]
    if held <= total / 10:
        return None
    return f"out of GPU memory while other processes hold {held} of {total} MiB; free the GPU and run again"


def run_request(request_path, out_path):
    with open(request_path) as f:
        req = json.load(f)
    unknown = sorted(set(req) - {"kernel", "matrix", "configs", "build_workers", "scratch", "arch", "seed",
                                 "build_timeout_s"})
    if unknown:
        die(f"unknown request keys {unknown}")
    kernel = req["kernel"]
    if kernel not in KERNELS:
        die(f"unknown kernel {kernel!r}; expected one of {KERNELS}")
    workers = int(req["build_workers"])
    scratch = req["scratch"]
    os.makedirs(scratch, exist_ok=True)
    out = open(out_path, "a")

    def emit(event):
        out.write(json.dumps(event) + "\n")
        out.flush()

    prepare_path()
    ccbin = find_ccbin()
    arch = device_arch(req.get("arch"))
    before = gpu_state()

    configs = list(dict.fromkeys(req["configs"]))
    wanted = {}                                         # config -> [(key, spec)]
    for line in configs:
        try:
            wanted[line] = build_keys(kernel, line)
        except (ValueError, KeyError) as e:
            emit({"event": "record", "config": line, "status": "invalid", "detail": error_text(e)})
    if not wanted:
        emit({"event": "done", "gpu_before": before, "gpu_after": gpu_state(), "arch": arch})
        return 0

    tvm = load_tvm(arch, ccbin)
    import tvm.testing                                   # noqa: F401
    set_seed(int(req.get("seed", 42)))
    g = read_graph(req["matrix"])                        # a missing or broken file stops the request
    try:
        run = (SpmmRun if kernel == "spmm" else SddmmRun)(tvm, g)
    except Exception as e:
        text = error_text(e)
        if "out of memory" not in text.lower():
            raise
        if gpu_taken(text):
            emit({"event": "gpu_taken", "error": gpu_taken(text)})
        else:
            emit({"event": "matrix_failed", "error": text})   # the matrix does not fit this GPU
        return 0
    m, n, nnz = run.shape
    emit({"event": "start", "shape": [m, n, nnz], "gpu_before": before, "arch": arch})

    items = list({k: s for keys in wanted.values() for k, s in keys}.items())
    builder = None
    if workers >= 1:
        job = {"kernel": kernel, "shape": [m, n, nnz], "arch": arch, "ccbin": ccbin, "scratch": scratch}
        parallel_build(job, items, workers, float(req["build_timeout_s"]), emit)
    else:
        builder = Builder(tvm, kernel, m, n, nnz, arch)

    cache = {}
    built_ms = {}

    def load(key, spec):
        """(callable, (object with time_evaluator, its name)) for a kernel, built or loaded once."""
        if key not in cache:
            if builder is None:
                base = os.path.join(scratch, key)
                if os.path.exists(base + ".err"):
                    with open(base + ".err") as f:
                        raise BuildFailed(f.read())
                mod = tvm.runtime.load_module(base + ".so")
                cache[key] = (mod.entry_func, (mod, mod.entry_name))
                with open(base + ".ms") as f:
                    built_ms[key] = float(f.read())
            else:
                t0 = time.time()
                try:
                    f = builder.build(spec, target="cuda")
                except Exception as e:
                    raise BuildFailed(error_text(e))
                built_ms[key] = (time.time() - t0) * 1000
                cache[key] = (f, (f, f.entry_name))
        return cache[key]

    order = list(wanted)
    if kernel == "sddmm":
        order.sort(key=lambda c: wanted[c][0][1]["factor"])
    for line in order:
        emit({"event": "measuring", "config": line})
        keys = wanted[line]
        rec = {"event": "record", "config": line}
        try:
            if kernel == "sddmm":
                pkey, pspec = keys[0]
                run.prepare(pspec, lambda: load(pkey, pspec))
            key, spec = keys[-1]
            f, (holder, name) = load(key, spec)
            check_s = run.time(f, name)
            t0 = time.time()
            ms = run.evaluate(holder, name)
            rec.update(status="ok", time_ms=ms, compile_ms=built_ms.get(key), check_ms=check_s * 1000,
                       timing_ms=(time.time() - t0) * 1000, repetitions=5)
        except BuildFailed as e:
            text = str(e)
            rec.update(status="timeout" if text.startswith("timeout:") else "compile_failed", detail=text)
        except AssertionError as e:
            rec.update(status="wrong_result", detail=error_text(e))
        except Exception as e:                             # recorded, not swallowed
            rec.update(status="crashed", detail=error_text(e))
        taken = rec["status"] != "ok" and gpu_taken(rec.get("detail", ""))
        if taken:
            emit({"event": "gpu_taken", "error": taken})     # not this configuration's failure
            return 0
        emit(rec)
        if rec["status"] == "crashed" and is_fatal(rec["detail"]):
            emit({"event": "restart"})
            return 0
    emit({"event": "done", "gpu_before": before, "gpu_after": gpu_state(), "arch": arch})
    return 0


class BuildFailed(RuntimeError):
    pass


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_info():
    """The stack's BUILD_INFO.json, where a build recipe leaves one: in the env, or beside it."""
    for p in (os.environ.get("SPARSETIR_BUILD_INFO"), os.path.join(sys.prefix, "BUILD_INFO.json"),
              os.path.join(os.path.dirname(sys.prefix), "BUILD_INFO.json")):
        if p and os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    if os.environ.get("SPARSETIR_BUILD_INFO"):
        die(f"SPARSETIR_BUILD_INFO={os.environ['SPARSETIR_BUILD_INFO']} does not exist")
    return None


def info(out_path):
    """The stack and the GPU, after one kernel built and run: a broken stack stops here."""
    prepare_path()
    ccbin = find_ccbin()
    gpu = gpu_info()
    arch = device_arch(os.environ.get("SPARSETIR_ARCH") or "device")
    state = gpu_state()
    tvm = load_tvm(arch, ccbin)
    import tvm.testing                                   # noqa: F401
    import dgl
    import numpy as np
    import torch as th
    from tvm._ffi import libinfo
    from tvm.contrib import nvcc                         # noqa: F401
    if not th.cuda.is_available():
        die("torch sees no CUDA device")
    g = dgl.graph((th.tensor([0, 1, 2, 3]), th.tensor([1, 2, 3, 0]))).int()
    run = SpmmRun(tvm, g)
    f = Builder(tvm, "spmm", *run.shape, arch).build(
        {"kind": "kernel", "line": "foo,fi,j,foi,fi,foo,foi,8"}, target="cuda")
    run.time(f, f.entry_name)
    nvcc_v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    cc_v = subprocess.run([ccbin, "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
    lib = libinfo.find_lib_path()[0]
    doc = {"gpu": gpu, "gpu_state": state, "arch": arch, "nvcc": nvcc_v, "ccbin": ccbin, "ccbin_version": cc_v,
           "libtvm_sha256": file_sha256(lib), "torch": th.__version__, "torch_cuda": th.version.cuda,
           "dgl": dgl.__version__, "tvm": tvm.__version__, "numpy": np.__version__,
           "python": sys.version.split()[0], "build_info": build_info(),
           "worker_sha256": file_sha256(os.path.abspath(__file__)),
           "kernels_sha256": file_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.py"))}
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info").add_argument("out")
    r = sub.add_parser("run")
    r.add_argument("request")
    r.add_argument("out")
    sub.add_parser("shard").add_argument("shard")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    try:
        if a.cmd == "info":
            return info(a.out)
        if a.cmd == "shard":
            return run_shard(a.shard)
        return run_request(a.request, a.out)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
