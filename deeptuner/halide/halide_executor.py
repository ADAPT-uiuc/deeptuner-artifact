from __future__ import annotations

from ..core.executors import _run_and_capture
from ..core.executors import ProgramExecutor, ExecutionResult
from ..utils.execution_db import get_global_db
from .spaces import (
    PIPELINE_FEATS_FILE_NAME,
    SAMPLE_FILE_NAME,
    Sample,
    sample_dir,
    short,
    write_program_meta,
)
from .halide_dataset import HalideSampleParser
from .benchmark_workers import pin_prefix, resolve_benchmark_workers
from .errors import WeightsLoadError
from . import step_timing
from pathlib import Path
import os
import logging
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import List
import glob
import shlex


_WEIGHTS_LOADED_MARKER = "generic read (torchscript): Successfully loaded"
_WEIGHTS_FAILED_MARKERS = (
    "could not load weights into generic format",
    "TorchScript: parameter not found",
    "TorchScript: empty tensor",
    "File does not exist",
    "weights could not be loaded from",
)

_BENCH_CACHE_ERROR_MARKERS = ("buffer cache", "unknown argument name")


class HalideExecutor(ProgramExecutor):
    def __init__(self, config: dict[str, any]):
        self.running_sample_num = 0
        super().__init__(config)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.log = logging.getLogger("schedule_space")

        self._promote_lock = threading.Lock()
        self._promoted: set[Path] = set()

        self._rungen_obj = self._precompile_rungen_main()

        self._bench_cache_lock = threading.Lock()
        self._bench_cache_dir: Path | None = None
        self._bench_input_args: list[str] = []
        self._bench_cache_state = "off"
        self._bench_input_names = tuple(
            self.cfg.get('halide', {}).get('training', {}).get(
                'benchmark_input_names', self.BENCH_INPUT_NAMES))
        self._resolve_bench_input_cache()

    BENCH_INPUT_NAMES = (
        "input",
        "uint8_weights", "uint16_weights", "uint32_weights",
        "int8_weights", "int16_weights", "int32_weights",
        "float32_weights",
    )

    def _cached_input_args(self, cache: Path) -> list[str]:
        """Positional `name=cached:...` argv for each input; a named input overrides --estimate_all's default buffer."""
        return [f"{n}=cached:{cache / f'{n}.buf'}:estimate_then_auto"
                for n in self._bench_input_names]

    def _missing_cache_buffers(self, cache: Path) -> list[str]:
        return [n for n in self._bench_input_names
                if not (cache / f"{n}.buf").is_file()]

    def _resolve_bench_input_cache(self) -> None:
        """Cache state from the config: filling inputs costs ~1.4 s a benchmark for the same ~166 MB each time."""
        training = self.cfg.get('halide', {}).get('training', {})
        cache_dir = training.get('benchmark_input_cache')
        if not cache_dir:
            return

        if not training.get('cache_input_estimates', True):
            self.log.info(
                "cache_input_estimates is false: every benchmark will fill its "
                "own inputs (~1.4s each), as runs did before the cache "
                "existed. The cache at %s is left untouched.", cache_dir,
            )
            return

        cache = Path(cache_dir)
        self._bench_cache_dir = cache
        missing = self._missing_cache_buffers(cache)
        if not missing:
            self._bench_input_args = self._cached_input_args(cache)
            self._bench_cache_state = "ready"
            self.log.info("Benchmark inputs served from cache at %s", cache)
            return

        self._bench_cache_state = "pending"
        self.log.info(
            "benchmark_input_cache %s is missing %d of %d buffers (%s); it "
            "will be generated from the first bench binary this run builds, "
            "and every benchmark after that will use it.",
            cache, len(missing), len(self._bench_input_names),
            ", ".join(missing[:3]) + ("..." if len(missing) > 3 else ""),
        )

    def _ensure_bench_input_cache(self, bench_binary: str) -> list[str]:
        """Build the cache if pending; returns the argv to use. Any bench binary of one generator build can dump it."""
        with self._bench_cache_lock:
            if self._bench_cache_state != "pending":
                return self._bench_input_args
            cache = self._bench_cache_dir
            if not self._missing_cache_buffers(cache):
                self._bench_input_args = self._cached_input_args(cache)
                self._bench_cache_state = "ready"
                return self._bench_input_args
            self._bench_cache_state = "building"

        staging = cache.parent / f".{cache.name}.staging_{os.getpid()}"
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True)
            self.log.info("Generating benchmark input cache from %s", bench_binary)
            result = subprocess.run(
                [bench_binary, "--estimate_all", f"--dump_inputs={staging}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=600,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"{bench_binary} --dump_inputs exited {result.returncode}: "
                    f"{result.stderr.strip()[-500:]}"
                )
            still_missing = self._missing_cache_buffers(staging)
            if still_missing:
                raise RuntimeError(
                    f"dump wrote no buffer for {', '.join(still_missing)}. The "
                    f"generator's inputs may not match "
                    f"halide.training.benchmark_input_names."
                )
            cache.mkdir(parents=True, exist_ok=True)
            for name in self._bench_input_names:
                os.replace(staging / f"{name}.buf", cache / f"{name}.buf")
        except Exception as e:
            with self._bench_cache_lock:
                self._bench_cache_state = "failed"
            self.log.warning(
                "Could not generate the benchmark input cache at %s (%s). "
                "Benchmarks will fill their own inputs, as they did before; "
                "the run is unaffected apart from taking longer.",
                cache, e,
            )
            return []
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        with self._bench_cache_lock:
            self._bench_input_args = self._cached_input_args(cache)
            self._bench_cache_state = "ready"
            args = self._bench_input_args
        self.log.info(
            "Benchmark input cache ready at %s; the rest of this run's "
            "benchmarks will read their inputs instead of filling them.", cache,
        )
        return args

    def _disable_bench_input_cache(self, reason: str) -> None:
        """Stop using the cache for the rest of the run."""
        with self._bench_cache_lock:
            if self._bench_cache_state == "failed" and not self._bench_input_args:
                return
            self._bench_input_args = []
            self._bench_cache_state = "failed"
        self.log.error(
            "Disabling the benchmark input cache for the rest of this run: %s. "
            "Benchmarks will fill their own inputs. Delete %s and regenerate it "
            "with scripts/build_bench_input_cache.py if the generator changed.",
            reason, self._bench_cache_dir,
        )

    def _precompile_rungen_main(self) -> str:
        """Compile RunGenMain.cpp to a .o file once, return its path."""
        halide_install = self.cfg['system']['env']['HALIDE_INSTALL_ROOT']
        cxx_x86 = self.cfg['system']['env']['CXX_X86']
        cxx_flags = self.cfg['system']['env']['CXXFLAGS_X86']

        src_path = os.path.join(halide_install, "share", "tools", "RunGenMain.cpp")
        obj_path = os.path.join(halide_install, "share", "tools", "RunGenMain.o")

        if os.path.exists(obj_path) and os.path.getmtime(obj_path) >= os.path.getmtime(src_path):
            self.log.info("Using precompiled RunGenMain.o")
            return obj_path

        self.log.info("Precompiling RunGenMain.cpp -> RunGenMain.o")
        cmd = [
            cxx_x86, *shlex.split(cxx_flags),
            "-I", f"{halide_install}/include",
            "-I", f"{halide_install}/share/tools",
            "-fPIE", "-c", src_path,
            "-o", obj_path,
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            self.log.error("Failed to precompile RunGenMain.cpp: %s", result.stderr)
            return src_path  # fall back to compiling from source each time
        return obj_path

    def _corpus_root(self, corpus: str) -> Path:
        if corpus == "train":
            return Path(self.cfg['system']['env']['SAMPLES_SAVE_DIR'])
        if corpus == "val":
            return Path(self.cfg['system']['env']['VAL_SAMPLES_SAVE_DIR'])
        raise ValueError(f"unknown corpus {corpus!r}; expected 'train' or 'val'")

    def _batch_dir(self, sample: Sample, corpus: str) -> Path:
        return self._corpus_root(corpus) / f"batch_{short(sample.program.hash)}"

    def _sample_dir(self, sample: Sample, corpus: str) -> Path:
        return sample_dir(self._corpus_root(corpus), sample)

    def build(self, sample: Sample, mode: str) -> str | None:
        """Sample dir (sampling:*), bench binary (train, val) or batch dir (nearestNeighbor); None on failure."""
        if mode.startswith("sampling:"):
            corpus = mode[len("sampling:"):]
            if corpus not in ("train", "val"):
                self.log.error("invalid sampling corpus %r in mode %r", corpus, mode)
                return None
            return self._build_sampling(sample, corpus)
        if mode == "nearestNeighbor":
            return self._build_nearest_neighbor(sample)
        if mode in ("train", "val"):
            return self._build_compile(sample, mode)
        self.log.error(
            "invalid build mode %r; expected sampling:train, sampling:val, "
            "train, val or nearestNeighbor", mode,
        )
        return None

    def _build_sampling(self, sample: Sample, corpus: str) -> str | None:
        """Run the generator, finalize the Schedule, promote the staging dir."""
        seed = sample.schedule.search_params[2]
        batch_dir = self._batch_dir(sample, corpus)
        staging = batch_dir / f".staging_{os.getpid()}_{seed}"

        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)

        choices_path = staging / "rng_choices.txt"
        choices_path.write_text(
            "\n".join(str(v) for v in sample.program.config) + "\n"
        )
        write_program_meta(staging, sample.program)

        try:
            result = self.run_generator(
                generator_bin=self.cfg['system']['env']['GENERATOR'],
                out_dir=str(staging),
                max_stages=sample.program.max_stages,
                weights_path=self.cfg['system']['env']['HL_WEIGHTS_DIR'],
                weights_input_format=self.cfg['system']['env']['HL_WEIGHTS_INPUT_FORMAT'],
                custom_model_type=self.cfg['system']['env']['HL_CUSTOM_MODEL_TYPE'],
                halide_install=self.cfg['system']['env']['HALIDE_INSTALL_ROOT'],
                autosched_bin=self.cfg['system']['env']['AUTOSCHED_BIN'],
                rng_choices_file=choices_path if sample.program.config else None,
                rng_log_file=str(staging / "rng_log.txt"),
                beam_search_params=sample.schedule.search_params,
                pipeline_seed=sample.program.seed,
                num_cores=self.cfg.get('system', {}).get('num_cores', os.cpu_count() or 1),
                target=self.cfg['system']['env']['TARGET'],
            )
        except subprocess.TimeoutExpired as e:
            self.log.error("Generator timed out for seed %d: %s", seed, e)
            self._park_failed(staging, batch_dir, seed, e.stderr)
            return None

        (staging / "generator_stdout.txt").write_text(result.stdout)

        if result.returncode != 0:
            self.log.error("Generator exited with code %d (seed %d)",
                           result.returncode, seed)
            self._park_failed(staging, batch_dir, seed, result.stderr)
            return None

        features = HalideSampleParser.parse_schedule_features(
            str(staging / "random_pipeline.featurization")
        )
        if features is None:
            self.log.error(
                "Generator succeeded but its featurization is unusable "
                "(missing, truncated, or NaN/negative features) for seed %d",
                seed,
            )
            self._park_failed(staging, batch_dir, seed, result.stderr)
            return None

        sample.schedule.finalize(features)
        self.log.info("Generator succeeded (exit 0), schedule %s",
                      short(sample.schedule.hash))

        return self._promote(staging, self._sample_dir(sample, corpus))

    def _promote(self, staging: Path, dest: Path) -> str:
        """Rename a staging dir to its hash name; a schedule found again reuses the existing dir and still counts."""
        with self._promote_lock:
            if dest in self._promoted:
                self.log.info(
                    "Schedule %s was already produced in this run by another "
                    "search; reusing it and discarding the redundant staging "
                    "copy", dest.name,
                )
                shutil.rmtree(staging, ignore_errors=True)
                return str(dest)
            if dest.is_dir():
                if (dest / SAMPLE_FILE_NAME).exists():
                    self.log.info(
                        "Schedule %s already present and benchmarked; reusing "
                        "it and discarding the redundant staging copy",
                        dest.name,
                    )
                    shutil.rmtree(staging, ignore_errors=True)
                    self._promoted.add(dest)
                    return str(dest)
                self.log.info("Replacing incomplete sample dir %s", dest)
                shutil.rmtree(dest)
            os.replace(staging, dest)
            self._promoted.add(dest)
        return str(dest)

    def _park_failed(self, staging: Path, batch_dir: Path, seed: int,
                     stderr: str | bytes | None = None) -> None:
        """Keep a failed generator run's artifacts and stderr; the dir has no .sample, so the dataset walk skips it."""
        failed_dir = batch_dir / f"failed_{seed}_{os.getpid()}"
        if stderr:
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", "replace")
            try:
                (staging / "generator_stderr.txt").write_text(stderr)
            except OSError as e:
                self.log.error("Could not save generator stderr for seed %d: %s",
                               seed, e)
        try:
            if failed_dir.exists():
                shutil.rmtree(failed_dir)
            os.replace(staging, failed_dir)
            self.log.error("Generator artifacts parked at %s", failed_dir)
        except OSError as e:
            self.log.error("Could not park failed staging dir %s: %s", staging, e)

    def _build_compile(self, sample: Sample, corpus: str) -> str | None:
        build_dir = self._sample_dir(sample, corpus)
        if not build_dir.is_dir():
            self.log.error(
                "Nothing to compile: %s does not exist. build(mode='%s') "
                "expects build(mode='sampling:%s') to have run first.",
                build_dir, corpus, corpus,
            )
            return None

        out_dir = str(build_dir)
        compiled = self.compile_cpp(
            self.cfg['system']['env']['CXX_X86'],
            self.cfg['system']['env']['CXXFLAGS_X86'],
            out_dir,
            self.cfg['system']['env']['HALIDE_INSTALL_ROOT'],
            self.cfg['system']['env']['HALIDE_ROOT'],
            self.cfg['system']['env']['RUNTIME'],
            self.cfg['system']['env']['LDFLAGS_X86'],
        )

        (build_dir / "gpp_stdout.txt").write_text(compiled.stdout)
        (build_dir / "gpp_stderr.txt").write_text(compiled.stderr)

        if compiled.returncode != 0:
            self.log.error("g++ exited with code %d", compiled.returncode)
            self.log.error("stderr saved to %s", build_dir / "gpp_stderr.txt")
            return None

        self.log.info("g++ succeeded (exit 0)")
        return str(build_dir / "bench")

    def _build_nearest_neighbor(self, sample: Sample) -> str | None:
        """Dump a program's pipeline features, no schedule searched; returns the batch dir by program hash, or None."""
        build_dir = (Path(self.cfg['system']['env']['NN_SAMPLES_SAVE_DIR'])
                     / f"batch_{short(sample.program.hash)}")
        build_dir.mkdir(parents=True, exist_ok=True)
        feats_path = build_dir / PIPELINE_FEATS_FILE_NAME

        if feats_path.exists():
            self.log.info("Reusing cached pipeline features for %s",
                          short(sample.program.hash))
            return str(build_dir)

        choices_path = build_dir / "rng_choices.txt"
        choices_path.write_text(
            "\n".join(str(v) for v in sample.program.config) + "\n"
        )
        write_program_meta(build_dir, sample.program)

        try:
            result = self.run_generator(
                generator_bin=self.cfg['system']['env']['GENERATOR'],
                out_dir=str(build_dir),
                max_stages=sample.program.max_stages,
                weights_path=self.cfg['system']['env']['HL_WEIGHTS_DIR'],
                weights_input_format=self.cfg['system']['env']['HL_WEIGHTS_INPUT_FORMAT'],
                custom_model_type=self.cfg['system']['env']['HL_CUSTOM_MODEL_TYPE'],
                halide_install=self.cfg['system']['env']['HALIDE_INSTALL_ROOT'],
                autosched_bin=self.cfg['system']['env']['AUTOSCHED_BIN'],
                rng_choices_file=choices_path if sample.program.config else None,
                rng_log_file=str(build_dir / "rng_log.txt"),
                beam_search_params=sample.schedule.search_params,
                pipeline_seed=sample.program.seed,
                num_cores=self.cfg.get('system', {}).get('num_cores', os.cpu_count() or 1),
                target=self.cfg['system']['env']['TARGET'],
                pipeline_features_only=True,
            )
        except subprocess.TimeoutExpired as e:
            self.log.error("Generator timed out dumping pipeline features for "
                           "program %s: %s", short(sample.program.hash), e)
            return None

        (build_dir / "generator_stdout.txt").write_text(result.stdout)

        if result.returncode != 0:
            (build_dir / "generator_stderr.txt").write_text(result.stderr)
            self.log.error(
                "Generator exited with code %d dumping pipeline features for "
                "program %s; stderr saved to %s",
                result.returncode, short(sample.program.hash),
                build_dir / "generator_stderr.txt",
            )
            return None

        if not feats_path.exists():
            self.log.error(
                "Generator exited 0 but wrote no %s for program %s. The "
                "autoscheduler at %s is most likely older than the "
                "HL_PIPELINE_FEATURES_ONLY early-exit and ignored the request; "
                "rebuild and reinstall it.",
                PIPELINE_FEATS_FILE_NAME, short(sample.program.hash),
                self.cfg['system']['env']['AUTOSCHED_BIN'],
            )
            return None

        return str(build_dir)

    def run(self, program_artifact: dict[str, any], input_artifact: str,
            timeout_sec: int, mode: str,
            cpu_list: str | None = None,
            mem_node: int | None = None) -> ExecutionResult:

        bench_binary = program_artifact["binary"]
        pipeline_id = short(program_artifact["pipeline_hash"])
        schedule_id = short(program_artifact["schedule_hash"])

        try:
            build_dir = (self._corpus_root(mode)
                         / f"batch_{pipeline_id}" / f"sample_{schedule_id}")
        except ValueError:
            self.log.error("invalid run mode %r. Mode can be either train or val", mode)
            return None

        halide_install = self.cfg['system']['env']['HALIDE_INSTALL_ROOT']
        halide_bin = halide_install + "/bin"

        device = "host"
        bench_args = self._ensure_bench_input_cache(bench_binary)

        result = self.run_bench(str(build_dir), bench_binary, device, timeout_sec,
                                cpu_list=cpu_list, mem_node=mem_node,
                                extra_args=bench_args)

        if (result.returncode != 0 and bench_args
                and any(m in result.stderr.lower()
                        for m in _BENCH_CACHE_ERROR_MARKERS)):
            self.log.warning(
                "Benchmark rejected the input cache for pipeline %s schedule "
                "%s; retrying without it.", pipeline_id, schedule_id,
            )
            retry = self.run_bench(str(build_dir), bench_binary, device,
                                   timeout_sec, cpu_list=cpu_list,
                                   mem_node=mem_node, extra_args=[])
            if retry.returncode == 0:
                self._disable_bench_input_cache(
                    result.stderr.strip().splitlines()[-1][:300]
                    if result.stderr.strip() else "cache rejected"
                )
                result = retry

        (build_dir / "bench_stdout.txt").write_text(result.stdout)
        (build_dir / "bench_stderr.txt").write_text(result.stderr)

        self._discard_bench_binary(build_dir)

        if result.returncode != 0:
            self.log.error("bench exited with code %d", result.returncode)
            self.log.error("stderr saved to %s", build_dir / "bench_stderr.txt")
            get_global_db().mark_schedule_failed(
                system="halide",
                program=pipeline_id,
                input="",
                schedule=schedule_id,
                error=f"bench exited with code {result.returncode}; "
                      f"see {build_dir / 'bench_stderr.txt'}",
            )
            return None

        self.log.info("bench succeeded (exit 0)")

        runtime_sec = self._parse_bench_runtime(result.stdout)
        if runtime_sec is None:
            self.log.error(
                "bench exited 0 for pipeline %s schedule %s but no runtime "
                "could be read from its stdout; nothing to train on",
                pipeline_id, schedule_id,
            )
            get_global_db().mark_schedule_failed(
                system="halide",
                program=pipeline_id,
                input="",
                schedule=schedule_id,
                error=f"bench exited 0 but its stdout had no parsable "
                      f"'Benchmark for' line; see "
                      f"{build_dir / 'bench_stdout.txt'}",
            )
            return None

        self.feat_to_sample(halide_bin, str(build_dir), 0, 0, runtime_sec,
                            cpu_list=cpu_list, mem_node=mem_node)

        if not (build_dir / SAMPLE_FILE_NAME).is_file():
            self.log.error(
                "featurization_to_sample wrote no %s for pipeline %s schedule "
                "%s; not recording it as benchmarked",
                SAMPLE_FILE_NAME, pipeline_id, schedule_id,
            )
            get_global_db().mark_schedule_failed(
                system="halide",
                program=pipeline_id,
                input="",
                schedule=schedule_id,
                error=f"featurization_to_sample produced no {SAMPLE_FILE_NAME}",
            )
            return None

        record_id = get_global_db().log_execution(
            system="halide",
            program=pipeline_id,
            input="",
            schedule=schedule_id,
            runtime_ms=runtime_sec * 1000.0,
            success=True,
        )
        if record_id is None:
            self.log.info(
                "Pipeline %s schedule %s benchmarked for corpus %r, but the DB "
                "already had a row for the pair (benchmarked earlier, for "
                "another corpus or before its dir was removed); this run's "
                "runtime is on disk only",
                pipeline_id, schedule_id, mode,
            )

        return True

    def _discard_bench_binary(self, build_dir: Path) -> None:
        """Remove the bench binary once run: 1.36 MB of a 1.50 MB sample dir, and nothing reads it afterwards."""
        try:
            (build_dir / "bench").unlink(missing_ok=True)
        except OSError as e:
            # Not fatal: it costs disk, not correctness.
            self.log.warning("Could not remove bench binary in %s: %s", build_dir, e)

    @staticmethod
    def _parse_bench_runtime(bench_stdout: str) -> float | None:
        """Seconds per iteration from bench's "Benchmark for <name> produces best case of <R> sec/iter", or None."""
        for line in bench_stdout.splitlines():
            if "Benchmark for " in line:
                parts = line.split()
                if len(parts) >= 8:
                    try:
                        return float(parts[7])
                    except ValueError:
                        return None
        return None

    def prepare_execution(self, input_path, program_name, schedules_dir, schedule_space_fn=None):
        pass


    def run_generator(
        self,
        generator_bin: str,
        out_dir: str,
        max_stages: int,
        weights_path: str,
        weights_input_format: str,
        custom_model_type: str,
        halide_install: str,
        autosched_bin: str,
        rng_choices_file: str | None,
        rng_log_file: str,
        beam_search_params: list[int],
        pipeline_seed: int,
        target: str,
        num_cores: int,
        timeout: int | None = None,
        pipeline_features_only: bool = False,
    ) -> subprocess.CompletedProcess:
        """Run the random_pipeline generator; with no choice file every draw comes from mt19937(seed)."""
        os.makedirs(out_dir, exist_ok=True)

        if timeout is None:
            timeout = int(self.cfg.get('halide', {}).get('training', {}).get(
                'generator_timeout_sec', 300))

        rng_log_path = rng_log_file

        dropout_probab = beam_search_params[0]
        beam_size = beam_search_params[1]
        random_seed = beam_search_params[2]

        threads_per_generator = str(
            self.cfg.get('halide', {}).get('training', {}).get(
                'threads_per_generator', 4
            )
        )

        threads_per_generated_bench = str(
            self.cfg.get('halide', {}).get('training', {}).get(
                'threads_per_generated_bench', 32
            )
        )

        generator_ld_library_path = self.cfg.get('system', {}).get('env', {}).get(
            'GENERATOR_LD_LIBRARY_PATH', ''
        )

        thread_pool_available = str(
            self.cfg.get('halide', {}).get('training', {}).get(
                'thread_pool_available', 32
            )
        )

        env = os.environ.copy()
        if rng_choices_file is not None:
            env["HL_RNG_CHOICES_FILE"] = str(rng_choices_file)
            env["HL_RNG_LOG_FILE"] = rng_log_path
        else:
            env.pop("HL_RNG_CHOICES_FILE", None)
            env.pop("HL_RNG_LOG_FILE", None)
        env.update({
            "HL_WEIGHTS_DIR":             weights_path,
            "HL_WEIGHTS_INPUT_FORMAT":    weights_input_format,
            "HL_COST_MODEL_TYPE":         "custom",
            "HL_CUSTOM_MODEL_TYPE":       custom_model_type,
            "HL_USE_LIBTORCH_COST_MODEL": "1",
            "HL_MACHINE_PARAMS":          "4,24000000,40",
            "HL_PERMIT_FAILED_UNROLL":    "1",
            "HL_PREFETCHING":             "1",
            "HL_SEED":                    str(pipeline_seed),
            "HL_DEBUG_CODEGEN":           "0",
            "OMP_NUM_THREADS":            threads_per_generator,
            "MKL_NUM_THREADS":            threads_per_generator,
            "OPENBLAS_NUM_THREADS":       threads_per_generator,
            "HL_NUM_THREADS":             thread_pool_available,
        })

        if pipeline_features_only:
            env["HL_PIPELINE_FEATURES_ONLY"] = os.path.join(
                out_dir, PIPELINE_FEATS_FILE_NAME
            )


        if generator_ld_library_path:
            env["LD_LIBRARY_PATH"] = generator_ld_library_path

        cmd = [
            "timeout", str(timeout),
            generator_bin,
            "-g", "random_pipeline",
            "-o", out_dir,
            "-e", "static_library,c_header,registration,schedule,featurization",
            "-f", "random_pipeline",
            f"target={target}-no_runtime",
            f"seed={pipeline_seed}",
            f"max_stages={max_stages}",
            f"-p", f"{autosched_bin}/libautoschedule_adams2019.so",
            "autoscheduler=Adams2019",
            f"autoscheduler.parallelism={str(threads_per_generated_bench)}",
            f"autoscheduler.beam_size={beam_size}",
            f"autoscheduler.random_dropout={dropout_probab}",
            f"autoscheduler.random_dropout_seed={random_seed}",
            f"autoscheduler.weights_path={weights_path}",
        ]

        self.log.info("Running generator: %s", " ".join(cmd))

        with step_timing.record("generator"):
            result = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout + 10,
            )

        if not pipeline_features_only and result.returncode == 0:
            self._assert_weights_loaded(result.stderr, weights_path)

        return result

    def _assert_weights_loaded(self, stderr: str, weights_path: str) -> None:
        """Raise WeightsLoadError unless the success marker is in stderr and no failure marker is."""
        seen = [m for m in _WEIGHTS_FAILED_MARKERS if m in stderr]
        if seen:
            raise WeightsLoadError(
                f"Halide failed to load the cost-model weights from "
                f"{weights_path}: generator stderr contains {seen!r}. It has "
                f"fallen back to randomizing its own weights, so any schedule "
                f"found in this run is unrelated to the model being trained."
            )
        if _WEIGHTS_LOADED_MARKER not in stderr:
            raise WeightsLoadError(
                f"Halide never reported loading the cost-model weights from "
                f"{weights_path}: the generator's stderr contains no "
                f"{_WEIGHTS_LOADED_MARKER!r}. Either the weights were not "
                f"ingested (in which case the search ran on random weights), "
                f"or the marker string changed in a Halide rebuild — see "
                f"_WEIGHTS_LOADED_MARKER in halide_executor.py."
            )

    def compile_cpp(
            self,
            cxx_x86: str,
            cxx_flags: str,
            out_dir: str,
            halide_install: str,
            halide_root: str,
            runtime: str,
            ldflags: str
        ) -> subprocess.CompletedProcess:

        """Compile the generated registration.cpp and static library with RunGenMain into <out_dir>/bench."""

        os.makedirs(out_dir, exist_ok=True)
        env =  os.environ.copy()

        cmd = [
            cxx_x86, *shlex.split(cxx_flags),
            "-I", out_dir, 
            "-I", f"{halide_install}/include",
            "-I", f"{halide_root}/support",
            self._rungen_obj,
            runtime,
            *glob.glob(f"{out_dir}/*registration.cpp"), *glob.glob(f"{out_dir}/*.a"),
            "-o", f"{out_dir}/bench", 
            *shlex.split(ldflags)
            ]

        self.log.info("Running clang to compile generated pipeline+schedule: %s", " ".join(cmd))

        with step_timing.record("clang"):
            result = subprocess.run(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                    )

        return result


    def _benchmark_pinning(self, cpu_list: str | None,
                           mem_node: int | None) -> tuple[str, int | None]:
        """An unspecified pinning becomes the config's worker 0; resolved, not validated."""
        if cpu_list is not None:
            return str(cpu_list), mem_node
        worker = resolve_benchmark_workers(self.cfg)[0]
        return worker.cpus_spec, (worker.mem_node if mem_node is None else mem_node)

    def run_bench(
            self,
            out_dir: str,
            bench_dir: str,
            device: str,
            benchmarking_timeout: int = 180,
            cpu_list: str | None = None,
            mem_node: int | None = None,
            extra_args: list[str] | None = None,
        ):

        """Run <bench> --estimate_all --benchmarks=all under timeout -k, pinned to the worker's CPUs and memory node."""
        os.makedirs(out_dir, exist_ok=True)

        threads_per_generated_bench = int(
            self.cfg.get('halide', {}).get('training', {}).get(
                'threads_per_generated_bench', 32
            )
        )

        env =  os.environ.copy()
        env.update({
            "HL_NUM_THREADS":             str(threads_per_generated_bench),
        })

        cpu_list, mem_node = self._benchmark_pinning(cpu_list, mem_node)

        cmd = [*pin_prefix(None, cpu_list, mem_node),
               "timeout", "-k", str(benchmarking_timeout), str(benchmarking_timeout),
               bench_dir, "--estimate_all", "--benchmarks=all",
               *(extra_args or [])]

        self.log.info("Running benchmark: %s", " ".join(cmd))

        t0 = time.perf_counter()
        result = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
                )
        wall_sec = time.perf_counter() - t0
        step_timing.add("bench", wall_sec)
        self._record_bench_phases(wall_sec, result.stdout)

        return result

    @staticmethod
    def _record_bench_phases(wall_sec: float, bench_stdout: str) -> None:
        """Bench wall time as measure (R x iterations, a lower bound) and setup (the rest); nothing if unparsable."""
        for line in bench_stdout.splitlines():
            if "Benchmark for " not in line or "iterations" not in line:
                continue
            parts = line.split()
            try:
                per_iter = float(parts[7])
                iterations = float(parts[parts.index("iterations,") - 1])
            except (IndexError, ValueError):
                return
            measured = min(per_iter * iterations, wall_sec)
            step_timing.add("bench.measure", measured)
            step_timing.add("bench.setup", wall_sec - measured)
            return

    def feat_to_sample(
            self,
            halide_bin:str,
            out_dir:str,
            pipeline_id:str,
            schedule_id:str,
            runtime_sec: float,
            cpu_list: str | None = None,
            mem_node: int | None = None):
        """Run adams2019_featurization_to_sample on the dir; `runtime_sec` in seconds (the tool writes milliseconds)."""
        os.makedirs(out_dir, exist_ok=True)
        env =  os.environ.copy()

        cpu_list, mem_node = self._benchmark_pinning(cpu_list, mem_node)

        cmd = [*pin_prefix(None, cpu_list, mem_node),
               f"{halide_bin}/adams2019_featurization_to_sample",
               f"{out_dir}/random_pipeline.featurization",
               repr(float(runtime_sec)), str(pipeline_id), str(schedule_id),
               f"{out_dir}/random_pipeline.sample"]

        self.log.info("Converting .featurization file into a .sample file: %s", " ".join(cmd))

        with step_timing.record("feat_to_sample"):
            result = subprocess.run(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                    )

        return result
