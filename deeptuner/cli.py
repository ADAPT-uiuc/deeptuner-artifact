from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import traceback
import warnings
from typing import Any, Optional, Dict

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

from .utils.config import Config, ConfigError, system_config_schema
from .utils.logger import CsvLogger
from .core.registry import registry, get_registered_systems, get_trainer_class, get_executor_class, get_schedule_space_class
from .utils.execution_db import get_global_db, use_executor
from .spaces import Schedule, ScheduleSpace
from .utils.orchestrator import Orchestrator
from .utils.datasets import CSRSuiteSparseDataset
from .search.autotuner import AutoTuner
from .utils import input_name as _matrix_name, resolve_matrix_path, deduplicate_ordered
from .waco.cli import cmd_eval_waco, cmd_eval_waco_dataset


def cmd_eval_generic(args: Any) -> int:
    """Dispatch to profile, sampled, or single evaluation based on args."""
    if not hasattr(args, 'program') or args.program is None:
        args.program = registry.get_default_program(args.system)

    if args.system == "tpugraphs":
        from .tpugraphs.evaluate import run_command
        return run_command(args)
    weights_flags = [f for f in ("pretrained", "eval_csv", "db") if getattr(args, f, None)]
    if weights_flags:
        raise ConfigError(f"eval {args.system} does not take --{weights_flags[0].replace('_', '-')}")

    if hasattr(args, 'profile') and args.profile:
        return cmd_eval_profile(args)
    elif args.sampled:
        return cmd_eval_sampled(args)
    else:
        return cmd_eval(args)


def cmd_eval(args: Any) -> int:
    cfg = Config.load(args.config)
    system_name = args.system
    system_specific = cfg.get_system_config(system_name)
    system_config = {**system_specific, **cfg.system}
    dataset = system_specific.get("dataset", {})
    matrix = getattr(args, 'input', None) or getattr(args, 'matrix', None) or dataset.get("sample_matrix")
    if not matrix:
        raise SystemExit("--matrix not provided and dataset.sample_matrix missing in config")
    matrix_path = resolve_matrix_path(matrix, dataset.get("path", "."))

    try:
        executor_class = get_executor_class(system_name)
        ex = executor_class(system_config)
    except KeyError:
        available_systems = list(get_registered_systems().keys())
        raise SystemExit(f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}")

    timeout = (int(args.timeout) if getattr(args, 'timeout', None) is not None else
               int(system_config.get("args", {}).get("timeout_sec", system_config.get("timeout_sec", 180))))

    program_name = args.program if hasattr(args, 'program') and args.program else system_config.get("program_name")
    if not program_name:
        program_name = registry.get_default_program(system_name)

    schedules_dir = system_config.get("schedules_dir") or system_config.get(f"{system_name}_schedules_dir")
    if not schedules_dir:
        raise SystemExit("system.schedules_dir must be configured")

    matrix_name = _matrix_name(matrix_path)

    def _schedule_space():
        klass = registry.get_schedule_space_for_program(system_name, program_name)
        return klass.from_config(cfg.get_search_space())

    ex.prepare_execution(matrix_path, program_name, schedules_dir, schedule_space_fn=_schedule_space)

    try:
        binary_path = ex.build(program_name)
        print(f"Binary executable: {binary_path}")
    except Exception as e:
        print(f"Warning: Could not determine binary path: {e}")

    print()
    print(f"Executing with matrix: {matrix_path}")
    print(f"Program: {program_name}")
    print(f"Schedules dir: {schedules_dir}")
    print(f"Timeout: {timeout}")
    print()
    res = ex.execute(program_path=program_name, input_path=matrix_path, timeout_sec=timeout)

    if res.stdout:
        print("--- Program Output ---")
        print(res.stdout)
        _endl = b'\n' if isinstance(res.stdout, bytes) else '\n'
        if not res.stdout.endswith(_endl):
            print()

    if res.stderr:
        print("--- Program Errors ---")
        print(res.stderr)
        _endl = b'\n' if isinstance(res.stderr, bytes) else '\n'
        if not res.stderr.endswith(_endl):
            print()

    print("--- Execution Summary ---")
    print(f"success={res.success}")
    print(f"runtime_ms={res.runtime_ms}")
    if res.error:
        print(f"error={res.error}")
    print()

    try:
        input_name = os.path.basename(matrix_path)
        exec_db = use_executor(ex, binary_path, {input_name: matrix_path})
        stdout_str = (res.stdout.decode('utf-8', errors='replace')
                      if isinstance(res.stdout, bytes) else (res.stdout or ""))
        stderr_str = (res.stderr.decode('utf-8', errors='replace')
                      if isinstance(res.stderr, bytes) else (res.stderr or ""))
        tested_schedules = ex.parse_stdout_executions(stdout_str, input_name, program_name)
        for schedule_str, schedule_runtime in tested_schedules:
            exec_db.log_execution(
                system=system_name,
                program=program_name,
                input=input_name,
                schedule=schedule_str,
                runtime_ms=schedule_runtime,
                success=True,
                error=None,
                config={'timeout_sec': timeout, 'input_path': matrix_path},
                device='cpu',
            )

        if not tested_schedules:
            schedule = "default"
            config_file = os.path.join(schedules_dir, f"{matrix_name}.txt")
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    schedules = [line.strip() for line in f if line.strip()]
                    if schedules:
                        for schedule_str in schedules:
                            exec_db.log_execution(
                                system=system_name,
                                program=program_name,
                                input=input_name,
                                schedule=schedule_str,
                                runtime_ms=res.runtime_ms if schedule_str == schedules[0] else None,
                                success=res.success if schedule_str == schedules[0] else None,
                                error=res.error if schedule_str == schedules[0] else None,
                                config={
                                    'timeout_sec': timeout,
                                    'input_path': matrix_path,
                                    'source': 'schedule_file'
                                },
                                device='cpu'
                            )
                    else:
                        schedule = "default"

            if schedule == "default" and not os.path.exists(config_file):
                exec_db.log_execution(
                    system=system_name,
                    program=program_name,
                    input=input_name,
                    schedule=schedule,
                    runtime_ms=res.runtime_ms,
                    success=res.success,
                    error=res.error,
                    config={
                        'timeout_sec': timeout,
                        'input_path': matrix_path,
                    },
                    device='cpu'
                )
    except Exception as e:
        print(f"Warning: Could not log to execution database: {e}")
        traceback.print_exc()

    return 0 if res.success else 1


def cmd_eval_waco_sampled(args: Any) -> int:
    """Backward compatibility wrapper for eval-waco-sampled."""
    args.system = 'waco'
    args.sampled = True
    return cmd_eval_sampled(args)


def cmd_eval_sampled(args: Any) -> int:
    cfg = Config.load(args.config)
    system_name = args.system
    system_config = cfg.get_system_config(system_name)
    system_config = {**system_config, **cfg.system}
    dataset = system_config.get("dataset", {})

    matrix = getattr(args, 'input', None) or getattr(args, 'matrix', None)
    if not matrix:
        raise SystemExit("--input is required")
    matrix_path = resolve_matrix_path(matrix, dataset.get("path", "."))
    matrix_base = os.path.basename(matrix_path)

    program_name = args.program if hasattr(args, 'program') and args.program else None
    if not program_name:
        program_name = registry.get_default_program(system_name)

    try:
        executor_class = get_executor_class(system_name)
        schedule_space_class = registry.get_schedule_space_for_program(system_name, program_name)
    except (KeyError, ValueError) as e:
        available_systems = list(get_registered_systems().keys())
        if available_systems:
            raise SystemExit(
                f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}\n"
                f"If {system_name} should be available, ensure it's registered (check dependencies)."
            )
        else:
            raise SystemExit(
                f"No systems registered. System '{system_name}' not found.\n"
                f"Error: {e}\n"
                f"Try: from deeptuner.system_registration import register_all_systems; register_all_systems()"
            )

    executor = executor_class(system_config)
    schedule_space = schedule_space_class.from_config(cfg.get_search_space())

    if os.path.isabs(args.out_csv):
        csv_path = args.out_csv
    else:
        results_dir = os.path.join(_PACKAGE_DIR, system_name, "results")
        os.makedirs(results_dir, exist_ok=True)
        csv_filename = args.out_csv if os.path.dirname(args.out_csv) == "" else os.path.basename(args.out_csv)
        csv_path = os.path.join(results_dir, csv_filename)

    logger = CsvLogger(csv_path)

    schedules_dir = system_config.get("schedules_dir") or system_config.get(f"{system_name}_schedules_dir")
    if not schedules_dir:
        raise SystemExit(f"system.{system_name}_schedules_dir or system.schedules_dir must be configured")

    timeout = int(system_config.get("args", {}).get("timeout_sec", system_config.get("timeout_sec", 180)))

    try:
        binary_path = executor.build(program_name)
        print(f"Binary executable: {binary_path}")
    except Exception as e:
        print(f"Warning: Could not determine binary path: {e}")

    print()

    if hasattr(args, 'profile') and args.profile:
        print(f"Profiling: Sampling 100 random schedules from search space for {system_name}...")
    else:
        print(f"Sampling {args.samples} schedules for {system_name}...")
    schedules = schedule_space.sample(args.samples)
    print(f"Generated {len(schedules)} schedules")

    try:
        samples_dir = os.path.join(_PACKAGE_DIR, system_name, "samples")
        os.makedirs(samples_dir, exist_ok=True)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        matrix_name = os.path.splitext(matrix_base)[0]
        samples_file = os.path.join(samples_dir, f"{matrix_name}_{program_name}_{timestamp}.txt")
        with open(samples_file, 'w') as f:
            mode = "Profile" if (hasattr(args, 'profile') and args.profile) else "Sampled"
            f.write(f"# {mode} schedules for {system_name} - {program_name}\n")
            f.write(f"# Matrix: {matrix_base}\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"# Total schedules: {len(schedules)}\n")
            f.write(f"#\n")
            for i, sch in enumerate(schedules, 1):
                f.write(f"{sch.id}\n")

        if hasattr(args, 'profile') and args.profile:
            print(f"Profiled schedules saved to: {samples_file}")
        else:
            print(f"Sampled schedules saved to: {samples_file}")
    except Exception as e:
        print(f"Warning: Could not save sampled schedules: {e}")

    rc = 0

    for i, sch in enumerate(schedules, 1):
        print(f"[{i}/{len(schedules)}] Evaluating schedule {sch.id[:50]}...", end=' ', flush=True)
        config_file = schedule_space.materialize_schedule(
            schedule=sch,
            input_path=matrix_path,
            output_dir=schedules_dir
        )

        res = executor.execute(
            program_path=program_name,
            input_path=matrix_path,
            timeout_sec=timeout
        )

        logger.log(
            input=matrix_base,
            schedule=sch.id,
            runtime_ms=res.runtime_ms,
            success=res.success
        )

        try:
            exec_db = use_executor(executor, executor.build(program_name), {matrix_base: matrix_path})
            exec_db.log_execution(
                system=system_name,
                program=program_name,
                input=matrix_base,
                schedule=sch.id,
                runtime_ms=res.runtime_ms,
                success=res.success,
                error=res.error,
                config={'timeout_sec': timeout, 'input_path': matrix_path},
                device='cpu'
            )
        except Exception as e:
            print(f"\nWarning: Could not log to execution database: {e}")

        if res.success:
            print(f"✓ Runtime: {res.runtime_ms:.6f} ms")
        else:
            print(f"✗ Failed: {res.error or 'Unknown error'}")
            rc = 1

    return rc


def cmd_eval_profile(args: Any) -> int:
    """Profile: random strategy uses 100 samples; other strategies use guided search with limited iterations."""
    profile_strategy = getattr(args, 'profile_strategy', 'random')
    if profile_strategy == 'random':
        args.samples = 100
        args.profile = True
        return cmd_eval_sampled(args)
    else:
        return cmd_eval_profile_guided(args)


def cmd_eval_profile_guided(args: Any) -> int:
    """Profile using guided search (OpenTuner, Beam Search, Monte Carlo) with limited iterations."""
    cfg = Config.load(args.config)
    system_name = args.system
    system_config = cfg.get_system_config(system_name)
    system_config = {**system_config, **cfg.system}
    dataset = system_config.get("dataset", {})

    matrix = getattr(args, 'input', None) or getattr(args, 'matrix', None)
    if not matrix:
        raise SystemExit("--input is required")
    matrix_path = resolve_matrix_path(matrix, dataset.get("path", "."))
    matrix_base = os.path.basename(matrix_path)

    program_name = args.program if hasattr(args, 'program') and args.program else None
    if not program_name:
        program_name = registry.get_default_program(system_name)

    try:
        executor_class = get_executor_class(system_name)
        schedule_space_class = registry.get_schedule_space_for_program(system_name, program_name)
    except (KeyError, ValueError) as e:
        available_systems = list(get_registered_systems().keys())
        if available_systems:
            raise SystemExit(
                f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}\n"
                f"If {system_name} should be available, ensure it's registered (check dependencies)."
            )
        else:
            raise SystemExit(
                f"No systems registered. System '{system_name}' not found.\n"
                f"Error: {e}\n"
                f"Try: from deeptuner.system_registration import register_all_systems; register_all_systems()"
            )

    executor = executor_class(system_config)
    schedule_space = schedule_space_class.from_config(cfg.get_search_space())

    if os.path.isabs(args.out_csv):
        csv_path = args.out_csv
    else:
        results_dir = os.path.join(_PACKAGE_DIR, system_name, "results")
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, os.path.basename(args.out_csv))

    timeout = int(system_config.get("args", {}).get("timeout_sec", system_config.get("timeout_sec", 180)))
    profile_strategy = getattr(args, 'profile_strategy', 'random')
    strategy_args: Dict[str, Any] = {}
    if profile_strategy == 'opentuner':
        strategy_args = {'opentuner_args': {'stop-after': 100, 'parallelism': 1}}
    elif profile_strategy == 'beam':
        strategy_args = {'beam_width': 10, 'max_iterations': 50}
    elif profile_strategy == 'montecarlo':
        strategy_args = {'num_simulations': 100}

    print(f"Profiling with {profile_strategy} strategy (limited iterations for profiling)...")
    print()

    autotuner = AutoTuner(
        cfg,
        executor=executor,
        schedule_space=schedule_space,
        strategy=profile_strategy,
        strategy_kwargs=strategy_args,
        program_name=program_name,
    )

    best_schedule, best_runtime = autotuner.run(input_path=matrix_path, timeout_sec=timeout)

    logger = CsvLogger(csv_path)
    if best_schedule:
        logger.log(
            input=matrix_base,
            schedule=best_schedule.id,
            runtime_ms=best_runtime,
            success=True,
        )

    print(f"\nProfiling complete. Best runtime: {best_runtime:.6f} ms" if best_runtime else "\nProfiling complete.")
    print(f"Results saved to {csv_path}")

    return 0


def cmd_topk(args: Any) -> int:
    cfg = Config.load(args.config)
    system_name = args.system
    try:
        trainer_class = get_trainer_class(system_name)
        trainer = trainer_class()
        trainer.build_topk(cfg.raw)
        input_name = getattr(args, 'input', None) or getattr(args, 'matrix', None)
        if input_name:
            print(f"Top-k schedules built for {system_name} system")
            print(f"Input: {input_name}")
    except KeyError:
        available_systems = list(get_registered_systems().keys())
        raise SystemExit(f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}")

    return 0


def cmd_autotune_topk(args: Any) -> int:
    cfg = Config.load(args.config)
    orch = Orchestrator(cfg)
    input_name = getattr(args, 'input', None) or getattr(args, 'matrix', None)
    orch.run_topk_eval(args.system, input_name, args.out_csv)
    return 0


def cmd_list_matrices(args: Any) -> int:
    cfg = Config.load(args.config)
    system_name = cfg.system.get("name")
    if not system_name:
        raise SystemExit("system.name must be set in the config file")
    system_config = cfg.get_system_config(system_name)
    dataset = system_config.get("dataset", {})
    ds = CSRSuiteSparseDataset(dataset.get("path", "."))
    for item in ds.iter():
        print(item.path)
    return 0


def cmd_eval_dataset_from_file(args: Any) -> int:
    """Evaluate multiple matrices from a text file; uses schedule files or samples from search space."""
    cfg = Config.load(args.config)
    system_name = args.system
    system_config = cfg.get_system_config(system_name)
    system_config = {**system_config, **cfg.system}
    dataset = system_config.get("dataset", {})

    matrix_list_file = getattr(args, 'matrix_file', None) or getattr(args, 'matrix_list', None)
    if not matrix_list_file:
        raise SystemExit("--matrix-list is required")

    if not os.path.exists(matrix_list_file):
        raise SystemExit(f"Matrix list file not found: {matrix_list_file}")

    with open(matrix_list_file, 'r') as f:
        matrix_names = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]

    if not matrix_names:
        raise SystemExit(f"No matrices found in {matrix_list_file}")

    print(f"Found {len(matrix_names)} matrices in {matrix_list_file}")

    program_name = args.program if hasattr(args, 'program') and args.program else None
    if not program_name:
        program_name = registry.get_default_program(system_name)

    try:
        executor_class = get_executor_class(system_name)
        schedule_space_class = registry.get_schedule_space_for_program(system_name, program_name)
    except (KeyError, ValueError) as e:
        available_systems = list(get_registered_systems().keys())
        if available_systems:
            raise SystemExit(
                f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}"
            )
        else:
            raise SystemExit(f"No systems registered. System '{system_name}' not found.")

    executor = executor_class(system_config)
    schedule_space = schedule_space_class.from_config(cfg.get_search_space())

    if os.path.isabs(args.out_csv):
        csv_path = args.out_csv
    else:
        system_results_dir = os.path.join(_PACKAGE_DIR, system_name)
        os.makedirs(system_results_dir, exist_ok=True)
        csv_path = os.path.join(system_results_dir, os.path.basename(args.out_csv))

    logger = CsvLogger(csv_path)

    execution_schedules_dir = system_config.get("schedules_dir") or system_config.get(f"{system_name}_schedules_dir")
    if not execution_schedules_dir:
        raise SystemExit("schedules_dir must be configured")
    schedule_files_dir = executor.schedule_files_dir(execution_schedules_dir, program_name)
    schedules_dir = schedule_files_dir

    timeout = int(system_config.get("args", {}).get("timeout_sec", system_config.get("timeout_sec", 180)))
    num_samples = args.samples if hasattr(args, 'samples') and args.samples else 10
    exec_db = get_global_db()
    use_schedule_files = (hasattr(args, 'schedule') and args.schedule) or (hasattr(args, 'use_schedules') and args.use_schedules)

    if use_schedule_files:
        print("Mode: Using schedules from schedule files")
    else:
        print(f"Mode: Sampling {num_samples} schedules from search space")
    print()

    total_evaluations = 0
    total_success = 0

    for matrix_idx, matrix_name in enumerate(matrix_names, 1):
        print(f"[{matrix_idx}/{len(matrix_names)}] Processing matrix: {matrix_name}")

        matrix_path = resolve_matrix_path(matrix_name, dataset.get("path", "."))

        if not os.path.exists(matrix_path):
            print(f"  ⚠ Warning: Matrix file not found: {matrix_path}, skipping...")
            continue

        matrix_base = os.path.basename(matrix_path)
        exec_db = use_executor(executor, executor.build(program_name), {matrix_base: matrix_path})

        if use_schedule_files:
            schedule_file = os.path.join(schedule_files_dir, f"{matrix_name}.txt")

            if not os.path.exists(schedule_file):
                print(f"  ⚠ Warning: Schedule file not found: {schedule_file}, skipping...")
                continue

            with open(schedule_file, 'r') as f:
                schedules_from_file = [line.strip() for line in f if line.strip()]

            if not schedules_from_file:
                print(f"  ⚠ Warning: Schedule file is empty: {schedule_file}, skipping...")
                continue

            print(f"  Found {len(schedules_from_file)} schedules in file")

            matrix_stats_printed = False
            matrix_stats = None
            fixedcsr_timing = None
            all_testing_lines = []
            best_schedule = None
            best_runtime = None
            best_timing = None

            for sched_idx, schedule_str in enumerate(schedules_from_file, 1):
                print(f"    [{sched_idx}/{len(schedules_from_file)}] Evaluating schedule...", end=' ', flush=True)
                try:
                    config_dict = schedule_space.parse_schedule_string(schedule_str)
                    schedule = schedule_space.config_to_schedule(config_dict)
                except Exception as e:
                    print(f"✗ Failed to parse schedule: {e}")
                    continue

                config_file = schedule_space.materialize_schedule(
                    schedule=schedule,
                    input_path=matrix_path,
                    output_dir=execution_schedules_dir
                )

                res = executor.execute(
                    program_path=program_name,
                    input_path=matrix_path,
                    timeout_sec=timeout
                )

                if use_schedule_files and os.path.exists(config_file):
                    try:
                        os.remove(config_file)
                    except Exception:
                        pass

                if not matrix_stats_printed and res.stdout:
                    for line in res.stdout.splitlines():
                        if "NUMROW" in line and "NUMCOL" in line and "NNZ" in line:
                            matrix_stats = line.strip()
                            break

                    for line in res.stdout.splitlines():
                        if line.strip().startswith("FixedCSR :"):
                            fixedcsr_timing = line.strip()
                            break

                    if matrix_stats:
                        print(f"\n  Matrix Stats: {matrix_stats}")
                    if fixedcsr_timing:
                        print(f"  {fixedcsr_timing}")
                    matrix_stats_printed = True

                if res.stdout:
                    for line in res.stdout.splitlines():
                        line_stripped = line.strip()
                        if ("NUMROW" in line_stripped and "NUMCOL" in line_stripped and "NNZ" in line_stripped) or \
                           line_stripped.startswith("FixedCSR :") or \
                           line_stripped.startswith("Use ") or \
                           line_stripped == "":
                            continue
                        if "Testing Candidate SuperSchedules..." in line_stripped:
                            all_testing_lines.append(line_stripped)

                if res.success and res.runtime_ms is not None:
                    if best_runtime is None or res.runtime_ms < best_runtime:
                        best_runtime = res.runtime_ms
                        best_schedule_found = None
                        for line in res.stdout.splitlines():
                            if "SuperSchedule found by WACO :" in line:
                                parts = line.split("SuperSchedule found by WACO :")
                                if len(parts) > 1:
                                    best_schedule_found = parts[1].strip()
                                    break
                        best_schedule = best_schedule_found if best_schedule_found else schedule_str
                        for line in res.stdout.splitlines():
                            if line.strip().startswith("WACO :"):
                                best_timing = line.strip()
                                break

                logger.log(
                    input=matrix_base,
                    schedule=schedule_str,
                    runtime_ms=res.runtime_ms,
                    success=res.success
                )

                try:
                    exec_db.log_execution(
                        system=system_name,
                        program=program_name,
                        input=matrix_base,
                        schedule=schedule_str,
                        runtime_ms=res.runtime_ms,
                        success=res.success,
                        error=res.error,
                        config={
                            'timeout_sec': timeout,
                            'input_path': matrix_path,
                            'source': 'schedule_file',
                            'matrix_list_file': matrix_list_file
                        },
                        device='cpu'
                    )
                except Exception as e:
                    print(f"\n    Warning: Could not log to database: {e}")

                if res.success:
                    print(f"      ✓ Schedule {sched_idx}/{len(schedules_from_file)}: {res.runtime_ms:.6f} ms")
                    total_success += 1
                else:
                    error_msg = res.error or 'Unknown error'
                    if sched_idx <= 3:
                        print(f"      ✗ Schedule {sched_idx}/{len(schedules_from_file)}: Failed ({error_msg})")
                        if res.stderr:
                            stderr_lines = res.stderr.strip().split('\n')
                            if stderr_lines:
                                print(f"        Error: {stderr_lines[-1][:150]}")
                    else:
                        print(f"      ✗ Schedule {sched_idx}/{len(schedules_from_file)}: Failed")

                total_evaluations += 1

            unique_testing_lines = deduplicate_ordered(all_testing_lines)

            if unique_testing_lines:
                print("\n  --- Testing Candidate SuperSchedules ---")
                for line in unique_testing_lines:
                    print(f"  {line}")

            if best_schedule:
                print(f"\n  SuperSchedule found by WACO : {best_schedule}")
                if best_timing:
                    print(f"  {best_timing}")
                if fixedcsr_timing:
                    print(f"  {fixedcsr_timing}")
        else:
            print(f"  Sampling {num_samples} schedules from search space...")
            schedules = schedule_space.sample(num_samples)

            matrix_stats_printed = False
            matrix_stats = None
            fixedcsr_timing = None
            all_testing_lines = []
            best_schedule = None
            best_runtime = None
            best_timing = None

            for sched_idx, schedule in enumerate(schedules, 1):
                print(f"    [{sched_idx}/{num_samples}] Evaluating schedule {schedule.id[:50]}...", end=' ', flush=True)

                config_file = schedule_space.materialize_schedule(
                    schedule=schedule,
                    input_path=matrix_path,
                    output_dir=execution_schedules_dir
                )

                res = executor.execute(
                    program_path=program_name,
                    input_path=matrix_path,
                    timeout_sec=timeout
                )

                if not matrix_stats_printed and res.stdout:
                    for line in res.stdout.splitlines():
                        if "NUMROW" in line and "NUMCOL" in line and "NNZ" in line:
                            matrix_stats = line.strip()
                            break

                    for line in res.stdout.splitlines():
                        if line.strip().startswith("FixedCSR :"):
                            fixedcsr_timing = line.strip()
                            break

                    if matrix_stats:
                        print(f"\n  Matrix Stats: {matrix_stats}")
                    if fixedcsr_timing:
                        print(f"  {fixedcsr_timing}")
                    matrix_stats_printed = True

                if res.stdout:
                    for line in res.stdout.splitlines():
                        line_stripped = line.strip()
                        if ("NUMROW" in line_stripped and "NUMCOL" in line_stripped and "NNZ" in line_stripped) or \
                           line_stripped.startswith("FixedCSR :") or \
                           line_stripped.startswith("Use ") or \
                           line_stripped == "":
                            continue
                        if "Testing Candidate SuperSchedules..." in line_stripped:
                            all_testing_lines.append(line_stripped)

                if res.success and res.runtime_ms is not None:
                    if best_runtime is None or res.runtime_ms < best_runtime:
                        best_runtime = res.runtime_ms
                        best_schedule_found = None
                        for line in res.stdout.splitlines():
                            if "SuperSchedule found by WACO :" in line:
                                parts = line.split("SuperSchedule found by WACO :")
                                if len(parts) > 1:
                                    best_schedule_found = parts[1].strip()
                                    break
                        best_schedule = best_schedule_found if best_schedule_found else schedule.id
                        for line in res.stdout.splitlines():
                            if line.strip().startswith("WACO :"):
                                best_timing = line.strip()
                                break

                logger.log(
                    input=matrix_base,
                    schedule=schedule.id,
                    runtime_ms=res.runtime_ms,
                    success=res.success
                )

                try:
                    exec_db.log_execution(
                        system=system_name,
                        program=program_name,
                        input=matrix_base,
                        schedule=schedule.id,
                        runtime_ms=res.runtime_ms,
                        success=res.success,
                        error=res.error,
                        config={
                            'timeout_sec': timeout,
                            'input_path': matrix_path,
                            'source': 'search_space',
                            'matrix_list_file': matrix_list_file
                        },
                        device='cpu'
                    )
                except Exception as e:
                    print(f"\n    Warning: Could not log to database: {e}")

                if res.success:
                    print(f"      ✓ Schedule {sched_idx}/{num_samples}: {res.runtime_ms:.6f} ms")
                    total_success += 1
                else:
                    error_msg = res.error or 'Unknown error'
                    if sched_idx <= 3:
                        print(f"      ✗ Schedule {sched_idx}/{num_samples}: Failed ({error_msg})")
                        if res.stderr:
                            stderr_lines = res.stderr.strip().split('\n')
                            if stderr_lines:
                                print(f"        Error: {stderr_lines[-1][:150]}")
                    else:
                        print(f"      ✗ Schedule {sched_idx}/{num_samples}: Failed")

                total_evaluations += 1

            unique_testing_lines = deduplicate_ordered(all_testing_lines)

            if unique_testing_lines:
                print("\n  --- Testing Candidate SuperSchedules ---")
                for line in unique_testing_lines:
                    print(f"  {line}")

            if best_schedule:
                print(f"\n  SuperSchedule found by WACO : {best_schedule}")
                if best_timing:
                    print(f"  {best_timing}")
                if fixedcsr_timing:
                    print(f"  {fixedcsr_timing}")

        print()

    print("=" * 60)
    print(f"Evaluation complete!")
    print(f"  Total evaluations: {total_evaluations}")
    print(f"  Successful: {total_success}")
    print(f"  Failed: {total_evaluations - total_success}")
    print(f"  Results saved to: {csv_path}")
    print("=" * 60)

    return 0 if total_success > 0 else 1


def cmd_build(args: Any) -> int:
    system_name = args.system.lower()

    package_dir = _PACKAGE_DIR
    build_script = os.path.join(package_dir, "systems", system_name, "build.py")

    if not os.path.exists(build_script):
        print(f"Build script not found at {build_script}")
        print(f"Available systems: {', '.join(registry.list_systems())}")
        return 1

    cmd = [sys.executable, build_script]
    if args.compiler:
        cmd.extend(["--compiler", args.compiler])
    if args.build_type:
        cmd.extend(["--build-type", args.build_type])
    if getattr(args, "numcore", None) is not None:
        cmd.extend(["--numcore", str(args.numcore)])
    if getattr(args, "waco_home", None):
        cmd.extend(["--waco-home", args.waco_home])
    if getattr(args, "platform", None):
        cmd.extend(["--platform", args.platform])
    if getattr(args, "toolchain", None):
        cmd.extend(["--toolchain", args.toolchain])
    if getattr(args, "shared", False):
        cmd.append("--shared")
    if getattr(args, "jobs", None) is not None:
        cmd.extend(["--jobs", str(args.jobs)])
    if getattr(args, "cpuset", None):
        cmd.extend(["--cpuset", args.cpuset])

    try:
        subprocess.run(cmd, check=True)
        print(f"{system_name.upper()} executables built successfully!")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"Build failed: {e}")
        return 1


def cmd_build_waco(args: Any) -> int:
    """Build WACO executables (deprecated: use 'build waco' instead)."""
    warnings.warn("'build-waco' is deprecated. Use 'build waco' instead.", DeprecationWarning)
    args.system = 'waco'
    return cmd_build(args)


def cmd_build_halide(args: Any) -> int:
    """Build Halide executables (deprecated: use 'build halide' instead)."""
    warnings.warn("'build-halide' is deprecated. Use 'build halide' instead.", DeprecationWarning)
    args.system = 'halide'
    return cmd_build(args)


def cmd_list_systems(args: Any) -> int:
    systems = registry.list_systems()
    if systems:
        print("Registered systems:")
        for system in systems:
            print(f"  - {system}")
    else:
        print("No systems registered")
    return 0


def cmd_autotune_generic(args: Any) -> int:
    """Autotune a system using the configured strategy."""
    cfg = Config.load(args.config)
    system_name = args.system if hasattr(args, 'system') and args.system else cfg.system.get("name")

    if not system_name:
        raise SystemExit("System name must be specified (use 'system' argument or system.name in config)")

    system_config = cfg.get_system_config(system_name)
    system_config = {**system_config, **cfg.system}
    dataset = system_config.get("dataset", {})

    matrix = getattr(args, 'input', None) or getattr(args, 'matrix', None)
    if not matrix:
        raise SystemExit("--input is required")
    matrix_path = resolve_matrix_path(matrix, dataset.get("path", "."))
    matrix_base = os.path.basename(matrix_path)

    program_name = args.program if hasattr(args, 'program') and args.program else None
    if not program_name:
        program_name = registry.get_default_program(system_name)

    try:
        executor_class = get_executor_class(system_name)
        schedule_space_class = registry.get_schedule_space_for_program(system_name, program_name)
    except (KeyError, ValueError) as e:
        available_systems = list(get_registered_systems().keys())
        if available_systems:
            raise SystemExit(
                f"Unknown system: {system_name}. Available systems: {', '.join(available_systems)}\n"
                f"If {system_name} should be available, ensure it's registered (check dependencies)."
            )
        else:
            raise SystemExit(
                f"No systems registered. System '{system_name}' not found.\n"
                f"Error: {e}\n"
                f"Try: from deeptuner.system_registration import register_all_systems; register_all_systems()"
            )

    executor = executor_class(system_config)
    schedule_space = schedule_space_class.from_config(cfg.get_search_space())

    timeout = args.timeout if hasattr(args, 'timeout') and args.timeout else int(
        system_config.get("args", {}).get("timeout_sec", system_config.get("timeout_sec", 180))
    )

    strategy = args.strategy if hasattr(args, 'strategy') and args.strategy else 'opentuner'

    strategy_args = {}
    if hasattr(args, 'strategy_args') and args.strategy_args:
        try:
            strategy_args = json.loads(args.strategy_args)
        except json.JSONDecodeError as e:
            raise SystemExit(f"Invalid JSON in --strategy-args: {e}")

    if strategy == 'opentuner':
        if 'opentuner_args' not in strategy_args:
            strategy_args['opentuner_args'] = {}
        if hasattr(args, 'stop_after') and args.stop_after:
            strategy_args['opentuner_args']['stop-after'] = args.stop_after
        if hasattr(args, 'parallelism') and args.parallelism:
            strategy_args['opentuner_args']['parallelism'] = args.parallelism

    print(f"Autotuning {system_name} system with {strategy} strategy...")
    print(f"Program: {program_name}")
    print(f"Matrix: {matrix_base}")
    print(f"Timeout per evaluation: {timeout} seconds")

    try:
        binary_path = executor.build(program_name)
        print(f"Binary executable: {binary_path}")
    except Exception:
        pass
    print()

    autotuner = AutoTuner(
        cfg,
        executor=executor,
        schedule_space=schedule_space,
        strategy=strategy,
        strategy_kwargs=strategy_args,
        program_name=program_name,
    )

    best_schedule, best_runtime = autotuner.run(
        input_path=matrix_path,
        timeout_sec=timeout,
    )

    print()
    print("=" * 60)
    if best_schedule and best_runtime:
        print(f"Autotuning completed successfully!")
        print(f"  Best runtime: {best_runtime:.6f} ms")
        print(f"  Best schedule ID: {best_schedule.id[:80]}...")
    else:
        print("Autotuning completed but no valid schedule found.")
    print("=" * 60)

    if hasattr(args, 'output') and args.output:
        if os.path.isabs(args.output):
            output_path = args.output
        else:
            system_dir = os.path.join(_PACKAGE_DIR, system_name)
            os.makedirs(system_dir, exist_ok=True)
            output_path = os.path.join(system_dir, os.path.basename(args.output))

        try:
            autotuner.save_final_config(output_path)
            print(f"\nBest schedule saved to: {output_path}")
        except Exception as e:
            print(f"\nWarning: Could not save best schedule: {e}")

    return 0 if best_schedule else 1


def cmd_loop(args: Any) -> int:
    """Run the generic tuning loop using ProgramSpace / InputFeeder / ScheduleGenerator."""
    cfg = Config.load(args.config)
    system_name = args.system if hasattr(args, 'system') and args.system else cfg.system.get("name")

    if not system_name:
        raise SystemExit("System name must be specified")

    system_config = cfg.get_system_config(system_name)
    system_config = {**system_config, **cfg.system}

    program_name = args.program if hasattr(args, 'program') and args.program else None
    if not program_name:
        program_name = registry.get_default_program(system_name)

    try:
        executor_class = get_executor_class(system_name)
        schedule_space_class = registry.get_schedule_space_for_program(system_name, program_name)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"Unknown system '{system_name}': {e}")

    program_space_class = registry.get_program_space(system_name)
    input_feeder_class = registry.get_input_feeder(system_name)
    schedule_generator_class = registry.get_schedule_generator(system_name)

    if not program_space_class or not input_feeder_class or not schedule_generator_class:
        missing = []
        if not program_space_class:
            missing.append("ProgramSpace")
        if not input_feeder_class:
            missing.append("InputFeeder")
        if not schedule_generator_class:
            missing.append("ScheduleGenerator")
        raise SystemExit(
            f"System '{system_name}' is missing generic loop components: {', '.join(missing)}.\n"
            f"Register them with registry.register_program_space / register_input_feeder / "
            f"register_schedule_generator in the system's __init__.py."
        )

    executor = executor_class(system_config)
    schedule_space = schedule_space_class.from_config(cfg.get_search_space())
    program_space = program_space_class(system_config)
    input_feeder = input_feeder_class(system_config)
    schedule_generator = schedule_generator_class(system_config)

    iterations = args.iterations if hasattr(args, 'iterations') and args.iterations else 100
    schedules_per_input = (args.schedules_per_input
                           if hasattr(args, 'schedules_per_input') and args.schedules_per_input else 1)

    out_csv = args.out_csv if hasattr(args, 'out_csv') and args.out_csv else None
    logger = CsvLogger(out_csv) if out_csv else None

    print(f"Running generic tuning loop for {system_name} ({iterations} iterations, "
          f"{schedules_per_input} schedules/input)...")
    if out_csv:
        print(f"Logging results to: {out_csv}")
    print()

    autotuner = AutoTuner(
        cfg,
        program_space=program_space,
        input_feeder=input_feeder,
        schedule_generator=schedule_generator,
        executor=executor,
        schedule_space=schedule_space,
        program_name=program_name,
    )

    best_schedule, best_runtime = autotuner.run_loop(
        iterations=iterations,
        schedules_per_input=schedules_per_input,
        logger=logger,
    )

    print()
    print("=" * 60)
    if best_schedule and best_runtime is not None:
        print(f"Loop completed successfully!")
        print(f"  Best runtime: {best_runtime:.6f} ms")
        print(f"  Best schedule ID: {best_schedule.id[:80]}...")
    else:
        print("Loop completed but no valid schedule found.")
    print("=" * 60)

    return 0 if best_schedule else 1


def cmd_database(args: Any) -> int:
    """View and query the execution results database."""
    db = get_global_db()

    print(f"Execution Database: {db.db_path}")
    print()

    if args.stats:
        stats = db.get_statistics(args.system if args.system else None)
        print("=== Database Statistics ===")
        print()
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
        print()
        return 0

    if args.system:
        print(f"=== Records for System: {args.system} ===")
        print()

        data = db.get_system_data(
            system=args.system,
            program=args.program if args.program else None,
            input=args.input if args.input else None,
            success_only=args.success_only
        )

        if not data:
            print("No records found matching the criteria.")
            return 0

        print(f"Found {len(data)} records")
        print()

        limit = args.limit if args.limit else len(data)
        for i, record in enumerate(data[:limit], 1):
            print(f"{i}. ID: {record['id']}")
            print(f"   System: {record['system']}, Program: {record['program']}, Input: {record['input']}")
            schedule_preview = record['schedule'][:60] + "..." if len(record['schedule']) > 60 else record['schedule']
            print(f"   Schedule: {schedule_preview}")
            if record['runtime_ms']:
                print(f"   Runtime: {record['runtime_ms']:.6f} ms")
            else:
                print(f"   Runtime: N/A")
            print(f"   Success: {record['success']}")
            if record.get('error'):
                print(f"   Error: {record['error']}")
            print(f"   Timestamp: {record['timestamp']}")
            print()

        if len(data) > limit:
            print(f"... and {len(data) - limit} more records")
            print()

        if args.export:
            db.export_to_csv(
                args.export,
                system=args.system,
                program=args.program if args.program else None,
                success_only=args.success_only
            )
            print(f"Data exported to: {args.export}")
            return 0

    else:
        print("=== Recent Records ===")
        print()

        conn = sqlite3.connect(db.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM execution_results 
            ORDER BY timestamp DESC 
            LIMIT ?
        """, (args.limit if args.limit else 20,))

        rows = cursor.fetchall()
        conn.close()

        if not rows:
            print("No records found in database.")
            return 0

        print(f"Showing {len(rows)} most recent records:")
        print()

        for i, row in enumerate(rows, 1):
            print(f"{i}. ID: {row['id']}")
            print(f"   System: {row['system']}, Program: {row['program']}, Input: {row['input']}")
            schedule_preview = row['schedule'][:60] + "..." if len(row['schedule']) > 60 else row['schedule']
            print(f"   Schedule: {schedule_preview}")
            if row['runtime_ms']:
                print(f"   Runtime: {row['runtime_ms']:.6f} ms")
            else:
                print(f"   Runtime: N/A")
            print(f"   Success: {bool(row['success'])}")
            if row['error']:
                print(f"   Error: {row['error']}")
            print(f"   Timestamp: {row['timestamp']}")
            print()

    return 0


def cmd_train_pretrain(args: Any) -> int:
    """Pretrain cost model using collected data."""
    cfg = Config.load(args.config)
    system_name = args.system
    test_model = getattr(args, 'test', False)

    print(f"Pretraining cost model for {system_name} system")
    if test_model:
        print("Model testing will be performed after training")
    print("=" * 60)

    TrainerClass = registry.get_trainer(system_name)
    trainer = TrainerClass()
    cfg_dict = dict(cfg.raw)
    if hasattr(args, 'program') and args.program:
        cfg_dict.setdefault(system_name, {})
        cfg_dict[system_name] = dict(cfg_dict[system_name])
        cfg_dict[system_name]['program'] = args.program
    trainer.train({**cfg_dict, 'training_type': 'pretrain', 'test_model': test_model})
    return 0


def cmd_train_finetune(args: Any) -> int:
    """Finetune cost model using pretrained weights."""
    cfg = Config.load(args.config)
    system_name = args.system

    print(f"Finetuning cost model for {system_name} system")
    print("=" * 60)

    print("Finetuning not yet implemented")
    return 1


def _add_run_flags(parser) -> None:
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for this run (overrides <system>.training.seed)")
    parser.add_argument("--match-epochs-of", default=None, metavar="AL_RUN_STATS",
                        help="Run as many rounds as the converged run that wrote this al_run_stats.json, "
                             "early stops off (overrides active_match_epochs_of)")
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="Continue the run in RUN_DIR from its last round's checkpoint, as the same run "
                             "(same config; the session is added to its sessions.json)")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="With --resume: accept a different code commit (or a dirty tree); recorded")
    parser.add_argument("--extend-rounds", type=int, default=None, metavar="N",
                        help="With --resume: add N rounds to a run that finished at its round limit; recorded")


def _apply_run_flags(cfg_dict: Dict[str, Any], system_name: str, args: Any) -> None:
    seed = getattr(args, 'seed', None)
    match = getattr(args, 'match_epochs_of', None)
    if seed is None and match is None:
        return
    if seed is not None and seed < 0:
        raise SystemExit(f"--seed {seed}: expected a non-negative integer")
    sysd = dict(cfg_dict.get(system_name) or {})
    if seed is not None:
        sysd['training'] = {**(sysd.get('training') or {}), 'seed': seed}
    if match is not None:
        sysd['active_learning'] = {**(sysd.get('active_learning') or {}), 'active_match_epochs_of': match}
    cfg_dict[system_name] = sysd


def cmd_train_activelearn(args: Any) -> int:
    cfg = Config.load(args.config)
    system_name = args.system
    test_model = getattr(args, 'test', False)

    unsupported = getattr(system_config_schema(system_name), 'UNSUPPORTED_RUN_FLAGS', {})
    for flag, reason in unsupported.items():
        value = getattr(args, flag, None)
        if value is not None and value is not False:
            print(f"refused: --{flag.replace('_', '-')} is not supported for {system_name}: {reason}")
            return 2

    print(f"Active learning for {system_name} system")
    if test_model:
        print("Model testing will be performed after training")
    print("=" * 60)

    TrainerClass = registry.get_trainer(system_name)
    trainer = TrainerClass()
    cfg_dict = dict(cfg.raw)
    if hasattr(args, 'program') and args.program:
        cfg_dict.setdefault(system_name, {})
        cfg_dict[system_name] = dict(cfg_dict[system_name])
        cfg_dict[system_name]['program'] = args.program
    _apply_run_flags(cfg_dict, system_name, args)
    run_dir = getattr(args, 'resume', None)
    if run_dir is None and (getattr(args, 'allow_code_change', False) or getattr(args, 'extend_rounds', None)):
        raise SystemExit("--allow-code-change and --extend-rounds go with --resume RUN_DIR")
    resume = None if run_dir is None else {'run_dir': run_dir, 'allow_code_change': args.allow_code_change,
                                           'extend_rounds': args.extend_rounds}
    from .utils.interrupts import REFUSED_EXIT, RESUMABLE_EXIT, RunInterrupted, RunRefused
    try:
        trainer.train({**cfg_dict, 'training_type': 'activelearn', 'test_model': test_model,
                       **({'resume': resume} if resume else {})})
    except RunRefused as e:
        print(f"refused: {e}")
        return REFUSED_EXIT
    except RunInterrupted as e:
        print(f"interrupted ({e}); the run stopped at its last checkpoint. Resume it with the same command "
              f"and --resume {getattr(e, 'run_dir', '<its run directory>')}")
        return RESUMABLE_EXIT
    return 0


def cmd_train_evaluate(args: Any) -> int:
    """Evaluate trained model from DB (uses schedules explored during training)."""
    cfg = Config.load(args.config)
    system_name = args.system

    checkpoint = getattr(args, 'model_path', None)
    if not checkpoint:
        print("--model-path is required for evaluation")
        return 1

    max_epoch    = getattr(args, 'max_epoch', None)
    topk_execute = getattr(args, 'topk_execute', None)
    session_db   = getattr(args, 'session_db', None)
    program      = getattr(args, 'program', 'spmm')

    topk_source = "CLI"
    if topk_execute is None:
        topk_execute = int(cfg.raw.get(system_name, {}).get('testing', {}).get('topk_execute', 1))
        topk_source = "config"

    print(f"Evaluating cost model for {system_name} ({program})")
    print(f"  checkpoint   : {checkpoint}")
    print(f"  max_epoch    : {'all' if max_epoch is None else max_epoch}")
    print(f"  topk_execute : {topk_execute} (from {topk_source})")
    print("=" * 60)

    cfg_dict = dict(cfg.raw)
    if program:
        cfg_dict.setdefault(system_name, {})
        cfg_dict[system_name] = dict(cfg_dict[system_name])
        cfg_dict[system_name]['program'] = program

    if system_name == 'waco':
        from deeptuner.waco.training_pipeline import test_waco_model_from_db
        waco_cfg = cfg_dict.get('waco', {})
        training_data_path = waco_cfg.get('training_data', {}).get('path', '')
        dataset_path = waco_cfg.get('dataset', {}).get('path', '')
        ok = test_waco_model_from_db(
            cfg=cfg_dict,
            training_data_path=training_data_path,
            dataset_path=dataset_path,
            checkpoint_path=checkpoint,
            max_epoch=max_epoch,
            topk_execute=topk_execute,
            session_db_path=session_db,
        )
        return 0 if ok else 1
    else:
        print(f"test-from-db not yet implemented for system: {system_name}")
        return 1


def cmd_curves(args: Any) -> int:
    """Score a finished run's checkpoints on the test list in one fresh pass and write its curves."""
    run_dir = os.path.abspath(args.run_dir)
    config_path = args.config or os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(config_path):
        print(f"no config at {config_path}; pass --config")
        return 2
    save_dir = os.path.abspath(args.save_dir)
    out = os.path.abspath(args.out) if args.out else None
    for path in [save_dir] + ([out] if out else []):
        if path == run_dir or path.startswith(run_dir + os.sep):
            print(f"refused: {path} is inside the run being scored ({run_dir}), which is only read")
            return 2
    system = args.system
    cfg = dict(Config.load(config_path).raw)
    if system not in cfg:
        print(f"{config_path} has no {system} section")
        return 2
    sec = dict(cfg[system])
    if args.program:
        sec["program"] = args.program
    sec["training"] = dict(sec.get("training", {}), model_save_dir=save_dir)
    if args.f6:
        sec["testing"] = dict(sec.get("testing") or {}, f6=True)
    cfg[system] = sec
    cfg["system"] = dict(cfg.get("system") or {}, schedules_dir=os.path.join(save_dir, "schedules"))
    from deeptuner.waco.training_pipeline import curves_from_run
    if system == "waco":
        from deeptuner.waco.training_pipeline import WacoTrainingPipeline as cls
    elif system == "sparsetir":
        from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline as cls
        cfg["waco"] = cfg["sparsetir"]       # the pipeline reads the waco key
    else:
        print(f"curves: not implemented for system {system}")
        return 2
    print(f"Curves for {system} run {run_dir}")
    print(f"  config  : {config_path}")
    print(f"  save dir: {save_dir}")
    print("=" * 60)
    ok = curves_from_run(cfg, cfg["waco"].get("training_data", {}).get("path", ""),
                         cfg["waco"].get("dataset", {}).get("path", ""), run_dir, out, cls)
    return 0 if ok else 1


def cmd_search_eval(args: Any) -> int:
    """Score a finished run's checkpoints on one split with the config's matched search."""
    run_dir = os.path.abspath(args.run_dir)
    config_path = args.config or os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(config_path):
        print(f"no config at {config_path}; pass --config")
        return 2
    save_dir = os.path.abspath(args.save_dir)
    out = os.path.abspath(args.out) if args.out else None
    for path in [save_dir] + ([out] if out else []):
        if path == run_dir or path.startswith(run_dir + os.sep):
            print(f"refused: {path} is inside the run being scored ({run_dir}), which is only read")
            return 2
    system = args.system
    cfg = dict(Config.load(config_path).raw)
    if system not in cfg:
        print(f"{config_path} has no {system} section")
        return 2
    sec = dict(cfg[system])
    if args.program:
        sec["program"] = args.program
    if not (sec.get("testing") or {}).get("search"):
        print(f"refused: {config_path} has no {system}.testing.search block")
        return 2
    if sec["testing"]["search"].get("pool") != "space" and not os.path.exists(os.path.join(run_dir, "session.db")):
        print(f"refused: {run_dir} has no session.db, which a pool of the run's schedules is drawn from")
        return 2
    for key in ("slow", "screen"):
        if getattr(args, key):
            sec["testing"] = dict(sec["testing"], search=dict(sec["testing"]["search"], **{key: getattr(args, key)}))
    sec["training"] = dict(sec.get("training", {}), model_save_dir=save_dir)
    cfg[system] = sec
    cfg["system"] = dict(cfg.get("system") or {}, schedules_dir=os.path.join(save_dir, "schedules"))
    from deeptuner.evaluation import external as external_lib
    from deeptuner.utils.config import ConfigError
    try:
        names = [external_lib.parse_spec(e) for e in args.external or []]
    except ConfigError as e:
        print(f"refused: {e}")
        return 2
    for name, directory in names:
        if not os.path.isdir(directory):
            print(f"refused: --external {name}: {directory} is not a directory")
            return 2
    if len({n for n, _ in names}) != len(names):
        print("refused: an --external name is given twice")
        return 2
    if args.per_schedule_timeout_ms is not None:
        if args.per_schedule_timeout_ms < 1:
            print(f"refused: --per-schedule-timeout-ms {args.per_schedule_timeout_ms}; expected at least 1")
            return 2
        cfg["system"]["per_schedule_timeout_ms"] = args.per_schedule_timeout_ms
    if getattr(args, "lookup", None):
        return _search_eval_lookup(cfg, system, args, run_dir, out)
    if getattr(args, "recorded", None):
        return _search_eval_recorded(cfg, system, args, run_dir, out)
    why = _search_eval_service(cfg["system"], args, run_dir)
    if why:
        print(f"refused: {why}")
        return 2
    from deeptuner.waco.training_pipeline import search_eval_from_run
    if system == "waco":
        from deeptuner.waco.training_pipeline import WacoTrainingPipeline as cls
    elif system == "sparsetir":
        from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline as cls
        cfg["waco"] = cfg["sparsetir"]       # the pipeline reads the waco key
    else:
        print(f"search-eval: not implemented for system {system}")
        return 2
    print(f"Matched-search evaluation of {system} run {run_dir} on the {args.split} split")
    print(f"  config     : {config_path}")
    print(f"  checkpoints: {args.checkpoint or ['final']}")
    print(f"  externals  : {args.external or []} (check {args.external_check})")
    print(f"  budget     : {cfg['system'].get('per_schedule_timeout_ms')} ms per schedule; slow picks headline "
          f"{cfg['waco']['testing']['search'].get('slow', 'budget')}; shape screen "
          f"{cfg['waco']['testing']['search'].get('screen', 'none')}")
    print(f"  save dir   : {save_dir}")
    if str(cfg["system"].get("executor") or "local") == "service":
        svc = cfg["system"]["service"]
        print(f"  service    : run {svc['run']} on {svc.get('host')}'s queue at {svc.get('root')}")
    print("=" * 60)
    from deeptuner.evaluation.external import ListRefused
    try:
        ok = search_eval_from_run(cfg, cfg["waco"].get("training_data", {}).get("path", ""),
                                  cfg["waco"].get("dataset", {}).get("path", ""), run_dir, args.split,
                                  args.checkpoint, out, cls, externals=args.external,
                                  external_check=args.external_check, boot=args.boot)
    except ListRefused as e:
        print(f"refused (nothing measured): {e}")
        return 2
    return 0 if ok else 1


def _search_eval_recorded(cfg: Dict[str, Any], system: str, args: Any, run_dir: str, out: Optional[str]) -> int:
    """search-eval --recorded: one checkpoint, no externals, nothing measured."""
    if args.external:
        print("refused: --recorded reports a recorded pass; external lists are measured")
        return 2
    if args.checkpoint and len(args.checkpoint) != 1:
        print("refused: --recorded reports one checkpoint's pass; give one --checkpoint")
        return 2
    db_path, sep, eval_id = args.recorded.rpartition(":") if ":" in os.path.basename(args.recorded) \
        else (args.recorded, "", "")
    if not sep:
        db_path = args.recorded
    db_path = os.path.abspath(db_path)
    if system == "waco":
        from deeptuner.waco.training_pipeline import WacoTrainingPipeline as cls
    elif system == "sparsetir":
        from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline as cls
        cfg["waco"] = cfg["sparsetir"]
    else:
        print(f"search-eval: not implemented for system {system}")
        return 2
    checkpoint = (args.checkpoint or ["final"])[0]
    print(f"Recorded matched pass of {system} run {run_dir} on the {args.split} split (nothing is measured)")
    print(f"  eval DB    : {db_path}{(':' + eval_id) if eval_id else ''}")
    print(f"  checkpoint : {checkpoint}")
    print("=" * 60)
    from deeptuner.waco.training_pipeline import recorded_eval_from_run
    ok = recorded_eval_from_run(cfg, cfg["waco"].get("training_data", {}).get("path", ""),
                                cfg["waco"].get("dataset", {}).get("path", ""), run_dir, args.split, db_path,
                                eval_id or None, checkpoint, out, cls, boot=args.boot)
    return 0 if ok else 1


def _search_eval_lookup(cfg: Dict[str, Any], system: str, args: Any, run_dir: str, out: Optional[str]) -> int:
    """search-eval --lookup: one checkpoint's pass with a recorded pass's rows in place of the executor."""
    if system == "sparsetir":
        print("refused: --lookup reads a recorded WACO pass; SparseTIR's recorded times are its sweep "
              "(lookup-eval sparsetir)")
        return 2
    if system != "waco":
        print(f"search-eval: not implemented for system {system}")
        return 2
    for given, why in ((args.recorded, "--recorded reports the recorded pass and --lookup computes from this "
                                       "machine's picks; give one"),
                       (args.external, "--lookup measures nothing; external lists are measured"),
                       (args.checkpoint and len(args.checkpoint) != 1,
                        "--lookup reads one checkpoint's recorded pass; give one --checkpoint"),
                       ([f for f in (args.service_root, args.service_host, args.service_run) if f is not None],
                        "--lookup measures nothing; the service flags do not apply")):
        if given:
            print(f"refused: {why}")
            return 2
    db_path, sep, eval_id = args.lookup.rpartition(":") if ":" in os.path.basename(args.lookup) \
        else (args.lookup, "", "")
    db_path = os.path.abspath(db_path if sep else args.lookup)
    checkpoint = (args.checkpoint or ["final"])[0]
    print(f"Lookup pass of {system} run {run_dir} on the {args.split} split (nothing is timed)")
    print(f"  recorded   : {db_path}{(':' + eval_id) if eval_id else ''}, read as an immutable file")
    print(f"  checkpoint : {checkpoint}")
    print("=" * 60)
    from deeptuner.waco.lookup_executor import LookupRefused
    from deeptuner.waco.training_pipeline import lookup_eval_from_run
    try:
        ok = lookup_eval_from_run(cfg, cfg["waco"].get("training_data", {}).get("path", ""),
                                  cfg["waco"].get("dataset", {}).get("path", ""), run_dir, args.split, db_path,
                                  eval_id or None, checkpoint, out)
    except LookupRefused as e:
        print(f"refused (nothing ranked): {e}")
        return 2
    return 0 if ok else 1


def _search_eval_service(system_cfg: Dict[str, Any], args: Any, run_dir: str) -> Optional[str]:
    """The pass's service settings, set in place, or why they are refused; a pass has its own run name on the queue."""
    flags = {"root": args.service_root, "host": args.service_host, "run": args.service_run}
    given = {k: v for k, v in flags.items() if v is not None}
    if str(system_cfg.get("executor") or "local") != "service":
        return f"--service-{sorted(given)[0]} needs system.executor: service" if given else None
    svc = dict(system_cfg.get("service") or {})
    scored = svc.get("run")
    svc.update(given)
    if "root" in given:
        svc["root"] = os.path.abspath(given["root"])
    root = os.path.abspath(os.path.expandvars(str(svc.get("root") or "")))
    if root == run_dir or root.startswith(run_dir + os.sep):
        return f"the service root {root} is inside the run being scored ({run_dir}), which is only read"
    if "run" not in given:
        import time
        svc["run"] = f"{scored or 'run'}-search-{args.split}-{time.strftime('%Y%m%dT%H%M%S')}"
    elif scored and svc["run"] == scored and "root" not in given:
        return f"--service-run {scored} is the scored run's own queue run; give the pass a name of its own"
    from deeptuner.evaluation.external import NAME
    if not NAME.match(str(svc["run"])):
        return f"service run name {svc['run']!r}: letters, digits, '.', '_', '-' only"
    system_cfg["service"] = svc
    return None


def cmd_retrain(args: Any) -> int:
    """Retrain a cost model on a finished run's labels, measuring nothing."""
    run_dir = os.path.abspath(args.run_dir)
    config_path = args.config or os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(config_path):
        print(f"no config at {config_path}; pass --config")
        return 2
    save_dir = os.path.abspath(args.save_dir)
    if save_dir == run_dir or save_dir.startswith(run_dir + os.sep):
        print(f"refused: {save_dir} is inside the run being retrained ({run_dir}), which is only read")
        return 2
    if not os.path.exists(os.path.join(run_dir, "session.db")):
        print(f"refused: {run_dir} has no session.db")
        return 2
    system = args.system
    cfg = dict(Config.load(config_path).raw)
    if system not in cfg:
        print(f"{config_path} has no {system} section")
        return 2
    sec = dict(cfg[system])
    training = dict(sec.get("training") or {}, model_save_dir=save_dir, pretrained_model_path=None)
    for key, value in (("learning_rate", args.lr), ("margin", args.margin), ("batch_size", args.batch_size),
                       ("weighted_loss", args.weighted_loss), ("weighted_loss_scale", args.weighted_loss_scale),
                       ("seed", args.seed)):
        if value is not None:
            training[key] = value
    sec["training"] = training
    cfg[system] = sec
    from deeptuner.utils.config import validate_system_section
    validate_system_section(cfg, system)          # the overrides pass the same checks as a file's
    from deeptuner.waco.retrain import retrain_from_run
    if system == "waco":
        from deeptuner.waco.training_pipeline import WacoTrainingPipeline as cls
    elif system == "sparsetir":
        from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline as cls
        cfg["waco"] = cfg["sparsetir"]       # the pipeline reads the waco key
    else:
        print(f"retrain: not implemented for system {system}")
        return 2
    print(f"Retraining {system} on the labels of {run_dir}")
    print(f"  config  : {config_path}")
    print(f"  epochs  : {args.epochs} from {args.init}; checkpoint chosen by {args.select}")
    print(f"  save dir: {save_dir}")
    print("=" * 60)
    out = retrain_from_run(cfg, cfg["waco"].get("training_data", {}).get("path", ""),
                           cfg["waco"].get("dataset", {}).get("path", ""), run_dir, args.epochs,
                           args.init, args.select, cls)
    print(f"retrain run: {out}")
    return 0


def cmd_f6_pool(args: Any) -> int:
    """Draw a system's F6 pool for the test list, or measure a drawn pool into a DB of its own."""
    if args.system != "waco":
        print(f"f6-pool: {args.system} has no drawn pool (SparseTIR ranks its whole sweep from the lookup tables)")
        return 2
    save_dir = os.path.abspath(args.save_dir)
    cfg = dict(Config.load(args.config).raw)
    if "waco" not in cfg:
        print(f"{args.config} has no waco section")
        return 2
    sec = dict(cfg["waco"])
    if args.program:
        sec["program"] = args.program
    sec["training"] = dict(sec.get("training", {}), model_save_dir=save_dir)
    cfg["waco"] = sec
    cfg["system"] = dict(cfg.get("system") or {}, schedules_dir=os.path.join(save_dir, "schedules"))
    tdp = sec.get("training_data", {}).get("path", "")
    dp = sec.get("dataset", {}).get("path", "")
    from deeptuner.waco import training_pipeline as tp
    if args.action == "draw":
        if os.path.exists(args.out):
            print(f"refused: {args.out} exists; a pool is drawn once")
            return 2
        sha = tp.f6_pool_draw(cfg, tdp, dp, args.n, args.seed, args.out)
        print(f"f6-pool: wrote {args.out} (sha256 {sha})")
        return 0
    import sqlite3
    from deeptuner.utils import execution_db
    db_path = os.path.abspath(args.db)
    if os.path.exists(db_path):
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            cached = conn.execute("SELECT COUNT(*) FROM execution_results").fetchone()[0] \
                if "execution_results" in tables else 0
        if cached:
            print(f"refused: {db_path} holds {cached} cached measurements; a pool is measured into a DB of its own")
            return 2
    if execution_db._global_db is not None and os.path.abspath(execution_db._global_db.db_path) != db_path:
        print(f"refused: this process already opened the DB {execution_db._global_db.db_path}")
        return 2
    os.environ["DEEPTUNER_DB"] = db_path
    summary = tp.f6_pool_measure(cfg, tdp, dp, args.pools)
    if os.path.abspath(execution_db.get_global_db().db_path) != db_path:
        raise RuntimeError(f"f6-pool: measured into {execution_db.get_global_db().db_path}, not {db_path}")
    print(f"f6-pool: {summary['eval_id']} closed in {db_path}: {summary['rows']} rows, {summary['by_status']}")
    return 0


def cmd_schedule_files(args: Any) -> int:
    """Time each matrix's schedule file into a DB of its own, or export those timings as a label table."""
    if args.system != "waco":
        print(f"schedule-files: {args.system} has no schedule files (SparseTIR's labels are its sweep tables)")
        return 2
    cfg = dict(Config.load(args.config).raw)
    if "waco" not in cfg:
        print(f"{args.config} has no waco section")
        return 2
    sec = dict(cfg["waco"])
    if args.program:
        sec["program"] = args.program
    program = sec.get("program", "spmm")
    tdp = os.path.expandvars(sec.get("training_data", {}).get("path", ""))
    dp = os.path.expandvars(sec.get("dataset", {}).get("path", ""))
    from deeptuner.waco import training_pipeline as tp
    db_path = os.path.abspath(args.db)
    if args.action == "export":
        if not os.path.exists(db_path):
            print(f"refused: {db_path} does not exist")
            return 2
        try:
            rec = tp.schedule_files_export(db_path, os.path.abspath(args.out), tp.schedule_files_lists(cfg, tdp), program)
        except (FileExistsError, ValueError) as e:
            print(f"refused: {e}")
            return 2
        c = rec["counts"]
        print(f"schedule-files: wrote {args.out}: {c['pairs']} labels on {c['matrices_timed']} matrices "
              f"(train {c['train']} of {c['train_listed']}, validation {c['validation']} of {c['validation_listed']})")
        return 0
    import sqlite3
    from deeptuner.utils import execution_db
    if os.path.exists(db_path):
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            cached = conn.execute("SELECT COUNT(*) FROM execution_results").fetchone()[0] \
                if "execution_results" in tables else 0
        if cached:
            print(f"refused: {db_path} holds {cached} cached measurements; schedule files are timed into a DB of their own")
            return 2
    if execution_db._global_db is not None and os.path.abspath(execution_db._global_db.db_path) != db_path:
        print(f"refused: this process already opened the DB {execution_db._global_db.db_path}")
        return 2
    save_dir = os.path.abspath(args.save_dir)
    sec["training"] = dict(sec.get("training", {}), model_save_dir=save_dir)
    cfg["waco"] = sec
    cfg["system"] = dict(cfg.get("system") or {}, schedules_dir=os.path.join(save_dir, "schedules"))
    os.environ["DEEPTUNER_DB"] = db_path
    summary = tp.schedule_files_measure(cfg, tdp, dp, os.path.abspath(args.schedules))
    if os.path.abspath(execution_db.get_global_db().db_path) != db_path:
        raise RuntimeError(f"schedule-files: measured into {execution_db.get_global_db().db_path}, not {db_path}")
    print(f"schedule-files: {summary['eval_id']} closed in {db_path}: {summary['rows']} rows, {summary['by_status']}")
    return 0


def cmd_acquisition(args: Any) -> int:
    """AF and EF of finished runs, which are only read, against a uniform arm and closed-form random sampling."""
    from deeptuner.evaluation import acquisition as acq
    from deeptuner.utils.measurement_context import file_sha256

    system = args.system
    if system not in ("waco", "sparsetir"):
        print(f"acquisition: not implemented for system {system}")
        return 2
    spec: Dict[str, str] = {}
    for item in args.arm:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in spec:
            print(f"acquisition: --arm takes NAME=RUN_DIR with distinct names, got {item!r}")
            return 2
        spec[name] = os.path.abspath(path)
    if args.uniform not in spec or len(spec) < 2:
        print(f"acquisition: the uniform arm {args.uniform!r} and at least one other arm are needed")
        return 2
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        print(f"refused: {out} exists")
        return 2
    for run_dir in spec.values():
        if out.startswith(run_dir + os.sep):
            print(f"refused: {out} is inside a run being read ({run_dir})")
            return 2
    try:
        targets_h = [float(x) for x in args.targets_h.split(",") if x.strip()]
        targets_q = [float(x) for x in args.targets_q.split(",") if x.strip()]
    except ValueError:
        print("acquisition: targets are comma-separated numbers")
        return 2

    cfgs, trains, programs, tables, spaces = {}, {}, {}, {}, {}
    for name, run_dir in spec.items():
        path = os.path.join(run_dir, "resolved_config.yaml")
        if not os.path.exists(path):
            print(f"acquisition: arm {name} has no resolved_config.yaml in {run_dir}")
            return 2
        cfg = dict(Config.load(path).raw)
        if system not in cfg:
            print(f"acquisition: {path} has no {system} section")
            return 2
        sec = cfg[system]
        train_file = os.path.join(sec.get("training_data", {}).get("path", ""), "train.txt")
        if not os.path.exists(train_file):
            print(f"acquisition: arm {name}'s training list {train_file} is missing")
            return 2
        with open(train_file) as f:
            trains[name] = [ln.strip() for ln in f if ln.strip()]
        programs[name] = sec.get("program", "spmm")
        if system == "sparsetir":
            merged = {**sec, **(cfg.get("system") or {})}
            tables[name] = {k: file_sha256(merged[k]) for k in ("runtime_csv", "test_csv", "baseline_csv")
                            if merged.get(k)}
            from deeptuner.sparsetir.training_pipeline import _schedule_space
            spaces[name] = file_sha256(_schedule_space(programs[name], sec).space_file())
        cfgs[name] = cfg
    first = next(iter(spec))
    for what, by_arm in (("training lists", {n: tuple(v) for n, v in trains.items()}),
                         ("programs", programs), ("lookup tables", {n: tuple(sorted(v.items())) for n, v in tables.items()}),
                         ("space files", spaces)):
        if len(set(by_arm.values())) > 1:
            print(f"refused: the arms' {what} differ: {sorted(n for n in by_arm if by_arm[n] != by_arm[first])} "
                  f"against {first}")
            return 2
    usec = cfgs[args.uniform][system]
    selector = (usec.get("active_learning") or {}).get(
        "active_selector", (usec.get("training") or {}).get("active_selector"))
    if selector != "random":
        print(f"refused: the uniform arm {args.uniform} was configured with selector {selector!r}")
        return 2
    inputs = trains[first]
    arms = {name: acq.read_arm(name, d) for name, d in spec.items()}
    if system == "sparsetir":
        from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline as cls
        cfg = dict(cfgs[first])
        cfg["waco"] = cfg["sparsetir"]       # the pipeline reads the waco key
        pool, times, desc = cls.space_times(cfg, inputs)
        truth = acq.truth_from_space(inputs, pool, times, args.top_k, desc["source"])
    else:
        from deeptuner.waco.training_pipeline import WacoTrainingPipeline as cls
        if cls.space_times(cfgs[first], inputs) is not None:
            raise RuntimeError("acquisition: WACO has a fully timed space; use it")
        desc = {}
        truth = acq.truth_from_arms(arms, args.uniform, inputs, args.top_k)
    res = acq.compare(arms, truth, args.uniform, targets_h, targets_q)
    res.update(system=system, program=programs[first], training_inputs=len(inputs),
               truth_description=desc, lookup_tables=tables.get(first))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True, allow_nan=False)
    os.replace(tmp, out)

    fmt = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"
    print(f"acquisition: {system} {programs[first]}, {len(truth.ref)} of {len(inputs)} training inputs "
          f"({truth.source}); uniform arm {args.uniform}")
    for name, a in res["arms"].items():
        p = a["curve"][-1]
        h = f", H{truth.k} {fmt(p.get('h'))} (random {fmt(p.get('h_random'))})" if truth.full else ""
        print(f"  {name}: {a['labels']} labels over {a['rounds']} rounds; final Q {fmt(p['q'])} "
              f"(random {fmt(p['q_random'])} on {p['q_random_inputs']} inputs){h}")
    for r in res["af"]:
        print(f"  AF {r['arm']} {r['metric']} >= {r['target']}: n {fmt(r['n_arm'], 0)} ({r['n_arm_is']}), "
              f"vs uniform {fmt(r['af_uniform'], 2)}, vs random {fmt(r['af_random'], 2)}")
    print(f"acquisition: wrote {out}")
    return 0


def cmd_headers(args: Any) -> int:
    """Write a list's matrix headers (rows, cols, nnz), so a model can be scored without the list's matrices."""
    from deeptuner.waco.training_pipeline import write_headers
    names = [l.strip() for l in open(args.list) if l.strip()]
    try:
        n = write_headers(names, args.dataset, args.out)
    except FileNotFoundError as e:
        print(f"refused: {e}")
        return 2
    print(f"{args.out}: {n} headers")
    return 0


def cmd_lookup_eval(args: Any) -> int:
    """SparseTIR: score a finished run's checkpoints from the recorded sweep (modelled times)."""
    from deeptuner.sparsetir.lookup_eval import HNSW_DEFAULT, lookup_eval
    if args.reason:
        os.environ["DEEPTUNER_LOOK_REASON"] = args.reason
    hnsw = None
    if args.hnsw:
        hnsw = {"M": args.hnsw_M, "ef_construction": args.hnsw_efc, "ef": args.hnsw_ef,
                "candidates": args.hnsw_candidates}
    try:
        lookup_eval(args.config, args.run_dir, args.split, args.out, which=args.which.split(","),
                    only=[x for x in args.only.split(",") if x], also_path=[tuple(x.split("=", 1)) for x in args.also_path],
                    seed=args.seed, hnsw=hnsw)
    except (ValueError, FileNotFoundError) as e:
        print(f"refused: {e}")
        return 2
    return 0


def cmd_live_eval(args: Any) -> int:
    """SparseTIR: time a finished run's picks on this GPU."""
    from deeptuner.sparsetir.live_eval import live_eval
    from deeptuner.sparsetir.live_executor import WorkerFailed
    if args.reason:
        os.environ["DEEPTUNER_LOOK_REASON"] = args.reason
    hnsw = None
    if args.hnsw:
        hnsw = {"M": args.hnsw_M, "ef_construction": args.hnsw_efc, "ef": args.hnsw_ef,
                "candidates": args.hnsw_candidates}
    try:
        live_eval(args.config, args.run_dir, args.split, args.out, which=args.which.split(","),
                  only=[x for x in args.only.split(",") if x], seed=args.seed, hnsw=hnsw)
    except (ValueError, FileNotFoundError, WorkerFailed) as e:
        print(f"refused: {e}")
        return 2
    return 0


def cmd_sweep(args: Any) -> int:
    """SparseTIR: time the whole space on a list of matrices and write the tables."""
    from deeptuner.sparsetir.sweep import sweep
    from deeptuner.sparsetir.live_executor import WorkerFailed
    try:
        sweep(args.config, args.matrices, args.out)
    except (ValueError, FileNotFoundError, WorkerFailed) as e:
        print(f"refused: {e}")
        return 2
    return 0


def cmd_records(args: Any) -> int:
    """A finished run's own record: rounds, hours, labels, hit rate and shares of a reference collection."""
    from deeptuner.evaluation import records
    try:
        rec = records.run_record(args.run_dir, args.reference_labels, args.reference_hours, args.count)
    except (FileNotFoundError, ValueError) as e:
        print(f"refused: {e}")
        return 2
    line = (f"{rec['run_dir']}: {rec['rounds']} rounds ({rec['epochs_trained']} epochs trained, "
            f"{rec['completion_reason']}), {rec['labels']:,} labels ({rec['train_labels']:,} train, "
            f"{rec['validation_labels']:,} validation), collection {rec['collect_h']:.2f} h, training "
            f"{rec['train_h']:.2f} h")
    if rec.get("hit_rate_last") is not None:
        line += f", last hit rate {rec['hit_rate_last']:.2f}%"
    if "share_pct" in rec:
        what = {"all": "labels", "train": "training labels", "programs": "training programs"}[args.count]
        line += (f"; {rec['counted_labels']:,} {what} are "
                 f"{rec['share_pct']:.2f}% of {args.reference_labels:,.0f} ({rec['fewer']:.1f}x fewer)")
    if "hours_share_pct" in rec:
        line += f", {rec['hours_share_pct']:.2f}% of {args.reference_hours:g} h"
    print(line)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    return 0


def cmd_score(args: Any) -> int:
    """Recompute evaluation passes from the eval tables alone and compare with what each run stored."""
    from deeptuner.evaluation import looks, scoring

    if not os.path.exists(args.db):
        print(f"no database at {args.db}")
        return 2
    looks.require_writable()
    with sqlite3.connect(f"file:{args.db}?mode=ro", uri=True) as conn:
        known = [r[0] for r in conn.execute("SELECT eval_id FROM eval_runs ORDER BY started_at, eval_id")]
    asked = list(args.eval_id or [])
    missing = [e for e in asked if e not in known]
    if missing:
        print(f"no eval {missing} in {args.db}")
        return 1
    status, report = 0, {}
    for eid in asked or known:
        try:
            sc = scoring.score_eval(args.db, eid, seed=args.seed, n_boot=args.n_boot)
        except (KeyError, ValueError) as e:
            print(f"{eid}: cannot be scored: {e}")
            report[eid] = {"error": str(e)}
            if asked:
                status = 1
            continue
        cfg = sc["config"]
        head = f"{eid}  phase {sc['phase']}"
        if cfg.get("checkpoint"):
            head += f", checkpoint {cfg['checkpoint']}"
        if sc["phase"] == "f6":
            diffs = scoring.f6_differences(sc, sc["stored"])
            print(head)
            for k, v in sc["per_k"].items():
                g = "n/a" if v["geomean"] is None else f"{v['geomean']:.4f}"
                print(f"  s_{k}: {g} over N={v['n']}")
            tau = sc["tau_b"]
            print(f"  tau_b: {'n/a' if tau['mean'] is None else format(tau['mean'], '.4f')} over N={tau['n']}")
            print(f"  flow: {sc['flow']}")
            print("  stored: DIFFERS" if diffs else "  stored: matches")
            for d in diffs:
                print(f"    {d}")
            if diffs:
                status = 1
            report[eid] = {"phase": "f6", "config": cfg, "per_k": sc["per_k"], "tau_b": tau,
                           "flow": sc["flow"], "differences": diffs}
            continue
        if sc["phase"] == "replay-topk":
            diffs = scoring.replay_topk_differences(sc, sc["stored"])
            print(head)
            for split, v in sc["per_split"].items():
                for j, k in enumerate(sc["ks"]):
                    print(f"  {split} top-{k}: err {v['topk_err'][j]:.4f}, speedup mean {v['topk_speedup_mean'][j]:.4f}, "
                          f"best {v['topk_speedup_best'][j]:.4f}, vs fastest {v['topk_speedup_vs_fastest'][j]:.4f} "
                          f"over N={v['n']}")
            print("  stored: DIFFERS" if diffs else "  stored: matches")
            for d in diffs:
                print(f"    {d}")
            if diffs:
                status = 1
            report[eid] = {"phase": "replay-topk", "config": cfg, "per_split": sc["per_split"], "differences": diffs}
            continue
        diffs = scoring.differences(sc, sc["stored"])
        if sc.get("of_eval"):
            head += f", re-measures {sc['of_eval']}"
        print(head)
        for k, v in sc["per_k"].items():
            itt, so = v["itt"], v["scored"]
            lo, hi = itt["ci95"]
            ci = "" if lo is None else f" [{lo:.4f}, {hi:.4f}]"
            g = "n/a" if itt["geomean"] is None else f"{itt['geomean']:.4f}x"
            gs = "n/a" if so["geomean"] is None else f"{so['geomean']:.4f}x"
            print(f"  top-{k}: ITT {g}{ci} over N={itt['n']} ({itt['filled']} at 1.0x); "
                  f"scored only {gs} over {so['n']}")
        print(f"  flow: {sc['flow']}")
        if not sc["stored"].get("per_k"):
            print("  stored: no per-k numbers to compare")
        elif diffs:
            status = 1
            print("  stored: DIFFERS")
            for d in diffs:
                print(f"    {d}")
        else:
            print("  stored: matches")
        report[eid] = {k: sc[k] for k in ("phase", "config", "per_k", "flow", "reasons", "per_input")}
        report[eid].update({"of_eval": sc.get("of_eval"), "differences": diffs})
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1, sort_keys=True, default=str)
    looks.append("rescore", "as recorded", db=os.path.abspath(args.db), evals=sorted(report),
                 phases=sorted({str(r.get("phase")) for r in report.values()}), exit=status)
    return status


def cmd_app_eval(args: Any) -> int:
    """Benchmark cost-model weights on a system's applications, or print the recorded tables."""
    from deeptuner.halide import app_eval
    return app_eval.run_command(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deeptuner")
    sub = p.add_subparsers(dest="cmd")

    pb = sub.add_parser("build", help="Build executables for a specified system")
    pb.add_argument("system", help="System name (e.g., waco, halide)")
    pb.add_argument("--compiler", 
                    help="Compiler to use (e.g., gcc, g++, clang, icc)")
    pb.add_argument("--build-type", choices=["Debug", "Release"], 
                    default="Release", help="Build type")
    pb.add_argument("--numcore", type=int, default=None,
                    help="WACO: threads compiled into the binaries (or WACO_NUMCORE); required")
    pb.add_argument("--waco-home", default=None,
                    help="WACO: tree to build in (default $WACO_HOME, else the package's copy)")
    pb.add_argument("--platform", default=None,
                    help="WACO: the host's platform class (or DEEPTUNER_PLATFORM); required")
    pb.add_argument("--toolchain", default=None,
                    help="WACO: bin directory of the gcc/g++ the build pins for its drivers and kernels "
                         "(default $DEEPTUNER_TOOLCHAIN, else this env's bin)")
    pb.add_argument("--shared", action="store_true",
                    help="Halide: build the missing parts of the shared stack (LLVM takes hours) and stop")
    pb.add_argument("--jobs", type=int, default=None, help="Halide: parallel build jobs (or JOBS)")
    pb.add_argument("--cpuset", default=None, help="Halide: CPU list the build is pinned to (or CPUSET)")
    pb.set_defaults(func=cmd_build)

    pbw = sub.add_parser("build-waco", help="Build WACO executables (deprecated: use 'build waco')")
    pbw.add_argument("--compiler", choices=["gcc", "icc", "clang"], 
                    help="Compiler to use (default: gcc)")
    pbw.add_argument("--build-type", choices=["Debug", "Release"], 
                    default="Release", help="Build type")
    pbw.add_argument("--numcore", type=int, default=None,
                    help="WACO: threads compiled into the binaries (or WACO_NUMCORE); required")
    pbw.add_argument("--platform", default=None,
                    help="WACO: the host's platform class (or DEEPTUNER_PLATFORM); required")
    pbw.set_defaults(func=cmd_build_waco)

    pbh = sub.add_parser("build-halide", help="Build Halide executables (deprecated: use 'build halide')")
    pbh.add_argument("--compiler", choices=["g++", "clang++", "icc"], 
                    help="Compiler to use (default: g++)")
    pbh.add_argument("--build-type", choices=["Debug", "Release"], 
                    default="Release", help="Build type")
    pbh.set_defaults(func=cmd_build_halide)

    pe = sub.add_parser("eval", help="Run evaluation for specified system")
    pe.add_argument("--config", required=True)
    pe.add_argument("system", help="System name (e.g., waco)")
    pe.add_argument("--input", "--matrix", dest="input", required=False, help="Input filename or absolute path (e.g. cavity24)")
    pe.add_argument("--program", help="Program name (e.g., spmm, spmv, sddmm for WACO). Default: spmm for WACO, system name for others")
    pe.add_argument("--timeout", type=int, default=None, help="Timeout in seconds per evaluation (overrides config)")
    pe.add_argument("--sampled", action="store_true", help="Sample multiple schedules and evaluate")
    pe.add_argument("--samples", type=int, default=5, help="Number of samples (only with --sampled)")
    pe.add_argument("--profile", action="store_true", help="Profile schedules from the search space (default: 100 random samples)")
    pe.add_argument("--profile-strategy", choices=['random', 'opentuner', 'beam', 'montecarlo'], default='random',
                    help="Strategy to use for profiling (default: random). 'random' samples uniformly, others use guided search with limited iterations.")
    pe.add_argument("--out_csv", default="results.csv", help="Output CSV file (only with --sampled or --profile)")
    pe.add_argument("--pretrained", help="TPUGraphs: the weights to score")
    pe.add_argument("--eval-csv", dest="eval_csv", help="TPUGraphs: per-program CSV (default: in the eval's run directory)")
    pe.add_argument("--db", help="TPUGraphs: database for the eval records (default: in the eval's run directory)")
    pe.set_defaults(func=cmd_eval_generic)

    pew = sub.add_parser("eval-waco", help="Run evaluation for WACO system (deprecated: use 'eval waco')")
    pew.add_argument("--config", required=True)
    pew.add_argument("--matrix", required=False, help="Matrix filename or absolute path to .csr")
    pew.set_defaults(func=cmd_eval_waco)

    ps = sub.add_parser("eval-waco-sampled", help="Sample schedules for WACO (deprecated: use 'eval waco --sampled')")
    ps.add_argument("--config", required=True)
    ps.add_argument("--matrix", required=True, help="Matrix filename or absolute path to .csr")
    ps.add_argument("--samples", type=int, default=5)
    ps.add_argument("--out_csv", default="results.csv")
    ps.set_defaults(func=cmd_eval_waco_sampled)

    pretrain_top = sub.add_parser("pretrain", help="Pretrain model using collected data")
    pretrain_top.add_argument("system", help="System name (e.g., waco)")
    pretrain_top.add_argument("--config", required=True, help="Path to configuration YAML file")
    pretrain_top.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    pretrain_top.add_argument("--test", action="store_true", help="Test model on test set after training")
    pretrain_top.set_defaults(func=cmd_train_pretrain)

    finetune_top = sub.add_parser("finetune", help="Finetune model using pretrained weights")
    finetune_top.add_argument("system", help="System name (e.g., waco)")
    finetune_top.add_argument("--config", required=True, help="Path to configuration YAML file")
    finetune_top.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    finetune_top.add_argument("--pretrained-model", help="Path to pretrained model weights")
    finetune_top.set_defaults(func=cmd_train_finetune)

    activetune_top = sub.add_parser("activetune", help="Active learning (legacy name of activelearn)")
    activetune_top.add_argument("system", help="System name (e.g., waco)")
    activetune_top.add_argument("--config", required=True, help="Path to configuration YAML file")
    activetune_top.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    activetune_top.add_argument("--test", action="store_true", help="Test model on test set after training")
    _add_run_flags(activetune_top)
    activetune_top.set_defaults(func=cmd_train_activelearn)

    activelearn_top = sub.add_parser("activelearn", help="Active learning - collect data and train on the fly")
    activelearn_top.add_argument("system", help="System name (e.g., waco)")
    activelearn_top.add_argument("--config", required=True, help="Path to configuration YAML file")
    activelearn_top.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    activelearn_top.add_argument("--test", action="store_true", help="Test model on test set after training")
    _add_run_flags(activelearn_top)
    activelearn_top.set_defaults(func=cmd_train_activelearn)

    evaluate_top = sub.add_parser("evaluate", help="Evaluate trained model performance")
    evaluate_top.add_argument("system", help="System name (e.g., waco)")
    evaluate_top.add_argument("--config", required=True, help="Path to configuration YAML file")
    evaluate_top.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    evaluate_top.add_argument("--model-path", help="Path to trained model weights")
    evaluate_top.set_defaults(func=cmd_train_evaluate)

    train_parser = sub.add_parser("train", help="Train cost model (pretrain/finetune/deeptuner/evaluate)")
    train_sub = train_parser.add_subparsers(dest="train_mode", help="Training mode", required=True)

    pretrain_cmd = train_sub.add_parser("pretrain", help="Pretrain model using collected data")
    pretrain_cmd.add_argument("system", help="System name (e.g., waco)")
    pretrain_cmd.add_argument("--config", required=True, help="Path to configuration YAML file")
    pretrain_cmd.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    pretrain_cmd.add_argument("--test", action="store_true", help="Test model on test set after training")
    pretrain_cmd.set_defaults(func=cmd_train_pretrain)

    finetune_cmd = train_sub.add_parser("finetune", help="Finetune model using pretrained weights")
    finetune_cmd.add_argument("system", help="System name (e.g., waco)")
    finetune_cmd.add_argument("--config", required=True, help="Path to configuration YAML file")
    finetune_cmd.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    finetune_cmd.add_argument("--pretrained-model", help="Path to pretrained model weights")
    finetune_cmd.set_defaults(func=cmd_train_finetune)

    activetune_cmd = train_sub.add_parser("activetune", help="Active learning (legacy name of activelearn)")
    activetune_cmd.add_argument("system", help="System name (e.g., waco)")
    activetune_cmd.add_argument("--config", required=True, help="Path to configuration YAML file")
    activetune_cmd.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    activetune_cmd.add_argument("--test", action="store_true", help="Test model on test set after training")
    _add_run_flags(activetune_cmd)
    activetune_cmd.set_defaults(func=cmd_train_activelearn)

    activelearn_cmd = train_sub.add_parser("activelearn", help="Active learning: collect data on the fly")
    activelearn_cmd.add_argument("system", help="System name (e.g., waco)")
    activelearn_cmd.add_argument("--config", required=True, help="Path to configuration YAML file")
    activelearn_cmd.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    activelearn_cmd.add_argument("--test", action="store_true", help="Test model on test set after training")
    _add_run_flags(activelearn_cmd)
    activelearn_cmd.set_defaults(func=cmd_train_activelearn)

    evaluate_cmd = train_sub.add_parser("evaluate", help="Evaluate trained model on test set using explored schedules from DB")
    evaluate_cmd.add_argument("system", help="System name (e.g., waco)")
    evaluate_cmd.add_argument("--config", required=True, help="Path to configuration YAML file")
    evaluate_cmd.add_argument("--program", default="spmm", help="Program name (e.g., spmm, spmv, sddmm)")
    evaluate_cmd.add_argument("--model-path", required=True, help="Path to model checkpoint (.pth)")
    evaluate_cmd.add_argument("--max-epoch", type=int, default=None,
                              help="Only use schedules explored up to this epoch (default: all)")
    evaluate_cmd.add_argument("--topk-execute", type=int, default=None,
                              help="Number of schedules to execute per matrix; best runtime wins. "
                                   "Default: read from <system>.testing.topk_execute in config, else 1.")
    evaluate_cmd.add_argument("--session-db", default=None,
                              help="Path to session.db from the training run (default: auto-detect from --model-path dir)")
    evaluate_cmd.set_defaults(func=cmd_train_evaluate)

    curves_cmd = sub.add_parser("curves", help="Score a finished run's checkpoints on the test list: its curves")
    curves_cmd.add_argument("system", help="System name (waco or sparsetir)")
    curves_cmd.add_argument("--run-dir", required=True, help="The finished run's directory (read only)")
    curves_cmd.add_argument("--save-dir", required=True,
                            help="Where the evaluate run's directory is made; never inside --run-dir")
    curves_cmd.add_argument("--config", default=None,
                            help="Configuration YAML (default: the run's resolved_config.yaml)")
    curves_cmd.add_argument("--program", default=None, help="Program name (default: the config's)")
    curves_cmd.add_argument("--out", default=None,
                            help="Where to write the curve table (default: curves.json in the evaluate run's directory)")
    curves_cmd.add_argument("--f6", action="store_true",
                            help="Also the rank metrics (s_k, Kendall's tau) on the system's fixed pool")
    curves_cmd.set_defaults(func=cmd_curves)

    se_cmd = sub.add_parser("search-eval", help="Score a finished run's checkpoints on a split with the "
                                                "config's matched search (testing.search)")
    se_cmd.add_argument("system", help="System name (waco or sparsetir)")
    se_cmd.add_argument("--run-dir", required=True, help="The finished run's directory (read only)")
    se_cmd.add_argument("--split", required=True, choices=["validation", "test"], help="Which list to score")
    se_cmd.add_argument("--save-dir", required=True,
                        help="Where the evaluate run writes its log and summary (outside the scored run)")
    se_cmd.add_argument("--config", default=None,
                        help="Config with the testing.search block (default: the run's resolved_config.yaml)")
    se_cmd.add_argument("--program", default=None, help="Program name (default: the config's)")
    se_cmd.add_argument("--checkpoint", action="append", default=None,
                        help="final, val_best, round_N or a path; repeat for several (default: final)")
    se_cmd.add_argument("--out", default=None,
                        help="Where to write the summary (default: matched.json in the evaluate run's directory)")
    se_cmd.add_argument("--external", action="append", default=None, metavar="NAME=DIR",
                        help="A ranked list per matrix (DIR/<matrix>.txt, one schedule per line) measured in the "
                             "same batches and compared; repeat for several (NAME-s<seed> groups seeds)")
    se_cmd.add_argument("--external-check", default="space", choices=["space", "grammar"],
                        help="Refuse an external string outside the space's rules (space) or only one the driver "
                             "cannot read (grammar)")
    se_cmd.add_argument("--slow", default=None, choices=["budget", "skip"],
                        help="Headline view of a pick past the budget: counted at the budget, or skipped "
                             "(default: testing.search.slow, else budget); both are reported")
    se_cmd.add_argument("--screen", default=None, choices=["none"],
                        help="Only none: every pick that parses goes to the driver (the shape screen is gone)")
    se_cmd.add_argument("--per-schedule-timeout-ms", type=int, default=None,
                        help="The pass's own per-schedule budget (default: the config's)")
    se_cmd.add_argument("--boot", type=int, default=10000, help="Bootstrap draws for the comparison")
    se_cmd.add_argument("--recorded", default=None, metavar="EVAL_DB[:EVAL_ID]",
                        help="Measure nothing: report a recorded matched pass from EVAL_DB's rows (EVAL_ID, or the "
                             "one of --checkpoint), and set the run's re-predicted picks against the recorded ones "
                             "(summary: recorded.json)"),
    se_cmd.add_argument("--lookup", default=None, metavar="EVAL_DB[:EVAL_ID]",
                        help="Time nothing (waco): run the pass with this machine's ranking and read each pick's "
                             "status, time and FixedCSR time from the checkpoint's own recorded matched pass in "
                             "EVAL_DB (read as an immutable file); a pick with no recorded row is a counted miss "
                             "(summary: lookup.json)")
    se_cmd.add_argument("--service-root", default=None,
                        help="With system.executor service: the queue root the pass measures through (default: "
                             "the config's)")
    se_cmd.add_argument("--service-host", default=None,
                        help="With system.executor service: the timing host's queue name (default: the config's)")
    se_cmd.add_argument("--service-run", default=None,
                        help="With system.executor service: the pass's own run on the queue (default: the "
                             "config's run name + -search-<split>-<time>; never the scored run's own)")
    se_cmd.set_defaults(func=cmd_search_eval)

    rt_cmd = sub.add_parser("retrain", help="Retrain a cost model on a finished run's labels (nothing measured)")
    rt_cmd.add_argument("system", help="System name (waco or sparsetir)")
    rt_cmd.add_argument("--run-dir", required=True, help="The finished run's directory (read only)")
    rt_cmd.add_argument("--save-dir", required=True, help="Where the retrain run's directory is made")
    rt_cmd.add_argument("--epochs", required=True, type=int, help="Epochs over every label")
    rt_cmd.add_argument("--config", default=None, help="Config (default: the run's resolved_config.yaml)")
    rt_cmd.add_argument("--init", default="scratch",
                        help="scratch, or the run's final, val_best, round_N, or a checkpoint path")
    rt_cmd.add_argument("--select", default="top1", choices=["top1", "top5", "top10", "loss"],
                        help="Validation signal that chooses best_model_retrain.pth (default top1)")
    rt_cmd.add_argument("--lr", type=float, default=None, help="Learning rate (default: the config's)")
    rt_cmd.add_argument("--margin", type=float, default=None, help="Ranking-loss margin (default: the config's)")
    rt_cmd.add_argument("--batch-size", type=int, default=None, help="Schedules per batch (default: the config's)")
    rt_cmd.add_argument("--weighted-loss", default=None, choices=["none", "confidence", "runtime_ratio"],
                        help="Per-pair weighting (default: the config's)")
    rt_cmd.add_argument("--weighted-loss-scale", type=float, default=None, help="Weighting blend 0..1")
    rt_cmd.add_argument("--seed", type=int, default=None, help="Seed (default: the config's)")
    rt_cmd.set_defaults(func=cmd_retrain)
    acq = sub.add_parser("acquisition", help="AF and EF of finished runs against a uniform arm and random sampling")
    acq.add_argument("system", help="System name (waco or sparsetir)")
    acq.add_argument("--arm", action="append", required=True, metavar="NAME=RUN_DIR",
                     help="A finished run to compare (repeat); its directory is only read")
    acq.add_argument("--uniform", required=True, help="The arm that sampled uniformly (selector random)")
    acq.add_argument("--out", required=True, help="Where to write the table (JSON); never inside a run")
    acq.add_argument("--top-k", type=int, default=10, help="k of H_k where the space is fully timed (default 10)")
    acq.add_argument("--targets-h", default="0.25,0.5,0.75", help="H_k targets for AF (default 0.25,0.5,0.75)")
    acq.add_argument("--targets-q", default="0.8,0.9,0.95", help="Q targets for AF (default 0.8,0.9,0.95)")
    acq.set_defaults(func=cmd_acquisition)
    f6p = sub.add_parser("f6-pool", help="Draw the rank metrics' pool per test input, or measure a drawn pool")
    f6p_sub = f6p.add_subparsers(dest="action", required=True)
    for name, help_ in (("draw", "Draw a seeded uniform sample of n valid configurations per test input"),
                        ("measure", "Time a drawn pool into a DB of its own (continues an unfinished one)")):
        a = f6p_sub.add_parser(name, help=help_)
        a.add_argument("system", help="System name (waco)")
        a.add_argument("--config", required=True, help="Configuration YAML (the test list and the space file)")
        a.add_argument("--program", default=None, help="Program name (default: the config's)")
        a.add_argument("--save-dir", required=True, help="Where this command's evaluate run directory is made")
        if name == "draw":
            a.add_argument("--n", type=int, required=True, help="Configurations per test input")
            a.add_argument("--seed", type=int, required=True, help="The pool's seed")
            a.add_argument("--out", required=True, help="The pool document to write (JSON)")
        else:
            a.add_argument("--pools", required=True, help="The drawn pool document")
            a.add_argument("--db", required=True, help="The pool's own measurement DB")
        a.set_defaults(func=cmd_f6_pool)
    sf = sub.add_parser("schedule-files", help="Time each training matrix's schedule file, or export it as labels")
    sf_sub = sf.add_subparsers(dest="action", required=True)
    for name, help_ in (("measure", "Time every line of each training and validation matrix's schedule file into "
                                    "a DB of its own (continues an unfinished measurement)"),
                        ("export", "Write a finished measurement as a label table (labels.csv, lists, import.json)")):
        a = sf_sub.add_parser(name, help=help_)
        a.add_argument("system", help="System name (waco)")
        a.add_argument("--config", required=True, help="Configuration YAML (training_data's lists, the dataset)")
        a.add_argument("--program", default=None, help="Program name (default: the config's)")
        a.add_argument("--db", required=True, help="The measurement's own DB")
        if name == "measure":
            a.add_argument("--schedules", required=True, help="Directory of <matrix>.txt schedule files")
            a.add_argument("--save-dir", required=True, help="Where this command's run directory is made")
        else:
            a.add_argument("--out", required=True, help="The table directory to write (must not exist)")
        a.set_defaults(func=cmd_schedule_files)
    pk = sub.add_parser("topk", help="Generate top-k schedules for specified system")
    pk.add_argument("--config", required=True)
    pk.add_argument("system", help="System name (e.g., waco)")
    pk.add_argument("--input", "--matrix", dest="input", required=False, help="Input filename or absolute path")
    pk.set_defaults(func=cmd_topk)

    po = sub.add_parser("autotune-topk", help="Evaluate top-k schedules via executor")
    po.add_argument("--config", required=True)
    po.add_argument("system", help="System name (e.g., waco)")
    po.add_argument("--input", "--matrix", dest="input", required=True, help="Input filename or absolute path")
    po.add_argument("--out_csv", required=True)
    po.set_defaults(func=cmd_autotune_topk)

    pd = sub.add_parser("list-matrices", help="List .csr matrices from dataset.path")
    pd.add_argument("--config", required=True)
    pd.set_defaults(func=cmd_list_matrices)

    pevalds = sub.add_parser("eval-waco-dataset", help="Run eval-waco over all matrices")
    pevalds.add_argument("--config", required=True)
    pevalds.add_argument("--out_csv", required=True)
    pevalds.set_defaults(func=cmd_eval_waco_dataset)

    pevaldf = sub.add_parser("eval-dataset", help="Evaluate multiple matrices from a text file")
    pevaldf.add_argument("system", help="System name (e.g., waco)")
    pevaldf.add_argument("--config", required=True, help="Path to configuration YAML file")
    pevaldf.add_argument("--input-list", "--matrix-list", dest="matrix_list", required=True, help="Path to text file containing input names (one per line)")
    pevaldf.add_argument("--program", help="Program name (e.g., spmm, spmv, sddmm for WACO). Default: spmm for WACO")
    pevaldf.add_argument("--use-schedules", action="store_true", dest="use_schedules", help="Use schedules from txt files in schedules directory (program-specific). If not set, sample from search space")
    pevaldf.add_argument("--samples", type=int, default=10, help="Number of samples when not using schedule files (default: 10)")
    pevaldf.add_argument("--out_csv", required=True, help="Output CSV file path")
    pevaldf.set_defaults(func=cmd_eval_dataset_from_file)

    pls = sub.add_parser("list-systems", help="List all registered systems")
    pls.set_defaults(func=cmd_list_systems)

    pa = sub.add_parser("autotune", help="Autotune schedules for a specified system using various strategies")
    pa.add_argument("system", help="System name (e.g., waco)")
    pa.add_argument("--config", required=True, help="Path to configuration YAML file")
    pa.add_argument("--input", "--matrix", dest="input", required=True, help="Input name or path (e.g., cavity24 or /path/to/matrix.csr)")
    pa.add_argument("--program", help="Program name (e.g., spmm, spmv, sddmm for WACO). Default: spmm for WACO")
    pa.add_argument("--strategy", choices=['opentuner', 'random', 'beam', 'montecarlo'], default='opentuner',
                    help="Autotuning strategy to use (default: opentuner)")
    pa.add_argument("--strategy-args", type=str, default=None,
                    help="JSON string of strategy-specific arguments (e.g., '{\"stop-after\": 300, \"num_samples\": 100}')")
    pa.add_argument("--timeout", type=int, default=None,
                    help="Timeout in seconds for each evaluation (default: from config)")
    pa.add_argument("--stop-after", type=int, default=None,
                    help="Stop autotuning after N seconds (for OpenTuner strategy, default: 300)")
    pa.add_argument("--parallelism", type=int, default=None,
                    help="Number of parallel evaluations (for OpenTuner strategy, default: 1)")
    pa.add_argument("--output", type=str, default=None,
                    help="Output path for best schedule configuration (optional)")
    pa.set_defaults(func=cmd_autotune_generic)

    pl = sub.add_parser("loop", help="Run the generic tuning loop using ProgramSpace / InputFeeder / ScheduleGenerator")
    pl.add_argument("system", help="System name (e.g., waco)")
    pl.add_argument("--config", required=True, help="Path to configuration YAML file")
    pl.add_argument("--program", type=str, default=None, help="Program variant (e.g., spmm)")
    pl.add_argument("--iterations", type=int, default=100,
                    help="Number of (program, input, schedule) iterations (default: 100)")
    pl.add_argument("--schedules-per-input", type=int, default=1, dest="schedules_per_input",
                    help="Schedules evaluated per (program, input) pair per iteration (default: 1)")
    pl.add_argument("--out-csv", type=str, default=None, dest="out_csv",
                    help="Optional CSV path to log evaluation results")
    pl.set_defaults(func=cmd_loop)

    pdb = sub.add_parser("database", aliases=["db"], help="View and query execution results database")
    pdb.add_argument("--system", help="Filter by system name (e.g., 'waco')")
    pdb.add_argument("--program", help="Filter by program name (e.g., 'spmm')")
    pdb.add_argument("--input", help="Filter by input name (e.g., 'cavity24')")
    pdb.add_argument("--success-only", action="store_true", help="Only show successful executions")
    pdb.add_argument("--limit", type=int, help="Limit number of records to show")
    pdb.add_argument("--stats", action="store_true", help="Show database statistics")
    pdb.add_argument("--export", help="Export data to CSV file")
    pdb.set_defaults(func=cmd_database)

    phd = sub.add_parser("headers", help="Write a list's matrix headers (rows, cols, nnz) for training_data.headers")
    phd.add_argument("--dataset", required=True, help="Directory of the .csr matrices")
    phd.add_argument("--list", required=True, help="One matrix name per line (e.g. a train.txt)")
    phd.add_argument("--out", required=True)
    phd.set_defaults(func=cmd_headers)

    ple = sub.add_parser("lookup-eval", help="SparseTIR: score a finished run's checkpoints on a split from the "
                                             "recorded sweep (modelled times), exact ranking, optionally HNSW")
    ple.add_argument("system", choices=["sparsetir"])
    ple.add_argument("--config", required=True)
    ple.add_argument("--run-dir", required=True)
    ple.add_argument("--split", choices=["validation", "test"], default="test")
    ple.add_argument("--out", required=True)
    ple.add_argument("--reason", default="", help="Why this look is taken (the looks log)")
    ple.add_argument("--which", default="final,val_best", help="Checkpoint kinds: final, val_best, rounds")
    ple.add_argument("--only", default="", help="Just these checkpoint labels, comma-separated")
    ple.add_argument("--also-path", action="append", default=[], help="label=path of another checkpoint")
    ple.add_argument("--seed", type=int, default=0)
    ple.add_argument("--hnsw", action="store_true", help="Also score HNSW candidates and their recall@10")
    ple.add_argument("--hnsw-M", type=int, default=32)
    ple.add_argument("--hnsw-efc", type=int, default=200)
    ple.add_argument("--hnsw-ef", type=int, default=200)
    ple.add_argument("--hnsw-candidates", type=int, default=30)
    ple.set_defaults(func=cmd_lookup_eval)

    plv = sub.add_parser("live-eval", help="SparseTIR: build and time a finished run's picks on this GPU "
                                           "(needs SPARSETIR_PYTHON)")
    plv.add_argument("system", choices=["sparsetir"])
    plv.add_argument("--config", required=True)
    plv.add_argument("--run-dir", required=True)
    plv.add_argument("--split", choices=["validation", "test"], default="test")
    plv.add_argument("--out", required=True)
    plv.add_argument("--reason", default="", help="Why this look is taken (the looks log)")
    plv.add_argument("--which", default="final,val_best", help="Checkpoint kinds: final, val_best, rounds")
    plv.add_argument("--only", default="", help="Just these checkpoint labels, comma-separated")
    plv.add_argument("--seed", type=int, default=0)
    plv.add_argument("--hnsw", action="store_true", help="Also time HNSW candidates (the headline with them)")
    plv.add_argument("--hnsw-M", type=int, default=32)
    plv.add_argument("--hnsw-efc", type=int, default=200)
    plv.add_argument("--hnsw-ef", type=int, default=200)
    plv.add_argument("--hnsw-candidates", type=int, default=30)
    plv.set_defaults(func=cmd_live_eval)

    psw = sub.add_parser("sweep", help="SparseTIR: time every configuration on a list of matrices on this GPU "
                                       "and write lookup tables (needs SPARSETIR_PYTHON)")
    psw.add_argument("system", choices=["sparsetir"])
    psw.add_argument("--config", required=True)
    psw.add_argument("--matrices", action="append", required=True, help="A matrix list; repeatable")
    psw.add_argument("--out", required=True, help="Directory for the tables; the sweep resumes there")
    psw.set_defaults(func=cmd_sweep)

    prc = sub.add_parser("records", help="A finished run's record: rounds, hours, labels and shares, from its "
                                         "directory alone")
    prc.add_argument("run_dir")
    prc.add_argument("--reference-labels", type=float, default=None, help="Labels of the reference collection")
    prc.add_argument("--reference-hours", type=float, default=None,
                     help="Hours of the reference collection and training")
    prc.add_argument("--count", choices=("all", "train", "programs"), default="all",
                     help="What the share counts: all labels (training and validation; WACO's), train labels "
                          "(SparseTIR's) or the distinct programs trained on (Halide's)")
    prc.add_argument("--json", default=None, help="Also write the record here")
    prc.set_defaults(func=cmd_records)

    pae = sub.add_parser("app-eval", help="Halide: benchmark cost-model weights on the 15 apps with halide-data's "
                                          "scripts, or print the recorded tables")
    pae.add_argument("system", choices=["halide"])
    pae.add_argument("--weights", help="TorchScript cost-model weights to benchmark")
    pae.add_argument("--name", help="The pass's name, letters and digits (with --weights)")
    pae.add_argument("--strategy", choices=["halideAdams2019", "manual"],
                     help="A fixed pass: Halide's shipped weights, or the apps' hand-written schedules")
    pae.add_argument("--trials", type=int, help="Schedules searched and timed per app (manual: 1)")
    pae.add_argument("--db", help="Database for the eval records")
    pae.add_argument("--out", help="New directory for the pass's logs")
    pae.add_argument("--recorded", metavar="DB", help="Print the tables of the passes recorded in DB")
    pae.add_argument("--reference", help="The pass speedups are over: an eval id, a mode or a pass name")
    pae.set_defaults(func=cmd_app_eval)

    psc = sub.add_parser("score", help="Recompute evaluation passes from the eval tables and check what each run stored")
    psc.add_argument("--db", required=True, help="Path to the execution database")
    psc.add_argument("--eval-id", action="append", dest="eval_id",
                     help="An eval to score (repeatable); default: every eval in the database")
    psc.add_argument("--seed", type=int, default=0, help="Bootstrap seed for the intervals (default: 0)")
    psc.add_argument("--n-boot", type=int, default=2000, dest="n_boot", help="Bootstrap resamples (default: 2000)")
    psc.add_argument("--json", help="Write every eval's scores and differences to this file")
    psc.set_defaults(func=cmd_score)

    _add_look_options(p)
    return p


def _add_look_options(parser: argparse.ArgumentParser, seen: Optional[set] = None) -> None:
    """--reason and --open-sealed on every subcommand (the looks log; the sealed guard)."""
    seen = set() if seen is None else seen
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for sp in action.choices.values():
            if id(sp) in seen:
                continue
            seen.add(id(sp))
            if not any("--reason" in a.option_strings for a in sp._actions):
                sp.add_argument("--reason", help="Why this command looks at validation, test or sealed data "
                                                 "(the looks log; default: DEEPTUNER_LOOK_REASON, else the experiment)")
                sp.add_argument("--open-sealed", dest="open_sealed", metavar="FROZEN",
                                help="Open the sealed set for this command: FROZEN lists the frozen config hashes, "
                                     "and this command's config must be among them")
            _add_look_options(sp, seen)


_LEGACY_EVALS = {"cmd_eval_generic", "cmd_eval_waco", "cmd_eval_waco_sampled", "cmd_topk", "cmd_autotune_topk",
                 "cmd_eval_waco_dataset", "cmd_eval_dataset_from_file", "cmd_autotune_generic", "cmd_loop"}


def _is_legacy_eval(args: Any) -> bool:
    """`eval tpugraphs` logs its own looks, per split."""
    return args.func.__name__ in _LEGACY_EVALS and getattr(args, "system", None) != "tpugraphs"


def _config_hashes(args: Any) -> list:
    """The configs an opening of the sealed set must find frozen: --config, and a scored run's own."""
    from deeptuner.evaluation import looks
    shas = []
    if getattr(args, "config", None) and os.path.isfile(args.config):
        shas.append(looks.file_sha256(args.config))
    run_dir = getattr(args, "run_dir", None)
    if run_dir and os.path.isfile(os.path.join(run_dir, "run_info.json")):
        with open(os.path.join(run_dir, "run_info.json")) as f:
            shas.append(json.load(f).get("config_file_sha256"))
    return shas


def main() -> int:
    from deeptuner.evaluation import looks
    from deeptuner.utils.config import ConfigError
    from deeptuner.utils.interrupts import REFUSED_EXIT, RunRefused
    p = build_parser()
    args = p.parse_args()
    if not hasattr(args, "func"):
        p.print_help()
        return 2
    looks.reset()
    looks.set_reason(getattr(args, "reason", None))
    try:
        if getattr(args, "open_sealed", None):
            looks.open_sealed(args.open_sealed, _config_hashes(args))
        if _is_legacy_eval(args):
            looks.require_writable()
    except ConfigError as e:
        print(f"refused: {e}")
        return 2
    rc: Optional[int] = None
    try:
        rc = int(args.func(args))
    except (looks.SealedInputError, RunRefused) as e:
        print(f"refused: {e}")
        rc = REFUSED_EXIT
    finally:
        if _is_legacy_eval(args):
            looks.append("command", "unknown", command=args.func.__name__, exit=rc,
                         config_sha256=looks.command_config_sha256())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
