#!/usr/bin/env python3
"""Compare serial voxstrata builds on one Linux CPU, keeping logs and both result formats.

Example: python3 scripts/bench/performance.py --baseline /data/base/voxstrata \
    --optimized /data/new/voxstrata --out /data/bench/run01 --cpu 8 --gpu \
    --compare /data/new/examples/compare_results
"""

import argparse
import csv
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "testdata/studies/lobules"
PDE_REFINEMENTS = {"pde_r2": 2, "pde_r3": 3}
FIXTURE_CASES = {
    "pde_3d": "lobules3d/small.study.json",
    "prism": "lobules3d/prism_spt.study.json",
    "vessels": "vessels/vessels_10.study.json",
    "vessel_cells": "vessels/vessels_10_ged.study.json",
}
PDE_CASES = frozenset(PDE_REFINEMENTS) | {"pde_3d", "vessels"}
CASES = (*PDE_REFINEMENTS, "quick", "ring", "stiff", "large", *FIXTURE_CASES)
EVENTS = {"TSStep", "KSPSolve", "PCSetUp", "MatMult", "MatLUFactorNum", "SNESSolve"}
DEFAULT_TIMEOUT = 300


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def study(name, runs):
    if name in FIXTURE_CASES:
        path = FIXTURES.parent / FIXTURE_CASES[name]
        data = json.loads(path.read_text())
        data["scene"] = str((path.parent / data["scene"]).resolve())
        if "cells" in data:
            data["cells"]["model"] = str(
                (path.parent / data["cells"]["model"]).resolve()
            )
        if name == "vessel_cells":
            data["time"]["end"] = 120
            data["time"]["outputs"] = [t for t in data["time"]["outputs"] if t <= 120]
        return data
    data = json.loads((FIXTURES / "spt_quick.study.json").read_text())
    scene = "ring1.scene.json" if name == "ring" else "scene.json"
    scene_path = FIXTURES / scene
    if name == "large":
        generated = json.loads(scene_path.read_text())
        generated["mesh"]["rings"] = 3
        scene_path = runs / "large.scene.json"
        save(scene_path, generated)
        data["mesh"]["refinements"] = 1
    data["scene"] = str(scene_path.resolve())
    data["cells"]["model"] = str((FIXTURES / data["cells"]["model"]).resolve())
    end = (
        120
        if name in PDE_REFINEMENTS
        else {"quick": 3600, "ring": 1200, "stiff": 1200, "large": 600, "warmup": 120}[
            name
        ]
    )
    data["time"].update(
        end=end, outputs=[0, end // 2, end] if name != "warmup" else [0, end]
    )
    if name in PDE_REFINEMENTS:
        del data["cells"]
        data["mesh"]["refinements"] = PDE_REFINEMENTS[name]
    if name == "stiff":
        data["cells"]["parameters"].append({"id": "f_metabolism", "value": 10})
    return data


def event_counts(log):
    counts = {}
    for line in log.splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] in EVENTS and words[1].isdigit():
            name = words[0]
            counts[name] = counts.get(name, 0) + int(words[1])
    return counts


def nvidia_rows(query):
    try:
        result = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def sample_gpu(group, stopped, peaks):
    while not stopped.is_set():
        totals = {}
        for row in nvidia_rows("--query-compute-apps=pid,used_gpu_memory,gpu_uuid"):
            if len(row) != 3:
                continue
            pid, memory, device = row
            try:
                if os.getpgid(int(pid)) != group:
                    continue
                totals[device] = totals.get(device, 0) + int(memory)
            except (OSError, ValueError):
                continue
        if totals:
            peaks["total_mib"] = max(peaks["total_mib"] or 0, sum(totals.values()))
            for device, memory in totals.items():
                peaks["devices_mib"][device] = max(
                    peaks["devices_mib"].get(device, 0), memory
                )
        stopped.wait(0.5)


def execute(command, env, log, cpu, timeout, monitor_gpu=False):
    start = time.monotonic()
    # A separate process group includes /usr/bin/time and any MPI or compiler children.
    with log.open("w") as stream:
        process = subprocess.Popen(
            ["taskset", "--cpu-list", str(cpu), *map(str, command)],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        peaks = {"total_mib": None, "devices_mib": {}}
        stopped = threading.Event()
        monitor = None
        if monitor_gpu:
            monitor = threading.Thread(
                target=sample_gpu, args=(process.pid, stopped, peaks), daemon=True
            )
            monitor.start()
        try:
            status = process.wait(timeout=timeout)
            elapsed = time.monotonic() - start
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        finally:
            stopped.set()
            if monitor:
                monitor.join()
        if status:
            raise RuntimeError(f"exit {status}, see {log}")
        return elapsed, peaks


def run(binary, petsc, study_path, directory, env, cpu, timeout, monitor_gpu):
    directory.mkdir()
    resources = directory / "resources.txt"
    log_view = directory / "log_view.txt"
    cmd = [
        "/usr/bin/time",
        "-f",
        "%e %M",
        "-o",
        resources,
        binary,
        "run",
        study_path,
        "--out",
        directory,
        "--",
        "-log_view",
        f":{log_view}",
        *petsc,
    ]
    load = os.getloadavg()
    try:
        elapsed, gpu = execute(
            cmd, env, directory / "run.log", cpu, timeout, monitor_gpu
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"exceeded {timeout}s, see {directory / 'run.log'}") from exc
    wall, rss = resources.read_text().split()
    summary = json.loads((directory / "summary.json").read_text())
    cells = summary.get("cells", {})
    record = {
        "command": list(map(str, cmd)),
        "wall_s": float(wall),
        "peak_rss_kib": int(rss),
        "peak_gpu_memory_mib": gpu["total_mib"],
        "peak_gpu_memory_by_uuid_mib": gpu["devices_mib"],
        "launcher_wall_s": elapsed,
        "phases_s": summary["phases"],
        "load_before": load,
        "load_after": os.getloadavg(),
        "events": event_counts(log_view.read_text()),
        "cells": {
            key: cells[key]
            for key in (
                "count",
                "steps",
                "rejected",
                "passes",
                "split_steps",
                "halvings",
                "unconverged",
                "guarded",
            )
            if key in cells
        },
    }
    save(directory / "metrics.json", record)
    print(f"{directory.name}: {wall}s, {rss} KiB", flush=True)
    return record


def medians(records):
    gpu = [
        r["peak_gpu_memory_mib"]
        for r in records
        if r["peak_gpu_memory_mib"] is not None
    ]
    return {
        "repetitions": len(records),
        "wall_s": statistics.median(r["wall_s"] for r in records),
        "wall_samples_s": [r["wall_s"] for r in records],
        "peak_rss_kib": statistics.median(r["peak_rss_kib"] for r in records),
        "peak_gpu_memory_mib": statistics.median(gpu) if gpu else None,
        "runs_with_gpu_samples": len(gpu),
        "phases_s": {
            p: statistics.median(r["phases_s"][p] for r in records)
            for p in records[0]["phases_s"]
        },
    }


def executable(path):
    resolved = Path(path).resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise argparse.ArgumentTypeError(f"expected executable: {resolved}")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=executable)
    parser.add_argument("--optimized", required=True, type=executable)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare", type=executable, help="compare_results executable")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="seconds allowed per run or comparison (default 300)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="include optimized GPU cells on coupled cases",
    )
    parser.add_argument(
        "--gpu-petsc",
        type=executable,
        metavar="BINARY",
        help="include CUDA PETSc algebra; with --gpu also include CUDA cells and algebra",
    )
    parser.add_argument(
        "--mpi-tmp",
        type=Path,
        help="short Open MPI socket directory (OMPI_MCA_orte_tmpdir_base); defaults to inherited setting",
    )
    parser.add_argument(
        "--cases",
        default="pde_r2,quick,ring",
        help="comma-separated: " + ",".join(CASES),
    )
    parser.add_argument(
        "--variants",
        help="comma-separated subset of enabled variants, including baseline",
    )
    args = parser.parse_args()
    cases = [v.strip() for v in args.cases.split(",")]
    if args.timeout < 1:
        parser.error("timeout must be positive")
    if args.repeats < 1 or args.cpu not in os.sched_getaffinity(0):
        parser.error(
            "repeats must be positive and cpu must belong to this process's affinity mask"
        )
    if set(cases) - set(CASES) or len(set(cases)) != len(cases):
        parser.error("unknown or duplicate case")
    if not shutil.which("taskset") or not Path("/usr/bin/time").is_file():
        parser.error("taskset and GNU /usr/bin/time are required")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Reserve the run tree before generating inputs or touching any previous output.
    runs = root / "runs"
    runs.mkdir()
    variants = {"baseline": (args.baseline, []), "optimized": (args.optimized, [])}
    mpi_tmp = os.getenv("OMPI_MCA_orte_tmpdir_base")
    if args.mpi_tmp:
        mpi_path = args.mpi_tmp.resolve()
        mpi_path.mkdir(parents=True, exist_ok=True)
        mpi_tmp = str(mpi_path)
    gpu_cells = ["-cells_ceed", "/gpu/cuda/gen"]
    coupled_gpu = args.gpu and any(c not in PDE_CASES for c in cases)
    if coupled_gpu:
        variants["gpu_cells"] = (args.optimized, gpu_cells)
    if args.gpu_petsc:
        algebra = [
            "-use_gpu_aware_mpi",
            "0",
            "-mat_type",
            "aijcusparse",
            "-dm_vec_type",
            "cuda",
            "-dm_mat_type",
            "aijcusparse",
        ]
        variants["gpu_algebra"] = (args.gpu_petsc, algebra)
        if coupled_gpu:
            variants["gpu_combined"] = (args.gpu_petsc, algebra + gpu_cells)
    if args.variants:
        selected = args.variants.split(",")
        if (
            "baseline" not in selected
            or set(selected) - variants.keys()
            or len(set(selected)) != len(selected)
        ):
            parser.error("variants must be unique enabled names and include baseline")
        variants = {name: variants[name] for name in selected}
    devices = (
        nvidia_rows("--query-gpu=uuid,name,memory.total")
        if shutil.which("nvidia-smi")
        else []
    )
    save(
        runs / "config.json",
        {
            "host": platform.node(),
            "kernel": platform.release(),
            "cpu": args.cpu,
            "cases": cases,
            "repeats": args.repeats,
            "timeout_s": args.timeout,
            "argv": sys.argv,
            "gpu_visible": os.getenv("CUDA_VISIBLE_DEVICES"),
            "mpi_tmp": mpi_tmp,
            "LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH"),
            "gpu_devices": [
                {"uuid": uuid, "name": name, "total_mib": total}
                for uuid, name, total in devices
            ],
            "variants": {
                v: [str(binary), opts] for v, (binary, opts) in variants.items()
            },
        },
    )
    for name in [*cases, "warmup"]:
        save(runs / f"{name}.study.json", study(name, runs))
    environments = {}
    for variant, (binary, options) in variants.items():
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            RAYON_NUM_THREADS="1",
            LC_ALL="C",
        )
        for variable in ("SBMLSIM_C_CACHE", "CUDA_CACHE_PATH", "TMPDIR"):
            path = runs / variant / variable.lower()
            path.mkdir(parents=True)
            env[variable] = str(path)
        if mpi_tmp:
            env["OMPI_MCA_orte_tmpdir_base"] = mpi_tmp
        environments[variant] = env
        run(
            binary,
            options,
            runs / "warmup.study.json",
            runs / f"cold-warmup-{variant}",
            env,
            args.cpu,
            args.timeout,
            bool(devices),
        )
    for case in cases:
        records = {
            v: []
            for v in variants
            if v not in {"gpu_cells", "gpu_combined"} or case not in PDE_CASES
        }
        for rep in range(1, args.repeats + 1):
            # Rotate measured order to distribute load and thermal drift between variants.
            names = list(records)
            shift = (rep - 1) % len(names)
            for variant in names[shift:] + names[:shift]:
                binary, opts = variants[variant]
                dest = runs / f"{case}-{variant}-{rep}"
                records[variant].append(
                    run(
                        binary,
                        opts,
                        runs / f"{case}.study.json",
                        dest,
                        environments[variant],
                        args.cpu,
                        args.timeout,
                        bool(devices),
                    )
                )
            if args.compare:
                ref = runs / f"{case}-baseline-{rep}/result.zarr"
                for variant in names:
                    if variant == "baseline":
                        continue
                    dest = runs / f"{case}-{variant}-{rep}"
                    comparison = [args.compare, ref, dest / "result.zarr"]
                    execute(
                        comparison,
                        environments[variant],
                        dest / "comparison.json",
                        args.cpu,
                        args.timeout,
                    )
        result = {v: medians(group) for v, group in records.items()}
        for variant, metrics in result.items():
            metrics["speedup_vs_baseline"] = (
                result["baseline"]["wall_s"] / metrics["wall_s"]
            )
            metrics["paired_speedups"] = [
                base["wall_s"] / run["wall_s"]
                for base, run in zip(records["baseline"], records[variant])
            ]
        save(runs / f"{case}-medians.json", result)
        print(f"{case} medians: {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
