"""Tests of the studies and the study derivation of scripts/slurm.

Run: uvx pytest -q scripts/tests/test_slurm.py
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SLURM = REPO / "scripts" / "slurm"
SHIPPED_BILE = (
    REPO / "testdata" / "studies" / "voxels" / "vessels_10_ged_trees_bile.study.json"
)


def resolved(study_path: Path) -> dict:
    """The study at `study_path` with its scene and cell model as resolved absolute paths."""
    study = json.loads(study_path.read_text(encoding="utf-8"))
    study["scene"] = str((study_path.parent / study["scene"]).resolve())
    study["cells"]["model"] = str(
        (study_path.parent / study["cells"]["model"]).resolve()
    )
    return study


def test_the_100_um_bile_study_is_the_shipped_one_but_for_its_images():
    shipped = resolved(SHIPPED_BILE)
    derived = resolved(SLURM / "bile_100um.study.json")
    shipped["voxel"].pop("images")
    images = derived["voxel"].pop("images")
    assert derived == shipped
    outputs = shipped["time"]["outputs"]
    # Every output time holds the four images at level 2 or finer; level 0 at the ends only.
    assert images[0] == {"images": ["ged", "ged_bile", "cells.ged", "mri"], "level": 2}
    assert images[1]["level"] == 1 and set(images[1]["times"]) <= set(outputs)
    assert images[2] == {"times": [outputs[0], outputs[-1]]}


def test_the_bile_list_runs_sets_10_100_1000_and_10000_at_100_um():
    lines = [
        line.split()
        for line in (SLURM / "bile.list").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert [run[1] for run in lines] == [
        "bile/10-100um",
        "bile/100-100um",
        "bile/1000-100um",
        "bile/10000-100um",
    ]
    for run in lines:
        assert (SLURM / run[0]).is_file()
        assert run[2:4] == ["single", "100"]
    assert [run[4:] for run in lines] == [
        [],
        ["Rectangle_quad_100"],
        ["Rectangle_quad_1000"],
        ["Rectangle_quad_10000"],
    ]


def test_derive_study_points_the_scene_at_the_vessel_set_given(tmp_path):
    vessels = tmp_path / "Rectangle_quad_1000"
    vessels.mkdir()
    out = subprocess.run(
        [
            sys.executable,
            str(SLURM / "derive_study.py"),
            str(SLURM / "bile_100um.study.json"),
            str(tmp_path / "input"),
            "--voxel-um",
            "100",
            "--vessels",
            str(vessels),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    study = json.loads(Path(out).read_text(encoding="utf-8"))
    scene = json.loads((Path(out).parent / study["scene"]).read_text(encoding="utf-8"))
    assert scene["mesh"]["path"] == str(vessels)
    assert scene["mesh"]["voxel_um"] == 100.0
    assert Path(study["cells"]["model"]).is_file()


LIB = SLURM / "lib.sh"


def bash(script: str, **env: str) -> subprocess.CompletedProcess:
    """`script` run by bash with lib.sh sourced and `env` set."""
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; . "{LIB}"; {script}'],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", **env},
    )


def test_vessels_dir_places_a_relative_set_under_vessels_dir_and_keeps_an_absolute_one():
    run = bash("vessels_dir Rectangle_quad_100; vessels_dir /abs/set", VESSELS_DIR="/v")
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["/v/Rectangle_quad_100", "/abs/set"]


def test_check_run_takes_an_existing_vessel_set_or_none(tmp_path):
    study = tmp_path / "s.study.json"
    study.write_text("{}")
    (tmp_path / "vessels" / "Rectangle_quad_100").mkdir(parents=True)
    for vessels in ["", "-", "Rectangle_quad_100", str(tmp_path / "vessels")]:
        run = bash(
            f'check_run "{study}" single 100 "{vessels}"',
            VESSELS_DIR=str(tmp_path / "vessels"),
        )
        assert run.returncode == 0, (vessels, run.stderr)


def test_check_run_refuses_a_vessel_set_that_is_no_directory_naming_its_path(tmp_path):
    study = tmp_path / "s.study.json"
    study.write_text("{}")
    (tmp_path / "vessels").mkdir()
    (tmp_path / "vessels" / "a_file").write_text("")
    for vessels in ["Rectangle_quad_1000", "a_file"]:
        run = bash(
            f'check_run "{study}" single 100 "{vessels}"',
            VESSELS_DIR=str(tmp_path / "vessels"),
        )
        assert run.returncode == 2
        assert f"no vessel set {tmp_path}/vessels/{vessels}" in run.stderr


def submit(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess, Path]:
    """scripts/slurm/submit.sh with `args` on a site of `tmp_path` and an `sbatch` there which
    records its arguments in `tmp_path/sbatch.args` and prints a job ID."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls = tmp_path / "sbatch.args"
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(f'#!/bin/bash\necho "$@" >> "{calls}"\necho 42\n')
    sbatch.chmod(0o755)
    site = tmp_path / "site.env"
    site.write_text(
        "\n".join(
            [
                f'VOXSTRATA_PREFIX="{tmp_path}"',
                f'RUNS_DIR="{tmp_path}/runs"',
                f'LOG_DIR="{tmp_path}/logs"',
                f'VESSELS_DIR="{tmp_path}/vessels"',
                'MODULES=""',
                "GPU=a100",
                "GPU_a100_PARTITION=gpu",
                "GPU_a100_GRES=gpu:a100:1",
                "RUN_CPUS=16",
                "RUN_MEM=24G",
                "RUN_TIME=00:20:00",
                "ARRAY_PARALLEL=2",
                "",
            ]
        )
    )
    run = subprocess.run(
        ["bash", str(SLURM / "submit.sh"), *args],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "VOXSTRATA_SITE": str(site)},
    )
    return run, calls


def test_submit_passes_a_run_s_vessel_set_and_refuses_a_sixth_argument(tmp_path):
    study = tmp_path / "s.study.json"
    study.write_text("{}")
    (tmp_path / "vessels" / "Rectangle_quad_100").mkdir(parents=True)
    run, calls = submit(
        tmp_path, "run", str(study), "out", "single", "100", "Rectangle_quad_100"
    )
    assert run.returncode == 0, run.stderr
    assert calls.read_text().split()[-5:] == [
        str(study),
        "out",
        "single",
        "100",
        "Rectangle_quad_100",
    ]
    run, _ = submit(
        tmp_path,
        "run",
        str(study),
        "out",
        "single",
        "100",
        "Rectangle_quad_100",
        "extra",
    )
    assert run.returncode == 2
    run, _ = submit(
        tmp_path, "run", str(study), "out", "single", "100", "Rectangle_quad_1"
    )
    assert run.returncode == 2
    assert "no vessel set" in run.stderr


def test_submit_takes_list_lines_of_five_columns_and_refuses_six(tmp_path):
    (tmp_path / "s.study.json").write_text("{}")
    (tmp_path / "vessels" / "Rectangle_quad_100").mkdir(parents=True)
    good = tmp_path / "good.list"
    good.write_text(
        "s.study.json a single 100\ns.study.json b single 100 Rectangle_quad_100\n"
    )
    run, calls = submit(tmp_path, "array", str(good))
    assert run.returncode == 0, run.stderr
    assert "--array=0-1%2" in calls.read_text()
    six = tmp_path / "six.list"
    six.write_text("s.study.json b single 100 Rectangle_quad_100 extra\n")
    run, _ = submit(tmp_path, "array", str(six))
    assert run.returncode == 2
    assert "not STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]" in run.stderr
    missing = tmp_path / "missing.list"
    missing.write_text("s.study.json b single 100 Rectangle_quad_1000\n")
    run, _ = submit(tmp_path, "array", str(missing))
    assert run.returncode == 2
    assert f"no vessel set {tmp_path}/vessels/Rectangle_quad_1000" in run.stderr
