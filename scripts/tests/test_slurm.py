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


def test_the_bile_list_runs_sets_10_100_and_1000_at_100_um():
    lines = [
        line.split()
        for line in (SLURM / "bile.list").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert [run[1] for run in lines] == [
        "bile/10-100um",
        "bile/100-100um",
        "bile/1000-100um",
    ]
    for run in lines:
        assert (SLURM / run[0]).is_file()
        assert run[2:4] == ["single", "100"]
    assert [run[4:] for run in lines] == [
        [],
        ["Rectangle_quad_100"],
        ["Rectangle_quad_1000"],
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
