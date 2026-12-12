"""Tests of the store checks of scripts/viewer/bundle.sh, which run before any build: a store
written before the rename is refused naming the rerun with voxstrata.

Run: uvx pytest -q scripts/tests/test_bundle_refusal.py
"""

import json
import subprocess
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
BUNDLE = SCRIPTS / "viewer" / "bundle.sh"

OLD_KEY = "slidesim"  # voxstrata-rename: keep
OLD_FEM = "result/2"  # voxstrata-rename: keep
OLD_VOXEL = "result/3"  # voxstrata-rename: keep
RERUN = "written by slidesim: rerun it with voxstrata"  # voxstrata-rename: keep


def _store(tmp_path: Path, attributes: dict) -> Path:
    store = tmp_path / "result.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(
        json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": attributes},
            indent=2,
        )
    )
    return store


def _bundle(tmp_path: Path, page: str, store: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(BUNDLE), str(tmp_path / "out"), page, str(store)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_fem_store_before_the_rename_is_refused_naming_the_rerun(tmp_path):
    result = _bundle(tmp_path, "app", _store(tmp_path, {"version": OLD_FEM}))

    assert result.returncode == 2
    assert f"{OLD_FEM}, {RERUN}" in result.stderr


def test_a_voxel_store_before_the_rename_is_refused_naming_the_rerun(tmp_path):
    # its record a JSON string under the old key, as the stores of the voxel engine had it
    record = json.dumps({"contract": OLD_VOXEL})
    result = _bundle(tmp_path, "voxel", _store(tmp_path, {OLD_KEY: record}))

    assert result.returncode == 2
    assert f"{OLD_VOXEL}, {RERUN}" in result.stderr


def test_a_store_of_another_version_is_refused_as_before(tmp_path):
    result = _bundle(tmp_path, "app", _store(tmp_path, {"version": "result/9"}))

    assert result.returncode == 2
    assert "another version in zarr.json: rerun the study" in result.stderr
