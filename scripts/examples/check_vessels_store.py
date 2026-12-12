#!/usr/bin/env python3
"""Reject a stale or incomplete vessel dataset before publishing the documentation."""

import argparse
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="the downloaded result.zarr directory")
    args = parser.parse_args()
    root = json.loads((args.store / "zarr.json").read_text())["attributes"]
    run = json.loads((args.store / "run/zarr.json").read_text())["attributes"]
    # A store written before the rename: its root's version, its run record's build key. The
    # root of a FEM store carries no build key (that is in run/zarr.json).
    if root.get("version") == "result/2" or "slidesim" in run:  # voxstrata-rename: keep
        raise SystemExit(
            "result/2, written by slidesim: rerun it with voxstrata"  # voxstrata-rename: keep
        )
    packages = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    engine = next(p["version"] for p in packages if p["name"] == "sbmlsim-abi")
    simulator = tomllib.loads((ROOT / "crates/voxstrata/Cargo.toml").read_text())[
        "package"
    ]
    study = json.loads(
        (ROOT / "testdata/studies/vessels/vessels_10_ged.study.json").read_text()
    )
    expected = study["time"]["outputs"]
    if (
        root.get("version") != "result/4"
        or not root.get("complete")
        or root.get("written") != len(expected)
        or root.get("times") != expected
    ):
        raise SystemExit(
            "vessel example has a different format, is incomplete or has different output times"
        )
    if run.get("sbmlsim_core") != engine:
        raise SystemExit(
            f"stale vessel example: sbmlsim-core {run.get('sbmlsim_core')}, expected {engine}"
        )
    build = run.get("voxstrata", {})
    if build.get("version") != simulator["version"]:
        raise SystemExit(
            f"stale vessel example: voxstrata {build.get('version')}, expected {simulator['version']}"
        )
    if not re.fullmatch(r"[0-9a-f]{12,40}", build.get("commit", "")):
        raise SystemExit("vessel example does not identify its simulator commit")
    print(
        f"vessel example: voxstrata {build['version']} ({build['commit']}), "
        f"sbmlsim-core {engine}, {len(expected)} complete output times"
    )


if __name__ == "__main__":
    main()
