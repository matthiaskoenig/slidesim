"""Write the study and scene a voxel job runs into its output directory (scripts/slurm/run.sbatch).

The copies record what ran beside the store, and change the voxel run's settings without editing
the shipped files: `--precision` sets the study's `voxel.precision`, `--voxel-um` the scene's
`mesh.voxel_um`, `--vessels` the scene's `mesh.path`, the directory of its vessel set (a study of
set 10 runs on set 1000 alike). Every path of the files (the study's `scene` and `cells.model`,
the scene's `mesh.path` and the `path` of each map) is made absolute, since the copies live
elsewhere.

Prints the path of the written study.

Usage: python3 derive_study.py STUDY DIR [--precision single|double] [--voxel-um UM]
       [--vessels DIR]
"""

import argparse
import json
import os
import sys


def absolute(path: str, base: str) -> str:
    """`path` as an absolute path, relative to the directory `base` unless it is absolute."""
    return os.path.normpath(os.path.join(base, path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", help="the study/1 file")
    parser.add_argument("dir", help="the directory the copies are written to")
    parser.add_argument("--precision", choices=["single", "double"], default=None)
    parser.add_argument("--voxel-um", type=float, default=None)
    parser.add_argument("--vessels", default=None, help="the vessel set's directory")
    args = parser.parse_args()

    study_path = os.path.abspath(args.study)
    with open(study_path, encoding="utf-8") as f:
        study = json.load(f)
    study_dir = os.path.dirname(study_path)
    scene_path = absolute(study["scene"], study_dir)
    with open(scene_path, encoding="utf-8") as f:
        scene = json.load(f)
    scene_dir = os.path.dirname(scene_path)

    mesh = scene.get("mesh", {})
    if mesh.get("format") != "voxels":
        sys.exit(
            f"{scene_path}: not a voxels scene (mesh.format {mesh.get('format')!r})"
        )
    if "path" in mesh:
        mesh["path"] = absolute(mesh["path"], scene_dir)
    for item in scene.get("maps", []):
        item["path"] = absolute(item["path"], scene_dir)
    if args.voxel_um is not None:
        mesh["voxel_um"] = args.voxel_um
    if args.vessels is not None:
        mesh["path"] = os.path.abspath(args.vessels)

    if "cells" in study and "model" in study["cells"]:
        study["cells"]["model"] = absolute(study["cells"]["model"], study_dir)
    if args.precision is not None:
        study.setdefault("voxel", {})["precision"] = args.precision

    os.makedirs(args.dir, exist_ok=True)
    name = os.path.basename(study_path).removesuffix(".json").removesuffix(".study")
    scene_out = os.path.join(args.dir, f"{name}.scene.json")
    study_out = os.path.join(args.dir, f"{name}.study.json")
    study["scene"] = os.path.basename(scene_out)
    for path, doc in ((scene_out, scene), (study_out, study)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    print(study_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
