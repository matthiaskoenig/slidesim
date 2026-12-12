"""Compare coupled runs at several split steps with a reference run (scripts/bench/split_step.sh).

Usage: python3 scripts/bench/split_step.py REFERENCE RUN...
       python3 scripts/bench/split_step.py --extraction RUN

Each argument is the output folder of a run on one process, `<name>.study.json` beside it and
`budget.txt` in it (the budget of passes, `conv`, or `strang` for the Strang splitting). All runs
are of the same study, mesh and end, and their cells are in the same order (checked by the
centroids); the goals are measured at the output times which every run and the reference have.
Missing runs (failed, or not run) are listed and left out. Prints Markdown tables:

- goals: the amount each linked field received from the cells since t = 0 (`cells.exchanged` of
  summary.json), its relative error against the reference at the end and the largest over the
  output times (S is the substrate taken up, P the product given back); the necrotic share (the
  area of the cells with `necrosis > 0.5` over the area of all cells), its largest difference to
  the reference over the output times and the smallest Dice coefficient of the necrotic cells
  against the reference (area weighted, over the output times at which either run has necrotic
  cells); the output states S_ext, P_ext and P: per output time after 0 the mean over the cells
  of the difference to the reference, scaled by the reference's largest magnitude over the cells
  at that time, the largest over the output times; and whether all goals hold (uptake within
  1 %, share within 0.01, Dice >= 0.99, output states within 5 %);
- the scheme: the passes of the driven coupling (in all, per split step, the most of one), the
  halvings, the tries which needed passes for a safe remainder (guarded), the steps accepted
  without the fixed point (unconverged), the clamped drives, the fallbacks of the fields to
  backward Euler, the smallest value of each field and of the cell states at the outputs (the
  accumulators of the exchange left out), and what the positivity of the fields added;
- cost: the phases of summary.json, the steps of the cells and the wall time (wall.txt) with the
  load averages before and after, against the Strang run at 30 s where there is one;
- for the reference (and the run of `--extraction` alone): per output interval the extraction ratio of the lobule
  `E = 1 - C_out / C_in` (the advective flows of S through the walls over the interval, over the
  flow of the perfusion), the clearance of the cells `CL` (the sum over the cells of their uptake
  of S over the blood concentration, from the import SIM of the SPT model at the end of the
  interval), `CL / Q` and the extraction of the parallel tube `1 - exp(-CL / Q)` and of the
  well-stirred model `CL / (Q + CL)`; and the penetration length `v / k` (`v` the speed of the
  blood at the cell, `k = CL_i / V_i` its rate of uptake) of the cells which take up, against the
  size of the mesh.
"""

from __future__ import annotations

import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TYPES = {
    "Float64": "<f8",
    "Float32": "<f4",
    "Int32": "<i4",
    "Int64": "<i8",
    "UInt8": "u1",
}
ARRAY = re.compile(
    r'type="(\w+)" Name="([^"]+)"\s+NumberOfComponents="(\d+)" format="appended" offset="(\d+)"'
)
STATES = ["S_ext", "P_ext", "P"]
NECROTIC = 0.5
MESH_ARRAYS = {"Position", "connectivity", "offsets", "types", "Rank"}
BUDGETS = {"1": 0, "2": 1, "3": 2, "conv": 3, "strang": 4}
# The goals: uptake within 1 %, necrotic share within 0.01, Dice at least 0.99, output states
# within 5 % of the reference's largest value on average over the cells.
UPTAKE, SHARE, DICE, STATE = 0.01, 0.01, 0.99, 0.05


def read_vtu(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a VTU file of voxstrata with one piece (raw appended data, 64 bit headers)."""
    raw = path.read_bytes()
    start = raw.index(b"<AppendedData")
    head = raw[:start].decode()
    if head.count("<Piece ") != 1:
        sys.exit(f"{path}: one piece expected (a run on one process)")
    base = raw.index(b"_", start) + 1
    arrays = {}
    for kind, name, components, at in ARRAY.findall(head):
        o = base + int(at)
        n = int.from_bytes(raw[o : o + 8], "little")
        values = np.frombuffer(raw[o + 8 : o + 8 + n], dtype=TYPES[kind])
        arrays[name] = (
            values.reshape(-1, int(components)) if int(components) > 1 else values
        )
    return arrays


def triangles(mesh: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The areas and centroids of the triangles of a VTU file."""
    p = mesh["Position"][:, :2]
    tri = mesh["connectivity"].reshape(-1, 3)
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    area = 0.5 * np.abs(
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )
    return area, (a + b + c) / 3.0


class Run:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.name = folder.name
        self.summary = json.loads((folder / "summary.json").read_text())
        self.study = json.loads(
            folder.with_name(folder.name + ".study.json").read_text()
        )
        self.split = float(self.study["cells"]["split_step"])
        self.dt = float(self.study["time"]["dt"])
        self.times = [float(t) for t in self.study["time"]["outputs"]]
        self.budget = (folder / "budget.txt").read_text().strip()
        self.cells = [
            read_vtu(folder / f"cells_{i}.vtu") for i in range(len(self.times))
        ]
        wall = (
            (folder / "wall.txt").read_text().split()
            if (folder / "wall.txt").exists()
            else ["nan"] * 3
        )
        self.wall, self.loads = float(wall[0]), wall[1:]
        self.area, self.centroid = triangles(self.cells[0])
        self.fields = [f["id"] for f in self.study["fields"]]
        self.porosity = {f["id"]: f["porosity"] for f in self.study["fields"]}
        self.atol = float(self.study["cells"].get("atol", 1e-9))

    def parameter(self, pid: str) -> float:
        """The value of the parameter `pid` of the cell model of the study (in its SBML)."""
        model = Path(self.study["cells"]["model"])
        if not model.is_absolute():
            model = self.folder.parent / model
        for p in ET.parse(model).iter():
            if p.tag.endswith("}parameter") and p.get("id") == pid:
                return float(p.get("value"))
        sys.exit(f"{model}: no parameter {pid}")

    def key(self) -> tuple[float, int]:
        return (-self.split, BUDGETS.get(self.budget, 9))

    def exchanged(self, field: str) -> np.ndarray:
        return np.array(self.summary["cells"]["exchanged"][field])

    def necrotic(self, i: int) -> np.ndarray:
        return self.cells[i]["necrosis"] > NECROTIC

    def share(self, i: int) -> float:
        return float(self.area[self.necrotic(i)].sum() / self.area.sum())

    def field_minimum(self, field: str) -> float:
        return min(
            float(read_vtu(self.folder / f"{field}_{i}.vtu")[f"{field}.mM"].min())
            for i in range(len(self.times))
        )

    def cell_minimum(self) -> float:
        return min(
            float(np.nanmin(v))
            for c in self.cells
            for name, v in c.items()
            if name not in MESH_ARRAYS and "__exchange" not in name
        )

    def positivity(self, field: str) -> float:
        """What the positivity added to the field over the run (mM*um^2)."""
        balances = self.summary["fields"][field]["mass_balance"]
        return sum(
            abs(b["positivity"]) * (t1 - t0)
            for b, t0, t1 in zip(
                balances[1:], self.times[:-1], self.times[1:], strict=True
            )
            if b is not None
        )


def dice(area: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    total = area[a].sum() + area[b].sum()
    return 1.0 if total == 0 else float(2.0 * area[a & b].sum() / total)


def goals(ref: Run, r: Run, times: list[float]) -> dict[str, float]:
    """The measures of the goals of the run `r` against `ref` at the output times `times` (after
    0, output times of both)."""
    pairs = [(ref.times.index(t), r.times.index(t)) for t in times]
    out = {}
    for f in ("S", "P"):
        x, xr = r.exchanged(f), ref.exchanged(f)
        err = [abs(x[k] - xr[i]) / abs(xr[i]) for i, k in pairs]
        out[f"{f} end"], out[f"{f} max"] = float(err[-1]), float(max(err))
    out["share"] = max(abs(r.share(k) - ref.share(i)) for i, k in pairs)
    dices = [
        dice(ref.area, r.necrotic(k), ref.necrotic(i))
        for i, k in pairs
        if r.necrotic(k).any() or ref.necrotic(i).any()
    ]
    out["dice"] = min(dices) if dices else float("nan")
    for s in STATES:
        worst = 0.0
        for i, k in pairs:
            xr = ref.cells[i][s]
            # The largest value, at least what the cells resolve (their absolute tolerance): a
            # state of the size of the rounding (a product washed out of dead cells) has no digits
            # to compare.
            scale = max(float(np.abs(xr).max()), ref.atol)
            d = np.abs(r.cells[k][s] - xr)
            worst = max(worst, float((d / scale).mean()))
        out[s] = worst
    out["met"] = (
        max(out["S max"], out["P max"]) <= UPTAKE
        and out["share"] <= SHARE
        and (math.isnan(out["dice"]) or out["dice"] >= DICE)
        and max(out[s] for s in STATES) <= STATE
    )
    return out


def clearance(r: Run, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Per cell at the output `i` of `r`: the uptake of S (mM*um^2/s, from the import SIM of the
    SPT model) and the clearance (um^2/s, the uptake over the blood concentration)."""
    c = r.cells[i]
    # The Michaelis constant of the import: of the cells where the study sets it, else the model's.
    km = c["SIM_Km_S"] if "SIM_Km_S" in c else r.parameter("SIM_Km_S")
    unit = float(r.study["cells"].get("time_unit_s", 1.0))
    sim = (
        c["f_metabolism"]
        * (1.0 - c["necrosis"])
        * c["Vli"]
        * c["SIM_Vmax"]
        / km
        * (c["S_ext"] - c["S"])
    ) / (1.0 + c["S_ext"] / km + c["S"] / km)
    scale = r.porosity["S"] * r.area / c["Vext"]
    uptake = sim * scale / unit
    with np.errstate(divide="ignore", invalid="ignore"):
        cl = np.where(c["S_ext"] > 0, uptake / c["S_ext"], 0.0)
    return uptake, cl


def extraction(r: Run) -> None:
    """The extraction ratio and the penetration length of the run `r`, per output interval."""
    flows = r.summary["perfusion"]["tag_flows"]
    q = max(flows.values())
    inlet = max(flows, key=flows.get)
    outlet = min(flows, key=flows.get)
    refinements = int(r.study.get("mesh", {}).get("refinements", 0))
    # The side of an equilateral triangle of the same area.
    size = np.sqrt(4.0 * r.area / math.sqrt(3.0))
    velocity = read_vtu(r.folder / "velocity.vtu")
    try:
        from scipy.spatial import cKDTree

        nearest = cKDTree(velocity["Position"][:, :2]).query(r.centroid)[1]
        speed = (
            np.linalg.norm(velocity["velocity"][nearest, :2], axis=1) / r.porosity["S"]
        )
    except ImportError:
        speed = None
    print(
        f"\nExtraction of the lobule ({r.name}): the flow Q = {q:.1f} um^2/s (Darcy, through `{inlet}`), "
        "per output interval E = 1 - C_out / C_in from the advective flows of S, the clearance of the "
        "cells CL at its end (um^2/s), the extraction of the parallel tube and of the well-stirred "
        "model from CL / Q, the uptake of the cells against the exchange of the balance (its mean "
        "over the interval), the necrotic share; the penetration length v / k (um) of the cells which "
        "take up (k = CL_i / V_i), median and 10th percentile, the cells with v / k below the size "
        "of the field's mesh (share of those which take up)\n"
    )
    print(
        "| interval (s) | C_in (mM) | C_out (mM) | E | CL (um^2/s) | CL / Q | 1 - exp(-CL/Q) | CL / (Q + CL) "
        "| uptake / exchange | necrotic | k median (1/s) | v/k median | v/k p10 | below mesh |"
    )
    print("|---" * 14 + "|")
    balances = r.summary["fields"]["S"]["mass_balance"]
    for i in range(1, len(r.times)):
        b = balances[i]
        if b is None:
            continue
        cin = b["boundary"][inlet]["advective"] / q
        cout = -b["boundary"][outlet]["advective"] / q
        e = 1.0 - cout / cin if cin > 0 else float("nan")
        uptake, cl = clearance(r, i)
        total = float(cl.sum())
        ratio = total / q
        exchange = -b["exchange"]
        taking = cl > 1e-6 * max(cl.max(), 1e-300)
        volume = r.porosity["S"] * r.area
        k = np.where(taking, cl / volume, np.nan)
        if speed is not None and taking.any():
            length = speed[taking] / k[taking]
            mesh = size[taking] / 2**refinements
            pen = f"{np.median(length):.3g} | {np.percentile(length, 10):.3g} | {np.mean(length < mesh):.2f}"
        else:
            pen = "- | - | -"
        print(
            f"| {r.times[i - 1]:g}-{r.times[i]:g} | {cin:.4g} | {cout:.4g} | {e:.3g} | {total:.4g} | {ratio:.3g} | "
            f"{1.0 - math.exp(-ratio):.3g} | {ratio / (1.0 + ratio):.3g} | "
            f"{float(uptake.sum()) / exchange if exchange else float('nan'):.3g} | {r.share(i):.3f} | "
            f"{np.nanmedian(k) if taking.any() else float('nan'):.3g} | {pen} |"
        )
    print(
        f"\nMesh: the cells' (coarse) triangles of side {np.median(size):.3g} um (median, as equilateral; "
        f"{size.min():.3g} to {size.max():.3g}), the fields on {refinements} refinement(s): "
        f"{np.median(size) / 2**refinements:.3g} um"
    )


def main() -> None:
    if sys.argv[1] == "--extraction":
        extraction(Run(Path(sys.argv[2])))
        return
    ref_folder = Path(sys.argv[1])
    if not (ref_folder / "summary.json").exists():
        sys.exit(f"no reference run {ref_folder}")
    ref = Run(ref_folder)
    runs, missing = [], []
    for a in sys.argv[2:]:
        if Path(a).resolve() == ref_folder.resolve():
            continue
        if (Path(a) / "summary.json").exists():
            runs.append(Run(Path(a)))
        else:
            missing.append(Path(a).name)
    runs.sort(key=Run.key)
    for r in runs:
        if r.times[-1] != ref.times[-1] or not np.allclose(r.centroid, ref.centroid):
            sys.exit(f"{r.name}: another end or other cells than {ref.name}")
    # The output times after 0 of every run and the reference.
    times = [t for t in ref.times[1:] if all(t in r.times for r in runs)]
    print(
        f"Reference {ref.name}: split step {ref.split:g} s, transport step {ref.dt:g} s, budget {ref.budget}, "
        f"end {ref.times[-1]:g} s, {len(ref.area)} cells, {len(ref.times)} outputs; it took up "
        f"{ref.exchanged('S')[-1]:.5g} mM*um^2 of S and gave {ref.exchanged('P')[-1]:.5g} of P back; "
        "necrotic share "
        + ", ".join(
            f"{t / 3600:g} h {ref.share(i):.4f}"
            for i, t in enumerate(ref.times)
            if i % 2 == 0 or i == len(ref.times) - 1
        )
    )
    if missing:
        print(f"\nNo results (failed or not run): {', '.join(missing)}")

    print(f"\nOutput times of the goals (s): {', '.join(f'{t:g}' for t in times)}")
    print(
        "\nGoals: uptake error at the end / largest over the outputs, the largest difference of the necrotic "
        "share, the smallest Dice, the output states (mean over the cells of the difference scaled by the "
        "reference's largest value, the largest over the outputs)\n"
    )
    print(
        "| run | split (s) | dt (s) | budget | S end | S max | P end | P max | share | Dice | S_ext | P_ext | P | goals |"
    )
    print("|---" * 14 + "|")
    for r in runs:
        g = goals(ref, r, times)
        print(
            f"| {r.name} | {r.split:g} | {r.dt:g} | {r.budget} | {g['S end']:.2e} | {g['S max']:.2e} | "
            f"{g['P end']:.2e} | {g['P max']:.2e} | {g['share']:.4f} | {g['dice']:.4f} | {g['S_ext']:.1e} | "
            f"{g['P_ext']:.1e} | {g['P']:.1e} | {'met' if g['met'] else 'missed'} |"
        )

    print(
        "\nScheme: passes (in all / per split step / most in one), halvings, guarded, unconverged, clamped "
        "drives, fallbacks of S and P, field minima, cell minimum, positivity added (S, P; mM*um^2)\n"
    )
    print(
        "| run | passes | per step | max | halvings | guarded | unconverged | clamped | fallbacks | S min | P min | cells min | positivity |"
    )
    print("|---" * 13 + "|")
    for r in [*runs, ref]:
        c = r.summary["cells"]
        steps = round(r.times[-1] / r.split)
        fallbacks = "/".join(
            str(r.summary["fields"][f]["fallbacks"][-1]) for f in ("S", "P")
        )
        positivity = "/".join(f"{r.positivity(f):.1e}" for f in ("S", "P"))
        print(
            f"| {r.name} | {c['passes']['total']} | {c['passes']['total'] / steps:.2f} | {c['passes']['max']} | "
            f"{c['halvings']} | {c['guarded']} | {c['unconverged']} | {c['clamped_drives']} | {fallbacks} | "
            f"{r.field_minimum('S'):.1e} | {r.field_minimum('P'):.1e} | {r.cell_minimum():.1e} | {positivity} |"
        )

    print(
        "\nCost: phases of summary.json (s), steps of the cells, wall time (s) and the load averages before / after\n"
    )
    print(
        "| run | setup | pressure | transport | exchange | cells | output | cell steps | wall | load | wall / Strang 30 s |"
    )
    print("|---" * 11 + "|")
    base = next(
        (r.wall for r in runs if r.budget == "strang" and r.split == 30), float("nan")
    )
    for r in [*runs, ref]:
        p = r.summary["phases"]
        print(
            f"| {r.name} | {p['setup']:.1f} | {p['pressure']:.1f} | {p['transport']:.1f} | {p['exchange']:.1f} | "
            f"{p['cells']:.1f} | {p['output']:.1f} | {r.summary['cells']['steps']} | {r.wall:.1f} | "
            f"{'/'.join(r.loads)} | {r.wall / base:.2f} |"
        )

    extraction(ref)


if __name__ == "__main__":
    main()
