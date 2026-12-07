"""Calibrate the trees mode's perfusion to the liver's flows (docs/methods/voxel/perfusion.md).

Usage:
    python3 scripts/calibration/perfusion.py solve --set 10 [--voxel-um 400]
    python3 scripts/calibration/perfusion.py fit [--sets 10,100,1000] [--voxel-um 400]
    python3 scripts/calibration/perfusion.py table [--sets 10,100,1000] [--voxel-um 400]
    python3 scripts/calibration/perfusion.py studies

Common options: `--binary PATH` (the example `perfusion_flows` of the voxel crate, by default
`target/release/examples/perfusion_flows`; build it with `cargo build --release -p voxel
--example perfusion_flows`), `--trees DIR` (the vessel sets, `DIR/Rectangle_quad_<set>`, its
Arrow files in `graphs/`; the set `repo10` is the repository's
`testdata/studies/vessels/Rectangle_quad_10`), `--work DIR` (the generated studies and the cache
of the solves, by default `target/calibration`), `--threads N`, `--device cpu|cuda`, `--precision
single|double` and `--values PATH` (the knobs, by default `perfusion.json` beside this script).

The knobs (`perfusion.json`): the tissue permeability `k_across_um2`, one value for every set, and
per tree X of A, P and V the total terminal conductance `G_X_total`, the same for every set, which
each terminal of the set takes as `G_X_total / T_X` for the set's `T_X` terminals of the tree. The
root pressures stay as the trees give them (A and P) and `V_root` as given.

- `solve`: one solve of a set with the knobs, its numbers on one line.
- `fit`: the totals of the three trees that meet the targets (the total perfusion, the arterial
  share and the mean tissue pressure) on the given sets in the least-squares sense, by
  Gauss-Newton in the logarithms of the totals with finite differences; `k_across_um2` stays as
  given. Writes the fitted totals back into the values file.
- `table`: the achieved numbers per set as a Markdown table.
- `studies`: writes the knobs into the shipped voxel studies with trees: `k_across` and
  `terminal_conductance_um3_per_s_pa` per terminal of the repository's set 10. The beads studies
  keep their own perfusion (their terminals are held at pressures).

Every solve goes through the cache in `--work` (`cache.json`), keyed by the set, the voxel size,
the precision and the knobs, so a rerun of `table` after a `fit` solves nothing again.

Only the standard library: it runs where the binary runs (python3 >= 3.10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
VALUES = HERE / "perfusion.json"
WORKSPACE_TREES = Path("/datam2/workspaces/slidesim-trees-2026-12-07/trees")
TREES = ("A", "P", "V")
MMHG_PA = 133.322
# um^3/s per um^3 of tissue (1/s) in mL/min per mL.
PER_MIN = 60.0

# The shipped studies of the voxel engine with trees, of the repository's set 10.
STUDIES = (
    "testdata/studies/voxels/vessels_10_ged_trees.study.json",
    "testdata/studies/voxels/vessels_10_ged_trees_cells.study.json",
)


def load_values(path: Path) -> dict:
    return json.loads(path.read_text())


def tree_dir(trees: Path, name: str) -> Path:
    if name == "repo10":
        return REPO / "testdata/studies/vessels/Rectangle_quad_10"
    return trees / f"Rectangle_quad_{name}"


def write_case(
    work: Path,
    name: str,
    trees: Path,
    voxel_um: float,
    values: dict,
    per_terminal: dict,
) -> Path:
    """The study and scene of one solve, in `work`."""
    case = work / "studies"
    case.mkdir(parents=True, exist_ok=True)
    # A name of its own per set and knobs, so that runs beside each other never share a file.
    knobs = json.dumps([voxel_um, values["k_across_um2"], per_terminal], sort_keys=True)
    stem = f"set{name}-{hashlib.sha256(knobs.encode()).hexdigest()[:12]}"
    scene = {
        "version": "scene/1",
        "dimension": 3,
        "units": {"length": "um"},
        "mesh": {
            "format": "voxels",
            "path": str(tree_dir(trees, name)),
            "bounds_um": values["bounds_um"],
            "voxel_um": voxel_um,
            "terminals": "trees",
            "terminal_ball_um": values["terminal_ball_um"],
        },
    }
    perfusion = {
        "viscosity": values["viscosity_pa_s"],
        "k_across": values["k_across_um2"],
        "boundaries": [{"tag": "V_root", "pressure": values["v_root_pa"]}],
    }
    if per_terminal:
        perfusion["terminal_conductance_um3_per_s_pa"] = per_terminal
    study = {
        "version": "study/1",
        "scene": f"{stem}.scene.json",
        "fields": [
            {
                "id": "ged",
                "diffusion": 300.0,
                "porosity": 0.15,
                "advection": True,
                "boundaries": [
                    {"tag": "A_root", "dirichlet": 0.5},
                    {"tag": "P_root", "dirichlet": 0.5},
                ],
            }
        ],
        "perfusion": perfusion,
        "time": {"end": 1.0, "dt": 1.0, "adaptive": False, "outputs": [0.0, 1.0]},
    }
    (case / f"{stem}.scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    path = case / f"{stem}.study.json"
    path.write_text(json.dumps(study, indent=2) + "\n")
    return path


class Solver:
    """The solves of `perfusion_flows`, through a cache."""

    def __init__(self, args: argparse.Namespace):
        self.binary = Path(args.binary).resolve()
        self.trees = Path(args.trees).resolve()
        self.work = Path(args.work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.threads = args.threads
        self.device = args.device
        self.precision = args.precision
        self.cache_path = self.work / "cache.json"
        self.cache = (
            json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        )

    def counts(self, name: str, values: dict) -> dict:
        """The terminals per tree of the set `name`, from a solve at 2000 um."""
        key = f"counts|{tree_dir(self.trees, name)}"
        if key not in self.cache:
            coarse = dict(values, k_across_um2=100.0)
            out = self.run(name, 2000.0, coarse, {})
            self.cache[key] = {t: out["terminals"][t]["count"] for t in TREES}
            self.save()
        return self.cache[key]

    def solve(self, name: str, voxel_um: float, values: dict) -> dict:
        counts = self.counts(name, values)
        per_terminal = {
            t: values[f"G_{t}_total"] / counts[t]
            for t in TREES
            if values.get(f"G_{t}_total")
        }
        key = "|".join(
            [
                str(tree_dir(self.trees, name)),
                f"{voxel_um:g}",
                self.precision,
                repr(values["k_across_um2"]),
                repr(values["v_root_pa"]),
                repr(values["terminal_ball_um"]),
            ]
            + [f"{t}={per_terminal.get(t, 0.0)!r}" for t in TREES]
        )
        if key not in self.cache:
            self.cache[key] = self.run(name, voxel_um, values, per_terminal)
            self.save()
        return self.cache[key]

    def run(self, name: str, voxel_um: float, values: dict, per_terminal: dict) -> dict:
        study = write_case(self.work, name, self.trees, voxel_um, values, per_terminal)
        command = [
            str(self.binary),
            "--study",
            str(study),
            "--voxel-um",
            f"{voxel_um:g}",
            "--threads",
            str(self.threads),
            "--device",
            self.device,
            "--precision",
            self.precision,
        ]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            sys.exit(
                f"perfusion_flows failed for set {name} at {voxel_um:g} um:\n{done.stderr}"
            )
        return json.loads(done.stdout)

    def save(self) -> None:
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache))
        tmp.replace(self.cache_path)


def numbers(out: dict) -> dict:
    """The calibration's numbers of one solve."""
    roots = {t: out["roots"][t]["flow_um3_per_s"] for t in TREES}
    volume = out["tissue"]["volume_um3"]
    inflow = roots["A"] + roots["P"]
    pressure = out["tissue"]["pressure_pa"]
    return {
        "A_ml_min": roots["A"] * 60e-12,
        "P_ml_min": roots["P"] * 60e-12,
        "V_ml_min": roots["V"] * 60e-12,
        "tissue_ml": volume * 1e-12,
        "perfusion": inflow / volume * PER_MIN,
        "arterial_share": roots["A"] / inflow if inflow > 0 else math.nan,
        "p_mean_mmhg": pressure["mean"] / MMHG_PA,
        "p_mmhg": {k: v / MMHG_PA for k, v in pressure["percentiles"].items()},
        "against": {t: out["terminals"][t]["against"] for t in TREES},
        "against_ml_min": {
            t: out["terminals"][t]["against_flow_um3_per_s"] * 60e-12 for t in TREES
        },
        "terminals": {t: out["terminals"][t]["count"] for t in TREES},
        "delivered": {
            k: v * PER_MIN for k, v in out["delivered"]["per_s"]["percentiles"].items()
        },
        "delivered_reached": out["delivered"]["reached_share"],
        "iterations": out["iterations"],
        "imbalance": out["imbalance"],
        "solve_s": out["seconds"]["solve"],
    }


def residuals(n: dict, targets: dict) -> list[float]:
    """The misfit of one set's numbers `n` against `targets`, each scaled to its tolerance."""
    return [
        math.log(n["perfusion"] / targets["perfusion_ml_min_ml"]) / math.log(1.1),
        (n["arterial_share"] - targets["arterial_share"]) / 0.025,
        (n["p_mean_mmhg"] - targets["tissue_pressure_mmhg"]) / 0.5,
    ]


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """`a x = b` for a small square `a`, by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def fit(solver: Solver, values: dict, sets: list[str], voxel_um: float) -> dict:
    """The totals of A, P and V meeting the targets on `sets`: Gauss-Newton in their logarithms."""
    targets = values["targets"]
    x = [math.log(values[f"G_{t}_total"]) for t in TREES]

    def misfit(x: list[float]) -> list[float]:
        trial = dict(
            values, **{f"G_{t}_total": math.exp(x[i]) for i, t in enumerate(TREES)}
        )
        r = []
        for name in sets:
            r += residuals(numbers(solver.solve(name, voxel_um, trial)), targets)
        return r

    step = 0.05
    previous = math.inf
    for iteration in range(20):
        r = misfit(x)
        cost = sum(v * v for v in r)
        print(
            f"iteration {iteration}: G_total "
            + ", ".join(f"{t} {math.exp(x[i]):.4g}" for i, t in enumerate(TREES))
            + f", cost {cost:.4g}",
            flush=True,
        )
        if cost < 1e-4 or previous - cost < 1e-3 * previous:
            break
        previous = cost
        columns = []
        for i in range(3):
            xi = x[:]
            xi[i] += step
            columns.append([(a - b) / step for a, b in zip(misfit(xi), r)])
        # The normal equations J^T J dx = -J^T r.
        jtj = [
            [
                sum(columns[i][k] * columns[j][k] for k in range(len(r)))
                for j in range(3)
            ]
            for i in range(3)
        ]
        jtr = [-sum(columns[i][k] * r[k] for k in range(len(r))) for i in range(3)]
        dx = solve_linear(jtj, jtr)
        # A step of at most a factor of e in any total, halved while it does not lower the cost.
        scale = min(1.0, 1.0 / max(abs(d) for d in dx))
        while scale > 0.1:
            trial = [x[i] + scale * dx[i] for i in range(3)]
            if sum(v * v for v in misfit(trial)) < cost:
                x = trial
                break
            scale /= 2
        else:
            break
    return {f"G_{t}_total": float(f"{math.exp(x[i]):.4g}") for i, t in enumerate(TREES)}


def describe(name: str, voxel_um: float, n: dict) -> str:
    return (
        f"set {name} at {voxel_um:g} um: A {n['A_ml_min']:+.1f}, P {n['P_ml_min']:+.1f}, "
        f"V {n['V_ml_min']:+.1f} mL/min, tissue {n['tissue_ml']:.1f} mL, perfusion "
        f"{n['perfusion']:.3f} mL/min/mL, arterial share {n['arterial_share']:.3f}, tissue pressure "
        f"mean {n['p_mean_mmhg']:.2f} mmHg (p5 {n['p_mmhg']['p5']:.2f}, p50 {n['p_mmhg']['p50']:.2f}, "
        f"p95 {n['p_mmhg']['p95']:.2f}), against {n['against']}, iterations {n['iterations']}, "
        f"solve {n['solve_s']:.1f} s"
    )


def table(solver: Solver, values: dict, sets: list[str], voxel_um: float) -> str:
    header = (
        "| Set | Voxel | A | P | V (mL/min) | Tissue (mL) | Perfusion (mL/min/mL) | Arterial share "
        "| Tissue pressure mean, p5-p95 (mmHg) | Terminals against their tree | Local perfusion "
        "p10, p50, p90, p99 (mL/min/mL) | Tissue reached |"
    )
    rows = [
        header,
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in sets:
        n = numbers(solver.solve(name, voxel_um, values))
        against = ", ".join(
            f"{t} {n['against'][t]} ({n['against_ml_min'][t]:+.2f} mL/min)"
            for t in TREES
            if n["against"][t]
        )
        d = n["delivered"]
        rows.append(
            f"| {name} | {voxel_um:g} um | {n['A_ml_min']:.1f} | {n['P_ml_min']:.1f} | "
            f"{n['V_ml_min']:.1f} | {n['tissue_ml']:.1f} | {n['perfusion']:.3f} | "
            f"{n['arterial_share']:.3f} | {n['p_mean_mmhg']:.2f}, {n['p_mmhg']['p5']:.2f}-"
            f"{n['p_mmhg']['p95']:.2f} | {against or 'none'} | {d['p10']:.2f}, {d['p50']:.2f}, "
            f"{d['p90']:.2f}, {d['p99']:.2f} | {n['delivered_reached']:.0%} |"
        )
    return "\n".join(rows)


def write_studies(values: dict, solver: Solver) -> None:
    """The knobs into the shipped trees studies: `k_across` and the terminal conductances per
    terminal of the repository's set 10, the perfusion block rewritten in the studies' own layout.
    The beads studies keep theirs: their terminals are held at pressures, with no conductance."""
    counts = solver.counts("repo10", values)
    conductances = ", ".join(
        f'"{t}": {float(f"{values[f"G_{t}_total"] / counts[t]:.4g}")!r}' for t in TREES
    )
    block = (
        '"perfusion": {\n'
        f'    "viscosity": {values["viscosity_pa_s"]!r},\n'
        f'    "k_across": {values["k_across_um2"]!r},\n'
        '    "boundaries": [\n'
        f'      {{"tag": "V_root", "pressure": {values["v_root_pa"]!r}}}\n'
        "    ],\n"
        f'    "terminal_conductance_um3_per_s_pa": {{{conductances}}}\n'
        "  }"
    )
    for rel in STUDIES:
        path = REPO / rel
        text = path.read_text()
        start = text.index('"perfusion": {')
        depth, end = 0, start
        for end in range(text.index("{", start), len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                break
        new = text[:start] + block + text[end + 1 :]
        json.loads(new)
        if new != text:
            path.write_text(new)
            print(
                f"wrote {rel}: k_across {values['k_across_um2']!r}, {{{conductances}}}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["solve", "fit", "table", "studies"])
    parser.add_argument("--set", default="10")
    parser.add_argument("--sets", default="10,100,1000")
    parser.add_argument("--voxel-um", type=float, default=400.0)
    parser.add_argument(
        "--binary", default=str(REPO / "target/release/examples/perfusion_flows")
    )
    parser.add_argument("--trees", default=str(WORKSPACE_TREES))
    parser.add_argument("--work", default=str(REPO / "target" / "calibration"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--precision", default="double", choices=["single", "double"])
    parser.add_argument("--values", default=str(VALUES))
    parser.add_argument(
        "--set-value", action="append", default=[], help="KEY=NUMBER, overrides a knob"
    )
    args = parser.parse_args()
    values = load_values(Path(args.values))
    for item in args.set_value:
        key, number = item.split("=")
        values[key] = float(number)
    solver = Solver(args)
    sets = args.sets.split(",")
    if args.command == "solve":
        print(
            describe(
                args.set,
                args.voxel_um,
                numbers(solver.solve(args.set, args.voxel_um, values)),
            )
        )
    elif args.command == "fit":
        fitted = fit(solver, values, sets, args.voxel_um)
        values.update(fitted)
        Path(args.values).write_text(json.dumps(values, indent=2) + "\n")
        print(json.dumps(fitted))
        for name in sets:
            print(
                describe(
                    name,
                    args.voxel_um,
                    numbers(solver.solve(name, args.voxel_um, values)),
                )
            )
    elif args.command == "table":
        print(table(solver, values, sets, args.voxel_um))
    else:
        write_studies(values, solver)


if __name__ == "__main__":
    main()
