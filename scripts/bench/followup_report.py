#!/usr/bin/env python3
"""Plot the measured device-AFC, coarse-solver and initializer follow-up campaigns."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT = (
    Path(__file__).resolve().parents[2] / "docs/results/2026-12-performance-followup"
)
BLUE, GREEN, PURPLE = "#2f66ad", "#006e59", "#835094"


def read(path):
    return json.loads(path.read_text())


def initializer(raw):
    samples = []
    for path in sorted(raw.glob("run-*.log")):
        text = path.read_text()
        old = re.search(r"(\d+) cells, fresh steppers: ([\d.]+) s", text)
        new = re.search(r"(\d+) cells, initializer: ([\d.]+) s", text)
        if not old or not new or old[1] != new[1]:
            raise ValueError(f"missing or inconsistent initializer sample: {path}")
        samples.append(
            {
                "cells": int(old[1]),
                "stepper_s": float(old[2]),
                "initializer_s": float(new[2]),
            }
        )
    if len(samples) != 3 or len({s["cells"] for s in samples}) != 1:
        raise ValueError("expected three initializer runs of the same size")
    return {
        "cpu": 42,
        "samples": samples,
        "stepper_median_s": statistics.median(s["stepper_s"] for s in samples),
        "initializer_median_s": statistics.median(s["initializer_s"] for s in samples),
    }


def bars(ax, labels, values, colors, title, units):
    rectangles = ax.bar(range(len(values)), values, color=colors, width=0.62)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_title(title, fontsize=11, loc="left", weight="bold")
    ax.set_ylabel(units)
    ax.bar_label(
        rectangles, labels=[f"{v:.3g}" for v in values], padding=4, fontsize=10
    )
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", color="#e0e5e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(report, output):
    # the salt of the records' SVGs, which stay byte-reproducible
    salt = "slidesim-followup"  # voxstrata-rename: keep
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": salt})
    device = report["device"]["cases"]
    large, tight = device["large-1"], device["large-tight-ilu-1"]
    coarse, init = report["coarse"]["coarse"], report["initializer"]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), layout="constrained")
    fig.suptitle("Measured performance comparisons", fontsize=17, weight="bold")
    bars(
        axes[0, 0],
        ["Host AFC", "Device AFC", "Device + ILU(1)\nKSP rtol 1e-9"],
        [
            large["baseline_metrics"]["phases_s"]["transport"],
            large["candidate_metrics"]["phases_s"]["transport"],
            tight["candidate_metrics"]["phases_s"]["transport"],
        ],
        [BLUE, PURPLE, GREEN],
        "865,608 triangles: GPU transport",
        "Transport time (s)",
    )
    bars(
        axes[0, 1],
        ["LU", "ILU(1)", "hypre AIR"],
        [coarse[name]["phases_s"]["transport"] for name in ["lu44", "ilu1", "air"]],
        [BLUE, GREEN, PURPLE],
        "363,140 tetrahedra: CPU transport",
        "Transport time (s)",
    )
    bars(
        axes[1, 0],
        ["Fresh Stepper", "Reusable initializer"],
        [init["stepper_median_s"], init["initializer_median_s"]],
        [BLUE, GREEN],
        f"Initialize {init['samples'][0]['cells']:,} driven models",
        "Median time (s), 3 runs",
    )
    ax = axes[1, 1]
    operators = report["device"]["galerkin_operator"]["cases"]
    x = range(len(operators))
    for delta, method, label, color in [
        (-0.18, "assembled", "Assembled", BLUE),
        (0.18, "matrix_free", "Matrix-free", PURPLE),
    ]:
        values = [case[method]["median_s"] * 1e6 for case in operators]
        rectangles = ax.bar(
            [i + delta for i in x], values, width=0.34, color=color, label=label
        )
        ax.bar_label(
            rectangles, labels=[f"{v:.3g}" for v in values], padding=4, fontsize=9
        )
    ax.set_yscale("log")
    ax.set_ylim(10, 3000)
    ax.set_xticks(
        list(x),
        [
            f"{case['cells']:,}\n{'triangles' if case['dimension'] == 2 else 'tetrahedra'}"
            for case in operators
        ],
    )
    ax.set_title(
        "P1 Galerkin multiplication on GPU", fontsize=11, loc="left", weight="bold"
    )
    ax.set_ylabel("Median microseconds per apply (log scale)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e0e5e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(
        "Separate workloads. Transport: one matched-core run per variant, including first-use compilation.\n"
        "Initializer: CPU only, not full simulation. Galerkin: 5 batches of 50 applies; interop fences included.",
        fontsize=9,
    )
    fig.savefig(output / "performance.png", dpi=180, bbox_inches="tight")
    fig.savefig(
        output / "performance.svg", bbox_inches="tight", metadata={"Date": None}
    )
    plt.close(fig)

    case = report["quadrature"]["cases"]["vessels"]
    if not case["matched_binary"] or not case["comparison"]["passed"]:
        raise ValueError("quadrature figure requires an accepted matched-binary pair")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    fig.suptitle(
        "363,140 tetrahedra: lower quadrature degree", fontsize=15, weight="bold"
    )
    labels = ["Degree 4\n14 points per cell", "Degree 2\n4 points per cell"]
    bars(
        axes[0],
        labels,
        [case["runs"][d]["peak_rss_kib"] / 1048576 for d in ["4", "2"]],
        [BLUE, GREEN],
        "Peak host memory",
        "Peak RSS (GiB)",
    )
    bars(
        axes[1],
        labels,
        [case["runs"][d]["wall_s"] for d in ["4", "2"]],
        [BLUE, GREEN],
        "Complete run",
        "Wall time (s), one run each",
    )
    fig.supxlabel(
        "One CPU core, identical input and solver options. All fields passed.\n"
        "A separate variable-porosity case failed the accuracy comparison; degree 4 remains the default.",
        fontsize=9,
    )
    fig.savefig(output / "quadrature.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "quadrature.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)

    vessel = report["vessel_ged"]
    runs = vessel["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    fig.suptitle(
        "Shipped 3D vessel study: 553,482 tissue cell models",
        fontsize=15,
        weight="bold",
    )
    bars(
        axes[0],
        ["CPU", "GPU"],
        [runs[r]["wall_s"] for r in ["cpu", "gpu"]],
        [BLUE, GREEN],
        "Complete run",
        "GNU wall time (s)",
    )
    ax = axes[1]
    for delta, method, label, color in [
        (-0.18, "cpu", "CPU", BLUE),
        (0.18, "gpu", "GPU", GREEN),
    ]:
        values = [runs[method]["phases_s"][phase] for phase in ["transport", "cells"]]
        rectangles = ax.bar(
            [i + delta for i in range(2)], values, width=0.34, color=color, label=label
        )
        ax.bar_label(
            rectangles, labels=[f"{v:.3g}" for v in values], padding=4, fontsize=10
        )
    ax.set_xticks([0, 1], ["Transport", "Cell integration"])
    ax.set_ylim(0, runs["cpu"]["phases_s"]["transport"] * 1.22)
    ax.set_ylabel("Phase time (s)")
    ax.set_title("Solver phases", fontsize=11, loc="left", weight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#e0e5e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(
        "First scheduled output at 5 simulated seconds. Same CPU core, one run per variant, degree 4.\n"
        "Both use pressure GAMG, transport ILU(1), KSP rtol 1e-9. All 13 arrays pass.",
        fontsize=9,
    )
    fig.savefig(output / "vessel-ged.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "vessel-ged.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT / "raw")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    report = {
        "device": read(args.raw / "device.json"),
        "coarse": read(args.raw / "coarse.json"),
        "coarse_provenance": read(args.raw / "coarse-provenance.json"),
        "quadrature": read(args.raw / "quadrature.json"),
        "quadrature_provenance": read(args.raw / "quadrature-provenance.json"),
        "vessel_ged": read(args.raw / "vessel-ged-metrics.json"),
        "vessel_ged_provenance": read(args.raw / "vessel-ged-provenance.json"),
        "initializer": initializer(args.raw),
    }
    for name, case in report["device"]["cases"].items():
        if not case["passed"]:
            raise ValueError(f"device comparison failed: {name}")
    for name in ["ilu1", "air"]:
        if not report["coarse"]["coarse"][name]["comparison"]["passed"]:
            raise ValueError(f"coarse comparison failed: {name}")
    if not report["vessel_ged"]["primary"]["passed"]:
        raise ValueError("3D vessel-coupled comparison failed")
    report["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.raw.iterdir())
        if p.is_file()
    }
    args.out.mkdir(parents=True, exist_ok=True)
    draw(report, args.out)
    (args.out / "performance.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
