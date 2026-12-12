#!/usr/bin/env python3
"""Plot completed voxstrata benchmark cases from one or more performance.py run trees."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "docs/results/2026-12-performance"
CASE_LABELS = {
    "pde_r2": "PDE · refinement 2",
    "pde_r3": "PDE · refinement 3",
    "quick": "Coupled · 1 lobule",
    "ring": "Coupled · 7 lobules",
    "large": "Coupled · 37 lobules",
    "stiff": "Coupled · 10× metabolism",
    "pde_3d": "3D · perfused tissue",
    "prism": "3D · coupled prism",
    "vessels": "3D · vessel tracer",
    "vessel_cells": "3D · vessel gadoxetate",
}
STYLES = {
    "optimized": ("Optimized CPU", "#006e59", "o"),
    "gpu_cells": ("GPU cells", "#2f66ad", "s"),
    "gpu_algebra": ("GPU algebra", "#bd5619", "^"),
    "gpu_combined": ("GPU cells + algebra", "#835094", "D"),
}


def read(path):
    return json.loads(path.read_text())


def comparisons(runs, case, variant, count):
    reps = []
    arrays = {}
    for rep in range(1, count + 1):
        path = runs / f"{case}-{variant}-{rep}" / "comparison.json"
        if not path.is_file():
            reps.append(None)
            continue
        result = read(path)
        reps.append(result["passed"])
        for name, metrics in result.get("arrays", {}).items():
            summary = arrays.setdefault(name, {"passed": 0, "max_scaled_linf": None})
            summary["passed"] += int(metrics["passed"])
            value = metrics["scaled_linf"]
            if value is not None:
                previous = summary["max_scaled_linf"]
                summary["max_scaled_linf"] = (
                    value if previous is None else max(value, previous)
                )
    status = "failed" if False in reps else "incomplete" if None in reps else "passed"
    return {"status": status, "rep_passed": reps, "arrays": arrays}


def collect(paths):
    cases = {}
    sources = []
    for path in paths:
        config = read(path / "config.json")
        source = path.parent.name if path.name == "runs" else path.name
        complete = []
        for median_file in sorted(path.glob("*-medians.json")):
            case = median_file.name.removesuffix("-medians.json")
            if case in cases:
                raise ValueError(
                    f"{case} occurs in multiple inputs; report distinct campaigns separately"
                )
            medians = read(median_file)
            baseline = medians["baseline"]
            variants = {}
            for variant, metrics in medians.items():
                n = metrics["repetitions"]
                if n != config["repeats"] or n < 1:
                    raise ValueError(
                        f"{median_file}: unexpected repetition count for {variant}"
                    )
                if variant != "baseline" and variant not in STYLES:
                    raise ValueError(f"{median_file}: unknown variant {variant}")
                ratios = {
                    "wall_speedup": baseline["wall_s"] / metrics["wall_s"],
                    "transport_speedup": baseline["phases_s"]["transport"]
                    / metrics["phases_s"]["transport"],
                    "host_rss_ratio": baseline["peak_rss_kib"]
                    / metrics["peak_rss_kib"],
                }
                variants[variant] = {"metrics": metrics, "ratios": ratios}
                if variant != "baseline":
                    variants[variant]["comparison"] = comparisons(
                        path, case, variant, n
                    )
            cases[case] = {
                "source": source,
                "repetitions": config["repeats"],
                "variants": variants,
            }
            complete.append(case)
        sources.append(
            {
                "name": source,
                "host": config["host"],
                "cpu": config["cpu"],
                "requested": config["cases"],
                "completed": complete,
                "without_medians": sorted(set(config["cases"]) - set(complete)),
                "configuration": config,
            }
        )
    if not cases:
        raise ValueError("none of the inputs contains completed case medians")
    return {"sources": sources, "cases": cases}


def draw(report, output):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#aab2b8",
            # the salt of the records' SVGs, which stay byte-reproducible
            "svg.hashsalt": "slidesim-performance",  # voxstrata-rename: keep
        }
    )
    groups = sorted(
        report["cases"],
        key=lambda k: (list(CASE_LABELS).index(k) if k in CASE_LABELS else 99, k),
    )
    variants = [
        v for v in STYLES if any(v in report["cases"][g]["variants"] for g in groups)
    ]
    fig, axes = plt.subplots(
        1, 3, sharey=True, figsize=(11.2, 2.45 + 0.88 * len(groups))
    )
    fig.subplots_adjust(left=0.22, right=0.985, top=0.76, bottom=0.17, wspace=0.18)
    handles = []
    for variant in variants:
        label, color, marker = STYLES[variant]
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle="none",
                markersize=7,
                label=label,
            )
        )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.21, 0.92),
        ncol=4,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    fig.text(
        0.018,
        0.96,
        "Performance relative to baseline CPU",
        fontsize=16,
        weight="bold",
        va="top",
    )
    for ax, metric, title in zip(
        axes,
        ("transport_speedup", "wall_speedup", "host_rss_ratio"),
        ("Transport speedup", "End-to-end speedup", "Peak host RSS ratio"),
    ):
        values = [1.0]
        for i, case in enumerate(groups):
            data = report["cases"][case]["variants"]
            for j, variant in enumerate(variants):
                if variant not in data:
                    continue
                _, color, marker = STYLES[variant]
                ratio = data[variant]["ratios"][metric]
                values.append(ratio)
                offset = 0.17 * (j - (len(variants) - 1) / 2)
                ax.scatter(
                    ratio, i + offset, color=color, marker=marker, s=43, zorder=3
                )
        low = min(0.78, min(values) / 1.15)
        high = max(1.3, max(values) * 1.15)
        ax.set_xscale("log", base=2)
        ax.set_xlim(low, high)
        step = 0.5 if math.log2(high / low) < 3 else 1
        ticks = [
            2 ** (i * step)
            for i in range(
                math.ceil(math.log2(low) / step), math.floor(math.log2(high) / step) + 1
            )
        ]
        if len(ticks) < 3:
            ticks = sorted(
                {1.0, *[x for x in (0.8, 0.9, 1.1, 1.25, 1.5) if low <= x <= high]}
            )
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}×"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(1, color="#687984", linewidth=1.2, linestyle="--")
        ax.grid(axis="x", color="#dce0e3", linewidth=0.6)
        for i in range(len(groups) - 1):
            ax.axhline(i + 0.5, color="#dce0e3", linewidth=0.6)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.set_title(title, fontsize=11, weight="bold", loc="left")
    axes[0].set_yticks(
        range(len(groups)),
        [
            f"{CASE_LABELS.get(g, g)}\nn = {report['cases'][g]['repetitions']}"
            for g in groups
        ],
    )
    axes[0].set_ylim(len(groups) - 0.5, -0.5)
    fig.text(
        0.018,
        0.035,
        "Ratios use baseline median / variant median. Above 1× means faster or lower host memory. GPU device memory is separate.",
        fontsize=9,
        color="#394957",
    )
    fig.savefig(
        output / "performance.png", dpi=180, bbox_inches="tight", pad_inches=0.15
    )
    fig.savefig(
        output / "performance.svg",
        bbox_inches="tight",
        pad_inches=0.15,
        metadata={"Date": None},
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        action="append",
        required=True,
        help="performance.py runs directory (repeat for non-overlapping cases)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = collect(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    draw(report, args.out)
    (args.out / "performance.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
