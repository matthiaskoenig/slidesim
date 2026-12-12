# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pyvista"]
# ///
"""Render the 3D output of voxstrata as PNG images with pyvista, to check a mesh or a run by eye
without ParaView.

Usage (from the repository root, off screen, no display needed):

    uv run scripts/render3d.py mesh MESH_DIR FIG_DIR [--name NAME] [--only trees,porosity]
    uv run scripts/render3d.py flow RUN_DIR FIG_DIR [--mesh MESH_DIR] [--name NAME]
    uv run scripts/render3d.py fields RUN_DIR FIG_DIR [--mesh MESH_DIR] [--field ged] [--cut y]

`mesh` renders what `voxstrata mesh` writes (`cells.vtu`, `faces.vtu`, `terminals.vtu`,
`vessels.vtp`): the vessel trees, the pressure their graphs state, the tissue mesh cut open, the
cells which hold unmeshed lumen and the tagged boundary faces. `flow` and `fields` render what
`voxstrata run` writes: the Darcy pressure with streamlines of the velocity, and every field and
cell value at every output time, on a cut through the block, with one colour range over all
times so that the images of a field can be compared. With `--mesh` they draw the trees and the
terminals of that mesh directory into the picture as context.

Every figure goes to `FIG_DIR/<name>-<figure>.png`, with `--name` naming the run (the name of
the input directory by default).

The reader is this script's own: the mesher writes ASCII VTU, PETSc writes XML VTU with raw
appended data and UInt64 headers, and VTK 9.1 does not read that back (it reads neither its own
uncompressed appended data nor PETSc's), so the arrays are parsed here and handed to pyvista.
"""

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyvista as pv

DTYPES = {
    "Float64": "<f8",
    "Float32": "<f4",
    "Int32": "<i4",
    "Int64": "<i8",
    "UInt8": "u1",
    "UInt32": "<u4",
    "UInt64": "<u8",
}
PA_PER_MMHG = 133.322_387_415
TREES = [
    ("A", "A arterial", "#c2342c"),
    ("P", "P portal", "#2b6cb0"),
    ("V", "V hepatic vein", "#6b46c1"),
    ("B", "B biliary", "#2f855a"),
]
TISSUE, EDGES, OUTLINE = "#e3cdb2", "#8a7866", "#9aa5b1"
SIZE = (1600, 1100)
BAR_TITLE_GAP = 14  # pixels between a colour bar's title and its top end


# --------------------------------------------------------------------------------------- reading


def read_vtu(path: Path) -> pv.UnstructuredGrid:
    """The mesh and the arrays of a VTU file, the piece of every process merged into one grid."""
    raw = path.read_bytes()
    marker = raw.find(b"<AppendedData")
    if marker < 0:
        header, start = raw.decode(), 0
    else:
        header, start = (
            raw[:marker].decode() + "</VTKFile>",
            raw.index(b"_", marker) + 1,
        )
    root = ET.fromstring(header)
    if root.get("compressor"):
        raise SystemExit(f"{path}: compressed appended data is not read by this script")
    head = np.dtype(DTYPES[root.get("header_type", "UInt32")])

    def array(element: ET.Element) -> np.ndarray:
        dtype = np.dtype(DTYPES[element.get("type")])
        if element.get("format") == "appended":
            at = start + int(element.get("offset", "0"))
            count = int(np.frombuffer(raw, head, 1, at)[0]) // dtype.itemsize
            values = np.frombuffer(raw, dtype, count, at + head.itemsize)
        else:
            values = np.array((element.text or "").split(), dtype=dtype)
        components = int(element.get("NumberOfComponents", "1"))
        return values.reshape(-1, components) if components > 1 else values

    points, cells, types, data = [], [], [], {"PointData": {}, "CellData": {}}
    base = 0
    for piece in root.iter("Piece"):
        xyz = array(piece.find("Points/DataArray"))
        arrays = {a.get("Name"): array(a) for a in piece.find("Cells")}
        offsets = arrays["offsets"].astype(np.int64)
        sizes = np.diff(offsets, prepend=0)
        connectivity = arrays["connectivity"].astype(np.int64) + base
        cells.append(np.insert(connectivity, offsets - sizes, sizes))
        types.append(arrays["types"].astype(np.uint8))
        points.append(xyz)
        base += len(xyz)
        for kind, merged in data.items():
            element = piece.find(kind)
            for a in [] if element is None else element:
                merged.setdefault(a.get("Name"), []).append(array(a))

    grid = pv.UnstructuredGrid(
        np.concatenate(cells), np.concatenate(types), np.vstack(points).astype(float)
    )
    for kind, merged in data.items():
        target = grid.point_data if kind == "PointData" else grid.cell_data
        for name, pieces in merged.items():
            values = np.concatenate(pieces)
            if len(values) == (grid.n_points if kind == "PointData" else grid.n_cells):
                target[name] = values
    return grid


def outputs(run: Path, field: str) -> list[int]:
    """The output indices of `field` in the run directory, ascending."""
    pattern = re.compile(rf"^{re.escape(field)}_(\d+)\.vtu$")
    found = (pattern.match(p.name) for p in run.iterdir())
    return sorted(int(m.group(1)) for m in found if m)


def times(run: Path) -> list[float]:
    """The output times (s) of `summary.json`, empty when it has none."""
    path = run / "summary.json"
    if not path.is_file():
        return []
    fields = json.loads(path.read_text()).get("fields") or {}
    for summary in fields.values():
        return [float(t) for t in summary.get("times", [])]
    return []


# -------------------------------------------------------------------------------------- plotting


class Scene:
    """The block of a run, with the trees and the terminals of its mesh as context."""

    def __init__(self, directory: Path, mesh: Path | None, name: str, figures: Path):
        self.name, self.figures = name, figures
        self.mesh = mesh if mesh is not None else directory
        self.block = read_vtu(self._mesh_file("cells.vtu")).bounds
        self.middle = [0.5 * (self.block[i] + self.block[i + 1]) for i in (0, 2, 4)]
        figures.mkdir(parents=True, exist_ok=True)

    def _mesh_file(self, name: str) -> Path:
        path = self.mesh / name
        if not path.is_file():
            raise SystemExit(
                f"{path}: not found (is this the output of `voxstrata mesh`?)"
            )
        return path

    def plotter(self, title: str) -> pv.Plotter:
        p = pv.Plotter(off_screen=True, window_size=SIZE)
        p.set_background("white")
        p.add_text(title, font_size=12, color="black", position=(20, SIZE[1] - 40))
        extent = [(self.block[i + 1] - self.block[i]) / 1000.0 for i in (0, 2, 4)]
        p.add_text(
            "block {:.0f} x {:.0f} x {:.0f} mm".format(*extent),
            font_size=9,
            color="#718096",
            position=(20, SIZE[1] - 66),
        )
        return p

    def shoot(
        self, p: pv.Plotter, figure: str, zoom: float = 1.65, fit_block: bool = False
    ) -> Path:
        """Writes the figure. `fit_block` frames the block rather than everything drawn, which a
        figure of the block wants: the camera then does not depend on how far the context around
        it happens to reach."""
        p.add_mesh(
            pv.Box(bounds=self.block).extract_feature_edges(),
            color=OUTLINE,
            line_width=1,
        )
        p.add_axes(color="#4a5568", viewport=(0.83, 0.80, 1.0, 0.99))
        p.view_isometric()
        p.camera.elevation -= 10
        if fit_block:
            p.reset_camera(bounds=tuple(self.block))
            zoom = 1.15
        p.camera.zoom(zoom)
        # VTK centres the end labels of a vertical bar on its ends, so the top one reaches up into
        # the title above it: keep the title clear of it
        for scalar_bar in p.scalar_bars.values():
            scalar_bar.SetVerticalTitleSeparation(BAR_TITLE_GAP)
        path = self.figures / f"{self.name}-{figure}.png"
        p.screenshot(path)
        p.close()
        print(path)
        return path

    def cut(self, grid: pv.DataSet, axis: str) -> pv.DataSet:
        """`grid` with the half above the middle of `axis` taken away, the whole grid for `-`."""
        if axis == "-":
            return grid
        return grid.clip(normal=axis, origin=self.middle)

    def plane(self, grid: pv.DataSet, axis: str) -> pv.DataSet:
        """`grid` on the middle plane of `axis`, which hides less of the block than a cut."""
        if axis == "-":
            return grid
        return grid.slice(normal=axis, origin=self.middle)

    def trees(self) -> pv.PolyData:
        """The vessel segments as tubes of their true radius, with the pressure in mmHg."""
        poly = pv.read(self._mesh_file("vessels.vtp"))
        poly.point_data["pressure_mmHg"] = poly.point_data["pressure_Pa"] / PA_PER_MMHG
        return poly.tube(
            scalars="radius_um", absolute=True, radius_factor=500.0, n_sides=16
        )

    def terminals(self) -> pv.UnstructuredGrid:
        return read_vtu(self._mesh_file("terminals.vtu"))

    def terminal_radius(self, term: pv.DataSet) -> float:
        """A sphere large enough to see and small enough not to hide the tissue."""
        return (
            1400.0
            if term.n_points <= 100
            else (450.0 if term.n_points <= 1000 else 180.0)
        )

    def add_trees(
        self,
        p: pv.Plotter,
        opacity: float = 1.0,
        legend: bool = True,
        axis: str = "-",
        clip: bool = False,
    ) -> None:
        """The trees as tubes. `clip` keeps only what is inside the block, which is what a figure
        of the block wants: the trees reach well beyond it, and drawn whole they take half the
        frame and leave the block, which is what the figure is about, small in a corner."""
        tubes = self.cut(self.trees(), axis)
        if clip:
            tubes = tubes.clip_box(self.block, invert=False)
            if not tubes.n_cells:
                return
        for value, (_, label, color) in enumerate(TREES):
            part = tubes.threshold([value - 0.5, value + 0.5], scalars="tree")
            if part.n_cells:
                # The surface, not the grid the threshold returns: VTK renders nothing at all
                # for a smooth-shaded unstructured grid.
                p.add_mesh(
                    part.extract_surface(),
                    color=color,
                    label=label,
                    opacity=opacity,
                    smooth_shading=True,
                )
        if legend:
            p.add_legend(
                bcolor="white",
                border=True,
                size=(0.16, 0.13),
                loc="lower right",
                face=None,
            )

    def add_terminals(
        self, p: pv.Plotter, trees: tuple[int, ...] = (0, 1, 2), axis: str = "-"
    ) -> pv.DataSet:
        """The terminals as spheres, those of the half the cut took away left out."""
        term = self.terminals()
        sphere = pv.Sphere(radius=self.terminal_radius(term))
        kept = np.ones(term.n_points, dtype=bool)
        if axis != "-":
            at = "xyz".index(axis)
            kept = term.points[:, at] <= self.middle[at]
        for value in trees:
            mine = term.extract_points(
                (term.point_data["tree"] == value) & kept, adjacent_cells=False
            )
            if mine.n_points:
                p.add_mesh(
                    mine.glyph(geom=sphere, scale=False, orient=False),
                    color=TREES[value][2],
                    specular=0.3,
                )
        return term

    def inflow_seeds(self, every: int = 1) -> pv.PolyData:
        """Seed points for streamlines: the centres of the faces of the inflow terminals."""
        faces = read_vtu(self._mesh_file("faces.vtu"))
        parts = [
            faces.threshold(-1e30, scalars=name)
            for name in ("A_terminal", "P_terminal")
            if name in faces.cell_data
        ]
        points = [part.cell_centers().points for part in parts if part.n_cells]
        if not points:
            return pv.PolyData()
        return pv.PolyData(np.vstack(points)[::every])


def bar(title: str) -> dict:
    """A vertical colour bar at the right edge, clear of the legend."""
    return {
        "title": title,
        "color": "black",
        "title_font_size": 16,
        "label_font_size": 14,
        "n_labels": 5,
        "vertical": True,
        "position_x": 0.88,
        "position_y": 0.22,
        "height": 0.56,
        "width": 0.04,
    }


# ------------------------------------------------------------------------------- mesh figures


def figure_trees(scene: Scene) -> None:
    p = scene.plotter(
        f"{scene.name}: the vessel trees, tubes at the true radius, "
        "spheres at the terminals"
    )
    scene.add_trees(p)
    scene.add_terminals(p)
    scene.shoot(p, "trees")


def figure_pressure(scene: Scene) -> None:
    tubes = scene.trees()
    p = scene.plotter(
        f"{scene.name}: the pressure the graphs state, along the trees and at the "
        "terminals"
    )
    p.add_mesh(
        tubes,
        scalars="pressure_mmHg",
        cmap="turbo",
        log_scale=True,
        nan_color="#cccccc",
        scalar_bar_args=bar("pressure (mmHg, log)"),
    )
    term = scene.terminals()
    term.point_data["pressure_mmHg"] = term.point_data["pressure_Pa"] / PA_PER_MMHG
    p.add_mesh(
        term.glyph(
            geom=pv.Sphere(radius=scene.terminal_radius(term)),
            scale=False,
            orient=False,
        ),
        scalars="pressure_mmHg",
        cmap="turbo",
        log_scale=True,
        show_scalar_bar=False,
        clim=tubes.get_data_range("pressure_mmHg"),
    )
    scene.shoot(p, "pressure")


def figure_mesh(scene: Scene, axis: str = "y") -> None:
    cells = read_vtu(scene.mesh / "cells.vtu")
    p = scene.plotter(
        f"{scene.name}: the tissue mesh, {cells.n_cells:,} tetrahedra, cut at "
        f"{axis} = {scene.middle['xyz'.index(axis)] / 1000:.0f} mm"
    )
    p.add_mesh(
        scene.cut(cells, axis),
        color=TISSUE,
        show_edges=True,
        edge_color=EDGES,
        line_width=1,
    )
    scene.add_trees(p, opacity=0.35, clip=True)
    scene.shoot(p, "mesh", fit_block=True)


def figure_cut(scene: Scene) -> None:
    """One quarter of the block taken out, so that the carved walls show from inside."""
    cells = read_vtu(scene.mesh / "cells.vtu")
    x0, x1, y0, y1, z0, z1 = scene.block
    quadrant = (
        0.5 * (x0 + x1),
        x1 + 1.0,
        0.5 * (y0 + y1),
        y1 + 1.0,
        z0 - 1.0,
        z1 + 1.0,
    )
    faces = read_vtu(scene.mesh / "faces.vtu")
    walls = [
        (name, color)
        for name, color in (("vessel_wall", "#dd6b20"), ("bile_wall", "#2f855a"))
        if name in faces.cell_data and faces.threshold(-1e30, scalars=name).n_cells
    ]
    beads = any(
        name in faces.cell_data and faces.threshold(-1e30, scalars=name).n_cells
        for name in ("A_terminal", "P_terminal", "V_terminal")
    )
    if walls:
        what = "so the carved lumina show on the cut"
    elif beads:
        what = "where no vessel lumen is carved and the terminal beads are the small cavities"
    else:
        what = "nothing is carved, so the cut is tissue at one size"
    p = scene.plotter(f"{scene.name}: the mesh with one quarter taken out, {what}")
    p.add_mesh(
        cells.clip_box(bounds=quadrant, invert=True),
        color=TISSUE,
        show_edges=True,
        edge_color=EDGES,
        line_width=1,
    )
    for name, color in walls:
        wall = faces.threshold(-1e30, scalars=name).clip_box(
            bounds=quadrant, invert=True
        )
        if wall.n_cells:
            p.add_mesh(wall, color=color)
    scene.shoot(p, "cut", zoom=1.7)


def figure_porosity(scene: Scene) -> None:
    """The cells which hold lumen the mesh did not carve, by how much of them it fills."""
    cells = read_vtu(scene.mesh / "cells.vtu")
    if "porosity" not in cells.cell_data:
        print("no porosity in cells.vtu: nothing to render")
        return
    holding = cells.threshold(value=(0.0, 1.0 - 1e-9), scalars="porosity")
    holding.cell_data["lumen_fraction"] = 1.0 - holding.cell_data["porosity"]
    p = scene.plotter(
        f"{scene.name}: the {holding.n_cells:,} cells which hold unmeshed lumen, "
        "by the fraction of the cell it fills"
    )
    p.add_mesh(
        holding,
        scalars="lumen_fraction",
        cmap="inferno_r",
        clim=(0.0, 1.0),
        scalar_bar_args=bar("lumen fraction"),
    )
    scene.shoot(p, "porosity")


def figure_faces(scene: Scene, axis: str = "y") -> None:
    faces = read_vtu(scene.mesh / "faces.vtu")
    p = scene.plotter(
        f"{scene.name}: the tagged boundary faces, the faces of the block cut at "
        f"{axis} = {scene.middle['xyz'.index(axis)] / 1000:.0f} mm"
    )
    palette = {
        "A_terminal": "#c2342c",
        "P_terminal": "#2b6cb0",
        "V_terminal": "#6b46c1",
        "vessel_wall": "#dd6b20",
        "bile_wall": "#2f855a",
    }
    shown = False
    for name, color in palette.items():
        part = faces.threshold(-1e30, scalars=name) if name in faces.cell_data else None
        if part is not None and part.n_cells:
            p.add_mesh(part, color=color, label=f"{name} ({part.n_cells} faces)")
            shown = True
    if "block" in faces.cell_data:
        block = scene.cut(faces.threshold(-1e30, scalars="block"), axis)
        if block.n_cells:
            p.add_mesh(block, color="#cbd5e0", opacity=0.25, label="block")
            shown = True
    if shown:
        p.add_legend(
            bcolor="white", border=True, size=(0.24, 0.15), loc="lower left", face=None
        )
    scene.shoot(p, "faces", zoom=1.55)


MESH_FIGURES = {
    "trees": figure_trees,
    "pressure": figure_pressure,
    "mesh": figure_mesh,
    "cut": figure_cut,
    "porosity": figure_porosity,
    "faces": figure_faces,
}


# -------------------------------------------------------------------------------- run figures


def figure_flow(scene: Scene, run: Path, axis: str, seed_every: int = 40) -> None:
    """The Darcy pressure on a cut, with streamlines of the velocity from the terminals."""
    pressure = read_vtu(run / "pressure.vtu")
    name = pressure.point_data.keys()[0]
    pressure.point_data["pressure_mmHg"] = pressure.point_data[name] / PA_PER_MMHG
    where = (
        "the whole block"
        if axis == "-"
        else f"the plane {axis} = {scene.middle['xyz'.index(axis)] / 1000:.0f} mm"
    )
    p = scene.plotter(
        f"{scene.name}: the Darcy pressure of the run on {where}, with "
        "streamlines of the velocity from the inflow terminals"
    )
    p.add_mesh(
        scene.plane(pressure, axis),
        scalars="pressure_mmHg",
        cmap="coolwarm",
        scalar_bar_args=bar("pressure (mmHg)"),
    )
    velocity = read_vtu(run / "velocity.vtu")
    vectors = velocity.point_data.keys()[0]
    velocity.point_data["velocity_um_s"] = velocity.point_data[vectors]
    velocity.set_active_vectors("velocity_um_s")
    # The terminals are carved out, so their points lie in no cell: the faces of the mesh around
    # them are where a streamline can start.
    seeds = scene.inflow_seeds(every=max(1, seed_every))
    # `max_length` is in um and bounds the line, not the time: 1 m is far past a block of
    # 100 mm, so what ends a line is the border, a terminal or `max_steps`.
    lines = (
        velocity.streamlines_from_source(
            seeds,
            vectors="velocity_um_s",
            integration_direction="forward",
            max_length=1.0e6,
            max_steps=4000,
            initial_step_length=0.2,
            terminal_speed=1.0e-14,
        )
        if seeds.n_points
        else pv.PolyData()
    )
    if lines.n_points:
        lines.point_data["speed_um_s"] = np.linalg.norm(
            lines.point_data["velocity_um_s"], axis=1
        )
        p.add_mesh(
            lines.tube(radius=350.0),
            scalars="speed_um_s",
            cmap="viridis",
            log_scale=True,
            scalar_bar_args=bar("speed (um/s, log)") | {"position_x": 0.06},
        )
    else:
        print("no streamline started at the inflow terminals")
    scene.add_terminals(p)
    scene.shoot(p, "flow", zoom=1.0)


def figure_field(scene: Scene, run: Path, field: str, axis: str, contours: int) -> None:
    """One image per output time of `field`: the cut, one colour range over all the times."""
    indices = outputs(run, field)
    if not indices:
        print(f"no output of the field {field} in {run}")
        return
    when = times(run)
    low, high = np.inf, -np.inf
    grids = {}
    for index in indices:
        grid = read_vtu(run / f"{field}_{index}.vtu")
        name = grid.point_data.keys()[0]
        grid.point_data[field] = grid.point_data[name]
        grids[index] = grid
        values = grid.point_data[field]
        low, high = (
            min(low, float(np.nanmin(values))),
            max(high, float(np.nanmax(values))),
        )
    clim = (low, high if high > low else low + 1.0e-12)
    for index, grid in grids.items():
        label = f"t = {when[index]:.0f} s" if index < len(when) else f"output {index}"
        p = scene.plotter(
            f"{scene.name}: the field {field} (mM) at {label}, cut at "
            f"{axis} = {scene.middle['xyz'.index(axis)] / 1000:.0f} mm"
        )
        p.add_mesh(
            scene.cut(grid, axis),
            scalars=field,
            cmap="YlOrRd",
            clim=clim,
            scalar_bar_args=bar(f"{field} (mM)"),
        )
        if contours and high > low:
            levels = np.linspace(low, high, contours + 2)[1:-1]
            # On the whole block, not the cut: the isosurfaces then stand in the half the
            # cut took away, where nothing hides them.
            surface = grid.contour(isosurfaces=levels.tolist(), scalars=field)
            if surface.n_points:
                p.add_mesh(
                    surface, color="#2d3748", opacity=0.22, show_scalar_bar=False
                )
        scene.add_trees(p, opacity=0.15, legend=False, clip=True)
        scene.shoot(p, f"{field}-{index}", fit_block=True)


def figure_cells(scene: Scene, run: Path, values: list[str], axis: str) -> None:
    """One image per output time and cell value, on the cut, one colour range over the times.

    `values` names the cell arrays of `cells_<index>.vtu`; `["all"]` takes every one of them.
    """
    indices = outputs(run, "cells")
    if not indices:
        print(f"no cell output in {run}")
        return
    when = times(run)
    grids = {index: read_vtu(run / f"cells_{index}.vtu") for index in indices}
    if values == ["all"]:
        values = [
            name for name in next(iter(grids.values())).cell_data if name != "Rank"
        ]
    names = values
    for name in names:
        ranges = [
            grid.get_data_range(name)
            for grid in grids.values()
            if name in grid.cell_data
        ]
        if not ranges:
            print(f"no cell value {name} in {run}")
            continue
        low = float(min(r[0] for r in ranges))
        high = float(max(r[1] for r in ranges))
        for index, grid in grids.items():
            if name not in grid.cell_data:
                continue
            label = (
                f"t = {when[index]:.0f} s" if index < len(when) else f"output {index}"
            )
            p = scene.plotter(
                f"{scene.name}: the cell value {name} at {label}, cut at "
                f"{axis} = {scene.middle['xyz'.index(axis)] / 1000:.0f} mm"
            )
            cut = scene.cut(grid, axis)
            # The cells without a value are dropped rather than given a transparent colour:
            # VTK calls the whole actor translucent as soon as one entry of its colour table
            # is, and the cut then shows every element behind it instead of its own face.
            keep = np.flatnonzero(
                np.isfinite(np.asarray(cut.cell_data[name], dtype=float))
            )
            p.add_mesh(
                cut if keep.size == cut.n_cells else cut.extract_cells(keep),
                scalars=name,
                cmap="YlGnBu",
                clim=(low, high if high > low else low + 1.0e-12),
                scalar_bar_args=bar(name),
            )
            scene.add_trees(p, opacity=0.15, legend=False, clip=True)
            scene.shoot(p, f"cells-{name}-{index}", fit_block=True)


# ------------------------------------------------------------------------------------------ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("mesh", "flow", "fields"))
    parser.add_argument(
        "directory", type=Path, help="the output of `voxstrata mesh` or `run`"
    )
    parser.add_argument("figures", type=Path, help="where the PNG files go")
    parser.add_argument(
        "--mesh", type=Path, help="the mesh directory of a run (for the trees)"
    )
    parser.add_argument(
        "--name", help="the name of the run in the file names and the titles"
    )
    parser.add_argument(
        "--only",
        help="the mesh figures to render, comma separated: " + ", ".join(MESH_FIGURES),
    )
    parser.add_argument(
        "--field",
        action="append",
        default=[],
        help="a field to render (every field of the run by default)",
    )
    parser.add_argument(
        "--cells",
        default="",
        help="the cell values to render, comma separated, or all; none by default",
    )
    parser.add_argument(
        "--cut",
        default="y",
        choices=("x", "y", "z", "-"),
        help="the axis to cut the block on, - for no cut (default y)",
    )
    parser.add_argument(
        "--seed-every",
        type=int,
        default=40,
        help="take every Nth face of the inflow terminals as a streamline seed",
    )
    parser.add_argument(
        "--contours",
        type=int,
        default=0,
        help="isosurfaces of a field to draw into its images (default 0)",
    )
    args = parser.parse_args()

    pv.OFF_SCREEN = True
    # pyvista up to 0.45 renders through an X server and brings its own; 0.46 dropped
    # `start_xvfb` and falls back to OSMesa on a machine with no display, with a warning.
    if not os.environ.get("DISPLAY") and hasattr(pv, "start_xvfb"):
        pv.start_xvfb(wait=0.2)
    name = args.name or args.directory.resolve().name
    scene = Scene(args.directory, args.mesh, name, args.figures)

    if args.what == "mesh":
        only = args.only.split(",") if args.only else list(MESH_FIGURES)
        for figure in only:
            if figure not in MESH_FIGURES:
                raise SystemExit(
                    f"unknown figure {figure}: one of {', '.join(MESH_FIGURES)}"
                )
            MESH_FIGURES[figure](scene)
        return

    if args.what == "flow":
        figure_flow(scene, args.directory, args.cut, args.seed_every)
        return

    fields = args.field or sorted(
        set(
            json.loads((args.directory / "summary.json").read_text()).get("fields")
            or {}
        )
    )
    for field in fields:
        figure_field(scene, args.directory, field, args.cut, args.contours)
    if args.cells:
        figure_cells(scene, args.directory, args.cells.split(","), args.cut)


if __name__ == "__main__":
    main()
