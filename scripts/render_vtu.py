# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Render the `.vtu` output of `voxstrata run` as PNG images, for checking results by eye
without ParaView.

Usage (from the repository root):

    uv run scripts/render_vtu.py OUT_DIR PNG_DIR [--field oxygen] [--reference REF_DIR]
                                 [--slice AXIS=POS]

For every `<field>_<index>.vtu` of OUT_DIR it writes `PNG_DIR/<field>_<index>.png`: the field
(Gouraud shaded, one color range for all output times, the time from `OUT_DIR/summary.json`).
It also writes `<field>_mesh.png` (the mesh of the last output, whole and zoomed in at the
largest value) and `<field>_ranks.png` (the process of each cell, from the `Rank` cell data).
With `--reference REF_DIR` (the output of another run of the same study, for example on one
process), it writes `<field>_<index>_difference.png` (this run minus the reference, matched by
point coordinates) and prints the largest difference.

The reader handles what PETSc's VTK viewer writes: XML `UnstructuredGrid`, one piece per
process, raw appended data with UInt64 headers, triangles (2D runs) or tetrahedra (3D runs).
A 3D run is rendered on a plane: `--slice AXIS=POS` (AXIS one of x, y, z, POS in um, default
`z` at mid-height of the mesh) cuts the tetrahedra (the fields are linear on each of them, so
the cut is exact; a vertex within a millionth of the mesh's extent of the plane counts as on it,
as in the viewer), and every picture is of that cut, in its in-plane coordinates (x, y for
z; y, z for x; x, z for y) and named after it (`<field>_<index>_z150.png`). `--slice` on a 2D
run is refused. A plane outside the bounds of the mesh is an error naming them.
"""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

DTYPES = {
    "Float64": "<f8",
    "Float32": "<f4",
    "Int32": "<i4",
    "Int64": "<i8",
    "UInt8": "u1",
}
VTK_TRIANGLE = 5
VTK_TETRA = 10


def read_vtu(path: Path) -> tuple:
    """`(points (n, 3), cells (m, k), types (m,), point_data, cell_data)` of all pieces, merged:
    the cells are triangles (k = 3) or tetrahedra (k = 4) over the merged points."""
    raw = path.read_bytes()
    marker = raw.index(b"<AppendedData")
    start = raw.index(b"_", marker) + 1
    header = raw[:marker].decode() + "</VTKFile>"
    root = ET.fromstring(header)
    assert root.get("header_type") == "UInt64", root.attrib

    def array(element) -> np.ndarray:
        offset = start + int(element.get("offset"))
        size = int(np.frombuffer(raw, "<u8", 1, offset)[0])
        values = np.frombuffer(
            raw,
            DTYPES[element.get("type")],
            offset=offset + 8,
            count=size // np.dtype(DTYPES[element.get("type")]).itemsize,
        )
        components = int(element.get("NumberOfComponents", "1"))
        return values.reshape(-1, components) if components > 1 else values

    points, connectivity, all_types, point_data, cell_data = [], [], [], {}, {}
    base, width = 0, None
    for piece in root.iter("Piece"):
        xyz = array(piece.find("Points/DataArray"))
        cells = {a.get("Name"): array(a) for a in piece.find("Cells")}
        types = cells["types"]
        corners = {VTK_TRIANGLE: 3, VTK_TETRA: 4}
        assert len(set(types)) <= 1 and (len(types) == 0 or types[0] in corners), (
            f"triangles or tetrahedra only, got VTK types {sorted(set(types))}"
        )
        if len(types):
            k = corners[int(types[0])]
            assert width in (None, k), "triangles and tetrahedra in one mesh"
            width = k
            assert np.all(np.diff(cells["offsets"], prepend=0) == k)
        points.append(
            xyz if xyz.shape[1] == 3 else np.hstack([xyz, np.zeros((len(xyz), 1))])
        )
        connectivity.append(cells["connectivity"].reshape(-1, width or 3) + base)
        all_types.append(types)
        base += len(xyz)
        for kind, data in (("PointData", point_data), ("CellData", cell_data)):
            element = piece.find(kind)
            for a in element if element is not None else []:
                data.setdefault(a.get("Name"), []).append(array(a))
    return (
        np.concatenate(points),
        np.concatenate(connectivity),
        np.concatenate(all_types),
        {k: np.concatenate(v) for k, v in point_data.items()},
        {k: np.concatenate(v) for k, v in cell_data.items()},
    )


def interpolate(weights: np.ndarray, data: np.ndarray) -> np.ndarray:
    """The values of `data` (per point of the mesh) at the points `(a, b, t)` of a slice."""
    a, b, t = (
        weights[:, 0].astype(np.int64),
        weights[:, 1].astype(np.int64),
        weights[:, 2],
    )
    return (1.0 - t) * data[a] + t * data[b]


# A vertex within this share of the mesh's extent on the axis lies on the plane, as in the
# viewer (viewer/src/slice/slice.ts `PLANE_TOL`): the faces of a mesher's slab, whose coordinates
# differ in the last digits, are drawn as faces.
PLANE_TOL = 1e-6


def _slice(points: np.ndarray, tets: np.ndarray, axis: str, pos: float):
    """`slice_tets` and the tetrahedron each triangle comes from."""
    k = "xyz".index(axis)
    keep = [i for i in range(3) if i != k]
    # 64-bit indices: the keys of the edges below, a * n + b, exceed Int32 (the type of PETSc's
    # connectivity) beyond 46,341 points
    tets = np.asarray(tets, np.int64)
    s = points[tets, k] - pos  # (m, 4) signed distance of the vertices to the plane
    extent = points[:, k].max() - points[:, k].min() if len(points) else 0.0
    s[np.abs(s) <= PLANE_TOL * extent] = 0.0
    sign = np.sign(s).astype(np.int8)
    zeros = (sign == 0).sum(axis=1)
    negatives = (sign < 0).sum(axis=1)
    positives = (sign > 0).sum(axis=1)
    # the points of the cut: the vertices on the plane and the edges from one side to the
    # other; 3 of them make a triangle, 4 (two vertices on each side) a quadrilateral. Fewer
    # is a vertex or an edge touching the plane, an all-on-plane tetrahedron has no volume.
    count = zeros + negatives * positives
    triangle = (count == 3) & (zeros < 4)
    quad = (count == 4) & (zeros == 0)

    edges = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    # slots 0-3: the vertices; 4-9: the edges
    valid = np.concatenate(
        [
            sign == 0,
            sign[:, edges[:, 0]] * sign[:, edges[:, 1]] < 0,
        ],
        axis=1,
    )
    slot_a = np.concatenate([tets, tets[:, edges[:, 0]]], axis=1)
    slot_b = np.concatenate([tets, tets[:, edges[:, 1]]], axis=1)

    # a triangle: its first 3 valid slots
    tri_tets = np.flatnonzero(triangle)
    order = np.argsort(~valid[tri_tets], axis=1, kind="stable")[:, :3]
    tri_a = np.take_along_axis(slot_a[tri_tets], order, axis=1)
    tri_b = np.take_along_axis(slot_b[tri_tets], order, axis=1)
    # a quadrilateral, negatives first: n1 n2 p1 p2, the cycle n1p1 n1p2 n2p2 n2p1
    quad_tets = np.flatnonzero(quad)
    local = np.argsort(sign[quad_tets], axis=1, kind="stable")
    ordered = np.take_along_axis(tets[quad_tets], local, axis=1)
    cycle_a = ordered[:, [0, 0, 1, 1]]
    cycle_b = ordered[:, [2, 3, 3, 2]]
    n_tri = len(tri_tets)

    # the points, each edge (a, b) and vertex (v, v) once
    n = len(points)
    keys = np.concatenate(
        [
            (np.minimum(x, y) * n + np.maximum(x, y)).ravel()
            for x, y in ((tri_a, tri_b), (cycle_a, cycle_b))
        ]
    )
    unique, inverse = np.unique(keys, return_inverse=True)
    a, b = unique // n, unique % n
    # each edge from its lexicographically first end (x, then y, then z), not its lower index:
    # its point is then the same to the bit however the points are numbered (another process
    # count), which `render_difference` relies on
    first = points[a]
    second = points[b]
    flip = np.zeros(len(a), bool)
    decided = np.zeros(len(a), bool)
    for c in range(3):
        flip |= ~decided & (second[:, c] < first[:, c])
        decided |= second[:, c] != first[:, c]
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    span = points[b, k] - points[a, k]
    t = np.where(a == b, 0.0, (pos - points[a, k]) / np.where(a == b, 1.0, span))
    weights = np.stack([a.astype(float), b.astype(float), t], axis=1)
    cut = (1.0 - t)[:, None] * points[a][:, keep] + t[:, None] * points[b][:, keep]

    tri_ids = inverse[: 3 * n_tri].reshape(-1, 3)
    quad_ids = inverse[3 * n_tri :].reshape(-1, 4)
    triangles = np.concatenate(
        [tri_ids, quad_ids[:, [0, 1, 2]], quad_ids[:, [0, 2, 3]]]
    )
    source = np.concatenate([tri_tets, quad_tets, quad_tets])
    # a face on the plane belongs to the tetrahedra on both sides: keep it once
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    first.sort()
    return cut, triangles[first], weights, source[first]


def slice_tets(points: np.ndarray, tets: np.ndarray, axis: str, pos: float) -> tuple:
    """Cut the tetrahedra by the plane `axis = pos` (axis one of x, y, z).

    Returns `(xy (p, 2), triangles (q, 3), weights (p, 3))`: the in-plane coordinates of the
    cut (x, y for z; y, z for x; x, z for y), its triangles (a plane through a vertex, an
    edge or a face of the mesh gives no repeated or empty triangle) and for each point
    `(a, b, t)`, the point on the edge `a-b` of the mesh at `(1 - t) a + t b` (`a = b` for a
    vertex on the plane, `a` the end first in x, then y, then z): a field linear on the
    tetrahedra is `interpolate(weights, field)`. A vertex within `PLANE_TOL` of the mesh's
    extent on `axis` counts as on the plane. The triangles' orientation (clockwise or
    counterclockwise in the plane) is arbitrary."""
    xy, triangles, weights, _ = _slice(points, tets, axis, pos)
    return xy, triangles, weights


def check_plane(points: np.ndarray, axis: str, pos: float) -> None:
    low, high = points[:, "xyz".index(axis)].min(), points[:, "xyz".index(axis)].max()
    if not low <= pos <= high:
        raise ValueError(
            f"slice {axis}={pos:g} is outside the bounds of the mesh: "
            f"{axis} in [{low:g}, {high:g}] um"
        )


def load(path: Path, plane: tuple[str, float | None] | None) -> dict:
    """A mesh to draw: `points` (n, 2), `triangles`, `point_data`, `cell_data` and the axis
    labels. A mesh of tetrahedra is cut by `plane` first (`None`: z at mid-height)."""
    points, cells, _types, point_data, cell_data = read_vtu(path)
    if cells.shape[1] == 3:
        if plane is not None:
            raise SystemExit("--slice needs a 3D mesh")
        return {
            "points": points[:, :2],
            "triangles": cells,
            "point_data": point_data,
            "cell_data": cell_data,
            "labels": ("x (um)", "y (um)"),
            "slice": "",
        }
    axis, pos = plane or ("z", None)
    if pos is None:
        k = "xyz".index(axis)
        pos = (points[:, k].min() + points[:, k].max()) / 2.0
    try:
        check_plane(points, axis, pos)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    xy, triangles, weights, source = _slice(points, cells, axis, pos)
    labels = tuple(f"{c} (um)" for c in "xyz" if c != axis)
    return {
        "points": xy,
        "triangles": triangles,
        "point_data": {k: interpolate(weights, v) for k, v in point_data.items()},
        "cell_data": {k: v[source] for k, v in cell_data.items()},
        "labels": labels,
        "slice": f"{axis}{pos:g}",
    }


def file_index(path: Path) -> int:
    """The output index of `<field>_<index>.vtu`."""
    return int(re.search(r"_(\d+)\.vtu$", path.name).group(1))


def output_time(path: Path, times: list[float] | None) -> float | None:
    """The time of the output file `path`: the output time of its index in `times` (those of
    `summary.json`), `None` without them."""
    index = file_index(path)
    return times[index] if times is not None and index < len(times) else None


def values(mesh: dict, field: str) -> tuple[str, np.ndarray]:
    """The point data of `field` (named `<field>.<unit>` by voxstrata) and its unit."""
    for name, data in mesh["point_data"].items():
        if name.split(".")[0] == field:
            return name.partition(".")[2], data
    raise KeyError(f"no point data of {field!r}: {list(mesh['point_data'])}")


def triangulation(mesh: dict) -> mtri.Triangulation:
    return mtri.Triangulation(
        mesh["points"][:, 0], mesh["points"][:, 1], mesh["triangles"]
    )


def frame(ax, mesh: dict, title: str) -> None:
    ax.set_aspect("equal")
    ax.set_xlabel(mesh["labels"][0])
    ax.set_ylabel(mesh["labels"][1])
    ax.set_title(f"{title} [{mesh['slice']}]" if mesh["slice"] else title)


def render_field(
    mesh: dict, field: str, time: float | None, vmax: float, png: Path
) -> None:
    unit, u = values(mesh, field)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    shaded = ax.tripcolor(
        triangulation(mesh), u, shading="gouraud", cmap="viridis", vmin=0.0, vmax=vmax
    )
    fig.colorbar(shaded, ax=ax, label=f"{field} ({unit})")
    when = "" if time is None else f" at t = {time:g} s"
    frame(ax, mesh, f"{field}{when}: min {u.min():.4g}, max {u.max():.4g} {unit}")
    fig.savefig(png, dpi=150)
    plt.close(fig)


def render_mesh(mesh: dict, field: str, png: Path) -> None:
    unit, u = values(mesh, field)
    tri = triangulation(mesh)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    x, y = mesh["points"][np.argmax(u)]
    for ax, zoom in zip(axes, (None, 30.0)):
        shaded = ax.tripcolor(tri, u, shading="gouraud", cmap="viridis", vmin=0.0)
        ax.triplot(
            tri, color="white", linewidth=0.2 if zoom is None else 0.6, alpha=0.7
        )
        if zoom is not None:
            ax.set_xlim(x - zoom, x + zoom)
            ax.set_ylim(y - zoom, y + zoom)
        frame(
            ax,
            mesh,
            f"mesh ({len(mesh['triangles'])} cells)"
            if zoom is None
            else f"zoomed in at ({x:.0f}, {y:.0f}) um",
        )
    fig.colorbar(shaded, ax=axes, label=f"{field} ({unit})")
    fig.savefig(png, dpi=150)
    plt.close(fig)


def render_ranks(mesh: dict, png: Path) -> None:
    ranks = mesh["cell_data"]["Rank"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    count = int(ranks.max()) + 1
    shaded = ax.tripcolor(
        triangulation(mesh),
        facecolors=ranks.astype(float),
        cmap=plt.get_cmap("tab10", count),
        vmin=-0.5,
        vmax=count - 0.5,
    )
    fig.colorbar(shaded, ax=ax, label="process", ticks=range(count))
    frame(ax, mesh, f"partition over {count} process{'' if count == 1 else 'es'}")
    fig.savefig(png, dpi=150)
    plt.close(fig)


def render_difference(mesh: dict, reference: dict, field: str, png: Path) -> float:
    unit, u = values(mesh, field)
    _, r = values(reference, field)
    # Points shared by pieces appear once per piece: match by coordinates.
    lookup = {tuple(np.round(p, 9)): v for p, v in zip(reference["points"], r)}
    difference = np.array(
        [v - lookup[tuple(np.round(p, 9))] for p, v in zip(mesh["points"], u)]
    )
    largest = float(np.abs(difference).max())
    fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    bound = max(largest, 1e-300)
    shaded = ax.tripcolor(
        triangulation(mesh),
        difference,
        shading="gouraud",
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
    )
    fig.colorbar(shaded, ax=ax, label=f"difference ({unit})")
    frame(ax, mesh, f"{field} minus reference: max |difference| {largest:.2e} {unit}")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return largest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("png_dir", type=Path)
    parser.add_argument("--field", default="oxygen")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--slice",
        metavar="AXIS=POS",
        help="the plane of a 3D mesh, AXIS x, y or z, POS in um (default: z at mid-height)",
    )
    args = parser.parse_args()
    plane = None
    if args.slice is not None:
        match = re.fullmatch(r"([xyz])=(.+)", args.slice)
        try:
            plane = (match.group(1), float(match.group(2)))
        except (AttributeError, ValueError):
            parser.error(
                f"--slice {args.slice!r}: expected AXIS=POS, AXIS x, y or z, POS in um"
            )

    files = sorted(args.out_dir.glob(f"{args.field}_*.vtu"), key=file_index)
    if not files:
        raise SystemExit(f"no {args.field}_<index>.vtu in {args.out_dir}")
    summary = args.out_dir / "summary.json"
    times = (
        json.loads(summary.read_text())["fields"][args.field]["times"]
        if summary.exists()
        else None
    )
    meshes = [load(f, plane) for f in files]
    vmax = max(values(m, args.field)[1].max() for m in meshes)
    args.png_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{meshes[0]['slice']}" if meshes[0]["slice"] else ""
    for path, mesh in zip(files, meshes):
        render_field(
            mesh,
            args.field,
            output_time(path, times),
            vmax,
            args.png_dir / f"{path.stem}{suffix}.png",
        )
        if args.reference is not None:
            reference = load(args.reference / path.name, plane)
            png = args.png_dir / f"{path.stem}{suffix}_difference.png"
            largest = render_difference(mesh, reference, args.field, png)
            print(f"{path.name}: max |difference| {largest:.3e}")
    render_mesh(meshes[-1], args.field, args.png_dir / f"{args.field}_mesh{suffix}.png")
    render_ranks(meshes[-1], args.png_dir / f"{args.field}_ranks{suffix}.png")
    print(f"wrote {args.png_dir}")


if __name__ == "__main__":
    main()
