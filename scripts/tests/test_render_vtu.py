"""Tests of the slicing of tetrahedral meshes in scripts/render_vtu.py.

Run: uv run --with pytest --with numpy --with matplotlib pytest -q scripts/tests/test_render_vtu.py
"""

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import render_vtu


def field(p: np.ndarray) -> np.ndarray:
    """A linear field, reproduced exactly by the interpolation on edges."""
    return 2.0 * p[:, 0] + 3.0 * p[:, 1] - p[:, 2] + 5.0


def area(xy: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = (xy[triangles[:, i]] for i in range(3))
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    return float(np.abs(cross).sum() / 2.0)


def check(points, tets, pos, expected_area, axis="z"):
    """Slice, then the area and the interpolated linear field are exact to 1e-12."""
    points = np.asarray(points, float)
    tets = np.asarray(tets)
    xy, triangles, weights = render_vtu.slice_tets(points, tets, axis, pos)
    assert xy.shape[1] == 2 and triangles.shape[1:] == (3,) and weights.shape[1] == 3
    assert np.isfinite(xy).all() and np.isfinite(weights).all()
    assert abs(area(xy, triangles) - expected_area) < 1e-12
    if len(xy):
        value = render_vtu.interpolate(weights, field(points))
        k = "xyz".index(axis)
        keep = [i for i in range(3) if i != k]
        full = np.empty((len(xy), 3))
        full[:, k] = pos
        full[:, keep] = xy
        assert np.abs(value - field(full)).max() < 1e-12
    # no degenerate (repeated point) and no duplicate triangle
    assert (np.diff(np.sort(triangles, axis=1), axis=1) > 0).all()
    assert len(np.unique(np.sort(triangles, axis=1), axis=0)) == len(triangles)
    return xy, triangles


def one(*vertices):
    return np.array(vertices, float), np.array([[0, 1, 2, 3]])


def test_slice_of_one_tetrahedron():
    unit = one((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    # no cut: above and below
    check(*unit[:1], unit[1], 2.0, 0.0)
    check(*unit[:1], unit[1], -1.0, 0.0)
    # one vertex on the plane (the apex), one only touching the other side
    check(*unit[:1], unit[1], 1.0, 0.0)
    # a triangle cut
    for h in (0.25, 0.5, 0.75):
        xy, tri = check(*unit[:1], unit[1], h, 0.5 * (1 - h) ** 2)
        assert len(tri) == 1
    # a face on the plane
    xy, tri = check(*unit[:1], unit[1], 0.0, 0.5)
    assert len(tri) == 1
    # an edge on the plane, the rest above: no area
    edge_above = one((0, 0, 0), (1, 0, 0), (0, 1, 1), (0, -1, 1))
    check(*edge_above[:1], edge_above[1], 0.0, 0.0)
    # an edge on the plane, the other two vertices on either side
    edge_between = one((0, 0, 0), (1, 0, 0), (0, 1, 1), (0, 1, -1))
    xy, tri = check(*edge_between[:1], edge_between[1], 0.0, 0.5)
    assert len(tri) == 1
    # a quad cut (the midpoints of four edges: a parallelogram of area |ab x cd| / 4)
    quad = one((0, 0, -1), (1, 0, -1), (0, 1, 1), (0.3, 2, 1))
    xy, tri = check(*quad[:1], quad[1], 0.0, 0.25)
    assert len(tri) == 2 and len(xy) == 4


def test_slice_axes():
    unit = one((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    # the plane x = 0.5 gives the (y, z) coordinates of the cut
    xy, _ = check(*unit[:1], unit[1], 0.5, 0.125, axis="x")
    assert xy.min() >= 0.0 and xy.max() <= 0.5
    check(*unit[:1], unit[1], 0.5, 0.125, axis="y")


def kuhn_cube(n: int):
    """The unit cube in n^3 boxes of 6 Kuhn tetrahedra each, as slidesim's grid mesher."""
    grid = np.linspace(0.0, 1.0, n + 1)
    index = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    points = np.array([(x, y, z) for x in grid for y in grid for z in grid])
    tets = []
    for i, j, k in itertools.product(range(n), repeat=3):
        for order in itertools.permutations(range(3)):
            at = [i, j, k]
            path = [index(*at)]
            for axis in order:
                at[axis] += 1
                path.append(index(*at))
            tets.append(path)
    return points, np.array(tets)


def test_slice_of_a_kuhn_cube_at_mid_height():
    points, tets = kuhn_cube(1)
    check(points, tets, 0.5, 1.0)


def test_slice_of_a_kuhn_cube_through_vertices_and_faces():
    points, tets = kuhn_cube(2)
    # z = 0.5 holds vertices, edges and faces of the tetrahedra
    check(points, tets, 0.5, 1.0)
    check(points, tets, 0.25, 1.0)
    check(points, tets, 0.0, 1.0)
    check(points, tets, 1.0, 1.0)
    check(points, tets, 0.5, 1.0, axis="x")


def test_slice_of_int32_cells_beyond_46341_points():
    """PETSc writes the connectivity as Int32: on a mesh of more than 46,341 points (the
    examples of one 3D lobule at 600 um, 48,168 vertices and more in the pieces of several
    processes) the keys of the cut's edges, a * n + b, exceed Int32 and must not wrap."""
    points, tets = kuhn_cube(2)
    unused = np.full((50_000, 3), 7.0)
    points = np.concatenate([unused, points])
    tets = (tets + len(unused)).astype(np.int32)
    check(points, tets, 0.5, 1.0)
    check(points, tets, 0.25, 1.0)


def write_vtu(path: Path, points, cells, vtk_type: int, name="oxygen.mM") -> None:
    """A VTU as PETSc writes it: XML, raw appended data with UInt64 headers, 3D points."""
    points = np.asarray(points, "<f8")
    if points.shape[1] == 2:
        points = np.hstack([points, np.zeros((len(points), 1))])
    cells = np.asarray(cells, "<i4")
    arrays = [
        ("Points", "Float64", "Position", 3, points),
        ("Cells", "Int32", "connectivity", 1, cells.ravel()),
        (
            "Cells",
            "Int32",
            "offsets",
            1,
            np.arange(1, len(cells) + 1, dtype="<i4") * cells.shape[1],
        ),
        ("Cells", "UInt8", "types", 1, np.full(len(cells), vtk_type, "u1")),
        ("CellData", "Int32", "Rank", 1, np.zeros(len(cells), "<i4")),
        ("PointData", "Float64", name, 1, field(points)),
    ]
    body, offset, sections = b"", 0, {}
    for section, dtype, label, comps, data in arrays:
        raw = np.ascontiguousarray(data).tobytes()
        sections.setdefault(section, []).append(
            f'<DataArray type="{dtype}" Name="{label}" NumberOfComponents="{comps}" '
            f'format="appended" offset="{offset}" />'
        )
        body += np.uint64(len(raw)).tobytes() + raw
        offset += 8 + len(raw)
    xml = "".join(f"<{s}>{''.join(v)}</{s}>" for s, v in sections.items())
    path.write_bytes(
        (
            '<?xml version="1.0"?><VTKFile type="UnstructuredGrid" version="0.1" '
            'byte_order="LittleEndian" header_type="UInt64"><UnstructuredGrid>'
            f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">{xml}'
            '</Piece></UnstructuredGrid><AppendedData encoding="raw">_'
        ).encode()
        + body
        + b"</AppendedData></VTKFile>"
    )


def test_read_vtu_of_tetrahedra(tmp_path):
    points, tets = kuhn_cube(1)
    write_vtu(tmp_path / "oxygen_0.vtu", points, tets, render_vtu.VTK_TETRA)
    p, cells, types, point_data, cell_data = render_vtu.read_vtu(
        tmp_path / "oxygen_0.vtu"
    )
    assert p.shape == (8, 3) and cells.shape == (6, 4) and (types == 10).all()
    assert np.allclose(point_data["oxygen.mM"], field(points))
    assert (cell_data["Rank"] == 0).all()


def test_slice_on_triangles_is_refused(tmp_path):
    write_vtu(
        tmp_path / "oxygen_0.vtu",
        [(0, 0), (1, 0), (0, 1)],
        [[0, 1, 2]],
        render_vtu.VTK_TRIANGLE,
    )
    out = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "render_vtu.py"),
            str(tmp_path),
            str(tmp_path / "png"),
            "--slice",
            "z=1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
    assert "--slice needs a 3D mesh" in out.stderr


def test_render_of_tetrahedra_names_the_slice(tmp_path):
    points, tets = kuhn_cube(2)
    write_vtu(tmp_path / "oxygen_0.vtu", points, tets, render_vtu.VTK_TETRA)
    png = tmp_path / "png"
    out = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "render_vtu.py"),
            str(tmp_path),
            str(png),
            "--slice",
            "x=0.3",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert (png / "oxygen_0_x0.3.png").exists()
    bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "render_vtu.py"),
            str(tmp_path),
            str(png),
            "--slice",
            "x=7",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "outside the bounds" in bad.stderr


def test_plane_outside_the_bounds_is_an_error():
    points, _ = kuhn_cube(1)
    with pytest.raises(ValueError, match=r"outside.*\[0, 1\]"):
        render_vtu.check_plane(points, "z", 3.0)


def test_time_of_a_file_is_that_of_its_index():
    """The time of `<field>_<index>.vtu` is the `index`-th output time of the summary, also when
    files of other times are missing (deleted, or a run stopped early)."""
    times = [0.0, 60.0, 120.0, 180.0]
    assert render_vtu.output_time(Path("S_2.vtu"), times) == 120.0
    assert render_vtu.output_time(Path("S_0.vtu"), times) == 0.0
    assert render_vtu.output_time(Path("S_7.vtu"), times) is None
    assert render_vtu.output_time(Path("S_1.vtu"), None) is None
