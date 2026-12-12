"""Generate the gmsh test meshes of voxstrata (format 4.1 ASCII, coordinates in um).

Run from the repository root:

    uvx --from gmsh python testdata/meshes/make_fixtures.py

- `unit_square.msh`: the square [0, 1] x [0, 1] um, area `domain` (1), edges `left` (11),
  `right` (12), `top` (13), `bottom` (14).
- `tissue_small.msh`: the square [0, 200] x [0, 200] um with two circular holes of radius
  `HOLE_RADIUS` um at `HOLE_CENTERS`, named as slideviz (`mesh/build_mesh.py`) names them: area
  `tissue` (3), edges `vessel_wall` (11, the hole boundaries) and `section_edge` (12, the outer
  boundary). Mesh size about `TISSUE_SIZE` um.
- `lobule_toy.msh`: the square [0, 400] x [0, 400] um with a circular hole of radius
  `LOBULE_HOLE_RADIUS` um at each of `LOBULE_PORTAL` and `LOBULE_CENTRAL` (near opposite corners):
  area `tissue` (3), edges `portal_wall` (11), `central_wall` (12) and `section_edge` (13, the outer
  boundary). Mesh size about `LOBULE_SIZE` um.
- `pinched.msh`: the rectangle [0, 4] x [0, 2] um with two triangular holes which touch at the
  point (2, 1), where the boundary of the domain touches itself: area `domain` (1), edges `left`
  (11), `right` (12), `rim` (13, top and bottom), `hole_wall` (14, both holes) and `inner_line`
  (15, the segment from (3.5, 0.5) to (3.5, 1.5) inside the domain, embedded in its mesh). Mesh
  size about `PINCHED_SIZE` um.
- `island.msh`: the rectangle [0, 6] x [0, 4] um with the square hole [2, 4] x [1, 3], and in the
  hole a floating island, the square [2.5, 3.5] x [1.5, 2.5] (`ISLAND_OUTER`, `ISLAND_HOLE`,
  `ISLAND`): area `tissue` (3, both parts), edges `portal_wall` (11, left), `central_wall` (12,
  right), `section_edge` (13, top and bottom) and `vessel_wall` (14, the boundaries of the hole
  and of the island). No pressure wall reaches the island. Mesh size about `ISLAND_SIZE` um.
- `island_removed.msh`: `island.msh` without the island: the same mesh of the rest, its nodes and
  triangles in the same order.
- `two_areas.msh`: the rectangle [0, 2] x [0, 1] um in two areas which share the edge x = 1:
  `tissue` (3, x < 1) and `lumen` (4, x > 1), edges `left` (11), `right` (12) and `rim` (13, top
  and bottom). Mesh size about `TWO_AREAS_SIZE` um.

- `channel.msh`: the straight channel [0, `CHANNEL_LENGTH`] x [0, `CHANNEL_WIDTH`] um as a
  structured mesh of `CHANNEL_SIZE` um squares, each cut into two triangles along alternating
  diagonals: area `tissue` (3), edges `inlet` (11, x = 0), `outlet` (12, x = `CHANNEL_LENGTH`)
  and `rim` (13, top and bottom). The cells of the parallel-tube tests of the driven coupling.

Written by hand, not by this script:

- `inverted_triangle.msh`: the square [0, 1] x [0, 1] um as two triangles, area `domain` (1).
  Triangle 1 lists its vertices counterclockwise, (0, 0), (1, 0), (1, 1); triangle 2 clockwise,
  (0, 0), (0, 1), (1, 1): an inverted element, which gmsh never writes. PETSc keeps the vertex
  order of the file, so its Jacobian determinant is negative.
- `unit_tetrahedron.msh`: the tetrahedron (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1) um, volume
  `domain` (1): a 3D mesh, for errors of code which supports 2D only.
"""

from pathlib import Path

import gmsh

HERE = Path(__file__).resolve().parent

HOLE_RADIUS = 20.0
HOLE_CENTERS = ((60.0, 100.0), (140.0, 100.0))
TISSUE_SIZE = 10.0
UNIT_SIZE = 0.25
LOBULE_HOLE_RADIUS = 20.0
LOBULE_PORTAL = (90.0, 90.0)
LOBULE_CENTRAL = (310.0, 310.0)
LOBULE_SIZE = 20.0
PINCHED_SIZE = 0.25
ISLAND_SIZE = 0.25
TWO_AREAS_SIZE = 0.25
CHANNEL_LENGTH = 1000.0
CHANNEL_WIDTH = 40.0
CHANNEL_SIZE = 20.0
# The outer rectangle, the hole and the island of `island.msh`: corners (x0, y0, x1, y1), um.
ISLAND_OUTER = (0.0, 0.0, 6.0, 4.0)
ISLAND_HOLE = (2.0, 1.0, 4.0, 3.0)
ISLAND = (2.5, 1.5, 3.5, 2.5)


def start(name: str, size: float) -> None:
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.add(name)


def finish(name: str) -> None:
    gmsh.model.mesh.generate(2)
    gmsh.write(str(HERE / f"{name}.msh"))
    gmsh.finalize()


def unit_square() -> None:
    start("unit_square", UNIT_SIZE)
    occ = gmsh.model.occ
    surface = occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [surface], 1, "domain")
    edges = {"left": [], "right": [], "top": [], "bottom": []}
    for _, curve in gmsh.model.getBoundary([(2, surface)], oriented=False):
        x, y, _ = occ.getCenterOfMass(1, curve)
        name = (
            "left"
            if x < 1e-9
            else "right"
            if x > 1 - 1e-9
            else "bottom"
            if y < 1e-9
            else "top"
        )
        edges[name].append(curve)
    for tag, name in enumerate(("left", "right", "top", "bottom"), start=11):
        gmsh.model.addPhysicalGroup(1, edges[name], tag, name)
    finish("unit_square")


def tissue_small() -> None:
    start("tissue_small", TISSUE_SIZE)
    occ = gmsh.model.occ
    square = occ.addRectangle(0.0, 0.0, 0.0, 200.0, 200.0)
    holes = [occ.addDisk(x, y, 0.0, HOLE_RADIUS, HOLE_RADIUS) for x, y in HOLE_CENTERS]
    (tissue, *_), _ = occ.cut([(2, square)], [(2, h) for h in holes])
    occ.synchronize()
    surface = tissue[1]
    gmsh.model.addPhysicalGroup(2, [surface], 3, "tissue")
    walls, section = [], []
    for _, curve in gmsh.model.getBoundary([(2, surface)], oriented=False):
        x, y, _ = occ.getCenterOfMass(1, curve)
        on_hole = any(
            abs(x - cx) < HOLE_RADIUS and abs(y - cy) < HOLE_RADIUS
            for cx, cy in HOLE_CENTERS
        )
        (walls if on_hole else section).append(curve)
    gmsh.model.addPhysicalGroup(1, walls, 11, "vessel_wall")
    gmsh.model.addPhysicalGroup(1, section, 12, "section_edge")
    finish("tissue_small")


def lobule_toy() -> None:
    start("lobule_toy", LOBULE_SIZE)
    occ = gmsh.model.occ
    square = occ.addRectangle(0.0, 0.0, 0.0, 400.0, 400.0)
    centers = (LOBULE_PORTAL, LOBULE_CENTRAL)
    holes = [
        occ.addDisk(x, y, 0.0, LOBULE_HOLE_RADIUS, LOBULE_HOLE_RADIUS)
        for x, y in centers
    ]
    (tissue, *_), _ = occ.cut([(2, square)], [(2, h) for h in holes])
    occ.synchronize()
    surface = tissue[1]
    gmsh.model.addPhysicalGroup(2, [surface], 3, "tissue")
    walls = {"portal_wall": [], "central_wall": [], "section_edge": []}
    for _, curve in gmsh.model.getBoundary([(2, surface)], oriented=False):
        x, y, _ = occ.getCenterOfMass(1, curve)
        name = "section_edge"
        for wall, (cx, cy) in zip(
            ("portal_wall", "central_wall"), centers, strict=True
        ):
            if abs(x - cx) < LOBULE_HOLE_RADIUS and abs(y - cy) < LOBULE_HOLE_RADIUS:
                name = wall
        walls[name].append(curve)
    for tag, name in enumerate(
        ("portal_wall", "central_wall", "section_edge"), start=11
    ):
        gmsh.model.addPhysicalGroup(1, walls[name], tag, name)
    finish("lobule_toy")


def pinched() -> None:
    start("pinched", PINCHED_SIZE)
    geo = gmsh.model.geo

    def points(coordinates):
        return [geo.addPoint(x, y, 0.0, PINCHED_SIZE) for x, y in coordinates]

    def loop(corners):
        lines = [
            geo.addLine(a, b)
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True)
        ]
        return lines, geo.addCurveLoop(lines)

    p0, p1, p2, p3 = points([(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)])
    outer, outer_loop = loop([p0, p1, p2, p3])
    (pinch,) = points([(2.0, 1.0)])
    a0, a1 = points([(1.0, 0.5), (1.0, 1.5)])
    b0, b1 = points([(3.0, 0.5), (3.0, 1.5)])
    hole_a, loop_a = loop([a0, pinch, a1])
    hole_b, loop_b = loop([b0, b1, pinch])
    surface = geo.addPlaneSurface([outer_loop, loop_a, loop_b])
    c0, c1 = points([(3.5, 0.5), (3.5, 1.5)])
    inner = geo.addLine(c0, c1)
    geo.synchronize()
    gmsh.model.mesh.embed(1, [inner], 2, surface)
    gmsh.model.addPhysicalGroup(2, [surface], 1, "domain")
    bottom, right, top, left = outer
    for tag, (name, curves) in enumerate(
        (
            ("left", [left]),
            ("right", [right]),
            ("rim", [top, bottom]),
            ("hole_wall", hole_a + hole_b),
            ("inner_line", [inner]),
        ),
        start=11,
    ):
        gmsh.model.addPhysicalGroup(1, curves, tag, name)
    finish("pinched")


def island() -> None:
    start("island", ISLAND_SIZE)
    geo = gmsh.model.geo

    def loop(x0, y0, x1, y1):
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        points = [geo.addPoint(x, y, 0.0, ISLAND_SIZE) for x, y in corners]
        lines = [
            geo.addLine(a, b)
            for a, b in zip(points, points[1:] + points[:1], strict=True)
        ]
        return lines, geo.addCurveLoop(lines)

    # The rest first, so that its nodes and triangles come first.
    outer, outer_loop = loop(*ISLAND_OUTER)
    hole, hole_loop = loop(*ISLAND_HOLE)
    rest = geo.addPlaneSurface([outer_loop, hole_loop])
    rim, rim_loop = loop(*ISLAND)
    floating = geo.addPlaneSurface([rim_loop])
    geo.synchronize()
    gmsh.model.mesh.generate(2)
    bottom, right, top, left = outer
    # One mesh, written twice: with the island, and without it (only the elements of physical
    # groups are written, and PETSc ignores nodes of no element).
    for name, surfaces, walls in (
        ("island", [rest, floating], hole + rim),
        ("island_removed", [rest], hole),
    ):
        gmsh.model.removePhysicalGroups()
        gmsh.model.addPhysicalGroup(2, surfaces, 3, "tissue")
        for tag, (wall, curves) in enumerate(
            (
                ("portal_wall", [left]),
                ("central_wall", [right]),
                ("section_edge", [bottom, top]),
                ("vessel_wall", walls),
            ),
            start=11,
        ):
            gmsh.model.addPhysicalGroup(1, curves, tag, wall)
        gmsh.write(str(HERE / f"{name}.msh"))
    gmsh.finalize()


def two_areas() -> None:
    start("two_areas", TWO_AREAS_SIZE)
    geo = gmsh.model.geo
    corners = ((0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1))
    p = [geo.addPoint(x, y, 0.0, TWO_AREAS_SIZE) for x, y in corners]
    bottom_left, bottom_right = geo.addLine(p[0], p[1]), geo.addLine(p[1], p[2])
    right = geo.addLine(p[2], p[3])
    top_right, top_left = geo.addLine(p[3], p[4]), geo.addLine(p[4], p[5])
    left = geo.addLine(p[5], p[0])
    middle = geo.addLine(p[1], p[4])
    tissue = geo.addPlaneSurface(
        [geo.addCurveLoop([bottom_left, middle, top_left, left])]
    )
    lumen = geo.addPlaneSurface(
        [geo.addCurveLoop([bottom_right, right, top_right, -middle])]
    )
    geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [tissue], 3, "tissue")
    gmsh.model.addPhysicalGroup(2, [lumen], 4, "lumen")
    gmsh.model.addPhysicalGroup(1, [left], 11, "left")
    gmsh.model.addPhysicalGroup(1, [right], 12, "right")
    gmsh.model.addPhysicalGroup(
        1, [bottom_left, bottom_right, top_right, top_left], 13, "rim"
    )
    finish("two_areas")


def channel() -> None:
    start("channel", CHANNEL_SIZE)
    geo = gmsh.model.geo
    corners = [
        (0.0, 0.0),
        (CHANNEL_LENGTH, 0.0),
        (CHANNEL_LENGTH, CHANNEL_WIDTH),
        (0.0, CHANNEL_WIDTH),
    ]
    p = [geo.addPoint(x, y, 0.0) for x, y in corners]
    bottom, outlet, top, inlet = (geo.addLine(p[i], p[(i + 1) % 4]) for i in range(4))
    surface = geo.addPlaneSurface([geo.addCurveLoop([bottom, outlet, top, inlet])])
    along = round(CHANNEL_LENGTH / CHANNEL_SIZE) + 1
    across = round(CHANNEL_WIDTH / CHANNEL_SIZE) + 1
    for curve in (bottom, top):
        geo.mesh.setTransfiniteCurve(curve, along)
    for curve in (outlet, inlet):
        geo.mesh.setTransfiniteCurve(curve, across)
    geo.mesh.setTransfiniteSurface(surface, "Alternate", p)
    geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [surface], 3, "tissue")
    gmsh.model.addPhysicalGroup(1, [inlet], 11, "inlet")
    gmsh.model.addPhysicalGroup(1, [outlet], 12, "outlet")
    gmsh.model.addPhysicalGroup(1, [bottom, top], 13, "rim")
    finish("channel")


if __name__ == "__main__":
    unit_square()
    tissue_small()
    lobule_toy()
    pinched()
    island()
    two_areas()
    channel()
