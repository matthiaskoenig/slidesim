# Meshing

A scene gives its mesh in one of three ways (`mesh.format` of
[`scene/1`](../contracts.md#mesh-sources)): a gmsh file, which voxstrata reads, or tagged polygons or
parametric lobules, which voxstrata meshes itself when a run loads the scene. The mesher (crate
`mesher`) turns tagged polygons into a graded triangle mesh with the tags: a constrained Delaunay
triangulation (`spade`), adapted to a size field by Mmg through PETSc's `DMAdaptMetric`, then
improved locally. It is plain Rust but for Mmg, knows no tag names, and gives the same mesh, bit for
bit, for the same input on one target. Lobules in 3D (`dimension: 3`) become a tetrahedral volume
mesh, cut out of a box by Mmg's level-set mode ([Lobules in 3D](#lobules-in-3d)).

## In a run

Process 0 meshes the polygons or the lobules alone and tells the other processes the outcome.
The mesh becomes a DMPlex held by process 0, with one label per tag on every process, named
after the tag and with its value on the triangles of an area tag or the edges of an edge tag:
what PETSc makes of the physical groups of a gmsh file. From there every source takes the same
way: vertices where the boundary touches itself are split, PT-Scotch partitions the mesh, PETSc
distributes it and refines it `mesh.refinements` times. The coarse mesh, where the cells live,
is the mesh of the mesher. A 3D mesh takes the same way with tetrahedra: its labels on the
tetrahedra of a volume tag and the faces of a face tag (the vertices where the boundary touches
itself are split in 2D only).

A run prints the quality of a generated mesh in one line:

```text
mesh: 5902 triangles, 3093 vertices, min angle 25.46 deg, SICN min 0.641 mean 0.960, edge length / size 0.51 to 1.58
```

`voxstrata mesh` writes the mesh of a scene without a run ([usage](../usage.md#meshes)). An input
the mesher cannot mesh is an error on every process which names the polygons file and the place
in um, for example (the path shortened; the message has the absolute path of the file)
`cannot mesh the polygons /data/field/tissue.geojson: rings or edges cross at (50, 50) um
(borders shared by areas must match exactly)`.

## The size field

The target edge length \(h(x)\) in um follows the distance \(d\) of \(x\) to the nearest segment of
the wall tags (`walls` of the `polygons` source; the centre and corner walls of the lobules):

$$
h(d) = \begin{cases}
  h_\min & d \le d_\min \\
  h_\min + (h_\max - h_\min) \dfrac{d - d_\min}{d_\max - d_\min} & d_\min < d < d_\max \\
  h_\max & d \ge d_\max
\end{cases}
$$

as gmsh's Threshold field, \(h_\max\) everywhere without walls. Several such fields combine by their
minimum. Narrow parts of the domain cap it: at a point of the boundary whose nearest segment across
(not joined to it along the boundary within twice the distance) is at the distance \(w\), the size
is at most \(0.4\,w\) (but not below \(h_\min / 4\)), growing by 0.3 per um away from that point, so
that the elements fit between the frozen boundaries of a neck. A chain across a neck (an interface
between two areas) joins its two sides within its own length, so next to such a chain the neck is no
gap; the cap holds where the way along the boundary is longer. Short boundary segments cap it too:
at both ends of a segment of length \(l\) the size is at most \(1.5\,l\) (but not below \(h_\min /
4\)), growing by 0.3 per um away from them. Every input vertex is kept, so a segment much shorter
than the size (a pixel step of a mask, 1.77 um under 5 um elements) is a frozen edge; with the cap
the triangles beside it take its length (an isosceles triangle on it has SICN 0.89) instead of
reaching 5 um inward.

## The steps

1. **Pieces.** The rings of the areas and the edge chains become segments, matched by exact
   coordinates; a segment with an input vertex on it is split there, so a border shared by two
   areas becomes the same pieces whatever vertices each side has. Pieces which cross are an
   error naming the crossing.
2. **Boundary.** Every piece is split to the size field, in equal steps of \(\int ds / h\). This is
   the final boundary: the steps after it keep every boundary and interface vertex, so every area
   keeps its polygons exactly and every tagged chain its length.
3. **Constrained Delaunay triangulation.** `spade` triangulates the points with every sub-edge as
   a constraint. The triangles are flood filled into regions across the edges which are no
   constraints, and each region is classified by its winding number around every polygon: inside
   exactly one polygon it belongs to its area, inside none it is outside, inside two the areas
   overlap (an error). Every piece between an area and the outside needs an edge tag. The
   triangles are refined until their longest edge is at most twice the size at their centroid,
   so that the metric interpolated on them carries the size field.
4. **Metric adaptation.** Mmg remeshes the triangulation to the isotropic metric
   \(M(x) = h(x)^{-2} I\) at the vertices (`DMAdaptMetric` on one process), with the boundary and
   the interfaces frozen (`no_surf`): Mmg moves, inserts and removes interior vertices only. The
   cells carry the region of step 3 as their reference, so a tagged chain between two parts of
   one area survives too.
5. **Improvement.** Mmg aims at edge lengths, not angles, and next to frozen walls leaves a few
   elements below the bounds. Around the elements which score below a margin above the bounds
   (`GOOD`: an angle of 23 degrees, a SICN of 0.46, edge ratios within [0.46, 1.74]), free
   vertices move towards the centroid of their neighbours, collapse onto a neighbour, or have
   their edges flipped, each change applied only if the worst element it makes is better than
   the worst it replaces, until the elements around a vertex reach that margin or a budget of
   operations is spent. The quality bounds below rest on this step: nothing guarantees that it
   lifts every element Mmg leaves below them, so the quality sweeps of the tests check it (rings
   0 and 1 in the full test run, rings 1 to 4 in the release step `quality_sweep_heavy_*` of
   `scripts/check.sh`, before a pull request).
6. **Quality.** The smallest angle, the SICN of every triangle (\(4\sqrt{3} A / (l_1^2 + l_2^2 +
   l_3^2)\), 1 for an equilateral triangle, 0 for a degenerate one) and the ratio of every edge
   length to the size at its midpoint. It is measured and reported, not enforced. The tests see
   a smallest angle of 20 degrees, a SICN of 0.4 and edge ratios within [0.4, 2.0] when the size
   field is one the boundary splitting resolves (no jump within less than an element), the gaps
   are not narrower than \(h_\min / 1.6\), the input segments not shorter than \(h_\min / 4\)
   (where both caps reach their floor) and the boundary has no sharp corners (the triangles at a
   corner of angle \(t\) have angles of at most \(t\) there). The lobules of any valid scene
   (tested over rings 0 to 4, wall sizes 2 to 20 um, jitter 0 to 0.25), polygonized circles and
   pixel steps of masks with pixels of at least \(h_\min / 4\) are such inputs; the real-slide
   fields are measured in the [milestone 4 meshing results](../results/2026-11-m4-meshing.md).

## Ideal lobules

The `lobules` source builds the polygons itself. The veins lie on a hexagonal lattice of spacing
\(\sqrt{3} R\) (\(R\) = `lobule_radius_um`, the circumradius of a lobule), ring by ring around the
central one, each displaced by a seeded uniform point of the disc of radius `jitter` \(R\). The
tissue is the union of the Voronoi cells of the veins within `rings` rings; the corners of the
cells, where three lobules meet, carry the portal fields. The holes are circles around the veins
(`centre`) and the corners (`corner`), polygonized with \(\max(12, \lceil 2 \pi r / h_w \rceil)\)
vertices on the full circle (\(h_w\) = `size.wall_um`); a corner hole on the outer border is cut
off by it. The edge tags are `centre.tag` and `corner.tag` on the hole walls and `outer_tag` on
the outer border, the area tag `area_tag`. The size field is `wall_um` up to `2 wall_um` from the
hole walls, linear to `interior_um` at `10 interior_um`, with the size at the wall of a small
hole lowered to the length of its polygon's segments.

The geometry of the lobules, 2D and 3D, lives in the crate `lobules`, free of PETSc and of the
mesher, so that a grid of voxels can be cut from the same lobules the mesher meshes. It gives the
polygons, the zonation and the signed distances: of the walls (\(|x - c| - r\) of the nearest vein
or corner, negative inside a vessel, with the vessel it measures), of the outer border
(\((d_g - d_t) / 2\) with \(d_t\) and \(d_g\) the distances to the nearest vein within `rings` and
of the ring beyond, zero on the border), the level set of the tissue (the smaller of the two) and
a box which holds the tissue (the corners' box widened by the corner radius). The mesher turns
them into its domain and size field (`mesher::lobule_domain`, `mesher::lobule_size`) and, in 3D,
its volume domain (`mesher::lobule_volume_domain`).

### Zonation

The zonation map of the lobules (`zonation.map`) is the relative position of a point between the
two kinds of walls:

$$
p(x) = \frac{d_p(x)}{d_p(x) + d_c(x)}
$$

with \(d_p\) the distance to the nearest corner wall and \(d_c\) the distance to the nearest centre
wall (the circles, both 0 inside a hole): 0 on the corner (portal) walls, 1 on the centre
(central) walls, and monotone on the line between them. It is a P1 field on each mesh level:
each process computes \(p\) exactly at the vertices of its cells of the level and interpolates it
linearly in each element, so at the quadrature points it is the linear interpolant of the exact
values, in \([0, 1]\) like them. Its gradient, which gives the direction of the permeability of a
perfusion study, is the elementwise gradient of that field, constant in each element: the
gradient of \(p\) itself jumps on the lines halfway between two veins of a kind (where the nearest
vein changes), which a P1 field resolves at the size of the mesh. No raster is involved.

## Lobules in 3D

With `dimension: 3` the `lobules` source is a filled volume of height \(H\) (`axial.height_um`)
whose vessels wander and tilt along z: no extruded slice.

### Geometry

The lobules are drawn at the control heights \(z_k = k H / m\), \(k = 0..m\), \(m = \max(1,
\operatorname{round}(H / s))\) (\(s\) = `axial.spacing_um`). At each height the veins are those of
the 2D generator, each displaced by its own seeded point of the disc of radius `jitter` \(R\) (the
plane \(z = 0\) is the 2D lobule of the same scene, bit for bit), and the corners of their cells
carry the portal tracts; a corner is matched across the heights by the three veins which meet
there. The axis of each vessel is the centripetal Catmull-Rom curve through its points of the
control heights, and the vessel is the tube of its radius around its axis: its signed distance is
\(|x - c(t^*)| - r\) with \(c(t^*)\) the nearest point of the axis, the best zero of the quintic
derivative of the squared distance on each segment (global, no sampling). The tissue is the part
of \(0 \le z \le H\) outside every tube whose nearest central axis is one within `rings`; its
lateral border is the 3D bisector between the last ring of veins and the ghost ring beyond it.

The generator refuses lobules which a mesh could not follow, each check proven by branch and
bound on the Bezier pieces of the axes to within 1e-3 um, and the error names the vessels and
the point (its z the height): an axis which bends with a radius of curvature below its radius
plus `2 wall_um` (the tube would fold; control heights close together compared with the jitter),
two vessel walls closer than `2 wall_um`, and a central vein or an interior portal tract whose
wall comes closer than `2 wall_um` to the lateral border (portal tracts on the border are cut
open by it). It also refuses a `wall_um` above 0.8 times the smaller vessel radius: without the
2D floor nothing else bounds the tolerance of a tube against its radius, and a tube, which
claims a face before the border (below), can then take border faces at the creases of the
portal tracts as portal wall. Measured on the slab of one lobule for portal tracts of 25 and 20
um, as the portal faces turned more than 45 degrees from the radial direction: none in the 5
meshes at 0.6 to 0.8 r (0.8 r the examples'), some (4 to 29) in 6 of the 7 at 0.9 to 1.2 r.

The size field is that of the scene in 3D distances: with the wall size \(h_w\) = `wall_um`
and the interior size \(h_i\) = `interior_um`, the size is \(h_w\) up to \(2 h_w\) from the
nearest vessel wall, linear to \(h_i\) at \(10 h_i\). Unlike 2D there is no floor at small
vessels: the 2D polygons keep at least 12 segments around a hole (a wall size of at most
\(2 \pi r / 12\)), which in 3D set the meshes of the examples beyond their caps of tetrahedra
(15.7 um at central veins of 30 um and 13.1 um at portal tracts of 25 um, whatever larger
`wall_um` was given). The floor was dropped by the user's decision of 2026-11-30; a tube of
radius \(r\) now gets about \(2 \pi r / h_w\) edges around (8 for the portal tracts of the examples
at `wall_um` 20).

### The steps

Mmg's level-set mode cuts the P1 interpolant of the level set on the mesh it is given and does
not evaluate the distance again, so the mesh it cuts must already be as fine as the walls need:

1. **Background.** A Kuhn grid (each cube into six tetrahedra around its main diagonal) of
   spacing `interior_um` over the box of the portal tubes in x and y, one cell beyond it, and
   exactly \([0, H]\) in z, so that the planes \(z = 0, H\) are faces of the box.
2. **Adaptation.** `mmg3d` adapts the box to the size field at its vertices (gradation 1.3,
   Hausdorff distance the smallest \(h_w^2 / (8 r)\) of the tubes), so that it is \(h_w\) fine
   at the walls. The mesher checks that the box contains the tissue: the level set is negative at
   a vertex on each side.
3. **The border.** One `mmg3dls` cuts the distance to the lateral border (negative outside the
   tissue) at its zero, remeshing to the size field; the part inside is kept.
4. **The vessels.** A second `mmg3dls` cuts the distance to the tubes (negative inside a tube) on
   that part. Cutting one after the other, not the smallest of the two at once, keeps the creases
   where a tube meets the border: the second cut meets the boundary the first left, as a cut meets
   the planes of the box, where Mmg would chamfer the P1 interpolant of the minimum by O(h) and
   leave faces off both surfaces, slivers and cut-off pieces.
5. **Optimisation.** The cuts leave slivers at the walls, where a wall's own triangles are
   degenerate, which their remeshing does not remove. `mmg3d` in its optimisation mode
   (`-optim`: the edge lengths of the mesh as its size field) improves the elements, on the
   surface too, within the same Hausdorff distance and with its ridges (the creases) kept; an
   optimisation of the volume alone (`-nosurf`) cannot reach slivers on a degenerate wall
   triangle. The faces on the planes of the box get a reference of their own, so the planes stay
   exact and their edges with the walls stay, also where a tilted vessel meets a plane at a
   crease too flat for Mmg's angle detection. The tags are measured after it, against the
   surfaces.
6. **Tags and checks.** The tetrahedra are oriented positively (an inverted one is an error), the
   boundary faces tagged (below), the quality measured, and a mesh of more than one piece refused.
7. **Into a run.** Process 0 turns the tetrahedra into a DMPlex with a label per tag, which runs
   distribute and refine as in 2D.

`voxstrata mesh` and `voxstrata run` print a line as each step ends, with its counts and the
seconds since the meshing started, before the quality line (the slab of the examples):

```text
meshing: background box: 960 vertices, 3780 tetrahedra (0.0 s)
meshing: adapted: 13866 vertices, 72099 tetrahedra (3.5 s)
meshing: cut 1 of 2: 9105 vertices, 44883 tetrahedra (11.1 s)
meshing: cut 2 of 2: 12473 vertices, 61970 tetrahedra (18.0 s)
meshing: optimized: 12855 vertices, 63974 tetrahedra (20.7 s)
meshing: tagged: 6878 boundary faces on 10 surfaces (20.7 s)
meshing: quality: 63974 tetrahedra measured (20.8 s)
```

The tagging evaluates each tube only at the vertices near its axis (an R-tree of the boxes of the
axes), so its cost grows with the boundary, not with the boundary times the lobules. A failure of
Mmg names the mesh it started from (vertices, tetrahedra and the range of the size field) with
the hint that Mmg stops at half the physical memory (in the browser build, at the memory of the
page): a mesh too fine fails so, and a coarser size field gives fewer elements.

### Tags and `tol`

`centre.tag` and `corner.tag` are the face tags of the vessel walls, `outer_tag` that of the lateral
border and of the planes \(z = 0\) and \(z = H\) (the planes cut the vessels open), and `area_tag`
the volume tag of the tissue. A boundary face takes the tag of the surface it lies on: for each
surface \(s\) (the two planes, the border, every tube), \(e_s = \max_v |d_s(v)| / \mathrm{tol}_s\)
over its three vertices; the surfaces with \(e_s \le 1\) claim the face, the planes first, then the
tubes, then the border, and of the claims of the first kind the face takes the surface of the
smallest \(e_s\). The tolerance of a tube of radius \(r\) is \(\mathrm{tol} = h_w^2 / (4 r)\), a
bound of the distance of a chord of length \(h_w\) (an edge of the wall size) from its circle: the
sagitta \(r - \sqrt{r^2 - h_w^2 / 4}\) is at most \(h_w^2 / (4 r)\) for every chord up to the
diameter, twice its first-order value \(h_w^2 / (8 r)\) (which is to first order the distance of a
chord of \(\sqrt{2} h_w\), the longest edge of Mmg's nominal interval), so it follows a wall size
near the radius too. It is no proven bound of the cut, whose edges Mmg makes up to about 1.7 times
the size: a wall beyond it is an error naming the tube and its distance, not a wrong tag (seven
lobules at `wall_um` 20 and `interior_um` 100 reach 1.01 tol at a central wall, which is why the
examples use `interior_um` 50), and it is not widened, as a larger tolerance of the portal tracts
takes border faces at their creases into the tube. The tolerance of the border is
\(\min(h_i^2 / R, h_w)\) (its cut at the interior size, but no more than the wall size: next to the
vessels the border is cut by elements of the wall size, whose P1 error is less than that size), that
of the planes 1e-6 um (faces of the box). The bound \(h_w\) of the border is argued only near the
vessels: away from them the border is cut at \(h_i\), and with a large `interior_um` and a strongly
curved bisector (a large jitter) a face of the border could lie farther than \(h_w\) from it; such a
face is no wrong tag but an error (which names the border and its distance against the tolerance),
and the sweeps and the meshes at `interior_um` 100 have none. The order settles the faces at a
crease of a portal tract with the border, whose vertices lie within both tolerances: they are the
tube's (without it, a large `interior_um` made faces of the portal walls no-flow border, 154 of
3,141 border faces at `interior_um` 100). A face which no surface claims is an error naming its
place and the surface nearest to it relative to its tolerance. No band of tolerance at the creases
is needed: after the two cuts every face lies on its own surface.

### Quality and determinism

The quality of a 3D mesh (`quality.json` of `voxstrata mesh`, and the line a run prints) is the
range of its dihedral angles with the place of the smallest, the share of the dihedral angles of
at least 15 degrees, its pieces, the largest distance of a vertex of a tagged face from its
surface against the tolerance (`wall_deviation`, at most 1 by the tagging) and the range of the
edge lengths against the size field:

```text
mesh: 18402 tetrahedra, 4163 vertices, dihedral angles 18.32 to 146.76 deg, 100.0 % at least 15 deg, wall deviation / tol 0.55, edge length / size 0.13 to 1.49
```

The goal is every dihedral angle at least 5 degrees and 99.9 % at least 15 degrees on the examples;
a miss is reported, not hidden. The sizes, quality and time of the meshes of the examples are in
[the meshes of 3D lobules](../results/2026-11-lobule-3d-meshing.md): at their sizes (`wall_um` 20,
`interior_um` 50) the three examples of one lobule meet it, and the seven lobules miss it by 2
tetrahedra at a portal wall (smallest angle 4.80 degrees after the optimisation, 0.21 before), which
the user accepted (2026-11-30). Specs at the edge of the contract (jitter 0.25 over control heights
20 um apart, axes tilted by up to 68 degrees) mesh with slivers where a tilted portal tract meets
the lateral border: with the final optimisation pass 3 of the 8 of the heavy sweep meet the goal
(the 8: smallest angles 1.6 to 15.1 degrees, walls within 0.93 to 1.00 of the tolerance; without the
pass none, 0.07 to 4.9 degrees; with the floor 5 of 8 missed, down to 0.06), and its `rings` 1 spec,
with vessels of 15 and 12 um within the bound of `wall_um`, meets it (12.7 degrees); their
`quality.json` says so. No step iterates a hash map, and Mmg runs on one thread: the same scene
gives the same mesh, bit for bit, on one target (the hash of a mesh is pinned by
`straight_lobule_is_a_prism`, as the 2D fixture's).

### Zonation

The zonation of 3D lobules is the 2D formula with 3D distances: \(p = d_p / (d_p + d_c)\) with
\(d_p\) and \(d_c\) the distances to the nearest portal and central tube (\(|x - c(t^*)| - r\),
0 inside), a P1 field on each mesh level as in 2D.

## Vessel trees

With `format: vessels` the mesh is a block of tissue with the lumina of a liver's vascular trees
cut out of it. The trees come from the generator as Arrow graph files, one per tree (`A` arterial,
`P` portal, `V` hepatic vein, `B` biliary) and `T.arrow` with the terminals; the files are in mm
and the geometry is in um.

### Geometry

Each segment is the capsule of radius \(r\) around its axis: the points within \(r\) of the
segment from \(a\) to \(b\), which is the cylinder with a ball of radius \(r\) at each end.
The lumen is the union of the capsules, and the balls are what joins two segments at a shared node
with no gap and no seam, which is what the design asks for. \(r\) is the file's `radius_mm`
where there is one, otherwise \(r = \sqrt{V / (\pi L)}\) from the segment's volume and length;
on the sets that state both these agree to 2e-16 relative.

`radius_cutoff_um` prunes each tree rather than puncturing it. A segment is kept when its radius
is at or above the cutoff **and** the tree's root still reaches it through segments which are, so
a thick segment behind a thin one goes with the thin one: no flow could reach it once the thin one
is gone, and leaving it would put a floating lumen in the tissue. The root is the node
`start_edge` names, the one leaf of a tree which meets the rest of the circulation instead of the
tissue; a set which states no root is pruned by radius alone. What the cutoff leaves out is
measured and reported, not compensated.

The terminals do not move with the pruning. A terminal is the whole boundary condition of the
transport problem and the cutoff is a mesh decision, so every terminal the table lists keeps its
own place whatever the cutoff does to the branch it sits on. Each is meshed as a **bead**: a
sphere centred on the terminal node, of radius \(R = \max(\mathtt{bead\_um}, r)\) with \(r\)
the radius of the segment it ends, carved out of the tissue with the lumina and tagged
`A_terminal`, `P_terminal` or `V_terminal`. A bead on a meshed branch merges into the end of its
capsule; a bead whose branch the cutoff dropped stands alone in the tissue, and the report counts
it as `unmeshed_branch`. Nothing is truncated: a capsule already ends in a ball of its own radius
at the terminal node and the bead is a sphere of at least that radius at the same point, so the
bead covers the end ball and the union cannot reach past the terminal. The biliary tree is
closed: it has no terminal, keeps its ball ends, and only takes up room.

A bead is faithful and expensive. `mesh.terminals` at `points` carves nothing for a terminal at
all: no sphere joins the lumen, no terminal tag carries a face, and the terminal is a row of
`terminals.json` with its position, its radius, and the pressure and the flow its files state. A
study then imposes its condition as a source term at that point rather than on a boundary. With
`points` and a `radius_cutoff_um` above the thickest vessel of the set nothing is carved at all,
there is no level set to cut with, and the mesh is the block itself at whatever size
`wall_um` and `interior_um` ask for. [Why a terminal can be a point](#why-a-terminal-can-be-a-point)
has the measurements.

`bead_um` is what sets the element size floor of the whole mesh, in place of the thinnest vessel
in the file. That is the point of the bead: the cutoff can drop an 84 um vessel without the mesh
having to resolve an 84 um boundary condition at its end. Left out, `bead_um` is `wall_um / 0.8`,
the thinnest vessel that wall size can mesh.

A bead is not the terminal it stands for, and its area is not the terminal's area. The mesher
therefore writes `terminals.json`, one row per terminal, with the terminal's own radius and disc
area \(\pi r^2\) beside the bead's radius and the area of the faces the bead actually carries.
A solver scales the transfer at a terminal by `disc_area_mm2 / bead_area_mm2`, the way a well
index corrects a reservoir cell for a wellbore it cannot resolve. On the example scene below that
ratio runs from 0.145 to 2.84 over the 27 terminals that carry a face: a bead mostly buried in
the lumen of its own branch keeps a patch smaller than the disc it stands for, which is why the
correction goes both ways.

`wall_um` is capped at `MAX_WALL_OVER_RADIUS` times the radius of the thinnest wall **or bead**
in the mesh, so whichever of the two is thinner decides how coarse the mesh may be. Before the
beads that was always the thinnest kept vessel, and the cutoff was the only knob. Measured that
way on set 10 of an earlier generation of the sets, in the block
`[[-15000, -15000, -15000], [120000, 120000, 25000]]`:

| `radius_cutoff_um` | segments kept | terminals A/P/V | thinnest kept | `wall_um` | tetrahedra | serial |
|---|---|---|---|---|---|---|
| 0 | 100 of 100 | 13/13/13 | 264.2 um | 200 | 8,594,144 | 863 s |
| 1000 | 58 | 1/13/13 | 1034.3 um | 827 | 1,982,129 | 516 s |
| 1300 | 30 | 1/5/4 | 1303.1 um | 1042 | 1,000,095 | 198 s |
| 1600 | 17 | 1/3/2 | 1641.8 um | 1313 | 524,778 | 115 s |

That table was measured with the terminal discs, before the beads: the terminal columns fall with
the cutoff because the discs moved up the tree with it. They no longer do. With beads every tree
keeps all of its terminals at every cutoff, and the thinnest wall in the mesh is the bead rather
than the thinnest kept vessel, which is what frees `wall_um` from the file. The sets have been
regenerated since, so the counts and the radii of that table are not those of the files today:
the current set of 10 has 84 segments, 11 terminals per tree, and radii from 83.9 to 4070.0 um.
Measured on the current set and the same block at a cutoff of 1600 um, which keeps 48 of the 84
segments and nothing thinner than 1655.8 um, with `wall_um` 1324 and `interior_um` 25000:

| `bead_um` | terminals | probed as swallowed | carrying a face, A/P/V | tetrahedra | serial |
|---|---|---|---|---|---|
| 1655.8 | 33 | 10 | 10/9/8 | 1,342,162 | 309 s |
| 2500 | 33 | 11 | 11/10/9 | 1,341,098 | 197 s |
| 4000 | 33 | 9 | 11/11/11 | 1,356,642 | 186 s |

The times are single serial runs on an idle workstation. The element counts are the same every
run; the times are not, and the same mesh took between 186 and 309 seconds on the same machine as
its load changed, so read them against each other and not as absolutes. A larger bead costs
elements and buys boundary conditions: it reaches past the lumen that would otherwise cover it,
and the terminals that carry a face go from 27 of the 33 to all of them. The element count barely
moves, because the bead is the size floor and the mesh is nearly uniform at it: the extra tissue
a 4000 um bead takes shows up as carved volume (6371 mm^3 of tissue against 157 at 1655.8 um),
not as elements.

The swallowed column is a probe, not the answer. `Vessels::is_swallowed` asks whether one point
just past the bead, along the terminal's normal, is inside the union of the lumina; a bead that
fails that probe can still break the surface somewhere else on its sphere. At `bead_um` 4000 nine
beads probe as swallowed and all 33 terminals carry a face. The count is a warning that a
condition may have nowhere to live; the line the mesher prints after the run, how many terminals
of each tree carry a face, is what a study has to go by.

`wall_um` above 0.8 times the bead radius is refused, so the two must be chosen together: at
`bead_um` 1655.8 the bound is 1324.64 um, so a `wall_um` of 1325 is refused by 0.4 um. The
example scene uses `bead_um` 1655.8, the thinnest radius a cutoff of 1600 um keeps, with
`wall_um` 1324.

A bead is *swallowed* when another lumen covers it, which the trees of these sets do often,
because they are generated independently and pass through each other. A swallowed bead is not on
the boundary of the tissue, so it carries no face and its condition has nowhere to live. It is
*clipped* when any part of the sphere reaches outside the block, tested on the bead's own extent
along each axis and not on its centre, and *coincident* when another tree's terminal sits at the
same point. All three are counted and reported rather than hidden.

Two beads of different trees can also come close, and that is a trap of its own. A bead is never
smaller than the radius of the terminal it stands on, so `bead_um` is a floor and not the size:
on the current set of 10, 22 of the 33 beads are larger than a `bead_um` of 1200 because their
terminals are. The closest pair of two trees is an arterial terminal of 1166.9 um at
(64026, 75176, 17469) um and a venous one of 1830.1 um, 2484 um away. The arterial bead is the
1200 um the scene asks for, the venous one is the 1830.1 um of its own vessel, and the two
overlap by 547 um: the mesh carves them as one cavity carrying both an arterial terminal face
and a venous one, with no tissue between those faces at all. No `bead_um` separates them, since
the two terminal vessels themselves overlap by 513 um. What comes that close is the trees, which
are generated independently and pass through each other.

The cost of it is not only in the model. The 399 Pa the study holds between the two trees falls
across the waist of that cavity, and 126,910 um/s runs through it, 7 times the 17,426 um/s which
is the fastest flow more than 2 mm away from the pair and 144 times the median of 881 um/s. The
time step of the transport follows the fastest element, and all 19 elements of the mesh whose
Courant rate is over 1,000 /s are at this one pair, so one pair of terminals sets the cost of a
run ([what the gadoxetate run costs](../results/2026-12-vessels-ged-runtime.md)).
The line after the per-tree counts names the closest pair of two trees and the gap between their
beads, and where the gap is under `wall_um` either the `bead_um` which would open it or, where
the terminals' own radii already fill the room, that none will.

Coincident terminals are the sharp edge of this, and on the regenerated sets they are the rule
rather than the exception. On set 10, 12 of the 15 distinct terminal points carry an `A`, a `P`
**and** a `V` terminal at exactly the same coordinates: 36 of the 39 terminals share their point.
Three beads at one point are one sphere of one radius, each face of it is within tolerance of all
three and equally far from each, so the tie falls to whichever bead comes first in the domain's
surface list, which is the order of the terminal table.

That order is not a tree order, and the consequence for `V` is not an accident of it. In
`Rectangle_quad_10` the `A` and the `V` terminal of one table row sit at exactly the same point,
and a row is read `A`, `P`, `V`, so a `V` bead is always preceded by the `A` bead of its own row
at its own place. The `P` terminal of a row sits at another point of the same lattice, and
whether an `A` or a `P` wins a given point depends only on which row comes first. Measured on the
example scene as it was then: 6 points to `A`, 6 to `P`, 2 points swallowed outright, and
`A_terminal` ended with 1244 faces, `P_terminal` with 1205 and **`V_terminal` with none at all**.
The draining tree had no outflow boundary in the mesh. The geometry is reported, not repaired -
the mesher will not invent a partition of a sphere three trees claim - but a transport study needs
terminal points that differ between the trees.

The sets regenerated on 2026-12-01 give each tree its own terminal points, and the count is the
check: `coincident` is 0 for `A`, `P` and `V` in all four sets, from 10 to 10000, and all three
trees carry faces of their own. The passage above stands as what the report would say if that ever
changed again.

A terminal at a node where several segments of its own tree meet is refused, and so is a terminal
listed twice: the first is no leaf, so the tree does not end there, and the second would impose
one condition on one disc twice. A root which `start_edge` names but which is no node of its tree
is refused too.

### Why a terminal can be a point

A carved terminal sets the size of the whole mesh. A bead has to be larger than an element or no
face can be tagged on it - the contract is `wall_um <= 0.8 * bead_um` - so a bead of radius \(R\)
needs \(R \ge 1.25 h\), and one bead then takes at least \((4/3)\pi(1.25h)^3 = 8.2 h^3\) of
tissue. For \(N\) terminals allowed to take a fraction \(f\) of a block of volume \(V\),

$$
\text{elements} \approx \frac{6V}{h^3} = \frac{49 N}{f}
$$

independent of the block: about a thousand elements per terminal at \(f = 5\,\%\). Measured on
the 100 x 100 x 20 mm liver block of `rectangle.ply`, with one size everywhere, every vessel
pruned, and only the beads carved, on an earlier generation of the sets:

| set | terminals | `h` | `bead_um` | result |
| --- | --- | --- | --- | --- |
| 10 | 33 | 3000 um | 3750 um | 204,181 tetrahedra, 27 s |
| 100 | 303 | 1600 um | 2000 um | 1,446,727 tetrahedra, 154 s |
| 1000 | 3003 | 1000 um | 1250 um | no mesh, 647 s |

Set 1000 does not fail for want of memory or time. Its 3003 beads take 23,141 mm^3, 11.6 % of the
block, and at that density they percolate: they join into a connected sheet of carved-out volume
which severs a corner of the tissue, and the single-piece check refuses the result. Carved
terminals are not merely expensive at this size, they stop producing a valid domain.

The sets regenerated on 2026-12-01 put every terminal at its own point, so the beads no longer
share spheres and there are more of them to carve. The same scene for the set of 10, with
`mesh.clip` on because a bead at the edge of the block now reaches outside it, comes to 681,413
tetrahedra in 86 s, where the 33 beads take 7160 mm^3 of tissue. The rows for the sets of 100 and
1000 have not been measured again on these files.

Grading the size down to the walls costs more again - the same set of 10 at `radius_cutoff_um`
1600, `bead_um` 1655.8 and `wall_um` 1324 came to 1,342,162 tetrahedra, and the set of 100 at
`bead_um` 1400 and `wall_um` 1120 to 3,195,893.

A point terminal asks one thing of the cutoff in exchange. A point inside a lumen the mesh
carved is in the void, not in the tissue, and a source has no cell there: with a cutoff low
enough to carve the branch a terminal ends, every terminal of that branch is in its own lumen.
The report counts them as `swallowed` and the line before the mesher says how many sit inside a
carved lumen. A cutoff above the thickest vessel carves nothing and the question does not arise.

With `mesh.terminals` at `points`, a `radius_cutoff_um` above the thickest vessel (4070.0 um in
every set) and `wall_um` equal to `interior_um`, nothing is carved and the mesh is the block:

| set | terminals | `h` | tetrahedra | vertices | wall clock | peak memory | lumen left in place |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 33 | 3000 um | 117,984 | 22,663 | 12 s | 416 MB | 13,686 mm^3 (6.84 %) |
| 100 | 303 | 2000 um | 313,132 | 57,968 | 12 s | 428 MB | 17,472 mm^3 (8.74 %) |
| 1000 | 3003 | 1500 um | 852,552 | 154,284 | 40 s | 577 MB | 21,749 mm^3 (10.87 %) |
| 10000 | 30,003 | 1500 um | 852,552 | 154,284 | 43 s | 610 MB | 25,380 mm^3 (12.69 %) |

The sets of 1000 and 10000 produce the same mesh, to the vertex, at the same size: the tree no
longer enters it. Only the wall clock separates them, and that is the machine rather than the
work - repeated runs of one scene on one idle workstation differ by a factor of two. Quality is better too, because a uniform mesh has no cut to distort it - the
set of 10 came out with dihedral angles between 20.3 and 144.9 degrees, against 0.03 to 177.9 for
the carved mesh of the same set.

The porosity field accounts for 12,213 of the 13,686 mm^3 for the set of 10, and 23,908 of 25,380
mm^3 for the set of 10000. The difference is lumen outside the block: the trees are generated
over x and y from -5 to 110 mm, and the block is the 0 to 100 mm of `rectangle.ply`, so the roots
and the first branches lie where the mesh is not.

### The vessel files

The mesh no longer holds the anatomy, so `voxstrata mesh` writes it beside the mesh. `vessels.vtp`
is the four trees as polylines, one two-point line per segment, with `radius_um` and
`pressure_Pa` on the points and `tree` and `meshed` on the lines; `terminals.vtu` is the terminal
table as points, with `tree`, `radius_um`, `pressure_Pa`, `flow_um3_per_s`, `unmeshed_branch` and
`inside_block` on the points. Both are written from the graphs and cost no meshing, so they carry
the full tree at every set size - 80,004 segments and 30,003 terminal points for the set of
10000, in 15 MB and 3.7 MB of ASCII. A tree of \(n\) terminals has \(2n - 1\) segments, and
the biliary tree has terminals in the file but none of the tissue, which is why the two counts
are not in the same ratio as the trees.

In ParaView: `Tube` on `vessels.vtp` with the radius varied by `radius_um` draws the trees at
their true width, and colouring that by `pressure_Pa` shows the pressure falling down the tree;
`Glyph` on `terminals.vtu` coloured by `tree` shows where each tree meets the tissue; and
`Threshold` on `mesh.vtu` by `porosity` cuts the unmeshed lumina out of the tissue block. The
arrays of both files are point arrays, because `Glyph` and `Tube` carry point data onto the
geometry they draw and leave cell data behind.

### The size field and the tolerances

\(h(x) = \min(h_i, h_w(r(x)) + g\, d(x))\), with \(d\) the distance to the nearest wall,
\(r\) the radius of the vessel whose wall is nearest, \(h_w(r) =
\operatorname{clamp}(r/2, \mathtt{wall\_um}, h_i)\) and \(g = 0.3\): about 13 elements around
each vessel, falling back to the interior size \(h_i\) over about
\(\ln(h_i / h_w) / g\) elements. Both the distance and the radius come from one search of the
same R-tree the level set uses.

`wall_um` above 0.8 times the radius of the thinnest meshed vessel is refused, as it is for 3D
lobules: above it the cut strays farther from the wall than any workable tolerance and the faces
come back untagged. An `interior_um` more than 64 times the smallest size the field asks for is
refused too, because the background grid cannot be adapted down that far. Raising
`radius_cutoff_um` raises the first bound with it, which is how the two knobs are tied together:
\(r^*\) is the smallest vessel the mesh can afford to resolve.

Every surface states two tolerances. `tol` is the chord bound above, which holds where the
surface is smooth. `crease_tol` is how far a face on it may lie where it is kinked: where two
lumina cross, and at every joint of a tree, the union has a concave crease, and the level-set cut
strays there by a fraction of an element however fine the mesh is, because the feature is sharp
and the error does not fall with `h^2 / r`. A face no surface claims within its own `tol` is
offered again to the surfaces within their `crease_tol`, by the same precedence. The walls and
the beads take `CREASE_OVER_SIZE` = 1.5 element sizes, and every other surface here has
`crease_tol` equal to its `tol`, which is the value that changes nothing. One element size was
tried first and is not enough: measured on set 10 the cut strays by 0.26, 0.29, 1.04, 1.08, 1.15
and 1.40 of an element at a crossing or a bead-wall crease, against a chord tolerance of 0.125 of
one, and the faces beyond 1.0 came back untagged and failed the mesh. 1.5 covers every
measurement with room; the cost of a loose crease allowance is only that a face at a crease may
take the neighbouring surface's tag, and at a crease the two surfaces meet.

A face takes the tag of a surface it lies within tolerance of, the surfaces claiming in this
order: the planes \(z\) of the block (tolerance \(h_{\min}/100\), which is drift, not
curvature), the **terminal beads**, the vessel walls (\(\mathrm{tol} = (2 h_w)^2 / (8 r)\), a
chord bound as for the lobule tubes), and the four lateral sides (\(2 h_i\)). A bead is a sphere
and takes a chord bound of its own, \((2 h_w)^2 / (8 R)\), widened to the crease allowance where
it meets its vessel.

The beads claim **before** the walls, and they are **clipped** where their vessel takes over.
Both halves are needed. A bead of exactly its vessel's radius is the capsule's own end ball, so
every face of it is within the wall's tolerance too, and with the walls claiming first such a
terminal would carry no face at all. But a sphere's chord bound is a distance along its own
normal, and where the sphere runs tangent to its vessel it reaches the cylinder for a whole
element behind the terminal node: a point of the cylinder at axial distance \(s\) behind the
node is only \(\sqrt{s^2 + r^2} - R\) from the sphere. Claiming first and unclipped, a bead took
that ring of wall as its own: measured on the synthetic fixture it reported half its area again,
and the terminal pressure of a study would have been imposed on vessel wall, which the design
forbids.

The clip is the circle where the sphere leaves its vessel, at \(s_0 = \sqrt{R^2 - r^2}\) behind
the node with \(r\) the preterminal radius, plus half an element, because the mesher places a
whole face and cannot split the band of faces that straddles the circle. In front of it the
sphere is the boundary of the union and the bead owns it; behind it the cylinder is, and the bead
does not reach there at any tolerance. A bead whose branch the cutoff dropped has no vessel
behind it and is not clipped at all, which is every bead of the example scene. On the fixture,
where the elements are half the bead's radius and that straddling band is therefore a third of
the hemisphere, the bead ends with 1.11 times the area of the hemisphere it stands on; the error
is the width of one element and falls with it.

### Tags and the report

`tissue` is the volume tag. The face tags are `A_terminal`, `P_terminal` and `V_terminal` for the
terminal beads, `vessel_wall` for the lateral surface of the `A`, `P` and `V` lumina, `bile_wall`
for the biliary tree's, and `block` for the six sides of the block.

`quality.json` carries a `vessels` object: `union_mm3`, the volume of the whole void the mesh cut
out, the lumina and the terminal beads together, sampled on a jittered million-point grid rather
than summed over the segments, which would count every joint twice and over-report by a third on
these sets; `beads_mm3`, how much of that void is tissue the beads take rather than lumen, which
is the price of the beads and is measured the same way; `unmeshed_mm3`, the same measure of what
the cutoff dropped; `below_cutoff`, how many segments those are; `unreachable`, how many of
those were thick enough themselves and went only because the root no longer reaches them; and
`terminals`, one entry per tree with how many terminals its table `listed`, how many of them sit
on a branch the cutoff dropped (`unmeshed_branch`), how many carry a face of the mesh
(`with_face`), how many have no tissue where their condition belongs (`swallowed`: with beads,
how many another lumen covers; with points, how many sit inside a lumen the mesh carved, their
own included), how many reach outside the block and how many share their point with another
tree's. `with_face` is the number a study stands or falls on, and it is not `listed`: the mesher
prints it per tree after the mesh, and says so plainly when a tree has no boundary condition at
all. With points there is no face to count, so the line after the mesh says instead that each
terminal is a point a study imposes its condition at as a source. The mesher logs the
unmeshed volume as a fraction of the block as well.

`terminals.json` holds one row per terminal: `tree`, `at_um`, `radius_um` and `disc_area_mm2` for
the terminal itself, `bead_radius_um` and `bead_area_mm2` for the bead that stands in for it, and
`unmeshed_branch`. A `bead_area_mm2` of 0 is a terminal with no boundary face at all, swallowed,
clipped away, or beaten to its faces by a coincident terminal of a tree earlier in the precedence.

### The porosity field

The mesh carves the kept lumina and the beads; the vessels below the cutoff are not carved, so the
tissue mesh stands in their space. That volume is carried rather than lost. `mesh.json` gains a
cell field `porosity`, the share of each tetrahedron that is tissue: 1.0 where no dropped capsule
reaches, and otherwise \(1 - n/64\) from 64 sample points of a cube folded into the tetrahedron,
counting a point only when it is inside a dropped capsule **and** outside every meshed one, so a
lumen the mesh already carves is not counted twice. `voxstrata mesh` writes it to `cells.vtu` for
ParaView.

The field is checked against the independent Monte Carlo estimate of the same volume, and the
mesher logs both: on the example scene it accounts for 2518 mm^3 of the 2517 mm^3 the cutoff
dropped, and 34,163 of the 649,771 tetrahedra hold some unmeshed lumen.

## Verification

- The mesher: tags preserved (every area and tagged edge of the input in the mesh, chains
  between parts of one area included), the size field honoured within the edge ratio bounds,
  the quality bounds, the same mesh twice, and errors naming the place for crossings, overlaps,
  gaps between areas and untagged boundaries (`crates/mesher/tests`).
- The lobules (`crates/mesher/tests/lobules.rs`): area and wall lengths of one lobule and of a
  ring of 7 against the analytic geometry, the zonation 0 on the corner walls, 1 on the centre
  walls and monotone between them, seeded jitter, and the quality bounds over a sweep of the
  parameters; their signed distances (`crates/lobules/tests/geometry.rs`): the level set zero on
  the walls and the border, the wall distance naming the nearest vein, and every tissue point of
  a 2 um grid inside the box.
- The 3D lobules (`crates/lobules/tests/lobules3d.rs`): the control heights, the plane \(z = 0\)
  as the 2D lobule, straight axes without jitter and the jitter seeded per height, the nearest
  point against dense sampling, the tube distances, the sign of the tissue, the position on and
  between the walls and the size field against their formulas (`wall_um` at small vessels too),
  and the refusals with their places (walls too close, a vessel reaching the border,
  a fold, a `wall_um` above 0.8 times the smaller radius, invalid input; proven or not).
- The vessels (`crates/vessels/tests`): the radius from the volume against the generator's own,
  both column shapes of the files, the root the start edge names, the signed distance and the
  union volume against the analytic capsules, the cutoff pruning a tree back to its root while
  every listed terminal keeps its bead, which beads are swallowed, the porosity of a tetrahedron
  against the capsules it holds, the domain passing the mesher's own checks with every tag
  present, and the refusals with their numbers (a `wall_um` too large for the thinnest wall or
  bead, an `interior_um` the grid cannot reach, terminals outside the block without `clip`). The wiring through a scene is tested
  in `crates/mesh/tests/vessels.rs`, on a synthetic set written in the shape of the real files.
- The volume mesher (`crates/mesher/tests/volume.rs`): a straight tube's walls on the cylinder,
  a straight lobule as the prism with its exact volume and the pinned hash of its mesh
  (`straight_lobule_is_a_prism`), the faces at a crease of a tube with the border the tube's
  (`tube_faces_near_the_border_are_the_tubes`), the same mesh twice, every face of a ring of 7
  tagged and one piece, the specs at the edge of the contract meshed or refused, the errors
  (bounds which cut the domain, two pieces, an untagged face), the validation of a `TetMesh`,
  its round trips through a DMPlex and JSON, and the quality sweep of 3D lobules
  (`lobule_3d_quality_heavy`, in the release step of `scripts/check.sh`); the final optimisation
  pass raises the smallest dihedral angle of a cut ball and keeps its volume and wall
  (`optimize_improves_a_cut_and_keeps_its_wall`, `crates/mesher/src/mmg.rs`).
- The zonation of 3D lobules is the exact position at the vertices, bit for bit
  (`zonation_map_3d_is_the_exact_position`, `crates/simulation`).
- In runs: the mesh of a gmsh file through the mesher's mesh and through the file are the same
  (`from_generated_matches_load_of_the_same_mesh`); the lobule scene loads with its tags and area
  on 1 to 3 processes (`lobule_scene_loads`), and a 3D one with its volume and face tags and its
  volume on 1 and 2 processes, its labels on the refined mesh (`lobule_3d_scene_loads`), its
  tetrahedra the same after the round trip through a DMPlex
  (`tet_mesh_round_trips_through_dmplex`); an error of the mesher on process 0 ends every
  process with the error (`mesher_failure_on_process_0_stops_all`); and the coupled tests run on
  the generated lobule: conservation, agreement of 1, 2 and 3 processes, and the convergence of
  the driven coupling in the split step ([Cell models](cells.md#verification)).
- Through the binary (`crates/voxstrata/tests/mesh3d.rs`): `voxstrata mesh` of a 3D lobule (the
  steps of the mesher and the quality line, `mesh.json`, `mesh.vtu` of its tetrahedra and
  `faces.vtu` of its tagged faces) and `faces.vtu` in 2D; `voxstrata run` of a 3D study meshes,
  solves the flow and carries a tracer, writing the VTU files and `summary.json`
  (`run_of_a_3d_lobule_writes_vtu_and_summary`), and an error of the generator on process 0
  stops both processes. The browser build meshes a 3D lobule as the native one does, bit for bit
  (`lobule_3d_runs_in_the_browser_build`, `wasm/host`), the slab of the
  [lobule demo](../demo.md) too (`slab_fits_the_browser`).
