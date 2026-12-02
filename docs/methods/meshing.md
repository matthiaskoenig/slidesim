# Meshing

A scene gives its mesh in one of three ways (`mesh.format` of
[`scene/1`](../contracts.md#mesh-sources)): a gmsh file, which slidesim reads, or tagged polygons or
parametric lobules, which slidesim meshes itself when a run loads the scene. The mesher (crate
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

`slidesim mesh` writes the mesh of a scene without a run ([usage](../usage.md#meshes)). An input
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

`slidesim mesh` and `slidesim run` print a line as each step ends, with its counts and the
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

The quality of a 3D mesh (`quality.json` of `slidesim mesh`, and the line a run prints) is the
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

## Verification

- The mesher: tags preserved (every area and tagged edge of the input in the mesh, chains
  between parts of one area included), the size field honoured within the edge ratio bounds,
  the quality bounds, the same mesh twice, and errors naming the place for crossings, overlaps,
  gaps between areas and untagged boundaries (`crates/mesher/tests`).
- The lobules: area and wall lengths of one lobule and of a ring of 7 against the analytic
  geometry, the zonation 0 on the corner walls, 1 on the centre walls and monotone between them,
  seeded jitter, and the quality bounds over a sweep of the parameters.
- The 3D lobules (`crates/mesher/tests/lobules3d.rs`): the control heights, the plane \(z = 0\)
  as the 2D lobule, straight axes without jitter and the jitter seeded per height, the nearest
  point against dense sampling, the tube distances, the sign of the tissue, the position on and
  between the walls and the size field against their formulas (`wall_um` at small vessels too),
  and the refusals with their places (walls too close, a vessel reaching the border,
  a fold, a `wall_um` above 0.8 times the smaller radius, invalid input; proven or not).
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
- Through the binary (`crates/slidesim/tests/mesh3d.rs`): `slidesim mesh` of a 3D lobule (the
  steps of the mesher and the quality line, `mesh.json`, `mesh.vtu` of its tetrahedra and
  `faces.vtu` of its tagged faces) and `faces.vtu` in 2D; `slidesim run` of a 3D study meshes,
  solves the flow and carries a tracer, writing the VTU files and `summary.json`
  (`run_of_a_3d_lobule_writes_vtu_and_summary`), and an error of the generator on process 0
  stops both processes. The browser build meshes a 3D lobule as the native one does, bit for bit
  (`lobule_3d_runs_in_the_browser_build`, `wasm/host`), the slab of the
  [lobule demo](../demo.md) too (`slab_fits_the_browser`).
