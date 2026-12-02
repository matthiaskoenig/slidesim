# slidesim: lobules in 3D

Status: design, 2026-11-29. Item 1 of the roadmap after the parallelism plan. The user picked the
approach (tetrahedra, vessels cut out by Mmg's level-set mode) on 2026-11-29.

## Intent

The user wants the lobule in 3D: "a real volume filled", not an extruded slice, with the inflows
(portal tracts) and outflows (central veins) placed per lobule and jittered in 3D. Today every
lobule is a 2D slice, and the whole solver works on 2D triangle meshes only
(`crates/pde/src/discretization.rs:249`). The 3D lobule is the next science step (the sinusoidal
flow from the portal tracts to the central vein is a 3D flow, and its zonation follows the 3D
distances to the vessels) and the 3D examples become part of the public showcase (roadmap item 3).

## What exists

- `crates/mesher/src/lobules.rs` generates the 2D lobules (`LobuleSpec` in
  `crates/contracts/src/scene.rs`, [contracts](../../contracts.md), the `lobules` source;
  [meshing](../../methods/meshing.md#ideal-lobules)): central veins on a hexagonal lattice, each
  displaced by a seeded point of the disc of radius `jitter R`, the tissue the union of their
  Voronoi cells within `rings`, portal veins at the cell corners, the veins as holes with tagged
  walls, the outer border `outer_tag`. A zonation map `d_p / (d_p + d_c)` is computed on a raster.
- The mesher triangulates with `spade` and adapts with Mmg through PETSc's `DMAdaptMetric`. Mmg
  (with mmg3d and its level-set mode `MMG3D_mmg3dls(mesh, ls, met)`) is built native and for
  wasm32 (`scripts/deps/build-*.sh`), with a 2 GiB memory cap in wasm (patch `mmg-0001`; in
  part C the patch gives Mmg the whole 4 GiB of wasm32).
- libCEED in `crates/ceed` has `h1_lagrange_simplex` for dimension 1 to 3 (tetrahedra). PETSc's
  DMPlex, its distribution and `DMRefine` are dimension-generic.
- 2D only: the geometry, mass, transport and velocity qfunctions (`crates/pde/qfunctions/*.h`),
  the discretization gate (`dim != 2`, test `three_dimensions_are_unsupported`), the wall fluxes
  (edge integrals, um^2/s), the balances, the pinched-vertex split of `crates/mesh`, the tag
  convention (2 area, 1 edge), result/1, VTU and raster output (`crates/simulation`), and the
  viewer.
- The master design planned an octree hex mesh with p4est from label volumes for milestone 7.

## Goals

1. **3D lobule scenes.** `scene/1` with `dimension: 3` and the `lobules` source gives a block of
   lobules of height `H` along z: central veins and portal tracts are tubes along z, each the
   tube around a smooth curve whose position is jittered in 3D. The tissue between them is a
   filled tetrahedral volume whose vessel walls conform to the tubes.
2. **The solvers run on it.** Darcy perfusion, the transport of every field (algebraic flux
   correction, BDF2 with its fallback) and the driven coupling of the cells run on P1 tetrahedra,
   on 1 to n processes, with the same guarantees as in 2D: no negative value of any field or cell
   state, balances that close, and the summaries and outputs of 2D.
3. **Correct in 3D.** Manufactured solutions on tetrahedra converge at the order of P1 (2 in L2
   for diffusion and Darcy pressure under uniform refinement). A 3D lobule with straight vessels
   (no jitter) is a prism of the 2D lobule, and its z-independent solution agrees with the 2D
   run of the same lobule: pressure, velocity, the outlet of a tracer and the S uptake of SPT
   within 1 % of the 2D run's largest value, at matched mesh sizes.
4. **2D does not move.** Every 2D test, fixture and example gives the results of `main` at the
   point the part branches off, within rounding (relative 1e-12 on fields and summaries), except
   where a ruling below changes a 2D input on purpose (it names those). The dimension-generic code
   may reorder floating-point operations; fixtures compared bitwise are then regenerated in a
   commit of their own that states the largest deviation found.
5. **Results and viewing.** A 3D run writes its result (fields over the tetrahedra, cell values
   per tetrahedron, the tagged vessel faces) and VTU for ParaView. The viewer opens a 3D result
   and shows an axis-aligned slice (x, y or z, with its position on a slider) with every 2D
   feature on it: field colours, cell values, the vessel walls cut by the plane as outlines, the
   probe and the time course.
6. **Examples.** Native 3D examples of perfusion and of SPT (the regimes of the driven coupling),
   a 3D example result on the docs site (generated in CI like the 2D one), and a 3D slab in the
   live demo in the browser.

## Non-goals

- Branching vessels, vessel lumens with their own flow (the vessels stay boundaries of fixed
  pressure, as in 2D), septa or capsule as conforming interfaces.
- 3D from slides or label volumes (serial sections). The level-set route of this design extends
  to that later (a signed distance from a label volume), so the octree route of the master design
  is replaced, not postponed.
- Parallel meshing (ParMmg). Process 0 meshes, as in 2D, and the mesh is distributed.
- Volume rendering, 3D surface views and arbitrary slice planes in the viewer (milestone 7).
- Raster output of 3D results.

## Anti-goals

- A second solver: one dimension-generic code path, with the dimension as a parameter, and
  per-dimension code only where libCEED's qfunctions need it. No copies of the 2D operators. Where
  this and bitwise 2D results conflict, the single code path wins (goal 4).
- Stepped or staircase vessel walls.
- A 3D example that is too slow or too large to rerun (the native examples run within the CPU
  budget of a workstation, the browser slab in the demo).
- Any change to 2D results that the rulings do not name.

## Approaches

1. **Tetrahedra, vessels cut out by Mmg's level-set mode (chosen by the user).** The vessels are
   given by their signed distance; Mmg cuts the zero level set out of a background tetrahedral
   mesh and adapts to the size field in one call. Conforming walls, MIT and LGPL licences as
   today, runs in wasm. Cost: direct calls of Mmg's API (PETSc does not expose its level-set
   mode).
2. Octree hex mesh with p4est (the master design). Good for label volumes, but GPL, stepped walls
   that spoil the wall fluxes, and no hex basis in `crates/ceed`.
3. Extrusion of the 2D lobule with the vessels shifted per layer. Cheapest, but the extruded slice
   the user ruled out.

## Geometry

Let `R` be `lobule_radius_um`, `H` the height, `s` the spacing of the control heights along z.

- **Control heights** `z_k = k H / m` for `k = 0..m`, with `m = max(1, round(H / s))`.
- **Central veins.** The lattice points of the 2D generator (spacing `sqrt(3) R`, ring by ring)
  out to `rings + 1` (the outer ring is a ghost ring that bounds the tissue and is not meshed). At
  every control height each central vein is displaced by its own seeded uniform point of the disc
  of radius `jitter R` (seeded from `seed`, the vein and `k`; the 2D draw order stays as it is).
  The vein's axis is the centripetal Catmull-Rom curve through its control points (end tangents
  by reflection), so the vein wanders and tilts between the heights.
- **Portal tracts.** At every control height, the Voronoi corners of the displaced central veins
  (where three cells meet) are the control points of the portal tracts; a corner is matched
  across heights by the three veins that meet there, so each portal tract is one curve. Its axis
  is the Catmull-Rom curve through those points. Portal tracts on the lateral border are kept
  where their corner touches a lobule within `rings`.
- **Tubes.** A vessel is the set of points within its radius (`centre.radius_um`,
  `corner.radius_um`) of its axis. Its signed distance is `|x - c(z*)| - r` with `c(z*)` the
  nearest point of the axis (computed by Newton on the spline segment, not by sampling).
- **Tissue.** The points of `0 <= z <= H` that are outside every tube and whose nearest central
  vein axis (3D distance) is a vein within `rings`. The lateral border is the 3D bisector surface
  between the last ring and the ghost ring.
- **Clearance.** The 2D condition holds per control height, and the generator checks the
  clearance of the curves themselves (smallest distance between any two axes minus both radii, at
  least `2 wall_um`) and refuses a spec that violates it with the two vessels and the height.
- **Tags.** `centre.tag` and `corner.tag` are face tags of the vessel walls, `outer_tag` the face
  tag of the lateral border and of the planes `z = 0` and `z = H` (all no-flow, the planes cut
  the vessels open), `area_tag` the volume tag of the tissue. A boundary face gets its tag from
  the surface its vertices lie on (the nearest of the tubes, the bisector and the two planes,
  within `tol` of Meshing step 5), and a face that no surface claims is an error.
- **Zonation.** `d_p / (d_p + d_c)` with the 3D distances to the nearest portal and central wall,
  evaluated exactly where a consumer samples it (see the ruling on the zonation).
- **Sizes.** The size field of 2D in 3D distances: `wall_um` up to `2 wall_um` from a vessel
  wall, linear to `interior_um` at `10 interior_um`.

## Meshing

(Steps 3 and 4 and the tagging were changed while part A was built: see
[Amended during part A](#amended-during-part-a-2026-11-30).)

Mmg's level-set mode cuts the P1 interpolant of the level set on the mesh it is given, and does
not evaluate the analytic distance again. So the mesh it cuts must already be as fine as the walls
need (my call, from the builder check):

1. A background mesh of the bounding box of the tissue: a structured grid of spacing
   `interior_um`, each cube split into six tetrahedra (Kuhn), extended by one cell beyond the
   tissue. The planes `z = 0, H` are faces of this box.
2. That box is adapted by `mmg3d` (no level set) to the isotropic metric of the size field
   (gradation 1.3 as in 2D), so that it is `wall_um` fine at the walls.
3. The level-set function at the vertices of the adapted box: the smaller of the vessel distance
   (negative inside a tube) and the signed distance to the lateral border (negative outside the
   tissue), so that one zero level set bounds the tissue.
4. One call of `MMG3D_mmg3dls` with that level set and the same metric; the parts outside the
   tissue are dropped, the faces are tagged, and the mesh becomes a DMPlex with its labels on
   process 0.
5. Quality: no inverted tetrahedron; every wall vertex within `tol = wall_um^2 / (4 r)` of its
   analytic surface (twice the interpolation error of P1 on a wall of radius `r` at size
   `wall_um`; the tagging uses the same `tol`); the smallest dihedral angle in the mesh summary.
   Goal: every dihedral angle at least 5 degrees and 99.9 % at least 15 degrees on the examples; a
   miss is reported, not hidden.
6. The same spec and seed give the same mesh, bitwise, on the same target (like the 2D fixture).

## Amended during part A (2026-11-30)

Part A was built as above with these changes, each measured or proven where the design did not
hold. The text above is the design as written on 2026-11-29.

- **Two cuts in sequence (steps 3 and 4).** Not one `MMG3D_mmg3dls` of `min(vessel, border)`:
  the lateral border is cut first (its level set the 3D bisector distance, negative outside the
  tissue), and the vessels second, on the part the first cut kept, each with the level set and
  the size field evaluated at the vertices of the mesh it cuts. Mmg chamfers the P1 interpolant
  of the minimum by O(h) where a tube meets the border, which left faces off both surfaces,
  slivers and pieces cut off there (4 of 9 test specs had untagged faces); cut in sequence, the
  later cut meets the boundary the earlier one left as a cut meets the planes of the box, and
  every gate improved (the default slab of R 300, H 150: every face tagged, min dihedral angle
  16.6 deg, all angles at least 15 deg, wall deviation 0.81 tol, one piece).
- **Tagging by the surfaces alone.** The surfaces whose largest `|d_s(v)| / tol_s` over the
  vertices of a boundary face is at most 1 claim it, in the order planes, tubes, border (the
  brief's order), and of the first kind that claims it the face takes the surface of the
  smallest; there is no crease band, since after two cuts every face lies on its own surface.
  Here `h_w = wall_um` is the wall size (in 3D without the 2D floor of 12 segments around a
  wall, see the last item) and `h_i = interior_um`. The planes have `tol` 1e-6 um (exact faces of
  the box), the border `min(h_i^2 / R, h_w)` (its P1 cut at the interior size, bounded by the wall
  size, at which it is cut next to the vessels), each tube `h_w^2 / (4 r)` as in step 5: a chord
  of length `h` on a circle of radius `r` lies off it by at most `h^2 / (4 r)` for every chord up
  to the diameter (twice the first-order `h^2 / (8 r)`, which is to first order the distance of
  a chord of `sqrt(2) h`, the longest edge of Mmg's nominal interval), so the tolerance follows a
  wall size near the radius too.
  The order and the bound were added after a large `interior_um` (above about 50 um) let the
  border claim faces of the portal tracts at their crease with it (no flow on a portal wall). The
  bound `h_w` of the border holds near the vessels, where it is cut at the wall size; away from
  them it is cut at `h_i`, and a face of a strongly curved border at a large `interior_um` could
  lie farther than `h_w` from the bisector: an error naming the border and its distance against
  the tolerance, not a wrong tag (none in the sweeps and the meshes at `interior_um` 100). A face
  no surface claims is an error, and so is a mesh of more than one piece.
- **The bend check.** The generator refuses an axis whose smallest radius of curvature (a proven
  lower bound by branch and bound on its Bezier pieces) is below its tube's radius plus
  `2 wall_um`: a tighter bend folds the tube (wall deviations of 1.2 to 1.5 tol measured).
  Control heights close together compared with the jitter are refused this way.
- **The clearances, proven.** The clearance of two axes is their global minimum distance by branch
  and bound on the Bezier pieces (to 1e-3 um); the plan's Newton from the closest control points
  missed interior minima by up to 9.7 um. A central vein or interior portal tract also keeps
  `2 wall_um` from the lateral border (`VesselReachesBorder`, the 3D form of the 2D
  `HoleReachesBorder`). The nearest point of an axis is the best zero of the quintic derivative
  of the squared distance on each segment, isolated and refined by Newton (global, no sampling).
- **Tighter bounds (step 1).** The box is that of the portal tubes in x and y (the Bezier control
  points of the portal axes widened by the corner radius) and exactly `[0, H]` in z, not 0.7 R
  wider; that it contains the tissue is measured, not proven, so the mesher checks it on its
  mesh (a level set negative at a vertex on each side of the box).
- **No 12-segment floor in 3D; the caps met (the user's decision, 2026-11-30).** With the 2D
  floor of the wall size, `min(wall_um, 2 pi r / 12)`, the caps were not reachable (the example
  meshes at `wall_um` 16 were 1.05 to 1.9 times over). The user decided that the caps win: in 3D
  the wall size is `wall_um` at every vessel (the 2D lobules keep the floor), and the tolerances
  follow it (tubes `wall_um^2 / (4 r)`, the border at most `wall_um`, the Hausdorff distance
  `wall_um^2 / (8 r)` of the larger tube). Measured at `wall_um` 20 and `interior_um` 50: one
  lobule at `H` 600 244,911 tetrahedra (cap 5 x 10^5), seven lobules at `H` 600 1,770,520 (cap
  2 x 10^6), one lobule at `H` 300 126,413 (cap 1.5 x 10^5), the slab at `H` 150 61,970 (cap
  10^5). The three meshes of one lobule meet the goal of the dihedral angles (smallest 11.1 to
  16.2 degrees); the seven lobules miss it (63 tetrahedra below 5 degrees, the smallest 0.21,
  at a portal wall) at every size within the cap tried (`wall_um` 19 to 22, `interior_um` 40 to
  50). A final optimisation pass of Mmg after the cuts (`-optim`, the surface free within the
  Hausdorff distance of the cuts) lifts every example of one lobule to 16.1 to 16.9 degrees and
  the seven lobules to 4.80 degrees, 2 tetrahedra below 5 at a portal wall, which the user
  accepted (2026-11-30).
  Without the floor nothing bounds the tube tolerance against the radius, so the generator
  refuses a `wall_um` above 0.8 times the smaller vessel radius (the examples' ratio; measured
  for portal tracts of 25 and 20 um: no border face taken at the creases at 0.6 to 0.8 r, some
  in 6 of the 7 meshes at 0.9 to 1.2 r).

The examples' mesh sizes for part C are measured in
[the meshes of 3D lobules](../../results/2026-11-lobule-3d-meshing.md).

## Rulings

| Question | Ruling | Cost if wrong |
|---|---|---|
| Mmg's API | A new crate `crates/mmg-sys` (bindgen on the installed `libmmg3d.h`, linked against the `libmmg` that PETSc already takes in, native and wasm) and a small safe wrapper in `crates/mesher`. No new dependency to build. | A second link path for one library. |
| Scene contract | `dimension: 3` with `mesh.format: lobules` takes an optional `axial: {height_um (default 600), spacing_um (default 300)}`; `jitter` applies at every control height. `axial` with `dimension: 2` is refused. The 2D source is unchanged. `polygons` stays 2D (refused with `dimension: 3`); `gmsh` keeps taking 3D tetrahedral meshes, as `Mesh::load` does today, so part B tests on gmsh and box meshes without waiting for part A. | One contract key more. |
| Zonation | The generated zonation becomes a P1 field on each mesh level: the exact `d_p / (d_p + d_c)` at the level's vertices, interpolated linearly in its elements, and its gradient the elementwise gradient of that field (the analytic gradient jumps on the medial surfaces between vessels). Same in 2D and 3D; `zonation.um_per_px` and the raster go. This is the one 2D change on purpose: the 2D lobule results move (values and the direction of the perfusion), and their fixtures and the numbers in `docs/results` that depend on them are regenerated in a commit of their own that says so and reports the change of the headline numbers. `maps` (rasters read from files) stay 2D and are refused in a 3D scene. | 2D lobule fixtures and results change once. |
| Permeability in 3D | The 2D formula of `crates/pde/src/flow.rs:54` unchanged, with 3D vectors: `K = k_across I + (k_along - k_across) g g^T / (\|g\|^2 + g0^2)`, `g` the gradient of the direction map, so `k_across` acts in both directions across it and the blend to `k_across I` where `g = 0` stays. | None beyond 2D. |
| Wall fluxes and balances | Boundary-face integrals (um^3/s), the amounts per volume in um^3; the summaries keep their keys, with the units in `docs/contracts.md` stated per dimension. | None. |
| Multigrid in 3D | The hierarchy and smoothers of 2D, built the same way; the iteration counts per Newton step are reported on the examples, and a growth of more than 2 times from the coarse to the fine example is a finding, not a gate. | A 3D preconditioner change later. |
| Results | result/1 generalised and versioned `result/2`: `mesh/vertices` (n x dim), `mesh/cells` (n x 3 triangles or n x 4 tetrahedra), `mesh/element`, tags `{name, dim}` with `dim` the dimension of the tagged entity, and `mesh/facets` (the tagged boundary entities, vertex pairs in 2D, triples in 3D). All consumers (the viewer, the docs, the tests, the CI example job) move to `result/2`; no reader of result/1 stays. | One contract bump. |
| Viewer | A 3D result opens on a z slice at mid-height. The slice is cut on the CPU from the tetrahedra (each cut tetrahedron gives one triangle or quad, P1 values interpolated exactly on the plane, cell values flat per tetrahedron), and the existing 2D passes draw it; the vessel outlines are the cut of the tagged faces. Slicing a frame of 10^6 tetrahedra stays under 100 ms in Chromium. | A GPU slicer later if large results are slow. |
| Size of the examples | The caps count the tetrahedra of the finest level (the one the fields, cells and results live on), and the caps win over the sizes: the builder picks `wall_um`, `interior_um` and `refinements` (0 is expected in 3D) to meet them and records the counts. Native: one lobule (`rings` 0) at `H` 600, at most 5 x 10^5 tetrahedra; seven lobules (`rings` 1) at `H` 600, at most 2 x 10^6, each example within 1 h on 10 CPUs. CI `viewer_example`: one lobule of `H` 300, at most 1.5 x 10^5, within 20 min on the docs runner, its store at most 200 MB. Browser: a slab of one lobule of `H` 150, at most 10^5 tetrahedra, meshed in the browser, its first frame within 60 s. | Larger examples on the larger machine later. |
| Where the 3D examples live | `testdata/studies/lobules3d/` with `perfusion`, `spt_capacity`, `spt_flow` and `viewer_example`; the docs CI runs `viewer_example` like the 2D one. | None. |

## Tests

- Mesher: the level set of known tubes (straight, tilted, wandering) against their analytic
  distance; the walls of a meshed straight vessel against the cylinder (Hausdorff); tags of every
  boundary face; the clearance error; determinism; the quality bounds; a lobule with `jitter` 0 is
  invariant along z (its vessels are straight).
- Solver: manufactured solutions on tetrahedra (diffusion, advection-diffusion under AFC, Darcy)
  with the observed order; conservation and non-negativity under the stiff sinks of the 2D tests;
  1, 2 and 3 processes agree; the unsupported-dimension test becomes a 3D test.
- Prism check: the straight 3D lobule against the 2D lobule (goal 3).
- 2D regression: the full 2D suite and the 2D examples bitwise, except the zonation fixtures.
- Viewer: unit tests of the slicer (a tetrahedron cut in every case, exact P1 values on the
  plane), the 3D example result end to end (open, slice, scrub, probe equals the interpolated
  store value to 1e-6 relative), the browser slab in the live page.

## Base and order

Every part branches off `main` (which has the driven coupling since #7). The baseline of goal 4
is `main` at the point each part branches off.

Three pull requests, each with its own plan:

- **A: generator and mesher** (`crates/mmg-sys`, `crates/mesher`, the scene contract, the mesh
  summary, VTU of the mesh, the zonation ruling). It touches no solver code, so it runs while
  the parallelism plan finishes.
- **B: the solvers in 3D** (qfunctions, discretization, Darcy, transport and AFC, fluxes,
  balances, cells, multigrid, the prism check). It changes the code the parallelism plan changes,
  so it starts after the first parallelism pull request is merged.
- **C: results, viewer and examples** (`result/2`, VTU of results, the slicer, the examples, the
  docs site, the live slab, the master design updated to the tetrahedral route).

CPU budget: at most 10 CPUs in total. While both plans run, the 3D track uses CPUs 5-9 and the
parallelism track 0-4, and the 3D track pauses while the parallelism plan measures its scaling
over all 10.

## Left to the builder

The names of functions and modules, the Newton details of the nearest point on a spline, the
background grid's exact extent, the storage of the face tags in the DMPlex, the qfunction layout
for 3D, the slicer's data structures, and the wording of errors and docs.
