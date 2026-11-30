# The meshes of 3D lobules

Status: 2026-11-30, slidesim branch `feat/lobule-3d-mmg-pass` (part A of the 3D lobules, spec
`docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md`: generator and mesher). The
examples were measured with the final optimisation pass of Mmg (this branch, after the 12-segment
floor of the wall size was dropped in 3D, 818a340); the numbers without the pass, on 818a340,
are kept below where they explain a choice, and the section on the tags at the creases was
measured with the floor (817b5d6, its fix on 81d6c37).

Verdict: by the user's decision of 2026-11-30 the caps of the examples win over the floor of the
wall size, so in 3D the wall size is `wall_um` at every vessel. At `wall_um` 20 and `interior_um` 50
**every example meets its cap of tetrahedra**: one lobule of 600 um 2.5 x 10^5 (cap 5 x 10^5), seven
lobules of 600 um 1.8 x 10^6 (cap 2 x 10^6), one lobule of 300 um 1.3 x 10^5 (cap 1.5 x 10^5) and
the slab of 150 um 6.4 x 10^4 (cap 10^5). After the cuts a final optimisation pass of Mmg improves
the elements. The three meshes of one lobule **meet the goal of the dihedral angles** (smallest 16.1
to 16.9 degrees, so every angle at least 15 degrees) with the walls within 0.58 to 0.63 of their
tolerance. **The seven lobules miss it by 2 tetrahedra**: their smallest angle is 4.80 degrees (0.21
and 63 tetrahedra below 5 degrees without the pass), at a portal wall, with the walls within 0.94 of
the tolerance; the user accepted this (2026-11-30).

## Setup

- `slidesim mesh` of a scene of 3D lobules, release build against the `native-opt`
  dependencies, `/usr/bin/time -v` for the wall time, the CPU time and the peak memory (its whole
  run: meshing, `mesh.json`, `mesh.vtu`, `faces.vtu`). One run per core, `nice -n 10`, under
  `scripts/lib/proc.sh`: the examples with the pass on the E-cores 16 to 19 of an Intel Core
  i7-12700, the earlier runs (without the pass) on the P-cores `taskset -c 6` or `-c 8` (cores 3
  and 4, the other hyperthread idle). Mmg runs on one thread. Other sessions loaded the machine
  during these runs (a load of up to 200), so the wall times are of a shared core (the share of
  a CPU the run got is given) and the CPU times the better measure.
- The scenes: `lobule_radius_um` 300, `centre.radius_um` 30, `corner.radius_um` 25 (the 2D
  examples' values), `jitter` 0.1, `seed` 0, `axial.spacing_um` 300 (the default), `rings` and
  `axial.height_um` as in the tables:

```json
{"version": "scene/1", "dimension": 3, "units": {"length": "um"},
 "mesh": {"format": "lobules", "lobule_radius_um": 300.0, "rings": 0, "jitter": 0.1,
  "seed": 0, "centre": {"radius_um": 30.0, "tag": "central_wall"},
  "corner": {"radius_um": 25.0, "tag": "portal_wall"}, "outer_tag": "field_cut",
  "area_tag": "tissue", "size": {"wall_um": 20.0, "interior_um": 50.0},
  "zonation": {"map": "zonation"}, "axial": {"height_um": 600.0, "spacing_um": 300.0}}}
```

- `refinements` 0: the meshes counted are those the fields and cells would live on.

## The examples

At `wall_um` 20 and `interior_um` 50 (the walls: 2 pi r / 20, about 9 edges around a central
vein of 30 um and 8 around a portal tract of 25 um; the tube tolerances `wall_um^2 / (4 r)` 3.3
and 4.0 um):

| Example | Cap | Tetrahedra | Vertices | Dihedral angles (deg) | Share >= 15 deg | Goal | Wall deviation / tol | Edge length / size | Wall time (s) | CPU share | CPU time (s) | Memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one lobule, `rings` 0, H 600 (native) | 5 x 10^5 | 251,069 | 48,168 | 16.57 to 150.71 | 1.0000000 | met | 0.62 | 0.16 to 1.53 | 79.3 | 99 % | 78.3 | 416 |
| seven lobules, `rings` 1, H 600 (native) | 2 x 10^6 | 1,810,594 | 339,558 | 4.80 to 161.29 | 0.9999987 | missed by 2 tetrahedra below 5 deg, accepted | 0.94 | 0.01 to 1.61 | 471.2 | 99 % | 467.5 | 1123 |
| one lobule, `rings` 0, H 300 (CI `viewer_example`) | 1.5 x 10^5 | 130,505 | 25,364 | 16.05 to 152.33 | 1.0000000 | met | 0.63 | 0.13 to 1.44 | 38.4 | 99 % | 37.5 | 405 |
| slab, `rings` 0, H 150 (browser) | 10^5 | 63,974 | 12,855 | 16.92 to 145.55 | 1.0000000 | met | 0.58 | 0.10 to 1.48 | 21.9 | 98 % | 21.0 | 400 |

Without the pass (818a340, on the P-cores): 244,911, 1,770,520, 126,413 and 61,970 tetrahedra,
smallest angles 11.84, 0.21, 11.11 and 16.18 degrees; the pass adds 2 to 3 % of tetrahedra and
about 13 % of the CPU time (61 s of the seven lobules' 468 s).

Every mesh is one piece, every boundary face tagged. Where the smallest dihedral angle sits
(`min_dihedral_at`, and the distance to the nearest vertex of each kind of surface; the lateral
border without the planes):

| Example | At (um) | Portal wall | Lateral border | Planes | Central wall |
|---|---|---|---|---|---|
| `rings` 0, H 600 | (4.6, 279.5, 98.3) | 4.6 | 23.1 | 98.3 | 242.7 |
| `rings` 1, H 600 | (-252.6, -141.6, 90.8) | 2.4 | 316.7 | 90.8 | 242.8 |
| `rings` 0, H 300 | (-157.0, 143.5, 291.6) | 79.4 | 70.2 | 13.0 | 165.6 |
| `rings` 0, H 150 | (-15.0, 43.5, 57.7) | 240.5 | 218.5 | 57.9 | 7.8 |

The two slivers of the seven lobules sit at a portal wall, each with three vertices and a face on
it. Without the pass the seven lobules had 63 tetrahedra below 5 degrees there, 12 below 1
degree, the smallest edge 0.0016 times the size; with the floor the same scene at `wall_um` 16
had 8.8 degrees (3.8 x 10^6 tetrahedra): at the coarser portal walls without it (8 edges around)
Mmg's cuts leave slivers whose wall triangles are themselves degenerate.

The time and memory grow about linearly with the tetrahedra beyond a base of about 400 MB (PETSc's
DMPlex of `mesh.vtu` included): 0.26 ms of CPU (on an E-core) and 0.4 kB per tetrahedron for the
seven lobules. Every example meshes within minutes, far inside the spec's budget of 1 h on 10 CPUs.

The task's brief also asked for the default sizes (`wall_um` 5, `interior_um` 20). Measured once,
on the slab (on 817b5d6; the floor does not bind at `wall_um` 5, below `2 pi r / 12` of both
vessels, so the mesh is the same without it): 965,818 tetrahedra, 15.16 to 159.85 degrees, wall
deviation 0.74, 203 s and 630 MB, 16 times the example size, so about 4 x 10^6 for one lobule of
600 um, far beyond every cap.

## The choice of the sizes

Measured without the pass (818a340), which the sizes were chosen on. Without the floor the count
falls with `wall_um` at every vessel. At H 150, `rings` 0, the count, the smallest dihedral angle
and the wall deviation:

| `wall_um` | `interior_um` | Tetrahedra | Min dihedral (deg) | Wall deviation / tol |
|---|---|---|---|---|
| 16 | 50 | 97,720 | 17.25 | 0.64 |
| 18 | 50 | 74,223 | 21.36 | 0.85 |
| 18 | 100 | 69,717 | 18.32 | 0.65 |
| 20 | 50 | 61,970 | 16.18 | 0.58 |
| 20 | 100 | 53,613 | 18.92 | 0.66 |

The tightest cap is that of the seven lobules (about 29 times the slab), then the one of H 300
(about 2 times the slab): `wall_um` 18 gives 153,291 tetrahedra at H 300, over its cap, so the
examples take `wall_um` 20. `interior_um` 100 saves 2 to 14 % but leaves slivers: 0.24 degrees at
H 300 (115,657 tetrahedra), 2.41 degrees at H 600 (239,957), and the seven lobules are refused
there (a central wall at 1.01 of its tolerance, `UntaggedFace`); so the examples take
`interior_um` 50.

The seven lobules at H 600, for the cap and the goal:

| `wall_um` | `interior_um` | Tetrahedra | Min dihedral (deg) | Wall deviation / tol |
|---|---|---|---|---|
| 19 | 50 | 1,970,953 | 0.04 | 0.86 |
| 20 | 40 | 1,826,768 | 0.60 | 0.99 |
| 20 | 45 | 1,789,583 | 0.09 | 0.98 |
| 20 | 50 | 1,770,520 | 0.21 | 0.92 |
| 20 | 100 | refused (1.01 tol) | | |
| 22 | 50 | 1,414,397 | 0.02 | 0.96 |

Every size within the cap leaves slivers, so the sizes alone do not reach the goal for the seven
lobules (`wall_um` 22, 0.88 of the portal tracts' radius, is now refused, see below); the wall
deviation also comes near the tolerance (0.86 to 0.99), against 0.73 with the floor.

## The final optimisation pass

The seven lobules without the pass, and the settings of a final `mmg3d` run on the mesh after
the second cut, at `wall_um` 20 and `interior_um` 50:

| Final run of Mmg | Tetrahedra | Min dihedral (deg) | Below 5 deg | Wall deviation / tol |
|---|---|---|---|---|
| none | 1,770,520 | 0.21 | 63 | 0.92 |
| `optim`, surface kept (`nosurf`) | 1,804,054 | 0.19 | 58 | 0.92 |
| **`optim`, surface free, Hausdorff distance of the cuts** | 1,810,594 | **4.80** | 2 | 0.94 |
| the same, two runs | 1,820,176 | 3.63 | 2 | 0.94 |
| the same, Hausdorff distance / 4 | 2,228,464 (over the cap) | 1.89 | 3 | 0.99 |
| the same, Hausdorff distance / 2 | 1,852,904 | 2.01 | 3 | 0.94 |
| the same, Hausdorff distance x 1.33 | 1,810,469 | 2.05 | 4 | 0.94 |
| `optimLES` and `optim`, surface free | 1,902,574 | 1.70 | 5 | 0.97 |
| `optimLES` alone, surface free | 671,818 (coarsened) | 1.54 | 6 | 0.69 |
| an adaptation to the size field again, surface free | 1,235,878 | 2.00 | 4 | 0.71 |

The slivers left touch a portal wall in every variant. With the surface kept they cannot be
removed: their wall triangles are degenerate (an edge 0.0016 times the size). The mesher takes
the third row (`Mmg3d::optimize`); the user accepted its 2 tetrahedra below 5 degrees
(2026-11-30). With the surface free, Mmg also moved a vertex of a plane of the box off it where a
tilted portal tract meets the plane at a crease too flat for its angle detection (an edge spec of
the heavy sweep, refused as an untagged face); the faces on the planes therefore get their own
reference, which keeps the planes exact and their edges with the walls. The examples and the
meshes of the bound below give the same numbers (counts, angles, wall deviations, faces off
radial) with and without that reference.

## The bound of `wall_um`

Without the floor nothing bounds the tube tolerance `wall_um^2 / (4 r)` against the radius, and
a tube claims the faces within its tolerance before the lateral border. The slab (`rings` 0, H
150, `interior_um` 50, all six portal tracts on the border) at growing `wall_um`, for portal
tracts of 25 um and of 20 um (central veins 30 um), with the final optimisation pass, counting
the portal faces whose normal turns more than 45 degrees from the radial direction of their tube
(a cylinder fitted to the tube's vertices): faces of the border taken as portal wall.

| Portal radius (um) | `wall_um` | / radius | Tetrahedra | Min dihedral (deg) | Wall deviation / tol | Portal faces off radial |
|---|---|---|---|---|---|---|
| 25 | 16 | 0.64 | 100,565 | 19.01 | 0.64 | 0 of 2,187 |
| 25 | 20 | 0.8 | 63,974 | 16.92 | 0.58 | 0 of 1,351 |
| 25 | 22.5 | 0.9 | 46,556 | 21.41 | 0.99 | 5 of 1,004 |
| 25 | 25 | 1.0 | 41,752 | 1.68 | 0.54 | 0 of 904 |
| 25 | 30 | 1.2 | 23,508 | 3.88 | 1.00 | 4 of 552 |
| 20 | 12 | 0.6 | 178,535 | 14.99 | 0.63 | 0 of 3,580 |
| 20 | 14 | 0.7 | 133,147 | 17.96 | 0.56 | 0 of 2,609 |
| 20 | 16 | 0.8 | 98,593 | 19.87 | 0.60 | 0 of 2,024 |
| 20 | 18 | 0.9 | 81,770 | 18.24 | 0.99 | 29 of 1,703 |
| 20 | 20 | 1.0 | 61,831 | 16.85 | 0.90 | 4 of 1,182 |
| 20 | 22 | 1.1 | 49,043 | 20.89 | 0.99 | 13 of 1,008 |
| 20 | 24 | 1.2 | 43,265 | 13.68 | 1.00 | 15 of 929 |

At 0.6 to 0.8 r none of the 5 meshes has such faces; at 0.9 to 1.2 r 6 of the 7 have some (4
to 29; the exception is 1.0 r of the 25 um tracts), both geometries already at 0.9 r, where the
wall deviation reaches about the full tolerance (faces off the tube taken at its edge). Without
the pass the 25 um tracts gave the same picture (none at 0.64 and 0.8 r, 4 at 0.9, 0 at 1.0, 1
at 1.1, 4 at 1.2, 25 at 1.4, 41 at 1.6). The generator therefore refuses a `wall_um` above 0.8
times the smaller vessel radius, the examples' ratio.

## The decision on the floor

With the floor (`min(wall_um, 2 pi r / 12)` at each kind of vessel, the 2D rule of at least 12
segments around a hole: 15.7 um at the central veins and 13.1 um at the portal tracts, whatever
larger `wall_um` is given) the examples were 1.05 to 1.9 times over their caps at `wall_um` 16
(527,043, 3,778,698, 256,998 and 125,488 tetrahedra, every one meeting the goal of the dihedral
angles). The user decided on 2026-11-30 to drop the floor in 3D and meet the caps (the 2D lobules
keep it). The price is the walls: 8 to 9 edges around a vessel instead of 12, a tube tolerance of
4.0 um at the portal tracts (16 % of their radius) instead of 1.7 um, and the slivers of the
seven lobules above.

## Tags at the creases and `interior_um`

Measured with the floor (817b5d6, the fix on 81d6c37); the sizes of the walls there are those of
the floor, `h_w = min(wall_um, 2 pi r / 12)`.

The tolerance of the lateral border was `interior_um^2 / R` (its P1 cut at the interior size):
1.3 um at the default 20 um, 8.3 um at 50, 33 um at 100. A face at the crease of a portal tract
with the border whose vertices lie a fraction of a um from both surfaces was closer to the border
relative to that tolerance than to the tube's (1.7 um at `wall_um` 16), so it took the border's
tag though it lies on the tube: with large `interior_um` a band of the portal wall along the
crease became `outer_tag` (no flow instead of the portal's boundary condition). Counted as the
border faces whose normal turns by more than 25 degrees from their border neighbours (folded
into the tube), at H 150, `rings` 0, before the fix:

| `wall_um` | `interior_um` | Border tolerance (um) | Border faces | Folded |
|---|---|---|---|---|
| 5 | 20 | 1.3 | 11,295 | 0 |
| 10 | 40 | 5.3 | 4,495 | 0 |
| 16 | 40 | 5.3 | 3,063 | 0 |
| 12 | 48 | 7.7 | 3,493 | 2 |
| 16 | 50 | 8.3 | 2,969 | 0 |
| 15 | 60 | 12 | 2,968 | 6 |
| 17 | 68 | 15 | 2,951 | 36 |
| 16 | 100 | 33 | 3,141 | 154 |

At `interior_um` 100 the meshes of H 300 and H 600 had 386 and 752 such faces (6 %); the
smallest dihedral angles of these meshes (14.5 and 7.9 degrees) are the mesh's, not the tags'.

The fix: the surfaces claim a face in the order planes, tubes, border (a face within a tube's
tolerance is the tube's, whatever the border's), and the border's tolerance is bounded by the
smaller wall size, `min(interior_um^2 / R, h_w)` (next to the vessels the border is cut by
elements of the wall size, whose P1 error is less than that size). The mesh itself does not
change, only the tags at the creases: at H 150 and `interior_um` 100 no border face is folded
any more (154 before), and the slab of the mesher's test
`tube_faces_near_the_border_are_the_tubes` (R 100, `interior_um` 100, border tolerance 100 um
before the bound) has no border face on a tube (547 of 2,475 before, planes included). The
example meshes at `interior_um` 50 keep every tag of `rings` 0 (the same faces, the same tags at
H 150, 300 and 600); in the seven lobules one face of 189,360 changes, from `outer_tag` to the
portal wall (the border faces folded into a tube there: 2 before, none now). The meshes and
their quality were the same.

## Reproduce

```bash
. deps/install/native-opt/env.sh && cargo build --release -p slidesim
# a scene as in Setup, with rings, height_um, wall_um and interior_um of the row
/usr/bin/time -v taskset -c 6 nice -n 10 target/release/slidesim mesh scene.json --out mesh
```

`slidesim mesh` prints a line per step of the mesher with its seconds. The portal faces off
the radial direction were counted from `mesh/mesh.json` with a short script (numpy, scipy: the
tubes as connected components of the portal faces, a cylinder fitted to each). The places of the
smallest angles and the slivers were read from `mesh/quality.json` and `mesh/mesh.json` with a
short script (numpy, scipy's `cKDTree` for the nearest vertices of each kind of surface). The
folded faces were counted from `mesh/mesh.json` with a short script (numpy): the faces of
`outer_tag` off the planes, their neighbours across an edge among them, and the mean of `|n_i .
n_j|` over the neighbours below cos 25 degrees.
