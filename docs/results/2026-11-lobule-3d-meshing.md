# The meshes of 3D lobules

Status: 2026-11-30, slidesim branch `feat/lobule-3d` (part A of the 3D lobules, spec
`docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md`: generator and mesher). The
examples were measured on 818a340, which drops the 12-segment floor of the wall size in 3D; the
section on the tags at the creases was measured with the floor (817b5d6, its fix on 81d6c37).

Verdict: by the user's decision of 2026-11-30 the caps of the examples win over the floor of the
wall size, so in 3D the wall size is `wall_um` at every vessel. At `wall_um` 20 and
`interior_um` 50 **every example meets its cap of tetrahedra**: one lobule of 600 um 2.4 x 10^5
(cap 5 x 10^5), seven lobules of 600 um 1.8 x 10^6 (cap 2 x 10^6), one lobule of 300 um 1.3 x
10^5 (cap 1.5 x 10^5) and the slab of 150 um 6.2 x 10^4 (cap 10^5). The three meshes of one
lobule **meet the goal of the dihedral angles** (smallest 11.1 to 16.2 degrees, at most 4 in
10^6 of the angles below 15 degrees) with the walls within 0.58 to 0.66 of their tolerance.
**The seven lobules miss it**: 63 of 1.8 x 10^6 tetrahedra have an angle below 5 degrees, the
smallest 0.21 degrees, next to a portal wall, and no size tried meets the cap and the goal at
once (below); its walls stay within 0.92 of the tolerance and 99.9985 % of its angles are at
least 15 degrees. As the spec asks, the miss is reported, not hidden. The user accepted it for
now (2026-11-30): a follow-up adds a final optimisation pass of Mmg after the cuts, whose best
setting so far (Mmg's optimisation mode with the surface free) left 2 tetrahedra below 5
degrees, the smallest 4.80, so the follow-up may not close the goal by itself.

## Setup

- `slidesim mesh` of a scene of 3D lobules, release build against the `native-opt`
  dependencies, `/usr/bin/time -v` for the wall time, the CPU time and the peak memory (its whole
  run: meshing, `mesh.json`, `mesh.vtu`, `faces.vtu`). One run per physical core, `taskset -c 6`
  or `-c 8` (cores 3 and 4 of an Intel Core i7-12700, P-cores), `nice -n 10`, under
  `scripts/lib/proc.sh`. Mmg runs on one thread. Other sessions loaded the machine during these
  runs (a load of up to 200), so the wall times are of a shared core (the share of a CPU the run
  got is given) and the CPU times the better measure.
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
| one lobule, `rings` 0, H 600 (native) | 5 x 10^5 | 244,911 | 47,123 | 11.84 to 157.81 | 0.9999986 | met | 0.62 | 0.15 to 1.55 | 208.3 | 53 % | 109.8 | 413 |
| seven lobules, `rings` 1, H 600 (native) | 2 x 10^6 | 1,770,520 | 333,217 | 0.21 to 154.55 | 0.9999852 | missed (63 tetrahedra below 5 deg) | 0.92 | 0.00 to 1.82 | 620.4 | 79 % | 489.5 | 1102 |
| one lobule, `rings` 0, H 300 (CI `viewer_example`) | 1.5 x 10^5 | 126,413 | 24,651 | 11.11 to 153.12 | 0.9999960 | met | 0.66 | 0.08 to 1.72 | 35.8 | 96 % | 34.1 | 405 |
| slab, `rings` 0, H 150 (browser) | 10^5 | 61,970 | 12,473 | 16.18 to 157.06 | 1.0000000 | met | 0.58 | 0.10 to 1.55 | 23.2 | 90 % | 20.4 | 400 |

Every mesh is one piece, every boundary face tagged. Where the smallest dihedral angle sits
(`min_dihedral_at`, and the distance to the nearest vertex of each kind of surface; the lateral
border without the planes):

| Example | At (um) | Portal wall | Lateral border | Planes | Central wall |
|---|---|---|---|---|---|
| `rings` 0, H 600 | (1.4, 20.7, 376.2) | 249.5 | 240.6 | 223.9 | 6.5 |
| `rings` 1, H 600 | (12.9, 551.5, 357.2) | 4.2 | 43.6 | 242.8 | 243.6 |
| `rings` 0, H 300 | (-0.8, -5.8, 1.9) | 250.8 | 238.7 | 3.0 | 2.4 |
| `rings` 0, H 150 | (-223.7, 179.8, 146.7) | 10.4 | 7.9 | 7.9 | 238.3 |

The slivers of the seven lobules sit at a portal wall: of their 63 tetrahedra below 5 degrees,
12 are below 1 degree, and the smallest edge of the mesh is 0.0016 times the size. The smallest
angle of `wall_um` 19 at `interior_um` 50 sits at a portal wall too (1.6 um from it). With the
floor the same scene at `wall_um` 16 had 8.8 degrees (3.8 x 10^6 tetrahedra); at the coarser
portal walls without it (8 edges around) Mmg's cuts leave slivers its remeshing does not remove.

The time and memory grow about linearly with the tetrahedra beyond a base of about 400 MB
(PETSc's DMPlex of `mesh.vtu` included): 0.28 ms of CPU and 0.4 kB per tetrahedron for the seven
lobules. Every example meshes within minutes, far inside the spec's budget of 1 h on 10 CPUs.

The task's brief also asked for the default sizes (`wall_um` 5, `interior_um` 20). Measured once,
on the slab (on 817b5d6; the floor does not bind at `wall_um` 5, below `2 pi r / 12` of both
vessels, so the mesh is the same without it): 965,818 tetrahedra, 15.16 to 159.85 degrees, wall
deviation 0.74, 203 s and 630 MB, 16 times the example size, so about 4 x 10^6 for one lobule of
600 um, far beyond every cap.

## The choice of the sizes

Without the floor the count falls with `wall_um` at every vessel. At H 150, `rings` 0, the
count, the smallest dihedral angle and the wall deviation:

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

## The bound of `wall_um`

Without the floor nothing bounds the tube tolerance `wall_um^2 / (4 r)` against the radius, and
a tube claims the faces within its tolerance before the lateral border. The slab (`rings` 0, H
150, `interior_um` 50, portal tracts of 25 um, all six on the border) at growing `wall_um`, with
the portal faces whose normal turns more than 45 degrees from the radial direction of their tube
(a cylinder fitted to the tube's vertices): faces of the border taken as portal wall.

| `wall_um` | / portal radius | Tetrahedra | Min dihedral (deg) | Wall deviation / tol | Portal faces off radial |
|---|---|---|---|---|---|
| 16 | 0.64 | 97,720 | 17.25 | 0.64 | 0 of 2,161 |
| 20 | 0.8 | 61,970 | 16.18 | 0.58 | 0 of 1,333 |
| 22.5 | 0.9 | 45,069 | 14.47 | 0.99 | 4 of 990 |
| 25 | 1.0 | 40,221 | 0.51 | 0.52 | 0 of 894 |
| 27.5 | 1.1 | 27,634 | 2.57 | 0.74 | 1 of 658 |
| 30 | 1.2 | 22,552 | 0.36 | 1.00 | 4 of 530 |
| 35 | 1.4 | 14,560 | 0.21 | 1.00 | 25 of 424 |
| 40 | 1.6 | 9,045 | 2.27 | 1.00 | 41 of 290 |

From 0.9 r on the tubes take border faces (and the wall deviation reaches the full tolerance,
faces off the tube taken at its edge); the generator therefore refuses a `wall_um` above 0.8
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
