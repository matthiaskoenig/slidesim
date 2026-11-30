# The meshes of 3D lobules

Status: 2026-11-30, slidesim branch `feat/lobule-3d` (part A of the
[3D lobules](../superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md): generator and
mesher). The meshes, their quality, time and memory were measured on the code of 817b5d6; the
tags at the creases (below) were counted again on 81d6c37, which gives the faces at a crease of
a tube with the lateral border to the tube and changes the tags only.

Verdict: every example-sized mesh **meets the goal of the dihedral angles** (every angle at least
5 degrees, 99.9 % at least 15 degrees): the smallest angle is 8.8 to 18.7 degrees, and at most 2
in 10^7 of the angles are below 15 degrees. The walls stay within their tolerance (0.52 to 0.73
`tol`), every mesh is one piece, and the largest, seven lobules of 600 um, meshes in 11 min and
2.2 GB. But **the caps of the examples are not met at any `wall_um` and `interior_um`**: the size
field has a floor at the walls, so one lobule of 600 um has at least 5.1 x 10^5 tetrahedra (cap 5
x 10^5), seven lobules 3.6 x 10^6 (cap 2 x 10^6), one lobule of 300 um 2.5 x 10^5 (cap 1.5 x 10^5)
and the slab of 150 um 1.2 x 10^5 (cap 10^5). The floor stays (it resolves the vessel walls for
the wall fluxes), so the caps are not reachable; part C sizes the examples by the spec's time
goal (1 h on 10 CPUs) instead. These measurements also found faces of the portal walls tagged
as the lateral border at large `interior_um`; the mesher now gives such faces to the tubes
(below).

## Setup

- `slidesim mesh` of a scene of 3D lobules, release build, `/usr/bin/time -v` for the wall time
  and the peak memory (its whole run: meshing, `mesh.json`, `mesh.vtu`, `faces.vtu`). One run per
  physical core, `taskset -c 6` or `-c 8` (cores 3 and 4 of an Intel Core i7-12700, P-cores),
  `nice -n 10`; the other hyperthread of the core idle. Mmg runs on one thread.
- The scenes: `lobule_radius_um` 300, `centre.radius_um` 30, `corner.radius_um` 25 (the 2D
  examples' values), `jitter` 0.1, `seed` 0, `axial.spacing_um` 300 (the default), `rings` and
  `axial.height_um` as in the tables:

```json
{"version": "scene/1", "dimension": 3, "units": {"length": "um"},
 "mesh": {"format": "lobules", "lobule_radius_um": 300.0, "rings": 0, "jitter": 0.1,
  "seed": 0, "centre": {"radius_um": 30.0, "tag": "central_wall"},
  "corner": {"radius_um": 25.0, "tag": "portal_wall"}, "outer_tag": "field_cut",
  "area_tag": "tissue", "size": {"wall_um": 16.0, "interior_um": 50.0},
  "zonation": {"map": "zonation"}, "axial": {"height_um": 600.0, "spacing_um": 300.0}}}
```

- `refinements` 0: the meshes counted are those the fields and cells would live on.

## The examples

At `wall_um` 16 and `interior_um` 50, near the smallest meshes the size field gives (see below)
with every face tagged by its own surface:

| Example | Cap | Tetrahedra | Vertices | Dihedral angles (deg) | Share >= 15 deg | Goal | Wall deviation / tol | Edge length / size | Time (s) | Memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| one lobule, `rings` 0, H 600 (native) | 5 x 10^5 | 527,043 | 100,411 | 18.72 to 149.61 | 1.0000000 | met | 0.65 | 0.11 to 1.68 | 102.1 | 461 |
| seven lobules, `rings` 1, H 600 (native) | 2 x 10^6 | 3,778,698 | 707,863 | 8.79 to 165.67 | 0.9999998 | met | 0.73 | 0.09 to 1.76 | 651.2 | 2238 |
| one lobule, `rings` 0, H 300 (CI `viewer_example`) | 1.5 x 10^5 | 256,998 | 49,536 | 18.45 to 153.70 | 1.0000000 | met | 0.65 | 0.11 to 1.62 | 45.0 | 420 |
| slab, `rings` 0, H 150 (browser) | 10^5 | 125,488 | 24,766 | 15.85 to 155.55 | 1.0000000 | met | 0.52 | 0.15 to 1.64 | 21.7 | 408 |
| slab, `rings` 0, H 150, default sizes (`wall_um` 5, `interior_um` 20) | | 965,818 | 183,889 | 15.16 to 159.85 | 1.0000000 | met | 0.74 | 0.12 to 1.74 | 203.3 | 630 |

The task's brief asked for the default sizes (`wall_um` 5, `interior_um` 20) at H 150, 300 and
600 and seven lobules at H 150. They were measured once, on the slab: 7.7 times the tetrahedra of
the example sizes, so about 4 x 10^6 for one lobule of 600 um and 7 x 10^6 for seven lobules of
150 um, far beyond every cap and the size part C can use. The other rows are therefore at the
example sizes, at the heights of the examples, seven lobules at H 600 as the native example.

Every mesh is one piece, every boundary face tagged. Where the smallest dihedral angle sits
(`min_dihedral_at`, and the distance to the nearest vertex of each kind of surface):

| Example | At (um) | Portal wall | Lateral border | Planes | Central wall |
|---|---|---|---|---|---|
| `rings` 0, H 600 | (230.8, -122.8, 278.5) | 4.6 | 19.6 | 278.6 | 253.2 |
| `rings` 1, H 600 | (83.0, 158.0, 203.1) | 136.0 | 437.8 | 203.2 | 156.7 |
| `rings` 0, H 300 | (2.9, 23.1, 160.0) | 249.0 | 239.6 | 140.0 | 3.2 |
| `rings` 0, H 150 | (-13.8, -258.8, 146.5) | 6.7 | 22.4 | 5.3 | 230.4 |
| default sizes, H 150 | (-242.3, -151.6, 146.3) | 4.4 | 11.7 | 4.1 | 236.9 |

The worst tetrahedra of these sizes sit at either wall or in the tissue, not at the creases of the
portal tracts with the lateral border, where the specs at the edge of the contract have theirs
(Task 6: down to 0.06 degrees where a portal tract tilted by 33 to 53 degrees meets the border).
At the examples' jitter (displacements of up to 0.1 R at control heights 300 um apart, tilts of
at most about 11 degrees) the smallest angle is 8.8 degrees, so no final optimisation pass of
Mmg is needed for the goal. The portal tracts on the lateral border of the seven lobules are not
the worst place either.

The time and memory grow about linearly with the tetrahedra: 0.2 ms and 0.5 kB per tetrahedron
beyond a base of about 400 MB (PETSc's DMPlex of `mesh.vtu` included). The native examples fit
the spec's budget of 1 h on 10 CPUs for their meshing by far.

## Tags at the creases and `interior_um`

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
their quality are the same, so the table above stands.

## The floor of the size field

The count is set by the walls, not by `interior_um`. The size at a wall is `min(wall_um, 2 pi r /
12)` (the 2D rule which keeps at least 12 segments around a hole, shared by the 3D field): 15.7
um at the central veins and 13.1 um at the portal tracts, whatever larger `wall_um` is given. Away
from the wall the size grows linearly to `interior_um` at `10 interior_um`, at most 0.1 per um
however large `interior_um` is, so in a lobule of R 300 it stays near 20 to 25 um. At H 150,
`rings` 0:

| `wall_um` | `interior_um` | Tetrahedra |
|---|---|---|
| 8 | 32 | 390,488 |
| 10 | 40 | 259,262 |
| 10 | 60 | 246,460 |
| 12 | 48 | 179,028 |
| 12 | 60 | 169,152 |
| 15 | 60 | 126,100 |
| 16 | 40 | 134,111 |
| 16 | 50 | 125,488 |
| 16 | 100 | 121,015 |
| 17 | 68 | 125,469 |
| 16 | 300 | 124,090 |

From `wall_um` 16 on (both walls at their floor) the count stays at 1.2 x 10^5 per 150 um of
height for one lobule, and about 7 times that for seven (3.6 x 10^6 at H 600 and `interior_um`
100, 646 s). So the examples' caps cannot be met by
the sizes of the scene alone.

What would meet them, measured at H 150, `rings` 0, `interior_um` 100 (the counts, not the tags)
with the code changed for the measurement only (not shipped):

| Change | `wall_um` | Tetrahedra | Ratio to the floor | Min dihedral (deg) | Share >= 15 deg | Wall deviation / tol |
|---|---|---|---|---|---|---|
| none (the floor) | 16 | 121,015 | 1 | 14.38 | 0.9999972 | 0.61 |
| Mmg's Hausdorff distance x 2 | 16 | 92,292 | 0.76 | 14.88 | 0.9999982 | 0.58 |
| no 12-segment floor in 3D | 20 | 53,613 | 0.44 | 18.92 | 1.0000000 | 0.66 |
| no 12-segment floor in 3D | 25 | 35,286 | 0.29 | 5.36 | 0.9999717 | 0.49 |
| both | 20 | 39,868 | 0.33 | 18.65 | 1.0000000 | 0.65 |

Without the floor in 3D at `wall_um` 20, scaling by the ratio 0.44 gives about 2.2 x 10^5
tetrahedra for one lobule of 600 um, 1.6 x 10^6 for seven, 1.1 x 10^5 for H 300 and 5.4 x 10^4 for
the slab: every cap met. The price is the walls: `tol = wall_um^2 / (4 r)` is 4 um at the portal
tracts (16 % of their radius) instead of 1.7 um, and a tube of radius 25 um gets about 8 edges
around. Raising the Hausdorff distance alone is not enough for any cap but the slab's.

Ruling (2026-11-30): the floor stays, as it resolves the vessel walls for the wall fluxes, and
the caps are not reachable with it (the factors above: 1.05 to 1.9 times at `wall_um` 16). Part
C sizes the examples by the spec's time goal (each example within 1 h on 10 CPUs) rather than
by the caps of tetrahedra.

## Reproduce

```bash
cargo build --release -p slidesim
# a scene as in Setup, with rings, height_um, wall_um and interior_um of the row
/usr/bin/time -v taskset -c 6 nice -n 10 target/release/slidesim mesh scene.json --out mesh
```

The folded faces were counted from `mesh/mesh.json` with a short script (numpy): the faces of
`outer_tag` off the planes, their neighbours across an edge among them, and the mean of `|n_i .
n_j|` over the neighbours below cos 25 degrees.
