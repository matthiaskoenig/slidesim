# Vessel trees as 3D geometry: meshing and visualization

## Intent and why

`slidesim-vessels` holds four liver vascular trees (arterial `A`, portal `P`, hepatic venous `V`,
biliary `B`) at four refinement levels, from 13 to 10657 terminal units, inside a rectangular
tissue block. The goal of this change is to turn those trees into a tagged 3D tetrahedral mesh of
the tissue with the vessel lumina removed, so that the liver transport problem can be seen, and so
that it is ready to solve once slidesim's 3D solver lands.

slidesim can mesh in 3D today, but only parametric hexagonal lobules (`Lobules3d`). It has no way
to take a real vascular tree as geometry, and branching vessels were an explicit non-goal of the
lobule-3d work. This change makes them a goal.

The simulation this geometry is for: Darcy perfusion through the tissue driven by a Dirichlet
pressure per tree at the terminals, with `P_A > P_P > P_V`, and advection-diffusion of a substance
that enters at constant concentration at the `A` and `P` terminals and leaves through the `V`
terminals. There is no exchange through the vessel walls. The vessel lumen is purely an obstacle;
the only coupling between a tree and the tissue is at its terminal discs. The biliary tree is
closed and only removes volume.

## Goals

- Read the vessel Arrow files, derive a radius per segment, and build a 3D tetrahedral mesh of the
  tissue block minus the vessels.
- Tag the boundary so that the terminal discs of `A`, `P` and `V` are three separate patches, and
  the vessel walls, the biliary surface and the six box faces are their own patches.
- Scale from the 13-terminal set to the 10657-terminal set by one knob, with no second code path.
- Carry the pressure boundary conditions in the study, so the 3D solve needs no further geometry
  work when it arrives.
- Look at the result in ParaView.

## Non-goals

- The 3D PDE solve. `crates/pde/src/discretization.rs:252` rejects any mesh whose dimension is not
  2, and lifting that is part B of the 3D work, on slidesim's own track.
- 3D visualization in the browser. The viewer is 2D only: `viewer/src/gpu/shaders/mesh.wgsl:17`
  declares `positions: array<vec2f>` and `viewer/src/source/zarr.ts:33` reads `mesh/vertices` with
  a fixed shape `[null, 2]`. A 3D view is milestone 7. ParaView covers this change; the browser
  view replaces it when it works.
- Matching the flows in the data. The files give terminal flows; the user's decision is to ignore
  them and drive the model with pressures. The flows become a validation target later, not an
  input.
- Vessel wall exchange, by the user's model. Walls are no-flux.
- The biliary tree as anything other than an obstacle.
- The 0D/1D network ODE model that the Arrow files were originally built for (`species_ids`,
  `ODE_groups`, `synch_idx`, the `T` pairing). None of it is used here.
- ParMmg and parallel meshing. Process 0 meshes, as for the lobules.

## Anti-goals

These would make the change a failure even if it produced a mesh:

- A mesh that works at the 13-terminal set and needs a different approach at 10657. The knob has to
  be the only difference.
- Silently losing terminals. Every terminal dropped by clipping at the box or by the radius cutoff
  has to be counted and reported.
- A domain that is not a single watertight piece, or boundary faces that are untagged. Both are
  already errors in the mesher (`MesherError::Pieces`, `MesherError::UntaggedFace`) and must stay
  errors.
- Pressure tags that the study cannot address. If the terminal patches are not reachable by name
  from `perfusion.boundaries`, the geometry is useless for the solve it exists for.

## Constraints, all verified in the code

- The PDE solver is 2D only (`crates/pde/src/discretization.rs:252`,
  `ceed::Topology::Triangle` at `:994`). Nothing in this change can be run end to end as a
  simulation yet.
- The viewer is 2D only, and `result/1` stores 2D points and triangles with no tetrahedra, faces or
  z. ParaView is the only 3D path today.
- `VolumeDomain` works in um. The data is in mm, so everything is scaled by 1000 on the way in.
- The mesher is serial. The seven-lobule mesh of 1.77e6 tetrahedra took 490 s CPU, which sets the
  scale of what is affordable.
- Mmg cuts the P1 interpolant of the level set, so the background mesh must already resolve the
  thinnest vessel that is cut. This is what makes the radius cutoff necessary rather than merely
  convenient.
- `Surface::near` prunes tagging to a bounding box, so many surfaces are affordable, but the
  per-face loop is still linear in the surfaces whose box contains the face.
- `VolumeDomain::check` requires at least one level set and at least one surface, and
  `check_sides` requires that the lateral sides of the background grid are cut away. A plain
  rectangular block therefore still needs a lateral level set; it cannot rely on `bounds` alone.
- `MapSpec` is a strictly 2D raster (`um_per_px`, `origin_um: [f64; 2]`, rows along y). There is no
  way to express a field over a 3D volume in a scene today.
- `Perfusion` requires `direction: Direction`, and `Direction` names a scene map whose gradient sets
  the flow direction, with `k_along` and `k_across` anisotropic about it. That is built for flow
  along the sinusoids of a lobule. A vessel block wants one isotropic permeability, which the
  contract cannot express: there is no isotropic option and `direction` is not optional. This blocks
  writing a valid study for the vessel scene, so it is the second open decision for the user.

## The data, as measured

No generator or reader for these files exists in any local repository, and there is no README,
schema metadata or unit annotation anywhere. Everything below was measured from the files.

Each of `A.arrow`, `P.arrow`, `V.arrow`, `B.arrow` is a packed table: every column carries its own
valid length and is padded with nulls, so a reader must drop nulls per column rather than read rows.
Columns: `vascular_tree_id`, `is_inflow`, `nodes_ids`, `nodes_coordinates`, `all_edges`,
`start_edge`, `preterminal_edges`, `terminal_edges`, `successors`, `predecessors`, `flows`,
`volumes`, `species_ids`, `flow_ids`, `volume_ids`, `ODE_groups`.

`T.arrow` has a different schema and is genuinely row-wise: one row per terminal unit, with
`coordinates_1` to `coordinates_4` and `affiliation_1` to `affiliation_4`, which are `A`, `P`, `V`,
`B` in that order in every row of every set.

| set | nodes per tree | real segments per tree | terminal units |
|---|---|---|---|
| 10 | 26 | 25 | 13 |
| 100 | 226 | 225 | 113 |
| 1000 | 2450 | 2449 | 1225 |
| 10000 | 21314 | 21313 | 10657 |

`all_edges` also holds one self-loop per terminal (`[n, n]`) and one inlet edge whose outer node is
not in `nodes_ids`. Both must be skipped when building segments.

Root flows are identical in all four sets: `A` 0.096, `P` 0.384, `V` 0.48, `B` 0.0048. `A + P = V`
exactly, `A / (A + P) = 0.200`, and `B` is 1 % of `V`. The sets are refinements of one organ, not
four different organs. Terminal outflow sums to 0.4848 against a `V` root of 0.48, a 1 % excess
equal to the `B` total; this is a known inconsistency in the data and does not matter here, because
the flows are not used.

### Units and radius

There is no diameter or radius column. The radius of a segment is derived from its volume and the
distance between its two node coordinates:

```
r = sqrt(V / (pi * L))
```

**Superseded by the data update of 2026-11-30 15:13.** The columns now carry their units in their
names and the radius is given directly. Sets 10, 100 and 1000 have:

```
radius_mm   flows_L_per_min   volumes_L   conductances_L_per_mmHg_min
```

in place of the old `flows` and `volumes`, and `T.arrow` has dropped its `synch_idx_1..4`. **Set
10000 was not regenerated** and still carries the old, unitless `flows` and `volumes` with no
`radius_mm`, so the reader must accept both shapes or that set must be regenerated before it can be
meshed.

This settles the unit question that the rest of this section argued: `volumes_L` is litres, as
inferred. `radius_mm` agrees with `sqrt(1e6 * volumes_L / (pi * L))` to a maximum relative
difference of 2.1e-16 on every tree of every updated set, which is machine precision, so the
derivation was exact and the radii below are unchanged. `flows_L_per_min` puts the arterial root at
0.096 L/min = 96 mL/min, against the 97 mL/min this document estimated from Murray's law. There is
no longer a factor-of-1000 risk, and no `VOLUME_UNIT_MM3` constant is needed: the reader takes
`radius_mm` and uses the volume only as a cross-check.

The reasoning that led there is kept below, because it is what justified building on the data
before the units were written down.

`volumes` really is the lumen volume `pi r^2 L`, and the radii follow Murray's law exactly. On the
`A` tree, `corr(log(V/L), log(Q^(2/3)))` is 1.00000 and the fitted exponent is 0.6667, so
`r ~ Q^(1/3)`, with the same constant in every set: `pi r^2 = 4.2614e-5 * Q^(2/3)`. So the formula
is right and only the unit is in question.

`rectangle.ply` is an axis-aligned box `[0,100] x [0,100] x [0,20]`, 8 vertices and 12 triangles.
With coordinates in mm, `volumes` is in litres, so `V_mm3 = volumes * 1e6`. Three independent checks
agree on that factor:

- L/r medians of 5.3 to 13.7 on `A`, `P` and `V`, the usual aspect ratio of a vascular segment;
- a vessel volume, as the union, of 7.1 mL at set 10 and 13.1 mL at set 10000 inside the 330.6 mL
  block, a vascular fraction of 2.1 % to 4.0 %;
- the Murray constant becomes `r_mm = 3.68 * Q^(1/3)`, against `r_mm = 1.44 * Q_mLs^(1/3)` for wall
  shear stress 1.5 Pa and viscosity 3.5 mPa*s. Reading `flows` as mL/s then puts the arterial root
  at 97 mL/min and the portal root at 388 mL/min for the 330.6 mL block, within a factor of 4 of
  liver perfusion. Reading `volumes` as mL instead moves the implied flows by a factor of about
  2000, which nothing supports.

Reading `volumes` as mm^3 would make the arterial root 2 um wide. Resulting radii, in mm:

| set | A | P | V | B |
|---|---|---|---|---|
| 10 | 0.72 to 1.69 | 1.14 to 2.68 | 1.23 to 2.88 | 0.26 to 0.62 |
| 100 | 0.35 to 1.69 | 0.55 to 2.68 | 0.60 to 2.88 | 0.13 to 0.62 |
| 1000 | 0.16 to 1.69 | 0.25 to 2.68 | 0.27 to 2.88 | 0.058 to 0.62 |
| 10000 | 0.077 to 1.69 | 0.122 to 2.68 | 0.131 to 2.88 | 0.028 to 0.62 |

The roots are the same in every set; the sets differ only by how many thin twigs they add.

A small number of segments have `L` at a floor of exactly 0.1 mm while carrying a large volume, so
`L/r` falls below 1. These are short fat stubs, and in a union of capsules they are absorbed by the
ball at the joint. They are not an error and need no special case, but a reader must not assume
`L > r`.

### Overlap does not remove volume twice

The level set is a `min` over capsules, so overlapping capsules merge into one solid and the volume
removed is the union. Nothing can be excluded twice. Measured by `Vessels::union_volume_um3`, a
million jittered samples of the capsules' own bounding box:

| set | sum of the capsules' own volumes | true union | the sum over-reports by | union as a fraction of the block |
|---|---|---|---|---|
| 10 | 8506 mm^3 | 6357 mm^3 | 34 % | 1.92 % |
| 100 | 14046 | 8738 | 61 % | 2.64 % |
| 1000 | 24662 | 11249 | 119 % | 3.40 % |
| 10000 | 36806 | 13487 | 173 % | 4.08 % |

These replace the numbers an earlier draft of this document carried (7083, 9306, 11918 and 13138
mm^3). Three things changed, and the truncation of each preterminal lumen at its own disc later
took a further 0.2 to 0.7 % off every figure. The sets 10, 100 and 1000 were regenerated on 2026-11-30 and are
different geometry. The naive column is now the sum of the capsules' own volumes, hemispherical
caps included, where it used to be the sum of `pi r^2 L` over the cylinders alone, which is why the
over-report is so much larger: at set 10000 every segment carries two caps of its own radius and
almost all of that is shared with a neighbour. And the estimator is stratified rather than plain
Monte Carlo, which moved set 10000, the one set that did not change, from 13138 to 13582 mm^3; two
runs at a million and at 5.8 million samples with different seeds agree to 0.7 %, so the new figure
is the converged one.

The union is of the capsules, not of the capsules clipped to the block, so a cap that dips below
`z = 0` is counted although the mesh never removes it. The figures are an upper bound on the volume
the tissue mesh actually loses.

So the figures an even earlier draft quoted, 7.4 mL and 15.0 mL, were naive sums and
`quality.json` reports the union, measured from the mesh, not a sum over segments.

Most of the overlap is not a defect. At set 10, of the volume covered by exactly two capsules,
**75.3 % is two adjacent segments sharing the ball at their common node**, which is what a capsule
union is for. Genuine crossings of non-adjacent segments account for 169 mm^3, about 2.4 % of the
vessel volume. The remaining triple and higher coverage, 0.11 % of the box, is mostly bifurcations
where a parent and both children meet.

### The box does not contain the trees

Node coordinates span `x[-5,110] y[-5,110] z[0,24.001]`, identically in x and y in all four sets,
with only z growing: max z is 10.000, 17.586, 22.544 and 24.001.

The user's decision is to **extend the box** rather than clip. The block is therefore

```
[-5, 110] x [-5, 110] x [0, 25] mm      115 x 115 x 25 = 330625 mm^3 = 330.6 mL
```

and `rectangle.ply` becomes the record of what the generator was nominally given, not the meshed
domain. The upper z is 25 and not 24, because one terminal of set 10000 sits at z = 24.001 and a
bound of 24 would clip it for nothing.

With this block **no terminal is clipped at any set**, so the clipping count that an earlier draft
treated as unavoidable is zero everywhere. It stays in `quality.json` as a check, not as an expected
loss.

For the record, what clipping at the ply would have cost: at sets 10 and 100 only the four tree
roots lie outside, at `[5,-5,10]`, `[105,110,10]`, `[-5,5,10]` and `[110,105,10]`, and no terminal is
affected. From set 1000 it bites: 1028 of 4900 discs lost at the ply box and still 475 (9.69 %) with
z alone grown to 24, because the whole residual loss is lateral. At set 10000 it is 6666 of 42628,
and 1227 (2.88 %) with z grown.

The four roots lie 5 to 10 mm outside the ply's lateral faces at z = 10, the mid-height of the ply's
20 mm box, which is where an inlet belongs. In the extended block they are interior points, so each
tree now begins inside the tissue. Its first segment is still a vessel like any other and its wall is
tagged as one; the model has no inflow boundary on the box faces, because every inflow enters at a
terminal disc.

### The regenerated geometry of 2026-11-30 is not usable as it stands

Sets 10, 100 and 1000 were regenerated to bring the trees inside the box. Containment did improve:
every terminal is now inside `[0,100] x [0,100] x [0,20]`, max z fell from 10.0, 17.6 and 22.5 to
10.0, 12.6 and 17.5, and only the four roots plus one node at set 100 and seven at set 1000 lie
outside, by at most 3 mm beyond the roots' designed 5 to 10 mm.

Three other things changed, and they block the model this geometry exists for.

**Inflow and outflow terminals coincide.** The `A` and `V` terminals of a unit are at exactly the
same point, and so are `P` and `B`:

| set | identical A and V | identical P and B | identical A and P |
|---|---|---|---|
| 10 | 12 of 13 | 12 of 13 | 3 of 13 |
| 100 | 17 of 113 | 13 of 113 | 25 of 113 |
| 1000 | 80 of 1225 | 84 of 1225 | 40 of 1225 |

A substance entering at an `A` disc and leaving at a `V` disc in the same place travels no distance
through tissue. At set 10 that is almost every unit, so the transport problem has no interior.

**The terminals sit on a coarse lattice, many exactly on top of each other.** Set 10 has 16 distinct
`(x, y)` positions for its 52 terminals, set 100 has 60 of 452, set 1000 has 310 of 4900. The
coordinates are multiples of one spacing: 27.1442 mm at set 10, 12.5992 at set 100, 5.848 at set
1000.

**The trees are flattened onto the bottom face.** 92.3 % of set 10's terminals are at `z = 0`, and
75 % of all its nodes are below `z = 0.01`. At set 100 it is 49.6 % of terminals, at set 1000 25 %.
A block 20 mm tall whose vasculature lies in its floor has no perfusion to simulate above it.

The `z` values are `-1.49e-07` rather than 0, a float artifact of a value meant to be exactly zero.
Whatever else is decided, the reader snaps coordinates within 1e-6 mm of a box face onto it, so the
mesher does not clip a terminal over a rounding error.

Taken together the overlap got far worse, not better: terminals inside another tree's lumen went
from 11 of 52 to **48 of 52** at set 10, and cross-tree capsule overlaps from 51 to 392, with the
radii unchanged. The absolute-priority carve of the terminal discs still saves every disc, but a
disc carved out of a lumen it is concentric with is a boundary condition in name only.

**This needs a regenerated dataset, not a change of plan.** What the geometry has to provide is: the
`A` and `P` terminal of a unit separated from its `V` terminal by a real tissue path, terminals
distributed through the block's depth rather than on its floor, and terminal positions that are
distinct rather than drawn from a lattice of a few dozen points. Nothing below changes when that
arrives; the mesher does not care how the terminals are placed.

### The generator never checked that the vessels fit

For each set, the largest radius scale at which no two non-adjacent segments of the *same* tree
overlap, written as the factor `f` in `V_mm3 = volumes * f`:

| set | A | P | V | B | binding |
|---|---|---|---|---|---|
| 10 | 4.6e6 | 2.2e6 | 1.0e6 | 1.7e7 | 1.0e6 |
| 100 | 5.3e4 | 6.6e3 | 2.9e3 | 1.0e5 | 2.9e3 |
| 1000 | 30.0 | 331 | 735 | 1.1e4 | 30.0 |
| 10000 | 3.4 | 81.6 | 31.0 | 16.1 | 3.4 |

The limit falls by about a factor of 1000, then 100, then 10, as each set adds ten times the
terminals. At set 10000 it is 3.4, so under every unit reading except `volumes` in mm^3 the segments
of a single tree already overlap each other, not merely the segments of other trees.

The conclusion is that the generator enforced separation of the *centerlines* only, which naturally
tightens as terminals multiply, and assigned radii afterwards from Murray's law with no collision
check of any kind. The coincidence at set 10, where the binding limit is 1.01e6 against a unit factor
of 1e6, is a sparse-tree accident and does not survive to set 100.

Two things follow. First, the geometry cannot settle the unit of `volumes`; only the generator can,
and the case for litres rests on physiology alone (see above). Second, and more usefully, no
collision-free input can be assumed at any scale, so the construction must be one that does not need
it.

A union of capsules is exactly that construction: it blends whatever overlaps into one watertight
surface and is indifferent to how deeply segments interpenetrate, within a tree or across trees. So
no priority ordering between trees is needed for the walls, and the carve-by-priority scheme an
earlier draft of this document proposed is dropped. The only genuine casualty of overlap is a
terminal disc that ends up inside a lumen, and the fix for that is narrow: every terminal disc, plus
a short stub of its own vessel, is subtracted from every other lumen with absolute priority, so each
disc reaches the boundary whatever surrounds it.

### How much overlap there is

Measured by brute force over all segment pairs at set 10, and over the eight nearest segments per
point at set 10000:

| set | terminals inside another tree's lumen | deepest | cross-tree capsule overlaps |
|---|---|---|---|
| 10 | 11 of 52 (21 %) | 0.92 mm | 51 |
| 10000 | 1859 of 42628 (4.4 %) | 2.6 mm | many |

At set 10 the affected terminals are `A` 4, `P` 3, `V` 1, `B` 3 of 13 each, and every tree is
involved as both intruder and victim.

`Vessels::swallowed` later measured this directly, on the built geometry, as the discs whose tissue
side another lumen still covers. It is the stricter count, because it is taken after every lumen is
truncated at its own discs, and it is the one that matters:

| set | discs of `A`, `P`, `V` | swallowed | |
|---|---|---|---|
| 10 (regenerated) | 39 | 38 | 97 % |
| 100 (regenerated) | 339 | 339 | 100 % |
| 1000 (regenerated) | 3675 | 3675 | 100 % |
| 10000 (original) | 31971 | 6084 | 19 % |

The three regenerated sets put each tree's terminals on top of each other, so essentially no disc
survives: that is the geometry regression recorded below, not a property of the construction. Set
10000 is the one set with the original terminal positions, and there 19 % of the discs are
swallowed.

This matters because a union of capsules removes a swallowed terminal entirely: the disc is inside
the removed lumen, so it never reaches the boundary and its pressure condition disappears. The
affected terminals are a fifth of the small set, so this is not a corner case that can be counted and
ignored.

The design handles this with the union plus absolute priority for the terminal discs, as above. The
mesher reports per tree how many terminals were swallowed and how many were clipped at the box, as
two separate counts.

The merged geometry is accepted as what the data is. It is not physiological: real vessels do not
pass through each other. Anyone drawing conclusions from a run on this geometry needs to know that
the walls merge where the trees cross, which is why the counts are reported rather than suppressed.
Fixing it properly belongs in the generator, outside this repository.

## Approaches

Three ways were considered, and the user picked the second.

**1. Every wall explicit.** One `LevelSet` whose value is the signed distance to the union of
capsules, cut with `mmg3dls`, exactly the existing `generate_volume` path. This is the literal
request. Graded at `h = r/2`, about 13 elements around each vessel, it costs 0.34e6 tetrahedra at
set 10, 3.0e6 at set 100, 3.1e7 at set 1000 and 2.4e8 at set 10000. The last two are out of reach
for a serial Mmg, so the approach fails exactly where the data is most interesting.

**2. Radius cutoff (picked).** The same construction, but only segments with `r >= r*` get a meshed
wall. Terminal discs are always explicit, whatever `r*`. Setting `r*` below the smallest radius makes
this bit-for-bit approach 1, so set 10 is unaffected and the larger sets degrade instead of failing.

An earlier draft of this document claimed the volume of the unmeshed thin segments could be
compensated by a `porosity` reduction with no change of contract. That is wrong, and the correction
is load-bearing. `MapSpec` is a strictly 2D raster: `um_per_px` and `origin_um: [f64; 2]`, with rows
along y. A vessel-density field over a 25 mm tall block cannot be stored in it. Worse, `porosity` is
a per-field `Coefficient` and does not enter the Darcy permeability at all, so even a 3D map would
change solute storage and not the pressure-driven flow.

How much is at stake: at `r*` = 0.2 mm the unmeshed segments are 4.1 % of vessel volume at set 1000
and 22.2 % at set 10000, which is 2.9 mL of union volume, or 0.9 % of the 330.6 mL block. At
`r*` = 0.4 mm it is 5.1 mL, 1.5 % of the block. So the compensation is worth a few percent of porosity, not a
rounding error, but it is also not what makes or breaks the geometry.

The decision taken here is to **leave the unmeshed volume uncompensated in this change** and record
the number. Compensating it properly means either extending `MapSpec` to three dimensions or
attaching coefficients to volume tags, and both are contract changes that belong with the 3D solver
work in part B, where they can be designed against a solver that can actually read them. Until then
`quality.json` reports the unmeshed vessel volume in mm^3, and the mesher logs it as a fraction of
the block as well, so the error is visible rather than hidden.

**3. Embedded 1D-3D coupling.** Vessels never meshed; a 1D network on the graph coupled to the 3D
tissue by line sources. It scales best and is the standard method for this class of problem, but it
contradicts the requirement to mesh the vessel surfaces and exclude the lumen, and because the model
has no wall exchange at all it collapses to point sources at the terminals, which approach 2 already
provides more directly and with real geometry.

### What the cutoff buys

Estimated, with walls graded at `h = r/2` and terminal discs at `h = r_terminal/3`, about 65
triangles per disc, and three layers of tetrahedra per surface triangle:

| set | `r*` = 0 | 0.1 mm | 0.2 mm | 0.4 mm |
|---|---|---|---|---|
| 10 | 3.4e5 | 3.4e5 | 3.4e5 | 1.9e5 |
| 100 | 3.0e6 | 3.0e6 | 1.6e6 | 1.0e6 |
| 1000 | 3.1e7 | 1.6e7 | 9.6e6 | 1.9e6 |
| 10000 | 2.4e8 | 7.5e7 | 1.7e7 | 9.3e6 |

Vessel volume still meshed explicitly at `r*` = 0.2 mm: 100 % at set 10, 99.3 % at set 100, 95.9 %
at set 1000, 77.8 % at set 10000.

At set 10000 the terminal discs alone are 2.8e6 surface triangles, so there is a floor of roughly
8.5e6 tetrahedra that no cutoff can go below. That floor is the price of the only coupling the model
has, and it is affordable.

Suggested defaults, chosen to keep every set near or below 1e7 tetrahedra:

| set | `r*` |
|---|---|
| 10 | 0 |
| 100 | 0 |
| 1000 | 0.2 mm |
| 10000 | 0.4 mm |

These are starting points for the builder to confirm by measurement, not results.

## The design

### Where the work goes

In the slidesim repository, on a branch off `feat/lobule-3d`, which holds `generate_volume` and the
only 3D mesher. The vessel data stays where it is, outside the repository, and is referenced by
path from the scene, like a slide.

### Reading the trees

A new reader turns the five Arrow files of one set into segments and terminals. It drops nulls per
column, skips the terminal self-loops and the inlet edge whose outer node is unknown, derives
`r = sqrt(1e6 * volumes / (pi * L))` in mm, and scales every length by 1000 into um.

Terminal positions come from `T.arrow`, not from edge orientation. This was checked: every one of
`coordinates_1` to `coordinates_4` matches a node of its tree exactly, to 0.0 distance, in both the
13-terminal and the 10657-terminal set, and `coordinates_1` is the distal node of the `A` edge named
in `species_id_2` in every row checked. Deriving terminals from `preterminal_edges` instead would
need the orientation of each tree, since the inflow trees `A` and `P` put the terminal at the distal
end of a preterminal edge and the outflow trees `V` and `B` put it at the proximal end. `T.arrow` is
both simpler and verified.

The `T` row pairing is not spatial. The median spread between the four coordinates of one row is 5.6
mm at set 10 and 80.0 mm at set 10000, in a 100 mm box. It is bookkeeping for the 0D model and
carries no geometric meaning, so only the terminal positions are taken from it, never the pairing.

The radius and axis direction of a terminal disc come from its preterminal segment.

### Terminal discs

> **Superseded on 2026-12-01.** The terminal discs of this section, and with them the truncation
> of each preterminal lumen and the rule that the terminals move to the leaves of what the cutoff
> leaves, were replaced by terminal **beads**: a sphere at every terminal the table lists, which
> survives the cutoff and keeps its place. The volume of the lumina the cutoff drops is carried
> by a `porosity` cell field. See
> [the terminal beads design](2026-12-01-vessel-terminal-beads-design.md); the rest of this
> document still describes the implementation. This section is kept as the record of why the
> discs were built the way they were, which is what the beads had to replace.

A capsule ends in a ball, not a flat cap, so a terminal disc is not part of the capsule union's zero
set and has to be made. For each terminal, with `p` its position, `u` the unit direction of its
preterminal segment pointing outward, and `r` that segment's radius:

- The lumen is truncated at the disc. The terminal segment's capsule is replaced by a cylinder
  clipped by the half-space `(x - p) . u <= 0`, so the vessel stops flat at `p` instead of bulging
  past it. The vessel level set becomes `max(capsule_sdf, (x - p) . u)` locally for that segment.
- The disc is its own `Surface`, with `distance(x) = (x - p) . u` and a `near` box of the disc
  widened by `r + 2 tol`. Its `tol` is the whole element size there, not a wall's curvature
  tolerance: the rim is a sharp edge, where the level set is kinked and Mmg places its cut up to
  about an element from the true surface. The walls are tagged **before** the discs, which is the
  opposite of what an earlier draft said; see below.
- Its size is the wall size of its own vessel, `k r`, about 29 triangles per disc. An earlier
  draft asked for `r/3` and about 65; that needs a second spatial index over the discs for the
  size field alone, and is deferred until a solve shows the coarser disc is not enough.
- A disc is clipped when any part of it reaches outside the block, not when its centre does. The
  extent of a circle of radius `r` and normal `n` along axis `k` is `r sqrt(1 - n_k^2)`, which is
  exact, so a disc that only touches a face is not clipped. An earlier draft of this document
  tested the centre, which counts a disc sliced in half by a face as whole and loses half a
  terminal's exchange area without a word.
- A disc straddling a lateral side of the block is kept and clipped by it: the four sides have the
  lowest precedence, so the part inside stays the disc's. The bottom and top planes are the
  exception and claim first. That is not an oversight: a vessel crossing a plane leaves a crease
  between the plane and its own wall, and the plane has to win there or the wall's tolerance band
  takes the faces of the plane inside the cut circle. The plane's tolerance is a hundredth of the
  smallest element, so what a disc can lose to it is a band that thin.
- A terminal at a node where several segments of its own tree meet is refused, and so is a
  terminal listed twice. Neither has a single preterminal segment, so its disc would take the
  normal and the radius of whichever segment the file happened to list first, with no sign that
  anything was chosen.
- Two discs through one point, which the regenerated sets have at 12 of 13 `A` and `V` terminals,
  put the faces of the tissue between them within tolerance of both planes. Which of the two tags
  such a face takes, and with it which tree's pressure it carries, is then decided by a comparison
  of two near-zero distances. As with the merged walls, the geometry is accepted as what the data
  is and the count is reported: `coincident`, beside `swallowed` and `clipped`.

The trees of these sets pass through each other, so the union surface is creased wherever two
lumina cross, as it is at every joint of one tree. Mmg's cut of a level set strays at a crease by
a fraction of an element size however fine the mesh is: the feature is sharp, so the error does
not fall with `h^2 / r` the way a chord does. Meshing set 10 ran into this twice, at 1.15 and 1.04
times a wall's chord tolerance, which is 0.26 and 0.29 of an element against a tolerance of 0.125
of one. A surface therefore states a second tolerance, `crease_tol`, used only for a face that no
surface claims within its own, and it costs a disc nothing because a disc claims its own faces
within its own tolerance. Every other surface, here and in the lobules, has `crease_tol` equal to
its `tol`.

A first version gave the walls exactly one element, which is the allowance the disc rim takes.
Measurement since then says one element is not enough: a wall face came out 1.04 times its
allowance off at `GRADING` 0.6 and 1.08 times at 1.0, and the first of those was cut in an element
whose longest edge was 424.125 um against a requested size of 573.000 um, so the displacement was
1.40 of the element the face was actually in and the mesh had met the size field with room to
spare. The allowance is therefore `CREASE_OVER_SIZE = 1.5` elements, which covers all four
measurements with a margin of about a third.

#### The cutoff prunes, and the terminals move with it

An earlier version of this section kept a sub-`r*` preterminal segment as an explicit capsule
stub, so that every terminal of the file stayed exactly where the file put it. That is a dead
end for the only thing the cutoff is for. `wall_um` is capped at `MAX_WALL_OVER_RADIUS` times the
thinnest *kept* radius, so pinning the thinnest preterminal segments pins the thinnest kept
radius, and the cutoff then changes the element count hardly at all: measured on set 10, the
thinnest preterminal segment is 717.1 um whatever `radius_cutoff_um` says, `wall_um` is stuck at
573, and the mesh never falls below about 2.5 million tetrahedra however much of the tree is
dropped.

So the cutoff prunes the tree instead. A segment is kept when its radius is at or above `r*` and
the tree's root still reaches it through segments which are; a thick segment behind a thin one
goes with the thin one, because no flow could reach it once the thin one is gone and leaving it
would put a lumen in the tissue that nothing feeds. The root is the node `start_edge` names, the
one leaf of a tree that meets the circulation rather than the tissue, resolved as the lower-degree
end of that edge; a set that states none is pruned by radius alone.

The terminals then follow the topology rather than the table. A disc sits at every leaf of what
survives, except the root and except a leaf of the whole tree the table does not list. At `r* = 0`
those are exactly the terminals the table lists, so nothing changes for the full-detail case; above
it, a terminal whose own vessel is gone has moved up to the end of the vessel that carried it, and
several terminals behind one pruned vessel have become one. This is what the user asked for in so
many words: a terminal is a reference point where flow enters or leaves the tissue, not a fixed
point of the anatomy. A disc is therefore always attached to a wall and never a free-floating
patch that could trip `MesherError::Pieces`, and no terminal is lost - some are merged.

Measured on set 10 in the block `[[-15000, -15000, -15000], [120000, 120000, 25000]]`, this is
what the cutoff is worth:

| `r*` | kept | terminals A/P/V | thinnest kept | `wall_um` | tetrahedra | serial |
|---|---|---|---|---|---|---|
| 0 | 100 | 13/13/13 | 264.2 um | 200 | 8,594,144 | 863 s |
| 1000 | 58 | 1/13/13 | 1034.3 um | 827 | 1,982,129 | 516 s |
| 1300 | 30 | 1/5/4 | 1303.1 um | 1042 | 1,000,095 | 198 s |
| 1600 | 17 | 1/3/2 | 1641.8 um | 1313 | 524,778 | 115 s |

A cutoff which leaves a tree that exchanges with nothing to exchange through is refused; the
biliary tree is exempt, because losing it whole costs volume and not a boundary condition. A
useful side effect: the coincident terminals of these sets, 12 of 13 per tree at `r* = 0`, are
gone by `r* = 1300`, because the trees no longer reach the common points where they were
generated to meet.

Clipping at the box and being swallowed by another tree's lumen still lose a terminal, and those
two counts are reported separately, with the coincident count and the table's own count beside
them.

#### The absolute-priority carve is dropped

An earlier version of this section had every terminal disc, plus a short stub of its own vessel -
the cylinder of radius `r` from `p` back along `-u` by `2 r` - subtracted from every other lumen,
"so each disc reaches the boundary whatever surrounds it". That does not work, and the reason is
structural rather than a matter of tuning the stub.

A disc at `p` is on the boundary of the tissue only if there is tissue immediately on its outward
side, at `p + eps u`. The stub lies on the other side of the disc's own plane, at `p - t u` for
`t` in `[0, 2r]`, so `p + eps u` is never in it. Subtracting the stub from a surrounding lumen `C`
replaces `C`'s contribution by `max(C(x), -stub(x))`, and at `x = p + eps u` the point is outside
the stub, so `-stub(x) < 0` and `C(x) < 0` and the maximum is still negative. The carve cannot
change whether any disc is swallowed, whatever length the stub is given.

Carving forward instead, a tunnel of radius `r` from `p` along `+u` until it leaves the
surrounding lumen, would work geometrically. It is rejected: the tunnel is a channel that is not in
the data, up to 2.6 mm long and as thin as the vessel it serves, so it would fabricate transport
between a terminal and tissue the data does not connect, and 6084 such tunnels at set 10000 would
dominate the mesh with long thin features. Carving a pocket of fixed length instead would leave a
tissue bubble disconnected from the rest, which `generate_volume`'s single-piece check refuses.

So the construction truncates each preterminal lumen at its disc and reports the swallowed count
per tree, and does not try to rescue a swallowed disc. Truncation already settles the common case
in the regenerated data, where two trees end at the same point from different directions: both
lumina stop at that point and the tissue between their two half-spaces is real, so both discs are
on the boundary. What it cannot settle is a terminal in the middle of another tree's segment, and
that is a defect of the input, which the report names rather than hides.

`B` has no terminal tag. Its tree is closed, so its terminals stay part of `bile_wall` and its
capsules keep their ball ends with no truncation.

### The geometry

A segment becomes a capsule: a cylinder of its radius with a ball of the same radius at each end.
The union of capsules therefore has a ball of the right radius at every joint, which is what the
model asks for, with no separate sphere pass and no special case where radii differ across a
branch.

Two level sets, cut in this order, mirroring `Lobules3d::domain` where the lateral border is cut
before the vessels:

1. **The lateral block.** `value(x) = min(x - lo_x, hi_x - x, y - lo_y, hi_y - y)`, positive inside.
2. **The vessel union.** `value(x) = min over kept segments of (distance(x, segment) - r)`, positive
   outside every vessel.

The `z = 0` and `z = 24000` um planes are cut by the mesher's own bottom and top planes, as for the
lobules.

Evaluating the vessel level set naively is linear in the segments, which is 85252 at set 10000, and
it is evaluated at every vertex of every Mmg iteration. It needs a bounding-volume hierarchy over
the capsules, built once. This is the one genuinely new piece of machinery; `Curve::nearest` handles
a single polyline and does not help across tens of thousands of independent segments.

### Tags

Six tags, not one per terminal. The user's rule that every terminal of a tree shares one pressure
is what makes this possible, and it is also what makes it affordable: 42628 separate patches would
need 42628 surface predicates.

| tag | dim | what |
|---|---|---|
| `tissue` | 3 | the tetrahedra |
| `A_terminal` | 2 | the terminal discs of the arterial tree |
| `P_terminal` | 2 | the terminal discs of the portal tree |
| `V_terminal` | 2 | the terminal discs of the hepatic venous tree |
| `vessel_wall` | 2 | every meshed wall of `A`, `P` and `V` |
| `bile_wall` | 2 | every meshed wall of `B` |
| `block` | 2 | the six faces of the box |

`B` gets its own wall tag rather than sharing `vessel_wall`, so that the biliary surface can be
looked at and, later, given a condition of its own without remeshing. Both are no-flux today.

Tagging precedence follows the lobules, where a face in two tolerances goes to the surface of the
lower number: the box planes first (0), then the **walls** (1), then the terminal discs (2), then
the lateral sides (3).

An earlier draft put the discs ahead of the walls, so that a face at the crease between a disc and
its own vessel wall would be the disc's, "because that is where the boundary condition lives".
Measurement reversed it. The crease is a sharp edge and Mmg's cut strays from it by a fraction of
an element, so the disc's tolerance has to be the element size itself if the crease faces are to be
tagged at all. With the disc ahead of the wall, a tolerance that large hands the disc a sleeve of
wall one element long - on the fixture, 60 % more area than the disc itself - and imposes the
terminal pressure on it. With the wall ahead, a face that is genuinely on a wall stays the wall's,
the generous disc tolerance costs nothing but the faces at the rim, and the only loss is a ring of
the rim as wide as the wall's own tolerance. A terminal patch a little small is better than one a
lot too large, because the error of the large one is a pressure condition on a vessel wall.

Each wall surface uses `tol = (2 h)^2 / (8 r)` with its own `h` and `r`, and its `near` box is the
capsule's box widened by `2 tol`. The lobules' `h^2 / (4 r)`, the distance of a chord of `sqrt(2) h`
from the circle, was measured 1.01 times too small here, and the chord of `1.7 h` - Mmg's longest
edge at a target size - 1.045 times too small; the chord of `2 h` leaves a margin of about a third.
An overrun beyond it is a `MesherError::UntaggedFace` naming the wall and its distance, never a
wrong tag.

The lateral sides are four surfaces, one plane each in a slab of its own, not one surface for the
minimum of the four. Each plane is cut exactly, but their minimum is kinked along the four vertical
edges of the block, where the cut strays by about an element - 38 um at an interior size of 200 on
the fixture - so the tolerance has to be of the order of the interior size. A tolerance that large
on a surface evaluated everywhere would quietly take a wall face deep inside the block that its own
wall failed to claim; the slab keeps each side to its own neighbourhood.

The bottom and top planes keep a tolerance of a hundredth of the smallest element size rather than
the lobules' absolute `1e-6` um. Mmg works on coordinates scaled by the bounding box, so its drift
is relative: on a block 1200 um wide a vertex of the top plane came out 0.018 um above it.

One thing the builder must not copy from the lobules: `hausdorff_um = h^2 / (8 * r_max)` uses a
single global `h` and the largest radius. Here radii span 28 um to 2883 um, a factor of 100, so that
formula gives about 1.7 um over a 115000 um block and will make Mmg very slow for no benefit.

`VolumeDomain.hausdorff_um` is one scalar, so following the `h` and the `r` of the same vessel needs
an API change, and this change makes it: **`hausdorff_um` moves from `VolumeDomain` onto `LevelSet`**,
so the lateral block and the vessels can differ, and the vessel value is computed from the thinnest
*kept* vessel with its own `h`, giving `hausdorff = h^2 / (8 r)` with `h` the size field's own
smallest value, which scales with the vessel instead of against it. The lateral sides get
`interior_um^2 / (4 * span)`, and the adaptation before the cuts takes the smallest of the level
sets, since whatever it leaves too coarse no later cut can recover. The lobule path keeps its current value by passing the same
number on both of its level sets, so its meshes do not change. If measurement shows per-surface
Hausdorff is also needed, that is a second step and is called out as such.

### The size field

Graded: `h(x) = min(h_interior, clamp(k * r_nearest(x), h_min, h_interior) + g * d(x))` with `k`
around 0.5, so roughly 13 elements around each vessel, `d` the distance to the nearest wall and `g`
0.3. The clamp alone, which an earlier draft of this section wrote, has no distance in it and would
hold the whole block at the wall size of whichever vessel happens to be nearest; the `g d` term is
what makes it fall back to the interior size, over about `ln(h_interior / h_wall) / g` elements,
around nine for the sizes the real sets use. The nearest radius and the distance come from one
search of the same hierarchy as the level set. `h_interior` and `h_min` are scene options, as
`interior_um` and `wall_um` are for the lobules.

`wall_um` is refused above 0.8 times the radius of the thinnest vessel in the mesh, the lobules'
`MAX_WALL_OVER_RADIUS`: above it the cut strays farther from a wall than any workable tolerance and
the faces come back untagged. Raising `radius_cutoff_um` raises that bound with it, and this is
what ties the two numbers together. The scene below asks for `wall_um` 300 with `radius_cutoff_um`
0, which the mesher refuses, because the thinnest segment of set 10000 is 28 um: either the cutoff
goes up to 375 um, or the wall size comes down to 22 um and the mesh of a 115 mm block becomes
astronomical. The refusal says which, with the number. That is the intended way to choose `r*`: it
is the smallest vessel the mesh can afford to resolve, not a free parameter.

`background_um` follows `h_interior`, as `interior_um` does for the lobules. The background grid
does not have to resolve the thinnest vessel directly, because the mmg3d adaptation to the size
field runs before the mmg3dls cut and is what brings the mesh down to `k r` at the walls. What the
grid does have to do is be fine enough that the adaptation can reach that size, which is the real
reason the size field cannot be made arbitrarily fine: the mesher refuses an `h_interior` more than
64 times the smallest size the field asks for anywhere, with the bound stated in the error, rather
than running for an hour and dying. An earlier draft wrote this rule the other way round, refusing
an `r*` whose `k r*` is *above* `h_interior / 64`, which contradicts its own reason; and it tied the
rule to `r*` rather than to the size field, although `h_min` floors the size whatever `r*` is.
`r*` = 0 at the large sets is an estimate in the table below, not a configuration anyone should run.

### The scene

A fourth `MeshSource` variant beside `gmsh`, `polygons` and `lobules`. The variant is selected by
`format`, which is what `MeshSource` is tagged by; an earlier draft of this example wrote `kind`:

```json
{
  "format": "vessels",
  "path": "Rectangle_quad_10",
  "bounds_um": [[-15000, -15000, -15000], [120000, 120000, 25000]],
  "radius_cutoff_um": 0,
  "size": { "wall_um": 200.0, "interior_um": 5000.0 }
}
```

That is `testdata/studies/vessels/vessels_10.scene.json` as it stands. The bounds clear the
vessels on every side. An earlier draft of this document wrote `[[-5000, -5000, 0], [110000,
110000, 25000]]`, the box of the tree's *nodes*, which cuts every outermost capsule along its
radius and lays the hub balls across the plane `z = 0`: meshing it fails at a boundary face
1.15 times the wall tolerance from its own wall, in the crease where the plane cuts a lumen open.
The radius of the thickest segment of set 10 is 2.9 mm, so 10 mm of clearance past the node box
is enough and 5 mm would not be. `path` is the directory
holding `graphs/`, resolved against the scene file, and set 10 is 64 KB, so the repository carries
its own copy beside the study rather than reaching out of the tree for the generator's directory.
`bounds_um` is the block, given explicitly in um because the user's decision is to extend past the
ply, so the ply is no longer the domain and reading bounds from it would be misleading.
`radius_cutoff_um` is `r*`. The scene's `dimension` is 3.

`wall_um` is 200 and not the 300 an earlier draft of this example wrote, because the thinnest
segment of set 10 has a radius of 264 um and the `0.8 r` rule below refuses anything above 211 um.
The larger sets are thinner still and need either a cutoff or a smaller wall size, as the next
paragraph works out.

The mesher refuses `bounds_um` that leave any terminal outside, naming the count, unless
`clip: true` is set, which is left out of the scene above because it defaults to false. That makes the extension the default and clipping an explicit choice, which is
the right way round: a silently clipped terminal is a silently missing boundary condition. The ply is
not read at all; it stays in the data directory as the record of what the generator was given.

### The pressure boundary conditions

The user's decision is to ignore the flows in the data and drive the model with pressures. slidesim
has only `PressureBoundary { tag, pressure }` in Pa, with no flux condition on the pressure
equation, so this is also the only option the contract offers. Model units are um, s, Pa.

Proposed, anchored on `docs/parameters/m2-perfusion-mouse.md`:

| tag | pressure |
|---|---|
| `A_terminal` | 780 Pa |
| `P_terminal` | 390 Pa |
| `V_terminal` | 0 Pa |

`V` at 0 Pa is the reference, as `central_wall` already is in the lobule studies. `P` at 390 Pa is
the portal-to-central drop that [Shibayama 1975] and [Bonfiglio 2010] agree on and that slidesim
already uses. `A` at 780 Pa is one further portal drop above `P`, chosen only to satisfy
`P_A > P_P > P_V`. It has no literature anchor, because `docs/parameters` has no arterial number,
and it is the one value in this document that should be replaced by a measured one.

A consequence the builder should expect and not treat as a bug: with the same number of `A` and `P`
terminals, the same geometry and one uniform permeability, the flow split follows
`(P_A - P_V) / (P_P - P_V)`, so `P_A > P_P` gives more arterial than portal flow. The data, and the
liver, have the opposite: `A / (A + P) = 0.200`. Reproducing a 20:80 split under a uniform
permeability would require `P_A < P_P`, which contradicts the stated ordering, or a resistance at
the arterial terminals, which the contract has no way to express today. The ordering stands by the
user's decision; the mismatch is recorded here so it is not rediscovered as a defect when the solver
runs.

The substance enters at constant concentration at `A_terminal` and `P_terminal` as
`{"tag": "...", "dirichlet": <mM>}` and leaves freely at `V_terminal`, which with advection is
outflow and needs no condition. `vessel_wall`, `bile_wall` and `block` are left out of
`fields[].boundaries`, which already means zero flux.

`perfusion.direction` becomes optional, and so does `perfusion.k_along`, which is the
permeability along that direction: the two travel together, and a perfusion with one and not the
other is refused rather than left with a number nothing reads. The vessels study leaves out both.
`direction` names a scene map whose gradient orients the permeability, and a scene of dimension 3 takes no maps at all: the
lobules get away with it because their `zonation` is a virtual map id the lobule source supplies,
and the vessels have nothing of the kind. Left out, `K` collapses to `k_across * I`, which is the
isotropic permeability this model wants anyway, and `k_along` is not read. An earlier draft of the
plan proposed a constant `uniform` map instead, with a zero gradient blending to the same tensor
and no contract change; that is impossible, because a 3D scene cannot carry the map. The study is
written but cannot run, because the solver is 2D: its value is that the schema pins the pressure
conditions now rather than leaving them to be invented later.

### Outputs and visualization

`slidesim mesh scene.json --out mesh` writes what it already writes, with no change:

- `mesh.vtu`, the tetrahedra with one cell array per volume tag
- `faces.vtu`, the boundary triangles with one cell array per face tag
- `mesh.json`, the `GeneratedMesh` and its tags
- `quality.json`, extended with a `vessels` object: the union volume of the meshed lumina and the
  volume of what the cutoff dropped, both in mm^3, the number of segments below `r*`, and one line
  per inflow or draining tree with its terminals, how many of them another lumen swallowed and how
  many lie outside the block. The object is absent from the quality of a mesh with no vessels, so
  the gmsh and lobule reports keep their shape. The volumes are totals and not per tree: each one
  costs a million-sample scan of its own, and no table in this document asks for the split.

ParaView reads both VTU files, and the per-tag face arrays colour the `A`, `P` and `V` terminal
patches separately with no further work. `scripts/render_vtu.py` is of no use here; it reads
triangles only.

The browser view replaces ParaView when milestone 7 lands. Nothing in this change should be built
around ParaView in a way that has to be undone then, which is why the only output is the existing
VTU pair.

### Caps and budget

Set here rather than left open, so that `r*` can be judged against something:

| set | tetrahedron cap | wall-clock budget, serial | in CI |
|---|---|---|---|
| 10 | 1e6 | 3 min | yes |
| 100 | 4e6 | 10 min | no |
| 1000 | 1.2e7 | 30 min | no |
| 10000 | 1.2e7 | 30 min | no |

The reference point is the seven-lobule mesh: 1,770,520 tetrahedra in 489.5 s serial. The caps above
assume meshing time grows a little worse than linearly in tetrahedra, so 1.2e7 at 30 min is
optimistic by roughly a factor of 2 and may have to be relaxed once measured. Only set 10 is small
enough for CI; the others are run by hand and recorded in a results document, as the lobule meshes
were.

**Measured, and the table above is wrong by an order of magnitude.** Set 10 at the scene's own
`wall_um` 200 and `interior_um` 5000, with no cutoff, is 8,594,144 tetrahedra and 1,620,982
vertices in 862.8 s serial and 1.8 GB, one piece, wall deviation 0.87 of the tolerance, edge
length 3.3e-4 to 1.48 of the size field, dihedral angles 0.12 to 178.80 degrees with 99.9995 % of
them at least 15 degrees, and the union volume 6356.5 mm^3 against the 6357 mm^3 the sampler
reports before meshing. The smallest set is therefore already at what this document guessed was
the floor for set 10000, and more than 8 times its own cap. The cost is the vessel walls: a 135 mm
block resolved to `k r` at every wall, with 100 vessels of radius 0.26 to 2.9 mm in it, and the
graded shell of about nine elements around each. Nothing in the table survives this, and set 10
is too slow for CI as well. The caps and the budgets have to be set again from measurements of
the larger sets, which is work for the runs the user's new trees will make worth doing.

A mesh over its cap is a failure of the chosen `r*`, not of the mesher, and the error names the
`r*` that would fit.

### Validation

- The 13-terminal set meshes, is one piece, has no untagged face, and every terminal of `A`, `P` and
  `V` that is neither clipped nor swallowed carries a disc patch, with the three counts reported.
- Vessel volume: the volume removed by the cut, measured from the mesh, against the sum of
  `pi r^2 L` over the kept segments, which is 7389 mm^3 at set 10 before the cutoff.
- Tetrahedron counts and dihedral angles against the caps and the goal the lobule work used, with
  the same honesty about slivers: the seven-lobule mesh kept 63 tetrahedra below 5 degrees and that
  was accepted with a follow-up Mmg pass.
- The cutoff is the identity at set 10: `r*` = 0 and `r*` = 0.2 mm must give the same mesh, because
  the smallest radius there is 0.264 mm.
- Each set up to 10000 meshes within its tetrahedron cap at its suggested `r*`, with the time
  recorded.

## Open questions

None block the work. One is parked by the user's decision rather than answered:

**The unit of `volumes` is taken as litres**, by the user's decision, "for now". The rectangle and
all coordinates are confirmed to be in mm. The evidence for litres is physiological only - the
vascular fraction, the Murray constant and the implied root flows - and the geometry cannot
corroborate it, because the generator assigned radii without any collision check. If the column
turns out to be mm^3, every radius is 1000 times smaller, 0.13 to 2.88 um, the vessels occupy
4e-6 % of the block, and a graded mesh of set 10 alone costs about 3.4e8 tetrahedra: a different
project, not a different parameter. The reader should therefore treat the radii here as an
assumption with a factor-of-1000 risk, which is why the scale lives in one place in the code and is
reported in every `quality.json`.

Everything else is settled below.

## Decided since the first draft

- **The block is extended, not clipped**: `[-5,110] x [-5,110] x [0,25]` mm, 330.6 mL. No terminal is
  lost at any set. `rectangle.ply` is no longer the meshed domain.
- **Overlap removes volume once, not twice**, because the level set is a `min` over capsules. The
  excluded volume is the union: 6357 mm^3 at set 10 to 13487 mm^3 at set 10000, which is 34 to 173 per
  cent less than a naive sum over segments. Three quarters of the two-capsule overlap at set 10 is
  adjacent segments sharing a joint, which is correct behaviour, and genuine crossings are about
  2.4 % of the vessel volume.
- **No priority carve between trees.** The union handles overlap by construction; only the terminal
  discs are protected, with absolute priority.
- **Isotropic permeability through a constant direction map.** `Perfusion.direction` is required and
  names a 2D scene map, so the study supplies a constant raster. Its gradient is zero, the weight
  `w = |g|^2 / (|g|^2 + g0^2)` is zero, and `K` collapses to `k_across * I`, exactly isotropic, with
  no change to any contract or schema. Making `direction` optional is the cleaner long-term shape and
  belongs with part B, where a 3D solver can be written against it. Until then the constant map is a
  documented stand-in, not a trick: the study states in a comment why the map is constant.
- **The volume scale is one named constant**, `VOLUME_UNIT_MM3 = 1e6`, used in exactly one place in
  the reader, so the factor-of-1000 risk above is a one-line change and not a hunt.

## What is left to the builder

- The bounding-volume hierarchy: its kind, its build, and whether the level set and the size field
  share one.
- Whether `r*` is one number or a per-tree number. One is proposed, because the trees already differ
  by radius and a single cutoff keeps the knob honest; per-tree would be a second knob to justify.
- The names in the scene schema, and whether `block` should accept more than a ply.
- Measuring the suggested `r*` values and the caps, and replacing both with what the meshes actually
  cost.
- Whether per-surface Hausdorff is needed after per-level-set Hausdorff is in.

## Calls made while writing this up

These were settled rather than asked, and are worth a glance when reading:

- `volumes` is taken as litres on physiological grounds: the vascular fraction, the Murray constant
  and the implied root flows all land within a factor of 2.6 of a liver. The geometry cannot confirm
  it, because the generator assigned radii without any collision check. The total tissue volume in
  `T.arrow` is exactly 1e-6 in every set, which matches no clean unit against a 330.6 mL block, so it
  is a nominal value of the generator and is not used.
- A union of capsules is used rather than any priority carve between trees, because no unit reading
  gives collision-free input at the larger sets and a union does not need it. Only the terminal
  discs are carved, with absolute priority.
- Terminal positions come from `T.arrow`, which was verified exact, not from edge orientation.
- The unmeshed volume below `r*` is left uncompensated and reported, instead of forcing a contract
  change into this one.
- `hausdorff_um` moves from `VolumeDomain` to `LevelSet`, with the lobule path unchanged.
- `background_um` follows `h_interior`, and `r*` is refused below `h_interior / 64` in `k r` terms.
- Terminal discs truncate the lumen flat, own their size at `h = r/3`, outrank the walls, and keep a
  capsule stub when their segment is below `r*`.
- `B` gets `bile_wall` and no terminal tag.
- The caps and the wall-clock budgets in the table above.
- the block is given as explicit `bounds_um` in the scene and the ply is not read, because the
  block now extends past it; clipping is opt-in via `clip: true` and refuses by default.
