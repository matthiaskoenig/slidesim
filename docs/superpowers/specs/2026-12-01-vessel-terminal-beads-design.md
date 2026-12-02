# Terminal beads and the porosity field: every terminal at any element budget

Companion to `2026-11-30-slidesim-vessels-design.md`, which this document amends. Read that one
first: it defines the trees, the terminal discs, the size field, the tags and the scene.

## Intent and why

The tissue mesh of set 10 costs 8,594,144 tetrahedra and 863 s when every vessel is meshed. The
radius cutoff brings that down by a factor of 16, but it pays for it with the terminals: at a
cutoff of 1600 um only 1 of 13 `A`, 3 of 13 `P` and 2 of 13 `V` terminals survive, because a
terminal sits at the thin end of a tree and the thin end is what the cutoff removes. The
terminals are the entire boundary condition of the transport problem. Trading them for elements
is trading the physics for the mesh.

This design breaks that trade. The element budget and the terminal count become independent of
each other.

### What sets the element count, measured

The element size at a vessel wall is `clamp(0.5 r, wall_um, interior_um)`, and `wall_um` may not
exceed `0.8 r` of the thinnest meshed vessel, or the level-set cut strays farther from the wall
than the wall's own tolerance. So the thinnest meshed vessel sets a floor under the element size
of the **whole mesh**, not just of its own neighbourhood: the trees reach into every part of the
block, so almost every point of the tissue is within a few millimetres of some wall.

The measurement that pins this down: at a cutoff of 1600 um the mesh has 524,778 tetrahedra in a
block of 729,000 mm^3, a mean element volume of 1.39 mm^3 and so a mean element size of 2030 um,
against a wall size of 1313 um and an interior size of 25,000 um. The interior size is never
reached anywhere. The mesh is, to within a factor of 1.5, uniform at the wall size.

Two consequences, both measured:

- Grading faster does almost nothing. Raising `GRADING` from 0.3 to 0.6 on that scene took
  524,778 tetrahedra to 460,087, a saving of 12 %.
- Lowering the cutoff is the only large lever there is, because it is the only thing that raises
  the floor. Cutoff 0 to 1600 is 8,594,144 to 524,778, a factor of 16.4.

So the question is not how to mesh a thin tube more cheaply. It is how to stop a thin tube from
setting the element size of the entire block, while keeping what the thin tube is there for.

## Goals

- Every terminal in a tree's table reaches the mesh as a tagged boundary surface, at its own
  position from the file, at any radius cutoff.
- The element count is set by one scene parameter and not by the thinnest vessel in the file.
- The tissue volume available for transport is correct to within a stated and reported error,
  including the volume of the vessels that are not meshed.
- The mesher reports, per terminal, what a solver needs in order to correct the exchange for the
  fact that the meshed terminal is not the same size as the real one.
- Set 10 meshes with all 39 terminals in under 200 s and under 1.2 M tetrahedra.

## Non-goals

- Exchange through vessel walls. The brief is explicit: no exchange through the walls, only at
  the terminals. The unmeshed vessels therefore conduct and exclude volume, and nothing else.
- Solving a 1D network on the pruned branches. Every terminal of a tree shares one pressure, so
  a pruned branch carries no information the PDE needs. It is geometry, not an unknown.
- Anisotropic metrics, faceted tubes, a tensor metric path in Mmg. All were considered; see
  Approaches.
- The 3D solver itself. This design produces the mesh, the tags and the per-terminal metadata a
  solver will need. `crates/pde/src/discretization.rs` still refuses anything but dimension 2.

## Anti-goals

- A mesh that is cheap because a terminal silently moved, merged or vanished. The previous
  cutoff work made terminals move, and said so in the report; this work must make them stay.
- A volume correction that hides a modelling error inside a fitted constant. The porosity field
  is a measured geometric fraction, reported against the independently computed union volume.
- A terminal whose exchange area is wrong by a factor of 100 with nothing in the output to say
  so.

## Constraints

- `MAX_WALL_OVER_RADIUS = 0.8` (`crates/mesher/src/lobules3d.rs:86`). Above it the cut strays
  past the wall's tolerance. Mmg asserts outright at `1.0`:
  `MMG5_mmg3dBezierCP: Assertion 'ps > 0. || ps2 > 0. && "Negative projection of normal at tria
  onto normal at point: surface degeneracy"' failed`.
- `MAX_GRADING = 64.0` (`crates/vessels/src/domain.rs:39`). The interior size may not exceed 64
  times the smallest wall size, or the background grid cannot be adapted down in one pass.
- Mmg is driven with a scalar metric (`crates/mesher/src/mmg.rs:313` passes `MMG5_Scalar`). There
  is no tensor path.
- The mesher is serial. Meshing time is roughly linear in the element count.
- Volumes are reported in litres; lengths and the scene are in um.

## Approaches

Five ways to cut the element count were considered. All five keep the lumina as geometry; they
differ in what they give up.

1. **Tolerance from the local element size.** The face tolerances are derived from the size at
   the wall rather than from the size where the face is, which is why faster grading broke
   tagging in earlier sweeps. Correct, and worth doing on its own, but the measurement above
   shows the mesh is nearly uniform at the wall size, so faster grading buys about 12 %.
2. **Anisotropic metric along the tube axis.** A tube is curved only across its axis, so it needs
   fine elements in two directions, not three. Potentially 5 to 10 times on the tube's own
   sleeve. Rejected for now: it needs a tensor metric path through Mmg that does not exist, and
   anisotropic metrics with level-set cutting are the least robust corner of Mmg. It does not
   address the floor, only the sleeve, and the sleeve is not where the elements are.
3. **Faceted tubes.** Replacing each cylinder by a hexagonal prism of the same cross-sectional
   area (circumradius `1.0996 r`) removes the chord tolerance, because a flat facet has no
   curvature to resolve. Rejected as the main lever: it removes the chord constraint but not the
   feature-size constraint. An element still has to be smaller than the tube for the level set to
   cut the tube at all, so the floor moves from about `0.5 r` to about `0.8 r` and no further.
   A factor of 4, at the cost of a new distance function, a new joint treatment and a crease at
   every facet edge.
4. **Driving the size field from the terminals instead of the walls.** Physically apt, since the
   walls carry no flux, but it founders on the same floor: the wall still has to be resolved to
   exist as a hole at all.
5. **Decoupling the terminal from its vessel (this design).** The terminal stops being a disc
   whose size is the vessel's radius and becomes a bead whose size is chosen. The thin vessels
   stop being meshed, and their volume is carried by a field instead of by a hole. The floor is
   then a scene parameter.

Approach 5 is the one taken, because it is the only one of the five that moves the floor rather
than the sleeve. Approach 1 is done anyway, as a correctness fix with its own value: it makes the
reported tolerance the one that actually applied.

## The design

### Terminal beads

A terminal becomes a **bead**: a sphere centred on the terminal node, of radius

```
R = max(bead_um, r_preterminal)
```

carved out of the tissue along with the lumina, its surface tagged `A_terminal`, `P_terminal` or
`V_terminal` as the disc was. `bead_um` is a new scene field under `mesh.size`.

What this changes against the disc:

- **A bead exists whether or not its vessel is meshed.** A terminal on a branch below the cutoff
  is a sphere standing alone in the tissue. A terminal on a meshed branch is a sphere merged into
  the end of its capsule. Nothing is truncated: a capsule already ends in a ball of its own
  radius at the terminal node, and the bead is a sphere of at least that radius at the same
  point, so the bead covers the end ball and the union does not reach past the terminal. (The
  disc needed a cutting plane because it was flat and the end ball bulged past it; the bead
  removes that whole mechanism, and with it the `planes` of the domain.)
- **The bead has no rim.** The disc's sharp rim is the reason a disc takes a whole element size
  as its tolerance. A sphere is smooth, so a bead takes a chord tolerance, `(LONGEST_EDGE h)^2 /
  (8 R)`, like a wall. It still meets the capsule in a crease where its vessel is meshed, which
  is the crease treatment every joint already uses.
- **The bead sets its own element size**, `clamp(0.5 R, wall_um, interior_um)`, by the same rule
  as a wall. With `bead_um` at or above the cutoff, no bead lowers the floor.
- **A bead is clipped by the block** on the same rule as a disc: clipped when any part of it
  reaches outside, which for a sphere is `|c_k - bound_k| < R`.
- **Coincident terminals stay coincident.** Two beads of different trees through one point
  overlap, and the faces between them are within tolerance of both. That is the same ambiguity
  the coincident discs have today, it is reported the same way, and it is a property of the data.

The exchange area is now wrong on purpose. A bead of radius 1600 um standing in for a terminal of
radius 264 um has 147 times the area. The mesher therefore reports, per terminal:

| field | meaning |
|---|---|
| `tree` | `A`, `P` or `V` |
| `at_um` | the terminal node, from the file |
| `radius_um` | the true preterminal radius |
| `disc_area_mm2` | the true terminal area, `pi r^2` |
| `bead_radius_um` | `R` as meshed |
| `bead_area_mm2` | the meshed area of the bead, its cap inside any meshed lumen removed |
| `unmeshed_branch` | whether the radius cutoff dropped the segment this terminal ends |

A solver prescribing a pressure at a terminal uses `disc_area_mm2 / bead_area_mm2` as the
transfer correction, in the way a well index corrects a reservoir cell for a wellbore it cannot
resolve. This design does not choose the solver's form; it guarantees the numbers are there and
that they are the real geometry, not the meshed one.

#### Measured: a larger bead rescues swallowed terminals

Not anticipated when this was designed, and worth recording. A terminal is *swallowed* when
another lumen covers its bead, so the bead reaches no tissue and carries no face: that terminal
is a boundary condition the run does not have. Measured on set 10 in the block
`[[-15000, -15000, -15000], [120000, 120000, 25000]]`, by bead radius:

| cutoff | `bead_um` | swallowed of 39 |
|---|---|---|
| 1300 | 0 (bead = vessel radius) | 33 |
| 1300 | 1302 | 23 |
| 1600 | 1641 | 11 |
| 1600 | 2500 | 8 |
| 1600 | 4000 | 5 |
| 1600 | 6000 | 2 |

Swallowing is a property of the data: the terminals of this set sit close to vessels of other
trees, and a disc at the terminal node is inside a neighbouring lumen whatever the mesh does.
A larger bead reaches past the swallowing lumen and out into the tissue, so raising `bead_um`
buys boundary conditions as well as elements. It also widens the gap between `disc_area_mm2`
and `bead_area_mm2`, which is exactly what the transfer correction is for. `bead_um` is
therefore a real tuning knob for a study, not only a mesh-cost knob.

### The porosity field

The mesh carves the kept lumina and the beads. The vessels below the cutoff are not carved, so
the tissue mesh occupies their space. The mesher writes a per-tetrahedron field

```
porosity = 1 - (volume of the element inside the uncarved lumina) / (volume of the element)
```

to the volume mesh as a cell array named `porosity`, so a solver can scale the storage term and
the mass balance is right even where the geometry is not.

How it is computed: the uncarved capsules go into the existing `rstar` R-tree. Only elements
whose bounding box meets a capsule's bounding box can have a non-zero fraction, which at a cutoff
of 1600 um is a few thousand of half a million. Each of those is sampled at 64 stratified points
and the fraction is the share inside the uncarved union. Every other element gets exactly 1.

Validation, reported on every run:

- the sum of `(1 - porosity) * volume` over the elements, against the uncarved union volume from
  the existing Monte Carlo estimate;
- the tissue volume three ways: the meshed volume, the meshed volume weighted by porosity, and
  the block minus the full lumen union. The second and third agree to within the volume the beads
  over-carve, which is reported as its own number.

### The scene

```json
"size": {"wall_um": 1313.0, "interior_um": 25000.0, "bead_um": 1600.0}
```

`bead_um` defaults to `wall_um / MAX_WALL_OVER_RADIUS`, the thinnest vessel the given `wall_um`
can mesh, so a scene that does not set it gets beads exactly at the floor its wall size already
implies. It is refused when it is not finite and positive.

The radius cutoff keeps its present meaning for walls and loses it for terminals: it prunes
capsules, it no longer prunes terminals, and the `vessels:` report line changes from "N terminals
of the M its table lists" to the full count with the number standing on an unmeshed branch beside
it.

### Tags and outputs

`TAGS` is unchanged: a bead carries the terminal tag of its tree, so every consumer of
`A_terminal`, `P_terminal` and `V_terminal` keeps working. New outputs are the `porosity` cell
array on the volume mesh and a `terminals.json` beside `mesh.json` holding the table above.

### What this costs

At `bead_um = 1600` and a cutoff of 1600 um on set 10: the 17 meshed capsules as today, plus 39
beads of radius 1600 um. A bead's surface of 32.2 mm^2 at an element size of 1280 um carries
about 45 triangles, so the beads add a few thousand elements to 524,778, and all 39 terminals
are present. The beads carve about 670 mm^3, 0.09 % of the block, against the 2697 mm^3 (0.37 %) the
cutoff leaves uncarved and the porosity field accounts for.

## Validation, and what it found

Measured on set 10 in the block `[[-15000, -15000, -15000], [120000, 120000, 25000]]`, at a
cutoff of 1600 um with `wall_um` 1313 and `interior_um` 25000, unless stated otherwise.

- **Every terminal of every tree's table appears in the mesh as a tagged surface, and the tag
  counts match the table counts.** Half true, and the half that fails is the important one. Every
  terminal does get its bead: 39 of 39, at every cutoff, which is what the beads were for. But
  only 12 of those beads carry a face of the mesh. 36 of the 39 terminals sit at 12 points shared
  by all three trees, at exactly equal coordinates; three beads at one point are one sphere of
  one radius, a face takes one tag, and the tie falls to whichever of them the terminal table
  lists first. That is not a tree order, and `V` loses for a sharper reason than bad luck: the
  `A` and the `V` of one table row sit at exactly the same point, and a row is read `A`, `P`,
  `V`, so a `V` bead is always preceded by the `A` bead of its own row at its own place.
  `A_terminal` ends with 1244 faces, `P_terminal` with 1205 and `V_terminal` with **none at
  all**, so the draining tree has no outflow boundary. This is the data, not the mesh: a
  transport study on these sets needs terminal points that differ between the trees. The mesher
  now says it per tree, and `TerminalReport::with_face` carries the count.
- **A bead on a pruned branch and a bead on a meshed branch both produce a connected,
  single-piece mesh.** Holds: at a cutoff of 1600 um every one of the 39 beads is on a pruned
  branch, and the mesher's single-piece check passes.
- **The tissue volume three ways, with the bead over-carve as its own number.** The over-carve
  is now `VesselReport::beads_mm3`, the part of the carved void inside a bead and outside every
  vessel wall, sampled like the union itself. It is smaller than the design feared: 177 mm^3 of
  the 3891 mm^3 the example carves, 4.5 %, because the beads overlap each other and most of each
  one sits inside lumen the mesh carves anyway. Before this it was counted as lumen in
  `union_mm3` and nothing said so.
- **The porosity field accounts for the volume the cutoff dropped.** Holds: 2518 mm^3 against the
  2517 mm^3 of the independent Monte Carlo estimate, over 34,163 of the 649,771 tetrahedra.
- **The element count at a fixed `bead_um` does not change when the cutoff is lowered below
  `bead_um / MAX_WALL_OVER_RADIUS`.** Not measured. The floor claim is supported indirectly: the
  sweep below raises `bead_um` from 1641.8 to 4000 um at a fixed cutoff and the element count
  moves only from 650 k to 735 k, which is the mesh following the parameter rather than the file.
- **Set 10 at cutoff 1600: under 1.2 M tetrahedra and under 200 s.** Holds with room: 649,771
  tetrahedra in 49 to 65 seconds. The design named `bead_um = 1600`; that value is refused,
  because `wall_um` must stay at or below 0.8 times the bead radius and 0.8 x 1600 = 1280 < 1313.
  The example scene uses 1641.8 um, the thinnest radius a 1600 um cutoff keeps.

| `bead_um` | terminals | swallowed | carrying a face, A/P/V | tetrahedra | serial |
|---|---|---|---|---|---|
| 1641.8 | 39 | 11 | 6/6/0 | 649,771 | 49-65 s |
| 2500 | 39 | 8 | 8/6/1 | 687,835 | 57 s |
| 4000 | 39 | 5 | 8/6/1 | 734,810 | 67 s |

## What is left to the builder

- The sampling count for the porosity field. 64 stratified points per touched element is a
  starting value; raise it if the reported volume discrepancy exceeds 1 % of the uncarved union.
- Whether `bead_area_mm2` is computed from the tagged faces of the mesh or analytically. The
  tagged faces are the honest answer and need no new geometry; the analytic one is cheaper and
  does not depend on the mesh. Prefer the tagged faces.
- The exact wording of the changed `vessels:` report lines.

## Open questions for the user

- Is a sphere the right stand-in, or should the bead keep the disc's orientation and be a short
  cylinder along the preterminal direction? A sphere is simpler, has no rim and no preferred
  direction; a cylinder preserves the idea that flow leaves across a face with a normal. The
  recommendation is the sphere, because with no wall exchange the terminal is a point source and
  its shape carries no physics.
- Should `bead_um` be per tree? `A`, `P` and `V` terminals have different radii, and one bead
  size for all three is coarser than it needs to be for the thick trees. The recommendation is
  one value, because the floor is global anyway.
