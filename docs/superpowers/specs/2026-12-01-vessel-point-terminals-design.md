# Point terminals and the tissue mesh - design

Date: 2026-12-01
Status: proposed

## Intent

A vessel mesh of the liver is meant to carry a transport simulation whose boundary data sit at
the terminal nodes of the arterial, portal and hepatic venous trees. Until now a terminal was
geometry: a sphere (a bead) carved out of the tissue, whose surface carried the tag the study put
its pressure on. That is what makes the mesh expensive, and above a few hundred terminals it stops
working at all.

This design removes the terminal from the geometry. A terminal becomes a point with a pressure, a
flow and a radius; the tissue mesh becomes a plain block at one element size; and the vessel trees
are written as their own files, for visualization rather than for meshing.

## Why

The element count of a mesh with carved terminals is set by the terminals, not by the tissue. A
carved bead has to be larger than an element or no face can be tagged on it - the contract is
`wall_um <= 0.8 * bead_um`, so a bead of radius `R` needs `R >= 1.25 h`, and one bead then takes at
least `(4/3) pi (1.25 h)^3 = 8.2 h^3` of tissue. For `N` terminals allowed to take a fraction `f`
of a block of volume `V`:

    elements  ~=  6 V / h^3  =  49 N / f

independent of the block. At `f = 5 %` that is about a thousand elements per terminal, which is
32k elements for the 33 terminals of the smallest tree set and 29M for the 30,003 of the largest.

Measured on the 100 x 100 x 20 mm liver block of `rectangle.ply`, with no refinement at the vessel
walls at all (one uniform size, every vessel pruned, only the beads carved):

| set | terminals | h | bead | result |
| --- | --- | --- | --- | --- |
| 10 | 33 | 3000 um | 3750 um | 204,181 tetrahedra, 27 s |
| 100 | 303 | 1600 um | 2000 um | 1,446,727 tetrahedra, 154 s |
| 1000 | 3003 | 1000 um | 1250 um | no mesh, 647 s |

Set 1000 does not fail for want of memory or time. Its 3003 beads take 23,141 mm^3, 11.6 % of the
block, and at that density they percolate: they join into a connected sheet of carved-out volume
that severs a corner of the tissue, and the mesher refuses a domain in two pieces. Carved
terminals are not merely expensive at this size, they stop producing a valid domain.

Without beads, the same block is about 44k elements at `h = 3 mm`, 290k at `h = 1.6 mm` and 1.2M at
`h = 1 mm` - the same for 33 terminals and for 30,003, because nothing about the terminals enters
the mesh.

## Goals

- A tissue mesh whose size is chosen by the element size alone, the same for every tree set,
  including the set of 10000.
- Every terminal of every tree kept, with its position, its vessel radius, its tree's pressure and
  its own flow available to a study.
- The lumen volume still accounted for, as the `porosity` cell field it is already carried in.
- The vessel trees visible next to the tissue mesh, at full detail, including set 10000.

## Non-goals

- The well model itself: how a terminal pressure enters the Darcy equation, and how the flow it
  draws comes back out, is the subject of its own design.
- Three-dimensional support in the PDE solver. `crates/pde/src/discretization.rs:252` refuses any
  mesh that is not of dimension 2, and lifting that is its own project.
- Any change to how the biliary tree is treated: it is closed, and excludes volume only.

## Anti-goals

- A mesh whose element count grows with the number of terminals. That is the failure this design
  exists to remove, and a solution that merely raises the ceiling is not one.
- Carrying the vessel geometry into the tissue mesh "just for the picture". The picture is served
  by a separate file that costs nothing to produce.

## Constraints

- Units are those of `docs/contracts.md`: length um, pressure Pa, concentration mM.
- The liver block is `rectangle.ply`: x and y in [0, 100] mm, z in [0, 20] mm, 200,000 mm^3.
- The trees are the Arrow graphs of `Rectangle_quad_{10,100,1000,10000}/graphs/{A,B,P,T,V}.arrow`.
  A leaf carries `radius_mm` and `flows_L_per_min`; `A` and `P` also carry
  `nodes_pressures_mmHg`, and `V` carries no pressure column at all.
- Terminal counts per tree are 11, 101, 1001 and 10,001; three trees feed the tissue.
- Roots sit outside the block, at [5, -5, 10], [105, 110, 10], [-5, 5, 10] and [110, 105, 10] mm.
- The mesher is serial and the mesh must come out in one piece.

## Approaches

Three ways to give a terminal a pressure in a tissue mesh were considered.

**Pin the nearest vertex.** The terminal's pressure becomes a Dirichlet value on the mesh vertex
closest to it. Trivial to build, but a point Dirichlet in three dimensions is a singular solution
and the flow that enters depends on the element size. At set 10000 it pins a tenth of the
vertices of a 290k mesh, leaving hardly any tissue between the pins. Rejected.

**A soft bead: pin every vertex within a radius.** The bead without the carving - the mesh stays
uniform and the flow is well defined as long as the radius spans several elements. But the radius
must stay well under the terminal spacing or neighbouring beads merge, and at set 10000 that
spacing is 1.87 mm, forcing a radius under about 0.9 mm and an element size under about 0.3 mm:
29M elements, the same wall as the carved bead. Rejected.

**A well.** The terminal is a conductance rather than geometry: it contributes a source
`q_i = WI_i * (p_i - p(x_i))` to the Darcy equation, with `p_i` its tree's pressure and `WI_i` a
well index built from its own vessel radius and the local permeability. One scalar per terminal,
no constraint on the element size, no geometry, and the mesh size is independent of the number of
terminals. The wells are Robin terms, so the pressure field is determined without pinning
anything. Chosen.

The deciding argument is the second half of the simulation that is wanted: the terminal pressures
are later to be updated from how much fluid went into the tissue. That quantity is `q_i`, which
the well model produces as a number per terminal; the other two approaches would require
integrating a flux over a pinned patch to recover it.

This document covers only what the mesh and its files must provide for that model to be built.

## Decisions

**The scene chooses whether a terminal is geometry.** `mesh.terminals` takes `"beads"` (today's
behaviour, the default, so every existing scene keeps working) or `"points"`. With `"points"` no
bead is carved, no terminal face tag is produced, and `mesh.size.bead_um` is refused as
meaningless rather than ignored. The bead path is kept rather than deleted because for a small
tree a real carved surface is a more faithful boundary than a well, and the two now differ only in
one field. (My call; raised here so it can be overruled.)

**A uniform mesh is asked for by making the two sizes equal.** No new field: `wall_um` equal to
`interior_um` already asks for one size everywhere, and with `"points"` and a `radius_cutoff_um`
above the thickest vessel nothing is carved at all, so the mesh is the block. The guard on
`wall_um` relative to the thinnest radius applies to carved walls only, so with everything pruned
it does not bind.

**The lumen stays in the porosity field.** Nothing changes here: every pruned vessel already
contributes to the `porosity` cell field, and with nothing carved that field accounts for the
whole lumen. It is also what a viewer thresholds on to show the trees cut out of the tissue.

**Three files come out of `slidesim mesh`, beside today's `mesh.vtu`, `faces.vtu`, `cells.vtu`,
`mesh.json` and `quality.json`:**

- `vessels.vtp`, the four trees as polylines, with a `radius_um` point array, a `tree` cell array
  and the `pressure_Pa` and `flow_um3_per_s` point arrays where the graph has them. This is what
  ParaView's `Tube` filter renders. It is written from the graphs, so it costs no meshing and is
  the full tree at every set size.
- `terminals.vtu`, the terminals as vertex cells, with `tree`, `radius_um`, `pressure_Pa`,
  `flow_um3_per_s` and `inside_block`.
- `terminals.json` gains `pressure_Pa` and `flow_um3_per_s` per row, read from the graph; the
  existing `disc_area_mm2`, `bead_radius_um` and `bead_area_mm2` are written only in the `"beads"`
  mode.

**Pressures come from the graph where the graph has them.** `A` and `P` carry
`nodes_pressures_mmHg` per node; the value for a terminal is that node's. `V` carries no pressure
column, so a `V` terminal's `pressure_Pa` is absent and a study must supply one. Converted at
1 mmHg = 133.322387415 Pa. Measured leaf pressures: tree `A` 79.80 to 79.88 mmHg (set 10) falling
to 78.84 to 79.41 mmHg (set 1000) against a root of 80.0; tree `P` 9.80 to 9.85 mmHg falling to
9.44 to 9.72 mmHg against a root of 10.0. The spread inside one tree is under 0.1 mmHg, which is
why one pressure per tree is a fair approximation, but the per-terminal value is carried anyway
since the later coupling will make them differ.

**Flows come from `T.arrow`, not from the per-tree graphs.** `T.arrow` lists one row per
terminal unit, holding the terminal of each tree (`coordinates_1` to `coordinates_4`, with
`affiliation_1` to `affiliation_4` naming the tree) and three flows
(`flow_value_L_per_min_1` to `_3`). Which flow belongs to which tree is read from the row rather
than assumed from the column number: the flow whose `species_id` starts with `A_` is the arterial
one, the one starting with `P_` the portal one, and the one whose `flow_id` is `Outflow` the
venous one. The biliary terminal has no flow. Converted to um^3/s at
1 L/min = 1.0e15/60 um^3/s. Measured, and the same for every set: every terminal of a set carries
the same flow, totalling 0.096 L/min arterial, 0.384 L/min portal (the classic 20/80 split) and
0.4848 L/min venous.

## What is left to the builder

- Where in `crates/vessels` the graph's pressure and flow columns are read, and how they reach
  `TerminalRow`. The node-indexed columns of the Arrow tables are padded with nulls to the row
  count, and a leaf is a node whose id is even; the existing reader already finds the terminals, so
  the new columns follow the same path.
- Whether `vessels.vtp` is written by a new writer in `crates/slidesim` or by extending the
  existing VTU writer. VTP is a different XML root; a small writer of its own is likely simpler.
- The exact ParaView recipe for the figures. `Tube` on `vessels.vtp` by `radius_um`, `Glyph` on
  `terminals.vtu` by `tree`, and `Threshold` on `mesh.vtu`'s `porosity` for the cut-out view.
