# Vessels, pressure lines and flow arrows in the 3D view

Status: approved by the user (2026-12-03: "yes, design is good. Implement").

## Intent

The 3D view shows the transported field, but not what moves it. The user wants to see the
vessel trees inside the tissue (filterable by tree), to set the transparency of the tissue and of
the vessels separately, and to see the perfusion that drives the transport: pressure lines and
flow arrows in the tissue. It serves the vessel-tree example (gadoxetate in the block perfused by
the 10-tree set) and every lobule example, since all of them have perfusion.

## Goals

- **Data in `result/2`:**
  - `flow`: the steady perfusion of a run that has one: the pressure per mesh point (Pa) and the
    Darcy velocity per cell (um/s, the cell mean of the conservative velocity), written once (it
    does not change with time). 2D and 3D.
  - `vessels`: the segments of the vessel trees of a vessels scene (start and end point in um,
    radius in um, the tree each belongs to) and the trees' names. Written by `slidesim run` for a
    vessels scene. The whole trees are stored (they reach beyond the block); the viewer clips.
  - Documented in `docs/contracts.md` and the result schema, with contract tests. No backwards
    compatibility: readers need not accept stores without the groups beyond "absent means none".
- **Vessels in the 3D view:** lit tubes along each segment with its radius (tapered where the
  radii of joined segments differ), coloured by tree (arterial red, portal violet, venous blue,
  biliary green: the colours of the walls), shown in every mode (cutaway, iso, volume), cut by the
  clip plane and clipped to the mesh's box by default.
- **Pressure:** a selectable nodal variable "pressure" (Pa) like the concentrations (its own
  colour scale; time-independent, so the time bar does not change it); and **pressure lines**:
  contour lines at evenly spaced levels drawn on the cut face and on the boundary surface, in every
  mode.
- **Flow arrows:** arrows of the in-plane velocity on an even grid on the cut face, their length
  growing with the logarithm of the speed and coloured by speed; sparse 3D arrows on a coarse grid
  in the volume mode. Amended (ruling R20): the reference speed vmax of the length and the colour
  is the 99th percentile of the cell speeds; faster cells get the full length and top colour. The
  colour follows the length's log scale: its place is ln(1 + s/v0) / ln(1 + vmax/v0), v0 =
  vmax/100. A pinned point's probe shows the pressure and the velocity vector there.
- **Controls:** opacity sliders "Tissue" (today's opacity), "Vessels" and "Arrows"; a checkbox
  per tree (A, P, V, B, whichever the store has) with its swatch; "Pressure lines" and "Flow
  arrows" beside Edges and the wall checkboxes. All in the URL so a link opens the same picture.
- **Examples:** the vessel page shows the trees and the flow by default; the GED store is made
  again on hu-gpu with the new groups and published as a new data release, its pin updated; the
  docs' 3D lobule example (made in CI) gets them by itself.

## Non-goals

- Flow inside the vessels (the run computes no flow in the vessels, only in the tissue).
- Streamline animation, moving particles.
- Pressure or velocity over time (perfusion is steady in every study).

## Anti-goals

- Turning becomes slow: the 16 ms gate on the seven lobules holds with tubes, lines and arrows on.
- Arrows or lines that misreport: an arrow points along the in-plane velocity at its foot, its
  length is a stated function of the speed shown in the legend; a pressure line lies at its stated
  level.
- A page that freezes: arrows and contours are recomputed only when the clip, the field or the
  levels change, off the main thread or on the GPU.

## Constraints

- The viewer's own WebGPU renderer, WGSL, no new rendering library.
- Units um, s, mM, Pa. The same review flow as the 3D view (plan, task reviews, final review).
- Real-slide data never leaves the machine (the vessel trees are synthetic; fine).

## Approaches

The trees could be read from the mesher's `vessels.vtp` beside the store, or written into the
store. Chosen: into the store, so a store is self-contained (the docs and the live demo load one
store). Arrows could be drawn as screen-space sprites or as 3D glyphs; chosen: 3D glyphs (a shaft
and a head as instanced geometry), so they turn with the view and are depth-tested. Pressure lines
could be marching triangles on the CPU per cut or a GPU pass; the builder's call within the
budget.

## Left to the builder

The tube tessellation, the arrow grid spacing (a stated number of arrows across the cut), the
number of pressure levels (about 10 at a round step (1, 2, 2.5 or 5 x 10^k) over the pressure's range), the log scale's
constants, the exact control layout at 1280 and 390 px.
