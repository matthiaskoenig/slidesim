# slidesim: viewer feedback (defaults, several variables, looping)

Status: design, approved by the user 2026-11-30 (with looping on by default). A small change to viewer v1 (`viewer/`), from the user's feedback on
the demo app. The 3D view the same feedback asks for belongs to part C of the 3D lobules
(`2026-11-29-slidesim-lobule-3d-design.md`) and is not part of this change.

## The user's feedback

"Visualization should also work for 3D (use for instance trame with VTK for the simulation; edges
activated by default; Range Auto, all, times by default. Allow to select multiple variables; i.e.
duplicated synchronized view, the view panel is switched with additional selections; allow
looping of simulation results."

## Goals

1. **Defaults.** The mesh edges are on when a result or a live run opens. The range mode starts at
   "auto over all written times" (the mode exists today; only the default changes).
2. **Several variables.** The layer control selects one or more variables (fields and cell values).
   Each selected variable gets its own view panel with its own colormap, range and legend. The
   panels are synchronized: one camera (pan and zoom in any panel moves all), one time (the time
   bar drives all), one probe (hovering a point shows each panel's value at that point; a pinned
   point is pinned in all, and the time course shows one line per variable), one slide layer and
   the same toggles (edges, tag outlines). The layout switches with the number of selections: one
   panel fills the view; two sit side by side (stacked below 700 px wide); three and four form a
   2 x 2 grid; more go into a grid of `ceil(sqrt(n))` columns.
3. **Looping.** A loop toggle in the time bar: playback that reaches the last written time starts
   again at the first. On by default (the user's answer, 2026-11-30); switching it off stops
   playback at the last time. In a live run it loops over the times computed so far.
4. **Shareable state.** The selected variables are in the URL (`?vars=a,b`), like `?result=` and
   `?slide=`, so a view with several panels can be linked.

## Non-goals

3D views (part C), different times or cameras per panel, comparing two runs side by side.

## Anti-goals

Panels that drift apart (a camera, time or probe of one panel that the others do not follow), a
layout jump while frames stream in, a second GPU device per panel when one can serve all, and a
look that differs between light and dark mode.

## Design (my calls, for the builder to refine)

- One WebGPU device shared by all panels, a canvas and pass set per panel; the camera, time and
  probe live in one shared state the panels read. Fetches per panel follow the existing rule (one
  chunk per field and time, only what is shown).
- The layer control becomes a multi-select (chips or a checkbox list) with the first variable
  selected by default; removing the last one is not possible.
- The time course plots one line per variable and pinned point, each in its panel's colour scale
  label, with the variable names in the legend.
- Looping applies to the existing playback timer; the toggle's state is per session.

## Tests

- Unit: the layout rule (1, 2, 3, 4, 5, 9 panels; narrow widths), the URL state round trip, the
  loop wrap of the playback step.
- End to end (Playwright on SwiftShader, as today): the defaults (edges on, range mode all times) on
  the remote and the live page (loop on); two variables: two panels, a pan in one moves the other (pixel or
  camera-state check), a scrub changes both, the probe readout shows both values; looping wraps from
  the last to the first time; 390 px wide without horizontal scroll; no console errors.
- Pixel review by eye at 1280 and 390 px, light and dark, recorded in the report.
