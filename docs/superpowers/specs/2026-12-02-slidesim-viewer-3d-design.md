# A 3D view in the viewer: cutaway, iso-surfaces and volume

Status: draft for approval (2026-12-02).

## Intent

The viewer shows a 3D result only as a slice: a plane through the tetrahedra, drawn flat. The
user wants a real 3D view: the lobule as a solid that one turns with the mouse or a finger, with
the field visible inside it, not only on one plane. It serves everyone who opens a 3D result:
the docs site's 3D example, the live demo's slabs in the browser, and local results. The user
wants the 3D results online and readable fast, so the view ships mode by mode.

The 3D design (`2026-11-29-slidesim-lobule-3d-design.md`) listed "volume rendering, 3D surface
views and arbitrary slice planes in the viewer" as non-goals of its three parts, for a later
milestone. This design is that milestone, minus arbitrary planes (below).

## Goals

- A **3D** view of a 3D result in every panel, beside the existing slice (the **2D slice** view
  stays as it is). A switch in the slice bar chooses the view; a 2D result never shows it.
- An orbit camera: drag turns the geometry about the centre of its bounds, the wheel or a pinch
  zooms, right drag or two fingers pan, a double click (double tap) resets the view to the
  default (a view from above and the side that shows the top face, one side face and depth,
  fitted to the bounds). Touch works on phones.
- Three modes, chosen in a menu of the 3D view:
  1. **Cutaway** (default): the boundary surface of the mesh coloured by the field, cut by a
     clip plane. The plane is axis-aligned (x, y or z) and moved with the existing slice
     controls (its axis buttons, slider and number field); a flip button chooses which side is
     removed. The cut face shows the field inside exactly as the 2D slice does (P1 values
     interpolated on the plane, cell values flat per tetrahedron). The clip can be turned off
     (the whole surface).
  2. **Iso-surfaces**: surfaces of constant value of the panel's variable, 1 to 3 levels, by
     default at 25, 50 and 75 % of the colour range, each set by a number field; each surface is
     coloured by its level in the panel's colormap. The boundary surface is drawn see-through
     (its opacity set by the existing opacity slider) so the iso-surfaces show inside. The clip
     plane applies to the iso-surfaces as well.
  3. **Volume**: the field as a see-through cloud through the whole volume, coloured by the
     panel's colormap; each sample's opacity grows with its position in the colour range
     (values at the low end transparent), scaled by the opacity slider. The clip plane applies.
- Several panels share one camera: turning, zooming or panning one turns them all, as the
  slice is shared today. Mode, clip and iso levels are per view (all panels), iso levels in
  each variable's own units.
- Time works as now: play, the time slider and `?time=`; the picture follows the time, and a
  growing run (times arriving) updates the 3D view as it updates the slice.
- Pins: a click on the visible surface (boundary, cut face or iso-surface) pins that point, as a
  click on the slice does today; the pin is drawn as a marker in 3D; the time course is the
  value at that 3D point (the existing 3D point location).
- Lines: the wall checkboxes (central wall, portal wall, field cut) tint the tagged boundary
  faces in their legend colour (blended over the field, so the field still reads) and draw
  their outline on the cut face; Edges draws the tetrahedra's edges on the surfaces with the
  same size-dependent fade as the slice.
- Shading: the boundary surface and iso-surfaces are lit by a light at the camera (Lambert plus
  ambient) so the shape reads; the cut face is not shaded, so its colours match the legend
  exactly.
- The URL keeps the view (`view=3d`, `mode=cutaway|iso|volume`, the camera, the clip plane and
  side, the iso levels), so a link opens the same picture; the docs' 3D example links one.
- Large meshes: turning the view stays smooth on the largest example (the seven lobules,
  451,779 tetrahedra; and the part C design's 2e6-tetrahedra case on a desktop GPU).

## Non-goals

- Arbitrary (oblique) clip planes, several clip planes, a clip box. Axis-aligned with a flip
  covers the lobules; an oblique plane is a later feature.
- Streamlines, glyphs of the velocity, particle tracing.
- Stereo, VR, movie export, screenshots beyond what the browser does.
- 3D pictures from `scripts/render_vtu.py` (it keeps slices; ParaView opens the VTU files for
  3D work).
- A second renderer library (vtk.js, three.js).

## Anti-goals

- Colours that misreport values: the legend must stay true on the cut face and on the iso
  surfaces (lighting never on the cut face; iso colours are their levels).
- A slower or changed 2D view or 2D slice: the existing render and shell e2e specs pass
  unchanged, and the 2D pixels do not move.
- A 3D view that freezes the page on a large mesh: work that scales with the tetrahedra runs on
  the GPU or in steps, never one long block on the main thread.

## Constraints

- The viewer's own WebGPU renderer (`viewer/src/gpu`), as part C chose after its benchmark
  against vtk.js. WGSL shaders, no new rendering library; any new npm dependency pinned exactly
  and at least two weeks old.
- The data is `result/2` as written today: `mesh/vertices`, `mesh/cells` (tetrahedra),
  `mesh/facets/<name>` (tagged faces), nodal or cell values per time, `extents` per time. No
  change to the result format.
- Units um, s, mM; the camera works in um of the scene.
- Tests in the existing harness: CPU references beside the GPU code (as `sliceTets` is to
  `GpuSlicer`), Playwright e2e on SwiftShader (one worker), timing gates in the local `perf`
  project only.
- The user's standing rules: no backwards compatibility, pixel perfection, flakiness fixed at
  the root, our libraries at their latest release.

## Approaches

1. **Extend the own WebGPU renderer (chosen).** The boundary surface is the faces that belong
   to one tetrahedron only, found once per mesh; clipping is a discard in the fragment shader
   plus the existing GPU slicer's cut, placed in 3D; iso-surfaces are marching tetrahedra in a
   compute pass shaped like the slicer (per-tetrahedron case table, compacted output); the
   volume is resampled from the tetrahedra into a 3D texture by a compute pass and drawn by ray
   marching. Reuses the device, colormaps, edges, tags, picking and the slicer; one renderer,
   one look. Costs the most code of the three, all of it in a codebase that already does the
   hard part (cutting tetrahedra on the GPU).
2. **vtk.js for the 3D view.** It has orbit cameras, clip planes and iso-surfaces built in, but
   its volume rendering needs image data (the same resampling), its WebGPU backend is
   incomplete, part C's benchmark already preferred the own renderer for large meshes, and a
   second renderer means two looks, two colormap paths and two pickers.
3. **three.js for the 3D view.** A mature scene graph and orbit controls, but WebGL beside the
   WebGPU slice, the same duplication as vtk.js, and no unstructured volume rendering either.

The volume mode itself had two ways: resampling to a regular 3D texture then ray marching
(chosen: fast to draw, simple, the cloud's resolution bounded by the texture, which suits a
qualitative view), or exact ray casting through the tetrahedra (exact, but a per-ray walk
through cells that is slower and much more code). The resampling resolution is the builder's
choice within the memory and time budgets below.

## How it is built (decided)

- The view switch, the orbit camera and the cutaway are one deliverable and ship first (a PR of
  their own, then the docs page and the live demo get the 3D view). Iso-surfaces ship second,
  volume third, each its own PR, each usable on its own.
- The boundary surface is computed once per mesh (CPU or GPU, the builder's call within the
  time budget) and kept on the GPU with its tags.
- Depth testing and a depth buffer per panel; the cut face and the clipped surface meet without
  cracks (the cut face comes from the same plane the surface is clipped by).
- Picking reads the 3D point under the pointer from the GPU (a depth or position read-back of
  one pixel), so a pin lands on what the user sees.
- The camera is an orbit (turntable) camera: yaw about the vertical axis of the scene, pitch
  limited to just short of the poles so the lobule never flips; perspective projection.

## Budgets and gates

- Turning: a frame in under 16 ms on the seven-lobule example (451,779 tetrahedra) on the
  machine's GPU, local `perf` gate.
- Cutaway: moving the clip plane redraws within 100 ms at 10^6 tetrahedra (the slice's gate).
- Iso-surfaces: a level change or a new time within 200 ms at 10^6 tetrahedra.
- Volume: a new time within 500 ms at 10^6 tetrahedra; GPU memory for the volume at most 256
  MiB.
- Correctness, SwiftShader e2e: the boundary surface of a box mesh is its 6 faces (area exact);
  the cut face equals the 2D slice's values at the same plane; marching tetrahedra on a linear
  field gives the exact plane (area and position); the volume texture of a linear field matches
  the field at its samples; a pin by click lands within one pixel's reach of the surface point.
- Pixels: screenshots at 1280 and 390 px, light and dark, of each mode on the viewer example and
  on the live slab, looked at before each PR.

## Settled after the builder check (calls of the designer, open to the user's correction)

- **Cell values.** Iso-surfaces and the volume need a continuous field. A cell-valued variable
  (one value per tetrahedron) is averaged to the vertices, weighted by the volume of the
  tetrahedra around each vertex, for these two modes only; the panel's legend says "averaged to
  the vertices". The cutaway keeps cell values flat per tetrahedron.
- **Walls.** The tagged faces come from `mesh/facets/<name>`, not from the boundary search, so a
  tagged face inside the mesh (if a mesh has one) is drawn too. The lobules' walls are the faces
  of the cut-out vessels and the field's border, which are boundary faces.
- **One mesh.** The panels of a viewer are variables of one result on one mesh; the camera, its
  bounds and the clip plane are shared, in um of the scene.
- **Iso levels.** Per variable (each panel its own levels, in its own units). When the mode opens
  or the panel's variable changes, the levels are set to 25, 50 and 75 % of the current colour
  range; once the user edits a level it stays at that value in units while the range or the time
  changes. A level outside the field's values at a time draws nothing.
- **The clip is the slice.** The clip plane is the slice bar's state: the same axis and position
  in both views, so switching between the 2D slice and the 3D view keeps the plane. The 3D view
  adds the flip and the clip on/off to that state.
- **Up.** z (the lobule's height) is up; the turntable yaws about z. The default view and the fit
  use the bounds' real aspect, so a thin slab fills the panel; the volume's voxel grid follows
  the bounds' aspect (not cubic).
- **No WebGPU.** The viewer already needs WebGPU and says so when it is missing; the 3D view adds
  no fallback.
- **Binding gates.** All timing gates run in the local `perf` project on this machine's GPU:
  turning under 16 ms per frame on the seven-lobule example (451,779 tetrahedra); clip 100 ms,
  iso 200 ms and volume 500 ms on a generated box mesh of 10^6 tetrahedra (as the slice's gate
  does). The 2e6 case is measured and reported, not gated.
- **Opacity.** The slider keeps its meaning, the opacity of the coloured mesh: in 2D and on the
  slice as now, on the boundary surface in the cutaway and iso modes, and the scale of the
  cloud's opacity in the volume mode.

## Left to the builder

- Where the boundary surface and the volume resampling run (CPU in a worker or GPU compute), the
  volume texture's resolution and the ray-march step, within the budgets.
- The exact default camera angles, the light's strength, the iso-surface and boundary blending
  order (order-independent transparency is not required; sorted or depth-peeled are both fine
  if the picture is right).
- The URL parameter encoding of the camera.
- The layout of the new controls within the existing slice bar and tool bar, at 1280 and 390 px.
