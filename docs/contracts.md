# Contracts

voxstrata reads three versioned contracts and writes four more. Each has one Rust definition
(serde, crate `contracts`) and a JSON Schema generated from it. It reads `scene/1`, `polygons/1`
and `study/1` (`schemas/scene-1.schema.json`, `schemas/polygons-1.schema.json` and
`schemas/study-1.schema.json`), and writes `result/4` (`schemas/result-4.schema.json`) and
`summary.json` (`schemas/summary.schema.json`) of a run of the finite elements, and `result/5`
(`schemas/result-5.schema.json`, its images' descriptions `schemas/image-info.schema.json`) and
`voxel-summary/2` (`schemas/voxel-summary-2.schema.json`) of a run of the voxel engine (a scene of
`mesh.format` `voxels`). slideviz writes `scene/1` and `polygons/1` against a copy of the schema,
which its tests validate the files against. Unknown keys are errors in all of them.

Units throughout: length um, time s, concentration mM, pressure Pa, permeability um^2,
viscosity Pa*s, velocity um/s; porosity is dimensionless. What is integrated over the mesh takes
the unit of its measure, um^2 in a 2D scene and um^3 in a 3D one: amounts of substance mM*um^2 or
mM*um^3, flows um^2/s or um^3/s, the rates of the mass balances mM*um^2/s or mM*um^3/s (see
[summary.json](#summaryjson)). The voxel engine integrates over voxels, um^3, in 2D as well: a 2D
lobule on it is a layer one voxel thick, `voxel_um`, its amounts mM*um^3 and its flows um^3/s
those of that layer, `voxel_um` times the finite elements' per um of thickness.

## scene/1

The geometry, written by slideviz next to the mesh: the mesh with its tags, and the maps over
the tissue.

```json
{
  "version": "scene/1",
  "dimension": 2,
  "units": {"length": "um"},
  "mesh": {"format": "gmsh", "path": "../../meshes/lobule_toy.msh"},
  "maps": [
    {
      "id": "zonation",
      "path": "zonation.zarr",
      "units": "1",
      "um_per_px": 4.0,
      "origin_um": [-8.0, -8.0]
    }
  ]
}
```

| Key | Meaning |
| --- | --- |
| `version` | exactly `scene/1` |
| `dimension` | 2 or 3; the solvers take triangles in 2D and tetrahedra in 3D. A scene of dimension 3 takes a `gmsh`, `lobules`, `vessels` or `voxels` mesh (not `polygons`) and no `maps`; `voxels` is 3D only |
| `units.length` | `um`, the only unit of the mesh coordinates |
| `mesh` | where the mesh comes from, by `format`: `gmsh`, `polygons`, `lobules` or `vessels`, or the voxel grid of the voxel engine, `voxels`; see below |
| `maps` | raster maps over the tissue (optional), see below |
| `slide` | optional `{name, um_per_px}`: the slide whose um frame the scene uses, see below |

### Slide frame

A scene made from a slide names it in `slide`: `name` (non-empty, the name in the slide store, e.g.
`mouse_apap_281mg_m1_he`) and `um_per_px` (> 0, finite), the pixel size of level 0 of the slide.
The um frame of such a scene is the pixel frame of level 0 times `um_per_px`, x along the columns
and y along the rows, with the centre of level-0 pixel (row i, col j) at `(j, i) * um_per_px`
(pixel edges at half-integers, as slideviz `mesh/polygons.py` writes the polygons). So a viewer
places level 0 of the slide image with its pixel (0, 0) centred at the um origin and scales it by
`um_per_px`. A coarser level k (pixels 2^k times as large) is not placed by its factor alone: its
pixel j along an axis covers the level-0 pixels `j 2^k` to `j 2^k + 2^k - 1`, so its centre is at
`(j 2^k + (2^k - 1) / 2) * um_per_px`, and its pixel (0, 0) is centred `(2^k - 1) / 2` level-0
pixels from the um origin. This is not the `origin_um` of a map, which is the centre of the map's
own pixel (0, 0). A scene without `slide` has no slide frame, and neither has its result. The
voxstrata run copies `slide` verbatim into the `result/4` attributes.

The three slide fields of `testdata/studies/slide_fields/` (`000mg_m1`, `281mg_m1`, `500mg_m1`)
carry their slide: `mouse_apap_<dose>_m1_he` with `um_per_px` 0.2210677572676025, the
`PhysicalSizeX` and `PhysicalSizeY` (equal) of the level-0 image in `OME/METADATA.ome.xml` of each
slide's Zarr store in the slide data (`$SLIDEVIZ_DATA`, see the README of that folder). It
matches the maps, which are on the working grid of `zonation_layers.py` at about level 3 of the
pyramid: their pixel is 8 times that of level 0 (1.7685421 um) to 2.4e-5 relative for `281mg_m1`
(1.7685842 um), 1.7e-4 for `000mg_m1` (1.7688478 um) and 1.4e-4 for `500mg_m1` (1.7687866 um).

### Registered slides

A stain of its own section is a serial section in its own frame, so its pixels do not lie on the
frame of the slide a scene was made from. slideviz can resample such a pyramid onto that frame
(the rigid matrix of its sidecar and then its non-rigid field), and the result is a slide image
whose pixels are the other slide's. A writer of one records what it did in the root attribute
`voxstrata` of the Zarr store, beside `ome`:

| Field | Meaning |
| --- | --- |
| `registered_to` | the `slide.name` of the frame its pixels now lie on; required, non-empty |
| `nonrigid_median_um` | the median of the non-rigid residual, um; optional |
| `nonrigid_p95_um` | its 95th percentile, um; optional |

A writer which could not measure a residual leaves the field out. It never writes a non-finite
one: JSON has no `NaN` or `Infinity`, and a `json.dump` of them (Python writes them bare by
default, so pass `allow_nan=False`) makes the whole root unreadable and the slide is then refused
altogether, not just its residual. A negative residual is not a distance either; a reader drops
both rather than showing them.

Everything else under `voxstrata` is the writer's own (the method, the level it resampled from, a
note) and is not read. A pyramid with `registered_to` is on the named slide's frame, so
`um_per_px` of its level 0 is that slide's and the alignment rules above hold unchanged: a
resampling which does not keep level 0 of the reference is not a registered pyramid of this
contract. A viewer may then draw it under a result of that frame, under its own name, and says
what it is and how far the warp moved the pixels, so that a figure never passes one stain off as
another.

### Mesh sources

`mesh.format` selects the source. The tags of the mesh (area and edge tags) are what a study
refers to; voxstrata has no built-in tag names.

**`gmsh`**: `{"format": "gmsh", "path": "mesh.msh"}`. `path` is the `.msh` file, relative to the
scene file; its physical groups are the area tags (`surviving`, `necrotic`, `tissue`) and the edge
tags (`portal_wall`, `central_wall`, `vessel_wall`, `section_edge`, `field_cut`, ...).

**`polygons`**: `{"format": "polygons", "path": "tissue.geojson", "size": {...}}`. `path` is a
`polygons/1` file (below), relative to the scene file, which voxstrata meshes with the size field
`size` ([Meshing](methods/meshing.md)); the area and edge tags of the file are the tags of the
mesh:

| Key | Meaning |
| --- | --- |
| `min_um` | element size near the walls, > 0 and <= `max_um` |
| `max_um` | element size far from the walls |
| `dist_min_um` | distance up to which the size is `min_um`, >= 0 and < `dist_max_um` |
| `dist_max_um` | distance from which the size is `max_um`, linear in between |
| `walls` | edge tags the distance is measured from (default none: `max_um` everywhere) |

**`lobules`**: parametric hexagonal liver lobules, generated and meshed by voxstrata, with a
central vein and a portal vein at every corner ([Meshing](methods/meshing.md#ideal-lobules)). All
lengths in um.

| Key | Meaning |
| --- | --- |
| `lobule_radius_um` | circumradius of the hexagonal lobule, > 0 (default 300) |
| `rings` | rings of neighbouring lobules around the central one, at most 4 (default 0: one lobule; 4: 61 lobules) |
| `jitter` | largest displacement of a vein as a fraction of `lobule_radius_um`, `0 <= jitter <= 0.25` (default 0) |
| `seed` | seed of the displacements (default 0) |
| `centre` | the central vein: `radius_um` (> 0, default 30) and `tag`, the edge tag of its wall |
| `corner` | the portal veins at the corners: `radius_um` (> 0, default 25) and `tag` |
| `outer_tag` | edge tag of the outer boundary |
| `area_tag` | area tag of the tissue |
| `size` | `wall_um` (default 5) and `interior_um` (default 20), `0 < wall_um <= interior_um` |
| `zonation` | `map`, the id of the generated zonation map (0 periportal to 1 pericentral) |
| `axial` | scenes of dimension 3 only: `height_um` (> 0, default 600), the height of the filled volume, and `spacing_um` (> 0, default 300), the spacing of the control heights at which every vein is displaced by its own seeded jitter, the vessel axes being smooth curves through these points ([Meshing](methods/meshing.md#ideal-lobules)): the heights are `z_k = k H / m`, `k = 0..m`, with `m = max(1, round(height_um / spacing_um))` intervals, so they are `height_um / m` apart (not exactly `spacing_um`), a `spacing_um` above `height_um` gives one interval (the heights 0 and `height_um`), and more than 1000 intervals are refused by the generator, as are vessels whose axes bend with a radius of curvature below their radius plus `2 wall_um` (control heights not far apart compared with the jitter make the axes wander so tightly that the tubes fold); refused in 2D |

The tags (`outer_tag`, `area_tag`, `centre.tag`, `corner.tag`) and `zonation.map` have no
defaults; the four tags must differ and `zonation.map` must not be the id of an entry of `maps`.
The veins must not touch even in the worst displacement: `centre.radius_um + corner.radius_um`
and `2 corner.radius_um` are both below `(1 - 2 jitter) lobule_radius_um / 2`. The size field of
the mesh is `wall_um` up to `2 wall_um` from the vein walls (the centre and corner tags), linear
to `interior_um` at `10 interior_um`. Studies refer to the zonation map like to an entry of
`maps`. It is computed, not read: the relative position `d_p / (d_p + d_c)` between the walls
(`d_p` the distance to the nearest corner wall, `d_c` to the nearest centre wall; in 3D the
distances in 3D to the vessel tubes), exact at the vertices of each mesh level and linear in its
elements (the P1 field of these values); its gradient is the elementwise gradient of that field.

```json
"mesh": {
  "format": "lobules",
  "lobule_radius_um": 300.0,
  "rings": 0,
  "centre": {"radius_um": 30.0, "tag": "central_wall"},
  "corner": {"radius_um": 25.0, "tag": "portal_wall"},
  "outer_tag": "field_cut",
  "area_tag": "tissue",
  "size": {"wall_um": 5.0, "interior_um": 20.0},
  "zonation": {"map": "zonation"}
}
```

The `polygons` source is 2D (`dimension` 2); the `lobules` source is meshed by process 0 of a run,
in 2D or, with `dimension` 3, as a filled tetrahedral volume of height `axial.height_um` with
wandering vessels (no extruded slice; [Lobules in 3D](methods/meshing.md#lobules-in-3d)). The
zonation of a 3D scene is generated like the 2D one, from the 3D distances, and a scene of
dimension 3 has no `maps`. In 3D the tags `centre.tag` and `corner.tag` are face tags of the
vessel walls, `outer_tag` the face tag of the lateral border and of the planes `z = 0` and
`z = height_um`, and `area_tag` the volume tag of the tissue. An input the mesher cannot mesh is
an error naming the polygons file and the place in um; for 3D lobules the vessels and the point
(vessels closer than `2 wall_um`, a vessel closer than `2 wall_um` to the lateral border, an axis
bending too tightly), and in 3D a `wall_um` above 0.8 times the smaller of the two radii.

**`vessels`**: the vascular trees of a liver, meshed by voxstrata as a block of tissue with the
vessel lumina cut out of it. The source is a directory of Arrow graph files written by the tree
generator, one per tree (`A` arterial, `P` portal, `V` hepatic vein, `B` biliary) and `T.arrow`
with the terminals. Each segment is a capsule around its axis, of the radius the file states or of
the radius its volume and its length give, and the union of the capsules is the lumen: the balls
at the ends are what joins two segments at a node. The biliary tree is closed and only takes up
room. Scenes of dimension 3 only.

| Key | Meaning |
| --- | --- |
| `path` | the directory holding `graphs/`, relative to the scene file |
| `bounds_um` | the block the tissue fills, `[[x0, y0, z0], [x1, y1, z1]]` in um, each `x0 < x1`. It is given rather than read from the trees, because it is the modelling decision of how far the tissue reaches past them |
| `radius_cutoff_um` | prunes each tree: a segment is meshed as lumen when its radius is at or above this **and** the tree's root still reaches it through segments which are, and is left as tissue otherwise. The terminals do not move with it: every terminal the table lists keeps its place and its bead whatever the cutoff does to the branch it sits on, and the volume of the dropped lumina is carried by the `porosity` cell field instead. Raising it coarsens the trees and, with them, the mesh. 0 keeps everything |
| `terminals` | `beads`, the default, carves each terminal as a sphere whose surface carries the terminal tag; `points` carves nothing for it, so the terminal is a row of `terminals.json` alone and the mesh holds no face of it. `points` with `size.bead_um` is refused, since no bead is carved to give a radius to |
| `size` | `wall_um`, the element size at the thinnest wall, and `interior_um`, the size far from every vessel; the size in between follows the radius of the nearest vessel and the distance to it. Equal sizes ask for one size everywhere. `bead_um` is the radius of the sphere each terminal is meshed as, at least the terminal's own vessel radius, and it is what sets the element size floor of the whole mesh in place of the thinnest vessel in the file; left out it is `wall_um / 0.8`, the thinnest vessel that wall size can mesh |
| `clip` | false (the default) refuses bounds that leave a terminal outside, naming how many; true cuts those terminals away instead |

```json
"mesh": {
  "format": "vessels",
  "path": "Rectangle_quad_10",
  "bounds_um": [[-5000, -5000, 0], [110000, 110000, 25000]],
  "radius_cutoff_um": 0,
  "terminals": "beads",
  "size": {"wall_um": 200.0, "interior_um": 5000.0, "bead_um": 250.0}
}
```

The volume tag of the tissue is `tissue`. The face tags are `A_terminal`, `P_terminal` and
`V_terminal`, the bead each terminal of that tree is meshed as, which is where a study puts its
pressures and its inflow concentrations; `vessel_wall`, the lateral surface of the `A`, `P` and
`V` lumina; `bile_wall`, that of the biliary tree; and `block`, the six sides of the block. A
`wall_um` above 0.8 times the radius of the thinnest wall or bead in the mesh is refused, as is an
`interior_um` more than 64 times the smallest size the field asks for: the first leaves faces the
mesher cannot tag, the second a background grid it cannot adapt down from.

**`voxels`**: the vascular trees of a liver over a regular grid of cubic voxels, which the voxel
engine runs (`voxstrata run` sends a study of such a scene to it; the finite elements and
`voxstrata mesh` refuse it). The source is a vessel set as for `vessels`. Each voxel is tissue
(sinusoidal blood and hepatocytes) less the share of it the vessels' lumen fills; the trees
become graphs of vessel pieces, the part of a segment inside one voxel. Scenes of dimension 3
only ([The voxel simulator](methods/voxel/index.md)).

| Key | Meaning |
| --- | --- |
| `path` | the directory holding `graphs/`, relative to the scene file |
| `bounds_um` | the box of the grid, `[[x0, y0, z0], [x1, y1, z1]]` in um, each bound finite and `x0 < x1`; each extent a whole number of voxels (to a relative 1e-9), never rounded to fit, and the voxel count within what an index counts |
| `voxel_um` | the edge of a voxel in um, finite and > 0 |
| `terminals` | how the terminals meet the tissue: `beads`, each terminal a ball of voxels held at its tree's terminal pressure (and inflow concentration) as the finite elements' beads, the trees not simulated; or `trees`, the trees simulated, their roots at their root pressures and each terminal exchanging with the tissue of a ball of voxels around it through a well |
| `bead_um` | `beads` only (refused with `trees`): the radius of a bead in um, > 0; a terminal's bead is the larger of it and the terminal's vessel radius, and every voxel whose centre lies in it is held. Absent: the vessel radius. A bead that holds no voxel centre is an error naming the terminal |
| `terminal_ball_um` | `trees` only, and required there (refused with `beads`): the radius in um of the ball of voxels a terminal exchanges with, > 0, at least `voxel_um` and at least twice the lumen radius of each terminal's vessel (an error naming the terminal) |
| `carve_lumen` | whether the vessels' lumen is taken out of the tissue of the voxels it fills: default true with `trees`, which carry the blood of their lumen themselves; must be false with `beads` (the default there), which do not simulate the trees |

```json
"mesh": {
  "format": "voxels",
  "path": "../vessels/Rectangle_quad_10",
  "bounds_um": [[0, 0, 0], [100000, 100000, 20000]],
  "voxel_um": 400.0,
  "terminals": "trees",
  "terminal_ball_um": 4000.0
}
```

The tags of a `voxels` scene are those of its terminal mode: with `beads` `A_terminal`,
`P_terminal` and `V_terminal`, the beads of the terminals of each tree; with `trees` `A_root`,
`P_root` and `V_root`, the roots of the trees. The arterial and portal tags are the inflow tags.
Every terminal of the A, P and V trees must lie in the closed box (an error naming it when the
vessel set is read); the biliary tree is left out (no lumen, no terminals). With `trees` a root
outside the box holds its pressure at the true root point, and the vessels between it and the box
are vessel pieces without a voxel, in the trees' flow and transport but in no voxel; a tree may
branch outside the box and enter it any number of times
([Geometry](methods/voxel/geometry.md#vessels-outside-the-box)).

A **map** is a 2D Zarr v3 array (rows along y, columns along x, float32 or float64), sampled
bilinearly by voxstrata at the quadrature points of every mesh level that needs it. Each process
reads only the chunks over its part of the mesh.

| Key | Meaning |
| --- | --- |
| `id` | the name a study uses: an ASCII letter, then ASCII letters, digits and `_` |
| `path` | the Zarr v3 array, relative to the scene file |
| `units` | units of the values, free text (`1` for dimensionless) |
| `um_per_px` | pixel size in um, the same on both axes |
| `origin_um` | `[x, y]` in um of the centre of pixel (row 0, column 0) |
| `no_value` | optional: pixels with this value (and NaN, always) carry no data |

A quadrature point outside the raster, or next to a pixel without data, is an error naming the
map, never a silent default. The slideviz scenes of the liver carry `zonation` (0 periportal to 1
pericentral), and from milestone 3 on `cyp2e1` (the relative CYP2E1 readout) and `necrosis` (the
measured necrosis calls).

## polygons/1

Tagged polygons for the `polygons` mesh source: a GeoJSON FeatureCollection with the foreign
members `version` and `meta` (free JSON, ignored). Coordinates are `[x, y]` in the um of the scene.

```json
{
  "type": "FeatureCollection",
  "version": "polygons/1",
  "meta": {"source": "slideviz"},
  "features": [
    {"type": "Feature",
     "properties": {"kind": "area", "tag": "tissue"},
     "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]}},
    {"type": "Feature",
     "properties": {"kind": "edge", "tag": "central_wall"},
     "geometry": {"type": "LineString", "coordinates": [[10, 10], [20, 10], [20, 20], [10, 10]]}}
  ]
}
```

| Property | Meaning |
| --- | --- |
| `kind` | `area` (geometry `Polygon` or `MultiPolygon`) or `edge` (`LineString` or `MultiLineString`) |
| `tag` | the tag name; a tag is either an area tag or an edge tag |
| `value` | integer tag value > 0 (default 1) |

The first ring of a polygon is its outer boundary, the others are holes. `Polygons::load` checks
the kinds, the geometry types, the values and that no tag is both an area and an edge tag; the
geometry is checked by the mesher, whose errors name the file and the place in um: rings or
chains which cross, areas which overlap, a boundary segment without an edge tag (a gap between
areas: borders shared by areas must match exactly), an edge tag off the boundaries of the areas.

## study/1

What to simulate on a scene: the fields, the perfusion, the cell models, the time and the
solvers.

| Key | Meaning |
| --- | --- |
| `version` | exactly `study/1` |
| `scene` | the `scene/1` file, relative to the study file |
| `fields` | the diffusing fields, at least one, with unique ids |
| `perfusion` | optional: the Darcy flow; required for fields with `advection` |
| `bile` | optional, the voxel engine alone (the finite elements refuse it): the bile phase of the tissue, see [The bile phase](#the-bile-phase); required for a field of `phase` `bile` |
| `cells` | optional: a cell model on the elements, coupled to the fields |
| `time` | `end` (s), `dt` (s, the first step if adaptive), `adaptive` (default false), `outputs` (s, required: at least one time, strictly increasing, the first >= 0 and the last equal to `end`; output index 0 is the state at the first time, the initial state when it is 0) |
| `mesh` | `refinements`: the number of uniform refinements of the scene's mesh (default 0) |
| `result` | optional: `raster` `{um_per_px, origin_um, levels}` also writes the fields as the raster pyramid of [`result/4`](#result4): `um_per_px` > 0 and finite, `origin_um` (finite, default the lower corner of the mesh's bounding box), `levels` >= 1; 2D only (an error with a 3D scene) |
| `voxel` | optional, a scene of `mesh.format` `voxels` only (the finite elements refuse it): the options of the voxel engine, see [The voxel engine](#the-voxel-engine) |
| `solver` | `linear_rtol`: the relative tolerance of the linear solves of the transport, in (0, 1), default 1e-10 (the residual of each solve reduced by it; with fixed steps the time integration has no error estimate to derive it from, so the study sets it; `-ksp_rtol` in `petsc_options` overrides it); `petsc_options`: a PETSc options string of the field's solvers, written **without** the field's prefix, which the solver adds, for example `-ksp_type cg -pc_type jacobi` or `-ts_bdf_order 1`. An option here which no solver of any field reads ends the run at the first output after the start time, where the fields have taken their first steps, and is named, so a name which carries the prefix already, a misspelt name, a name of another field and an option of a solver these options did not build cannot pass unnoticed. The one string is given to every field, and an option any field reads has reached the study. The options after `--` on the command line do carry the prefix, and override these |

### Coefficients

A coefficient is a number, or a table over a map: piecewise linear in the map value, held
constant beyond the first and the last point.

```json
{"map": "zonation", "points": [[0, 500], [1, 900]]}
```

The `points` are `[value, output]` pairs, at least two, the values strictly increasing. A table
naming a map which the scene does not have is an error before any solve, listing the maps.

### Fields

| Key | Meaning |
| --- | --- |
| `id` | an ASCII letter, then ASCII letters, digits and `_`; also the prefix of the PETSc options of the field, `<id>_` |
| `diffusion` | diffusion coefficient (um^2/s, > 0), a coefficient |
| `decay` | first-order decay rate (1/s, >= 0), a coefficient, default 0 |
| `source` | source (mM/s), a coefficient, default 0 |
| `porosity` | the fraction of the volume the field lives in (> 0), a coefficient, default 1; a field of the bile phase leaves it out (it lives in `bile.fraction` of the tissue) |
| `phase` | the phase of the tissue the field lives in: `blood` (default) or `bile` (the voxel engine alone, with the study's `bile`; the finite elements refuse it) |
| `advection` | carried by the Darcy velocity of `perfusion` (default false) |
| `initial` | uniform initial concentration (mM), default 0 |
| `boundaries` | conditions by tag: `{"tag": ..., "dirichlet": <mM>}` or `{"tag": ..., "flux": <mM*um/s>}` (inward); tags not listed have zero diffusive flux |

With advection, a tag with net inflow needs a `dirichlet` condition for the field (an error
before the first step otherwise), and outflow tags without a condition are free outflow.

### Perfusion

```json
"perfusion": {
  "viscosity": 0.0024,
  "k_along": 0.0156,
  "k_across": 0.0175,
  "direction": {"map": "zonation", "g0": 0.00043},
  "boundaries": [
    {"tag": "portal_wall", "pressure": 390.0},
    {"tag": "central_wall", "pressure": 0.0}
  ]
}
```

| Key | Meaning |
| --- | --- |
| `viscosity` | dynamic viscosity (Pa*s, > 0) |
| `k_along`, `k_across` | permeability along and across the direction (um^2, > 0), coefficients. `k_along` goes with `direction`: both or neither, and one without the other is refused |
| `direction` | the gradient of the map `map` gives the direction; below the gradient magnitude `g0` (1/um) the permeability fades to isotropic. Optional: left out, the permeability is isotropic `k_across` everywhere and `k_along` is not read, which is what a scene with no maps has to use |
| `boundaries` | fixed pressures (Pa) by tag, at least one, unique tags; every other boundary has no flow |
| `terminal_conductance_total_um3_per_s_pa` | the voxel engine's trees mode: per tree `A`, `P` or `V`, the total conductance (um^3/(s Pa), > 0) of the vessels below its terminals that the tree does not resolve (arterioles and portal venules before the sinusoids, central and sublobular veins after them). Each of the tree's `T` terminals takes `G_terminal = total / T`, in series with its well, `1 / (1 / G_well + 1 / G_terminal)`, split over the well's voxels by the same weights, so the same totals hold for vessel sets of any density; a total of a tree the vessel set has no terminal of is refused, naming the tree. A tree left out has none. Optional; refused by a mesh and by the beads mode, which have no wells |

The shipped trees studies of set 10 (`vessels_10_ged_trees.study.json` and its cell study
`vessels_10_ged_trees_cells.study.json` of `testdata/studies/voxels`) are calibrated to the
liver's blood flow ([Calibration](methods/voxel/perfusion.md#calibration),
`scripts/calibration/perfusion.py`): about 1 mL/min per mL of tissue, a quarter of it arterial,
the tissue at about 6 mmHg between the portal root's 10 and the venous root's 4.05 mmHg, every
terminal flowing with its tree, and the same within a few percent on the vessel sets of 10, 100
and 1000 terminals per tree (and on the set of 10000, not fitted). Their `k_across` is 2000
um^2, and `terminal_conductance_total_um3_per_s_pa` is `{"A": 77710000.0, "P": 4467000000.0,
"V": 12750000000.0}`, the same for every set: the vessels below the terminals that the tree does
not resolve (the arterioles, the portal venules, the central and sublobular veins), of which each
of set 10's 11 terminals per tree takes an eleventh. The root pressures stay those of the
vessel set (A 80 mmHg, P 10 mmHg) and `V_root` 540.4 Pa. Before the calibration the studies gave
the arterial terminals alone `5.45e7` each (the design flow of the arterial tree over the drop to
the 7 mmHg of the finite element study) and `k_across` 107.4 um^2: set 10 then took 2.1
mL/min/mL, 80 % of it arterial, and one portal terminal drained the tissue. The beads studies keep `k_across` 107.4 um^2 and their
terminal pressures, which already give the liver's flows.

### The voxel engine

A study of a `voxels` scene, or a study with a `voxel` section, runs on the voxel engine, on one
process without PETSc ([Usage](usage.md), `contracts::runs_on_voxels`); a study of a `lobules`
scene runs there with a `voxel` section ([Lobules on the voxel
engine](#lobules-on-the-voxel-engine)). Before it reads the vessel set or touches the outputs of
an earlier run, the study is checked against its scene (`contracts::check_voxels`); of a `voxels`
scene:

- `voxel.voxel_um` is refused: a voxels scene sets its voxel edge in `mesh.voxel_um`.
- `perfusion` is required. Its `boundaries` name only the tags of the scene's terminal mode
  (`A_terminal`, `P_terminal`, `V_terminal` with beads; `A_root`, `P_root`, `V_root` with trees).
  With beads all three pressures are required, the beads having no other source of one; with
  trees only `V_root`, the inflow roots defaulting to the pressures of the root nodes the vessel
  set states (a root of neither is an error naming the tree and the tag).
- The tissue is isotropic and uniform: `k_across` a number (no table), no `k_along` and no
  `direction`; `k_across` and `viscosity` finite and > 0.
- `terminal_conductance_total_um3_per_s_pa` only with trees, which have wells; with trees
  `mesh.terminal_ball_um` at least `mesh.voxel_um`.
- A field's `boundaries` are `dirichlet` concentrations on the inflow tags (`A_terminal`,
  `P_terminal`, or `A_root`, `P_root`), as are the tags of `voxel.inflow`: the draining tree and
  the venous tag take none, and a `flux` is refused. A field of the bile phase takes no boundary
  and no `voxel.inflow` table: the bile has no inflow, its one boundary is the outflow at
  `B_root`.
- `bile`, the bile phase, with `mesh.terminals` `trees` alone, which simulate the biliary tree it
  drains through; its numbers as [The bile phase](#the-bile-phase) states them, and every field
  of the blood phase leaves the hepatocytes a share: `porosity + bile.fraction` below 1.
- No field is named `start`, `end`, `radius`, `tree` or `flow`, the arrays of the store's vessel
  pieces beside which `vessels/<field>` holds a field's lumen concentrations
  ([result/5](#result5)).
- No field is named `mri` or `ct`, the result's arrays of the signals (a field id holds no `.`, so
  the `cells.*` arrays clash with none).
- Without `voxel.curve_dt`, the default curve step (1 s, with cells `cells.split_step`) gives at
  most a million curve times over `time.end` (a `curve_dt` the study gives is checked as it
  loads).
- `time.dt` is the step of the transport: the implicit sweep, then one backward Euler step of each
  field's diffusion, which both take any finite step above 0 (no diffusion bound). The step sets
  each field's diffusion number `kappa = dt max D / S` (a cell's blood volume `S` and the
  diffusive conductances `D` of its faces; in a full tissue voxel of size `h` it is `6 d dt / h^2`
  for the diffusion coefficient `d`, `4 d dt / h^2` on a grid one voxel thick, and up to twice
  that where partial tissue voxels meet): Jacobi preconditions the conjugate gradient up to a
  `kappa` of 1, a V-cycle of the tissue multigrid above it, which takes more memory on a CUDA
  device (the early memory check counts it). The summary reports each field's `kappa`,
  preconditioner and iterations ([voxel-summary/2](#voxel-summary2)). The shipped voxel studies
  step with 0.25 s, the step the accuracy gates chose (time error within 3 % of a run at a 16th
  of it). `time.adaptive` takes no part.

The options of the engine, `voxel`, all optional:

| Key | Meaning |
| --- | --- |
| `voxel_um` | the edge in um of the voxels of a `lobules` scene's grid, finite and > 0: required with a lobules scene, refused with a voxels scene, which sets it in `mesh.voxel_um` |
| `precision` | the precision of the states and kernels on a GPU, `single` (default) or `double`; the CPU, the reference, always computes in double, and the sums of amounts and balances are double on both |
| `inflow` | the inflow concentration of a field at an inflow tag over time, `[{"tag", "field", "points"}]`: at most one table per tag and field, the field one of the study's, `points` `[time s, concentration mM]` pairs, at least one, the times finite, >= 0 and strictly increasing, the concentrations finite and >= 0; piecewise linear between the points, constant before the first and after the last. Without a table the field's constant `dirichlet` boundary on the tag gives it |
| `images` | the images of the result written at each output time and the level each is written from, `[{"images", "times", "level"}]`: `images` a list of at least one of the run's images (a field id, `mri` where `mri` is given, `ct` where `ct` is, `cells.<state>` with `cells`, the state one the cells store; absent, every image), `times` at least one output time, each one of `time.outputs`, strictly increasing (absent, every output time), `level` the finest level written (default 0, at most the coarsest level of the grid). Image `i` at output time `t` is written from the least `level` of the entries that hold both to the coarsest level; no entry holds them, it is not written at `t` (NaN, its ranges `null`). `mri` and `ct` from at most `mri.level`. Empty (default): every image at every output time from level 0 |
| `curve_dt` | the step in s of the time courses of the totals (amounts, inflow, outflow), finite and > 0, default 1 and with `cells` their `split_step`, giving at most a million curve times over `time.end` (the end among them; the error names the least step); with `cells` a whole multiple of `cells.split_step` (to 1e-9 relative), else curve times would cut the split steps and the cells run more often; the transport stops at each, the step before it shortened to it |
| `regions` | boxes of the grid whose time courses a run reports besides the whole grid's (`all`, implicit): `[{"id", "min_um", "max_um"}]`; a voxel belongs to a region where its centre lies in `[min_um, max_um)` on every axis. The `id` is non-empty, not `all`, holds neither `/` nor `.` and is given once; `min_um < max_um` on every axis, finite, and the box holds a voxel centre of the grid. At most 1000 regions (`REGIONS_LIMIT`): on a CUDA device the box of each region and of `all` is a constant of the observation's program, 24 bytes each, within the 64 KiB of constant memory a program has beside the fields' and the agents' constants (about 100 bytes per field) |
| `mri` | the MRI protocol of a spoiled gradient echo signal: `level` (the level of the result pyramid, default 0, at most the coarsest level of the grid; set 10 at 1000 um has levels 0 and 1 only), `field_t` (the field strength in T, one of 1.41, 1.5, 3, 4.7 and 7; required where an agent leaves out the r1 of its phase), `tr_s` (0.1), `te_s` (0.005), `t1_s` (0.55) and `t2s_s` (0.045) of the tissue without agent and `m0` (1), each finite and > 0, `flip_deg` in (0, 180) (80), and `agents`, `[{"field", "cell_species", "r1", "r2s"}]`. An agent's `field` is one of the study's, given to one agent of the protocol at most (two would add their terms); `cell_species` is the species of the cell model whose amount in the cells is the concentration there, required for each field of the blood phase `cells.species` couples, refused for every other field (a field of the bile phase included) and without `cells`; `r1` and `r2s` give each compartment of the field's phase in 1/(mM s): `blood`, `lumen` (of A, P and V) and `cells` for a field of the blood phase, `bile` and `lumen` (of B) for a field of the bile phase, each key of the other phase refused. Defaults, gadoxetate's for every agent (a study of another agent gives its own `r1.blood` and `r1.bile`): `r1.cells` 14.6 (the model's `r1_ged`), `r1.blood` gadoxetate's r1 in rat blood and `r1.bile` its r1 in rat bile, each at 37 C at `field_t`, from Ziemian et al. 2021 (NMR Biomed 34:e4401, doi:10.1002/nbm.4401, Table 2; blood: 7.5 at 1.41 T, 8.1 at 1.5 T, 6.4 at 3 T, 6.4 at 4.7 T, 6.2 at 7 T; bile: 5.6 at 1.41, 1.5 and 3 T, not measured at 4.7 T, where a field of the bile phase gives its own `r1.bile`, 4.3 at 7 T), `r1.lumen` the blood's or the bile's, and every `r2s` 0 (the model fixes T2*) |
| `ct` | the CT protocol: `hu0` (the attenuation in HU of the tissue without agent) and `agents`, `[{"field", "cell_species", "k"}]` with `k` the HU per mM in the blood, the lumen and the cells, all required and finite; `field` and `cell_species` as for `mri`, the field of the blood phase (`k` holds no share in bile, so an agent of a field of the bile phase is refused) |

The engine solves the steady perfusion, transports every field of the study through it together from
time 0 to `time.end`, with the study's `cells` couples the cell model in every tissue voxel to the
fields of its species, and writes both ([result/5](#result5), [voxel-summary/2](#voxel-summary2)): of
the study it runs the scene, the perfusion, the fields, the cells, `time.end` and `time.outputs`
(the store's output times), `time.dt` (the transport's step) and every `voxel` option. The transport
is first-order upwind backward Euler solved exactly by one sweep over the wavefronts of the flows'
upwind graph, then one backward Euler step of the diffusion solved by the conjugate gradient
([Transport](methods/voxel/transport.md#in-a-run)): both take any step. It stops at every output
and curve time: whole
steps of `time.dt`, then the rest in one step, or in two equal steps where it is one to two steps.
`time.adaptive` takes no part. With cells, each interval between two stops is cut into split steps
at the multiples of `cells.split_step` from time 0, the stop ending the last however short (an
output time inside a split step ends it there; the curve step, a whole multiple of the split step,
ends none early): each split step advances the field of the cells half of it, steps the cells of
every tissue voxel over the whole of it with the voxel's blood ([Cells](methods/voxel/cells.md)),
and advances that field the other half (Strang splitting), each half in whole steps and the rest as
above; every other field advances from stop to stop, as without cells, so the cells change none of
its numbers. A cell model that fails in a voxel stops the run with an error naming the voxel `[i, j,
k]`, the split step and the reason (its step below 1e-10 of the split step, or 10 000 step
attempts), and the run leaves no store or summary behind; where several voxels fail in the same
split step, the CPU names the first of them in the grid's order and a CUDA device the first in its
sweep's order of slots. The cells run where the transport runs: on a CUDA device a thread per tissue
voxel in the run's precision, on the CPU in double. A field is carried by the blood alone: its
coefficients are constants (no table over a map), with a diffusion coefficient > 0, a `porosity`
(the blood's share of the tissue) in (0, 1], no `decay` and no `source` (a cell's uptake belongs to
the cell models), an `initial` concentration >= 0 and `dirichlet` boundaries alone; a study of
another is refused before the vessel set is read. A field of the bile phase lives in the bile alone,
`bile.fraction` of the tissue, with no `porosity` of its own and no boundary. A `cells` section is
checked with the study: the voxel engine couples any number of species per phase, each field and
each species in one `species` link, at least one to a field of the blood phase; the fields of the
blood phase it links share one `porosity` (the cells' blood compartment is one share of the tissue),
below 1 (the cells hold the rest of the tissue, `1 - porosity`, with bile `1 - porosity -
bile.fraction`); the species of a link to a field of the bile phase lives in `cells.volumes.bile`
(required with such a link, refused without the study's `bile`), no `areas` (a
voxel grid has no area tags, every tissue voxel holds a cell), `parameters` which are numbers on a
`voxels` scene (no table over a map, no `replace`; on a `lobules` scene tables over its zonation),
a `split_step` of `2 k time.dt` for an integer k >= 1 (the cells
run between two halves of whole transport steps), a curve step (`voxel.curve_dt`, by default the
split step) of a whole multiple of the split step; `rtol` and `atol` are above 0. Where the cells
run in single precision, on a CUDA device with `voxel.precision` single, `rtol` is at least 1e-4,
which they can hold: the run checks it once it knows its device, so a study at the default `rtol` of
1e-6 runs on the CPU, which computes in double, and is refused on a CUDA device in single. Each
linked species of the model sits in the compartment of its field's phase, `cells.volumes.blood` or
`cells.volumes.bile`, which the run checks as it loads the model; each conservation law of the model
is closed by one of its links, its first of the blood phase, else its first
([Cells](methods/voxel/cells.md#coupling-strang-splitting)), on the CPU and on a CUDA device alike.
The voxel engine integrates the cells by Rodas3 and writes their totals (their amounts per species
and each closing field's amount in them, the `totals` of [result/5](#result5)) and its species
states per voxel at every output time (the images `cells.<state>`); the model's other outputs do not
come. So `cells.solver` where it is `engine` and a non-empty `cells.outputs` are not run, as are
`result.raster` and the finite elements' `solver` and `mesh` options: a run lists those its study
names in one line on stderr.

### Lobules on the voxel engine

A study of a `lobules` scene runs on the voxel engine with a `voxel` section, whose `voxel_um`
gives the edge of the grid the lobules are voxelized on. `contracts::check_voxels` checks it with
the rules of every voxel study (the fields, the cells, the curve step, as above) and these of the
lobules (`contracts::check_voxel_lobules`):

- `voxel.voxel_um` is required.
- `perfusion` is required, with the pressures of the portal walls (`corner.tag`) and of the
  central walls (`centre.tag`) and of no other tag, the portal pressure above the central one:
  the blood enters a lobule at its portal veins and leaves at its central vein.
- The tissue is isotropic and uniform: `k_across` a number, no `k_along`, no `direction` and no
  `terminal_conductance_total_um3_per_s_pa` (no vessel trees).
- A field's boundaries are `dirichlet` concentrations on `corner.tag` alone, as are the tables of
  `voxel.inflow`: a concentration elsewhere is refused with `field '<id>': boundary '<tag>': the
  voxel engine takes a concentration where the blood enters a lobule, at '<corner.tag>'`. Every
  field has one of them: the engine holds a field at the portal walls at the concentration given
  there, at 0 without one, a sink where the finite elements have a wall without diffusive flux,
  refused with `field '<id>': no dirichlet on '<corner.tag>': ...`.
- No `bile`: the voxel engine's bile drains through a biliary tree, which lobules lack.
- `cells.parameters` are numbers or tables over the lobules' zonation map (`zonation.map`), as is
  a `replace` (its `map` and its `value`): the engine takes each at the zonation of the voxel's
  centre, `replace.value` where that zonation is above `replace.above` (the element mean of the
  finite elements is the voxel's own value). A table over any other map is refused, and so is a
  model whose start reads a parameter of a table (every voxel starts from one start;
  [cells](methods/voxel/cells.md)).
- `voxel.regions`, `voxel.images` and `voxel.mri.level` need the grid: the run checks them once it
  has voxelized the lobules (`contracts::check_observation_grid`).

**One study, two engines.** A lobule study of the finite elements is not copied by hand into a
voxel study: `contracts::lobule_voxel_study(study, scene, voxel_um)` maps it, the one source of
the voxel study of a lobule. It refuses, naming the key and the reason, what has no voxel
counterpart: `time.adaptive` (the voxel engine steps with `time.dt`), `cells.areas`, a `flux`
boundary, a `decay` or a `source`, a coefficient table on a field, a concentration on the central
walls, a study with a `voxel` section already, and whatever else `check_voxels` refuses of the
mapped study. It drops what only the finite elements read (`mesh`, `solver`, `result`,
`cells.outputs`, and `cells.solver` takes its default), makes the tissue isotropic and sets
`voxel.voxel_um` and `voxel.precision`: `double` where `cells.rtol` is below 1e-4, which the cells
in single cannot hold, else `single`; without cells it sets `voxel.curve_dt` to `time.dt`, a
curve time a step as the finite elements' courses have, not the engine's default of a second
(each curve time a stop of the transport). `contracts::isotropic_study` makes the same tissue
isotropic for the finite elements (`k_along` and `direction` removed, `k_across` kept), so that
the two engines run side by side on the same tissue; run alone, the finite elements keep the
anisotropic study. `voxstrata run STUDY --engine voxel --voxel-um UM` runs a lobule study of the
finite elements so, mapped at `UM`, its differences printed first ([Usage](usage.md)); the run
keeps the study's file as its input and records the mapped study as the one it resolved.

Every difference in setup between the finite elements' run and the voxel engine's is listed with
the mapping, never silent: each with its key, what each engine runs and why, in this order and each
where it applies:

| Key | The finite elements | The voxel engine |
| --- | --- | --- |
| `perfusion` | anisotropic, `k_along` along the gradient of `direction.map`, `k_across` across it (the demo's 0.0156 and 0.0175 um^2, 11 % apart) | isotropic, `k_across` in every direction: a tensor on a voxel grid needs a wider stencil, whose face flows no longer follow one pressure order, which the upwind sweep relies on |
| `mesh` | triangles (tetrahedra in 3D) of `size.wall_um` at the vein walls to `size.interior_um` inside, `mesh.refinements` uniform refinements | a uniform grid of `voxel_um`, one voxel thick in 2D, each voxel with its tissue fraction |
| `cells.solver` | `batched` (RODAS4 per cell in one kernel) or `engine` (sbmlsim-core per cell) | Rodas3 per tissue voxel |
| `cells.outputs` | the model's outputs per cell | none: the cells' species states and totals |
| `solver` | `linear_rtol` (and the PETSc options), in double | its own (`contracts::PERFUSION_RTOL`, `DIFFUSION_RTOL_DOUBLE`, `DIFFUSION_RTOL_SINGLE`): the perfusion to a relative residual of 1e-10, each step's diffusion to 1e-12 in double and 1e-6 in single; on a GPU in the mapped `voxel.precision` (the CPU computes in double) |
| `result.raster` | a raster pyramid of the mesh's values | none: the voxel store holds the grid and its coarser levels |

### The bile phase

`bile` makes a share of every voxel's tissue the bile of the canaliculi: the hepatocytes secrete
bile fluid into it, which flows by Darcy's law to the biliary tree B and leaves the liver at B's
root, `B_root`. A voxel's tissue `theta V` splits into blood `phi theta V` (a blood field's
`porosity` `phi`), bile `beta theta V` and hepatocytes `(1 - phi - beta) theta V`. The voxel
engine alone runs it, with `mesh.terminals` `trees`; the finite elements refuse `bile`, a field
of the bile phase and `cells.volumes.bile`.

```json
"bile": {"fraction": 0.005, "secretion_per_s": 4.8e-6, "k": 0.0609, "root_pressure_pa": 400}
```

| Key | Meaning |
| --- | --- |
| `fraction` | the bile's share of the tissue, `beta`, in (0, 1), default 0.005: about the canalicular volume of 0.4 % of the parenchyma in rat liver stereology (Blouin, Bolender and Weibel 1977), rounded up for the smallest ductules the tree does not resolve. Every field of the blood phase leaves the hepatocytes a share: `porosity + fraction` below 1 |
| `secretion_per_s` | the hepatocytes' secretion of bile fluid per volume of tissue in 1/s, `s`, finite and > 0, default 4.8e-6: about 0.3 uL/min per mL (0.43 mL/min of bile, of which 0.27 canalicular, in fasting patients, over a liver of about 1.5 kg); the secreted water leaves the blood where it is secreted |
| `viscosity` | the bile's viscosity in Pa s, finite and > 0, default 0.001 |
| `k` | the permeability of the bile phase in um^2, finite and > 0, default 0.0609: calibrated so the highest bile pressure in set 10 is the canalicular secretory pressure (2 kPa) at the default secretion and root pressure, one value for every set ([The bile's permeability](methods/voxel/perfusion.md#the-biles-permeability)) |
| `root_pressure_pa` | the pressure at `B_root` in Pa, finite, default 400 (3.0 mmHg, the common bile duct's in healthy volunteers by endoscopic manometry, Carr-Locke and Gregg 1981) |
| `terminal_ball_um` | the radius in um of the ball of voxels a terminal of B drains, at least `mesh.voxel_um`; default the scene's `mesh.terminal_ball_um` |
| `terminal_conductance_total_um3_per_s_pa` | the total conductance in um^3/(s Pa) of the ductules below B's terminals that the tree does not resolve, finite and > 0, by the rule of the blood's `perfusion.terminal_conductance_total_um3_per_s_pa`: the engine gives each of B's `T` terminals `total / T`, in series with its well, and refuses a total on a vessel set without a terminal of B; default none, the wells alone |

A field of `phase` `bile` (`{"id": "ged_bile", "diffusion": 300, "advection": true, "phase":
"bile"}`) lives in the bile: its share of the tissue is `fraction`, so it gives no `porosity`, and
it takes no `boundaries` and no `voxel.inflow` table, the bile having no inflow. With cells, its
species is linked as a blood field's is (`cells.species`, any number of links per phase) and lives in
the model's bile compartment, `cells.volumes.bile`. In `voxel.mri` its agent gives `r1` and `r2s` of
the `bile` and the `lumen` (of B), `r1.bile` by default gadoxetate's r1 in rat bile at `field_t`
(5.6 at 1.41, 1.5 and 3 T, 4.3 at 7 T; Ziemian et al. 2021, NMR Biomed 34:e4401,
doi:10.1002/nbm.4401, Table 2), and given by the study at 4.7 T, where it is not measured;
`cell_species` and the blood phase's `blood` and `cells` are refused, as `bile` is on the agent of a
field of the blood phase. `voxel.ct` takes agents of the blood phase alone.

### Cells

```json
"cells": {
  "model": "../../models/spt_liver_cell.xml",
  "solver": "batched",
  "time_unit_s": 60.0,
  "species": [
    {"species": "S_ext", "field": "S"},
    {"species": "P_ext", "field": "P"}
  ],
  "volumes": {"blood": "Vext", "cells": "Vli"},
  "parameters": [
    {"id": "pattern", "value": 7,
     "replace": {"map": "necrosis", "above": 0.5, "value": 6}},
    {"id": "protein_ext",
     "value": {"map": "cyp2e1", "points": [[0, 0], [0.7405, 1]]}},
    {"id": "position", "value": {"map": "zonation", "points": [[0, 0], [1, 1]]}}
  ],
  "split_step": 60.0,
  "outputs": ["protein"]
}
```

| Key | Meaning |
| --- | --- |
| `model` | the SBML file, relative to the study file |
| `solver` | `batched` (default) or `engine` |
| `time_unit_s` | seconds per time unit of the model (> 0) |
| `areas` | the area tags of the mesh which hold cells (default all) |
| `species` | the model species exchanged with fields: `{"species": <model id>, "field": <field id>}`; the voxel engine takes any number of links per phase, at least one to a field of the blood phase, each field and each species in one link, the field's phase deciding the compartment the species lives in; the fields of the blood phase it links share one porosity |
| `volumes` | the compartments of the model: the finite elements set per element `blood` to the porosity, `cells` to one minus the porosity (only their ratio matters to the species of these two; a species of another compartment, such as the bile, keeps the model's default size of its compartment); `bile` (optional, the voxel engine alone, with the study's `bile`), the model's bile compartment, to `bile.fraction`, required where a species is linked to a field of the bile phase. The voxel engine gives the model its compartments in units of the voxel's volume `h^3` (blood `phi t`, cells `(1 - phi - beta) t`, bile `beta t` of the tissue fraction `t`, another compartment its default litres over the voxel's `h^3 1e-15` L), which give the concentrations of the compartments in litres because it refuses a model whose rates are not homogeneous of degree 1 in its compartments' sizes and amounts |
| `parameters` | model parameters set per element: `id` and `value` (a coefficient, averaged over the element's tissue); `replace` sets `value` of the replacement where the element mean of `map` is above `above` |
| `split_step` | the split step of the coupling (s, > 0, at least `time.dt`) |
| `rtol`, `atol` | tolerances of the cell solver, each above 0 (default 1e-6 and 1e-9); the finite elements take `atol` for the amounts per element, the voxel engine as a concentration in mM: its integrator's absolute tolerance is `atol` times the lesser of the shares of the blood and the hepatocytes, `min(phi, 1 - phi - beta)`, the same in every voxel, so the error control does not depend on the voxel's size: a phase of the share `s` in a voxel of the tissue fraction `t` is held to the concentration `atol min(phi, 1 - phi - beta) / (s t)`, at most `atol / t` in the blood and the hepatocytes, and `atol min(..) / (beta t)` in the bile, whose share the minimum leaves out (3e-8 mM at the defaults) |
| `outputs` | extra targets of assignment rules written per cell to `cells_<index>.vtu` |

The linked fields and the maps named by `parameters` must exist (checked with the study); the
`outputs` are checked against the compiled model at the start of the run.

## result/4

What a viewer reads from a run: the Zarr v3 store `result.zarr` (zstd compression) of a 2D or a
3D mesh. Its root attributes are the `ResultMeta` JSON (schema `schemas/result-4.schema.json`,
checked by `ResultMeta::check`). Units: length um, time s, concentration mM, pressure Pa,
velocity um/s. `dim` below is the
`dimension` of the attributes: 2 (triangles) or 3 (tetrahedra). A store of `result/1` (2D only,
written before 3D results) is refused by every reader: rerun the study. A store written before the
rename to voxstrata is refused too, with the message of `contracts::PRE_VOXSTRATA_REFUSED`.

| Array | dtype | shape | chunks | Meaning |
| --- | --- | --- | --- | --- |
| `time` | f64 | `[T]` | all | output times in s |
| `mesh/vertices` | f64 | `[V, dim]` | all | vertex coordinates in um |
| `mesh/cells` | u32 | `[N, dim + 1]` | all | vertex indices of each triangle or tetrahedron |
| `mesh/element` | u64 | `[N]` | all | coarse element id of each finest cell |
| `mesh/tags/<name>` | u32 | `[k]` | all | a tag of the cells (`dim == dimension`): their indices |
| `mesh/facets/<name>` | u32 | `[k, dim]` | all | a tag of the facets (`dim == dimension - 1`; edges in 2D, triangles in 3D): the vertex indices of each |
| `fields/<id>` | f64 | `[T, V]` | `[1, V]` | P1 nodal values on the finest mesh |
| `cells/element` | u64 | `[C]` | all | coarse element ids that hold cells |
| `cells/<value>` | f64 | `[T, C]` | `[1, C]` | per-element cell value |
| `extents/fields/<id>` | f64 | `[T, 2]` | `[T, 2]` | the smallest and the largest finite value of `fields/<id>` per output time |
| `extents/cells/<value>` | f64 | `[T, 2]` | `[T, 2]` | the same of `cells/<value>` |
| `raster/<field>/<level>` | f32 | `[T, rows, cols]` | `[1, 256, 256]` | optional, 2D only; NaN outside the mesh; level k+1 is the mean of the valid pixels of 2 x 2 of level k |
| `flow/pressure` | f64 | `[V]` | all | optional: a study with `perfusion`; the steady pressure in Pa at each vertex |
| `flow/velocity` | f64 | `[N, dim]` | all | optional, with `flow/pressure`; the mean of the conservative Darcy velocity over each cell in um/s |
| `vessels/start` | f64 | `[n, 3]` | all | optional: a scene of the format `vessels`; the first node of each segment of the vessel trees in um |
| `vessels/end` | f64 | `[n, 3]` | all | with `vessels/start`; the second node of each segment in um |
| `vessels/radius` | f64 | `[n]` | all | with `vessels/start`; the radius of each segment in um |
| `vessels/tree` | u8 | `[n]` | all | with `vessels/start`; the tree of each segment, an index into the attribute `trees` of the group `vessels` |
| `properties/<name>` | f64 | `[N]` or `[V]` | all | a fixed property per cell or per vertex; each name of the attribute `names` of the group `properties` |
| `totals/<name>` | f64 | `[T]` | all | a total of the run per output time (the numbers of `summary.json`); each name of the attribute `names` of the group `totals` |
| `run` (a group) | | | | no arrays: its attributes are the information of the run |

Element ids are partition independent: `Mesh::element_ids` numbers the coarse cells of the
undistributed mesh, the id of a finest cell is `(coarse << (dim * level)) | child bits`. The
canonical mesh holds the finest cells sorted by that fine id, the vertices numbered by first
appearance in that order, and `mesh/element` the coarse id of each cell. A run on any number of
processes writes the same arrays.

Each cell starts at its vertex with the smallest coordinates (by x, then y, then z). A triangle
runs counterclockwise; the other three vertices of a tetrahedron follow by their coordinates, the
last two swapped where that makes its volume `(b - a) x (c - a) . (d - a)` negative, so every
tetrahedron `[a, b, c, d]` has a positive volume. A tag of the cells holds their indices
ascending; a tag of the facets holds each facet as its vertex indices ascending (pairs
`[min, max]` in 2D, triples in 3D), the facets ascending. A tag of a lower dimension (points; in 3D
also edges) is not written: no array and no entry of `tags`. `cells/element` is ascending; a
study without cells has an empty `cells/element` (shape `[0]`) and no `cells/<value>`. The
extent of an output time is the smallest and the largest finite value of the row, `[NaN, NaN]`
for a row without one: a viewer scales its colours over all times from the extents without
reading the rows; the extents of an array are one chunk of all `T` rows, which `voxstrata run`
replaces whole at each output time (by a rename, before it raises `written`), so a viewer reads
the range of all times of a layer in one request. The rows of `fields/<id>`, `cells/<value>` and
their extents hold the fill value NaN until their output time is written:
`voxstrata run` writes each output time as it reaches it (the chunks first, then `written`, whose
root attributes replace the old ones by a rename), so a viewer may read a store while the run goes
on. That order holds against a crash of the process: a store left by a run which ended early is
complete below `written`. It is not made durable against a power loss (no `fsync`): after one,
the file system may hold a `written` newer than the chunks it counts.

The groups `flow`, `vessels` and `properties` hold what does not change with time; `voxstrata run`
writes each once, with the mesh, before the first output time, and leaves `flow` and `vessels` out
when the run has none of it: a group which is absent means none (no flow, no vessel trees). The root
attributes name every optional group the store has (`flow`, `vessels`, `properties`, `totals`,
`run`: `true`; absent or `false` without it), so a reader asks for no `zarr.json` which is not
there.

`flow` is the steady Darcy perfusion of a study with `perfusion` (see [Perfusion](#perfusion)), in
2D and 3D, in the order of the canonical mesh. `flow/pressure` is the P1 pressure at the
vertices, the Dirichlet values of the pressure tags included: the values of `pressure.vtu`.
`flow/velocity` is, per cell, the mean of the conservative velocity the transport is carried by
(the lowest-order Raviart-Thomas field of the equilibrated facet fluxes), which is its value at
the centroid of the cell; not the nodal projection of `velocity.vtu`. Both are gathered as the
fields are, so a run on any number of processes writes them within the tolerance of the pressure
solve (1e-10 relative to the largest value). Each array has the attribute `units` (`Pa` and
`um/s`).

`vessels` holds the vessel trees of a scene of the format `vessels` (see
[Mesh sources](#mesh-sources)), the segments of `vessels.vtp` of `voxstrata mesh` in the same
order: every segment of every tree, also the parts beyond the block and the segments the radius
cutoff left in the tissue (the mesh does not carve them), so a viewer clips them to the mesh.
`vessels/start` and `vessels/end` are its two nodes, `vessels/radius` its radius (a cylinder;
the radii of joined segments may differ), each with the attribute `units` `um`. The group
`vessels` has the attribute `trees`, the letters of the trees which have segments in the order
of their first segment (`["A", "P", "V", "B"]`: arterial, portal, hepatic venous, biliary);
the values of `vessels/tree` index that list. Process 0 meshes the scene and writes the trees,
so they are the same on any number of processes.

`properties` holds the fixed properties of the run per cell (`[N]`) or per vertex (`[V]`) of the
canonical mesh: the values the solvers used, but `mesh.volume` (the measure of the cell) and
`mesh.porosity` (the mesher's lumen fraction, which the solvers do not use). Every store has it.
Its attribute `names` lists them in order (a reader over HTTP cannot list a group); each array
has the attributes `units`, `description` and `location` (`cell` or `point`). The names:

| Name | Location | Units | When |
| --- | --- | --- | --- |
| `mesh.volume` | cell | um^2 (2D), um^3 (3D) | always: the area or volume of the cell |
| `mesh.porosity` | cell | 1 | a `vessels` scene: the fraction of the coarse element outside the vessel lumina the radius cutoff left in the tissue (the `porosity` of `cells.vtu` of `voxstrata mesh`); the solvers do not use it |
| `<map id>` | point | the map's | each map of the scene the study uses, and the zonation map of a `lobules` scene (0 at the portal, 1 at the central walls) whether used or not; NaN where a raster map has no value |
| `<field>.<coefficient>` | cell | of the coefficient | each `diffusion` (um^2/s), `decay` (1/s), `source` (mM/s) or `porosity` (1) of a field which is a table over a map: its mean over the cell, from its values at the quadrature points; a constant is in the study |
| `perfusion.permeability_along`, `perfusion.permeability_across` | cell | um^2 | a study with `perfusion`: the principal permeabilities of `K`, along the direction of the direction map (`k_across + w (k_along - k_across)`) and across it (`k_across`), their means over the cell |

A map id has no `.`, so a map never shadows another property. The parameters of the cells per
element are the cell values `cells/<name>`, not repeated here.

`totals` holds the time courses of the run, one value per output time aligned with `time`: the
numbers `summary.json` reports, per output time. Every store has it. Its attribute `names` lists
them; each array has the attributes `units` and `description`. A row holds NaN for an output time
not reached and for a balance over no interval (output 0). The names are fixed when the run is
set up (the tags of each balance included), so the store and the live API list the same names in
the same order from the start. `voxstrata run` writes each array whole at each output time, as the
extents (encoded beside the store, renamed over its chunk), before it raises `written`. With `d`
the dimension, the names, per field in the order of the study, then the species:

| Name | Units | Meaning |
| --- | --- | --- |
| `<field>.amount` | mM*um^d | the amount of the field in the domain, `int phi c` (`total_mass`) |
| `<field>.storage_rate`, `.source`, `.exchange`, `.positivity`, `.advection_defect` | mM*um^d/s | the terms of its mass balance over the interval up to the output time (`mass_balance`), each a mean rate; `exchange` what the cells gave to the field (negative: uptake) |
| `<field>.inflow.<tag>` | mM*um^d/s | the inflow through the boundary tag, advective, diffusive and resupply together (negative: outflow), for each tag of the balance (`untagged` for the facets without a tag) |
| `<field>.residual` | mM*um^d/s | `storage_rate - (source + the inflows + exchange + positivity - advection_defect)`, what the linear solves leave |
| `<field>.from_cells` | mM*um^d | with cells: the amount the field received from the cells since t = 0 (`cells.exchanged`; negative: taken up) |
| `cells.<species>.amount` | mM*um^d | with cells: the amount of the species in all cells (`cells.amounts`) |

The group `run` holds the information of the run in its attributes (`RunInfo`, schema
`schemas/result-4-run.schema.json`). Every store of `voxstrata run` has it: written when the store is
made, and again (by a rename) after the end, with the phases of the whole run and `finished`.

| Key | Meaning |
| --- | --- |
| `study_file` | the file name of the study file |
| `study`, `scene` | the study as run (`study/1`) and its scene (`scene/1`), every path cut to its file name |
| `voxstrata` | `{version, commit}` of the build (`commit` 12 hex digits, `unknown` outside a git checkout) |
| `sbmlsim_core` | the version of sbmlsim-core (engine and kernel of the cell models) |
| `petsc_options` | the PETSc options of the command line (after `--`), every part with a `/` cut to what follows the last `/` |
| `solver` | the solver settings in effect (`solver` of `summary.json`) |
| `processes` | the MPI processes |
| `threads`, `partition` | as in `summary.json` |
| `phases` | the wall time of process 0 in each phase, s, final once `finished` is there |
| `started`, `finished` | UTC, `YYYY-MM-DDTHH:MM:SSZ`; `finished` absent for a run which has not finished (or ended early) |

The stores are published: the information names no directory of the machine, no user and no
host. The group differs between runs alike (the times, the threads): byte comparisons of stores
leave out `run/zarr.json`, and `compare_results` does not compare it.

The raster pyramid (`result.raster` of the study) frames the results for a slide image. Its
pixels are placed by their corner (`origin_um` is the corner of pixel (0, 0)), unlike the
[slide frame](#slide-frame), whose level-0 pixel (0, 0) is centred at the um origin. Level 0
covers the bounding box of the mesh from `origin_um` (default: the lower corner of the box):
`cols = ceil((x_max - x0) / um_per_px)` and `rows = ceil((y_max - y0) / um_per_px)`, at least 1
each. Row 0 is at the smallest y (y grows with the row index). Pixel `(r, c)` has its centre at
`(x0 + (c + 0.5) h, y0 + (r + 0.5) h)` with `h = um_per_px`, and holds the P1 value of the field
there, as f32; a centre outside the mesh is NaN, a centre on a shared edge or vertex takes any
containing triangle (the field is continuous). With an `origin_um` right of or above the mesh's
lower corner the pixels cover only from the origin on: nothing left of or below it is stored.
Level k+1 has `ceil(rows / 2)` x `ceil(cols / 2)` pixels (`shapes[k]` is `[rows, cols]`), each the
mean of the valid (not NaN) pixels of its block of 2 x 2 of level k, a block cut by the edge
averaging the pixels it has, a block without a valid pixel NaN; levels past 1 x 1 stay 1 x 1.
Each output time is one chunk per 256 x 256 block, written after the fields of that time and
before `written` counts it. A raster of more than 2^28 pixels in level 0 is refused when the run
starts, the message naming `result.raster.um_per_px`. Process 0 makes the raster and holds, per
pixel of level 0, the triangle it lies in (4 bytes) and each output time the pyramid of a field
(f32, about 5.3 bytes with the coarser levels) and the chunks it encodes: at the cap of 2^28
pixels more than 3 GB, so a raster near the cap needs a machine with that much memory on
process 0.

The mesh is limited to about 40 million finest cells: the writer gathers the canonical mesh onto
process 0 (`Mesh::canonical`, about 44 bytes per triangle or tetrahedron with its vertices and
tags), and MPI counts the bytes of a gather in a 32-bit integer (2 GiB). A larger mesh is an
error.

Attributes (`ResultMeta`):

| Key | Meaning |
| --- | --- |
| `version` | `result/4` |
| `study`, `scene` | the files the run was made from: their file names, without directories (no path of the machine) |
| `dimension` | the dimension of the mesh: 2 (triangles) or 3 (tetrahedra) |
| `refinements` | uniform refinements beyond the coarse mesh |
| `times` | output times in s, strictly increasing (the `time` array) |
| `written` | time indices written so far; an index `t < written` is complete and readable alone |
| `complete` | the run finished; implies `written == times.len()` |
| `fields` | `{id, units}` of every `fields/<id>`, ids unique, units `mM` |
| `cell_values` | the names of the `cells/<value>` arrays |
| `tags` | `{name, dim}` of every tag: `dim == dimension` a tag of the cells (`mesh/tags/<name>`), `dim == dimension - 1` a tag of the facets (`mesh/facets/<name>`); sorted by name (the same on any number of processes) |
| `slide` | optional `{name, um_per_px}`, copied verbatim from the `slide` of the scene ([slide frame](#slide-frame)); absent when the scene has none |
| `raster` | optional, 2D only, `{um_per_px, origin_um, levels, shapes}`: pixel size of level 0 (> 0), the um of the corner of pixel (0, 0), the number of levels (>= 1) and `[rows, cols]` per level, level 0 first |
| `flow`, `vessels`, `properties`, `totals`, `run` | optional, each `true` when the store has the group of that name, absent (or `false`) without it; a store of `voxstrata run` has `properties`, `totals` and `run` |

### Live API

The browser build exposes the same arrays for a running simulation of a 2D or a 3D scene, but the
extents, which a caller takes from the rows it holds; the declarations are in
`wasm/js/voxstrata.d.ts` (type check: `npm run typecheck --prefix wasm/js`, TypeScript 5.6.3 of
its lock), implemented by `wasm/js/voxstrata.mjs`. `createSimulation(options)` resolves to a
`Simulation` whose `mesh` holds `dimension`, `mesh/vertices`, `mesh/cells`, `mesh/element`,
`mesh/tags/*` (as `tags`) and `mesh/facets/*` (as `facets`), `times` is the `time` array and
`meta` the `ResultMeta`. `step()` advances to the
next output time and returns its index (`null` when done); `field(id)` is `fields/<id>` at the
current time index, `cellIds` is `cells/element` and `cellValues(name)` is `cells/<name>` at the
current time index. The arrays are copies the caller owns. What does not change with time is
there as the store has it, where `meta` names it (`flow`, `vessels`, `properties`): `flow`
(`{pressure, velocity}`, or `null`), `vessels` (`{start, end, radius, tree, trees}`, `tree` a
`Uint8Array`, or `null`) and `properties` (`[{name, units, description, location, values}]`),
each the simulation's own arrays, the same on every access (a transfer detaches them);
`totals()` gives `[{name, units, description, values}]`, the totals over all output times so far
(NaN beyond the current one) in one call of the wasm (`totals/values`, `[k, T]`), each `values` a
view of one new buffer, the same names in the same order at every call; `runInfo()` the run
information (`RunInfo`, `petsc_options` empty and `processes` 1 in the browser), its `phases`
final and `finished` set once `step()` returned `null`.

Live semantics: after `createSimulation` resolves the simulation is at output index 0, the state
at `times[0]` (the initial state when `times[0] == 0`; a later first output time is reached by a
step within `createSimulation`): `time == times[0]`, `field()` and `cellValues()` return the
values at index 0, and `meta.written == 1`. Each `step()` advances to the next output index and
returns it (the first `step()` returns 1) and `null` when there is none left; then
`meta.complete` is true, and the simulation stays at the last output time, which `study/1` makes
`time.end`: `time` is the last of `times`, and `field()` and `cellValues()` return the values of
the last index. `written` is the number of output times reached so far, as in `result/4` where an
index `t < written` is complete. `meshQuality()` is the quality report of a generated mesh, `null`
for a loaded mesh, and `log()` the array `log` (the lines of the steps of the mesher of 3D
lobules and the quality line of a generated mesh).
`lobuleScene(params, tags)` builds a 2D lobule `scene/1`; the tag names are supplied by the caller
(the lobule demo uses the area `tissue`, the edges `central_wall`, `portal_wall` and `field_cut`,
and the map `zonation`); voxstrata fixes no names.

`memoryBytes` is the size of the simulation's wasm memory now, its peak so far (a wasm memory
never shrinks).

`summary()` is the `summary.json` of the run so far; its `phases` are the wall time of the run in
each phase (`setup`, `pressure`, `transport`, `exchange`, `cells`, `output`, in s).
`CreateOptions.pool` (`null` or none: no pool) takes a `KernelPool` of
`createKernelPool({workers, spawn, chunk?, minPoints?, stallSeconds?})`: the cells of every split
step then run on its workers and the simulation's thread together, bitwise as on one thread. The
pool needs `SharedArrayBuffer` (a cross-origin isolated page) and a thread which may block (a
worker or Node's main thread; its creation rejects otherwise). A simulation holds the pool from
`createSimulation` to `free()`, one at a time; a pool which holds another simulation, was
terminated or is broken (after an error of a worker, which `step()` throws as an `Error` naming
the worker) is refused, and the caller makes a new one. `stats()` counts the calls of `advance`
(`pooled + local`), the pooled points and seconds; `terminate()` ends the workers.

`CreateOptions.memory.maximumPages` caps the wasm memory: the maximum of the memory the host creates
for the simulation, for a compiled module and bytes alike. Exceeding it is an `Error` naming the
cap: an error of voxstrata when PETSc's allocation failed (the simulation stays usable), a trap when
Rust's or libCEED's did (the simulation is unusable); it holds for Mmg too (below). Without it the
engine's limit holds, at most the 4 GiB of wasm32. Each simulation has its own instance of
`voxstrata.wasm` and its own memory, so a trap ends only the simulation it happened in. The getters
of a `Simulation` throw after a trap and after `free()` like its methods; `mesh` is the simulation's
own arrays, the same on every access (not copies).

Under the live API lies the C ABI of `voxstrata.wasm` (`crates/voxstrata-wasm`, a WASI reactor,
`_initialize` first), over its memory, pointers and lengths `u32` byte offsets and counts. The
module imports its memory, `env.memory`, which the host creates at the minimum of the import (the
custom section `voxstrata.memory` holds it as `{"minimum_pages": n}`, for hosts which cannot read
the limits of an import, as JavaScript cannot), with the host's cap as its maximum, and gives to
the kernel as well; the module exports it again as `memory` for WASI hosts which look for it
there.

| Export | Meaning |
| --- | --- |
| `voxstrata_alloc(len) -> ptr`, `voxstrata_free(ptr, len)` | memory for the caller's bytes |
| `voxstrata_create(ptr, len) -> i32` | the simulation of the JSON `{"scene", "study", "kernel", "mesh"?}`: its handle, -1 with the error |
| `voxstrata_next_output(h) -> i32` | steps to the next output time: its index (the first is at `times[0]`; it steps only when `times[0]` is later than the start, and at 0 it is the initial state, without a step), -1 when none is left (no step: the simulation stays at the last output time), -2 with the error |
| `voxstrata_time(h) -> f64` | the time reached (s) |
| `voxstrata_array(h, name_ptr, name_len) -> ptr`, `voxstrata_array_len() -> u32` | the bytes of an array now, valid until the next `voxstrata_array`; 0 with the error |
| `voxstrata_error_ptr() -> ptr`, `voxstrata_error_len() -> u32` | the message of the last error (UTF-8) |
| `voxstrata_destroy(h)` | frees the simulation |

`scene` and `study` are the documents, `kernel` the `kernel.json` of the batched kernel of the
cell model (required with `cells`; the host compiles `kernel.wasm` from the SBML with
sbmlsim-core's `compiler.wasm` and instantiates it with the same memory and `mathlib.wasm`),
`mesh` a `mesh.json` of `voxstrata mesh` in place of the scene's mesh (of the scene's dimension:
triangles in 2D, tetrahedra in 3D; another is an error, and so is a field of the other dimension,
an unknown or repeated field, or a vertex of the other dimension, each named). The build reads
no files:
a scene whose mesh (without `mesh`) or maps are files is an error naming the file.
`voxstrata.wasm` imports `voxstrata_kernel.init`, `voxstrata_kernel.advance` and
`voxstrata_kernel.assign`, which the host binds to the kernel's `sbmlsim_kernel_init`,
`sbmlsim_kernel_advance` and `sbmlsim_kernel_assign` once the kernel is instantiated (`assign`
evaluates the targets of the assignment rules in `cells.outputs`). The kernel is of the contract
`kernel/2` of sbmlsim-core (0.44.0 and later; a `kernel/1` is refused), compiled with the
linked species of `cells.species` driven (`compileKernel(sbml, { driven })`); a kernel which
drives other species, or none, is refused.
The arrays are the names of `result/4` but the extents, little endian (`fields/<id>`,
`cells/<value>` and `raster/<field>/<level>` the row now), and `meta` (the `ResultMeta`, `written`
and `complete` as above), `summary` (`summary.json`) and `quality` (`null` for a mesh of the inputs)
as JSON, and `log`: what the simulation reported, UTF-8, one line each (the lines of the steps of
the mesher of 3D lobules and the quality line of a generated mesh, which `voxstrata run` prints);
voxstrata writes nothing to stdout or stderr.
A memory growth past the host's cap fails the call (a trap or an error); Mmg, the remesher of the
mesher, allows itself the whole 4 GiB address space in wasm
(`scripts/deps/patches/mmg-0001-memory-size-on-wasm.patch`), so the host's cap is the one that
holds for it too.

After a trap of `voxstrata.wasm` (a panic, an allocation past the host's cap) the instance must be
discarded with every simulation in it: the trap leaves voxstrata in the middle of a call (its state
borrowed, PETSc's objects half updated), so every later call would trap again or worse. The host
instantiates `voxstrata.wasm`, mathlib and the kernel again for the next simulation; the live API
rejects the `createSimulation` or `step()` that trapped with an `Error` and marks the
`Simulation` unusable. An error (-1, -2, a null array) is not a trap: the instance and its other
simulations stay usable. A pointer with a length of 0 is never read, so it may be anything,
0 included.

## summary.json

The summary of a run: `<out>/summary.json` of `voxstrata run`, `summary()` of the live API and
`summary.json` of the wasm host's dump. One Rust definition, `contracts::Summary` (its
documentation has the layout and every key), and the schema `schemas/summary.schema.json`
generated from it; unknown keys are not part of it. It has no version of its own: its keys
change with voxstrata, contracts, schema, these docs and its readers together.

- `fields.<id>`: per output time the time, the L2 norm, the amount of substance, the mass
  balance over the interval before, the fallbacks, the recovered steps and their shortened
  attempts since t = 0; and `preconditioner_builds`, the builds of the field's multigrid
  preconditioner since t = 0 by their reason (`{initial, out_of_range, repeated_shift, sink}`,
  at the last output time): the first build; the diagonal of the Jacobian (the shift of the time
  integration times the lumped mass, plus the sink of the cells) beyond the factor 2 either way
  of the one it was built for; a shift other than the built one at two stages in a row (BDF2
  after its first step of backward Euler); a sink of the cells other than the built one at two
  stages in a row which moved the diagonal beyond the factor 1.25. All zero when the PETSc
  options of the study choose another preconditioner.
- `solver.linear_rtol`: the relative tolerance of the linear solves of the transport.
- `threads`: the threads of process 0, its own included (`count`, at least 1), and where their
  number came from (`source`): `cli` (`voxstrata run --threads`), `env` (`VOXSTRATA_THREADS`) or
  `default` (the CPUs of the process, shared with the processes of its node whose CPUs overlap
  its own). The values of the run do not depend on it.
- `partition`: how the mesh is split over the processes. `partitioner` is the type of PETSc's
  partitioner (`ptscotch` where PETSc has PT-Scotch, else `simple`, or the type of
  `-petscpartitioner_type`); `imbalance` the most over the fewest of a process of the vertices of
  the finest level it owns (`owned_vertices`, essential ones included) and of its halo (`halo`,
  the vertices it exchanges with other processes in a scatter: its ghosts, and its owned vertices
  once per process which has them as ghosts). 1 on one process; `null` where a process has none and
  another some. The values of a run depend on the partition, so on the number of processes.
- `perfusion` (with perfusion): the flow through each pressure tag and the pressure islands.
- `cells` (with cells): the cells' steps, times and step attempts, and the split steps, passes,
  halvings, unconverged and guarded steps and clamped drives of the driven coupling, and per
  output time the amounts exchanged with each linked field and held by the cells.
- `phases`: the wall time of process 0 in each phase (s).

Units: the amounts (`total_mass`, `cells.exchanged`, `cells.amounts`) are in mM*um^2, the flows
(`perfusion.tag_flows`) in um^2/s, the terms of the mass balances in mM*um^2/s and the L2 norms
in mM*um in a 2D scene; in a 3D scene, whose measure is a volume, in mM*um^3, um^3/s, mM*um^3/s
and mM*um^(3/2), and `pressure_islands.area_um2` holds the volume of the islands in um^3 (the
keys stay).

## result/5

What a viewer reads from a run of the voxel engine: the store `result.zarr`, OME-Zarr 0.5
multiscale images of the voxel grid on Zarr v3. Its root attributes are `{"voxstrata":
<VoxelResultMeta>}` (schema `schemas/result-5.schema.json` of the object under `voxstrata`, checked by
`VoxelResultMeta::check`): `contract` (`result/5`), the `grid` (`min_um`, the lower corner of the box,
x y z; `voxel_um`; `dims`, the voxels along x, y and z), the output `times` (s, the indices along
`t` of every field), the names of the images of `fields` and `properties`, in order, and
`mri_level`, the level of the image `mri` that is the MRI volume (`voxel.mri.level`; given
exactly with the image, `null` without it; at most the grid's coarsest level), and `provenance`,
the record of the run (`Provenance`; the key is absent where the writer keeps none). Units: length
um, time s, pressure Pa, flow um^3/s. A store written before the rename to voxstrata (the old contract
number, or a root with the old key and no `voxstrata`) is refused by the readers with the message of
`contracts::PRE_VOXSTRATA_REFUSED`.

The record `provenance`, one object per section; `ImageInfo` describes one image:

| Section | Keys |
| --- | --- |
| `simulation` | `study`, `scene`, `vessels` (`null` for a scene without a vessel set, ideal lobules), `cell_model` (`null` without cells), each `{name, sha256, bytes, stored}`: the file's own name (any name but empty, `.`, `..` or one with `/` or a NUL), the SHA-256 in 64 lowercase hex digits and the size in bytes of the original file as the run read it (of the vessel set, a directory, the digest of the listing of `graphs/A.arrow`, `P`, `V`, `B` where the set has it, and `T` as `sha256sum` prints it in the set, the digest of `sha256sum graphs/*.arrow` for a set of exactly these files), and `stored` the path `inputs/<copy>` of the copy or `null`, `<copy>` a name of ASCII letters, digits, `.`, `_` and `-`, not starting with `.` and not `zarr.json`: the file's name with every other character and a leading `.` made `_`, and `-2`, `-3`, ... before its first `.` where two copies would share it |
| `engine` | `version`, `commit` and `dirty` (`null` where unknown), `profile`, `rustc`, `cuda` |
| `voxels` | `min_um` (um), `voxel_um` (um), `dims`, `levels` (dims per level), `voxels` (count of level 0) |
| `composition` | `tissue_voxels`, `tissue_um3`, `blood_um3`, `bile_um3` (`null` without bile), per tree letter `lumen_um3`, `pieces`, `terminals`, `roots` (the trees the run simulates, none with beads or for lobules), then `held_voxels` (in the beads or in a lobule's veins), `secreting_voxels` (`null` without bile) |
| `settings` | the study as the run loaded it, written back by its contract, which leaves out what it writes no default of (a field's `porosity` 1, a missing `voxel` section, an MRI agent's absent `r1`), its paths cut to their file names and its scene and cell model named by their copies in `inputs/`, as `inputs/study.resolved.json` holds it; what the run resolved beyond the study is in `run` (the device and the precision) and in the images' descriptions (each value with its source) |
| `run` | `started_utc`, `ended_utc` (`null` until the end), `command` (each argument with a `/` cut to what follows its last `/`), `threads`, `ranks`, `device_requested` (`auto`, `cpu` or `cuda`) and `device_used` (`cpu` or `cuda`), `precision_requested` (the study's `voxel.precision`) and `precision_used` (`double` on the CPU, the study's on a GPU) |
| `runtimes` | `null` until the run ends, else `phases` (s per phase), `fields` (`{field, plan_s, steps_s, output_s}` in s), `host_peak_bytes` (`null` if not measured), `device_peak_bytes` per device |
| `infrastructure` | `host`, `os`, `kernel`, `cpu`, `cores`, `memory_bytes`, `devices`, the CUDA devices the run used, none on the CPU (`{index, name, compute_capability, memory_bytes, driver, cuda_runtime, nvrtc, pci_bus_id, uuid}`: `index` is the device's ordinal in the run's process, among those `CUDA_VISIBLE_DEVICES` shows; `pci_bus_id` (`0000:41:00.0`) and `uuid` (`GPU-...`, as `nvidia-smi` names it) the physical card, `null` where the driver cannot tell them) |

| `ImageInfo` key | Meaning |
| --- | --- |
| `long_name`, `description` | the name to show and what the image shows |
| `units` | the units of the values, empty if unitless |
| `kind` | `field`, `cell_state`, `observation` or `property` |
| `derivation` | `method`; `inputs` (`{name, compartment, role}`); `parameters` (`{name, value, units, source}`, a source being `{citation, doi}` or `null`); `level` (the pyramid level the values are made at, `null` for level 0) |

| Node | dtype | shape | chunks | Meaning |
| --- | --- | --- | --- | --- |
| `fields/<name>` (a group) | | | | a multiscale image over time, axes `t, z, y, x` |
| `fields/<name>/<k>` | f32 | `[T, nz_k, ny_k, nx_k]` | `[1, 64, 64, 64]` in shards of `[1, s_z, s_y, s_x]` | level `k` of the field at each output time; NaN until written, and at the output times `voxel.images` writes the image from a coarser level or not at all |
| `properties/<name>` (a group) | | | | a multiscale image fixed over the run, axes `z, y, x` |
| `properties/<name>/<k>` | f32 | `[nz_k, ny_k, nx_k]` | `[64, 64, 64]` in shards of `[s_z, s_y, s_x]` | level `k` of the property |
| `vessels/start` | f64 | `[n, 3]` | `2^20` rows | the end of each vessel piece towards its tree's root in um |
| `vessels/end` | f64 | `[n, 3]` | `2^20` rows | the other end of each piece in um |
| `vessels/radius` | f64 | `[n]` | `2^20` rows | the radius of each piece in um |
| `vessels/tree` | u8 | `[n]` | `2^20` rows | the tree of each piece, an index into the attribute `trees` of the group `vessels` |
| `vessels/flow` | f64 | `[n]` | `2^20` rows | the flow into each piece from the side of its tree's root in um^3/s |
| `vessels/<field>` | f32 | `[T, n]` | `[1, 2^20]` | the concentration of the field in the lumen of each piece at each output time in mM; NaN until written |
| `totals/time` | f64 | `[c]` | all | the times of the time courses in s |
| `totals/<name>` | f64 | `[c]` | all | a time course at the times of `totals/time`; each name of the attribute `names` of the group `totals` |
| `inputs/<name>` (a file) | | | | an input file of the run by the name of its copy (`stored` of the record), plain bytes, no Zarr node: the study and the scene with each of their paths cut to its file name and the study's scene and cell model named by their copies (the rest as written; the record's digest is of the original file), with cells the cell model as written, and `study.resolved.json`, the record's `settings` |

The arrays of `vessels` and `totals` store every chunk written, one of NaN alone too, so that a
reader over HTTP finds each chunk it asks for; the images store no chunk of NaN alone.

The images: level 0 is the voxel grid (`nx_0, ny_0, nz_0` the grid's `dims`), each next level halves
every axis rounding up, and the last level is the first whose image fits one chunk of 64 voxels per
axis. A coarse voxel is the block of up to 8 voxels of the level before it; its value is the mean of
the values of level 0 in its block, weighted by a weight per voxel where the image has one (a
field's blood volume, for instance) and plain otherwise, voxels of NaN left out; NaN where no voxel
of its block has a weight (or, plain, all are NaN). The sums run in double in a fixed order, so a
store is the same byte for byte on any number of threads. Each image group has the attribute
`voxstrata`, the image's description (`ImageInfo` above, schema `schemas/image-info.schema.json`),
and the attribute `ome`, `{"version": "0.5", "multiscales": [{"name", "axes", "datasets"}]}`: the
axes `t` (`time`; fields only), `z`, `y` and `x` (`space`, `micrometer`), and per level the dataset
of path `"<k>"` with the `scale` `voxel_um * 2^k` on each space axis and the `translation` `min_um +
voxel_um * 2^k / 2` (z, y, x: the centre of its first voxel). The time axis is in seconds (unit
`second`) where the output times are uniform (equal steps to a relative 1e-9): its scale is the step
and its translation the first time; one output time has scale 1 and its time as translation;
otherwise, as with the shipped studies' 0, 5, 15, 30, 60, 120 and 300 s, the axis is the index of
the output time (scale 1, translation 0) and has no `unit` (OME-NGFF 0.5 makes it optional), so a
viewer does not show the indices as seconds; the times are those of the root attributes
(`voxstrata.times`). The arrays' `dimension_names` are their axes; they hold float32 with the fill
value NaN, the codec `sharding_indexed` (the index at the end with `crc32c`, the chunks of a shard
in C order), each chunk `bytes` (little endian) and `zstd` level 3; a chunk of NaN alone is not
stored. A shard holds up to 4 chunks per space axis, no more than the level needs: `s_a = min(256,
ceil(n_a / 64) * 64)` voxels along the axis `a` of `n_a` voxels of the level, so a small level is
not padded to 256^3. Each level has the attribute `range`: of a property `[min, max]` of its finite
values (`null` without one), of a field a list of those per output time, `null` for a time not
written.

The properties of a run: `pressure`, the steady pressure of the tissue (Pa, NaN in a voxel that
holds no tissue or is closed off); `lumen_fraction` and `tissue_fraction`, the share of each voxel
the vessels' lumen and the tissue fill; in the beads mode and for lobules `held_tag`, the tag of
the voxels held at a pressure, 0 none and `k` the `k`-th name of the group's attribute `tags`
(the beads' `A_terminal`, `P_terminal`, `V_terminal`; a lobule's `portal_wall`, `central_wall`);
for lobules `zonation`, a voxel's position from 0 on the portal walls to 1 at the central vein
(NaN in a voxel without a cell: no tissue, or held by a vein), the map of the cells' tables. Each
coarse level of these is the plain mean.
A 2D lobule's store is one voxel thick at every level; a lobule's has no `vessels`.
Then `velocity_x`, `velocity_y` and `velocity_z`, the tissue's Darcy velocity along each axis at
the voxel's centre (um/s, positive along the axis: the mean of the flows through the voxel's two
faces along the axis over a face's area `h^2`; NaN outside the tissue and in a held voxel, a
bead's or a vein's); and with the study's `bile` `pressure_bile`, the bile's steady pressure (Pa,
NaN where the bile has no tissue), and `velocity_bile_x`, `velocity_bile_y` and
`velocity_bile_z`, the bile's Darcy velocity. Each coarse level of a velocity is the mean
weighted by `tissue_fraction`; of `pressure_bile` the plain mean.

The fields of a run are the study's, by their `id` (none may be named `start`, `end`, `radius`,
`tree` or `flow`, the arrays of `vessels` beside which `vessels/<field>` lies): the concentration
of each in its phase of the tissue at every output time, in mM, NaN in a voxel outside it (one
held by a bead or a vein, or without tissue): the blood, or for a field of the bile phase the
bile. A coarse level is the mean weighted by the phase's volume of the voxels,
`porosity * tissue_fraction` (the bile's `bile.fraction * tissue_fraction`), so a coarse voxel
holds the concentration of the phase of its block. Each image (a field's and the ones below) is
written at an output time from the level `voxel.images` gives it to the coarsest; at a level
finer than that, and at every level where `voxel.images` does not write the image at the time, no
chunk is stored, the values read NaN and the range is `null`. Without `voxel.images` every image
has every level at every output time.

After the study's fields, with cells, an image `cells.<state>` per species state the cells store,
in the order of the model's states: the state's concentration in its compartment at every output
time (mM in the model's units, NaN in a voxel without a cell: a held one, no tissue), each coarse
level weighted by the compartment's volume in the voxels (the hepatocytes `(1 - porosity -
bile.fraction) * tissue_fraction`, the blood `porosity * tissue_fraction`, the voxel's bile
`cells.volumes.bile` `bile.fraction * tissue_fraction`; plain for a compartment of a fixed size,
the bile and the intestinal lumen of the plain gadoxetate model). Then with `voxel.mri` the image
`mri`, the MRI signal of each voxel, and with `voxel.ct` the image `ct`, its attenuation in HU,
both NaN in a held voxel, each coarse level the plain mean of the finite values: level `mri_level`
is the MRI volume, a voxel of `2^m` voxels on a side holding the mean signal of its voxels, as a
scanner averages the signal and not the concentrations. Both are written from at most level
`mri_level` wherever `voxel.images` writes them, so the MRI volume and the CT at its resolution
are there whenever the image is. A voxel's compartments are those of two phases: of the blood its
blood (`porosity * tissue_fraction` of a field), its cells (`(1 - porosity - bile.fraction) *
tissue_fraction`, `bile.fraction` 0 without `bile`) and the lumen of A, P and V; of the bile its
bile (`bile.fraction * tissue_fraction`) and the lumen of B. The lumen `1 - tissue_fraction` (with
trees; 0 with beads, which do not transport the trees) splits into B's share, its samples inside a
capsule of B, and the blood's, the rest; B's lumen holds no agent without a field of the bile
phase. The cells' concentration is that of the agent's `cell_species`, a phase's lumen's the
storage-weighted mean of the vessel pieces of its trees of the voxel's own (the pieces whose
midpoint lies in it) or else of the voxel holding pieces nearest it through voxels with lumen of
the phase (breadth first over the 26 neighbours; of the voxels reached in the same step the
nearest by the distance of their centres, of equals the lowest), 0 where no such voxel is reached.
The MRI signal is the spoiled gradient echo `m0 sin(a) (1 - E1) / (1 - cos(a) E1) exp(-te R2*)`,
`E1 = exp(-tr R1)`, of the rates `R1 = 1 / t1 + sum r1 v C` and `R2* = 1 / t2s + sum r2s v C` over
the agents and their compartments (fast water exchange), the attenuation `hu0 + sum k v C`; in
double, the terms of each agent in the order of its field's phase: blood, lumen, cells, or bile,
lumen. The image `cells.<state>` of a state in a compartment of a fixed size (the bile and the
intestinal lumen of the plain gadoxetate model) is its concentration in that compartment, the
model's default size in litres in every voxel, which holds what the voxel's hepatocytes put there.

`vessels` holds the pieces of the trees' graph, the part of a vessel segment inside one voxel or the
part outside the box on the way from a root to the box (slivers merged), tree by tree, each tree
from its root to its leaves; a piece outside the box has its `start` and `end` outside it, and its
flow and concentrations as any piece. The attribute `trees` of the group lists the letters of the
trees (`A`, `P`, `V`, then with `bile` `B`, the bile's graph after the blood's) in the order of
their first piece. Each array but `tree` has the attribute `units`. The flow of a piece is negative
where the fluid flows towards its root (the venous and the biliary tree); in the beads mode, which
does not simulate the trees, the pieces are those of the same graph and every flow is NaN, and where
the trees do not rasterize as that graph (a segment away from the terminals without a positive
radius) the store has no `vessels` and the run says why on stderr: the beads need only the
terminals. `vessels/<field>` holds the concentration of each field in the lumen of each piece at
every output time; NaN in the pieces of the other phase's trees (B's for a field of the blood phase,
A's, P's and V's for one of the bile phase) and in the beads mode, which does not transport the
trees.

`totals` holds the time courses of the run at the output times and the curve times (every
`voxel.curve_dt` from 0, and `time.end`), merged in ascending order, each time once,
`totals/time`; each with the attributes `units` and `description`. Per
field `<id>`, in this order (amounts in mM um^3):

| Name | Meaning |
| --- | --- |
| `<id>.amount.blood` | the amount of the field in the blood of the tissue; `<id>.amount.bile`, in the bile, for a field of the bile phase |
| `<id>.amount.lumen` | the amount in the lumen of the trees of the field's phase, A, P and V or B (0 with beads) |
| `<id>.inflow.<tag>`, `<id>.outflow.<tag>` | per tag of the field's phase, the amount that entered and left through it since time 0: of the blood the tags of the terminal mode (`A_terminal`, `P_terminal`, `V_terminal` with beads; `A_root`, `P_root`, `V_root` with trees, the roots of a tree summed), of the bile `B_root`, whose inflow is 0 and whose outflow is the excreted amount; every tag has its columns, 0 throughout where it has no bead or root (a tree that does not enter the box) |
| `<id>.continuity` | the amount the compensation of the flows' continuity residual added since time 0 (negative where it removed; [Transport](methods/voxel/transport.md#precision-balance-and-determinism)) |
| `<id>.residual` | the balance `amount - amount(0) - inflow + outflow - continuity` over all tags, relative to `amount(0) + inflow` (absolute where that is 0), the amount being that in the field's phase, the lumen and, for a field whose link closes a law of the cell model, the cells (`<id>.amount.cells`, at time 0 too) and every other linked field of the law (its amounts, inflow, outflow and continuity times the ratio of their coefficients in the law), units `1`: rounding alone, below 1e-13 in double in the runs measured (4.2e-14 on set 10 trees at 200 um over 10 s; with the cells 1.9e-16 on set 10 at 1000 um over 60 s, 1.4e-16 with the SPT model's two fields over 600 s), growing with the voxels and the steps; less, for a field whose linked species is in no law, the amount the cells gave it (`<id>.exchanged.cells`); none for a linked field whose link does not close its law (its closing field's counts it) |

With cells, after the totals of each field `<id>` whose link closes a law of the model:

| Name | Meaning |
| --- | --- |
| `<id>.amount.cells` | the field's amount in the cells: over the tissue voxels, the states of the law its link closes but the linked species, each weighted by its coefficient over the closing species' |

after the totals of each field `<id>` whose linked species is in no law of the model:

| Name | Meaning |
| --- | --- |
| `<id>.exchanged.cells` | the amount the cells gave the field since time 0, below 0 where they took: each split step the change of the field's amount in each voxel over the cells' step, summed per fixed brick of the grid; the field's `<id>.residual` counts it |

and after the totals of the field of the first closing link (else of the first link):

| Name | Meaning |
| --- | --- |
| `cells.<state>.amount` | per species state the cells store, in the order of the model's states: its amount in the cells over the tissue voxels |

With `voxel.regions`, `voxel.mri` or `voxel.ct`, after every field's totals, per region `<r>`
(`all`, the whole grid, first, then the study's regions in their order) and per field `<id>`:

| Name | Meaning |
| --- | --- |
| `region.<r>.<id>.amount.blood` | the amount of the field in the blood of the region's voxels; `region.<r>.<id>.amount.bile`, in the bile, for a field of the bile phase |
| `region.<r>.<id>.amount.lumen` | the amount in the lumen of the vessel pieces of the field's phase (A, P and V, or B) lying in the region's voxels (a voxel's own pieces, those whose midpoint lies in it); for `all` with the pieces outside the box too, which lie in no region |
| `region.<r>.<id>.amount.cells` | for each field of a link of the blood phase which closes its law only: the field's amount in the hepatocytes of the region's voxels, the species of that law in `cells.volumes.cells` each weighted by its coefficient over the closing species' (the concentration the MRI and the CT see there); unlike `<id>.amount.cells` without the species in a compartment of a fixed size (the bile, the intestinal lumen), which are no cells |
| `region.<r>.<id>.mean.blood`, `.mean.lumen`, `.mean.cells` | the amount over the compartment's volume in the region (the blood volume of its voxels, the lumen volume of its pieces, the cell volume `(1 - porosity - bile.fraction) * tissue_fraction` of its voxels with a cell), in mM; NaN where the volume is 0; `.mean.bile` over the bile volume for a field of the bile phase |

and per region, after its fields', `region.<r>.mri` (the mean MRI signal over the region's voxels
with a finite signal, units `1`) and `region.<r>.ct` (the mean attenuation, HU), with the
protocols. Each sum runs over the voxels per fixed brick of 16^3 voxels combined in a fixed tree
(the pieces of a voxel and those outside the box in the order of their indices), so the curves are
the same bits on any number of threads; `all`'s blood (or bile) and lumen amounts are those of the
field's totals to rounding (1e-12 relative). A run on a CUDA device observes there in the same fixed
order and without atomics: in double its region amounts, volumes and means and its CT are the
CPU's bits, its MRI signals within 1e-13 of the CPU's (the device's `exp`); in either precision
two runs give the same bits. Its images are made on the device as the fields' are. An agent's
`cell_species` that is no species state of the cell model in `cells.volumes.cells` is refused as
the model loads, before the run touches its outputs.

## voxel-summary/2

The summary of a run of the voxel engine: `<out>/summary.json` of `voxstrata run` of a voxel study.
One Rust definition, `contracts::VoxelSummary` (its documentation has every key), and the schema
`schemas/voxel-summary-2.schema.json`; unknown keys are not part of it. `voxel-summary/2` follows
`/1` (v0.1.1), whose `well_links` named `stored` and `walked` and whose cells had one field a phase.

- `version`: `voxel-summary/2`.
- `device`: the device asked for (`requested`: `auto`, `cpu` or `cuda`, `voxstrata run --device`),
  the one the run ran on (`used`: `cpu` or `cuda`; `auto` runs on CUDA device 0 where it opens,
  and falls back to the CPU only where none opens, saying why on stderr: an error of the solve
  on a device that opened fails the run) and the precision of its states there (`precision`:
  always `double` on the CPU, the study's `voxel.precision` on CUDA).
- `threads`: the threads of the run (`count`) and where their number came from (`source`: `cli`,
  `env` or `default`), as in [summary.json](#summaryjson). The numbers of the run do not depend
  on it, its timings do.
- `grid`: the voxel grid, as the root attributes of `result/5`.
- `perfusion`: the terminal mode (`terminals`, `null` for lobules), the vessel pieces of the graph
  (`nodes`, 0 with beads and for lobules), per root (trees) its tag, root point pressure and flow
  into the tree (`roots`), per tag of held voxels (the beads' tags, a lobule's `portal_wall` and
  `central_wall`) its pressure and the flow out of its voxels into the tissue (`held`, negative
  where it drains the tissue, as `V_terminal` and `central_wall`; with `bile` `B_root` after the
  blood's roots, its pressure
  `bile.root_pressure_pa` and its flow negative, the bile leaving), per terminal of the A, P and V
  trees (`terminal_flows`, trees; in the order of `T.arrow`, row by row) its `tree`, its `row` of
  `T.arrow` (its terminal unit, from 0; with the tree it names the terminal), its point `at_um` and
  the flow from its vessel into the tissue (`flow_um3_per_s`, negative where it drains the tissue),
  and the solve: the conjugate gradient's `iterations`, the way it came by the well links on a CUDA
  device (`well_links`, `table` or `bins` by the transport's rule below, of the solve's own need
  with and without the table; `null` on the CPU and with beads), the relative `residual`, the flows'
  `imbalance`, `|inflow - outflow| / inflow`, and the `imbalance_tolerance` it was held to,
  `max(rtol, eps * S / inflow)` with `S` the sum over the unknowns of `|A| |x| + |b|`: the rounding
  of the residual, which grows with the grid, puts a floor under the imbalance (about 0.15 of `eps *
  S / inflow`), and the tolerance stays above it. With `bile` (`null` without) the bile's solve in
  `bile`: its `iterations`, `well_links`, `residual`, `imbalance` and `imbalance_tolerance` as the
  blood's, the secretion into the bile (`secretion_um3_per_s`, `bile.secretion_per_s` times the
  tissue volume of the secreting voxels), the tissue volume that does not secrete (`dry_tissue_um3`,
  voxels no terminal of B or none of A, P and V reaches), the `highest_pressure_pa` of the bile in a
  tissue voxel and per terminal of B its `row`, `at_um` and `flow_um3_per_s` (negative, the bile
  draining into B); and the fluid balance `A + P = V + B` in `fluid`: `inflow_um3_per_s` (A and P),
  `venous_um3_per_s` and `biliary_um3_per_s` (out at the V and the B roots), the
  `secretion_um3_per_s`, the `residual` `(A + P - V - B) / (A + P)` and its bound `tolerance`, the
  blood's `imbalance_tolerance` plus the bile's times `secretion / (A + P)` (each solve's tolerance
  is relative to its own inflow). Flows in um^3/s, pressures in Pa.
- `transport`: per field, in the order of the study's fields, its `field` (the `id`), its `phase`
  (`blood` or `bile`), its step `dt` (s, the study's `time.dt`; a step that ends past an output or
  curve time is shortened to it), its implicit `diffusion`: the diffusion number `kappa` (`dt max D
  / S` over the cells with a cell's blood volume `S` and the diffusive conductances `D` of its
  faces), the `preconditioner` of its conjugate gradient (`v_cycle` of the tissue multigrid where
  `kappa` is above 1, else `jacobi`), the most iterations of a step `iterations_max` and their mean
  `iterations_mean`, on the CPU and on a CUDA device alike; `null` where nothing diffuses; the
  `steps` taken, the `depth` of the sweep (its wavefronts: the cells of a wavefront solved
  together after the cells upwind of them), the way its sweep on a CUDA device came by the well
  links of the trees mode, `well_links`: `table`, their compact table, where the table holds
  the wells (fewer than 2^24) and the run with it leaves a tenth of the card free or takes no more
  than with the bins, else `bins`, walking the bins of the wells' balls at each use (fewer bytes per
  voxel, a slower step), the same bits either way; `null` on the CPU and with beads, the `order` of
  the sweep: `trees_apart`, the vessel trees' inflow nodes first, then the tissue with its well
  links' in-flows summed before it, then the draining nodes with their balls' in-flows summed after
  it (on the CPU and on a CUDA device alike, wherever no tissue voxel drains into an arterial or
  portal terminal and no venous terminal's ball feeds tissue, and with beads), else `chain`, the
  trees in one chain with the tissue and the well links on it (the fallback for a perfusion with
  such draining terminals, chosen as the plan is built), the same values either way, the `courant`
  number of the step (`dt max (sum Q_in) / S` over the cells with the flows into each, which the
  implicit sweep allows at any value), the largest balance `residual` over the output and curve
  times (the totals' `<id>.residual`) and its `timings` in s: `plan` (the finite volumes, the order
  of the sweep, the transport on its device; on a CUDA device the first field of each phase with the
  build of the phase's flows, which its fields share), `steps` (the steps with the totals) and
  `output` (the wall time the transport waited for its output at the output times: the field's
  levels made, on a CUDA device only queued there, and they and its lumen concentrations handed to
  the store's writer, which writes them on threads of its own while the steps go on).
- `cells`: `null` for a study without cells; else the SBML `model` as the study names it, its
  `links` in the order of `cells.species`, each the `field` the cells exchange with, the model's
  `species` that is the field in the voxel's phase, its `phase` (`blood` or `bile`) and whether
  it `closes` its conservation law (its field takes what the law leaves, and its totals count
  the cells and the law's other fields), the ids of the `states` each tissue voxel stores (every
  state of the model but the linked species, which the fields hold) and of the `laws`, the
  states of each conservation law of the model, the configured
  `split_step` (s) and the `split_steps` taken (an output time inside a split step ends it
  early, so they can be more than `time.end / split_step`), the integration's `rtol` and
  `atol` (`cells.atol`, a concentration), its `steps_accepted` and `steps_rejected` over the
  voxels and the split steps, the largest `projection`, `|T - s| / max(T, atol sum_k |w_k|)` of
  a law's total `T` before and its sum `s` after a split step (`w_k` the law's coefficients,
  `atol` the integrator's, `cells.atol` times `min(phi, 1 - phi - beta)`, in units of the
  voxel's volume) over the voxels, the laws and the split steps: what the integration's error
  moved of a conserved pool, which the projection puts back, relative to the pool, or to the
  law's absolute tolerance where the pool is below it (a voxel the bolus has barely reached
  moves nothing that counts); and its
  `timings` in s: `setup` (the model's code generated and compiled, the cells' states made) and
  `steps` (the split steps with their exchange and the cells' totals; on a CUDA device the time
  the device ran their kernels, from CUDA events around each launch, the transport's steps queued
  before them and the copies of the cells' counts and amounts aside).
- `observation`: `null` for a study without `voxel.regions`, `voxel.mri` and `voxel.ct`; else the
  `regions` of the curves (`all` first), the `mri_level` (`null` without MRI), `lumen` the voxels
  with lumen of each phase's lumen map, `blood` (of A, P and V) and `bile` (of B; `null` without a
  field of the bile phase), each `{"reached", "unreached"}`: the voxels whose lumen takes the
  pieces of its phase nearest it and those that reach no voxel holding pieces of the phase, their
  lumen at concentration 0 (a voxel with the lumen of both phases counts in each), and its
  `timings` in s: `curves` (the region curves at the output and curve times) and `volumes` (the
  images at the output times, their levels made; handing them to the store's writer counts as
  output).
- `phases`: the time in s of `setup` (the study, the scene, the vessel set and the perfusion
  problem; the cell model aside), `perfusion` (the solve), `bile` (the bile's solve, 0 without
  `bile`), `transport` (the fields' plans and steps), `cells` (the cells' `setup` and `steps`, 0
  without cells; on a CUDA device `steps` is the device's time of their kernels, and the copies of
  their counts and amounts between the host and the device after each split step count in no phase),
  `observation` (its setup, the lumen map and the regions, its `curves` and `volumes`; with cells
  and without regions, MRI or CT the cells' images alone, 0 without either), `output` (the wall time
  the run waited for its store: the properties and the vessels with, in the beads mode, the trees'
  graph handed to the store's writer, the fields at the output times, the wait for the writer to
  finish and the totals; the writing itself overlaps the plans and the steps) and `total`; exactly
  these keys.
- `mapping`: `null` for a study run as it is; for a lobule study of the finite elements mapped to
  the voxel engine (`voxstrata run --engine voxel --voxel-um UM`) its voxel edge (`voxel_um`) and
  every difference in setup from the finite elements' run (`differences`, each its `key`, what
  the finite elements run `fem`, what the voxel engine runs `voxel`, and `why`), as the run
  printed them before it ran.
- A run removes the store and the summary of an earlier run in its directory once the study, its
  scene and the vessel set are read and checked, so a run that fails after that leaves neither
  behind, and it removes what it wrote of its own store (the properties of a perfusion whose
  transport failed, say); a run that fails before leaves them in place.
