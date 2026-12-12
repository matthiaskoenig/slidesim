# Example studies

The studies under `testdata/studies/` run end to end in the tests of `crates/voxstrata`, and
show the parts of `study/1` one at a time. The gmsh meshes are written by
`testdata/meshes/make_fixtures.py`, named as slideviz names its tags; the lobule studies run on
meshes voxstrata generates, the real-slide fields on meshes voxstrata makes of slideviz's tagged
polygons.

| Study | Scene | What it shows |
| --- | --- | --- |
| `tissue_oxygen/study.json` | `tissue_small.msh`: a 200 um square with two vessel holes | diffusion-reaction of one field, `oxygen`, held at 0.1 mM on `vessel_wall`, with decay |
| `lobule_toy/study.json` | `lobule_toy.msh`: a 400 um square with a portal and a central hole, and a `zonation` map | Darcy perfusion from `portal_wall` (390 Pa) to `central_wall` (0 Pa), sucrose carried by the flow from the portal wall |
| `cells_toy/cells.study.json` | the scene of `lobule_toy` | the linear cell model `linear_uptake.xml`: uptake from the blood at a rate from the zonation; the amount in blood and cells changes by the wall flows only |
| `cells_toy/spt.study.json` | the scene of `lobule_toy` | the SPT liver cell model `spt_liver_cell.xml`, `S_ext` and `P_ext` coupled to the fields `S` (5 mM at the portal wall) and `P`, for 60 min, with a lowered necrosis threshold so that necrosis starts within the hour |
| `lobules/spt.study.json`, `lobules/spt_batched.study.json` | `lobules/scene.json`: one ideal lobule, generated | the SPT model on one lobule, 24 h, hourly outputs, engine and batched path |
| `lobules/spt_quick.study.json` | `lobules/scene.json` | the batched SPT study on the unrefined mesh for 1 h: the quick case of the benchmarks |
| `lobules/spt_capacity.study.json`, `lobules/spt_intermediate.study.json`, `lobules/spt_flow.study.json` | `lobules/scene.json` | the batched SPT study with `f_metabolism` 1 (the model as published), 10 and 100: capacity-limited, intermediate and flow-limited uptake ([regimes](methods/regimes.md)) |
| `lobules/ring1_spt.study.json`, `lobules/ring1_spt_batched.study.json` | `lobules/ring1.scene.json`: 7 ideal lobules, generated | the same on a ring of lobules |
| `lobules/linear.study.json` | `lobules/scene.json` | the linear cell model on the generated lobule for 1 h: conservation, agreement across process counts, convergence in the split step |
| `lobules3d/viewer_example.study.json` | `lobules3d/viewer.scene.json`: one 3D lobule, 300 um high, generated | `S` and `P` with the SPT cells for 30 min, the 3D example of the [viewer](viewer.md) |
| `lobules3d/spt_capacity.study.json`, `lobules3d/spt_flow.study.json` | `lobules3d/lobule.scene.json`: one 3D lobule, 600 um high | the regimes of `lobules/spt_capacity` and `lobules/spt_flow` in 3D, for 12 h and 3 h (24 h in 2D) |
| `lobules3d/perfusion.study.json`, `lobules3d/perfusion_one.study.json` | `lobules3d/lobules7_h150.scene.json`: 7 3D lobules, 150 um high; `lobules3d/slab.scene.json`: one | Darcy perfusion and a tracer from the portal tracts for 60 s; the height cut from 600 um to fit 24 GB ([3D examples](results/2026-12-lobule-3d-examples.md#the-seven-lobules)) |
| `slide_fields/<field>/spt.study.json`, `slide_fields/<field>/spt_batched.study.json` | `slide_fields/<field>/scene.json`: 500 um of a real slide, tagged polygons of slideviz, meshed by voxstrata | the SPT model on three real fields (control, 281 and 500 mg/kg), engine and batched path, with the slide's `zonation`, `cyp2e1` and `necrosis` maps |
| `channel/study.json` | `channel/scene.json`: a straight channel of 1000 x 40 um (`meshes/channel.msh`, structured), its map `position` | the first-order uptake model `first_order_uptake.xml` in uniform flow (20 um/s in the blood) from a Dirichlet inlet: the steady outlet of the parallel tube, `exp(-k L / v)`, of the driven coupling; at its upwinding Courant number above 1 the steps of the transport agree on several processes only within about 2e-4, exactly with `-afc_courant_limit 2` in `solver.petsc_options` ([transport](methods/transport.md)) |
| `cells_manufactured/study.json` | the unit square | a linear cell model in a closed domain whose coupled solution is known: the convergence of the driven coupling in the split step |
| `m2_real_slide/*.study.json` | a real slide (not in the repository) | the four perfusion studies of the [milestone 2 results](results/2026-11-m2-real-slide.md): baseline, calibrated, whole blood, radial10 |
| `m3_real_slide/spt.study.json` | a dosed real slide (not in the repository) | the SPT model for 24 h on the 281 mg/kg slide, the coupled baseline of the [performance results](results/2026-11-m3-performance.md) |

The real-slide studies refer to `scene/scene.json` next to them, which the end-to-end scripts
write from the slides (`scripts/e2e/`).

## Diffusion-reaction

`testdata/studies/tissue_oxygen/study.json`, the smallest study: one field, one condition, no
maps.

```json
{
  "version": "study/1",
  "scene": "scene.json",
  "fields": [
    {
      "id": "oxygen",
      "diffusion": 2000.0,
      "decay": 0.1,
      "source": 0.0,
      "initial": 0.0,
      "boundaries": [
        {"tag": "vessel_wall", "dirichlet": 0.1}
      ]
    }
  ],
  "time": {"end": 60.0, "dt": 0.5, "adaptive": false,
           "outputs": [0.0, 10.0, 30.0, 60.0]},
  "mesh": {"refinements": 2}
}
```

## Perfusion and advection

`testdata/studies/lobule_toy/study.json`: the parameters of the
[perfusion parameter document](parameters/m2-perfusion-mouse.md) on a toy lobule. Its scene has
the map `zonation`, written by `make_maps.py` (0 at the portal hole, 1 at the central hole),
whose gradient gives the direction of the permeability.

```json
{
  "version": "study/1",
  "scene": "scene.json",
  "fields": [
    {
      "id": "sucrose",
      "diffusion": 700.0,
      "decay": 0.0,
      "source": 0.0,
      "porosity": 0.15,
      "advection": true,
      "initial": 0.0,
      "boundaries": [
        {"tag": "portal_wall", "dirichlet": 1.0}
      ]
    }
  ],
  "perfusion": {
    "viscosity": 0.0024,
    "k_along": 0.0156,
    "k_across": 0.0175,
    "direction": {"map": "zonation", "g0": 0.00043},
    "boundaries": [
      {"tag": "portal_wall", "pressure": 390.0},
      {"tag": "central_wall", "pressure": 0.0}
    ]
  },
  "time": {"end": 10.0, "dt": 0.5, "adaptive": false, "outputs": [0.0, 5.0, 10.0]},
  "mesh": {"refinements": 1}
}
```

## Cell models on a real slide

`testdata/studies/m3_real_slide/spt.study.json` couples the SPT model to the flow of a dosed
slide: CYP2E1 (`protein_ext`) from the slide's `cyp2e1` map scaled by 1/0.7405, the zonation
position from `zonation`, and pattern 6 (the CYP2E1 profile of control mice by position) instead
of the measured CYP2E1 where the measured `necrosis` map is above 0.5. Its `cells` section is the
example of [Contracts](contracts.md#cells) (with `"solver": "engine"`); the fields `S` (5 mM at
the portal walls) and `P` are carried by the flow, for 24 h with hourly outputs:

```json
"time": {
  "end": 86400.0,
  "dt": 10.0,
  "adaptive": false,
  "outputs": [0, 3600, 7200, 10800, 14400, 18000, 21600, 25200, 28800, 32400, 36000, 39600, 43200,
              46800, 50400, 54000, 57600, 61200, 64800, 68400, 72000, 75600, 79200, 82800, 86400]
},
"mesh": {"refinements": 1}
```

## Ideal lobules

`testdata/studies/lobules` runs on meshes voxstrata generates from parameters
([Meshing](methods/meshing.md#ideal-lobules)): `scene.json` is one hexagonal lobule of 300 um
circumradius with a central vein of 30 um radius and six portal fields of 25 um radius at the
corners, `ring1.scene.json` the lobule with its ring of 6 neighbours (7 lobules, 24 portal
fields). The edge tags are `central_wall`, `portal_wall` and `field_cut` (the outer border, the
cut through the tissue), the area tag `tissue`, and the zonation map `zonation` is computed from
the geometry (0 at the portal walls, 1 at the central walls):

```json
{
  "version": "scene/1",
  "dimension": 2,
  "units": {"length": "um"},
  "mesh": {
    "format": "lobules",
    "lobule_radius_um": 300.0,
    "rings": 0,
    "jitter": 0.0,
    "seed": 0,
    "centre": {"radius_um": 30.0, "tag": "central_wall"},
    "corner": {"radius_um": 25.0, "tag": "portal_wall"},
    "outer_tag": "field_cut",
    "area_tag": "tissue",
    "size": {"wall_um": 5.0, "interior_um": 20.0},
    "zonation": {"map": "zonation"}
  }
}
```

| Scene | Coarse mesh | Quality | Meshing (debug build) |
| --- | --- | --- | --- |
| `scene.json` | 5,902 triangles, 3,093 vertices | min angle 25.5 deg, SICN min 0.64, edge length / size 0.51 to 1.58 | 0.2 s |
| `ring1.scene.json` | 41,094 triangles, 21,166 vertices | min angle 24.3 deg, SICN min 0.61, edge length / size 0.52 to 1.53 | 12 s |

The SPT studies are those of `cells_toy/spt.study.json` for 24 h with hourly outputs: `S` held
at 5 mM at the portal walls, the perfusion of the toy lobule, CYP2E1 (`protein_ext`) and the
position from the zonation, one refinement (the cells on the coarse mesh, the fields on its
refinement), the model's own necrosis threshold, and the linear solves of the transport to
`solver.linear_rtol` 1e-6 (the production setting: its error in the fields is below a
thousandth of that of the time steps, [performance](results/2026-11-m4-performance.md)).
`spt.study.json` and `ring1_spt.study.json` take the engine path, the `_batched` studies the
batched one. `spt_quick.study.json` is `spt_batched.study.json` on the unrefined mesh for 1 h,
a run of seconds, the default case of `scripts/bench/coupled.sh`. The SPT studies of the generated
lobule use `cells.split_step` 120 s and `time.dt` 10 s, which the driven coupling supports for the
model as published ([driven coupling](results/2026-11-driven-coupling.md)), those of the 7 lobules
60 s and 10 s (measured over their first 20 min, not over the 24 h they run: 120 s misses the P
given back while the substrate front enters); `spt_1h.study.json`, the fixture of the browser
build's agreement with native, keeps 30 s and 15 s. The regime examples `spt_capacity`,
`spt_intermediate` and `spt_flow` (`f_metabolism` 1, 10 and 100, [regimes](methods/regimes.md)) use
120, 120 and 15 s, the largest of the measured split steps (120, 60, 30 and, for `spt_flow`, 15 s)
which meet the goals of the coupling, with thin margins for `spt_intermediate` at 120 s (P given
back 0.99 %, Dice 0.991); 30 s for `spt_flow` meets them at their edge. The slide field SPT studies
keep 30 s (not measured with the driven coupling), `cells_toy/spt.study.json` and
`m3_real_slide/spt.study.json` 60 s. `viewer_example.study.json` is `spt_1h.study.json` for 30 min
with an output every minute, the example of the [viewer](viewer.md#the-example).

```bash
target/debug/voxstrata mesh testdata/studies/lobules/scene.json --out mesh
target/release/voxstrata run testdata/studies/lobules/spt_batched.study.json --out spt
```

## 3D lobules

`testdata/studies/lobules3d` holds the 3D examples: the lobules of the 2D examples extruded
along z, their vessels wandering tubes ([Meshing](methods/meshing.md#lobules-in-3d)), meshed by
voxstrata into tetrahedra on which the fields and cells live (`refinements` 0). The six scenes
share one plan, that of part A's measured scenes
([the meshes of 3D lobules](results/2026-11-lobule-3d-meshing.md)): `lobule_radius_um` 300, a
central vein of 30 um and portal tracts of 25 um, `jitter` 0.1, walls of 20 um and an interior of
50 um, and differ in the rings and the height. Four are part A's; the fifth,
`lobules7_h150.scene.json`, the seven lobules at the slab's height, was measured with the
[3D examples](results/2026-12-lobule-3d-examples.md#the-seven-lobules), and the sixth,
`slab_h75.scene.json`, is the default slab of the [lobule demo](demo.md), at half the height,
whose run with the demo's two fields fits in 2 GiB of memory (the demo's other slab is
`slab.scene.json`, about 3.6 GiB of the 4 GiB of the browser build):

```json
{
  "version": "scene/1",
  "dimension": 3,
  "units": {"length": "um"},
  "mesh": {
    "format": "lobules",
    "lobule_radius_um": 300.0,
    "rings": 0,
    "jitter": 0.1,
    "seed": 0,
    "centre": {"radius_um": 30.0, "tag": "central_wall"},
    "corner": {"radius_um": 25.0, "tag": "portal_wall"},
    "outer_tag": "field_cut",
    "area_tag": "tissue",
    "size": {"wall_um": 20.0, "interior_um": 50.0},
    "zonation": {"map": "zonation"},
    "axial": {"height_um": 600.0, "spacing_um": 300.0}
  }
}
```

| Scene | Rings, height | Tetrahedra (vertices) | Studies |
| --- | --- | --- | --- |
| `lobule.scene.json` | 0, 600 um | 251,069 (48,168) | `spt_capacity`, `spt_flow` |
| `lobules7.scene.json` | 1, 600 um | 1,810,594 (339,558) | none: about 49 GB |
| `viewer.scene.json` | 0, 300 um | 130,505 (25,364) | `viewer_example` |
| `slab.scene.json` | 0, 150 um | 63,974 (12,855) | `perfusion_one`; the [lobule demo](demo.md)'s SPT study in the browser |
| `lobules7_h150.scene.json` (measured with the examples) | 1, 150 um | 451,779 (88,618) | `perfusion` |
| `slab_h75.scene.json` (the lobule demo's default slab) | 0, 75 um | 32,035 (6,813) | the [lobule demo](demo.md)'s SPT study in the browser |

The studies are those of 2D on the 3D scenes, their end times cut to the caps of the examples (1
h on 10 CPUs; `viewer_example` 20 min on the 4 CPUs of the docs runner and a store of at most 200
MB), measured in [the native 3D examples](results/2026-12-lobule-3d-examples.md):

- `viewer_example.study.json`: `lobules/viewer_example` (S and P with the SPT cells, 30 min) on
  `viewer.scene.json`, an output every 2 min (16 outputs, a store of 157 MB; every minute, as in
  2D, makes 299 MB). 2.2 min on 2 processes, 7.9 min on 1.
- `spt_capacity.study.json` and `spt_flow.study.json`: `lobules/spt_capacity` and
  `lobules/spt_flow` on `lobule.scene.json`, the capacity-limited regime for 12 h with hourly
  outputs (21.5 min on 10 processes; necrosis from 3 h, pericentral first) and the flow-limited one
  for 3 h with an output every minute over the first 30 min and every 5 min after (23.6 min on
  10 processes; the uptake of the first minutes, then necrosis), instead of the 24 h of 2D.
- `perfusion.study.json`: Darcy perfusion of the seven lobules and a tracer, 1 mM at the portal
  walls, for 60 s in steps of 0.5 s (3.6 min on 8 processes, 12.4 GB at most), and
  `perfusion_one.study.json`, the same on the slab, one lobule at the same mesh parameters. The
  seven lobules are 150 um high, not part A's 600 um: a 3D run takes about 27 kB per tetrahedron,
  most of it in libCEED's element vectors and quadrature data, so the 1,810,594 tetrahedra of
  `lobules7.scene.json` would take about 49 GB, more than this machine gives a run, and a coarser
  interior saves only a few percent (the walls hold the tetrahedra).

A 3D run writes `result.zarr` (opened by the [viewer](viewer.md) in 3D or on a slice), the VTU
files of each output time and `summary.json`. On one process the solves of `refinements` 0 are LU
factorizations of the whole mesh, several times slower in 3D than the algebraic multigrid of
several processes, so the examples run under `mpiexec`:

```bash
mpiexec -n 2 --bind-to none target/release/voxstrata run \
    testdata/studies/lobules3d/viewer_example.study.json --out viewer_example --threads 2
mpiexec -n 10 --bind-to none target/release/voxstrata run \
    testdata/studies/lobules3d/spt_capacity.study.json --out spt_capacity --threads 1
uv run scripts/render_vtu.py spt_capacity png --field S --slice z=300
```

## Real-slide fields

`testdata/studies/slide_fields` holds three fields of 500 um of real mouse liver slides (CC BY
4.0, see its README): `000mg_m1` (control), `281mg_m1` and `500mg_m1` (dosed), each a central vein
with portal fields. Their scenes are `polygons` scenes: the tagged polygons of slideviz
(`polygons.geojson`, areas `surviving` and `necrotic`, edge chains such as `portal_wall`,
`central_wall` and `field_cut`), meshed by voxstrata with 5 um triangles at the walls and 20 um far
from them ([Meshing](methods/meshing.md)), and the maps `zonation`, `cyp2e1` and `necrosis`
cropped to the field:

```json
"mesh": {
  "format": "polygons",
  "path": "polygons.geojson",
  "size": {
    "min_um": 5.0,
    "max_um": 20.0,
    "dist_min_um": 10.0,
    "dist_max_um": 200.0,
    "walls": ["portal_wall", "central_wall", "necrosis_border"]
  }
}
```

| Field | Coarse mesh | Quality |
| --- | --- | --- |
| `000mg_m1` | 6,106 triangles, 3,229 vertices | min angle 23.2 deg, SICN min 0.55, edge length / size 0.46 to 1.53 |
| `281mg_m1` | 13,791 triangles, 7,208 vertices | min angle 23.0 deg, SICN min 0.50, edge length / size 0.43 to 1.63 |
| `500mg_m1` | 17,175 triangles, 8,961 vertices | min angle 22.4 deg, SICN min 0.54, edge length / size 0.41 to 1.67 |

The polygons keep edges of one pixel (1.77 um) of the masks; the size is capped at 1.5 times the
length of such a segment around it ([Meshing](methods/meshing.md)), so the fields meet the
quality bounds of the generated lobules
([milestone 4 meshing results](results/2026-11-m4-meshing.md)). The studies are
`m3_real_slide/spt.study.json` on each field, adapted by hand: 24 h, CYP2E1 from the `cyp2e1`
map, pattern 6 where the `necrosis` map is above 0.5, the linear solves to 1e-6 as in the
lobule studies; `spt.study.json` on the engine path, `spt_batched.study.json` on the batched
one.

```bash
target/release/voxstrata mesh testdata/studies/slide_fields/281mg_m1/scene.json --out mesh
target/release/voxstrata run testdata/studies/slide_fields/281mg_m1/spt_batched.study.json --out spt
```

## Vessel trees

`testdata/studies/vessels` holds a block of liver tissue around four vessel trees. The scenes
name `Rectangle_quad_10`, the set of 10: an arterial (A), a portal (P), a draining (V) and a
biliary (B) tree of a synthetic liver of 100 x 100 x 20 mm, 11 terminals per tree, with the
radius, the pressure and the flow of every node in the Arrow files of its `graphs/`
([the vessel files](methods/meshing.md#the-vessel-files)).

| Study | Scene | What it shows |
| --- | --- | --- |
| `vessels/vessels_10.study.json` | `vessels/vessels_10_beads.scene.json`: the vessels carved as lumina, the terminals as beads of 1655.8 um | a tracer carried from the arterial and the portal terminals through the tissue, at the pressures the graphs state |
| `vessels/vessels_10_ged.study.json` | `vessels/vessels_10_ged.scene.json`: no lumen carved, the terminals as beads of 1200 um | gadoxetate (Gd-EOB-DTPA) carried through the tissue and taken up by the hepatocytes, coupled to the liver model `gdeobdtpa_liver.xml` |

Neither runs in the test suite: both are minutes of several processes, and the contract tests
check the documents instead.

### Gadoxetate through the tissue

**The mesh.** The scene prunes at 4500 um, above the thickest vessel of the set (4070 um), so no
lumen is carved at all: what the mesh holds of the trees is the 33 terminals, each a bead whose
surface carries the terminal tag of its tree. The mesher measures the volume the dropped vessels
take and writes it to the `porosity` cell field of `cells.vtu` ([Meshing](methods/meshing.md)),
which is there to be looked at: a study reads its coefficients from the maps of the scene, and a
vessels scene has none, so the block the solver sees is tissue throughout. Carrying the lumen
into the physics means carrying what makes a vessel a vessel, its conductance, which is the well
model the `points` terminals wait for; until then the trees reach the block at their terminals
and nowhere else. `bead_um` is 1200, which is a floor and not the size: a bead is never smaller
than the radius of the terminal it stands on, and 22 of the 33 terminals are thicker than that,
up to 1830.1 um. The size field is 960 um at the beads (the 0.8 of the radius the wall bound
allows) and 6000 um far from them, which gives 553,482 tetrahedra and 103,132 vertices in about
80 s. All 33 terminals carry a face of the mesh.

![The four vessel trees, tubes at the true radius](examples/vessels-ged-trees.png)

![The tissue mesh around the terminal beads, cut at y = 50 mm](examples/vessels-ged-mesh.png)

One pair of terminals is a fault of this set rather than of the scene. An arterial terminal of
1166.9 um and a venous one of 1830.1 um stand 2484 um apart, so the two vessels overlap by 513 um
and their beads are carved as one cavity which carries an arterial terminal face and a venous one
with no tissue between them. The mesher names the pair and says that no `bead_um` opens it. What
it costs the run is [in the runtime results](results/2026-12-vessels-ged-runtime.md); what it
costs the model is a short cut from the artery to the drain at that one place, too local for the
terminal flows to show.

**The flow.** The graphs state both a pressure and a flow at every terminal, and a Darcy block
takes only one of them. The pressures cannot be used as they stand: the arterial terminals sit
within millimetres of the venous ones, so at the stated 26.02 mmHg the artery drives the whole
flow and the portal terminals drain the tissue instead of feeding it (with `k_across` 1 um^2:
0.0077 L/min in at A, 0.0015 L/min out at P, against the 0.35 and 1.0 L/min the graphs state).
The arteriolar resistance between the end of the arterial tree and the tissue is below the
resolution of the trees, and what the tissue sees is the pressure after it, so the study keeps
the portal and the venous pressures of the graphs (8.36 and 4.05 mmHg) and takes the arterial
one from the flows: at 939.7 Pa the arterial share of the flow is 0.26, the share the graphs
state. `k_across` 107.4 um^2 then puts 0.20 L/min through the block, about 1 mL/min/g for its
200 cm^3, and the flows are 0.052 L/min arterial and 0.148 L/min portal.

![The Darcy pressure, with streamlines from the inflow terminals](examples/vessels-ged-flow.png)

**The model.** `testdata/models/gdeobdtpa_liver.xml` is the liver model of the gadoxetate PBPK
model of [pkdb_models](https://github.com/matthiaskoenig/pkdb_models) (`gdeobdtpa`, the
standalone liver model of its zonation work): uptake from the plasma by OATP1B1 and OATP1B3,
export back into the plasma by MRP3 and into the bile by MRP2, which passes on into the
intestinal lumen, and the MRI signal of the tissue. Its `ged_ext` is driven by the field `ged`,
its `Vext` and `Vli` follow the porosity of each element, and its `SI` (the MRI signal) is
written per element beside the states.

**The run.** The blood space starts at the concentration of the inflow (0.5 mM), so the study is
a constant infusion and not a bolus: a front entering a block fed through beads of 1.2 mm has a
Courant number in the hundreds at any step worth taking, and resolving it costs more than the
picture is worth here. What the run shows is the uptake. The hepatocytes fill over minutes, the
blood is drawn down between the terminals as they take it up, and the MRI signal follows the
hepatocytes.

```bash
mpiexec -n 16 target/release/voxstrata run testdata/studies/vessels/vessels_10_ged.study.json \
  --out ged
uv run scripts/render3d.py flow ged figures --mesh ged --name ged
uv run scripts/render3d.py fields ged figures --mesh ged --name ged --cells ged,SI
```

![Gadoxetate in the blood space at t = 60 s, cut at y = 50 mm](examples/vessels-ged-field-60s.png)

![Gadoxetate in the blood space at t = 300 s, cut at y = 50 mm](examples/vessels-ged-field-300s.png)

The field is drawn down furthest in the tissue between the terminals, where the hepatocytes have
taken it up and no inflow has yet replaced it, and it is held at the inflow value of 0.5 mM
around the arterial and portal beads. Its total mass is lowest at about 60 s and climbing again
by 300 s. The MRI signal follows the hepatocytes rather than the blood, so it keeps rising
throughout:

![The MRI signal SI of the tissue at t = 300 s, cut at y = 50 mm](examples/vessels-ged-si-300s.png)

The run also writes `result.zarr`, the `result/4` store, which the
[viewer](viewer.md) opens: in its [3D view](viewer.md#the-3d-view) the block turns, cut by a plane
which moves through it with the terminals' walls tinted, or on the slice of that plane; the time
bar plays the seven output times, and a click on the mesh pins a point and plots its value over
time. The site carries the store of this run:
[the viewer's page of the vessel tree example](viewer/vessels/index.html) opens it on SI at 300 s,
the block cut across z through 12 of the terminal beads
([The vessel tree example](viewer.md#the-vessel-tree-example)). The published store
(voxstrata 0.1.0 at `308f3c983990`) and the figures above (at `5cc006e87da3`, the same values) use
sbmlsim-core 0.80.0, with the original study and all seven output times through 300 s.

The study takes a fixed step of 0.5 s and a `linear_rtol` of 1e-4, both measured rather than
assumed: a step of 0.1 s pays for more steps than it saves in recovered ones, 0.25 s recovers
more often than 0.5 s, and 1.0 s and 2.0 s are not reliably better. The looser linear tolerance
matters most, because `linear_rtol` sets the tolerances of the nonlinear solve and the window of
the positivity clamp as well as the linear solve.

The time integration is BDF2, which is voxstrata's default and, measured against backward Euler on
this study, the better of the two: order 1 takes 17 % more linear solves, 3 % more applications of
the preconditioner, 10 % more arithmetic and 60 % more preconditioner builds. Backward Euler is
asked for with `-ts_bdf_order 1` in `solver.petsc_options`, written without the field's prefix,
which the solver adds itself. Until this branch neither half of that worked: the prefixed form was
dropped in silence, and the bare form ended any study with cells partway through the second split
step. Both defects and the measurement are in
[what the run costs](results/2026-12-vessels-ged-runtime.md).

The cost is not spread evenly over the run. Every step whose solve has to be taken
again falls in the first 5 seconds, where the hepatocytes are empty and take up as fast as they
ever will; after that the field is quasi-steady and a step costs a twentieth of one there.
[What the run costs, and where the cost is](results/2026-12-vessels-ged-runtime.md) has the
measurements and what to try next.

Several processes are not optional at this size. With one, the multigrid of every solve has a
single level whose coarse solve is a direct one, and the first step alone took 709 s and 16 GB;
on several the coarse solve is `PCGAMG`
([the 3D solver results](results/2026-12-lobule-3d-solvers.md)). The scaling past that is poor,
1.34 times from 4 processes to 16 for 553,482 tetrahedra.

### Gadoxetate on the voxel grid

The [voxel simulator](methods/voxel/index.md) runs the same block on a regular grid, on one
process, on the CPU or on a CUDA GPU. Its studies are in `testdata/studies/voxels`, each with the
field of `vessels_10_ged`, from an empty tissue, and a fixed step of 0.25 s, at 400 um (250 x 250 x
50 voxels), and all but `vessels_10_ged_beads_10s` with its output times:

| Study | Scene | What it shows |
| --- | --- | --- |
| `vessels_10_ged_beads.study.json`, `vessels_10_ged_beads_10s.study.json` | `vessels_10_ged_beads.scene.json`: the terminals as beads of 1200 um, the trees not simulated | gadoxetate carried through the tissue for 300 s (the second: its first 10 s), the transport alone |
| `vessels_10_ged_trees.study.json` | `vessels_10_ged_trees.scene.json`: the trees as graphs of vessel pieces, the lumen carved, the terminals as wells of 4000 um | the same through the trees and the tissue, from the roots |
| `vessels_10_ged_beads_cells.study.json`, `vessels_10_ged_trees_cells.study.json` | the scenes above | the transport with the liver model `gdeobdtpa_liver.xml` in every tissue voxel (split step 5 s, `rtol` 1e-4, single precision on a GPU), the MRI of the tissue at 3 T, and the curves of a periportal and a pericentral box |
| `vessels_10_ged_trees_bile.study.json` | the trees scene | the hepatobiliary phase over 1800 s, to see how ged distributes in the tissue (between the blood, the hepatocytes and the bile) under a constant supply: the inflow of the cell studies, 0.5 mM at A's and P's roots throughout, not a bolus; the cell study of the trees with the bile phase at its defaults (the calibrated permeability, [The bile's permeability](methods/voxel/perfusion.md#the-biles-permeability)), the bile field `ged_bile`, the model's variant `gdeobdtpa_liver_bile.xml` linked to both fields (`ged_ext` to `ged`, `ged_bi` to `ged_bile`), the MRI of the agent in the blood, the cells and the bile, and an output every 10 s: `ged`, `ged_bile`, `cells.ged` and `mri` from level 1 at every output time, every image at full resolution at 0, 600, 1200 and 1800 s |

```bash
target/release/voxstrata run testdata/studies/voxels/vessels_10_ged_beads_cells.study.json \
  --out ged-voxels --device cpu
```

The run takes about 170 s with beads (measured 2026-12-07) and 220 s with trees (2026-12-08, the
calibrated perfusion) on 8 CPU threads of an Intel Core i7-12700; without `--device cpu` the run
takes a GPU where one opens. The store `ged-voxels/result.zarr` ([result/5](contracts.md#result5)) holds the blood's concentration,
each stored species of the cells, and the MRI signal per voxel at the seven output times, the MRI
volume at level 2 (1.6 mm voxels), and the curves of the regions every 5 s. The two regions are
boxes, `periportal` of 8 x 8 x 8 mm around the arterial terminal of row 0 of the set's `T.arrow` at
(20, 10, 10) mm and `pericentral` of 7 x 8 x 8 mm (cut at x = 0) around the venous terminal of row
0 at (2.8, 36.5, 11.8) mm, the venous terminal farthest from any inflow, 22 mm from the nearest
arterial or portal one
([Observation](methods/voxel/observation.md#region-curves)). The mean MRI signal of each:

| Time (s) | 0 | 5 | 15 | 30 | 60 | 120 | 300 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| beads, periportal | 0.171 | 0.221 | 0.252 | 0.292 | 0.362 | 0.469 | 0.648 |
| beads, pericentral | 0.171 | 0.171 | 0.179 | 0.197 | 0.233 | 0.298 | 0.441 |
| trees, periportal | 0.171 | 0.283 | 0.303 | 0.329 | 0.373 | 0.441 | 0.556 |
| trees, pericentral | 0.171 | 0.174 | 0.216 | 0.241 | 0.273 | 0.325 | 0.434 |

The concentrations below are the regions' mean concentrations in the blood and in the
hepatocytes of the same runs (`region.<r>.ged.mean.blood` and `.mean.cells` of the totals). The
periportal box stands for zone 1: it brightens at once, its blood at the inflow's 0.5 mM within
seconds (0.47 mM with beads at 5 s; with trees 0.48 mM at 5 s and 0.49 mM from 15 s, the box
circumscribing the terminal's well, a ball of 4 mm radius, and the arterial vessel that feeds the
terminal running through it), and its hepatocytes take up from there. The pericentral box waits
for the blood to cross the tissue, where its blood holds 0.001 mM at 5 s and 0.12 mM at 30 s with
beads (0.0001 and 0.16 mM with trees), and stays darker throughout, its hepatocytes at about half
the periportal ones' gadoxetate at 300 s (0.35 against 0.78 mM with beads, 0.42 against 0.78 mM
with trees). The
MRI follows the hepatocytes, whose relaxivity (14.6 1/(mM s)) is more than twice the blood's
(6.4 at 3 T) and whose share of the voxel is 85 % of its tissue. The test
`the_shipped_cell_studies_run_on_the_cpu_at_1000_um` runs both studies at 1000 um over their
first 30 s and holds the balance and this contrast.

**The variant of the bile phase.** `testdata/models/gdeobdtpa_liver_bile.xml` is the liver model
without the pass-through of the bile into the intestinal lumen (`GEDBIEX`, `ged_lumen` and
`Vlumen` dropped), generated from `gdeobdtpa_liver.xml` by `scripts/models/bile_variant.py`. Its
excreted gadoxetate stays in the bile, which the voxel engine's bile phase carries through the
biliary tree out of the liver: the model of `vessels_10_ged_trees_bile.study.json` ([The
gadoxetate model](methods/voxel/gadoxetate.md)).
