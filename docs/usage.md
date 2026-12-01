# Running a study

`slidesim run` runs one `study/1` end to end: it loads the study and its scene, checks them,
compiles the cell model if the study has one, solves the flow, steps the fields (and the cells)
to every output time and writes the results.

```text
slidesim run <STUDY> --out <DIR> [-- <PETSC OPTIONS>...]
```

```bash
target/debug/slidesim run testdata/studies/tissue_oxygen/study.json --out out
mpiexec -n 2 target/debug/slidesim run testdata/studies/tissue_oxygen/study.json \
  --out out
```

The same command runs on one process or on many under `mpiexec`: the mesh is partitioned over the
processes (PT-Scotch). With fixed time steps and tight settings, the solves of the transport to
1e-12 (`solver.linear_rtol`) and the cells to rtol 1e-12 and atol 1e-16 (rtol 1e-14 for a stiff
model such as SPT, whose step control otherwise decides differently on inputs which differ in the
last digits), every result agrees across 1, 2 and 3 processes within 1e-10 relative, as the tests
check. At the default settings (solves to 1e-10, the cell tolerances of the study) runs agree within
what the tolerances allow: on the generated lobule the fields of 1 and 2 processes differ by 5e-11,
the cells by up to 1.4e-10, and a cell whose step control decides otherwise by its integration error
(4e-10 at a cell rtol of 1e-8). The SPT examples solve the linear systems and the cells to 1e-6 for
speed; how far their runs on different numbers of processes differ is not measured, but it is
bounded by those errors. `slidesim run --help` describes the outputs.

## What a run does

1. Loads the study and the scene, checks that every map the study names is in the scene, and
   checks the `cells` section against the study and the scene. With cells, it translates the
   model to C, compiles it and checks it against the study, all before anything is solved.
2. Loads the mesh, distributed over the processes and refined `mesh.refinements` times, and
   reads the maps over the cells of each process. Tagged polygons and lobules are meshed by
   process 0 first ([Meshing](methods/meshing.md)), and the run prints the quality of the mesh
   in one line; the zonation map of lobules is computed over the cells of each process. A scene
   of dimension 3 (3D lobules, vessel trees or a 3D gmsh mesh) is meshed and loaded as far as
   this, and then the run stops with exit code 1 and the error `meshes of dimension 3 (only
   dimension 2 is supported)`: the solvers are 2D only so far.
3. With `perfusion`: solves the steady Darcy flow once ([Perfusion](methods/perfusion.md)).
4. Steps the fields to each output time of `time.outputs` in turn, the last of which is
   `time.end`: each field alone, or with `cells` all fields and the cells together by the
   driven coupling ([Cell models](methods/cells.md)).
5. At each output time (time 0 before any step) writes every field, and with cells the cells,
   as VTU files and into `result.zarr`; at the end, process 0 writes `summary.json`.

## Outputs

`DIR` is created if missing. The files `<field id>_<index>.vtu`, `cells_<index>.vtu`,
`pressure.vtu` and `velocity.vtu` of an earlier run in `DIR` are removed first, and
`result.zarr` whole; other files stay.

| File | Content |
| --- | --- |
| `<field id>_<index>.vtu` | the field at output time number `<index>` (of `time.outputs`, from 0), point data `<field id>.mM` on the finest mesh level, for ParaView |
| `cells_<index>.vtu` | with cells: cell data of the coarse elements, one array per value: the states of the model (species as concentrations), `cells.outputs` and the parameters of the element (NaN where an element has no cell) |
| `pressure.vtu` | with perfusion: the pressure, point data `pressure.Pa` |
| `velocity.vtu` | with perfusion: the point vectors `velocity` (the conservative velocity the fields are carried by) and `primal_velocity` (`-K grad p / mu`), um/s |
| `summary.json` | per field and output time: norms, amounts and the mass balance; flows, cells and the time per phase |
| `result.zarr` | the store [`result/1`](contracts.md#result1) for viewers (Zarr v3, zstd): the finest mesh, and per output time every field at its vertices and every value of the cells; with `result.raster` in the study also the fields as a raster pyramid |

## result.zarr

Process 0 writes the store as the run goes: the mesh, the output times and empty arrays before
the first output time, then each output time as it is reached, one chunk per array, after which
the root attribute `written` counts it; the last output time sets `complete`. A run which stops
early leaves `complete` false and the output times below `written` readable. The mesh is the
finest level in a form independent of the number of processes (the same arrays from 1, 2 or 3
processes), its vertices numbered as the field values are stored. `study` and `scene` name the
files by their file names. Reading it in Python:

```python
import zarr

root = zarr.open_group("out/result.zarr", mode="r")
meta = root.attrs.asdict()  # ResultMeta: times, written, fields, cell_values, tags
vertices = root["mesh/vertices"][:]  # [V, 2], um
triangles = root["mesh/triangles"][:]  # [N, 3]
S = root["fields/S"][meta["written"] - 1]  # [V], mM, the last output time written
```

With `"result": {"raster": {"um_per_px": 10, "levels": 4}}` in the study (`origin_um` optional)
the store also holds each field sampled on a pixel grid, `raster/<field>/<level>`: `[T, rows, cols]`
f32 in chunks of 256 x 256, level 0 at `um_per_px` over the mesh's bounding box, row 0 at the
smallest y, NaN outside the mesh, each further level the mean of 2 x 2 pixels of the one before.
`meta["raster"]` has the pixel size, the origin and the shape of each level; see
[`result/1`](contracts.md#result1). A viewer overlays it on a slide image of the tissue by the
origin and the pixel size.

```python
level0 = root["raster/S/0"][meta["written"] - 1]  # [rows, cols], mM
```

## summary.json

```text
{"fields": {"<field id>": {
    "times": [...], "l2_norm": [...], "total_mass": [...], "fallbacks": [...],
    "recovered_steps": [...], "shortened_attempts": [...],
    "mass_balance": [null | {
        "storage_rate": ..., "source": ..., "advection_defect": ...,
        "exchange": ..., "positivity": ...,
        "boundary": {"<tag>": {
            "advective": ..., "diffusive": ..., "resupply": ...}}}]}},
 "solver": {"linear_rtol": ...},
 "perfusion": {"tag_flows": {"<tag>": <um^2/s>},
               "pressure_islands": {"count": <n>, "area_um2": <um^2>}},
 "cells": {"count": <n>, "steps": <n>, "rejected": <n>,
           "seconds": {"mean": <s>, "max": <s>}, "attempts": {"mean": ..., "max": ...},
           "split_steps": <n>, "passes": {"total": <n>, "max": <n>}, "halvings": <n>,
           "unconverged": <n>, "guarded": <n>, "clamped_drives": <n>,
           "exchanged": {"<field id>": [...]},
           "amounts": {"<species id>": [...]}},
 "phases": {"setup": ..., "pressure": ..., "transport": ..., "exchange": ...,
            "cells": ..., "output": ...}}
```

`fields`
:   Per output time: the time reached (s), the L2 norm of the field (mM*um) and its amount of
    substance, the integral of the field weighed by the porosity (`total_mass`, mM*um^2), and
    the steps since t = 0 taken again with backward Euler because they left a value below zero
    (`fallbacks`, see [the transport](methods/transport.md); with the driven coupling those of
    passes which were not kept count too), the steps whose nonlinear solve did not converge and
    which were taken again with backward Euler or in shorter steps (`recovered_steps`) and the
    attempts of those in shorter steps (`shortened_attempts`). `mass_balance` is the balance
    over the interval since the output time before, each term its mean rate there (mM*um^2/s;
    `null` at time 0, and at every time if PETSc options chose a time integration other than
    BDF2, such as `-oxygen_ts_type cn`, which the run says in one line):

    \[
    \begin{aligned}
    \text{storage_rate} = {} & \text{source} + \text{exchange} + \text{positivity}
    - \text{advection_defect} \\
    & + \sum_{\text{tags}} \left(\text{advective} + \text{diffusive} + \text{resupply}\right)
    \end{aligned}
    \]

    The inflow through each tag of the boundary is positive into the domain, split into its
    advective and diffusive part; `exchange` is what the cells gave to the field, `positivity`
    what setting the values below zero within the tolerance of the solves to zero added after the
    steps (a step which leaves a value further below zero is taken again with backward Euler, see
    [the transport](methods/transport.md)), `resupply` what the Dirichlet values of a tag
    resupplied when the cells changed the field next to them, and
    `advection_defect` the non-conservation of the velocity (zero for the conservative velocity of
    milestone 3). `storage_rate` is the change of `total_mass` over the interval divided by its
    length, and the terms add up to it exactly, up to the residuals of the solves.

`solver`
:   The relative tolerance of the solves of the transport the run used: `linear_rtol`
    of the study's `solver`, or `-ksp_rtol` of its PETSc options (the loosest of the fields, if
    the options set one per field), or `-snes_rtol`, which sets that of the nonlinear solve of
    each step alone. The residuals of the mass balances scale with it.

`perfusion`
:   With perfusion: the flow through each pressure tag (`tag_flows`, um^2/s, positive into the
    domain), and the pressure islands, the connected parts of the mesh which no pressure tag
    reaches (bounded by walls alone): their pressure is 0 and they have no flow. A run with
    islands says so in one line.

`cells`
:   With cells: their number, the steps and rejected steps of their integrators summed over the
    cells and the run, the time of each process in its cells over the run (`seconds`, s, without
    the wait for the other processes: the mean and the largest over the processes, whose ratio is
    the imbalance of the work of the cells), the step attempts of a process (`attempts`, the mean
    over the processes and the sum of the largest per cell step), and per output time the amount
    each linked field received from the cells since t = 0 (`exchanged`) and the amount of each
    species of the cell compartment in all cells (`amounts`), both in mM*um^2. With the driven
    coupling ([cells](methods/cells.md#driven-coupling)): the split steps of the grid to the outputs
    (`split_steps`, a halved one counted once), the passes over them (`total`) and the most of one
    split step (`max`), the split steps halved because giving their remainder
    back would have taken more than an element holds (`halvings`), those accepted after the budget
    of passes without the fixed point of their coefficients (`unconverged`, their remainder given
    back exactly), the tries which needed passes beyond the budget for a remainder the elements
    can give (`guarded`), and the means of the fields clamped at zero for the drive of the cells
    (`clamped_drives`, a last guard: the transport keeps the fields non-negative, so it stays 0).

`phases`
:   The wall time of process 0 in each phase of the run (s), separated by barriers: `setup` (from
    the start of the process: PETSc, the study, the cell model, the mesh, the maps, the problems),
    `pressure` (the flow), `transport` (the steps of the fields), `exchange` (the means of the
    fields over the cells and the changes given back), `cells` (the steps of the cells) and
    `output` (the files and the summary values).

## Perfusion

A study with a `perfusion` section solves the Darcy flow first (maps named by the study are read
from the scene) and also writes `pressure.vtu` and `velocity.vtu`. `testdata/studies/lobule_toy`
is an example:

```bash
target/debug/slidesim run testdata/studies/lobule_toy/study.json --out out
```

## Cell models

A study with a `cells` section runs an SBML cell model on every coarse element of the mesh (the
mesh before its refinements), coupled to the fields by the driven coupling: per split step
`cells.split_step`, the linked fields step with what the cells exchange as sinks and sources of
each element, the cells follow the blood of their element over the step, the passes repeat until
the two agree, and the rest is given back to the fields exactly. The run also writes
`cells_<index>.vtu`, and `summary.json` gets `cells`.

The model is translated to C and compiled with `$CC` (or `cc`) at the start of the run, and
cached in `$SBMLSIM_C_CACHE` (default `$XDG_CACHE_HOME/sbmlsim/c` or `~/.cache/sbmlsim/c`), so a
second run of the same model starts at once. `testdata/studies/cells_toy` has examples, a linear
model (`cells.study.json`) and the SPT liver cell model with two linked fields
(`spt.study.json`):

```bash
target/debug/slidesim run testdata/studies/cells_toy/spt.study.json --out out
```

`cells.solver` chooses the path: `batched` (the default, the cells of a process as one libCEED
operator) or `engine` (one sbmlsim-core engine instance per cell, for every model sbmlsim-core
handles).

## Meshes

`slidesim mesh` writes the mesh of a `scene/1` and its quality, without a run: the mesh a run
makes of the scene before the refinements of the study. A gmsh mesh is read and converted,
tagged polygons and lobules are meshed ([Meshing](methods/meshing.md)): triangles for a scene of
dimension 2, tetrahedra for one of dimension 3. It runs on one process (under `mpiexec` with more
it is a usage error).

```text
slidesim mesh <SCENE> --out <DIR>
```

```bash
target/debug/slidesim mesh testdata/studies/lobules/scene.json --out mesh
```

```text
mesh: 5902 triangles, 3093 vertices, min angle 25.46 deg, SICN min 0.641 mean 0.960, edge length / size 0.51 to 1.58
```

A scene of 3D lobules (`dimension: 3`, [Lobules in 3D](methods/meshing.md#lobules-in-3d)):

```bash
target/debug/slidesim mesh testdata/studies/lobules3d/small.scene.json --out mesh3d
```

The mesher of 3D lobules prints a line as each of its steps ends (the counts, and the seconds
since it started), then the quality:

```text
meshing: background box: 816 vertices, 2880 tetrahedra (0.0 s)
meshing: adapted: 4881 vertices, 21680 tetrahedra (1.7 s)
meshing: cut 1 of 2: 3057 vertices, 13184 tetrahedra (5.2 s)
meshing: cut 2 of 2: 3964 vertices, 17461 tetrahedra (8.0 s)
meshing: tagged: 3528 boundary faces on 10 surfaces (8.1 s)
meshing: quality: 17461 tetrahedra measured (8.8 s)
mesh: 17461 tetrahedra, 3964 vertices, dihedral angles 19.60 to 153.94 deg, 100.0 % at least 15 deg, wall deviation / tol 0.55, edge length / size 0.16 to 1.55
```

A scene of vessel trees (`dimension: 3`, `format: vessels`) meshes the tissue of a block with the
vessel lumina cut out of it, and tags the terminal bead of each inflow or draining tree:

```bash
target/debug/slidesim mesh testdata/studies/vessels/vessels_10.scene.json --out mesh-vessels
```

Before the lines of the mesher it prints what the vessels cost: how much it carves out, how much
of that is tissue the terminal beads take rather than lumen, how much lumen the radius cutoff
leaves in place, and, per tree, how many terminals it has, how many of them sit on a branch the
cutoff dropped, and how many carry no boundary face of their own because another lumen covers
them, because they reach outside the block, or because another tree's terminal sits at the same
point. After the mesher it prints what the `porosity` field accounts
for against an independent estimate of the same volume, and how many terminals of each tree carry
a face of the mesh.

```text
vessels: 17 segments meshed, 83 pruned by the cutoff (0 of them still thick enough but cut off from the root); 3891 mm^3 carved out, of which 177 mm^3 is tissue the terminal beads take, and a further 2517 mm^3 (0.35 % of the block) of lumen left in place below the cutoff
vessels: tree A: 13 terminals, 13 of them on a branch the cutoff dropped, 4 swallowed by another lumen, 0 reaching outside the block, 12 sharing a point with another tree's
vessels: tree P: 13 terminals, 13 of them on a branch the cutoff dropped, 3 swallowed by another lumen, 0 reaching outside the block, 12 sharing a point with another tree's
vessels: tree V: 13 terminals, 13 of them on a branch the cutoff dropped, 4 swallowed by another lumen, 0 reaching outside the block, 12 sharing a point with another tree's
meshing: background box: 243 vertices, 768 tetrahedra (0.0 s)
meshing: adapted: 6963 vertices, 38177 tetrahedra (1.0 s)
meshing: cut 1 of 2: 32176 vertices, 176755 tetrahedra (7.2 s)
meshing: cut 2 of 2: 121132 vertices, 649771 tetrahedra (58.9 s)
meshing: tagged: 24092 boundary faces on 62 surfaces (59.1 s)
meshing: quality: 649771 tetrahedra measured (60.3 s)
vessels: porosity: 34163 of 649771 tetrahedra hold unmeshed lumen, 2518 mm^3 of the 2517 mm^3 the cutoff dropped
vessels: tree A: 6 of its 13 terminals carry a face of the mesh
vessels: tree P: 6 of its 13 terminals carry a face of the mesh
vessels: tree V: 0 of its 13 terminals carry a face of the mesh, so this tree has no boundary condition at all
mesh: 649771 tetrahedra, 121132 vertices, dihedral angles 0.14 to 166.70 deg, 100.0 % at least 15 deg, wall deviation / tol 0.86, edge length / size 0.00 to 1.34
```

The example scene prunes at 1600 um and meshes every terminal as a bead of 1641.8 um, which costs
about a minute on an idle workstation, 440 MB and 650 thousand tetrahedra, and writes 89 MB into
`DIR`. The mesh is the same every run; the time is not, and repeated runs on the same machine
ranged from 49 to 140 seconds with nothing but the load on it changing. The cutoff is what
buys that: it decides which walls the mesh has to resolve, and the bead radius then decides the
element size floor in place of the thinnest vessel in the file. The same block with no cutoff at
all needs `wall_um` 200, and then it is 8.6 million tetrahedra, 14 minutes and 1.8 GB. What the
cutoff costs in exchange is detail: 83 of the 100 segments are left as tissue, with 2517 mm^3 of
lumen, two fifths of the 6231 mm^3 the trees hold, carried by the `porosity` field rather than
cut out. The beads cost 177 mm^3 of tissue beyond the vessels they stand on, which is what
meshing every terminal at one radius is worth paying.

The last three lines are the ones to read before a study. All 39 terminals are meshed, but only
12 of them carry a face of the mesh, and the hepatic vein has none at all. That is this data, not
this mesh: in `Rectangle_quad_10` the `A`, `P` and `V` trees put 12 of their 13 terminals on the
same 12 points, and the `A` and the `V` of one table row sit at exactly the same point. Three
beads at one point are one sphere, a face takes one tag, and the tie falls to whichever terminal
the table lists first, which for an `A` and a `V` of one row is always the `A`. A transport study
needs terminal points that differ between the trees.

`DIR` is created if missing; the files in it are overwritten. `cells.vtu` is written only
for a mesh which carries a cell field, and `terminals.json` only for a mesh of vessel trees.

| File | Content |
| --- | --- |
| `mesh.json` | 2D: `vertices` (`[x, y]` in um), `triangles` (three vertex indices, counterclockwise), `triangle_tags` (the index of the area tag of each triangle), `edges` (the tagged edges, `[a, b]` with `a < b`, one entry per edge and tag), `edge_tags` (the index of the tag of each), and `tags` (`name`, `value` and `dim`: 2 for an area tag, 1 for an edge tag). 3D: `vertices` (`[x, y, z]`), `tetrahedra` (four vertex indices, positively oriented), `tetrahedron_tags`, `faces` (the tagged boundary faces, `[a, b, c]` ascending, one entry per face and tag), `face_tags`, and `tags` (`dim` 3 for a volume tag, 2 for a face tag) |
| `mesh.vtu` | for ParaView: one cell array per tag of the cells (area tags in 2D, volume tags in 3D), named after it, with the value of the tag in its cells and NaN elsewhere |
| `faces.vtu` | for ParaView: the tagged edges (2D, lines) or faces (3D, triangles) of `mesh.json` on its points (z 0 in 2D), one cell per entry of `edges` or `faces`, and one cell array per edge or face tag, named after it, with the value of the tag in its cells and NaN elsewhere; ASCII. With a threshold on an array ParaView shows the walls of one tag |
| `cells.vtu` | for ParaView: the cells of `mesh.json` with their cell fields, one array per field; a mesh of vessel trees puts `porosity` there, the share of each tetrahedron that is tissue rather than a lumen the radius cutoff left unmeshed. Written only when the mesh carries a field; ASCII |
| `terminals.json` | for a mesh of vessel trees: one row per terminal, with `tree`, `at_um` (the terminal node from the file), `radius_um` and `disc_area_mm2` (the true terminal radius and area), `bead_radius_um` and `bead_area_mm2` (the radius of the bead the mesh carves in its place and the area of the faces it carries), and `unmeshed_branch`. A solver scales the transfer at a terminal by `disc_area_mm2 / bead_area_mm2`; a `bead_area_mm2` of 0 is a terminal with no boundary face at all, swallowed by another lumen or clipped away by the block |
| `quality.json` | 2D: `triangles`, `vertices`, `min_angle_deg`, `min_sicn`, `mean_sicn`. 3D: `tetrahedra`, `vertices`, `min_dihedral_deg`, `max_dihedral_deg`, `min_dihedral_at` (the centroid of the tetrahedron of the smallest dihedral angle), `dihedral_15_share` (the fraction of the dihedral angles of at least 15 degrees), `components` (the pieces of the mesh, 1 for a generated one) and `wall_deviation` (the largest distance of a vertex of a tagged face from its surface, against the surface's tolerance; null for a gmsh mesh), and for a mesh of vessel trees `vessels` (`union_mm3`, the volume of the whole carved void, the lumina and the terminal beads together; `beads_mm3`, how much of that is tissue the beads take beyond the vessels they stand on; `unmeshed_mm3`, the volume of the vessels the radius cutoff pruned; `below_cutoff`, how many segments those are, and `unreachable`, how many of them the cutoff only cut off from their root; and `terminals`, one entry per inflow or draining tree with its `tree`, `listed` (how many terminals its table lists, which is how many beads it has), `unmeshed_branch` (how many of them end a segment the radius cutoff dropped), `with_face` (how many carry a face of the mesh, which is how many of them are a boundary condition the run actually has), `swallowed`, `clipped` and `coincident`), which is absent for every other mesh. Both: `edge_ratio`, the smallest and largest ratio of an edge length to the size field (null for a gmsh mesh) |

## In the browser

The browser build runs a study in a page, a worker or Node: `wasm/js/slidesim.mjs`, the live API
declared in `wasm/js/slidesim.d.ts` ([Contracts](contracts.md#live-api)), over `slidesim.wasm`
and sbmlsim-core's `compiler.wasm` and `mathlib.wasm` (`scripts/wasm/build.sh`; its
`compile.mjs` and `kernel.mjs` beside the glue in `sbmlsim-core/`). The scene's mesh is generated
(`lobules`) or given as the `mesh.json` of `slidesim mesh`; the cells run on the batched path. The
[lobule demo](demo.md) is a page built on it.

```js
import { createSimulation, lobuleScene } from "./slidesim.mjs";

const scene = lobuleScene({ rings: 0 }, {
  centre: "central_wall", corner: "portal_wall", outer: "field_cut",
  area: "tissue", zonation: "zonation",
});
const sim = await createSimulation({
  slidesim: await (await fetch("slidesim.wasm")).arrayBuffer(),
  compiler: await (await fetch("compiler.wasm")).arrayBuffer(),
  mathlib: await (await fetch("mathlib.wasm")).arrayBuffer(),
  sbml: await (await fetch("spt_liver_cell.xml")).text(),
  scene,
  study, // a study/1 document, its tags those of the scene
});
console.log(sim.log()); // mesh: ... triangles, min angle ...
do {
  const S = sim.field("S"); // [V] at sim.time, on sim.mesh.vertices
} while (sim.step() !== null);
console.log(sim.summary().fields.S.total_mass);
sim.free();
```

`createSimulation` resolves at output index 0 (time 0); each `step()` advances to the next output
time and returns its index, `null` at the end. Errors of slidesim are thrown as an `Error` with
its message, and the simulation goes on. A trap of the module (a panic, an allocation of Rust or
libCEED past the memory) is an `Error` too, after which that simulation is unusable.
`memory: { maximumPages }` caps the memory of a simulation; past it, the `Error` names the cap,
whether it is an error (PETSc's allocation) or a trap. Compile `slidesim.wasm` once
(`WebAssembly.compile`) and pass the module to create many simulations, capped or not. A step
blocks its thread, so a page runs the simulation in a worker, as the demo does.

On a cross-origin isolated page that worker can run the cells on all cores with a kernel pool,
created once and kept across simulations (the transport stays on the worker's thread):

```js
import { createKernelPool, createSimulation } from "./slidesim.mjs";

// A pool needs isolation and at least one kernel worker beside this one.
const pool = crossOriginIsolated && navigator.hardwareConcurrency > 1
  ? await createKernelPool({
      workers: navigator.hardwareConcurrency - 1, // this worker computes too
      spawn: () => new Worker(new URL("./kernel-worker.mjs", import.meta.url), { type: "module" }),
    })
  : null;
const sim = await createSimulation({ ...inputs, pool }); // null: on this thread alone
```

The results are bitwise those without a pool. A page served without the headers of isolation
(COOP `same-origin`, COEP `require-corp`) can add them with a service worker of its own, as the
demo does ([On all cores](demo.md#on-all-cores)).

## PETSc options

PETSc options follow `--` and go to PETSc's options database. The solvers of a field take the
prefix `<field id>_`:

| Option | Effect |
| --- | --- |
| `-oxygen_ts_monitor` | the time steps of the field `oxygen` |
| `-oxygen_snes_monitor` | the residuals of the nonlinear solves of its steps |
| `-oxygen_ksp_monitor` | the residuals of its linear solves |
| `-oxygen_ksp_rtol 1e-8` | the relative tolerance of the solves of its steps (their nonlinear residual; the linear solves inside take the tolerance of Eisenstat and Walker) |
| `-log_view` | PETSc's profile of the run, at its end |

```bash
target/debug/slidesim run testdata/studies/tissue_oxygen/study.json --out out \
  -- -oxygen_ts_monitor
```

Precedence of the options, lowest first: slidesim's defaults (`-ksp_rtol` of
`solver.linear_rtol`, 1e-10 unless the study sets it, and solvers which do not converge are
errors), `solver.petsc_options` of the study, the options after `--`.
