# Running a study

`slidesim run` runs one `study/1` end to end: it loads the study and its scene, checks them,
compiles the cell model if the study has one, solves the flow, steps the fields (and the cells)
to every output time and writes the results.

```text
slidesim run <STUDY> --out <DIR> [--threads <N>] [-- <PETSC OPTIONS>...]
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
   in one line; the zonation map of lobules is computed over the cells of each process.
3. With `perfusion`: solves the steady Darcy flow once ([Perfusion](methods/perfusion.md)), on
   triangles in 2D and on tetrahedra in 3D (3D lobules or a 3D gmsh mesh).
4. Steps the fields to each output time of `time.outputs` in turn, the last of which is
   `time.end`: each field alone, or with `cells` all fields and the cells together by the
   driven coupling ([Cell models](methods/cells.md)).
5. At each output time (time 0 before any step) writes every field, and with cells the cells, as VTU
   files and into `result.zarr`; at the end, process 0 writes `summary.json`. A run on a 3D mesh
   writes the fields (and the cells) at each output time as VTU files of tetrahedra and into
   `result.zarr` of dimension 3 (the tetrahedra and the tagged faces of the walls, which the
   viewer shows on a slice: [3D results](viewer.md#3d-results)) and, with perfusion,
   `pressure.vtu` and `velocity.vtu` (vectors of three components); without perfusion the same
   without those two. Its `summary.json` has the units of a volume (mM*um^3 for amounts, um^3/s
   for flows, see [summary.json](contracts.md#summaryjson)). `result.raster` is refused with a 3D
   scene.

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
| `result.zarr` | the store [`result/2`](contracts.md#result2) for viewers (Zarr v3, zstd): the finest mesh (triangles or tetrahedra, its tagged cells and facets), and per output time every field at its vertices, every value of the cells and the range of each; with `result.raster` in the study (2D only) also the fields as a raster pyramid |

## result.zarr

Process 0 writes the store as the run goes: the mesh, the output times and empty arrays before
the first output time, then each output time as it is reached, one chunk per array, after which
the root attribute `written` counts it; the last output time sets `complete`. A run which stops
early leaves `complete` false and the output times below `written` readable. The mesh is the
finest level in a form independent of the number of processes (the same arrays from 1, 2 or 3
processes), its vertices numbered as the field values are stored. `study` and `scene` name the
files by their file names. Beside each field and cell value the store holds its range per output
time (`extents/fields/<id>`, `extents/cells/<value>`: the smallest and the largest value), so a
viewer scales its colours over all times without reading every one. A store of `result/1` (2D
only, written before 3D results) is not read: rerun the study. Reading it in Python:

```python
import zarr

root = zarr.open_group("out/result.zarr", mode="r")
meta = root.attrs.asdict()  # ResultMeta: dimension, times, written, fields, cell_values, tags
d = meta["dimension"]  # 2 or 3
vertices = root["mesh/vertices"][:]  # [V, d], um
cells = root["mesh/cells"][:]  # [N, d + 1]: triangles or tetrahedra
S = root["fields/S"][meta["written"] - 1]  # [V], mM, the last output time written
low, high = root["extents/fields/S"][meta["written"] - 1]  # its range
```

With `"result": {"raster": {"um_per_px": 10, "levels": 4}}` in the study (`origin_um` optional)
the store also holds each field sampled on a pixel grid, `raster/<field>/<level>`: `[T, rows, cols]`
f32 in chunks of 256 x 256, level 0 at `um_per_px` over the mesh's bounding box, row 0 at the
smallest y, NaN outside the mesh, each further level the mean of 2 x 2 pixels of the one before.
`meta["raster"]` has the pixel size, the origin and the shape of each level; see
[`result/2`](contracts.md#result2). A viewer overlays it on a slide image of the tissue by the
origin and the pixel size.

```python
level0 = root["raster/S/0"][meta["written"] - 1]  # [rows, cols], mM
```

## summary.json

```text
{"fields": {"<field id>": {
    "times": [...], "l2_norm": [...], "total_mass": [...], "fallbacks": [...],
    "recovered_steps": [...], "shortened_attempts": [...],
    "preconditioner_builds": {"initial": <n>, "out_of_range": <n>,
                              "repeated_shift": <n>, "sink": <n>},
    "mass_balance": [null | {
        "storage_rate": ..., "source": ..., "advection_defect": ...,
        "exchange": ..., "positivity": ...,
        "boundary": {"<tag>": {
            "advective": ..., "diffusive": ..., "resupply": ...}}}]}},
 "solver": {"linear_rtol": ...},
 "threads": {"count": <n>, "source": "cli" | "env" | "default"},
 "partition": {"partitioner": "ptscotch", "imbalance": {"owned_vertices": ..., "halo": ...}},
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
    attempts of those in shorter steps (`shortened_attempts`). `preconditioner_builds` counts the
    builds of the field's multigrid preconditioner since t = 0 by their reason, at the last
    output time: the first (`initial`), the diagonal of the Jacobian beyond the factor 2 of the
    one it was built for (`out_of_range`), a new shift at two stages in a row (`repeated_shift`)
    and a new sink of the cells at two stages in a row, beyond the factor 1.25 (`sink`; see
    [the transport](methods/transport.md)); all zero when PETSc options choose another
    preconditioner. `mass_balance` is the balance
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

`threads`
:   The threads of process 0, its own included (`count`), and where their number came from
    (`source`): `cli` (`--threads`), `env` (`SLIDESIM_THREADS`) or `default` (see
    [Threads](#threads)). The results do not depend on it.

`partition`
:   How the mesh is split over the processes: the type of PETSc's partitioner which distributed
    it (`partitioner`: `ptscotch` where PETSc has PT-Scotch, else `simple`, unless
    `-petscpartitioner_type` selects another), and the imbalance of the processes (`imbalance`,
    the most over the fewest of a process) in the vertices of the finest level each owns
    (`owned_vertices`) and in its halo (`halo`, the vertices it exchanges with the others in a
    scatter of a vector); 1 on one process, `null` where a process has none and another some. The
    results depend on the partition, so on the number of processes, never on the threads.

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
    `output` (the files and the summary values). The stepping time, which the threads and the
    processes speed up, is `transport`, `exchange` and `cells`; `setup` (with the meshing) and
    `pressure` run on one thread of each process
    ([parallel](results/2026-11-parallel.md#the-serial-parts)).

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
meshing: adapted: 4881 vertices, 21680 tetrahedra (0.9 s)
meshing: cut 1 of 2: 3057 vertices, 13184 tetrahedra (2.6 s)
meshing: cut 2 of 2: 3964 vertices, 17461 tetrahedra (4.0 s)
meshing: optimized: 4163 vertices, 18402 tetrahedra (4.8 s)
meshing: tagged: 3734 boundary faces on 10 surfaces (4.8 s)
meshing: quality: 18402 tetrahedra measured (4.8 s)
mesh: 18402 tetrahedra, 4163 vertices, dihedral angles 18.32 to 146.76 deg, 100.0 % at least 15 deg, wall deviation / tol 0.55, edge length / size 0.13 to 1.49
```

`DIR` is created if missing; the four files in it are overwritten.

| File | Content |
| --- | --- |
| `mesh.json` | 2D: `vertices` (`[x, y]` in um), `triangles` (three vertex indices, counterclockwise), `triangle_tags` (the index of the area tag of each triangle), `edges` (the tagged edges, `[a, b]` with `a < b`, one entry per edge and tag), `edge_tags` (the index of the tag of each), and `tags` (`name`, `value` and `dim`: 2 for an area tag, 1 for an edge tag). 3D: `vertices` (`[x, y, z]`), `tetrahedra` (four vertex indices, positively oriented), `tetrahedron_tags`, `faces` (the tagged boundary faces, `[a, b, c]` ascending, one entry per face and tag), `face_tags`, and `tags` (`dim` 3 for a volume tag, 2 for a face tag) |
| `mesh.vtu` | for ParaView: one cell array per tag of the cells (area tags in 2D, volume tags in 3D), named after it, with the value of the tag in its cells and NaN elsewhere |
| `faces.vtu` | for ParaView: the tagged edges (2D, lines) or faces (3D, triangles) of `mesh.json` on its points (z 0 in 2D), one cell per entry of `edges` or `faces`, and one cell array per edge or face tag, named after it, with the value of the tag in its cells and NaN elsewhere; ASCII. With a threshold on an array ParaView shows the walls of one tag |
| `quality.json` | 2D: `triangles`, `vertices`, `min_angle_deg`, `min_sicn`, `mean_sicn`. 3D: `tetrahedra`, `vertices`, `min_dihedral_deg`, `max_dihedral_deg`, `min_dihedral_at` (the centroid of the tetrahedron of the smallest dihedral angle), `dihedral_15_share` (the fraction of the dihedral angles of at least 15 degrees), `components` (the pieces of the mesh, 1 for a generated one) and `wall_deviation` (the largest distance of a vertex of a tagged face from its surface, against the surface's tolerance; null for a gmsh mesh). Both: `edge_ratio`, the smallest and largest ratio of an edge length to the size field (null for a gmsh mesh) |

## In the browser

The browser build runs a study in a page, a worker or Node: `wasm/js/slidesim.mjs`, the live API
declared in `wasm/js/slidesim.d.ts` ([Contracts](contracts.md#live-api)), over `slidesim.wasm` and
sbmlsim-core's `compiler.wasm` and `mathlib.wasm` (`scripts/wasm/build.sh`; its `compile.mjs` and
`kernel.mjs` beside the glue in `sbmlsim-core/`). The scene's mesh is generated (`lobules`, in 2D or
3D, the tetrahedra of a 3D lobule bit for bit those of the native build) or given as the `mesh.json`
of `slidesim mesh`; the cells run on the batched path. The [lobule demo](demo.md) is a page built on
it. A 3D run needs memory: the demo's slab of 32,035 tetrahedra takes 1.8 GiB with two fields and
the cells, its slab of 63,974 about 3.6 GiB, of the 4 GiB a wasm32 memory can have.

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
`memory: { maximumPages }` caps the memory of a simulation (at most 65536 pages, 4 GiB); past it,
the `Error` names the cap, whether it is an error (PETSc's or Mmg's allocation) or a trap. Without
it the engine's limit holds: a browser which refuses to grow the memory that far gives an
out-of-memory `Error` too. Compile `slidesim.wasm` once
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

## Threads

Each process runs on a pool of threads, its own thread among them, started once at the start of
the run. Their number per process is `--threads N`, else the environment variable
`SLIDESIM_THREADS`, else the default: the CPUs the process may run on (its affinity mask, or the
CPU quota of its cgroup where that is lower, as in a container), divided between the processes of
its node when their masks overlap, as under an `mpiexec` which does not bind its processes or a
`taskset` around all of them, and all of them when each process is bound to CPUs of its own. With
10 CPUs and 4 processes on them, 2 threads each:

```bash
# 2 threads per process: Open MPI told not to bind (MPICH's mpiexec does not bind by default)
taskset -c 0-9 mpiexec -n 4 --bind-to none target/debug/slidesim run \
  testdata/studies/lobules/spt.study.json --out out
target/debug/slidesim run testdata/studies/lobules/spt.study.json --out out --threads 4
```

Bind each process to CPUs of its own, as many as its threads, ideally one hardware thread per
physical core: threads which share a core, or a pool on fewer CPUs than threads, run slower.
Open MPI binds each process to one core by default with up to 2 processes (to a socket with
more), so give it `--bind-to none` and bind the processes yourself, or `--map-by
ppr:<processes>:node:PE=<threads> --bind-to core`; `scripts/bench/scaling.sh` binds each process
by its rank with `taskset` ([development](development.md#the-scaling-study-on-a-large-machine)).

PETSc runs on the thread of the process alone; the other threads run the loops of slidesim
between its calls. The results are the same, byte for byte, on any number of threads, and
`summary.json` records the threads (`threads`). At a fixed number of processes they are the same
from run to run too: on several processes the algebraic multigrid of the coarse solves makes its
coarser operators with PETSc's algorithm `allatonce` (`-matptap_via allatonce`), which sums in a
fixed order where PETSc's default sums in the order the processes' messages arrive. A
`-matptap_via` of the command line overrides it, and with it this.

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
