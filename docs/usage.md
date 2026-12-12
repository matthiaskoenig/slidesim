# Running a study

`voxstrata run` runs one `study/1` end to end: it loads the study and its scene, checks them,
compiles the cell model if the study has one, solves the flow, steps the fields (and the cells)
to every output time and writes the results.

```text
voxstrata run <STUDY> --out <DIR> [--threads <N>] [--engine fem|voxel] [--voxel-um <UM>]
             [--device <DEVICE>] [--no-vtu] [--no-zarr] [-- <PETSC OPTIONS>...]
```

```bash
target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json --out out
mpiexec -n 2 target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json \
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
bounded by those errors. `voxstrata run --help` describes the outputs.

A study whose scene is a voxel grid (`mesh.format` `voxels`), or which has a `voxel` section,
runs on the voxel engine instead, see [The voxel engine](#the-voxel-engine); `--device` is for
it alone. `--engine` names the engine, `fem` (the finite elements) or `voxel`; by default the
study's own. With `--engine voxel --voxel-um UM` a lobule study of the finite elements runs on the
voxel engine, mapped to voxels of `UM` um ([Lobules on the voxel engine](#lobules-on-the-voxel-engine)).

## What a run does

1. Loads the study and the scene, checks that every map the study names is in the scene, and
   checks the `cells` section against the study and the scene. With cells, it translates the
   model to C, compiles it and checks it against the study, all before anything is solved.
2. Loads the mesh, distributed over the processes and refined `mesh.refinements` times, and
   reads the maps over the cells of each process. Tagged polygons and lobules are meshed by
   process 0 first ([Meshing](methods/meshing.md)), and the run prints the quality of the mesh
   in one line; the zonation map of lobules is computed over the cells of each process.
3. With `perfusion`: solves the steady Darcy flow once ([Perfusion](methods/perfusion.md)), on
   triangles in 2D and on tetrahedra in 3D (3D lobules, vessel trees or a 3D gmsh mesh).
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
| `result.zarr` | the store [`result/4`](contracts.md#result4) for viewers (Zarr v3, zstd): the finest mesh (triangles or tetrahedra, its tagged cells and facets), and per output time every field at its vertices, every value of the cells and the range of each; with `result.raster` in the study (2D only) also the fields as a raster pyramid |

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
[`result/4`](contracts.md#result4). A viewer overlays it on a slide image of the tissue by the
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
    (`source`): `cli` (`--threads`), `env` (`VOXSTRATA_THREADS`) or `default` (see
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
target/debug/voxstrata run testdata/studies/lobule_toy/study.json --out out
```

## The voxel engine

A study of a [`voxels` scene](contracts.md#mesh-sources) runs on the voxel engine
([The voxel simulator](methods/voxel/index.md)): on one process, without PETSc, which it neither
initializes nor reads options of, on a CUDA GPU or on the CPU.

```text
voxstrata run <STUDY> --out <DIR> [--threads <N>] [--device auto|cpu|cuda]
```

```bash
# The first 10 s of set 10 in the beads mode: about 6 s on 8 CPU threads, 1 s on an RTX 4090.
target/release/voxstrata run testdata/studies/voxels/vessels_10_ged_beads_10s.study.json \
  --out out --device cpu
# The whole 300 s: about 100 s on 8 CPU threads, 9 s on an RTX 4090 (--device cuda).
target/release/voxstrata run testdata/studies/voxels/vessels_10_ged_beads.study.json \
  --out out --device cpu
```

The times above were measured on 2026-12-06 with a release build, on 8 threads of an AMD EPYC 7763
and on one RTX 4090 with 32 host threads (set 10 at 400 um, 3.1e6 voxels, 1200 steps of 0.25 s); the
trees study takes about 140 s on the CPU and 13 s on the GPU. The run tells its progress on stderr,
a line at the start of each phase and, during a field's transport, at each output time and at most
every 30 s between them: the simulated time, the steps, the wall time of the steps and, from their
rate so far, the wall time left.

```text
voxstrata: voxel run: setup
voxstrata: voxel run: perfusion
voxstrata: voxel run: properties
voxstrata: voxel run: transport of ged: plan
voxstrata: voxel run: transport of ged: steps
voxstrata: voxel run: transport of ged: 0.000 s of 10.000 s, 0 steps, 0.0 s elapsed
voxstrata: voxel run: transport of ged: 5.000 s of 10.000 s, 20 steps, 1.6 s elapsed, about 1.6 s left
voxstrata: voxel run: transport of ged: 10.000 s of 10.000 s, 40 steps, 3.3 s elapsed, about 0.0 s left
voxstrata: voxel run: totals
```

- `--device`: `auto` (the default) runs on CUDA device 0 where one opens and else on the CPU,
  saying why on stderr; an error on a device that opened (too little device memory, a kernel
  NVRTC cannot compile) fails the run, and the run's last line suggests `--device cpu`. `cuda`
  fails without a device; `cpu` runs the double precision reference. The study's
  `voxel.precision` (single by default) is the precision on the GPU.
- `--threads` (else `VOXSTRATA_THREADS`, else the CPUs of the process) is the number of host
  threads: the whole solve on the CPU, the assembly and the store with a GPU. The results do not
  depend on it.
- PETSc options, `--no-vtu` and `--no-zarr` are refused, as is a run under `mpiexec` on more than
  one process; a study of the finite elements refuses `--device`.

The study and its scene are checked first, and their own errors reported before anything else ([The
voxel engine](contracts.md#the-voxel-engine)), then a grid the host has too little memory for is
refused; only then does the run read the vessel set and replace the outputs of an earlier run in
`DIR`, `result.zarr` and `summary.json`. It solves the steady perfusion, then transports each field
of the study through it from time 0 to `time.end` on the same device in steps of `time.dt`
([Transport](methods/voxel/transport.md#in-a-run)). Each step is an implicit sweep over the
wavefronts of the flows' upwind graph, then one backward Euler step of the diffusion solved by the
conjugate gradient (preconditioned by the diagonal where the diffusion number `dt max D / S` is at
most 1, as for the vessel sets at their step, else by a V-cycle of the tissue multigrid): both take
any step. The shipped voxel studies step with 0.25 s, at which the amounts of set 10
stay within 3 % of a run at a 16th of the step. The transport stops at every output and curve time:
whole steps, then the rest in one step, or in two equal ones where it is one to two steps. It writes
the store [`result/5`](contracts.md#result5) (the tissue's pressure, the voxels' lumen and tissue
fractions, with beads the bead of each voxel, each field's concentration in the blood at every
output time, the vessel pieces with their flow and the fields' lumen concentrations, and the totals
at every output time and every `voxel.curve_dt`: the amounts, the inflow and outflow per tag and the
balance) and the summary [`voxel-summary/2`](contracts.md#voxel-summary2). It prints the solve's
iterations, residual and imbalance, the device and the threads in one line, and a line per field
with its steps, the step and its implicit diffusion (the diffusion number, the iterations of a
step at most and their mean, the preconditioner), the depth of its sweep (its wavefronts, `with the
trees apart` where the sweep takes the inflow trees' nodes first, the tissue, then the draining
trees' nodes, on the CPU and on a GPU alike, and `in one chain` where it takes them in one chain
with the tissue, the fallback for a perfusion with draining terminals ([The trees and the
chain](methods/voxel/transport.md#the-trees-and-the-chain)); on a GPU in the trees mode with the
way the sweep came by the well links, `(well links from their table)` wherever the run with their
compact table leaves a tenth of the card free or takes no more than with the bins, else `(well
links from the bins)`, walking the bins of the wells' balls at each use, fewer bytes and a slower
step), the Courant number of the step (which the sweep allows at any value) and the balance
residual, here of the shipped trees study (`vessels_10_ged_trees.study.json`) on the CPU:

```text
transport of ged: 1200 steps of 2.500e-1 s (diffusion number 4.442e-3, 3 iterations at most, 2.4 mean (jacobi)), sweep depth 2924 with the trees apart, Courant number 1.355e2, balance residual 1.016e-15
```

### Lobules on the voxel engine

A study of ideal lobules (a scene of `mesh.format` `lobules`) for the finite elements runs on the
voxel engine as it is, mapped to a voxel grid of the edge `--voxel-um`
([Lobules on the voxel engine](contracts.md#lobules-on-the-voxel-engine)):

```bash
# The SPT model on the 2D lobule at 10 um (57 x 65 x 1 voxels) on the CPU.
target/release/voxstrata run testdata/studies/lobules/spt_batched.study.json \
  --out out --engine voxel --voxel-um 10 --device cpu
```

Before the run it prints what the voxel engine runs otherwise than the finite elements, each with
its key, what either engine runs and why (its `summary.json` keeps them, `mapping`):

```text
the voxel engine runs the study mapped to voxels of 10 um, 5 differences from the finite elements:
  perfusion: the finite elements anisotropic: k_along 0.0156 um^2 along the gradient of the map 'zonation', k_across 0.0175 um^2 across it; the voxel engine isotropic: k_across 0.0175 um^2 in every direction
    why: the voxel engine's permeability is isotropic: a tensor on a voxel grid needs a wider stencil, whose face flows no longer follow one pressure order, which its upwind sweep relies on; k_along differs from k_across by 11 %, and run beside the voxel engine the finite elements take the isotropic variant
  mesh: the finite elements triangles of 5 um at the vein walls to 20 um in the interior, 1 uniform refinement; the voxel engine a grid of voxels of 10 um, one voxel thick, each holding its tissue fraction; its amounts and flows are those of a layer 10 um thick (mM um^3, um^3/s): over 10 they are the finite elements' per um (mM um^2, um^2/s)
    why: ...
  cells.solver: ...
  cells.outputs: ...
  solver: ...
perfusion: 11 iterations, residual 1.747e-12, imbalance 4.489e-13 (tolerance 1.000e-10); cpu in double precision, 4 threads
```

The lobule is voxelized at that edge (a 2D lobule one voxel thick), its portal veins held at
their pressure and the fields' concentrations, its central veins at theirs; the cells' tables
over the zonation take each voxel's own value. The store has the properties `held_tag` (the
portal and the central walls) and `zonation` and no vessels; the totals count what enters at the
portal walls and leaves at the central ones (`<id>.inflow.portal_wall`,
`<id>.outflow.central_wall`). A 2D lobule's totals and flows are those of its layer one voxel
thick (mM*um^3, um^3/s): divided by `--voxel-um` they are the finite elements' per um of
thickness (mM*um^2, um^2/s). `--engine voxel` without `--voxel-um` on such a study, `--voxel-um`
without `--engine voxel` or on a study of the voxel engine, and `--engine fem` on a study of the
voxel engine are refused, each with its reason. A study written for the voxel engine (with a
`voxel` section that gives `voxel.voxel_um`) runs without these options.

A study with `bile` (the trees mode) solves the bile's flow through the tissue to the biliary tree
B after the blood's, with the hepatocytes' secretion its source and the blood's matching sink
([The gadoxetate model](methods/voxel/gadoxetate.md#the-bile-phase)). A field with `phase` `bile`
(such as `ged_bile`) is transported in the bile: its concentration in the store is that in the
bile, its totals are `<id>.amount.bile` and `<id>.amount.lumen` (B's lumen), and its one boundary
is `B_root`, whose `<id>.outflow.B_root` is the excreted amount. The vessel pieces of the store
are the blood's and then B's, each field's lumen concentration NaN in the other phase's pieces.
The summary's perfusion gets `B_root` after the blood's roots, `bile` (the bile's solve, the
secretion, the tissue that does not secrete, the highest bile pressure and B's terminals' flows)
and `fluid`, the balance \(Q_A + Q_P = Q_V + Q_B\) with its `residual` and its bound `tolerance`,
the two solves' imbalance tolerances relative to \(Q_A + Q_P\) (the bile's, relative to the
secretion, scaled by the secretion's share of it); `phases.bile` is the bile's solve's time, and
each field's `transport` names its `phase`. The run prints two lines more:

```text
bile: 8 iterations, residual 3.138e-12, imbalance 3.478e-11 (tolerance 1.000e-10); secretion 9.013867e8 um^3/s, highest pressure 2001.0 Pa, 0.000e0 um^3 of tissue without secretion
fluid: A + P 3.015484e12, V 3.014583e12, B 9.013867e8 um^3/s, residual -6.443e-10 (tolerance 4.133e-9)
```

(set 10 at 1000 um on 4 CPU threads, the bile's defaults, `B_root` at 400 Pa: the highest bile
pressure is the 2 kPa the permeability `bile.k` is calibrated for, [The bile's
permeability](methods/voxel/perfusion.md#the-biles-permeability)). The cells link one species to
a field of each phase, and the observation counts the agent in both
([The gadoxetate model](methods/voxel/gadoxetate.md#the-bile-phase)). The shipped study of the
hepatobiliary phase, `testdata/studies/voxels/vessels_10_ged_trees_bile.study.json`, runs the
cell study of the trees with the bile phase over 1800 s, with an output every 10 s ([Example
studies](examples.md#gadoxetate-on-the-voxel-grid)). Its runs on sets 10, 100 and 1000 at 100 um and
on set 10 at 200 um ([The hepatobiliary runs](methods/voxel/gadoxetate.md#the-hepatobiliary-runs))
excrete 4.4 to 4.5 % of the net uptake into the bile's outflow by 1800 s (0.72 to 0.75 % of the
inflow), while the hepatocytes hold 85 to 86 % and the bile 5 %; set 10 at 100 um takes 34 min on
an A100 80 GB, set 1000 45 min. The study's images, `ged`, `ged_bile`, `cells.ged` and `mri` from
level 1 at every output time and every image from level 0 at four times, write 9 GB at 200 um; at
100 um they would write some 65 GB, so the runs there write the four images from level 2 every 10
s, from level 1 every 60 s and every image from level 0 at 0 and 1800 s
(`scripts/slurm/bile_100um.study.json`, 20 GB, [Store](methods/voxel/store.md#the-pyramids)). Its
observation's line counts the voxels of each phase's lumen map (at 400 um):

```text
observation: 3 regions (all, periportal, pericentral), MRI at level 2, blood's lumen 228042 voxels, 0 unreached, bile's lumen 1604 voxels, 0 unreached
```

A study with `cells` couples the species of its cell model that `cells.species` links, each to a
field of its own (the SPT model's `S_ext` to `S` and `P_ext` to `P`): every tissue voxel holds a
cell, which exchanges with the fields in the voxel's blood (and bile) by Strang splitting (half a
split step `cells.split_step` of the transport, the cells over the whole split step by Rodas3,
the other half), on the run's device: on a GPU a thread per tissue voxel in the study's
precision, on the CPU in double ([Cells](methods/voxel/cells.md)). The field whose link closes a
conservation law of the model gets its amount in the cells (`<id>.amount.cells`) and a balance
counting the law's other fields, each species gets its amount in the cells
(`cells.<state>.amount`), the summary gets `cells`, and the run prints a line of the cells, naming
the linked fields:

```text
cells of ged: 12 split steps of at most 5.000e0 s, 7716 steps accepted and 0 rejected (rtol 1.0e-6), largest projection 2.220e-16
```

The voxel engine compiles the cell model at the start of the run, before the perfusion is solved:
on the CPU as C++17 with `$CXX -x c++ -std=c++17` (or `c++`), cached as below; on a GPU with NVRTC,
the model and its coupling in one program, its PTX cached in `$XDG_CACHE_HOME/voxstrata/nvrtc` (or
`~/.cache/voxstrata/nvrtc`) as the engine's other kernels. The store gets an image per species state
the cells store (`cells.<state>`), its concentration in its compartment at every output time.

A study with `voxel.regions`, `voxel.mri` or `voxel.ct` observes the run
([Observation](methods/voxel/observation.md)): at every curve and output time the totals get, per
region (`all`, the whole grid, first) and field, the amounts and the mean concentrations in the
blood, the lumen and the cells, the mean MRI signal and the mean attenuation (`region.<r>.*`); at
every output time the store gets the images `mri` and `ct`, level `voxel.mri.level` of `mri` the
MRI volume (the root attribute `mri_level`), and the summary gets `observation`. The two cell
studies of set 10 run the gadoxetate model in every tissue voxel with the MRI at 3 T and the
curves of a periportal and a pericentral box:

```bash
# Set 10 at 400 um with beads for 300 s: about 170 s on 8 CPU threads of an Intel Core i7-12700
# (the trees study about 180 s).
target/release/voxstrata run testdata/studies/voxels/vessels_10_ged_beads_cells.study.json \
  --out out --device cpu
```

On one RTX 4090 with 32 host threads (measured on 2026-12-07 with a release build, in single
precision, in one session on an idle card) the two studies at 100 um (2e8 voxels, 1200 steps of
0.25 s, 60 split steps of 5 s, seven output times and 61 curve times) take 138 s with beads and
151 s with trees, 26.5 s and 25.9 s more than the field alone with the same curve times
(`voxel.curve_dt` 5 s: 111.5 s and 125.2 s; the shipped transport studies, with curves every
second, take 117 s and 129 s): the cells' split steps take 5.0 and 4.6 s, the observation 6.9 and
8.1 s (its setup 0.2 and 1.6 s, the curves of the regions 4.6 and 4.4 s, the MRI and the images
of the cells' species 2.2 and 2.0 s), and the store 13.9 and 13.3 s more, the five images of an
output time compressed by the store's writer while the steps run and, those of the last output
time, after them: the field and the cells' three species, 0.8 GB of values each at level 0, and
the MRI, which starts at level 2, 12.5 MB. The transport's own time is the same with the cells
as without. The steps' peak on the device grows by 20.2 and 19.5 bytes per voxel to 100.9 and
100.2 (the cells 20.0 and 18.9, the observation's arrays 0.2 and 0.6; the transport then took
some 80 bytes per voxel, before its limit of 64, below). With the cells the steps
are the run's peak on the card, 2.0 GB above the perfusion's solve with beads and about equal to
it with trees, whose well links take the solve to 20.0 GB (without the cells the solve is the
peak), and
leave at least 5.0 and 5.1 GB of the card's 25.3 GB free, 20 % (the least of samples of
`nvidia-smi` every 100 ms). The phases of `summary.json` add up to the total to within 1.3 s.

A line on stderr lists the parts of the study the engine does not run (`cells.solver` where it is
`engine`, a non-empty `cells.outputs`, `result.raster`, `time.adaptive`, the finite elements'
`solver` and `mesh` options) where the study names them.

Each output time costs a pyramid per image in the store, of which levels 0 and 1 are nearly
all: `voxel.images` chooses per output time the images written and the level each is written
from, for example every image from level 1 every 10 s and from level 0 at a few times
([Store](methods/voxel/store.md#the-pyramids)).

The memory a run needs grows with the voxels of its box. On a GPU in single precision every phase of
a run takes at most 64 bytes per voxel of the card: the perfusion's solve, the build of the
transport's flows and plan, the steps and the output, the graph of a step included and the CUDA
context (0.4 GB) aside. The run logs the bytes its buffers held at the build's peak and during the
steps (`the steps' peak on the device`). The well links of the trees mode are read from their
compact table where the run with it leaves a tenth of the card free or takes no more than with the
bins, else found walking the bins of the wells' balls at each use, with the same bits; the
perfusion's solve chooses by the tenth alone for its own table
([Transport](methods/voxel/transport.md#on-the-gpu)). The limit bounds the walk of the bins, the way
of a card without room for the table. Measured on an RTX 4090 of hu-gpu on 2026-12-11, the field
diffusing implicitly by Jacobi (`the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel`
in `crates/voxel/tests/memory_cuda.rs`: the perfusion, the build, 20 steps and the output of one
time, the solve and the sweep each way), in bytes per voxel with the graph's, and the least of the
card free in any phase:

| Case | Well links | Perfusion | Plan build | Sweep | Output | Least free |
| --- | --- | --- | --- | --- | --- | --- |
| set 10 trees, 200 um (2.5e7 voxels) | bins (the limit's way) | 60.5 | 61.5 | 61.5 | 61.5 | 92 % |
| set 10 trees, 200 um | table (the run's choice on this card) | 68.6 | 70.1 | 70.1 | 70.1 | 91 % |
| set 1000 trees, 100 um (2e8 voxels) | bins (the limit's way) | 61.8 | 60.2 | 60.2 | 60.2 | 49 % |
| set 1000 trees, 100 um | table (the run's choice on this card) | 83.3 | 81.7 | 81.7 | 81.7 | 32 % |

The transport makes all its arrays at its build, the output's 9.6 MB among them, so the steps and
the output hold the build's peak and add nothing; the graph of a step takes 1.68 of these bytes per
voxel at 200 um and 0.43 at 100 um (the sweep with the trees apart,
[Transport](methods/voxel/transport.md#the-trees-and-the-chain)). Set 1000 at 100 um reads the table
of its 6.7e8 well links (3.35 per voxel, from 3003 balls of 4000 um) on one RTX 4090, 16.3 GB at the
sweep, and walks the bins on a card with less room, 12.0 GB, at about 1.12 times the step's time
(100.0 ms against 89.2 at 46fd1adc, the median of 20 steps on an RTX 4090 of hu-gpu). At 64 bytes
per voxel with a tenth of the card free, an RTX 4090 holds some 3.5e8 voxels. The cells of the
gadoxetate model and the observation take their own budget of at most 30 bytes per voxel beside
these (four stored states and the step in `float` per voxel of tissue): measured on set 10 with
beads at 200 um, they add 20.3 to the steps' 57.8 bytes per voxel, 78.1 in all, so set 10 at 100 um
with cells takes some 16 GB. A grid too large is refused right after the perfusion problem is
assembled, before the solve, the error naming the bytes needed and free; that check counts the
observation's arrays, which the run makes before the perfusion, with the build of the flows as well
as with the sweep, and the graph of a step at a depth of nine times the grid's voxels along x, y and
z together, above the depths measured (at most 8.3 times), and the transport checks again with its
depth before it allocates. That check counts each part of the run in its order, the perfusion's
solve, the build of the flows and the sweep, and names the part that needs the most. With `bile` the
bile's solve and the build of its flows come beside the blood's flows, and the steps hold both
phases' flows: measured before the layout of 64 bytes per voxel, the bile phase with a field added
88.5 bytes per voxel in single precision and 122.8 in double to the steps' peak (set 10 at 400 um,
169.8 and 230.8 in all), so set 10 with the bile phase took some 4.3 GB at 200 um and some 34 GB at
100 um, which needs a card of more than the RTX 4090's 25.3 GB. The shipped bile study with its
cells, regions and MRI measured 185 bytes per voxel in single precision on sets 10 and 100 (4.63 GB
at 200 um, 37.0 and 37.1 GB at 100 um) and 218 on set 1000 at 100 um (43.6 GB) with the stored well
links of 2026-12-08 ([The hepatobiliary runs](methods/voxel/gadoxetate.md#the-hepatobiliary-runs)).
With the well links read from their compact table (the table on every phase, hu-hpc), in bytes per
voxel at each phase's peak (the solve's as its estimate, the builds' and the steps' as held), sets
10 and 1000 with the trees apart on the card (commit 4c6c50da, tag `measured/scale-t7-bile`, which
differs from e616af98 only in the number of the bins' parts, a way these runs on the table do not
take; set 10 on an H100 NVL, set 1000 on an A100 80 GB), set 10000 in one chain (commit 59358bed,
tag `measured/set10000-a100`, an A100 80 GB):

| Case | Blood's solve | Blood's build | Bile's solve | Bile's build | Steps |
| --- | --- | --- | --- | --- | --- |
| set 10, 200 um | 73.1 | 49.9 | 73.1 | 92.8 | 156.8 |
| set 1000, 100 um (`bile_100um.study.json`) | 87.3 | 58.7 | 77.5 | 106.7 | 171.3 |
| set 10000, 100 um | 220.2 | 192.1 | 121.8 | 286.8 | 346.9 |
| set 10000, 100 um, L40S 48 GB, the bins but in the bile's solve | not logged | 112.0 | 121.8 | 146.9 | 155.5 |

The bile's build comes beside the blood's flows and the steps hold both phases' flows with the
cells and the observation, so the steps are the budget of a bile run: 156.8 to 171.3 bytes per
voxel on sets 10 and 1000 (155.5 and 169.5 in one chain: the trees apart add the sums of a part of
the tissue and the flags of its links, and their wavefronts' nodes in the step's graph), 346.9 on
set 10000 with the table, whose 6.7e9 and 2.2e9 well links of
the blood and the bile take the rest. On an L40S of 48 GB (commit 2ff17baf, tag
`measured/set10000-l40s`) set 10000 walks the bins of the wells' balls in the blood's solve, which
logs only its need with the table (220.2 bytes per voxel), in both builds and in the steps, and its
steps take 155.5 bytes per voxel, set 10's budget. The host needs at least 198 bytes per
voxel on the CPU and 47 with a GPU (about 10 % below the peak of the run's phases measured: on the
CPU the plan of the first field, the perfusion's problem and solution dropped before the last
field's transport; on a GPU the perfusion, whose pressures stay on the device for the plan, the
faces' conductances copied beside them, the plan and the steps taking 20 to 55 bytes per voxel with
the store's writer, which holds the properties waiting to be written while the plan is built (at
most 16 bytes per voxel) and two page-locked buffers of an output time's levels, kept to the run's
end; a study of several fields holds every field's transport at once, which steps them together, and
each field but one adds at least 152 bytes per voxel on the CPU (its plan and state, measured 170
with beads and with trees at 200 um while each plan kept its own copy of the tissue fractions, 4
bytes, which the plans now share) and none on a GPU, whose fields share the flows; with cells each
tissue voxel's cell adds 8 bytes per value on the CPU, its step and its stored states, and 4 for its
voxel's index, and on a GPU, which holds the cells, at most 5 bytes per voxel to the plan and the
steps, below the perfusion's peak; the observation, the images of the cells' species and the
regions, the MRI and the CT, shares the problem's tissue fractions and adds its lumen maps and
regions to the perfusion and the plan, measured 2.9 to 14.1 bytes per voxel on set 10 at 200 um and
not counted (the run's figures stay 16 % or more below such runs), and to the steps its images at
an output time, made (on a GPU on the device) and handed to the writer one at a time, and on a GPU
the tissue fractions it keeps once the problem is dropped: at least 3 bytes per voxel on the CPU,
measured 4.0 to 9.6 on set 10 at 200 um without cells, 2.1 to 6.0 with them, and 0.0 and 10.1 on set
1000 with them, where the run's phases hold all the same, and 6 on a GPU, measured 7.0 to 10.4 on
set 10 with trees at 200 um; `bile` adds its problem and solve to the perfusion, at least 32 bytes
per voxel on the CPU and 22 with a GPU, measured 35.8 and 24.6 on set 10 at 200 um, so the
perfusion peaks at 204 and 90 there, and a field of the bile phase adds a field's transport; the
store's velocities, 12 bytes per voxel from the solve to the writer and 24 with the bile, are in
the GPU's figures, measured with them at 52.3 to 57.6 bytes per voxel and 76.0 with the bile on
set 10 and set 1000, and add to the CPU's bile solve alone, 216.6 there, below its plan); a
grid the host has too little memory for is refused before the vessel
set is read. The well links of the trees mode take no host memory that grows with them: the CPU's
sweep finds them from the terminals' balls, and a GPU builds their table on the device. On one RTX
4090 (measured on 2026-12-06, 32 host threads) a step of set 10 at 100 um with beads takes 86.1 ms
(103 s for the 1200 steps of 300 s, 116 s for the whole run), one of set 1000 in the trees mode at
100 um 133 ms (159 s, 183 s for the run); the build of the flows takes 1.9 s at 100 um with beads
and 3.9 s for set 1000 in the trees mode ([the measured
runs](methods/voxel/transport.md#on-the-gpu)). A tree may branch outside the box and enter it any
number of times (set 1000's arterial tree enters its box three times): the vessels outside the box
are vessel pieces without a voxel.

## On a Slurm cluster

`scripts/slurm` builds voxstrata on a Slurm cluster and runs voxel studies there as batch jobs on
one GPU each, singly or as a job array; [On a Slurm cluster](slurm.md) covers the setup, the
build, a run, an array, the resources to request and fetching and viewing the results.

## Cell models

A study with a `cells` section runs an SBML cell model on every coarse element of the mesh (the
mesh before its refinements), coupled to the fields by the driven coupling: per split step
`cells.split_step`, the linked fields step with what the cells exchange as sinks and sources of
each element, the cells follow the blood of their element over the step, the passes repeat until
the two agree, and the rest is given back to the fields exactly. The run also writes
`cells_<index>.vtu`, and `summary.json` gets `cells`.

The model is translated to C and compiled with `$CC` (or `cc`; the voxel engine: C++17 with
`$CXX`, or `c++`) at the start of the run, and cached in `$SBMLSIM_C_CACHE` (default `$XDG_CACHE_HOME/sbmlsim/c` or `~/.cache/sbmlsim/c`), so a
second run of the same model starts at once. `testdata/studies/cells_toy` has examples, a linear
model (`cells.study.json`) and the SPT liver cell model with two linked fields
(`spt.study.json`):

```bash
target/debug/voxstrata run testdata/studies/cells_toy/spt.study.json --out out
```

`cells.solver` chooses the path: `batched` (the default, the cells of a process as one libCEED
operator) or `engine` (one sbmlsim-core engine instance per cell, for every model sbmlsim-core
handles).

## Meshes

`voxstrata mesh` writes the mesh of a `scene/1` and its quality, without a run: the mesh a run
makes of the scene before the refinements of the study. A gmsh mesh is read and converted,
tagged polygons and lobules are meshed ([Meshing](methods/meshing.md)): triangles for a scene of
dimension 2, tetrahedra for one of dimension 3. It runs on one process (under `mpiexec` with more
it is a usage error).

```text
voxstrata mesh <SCENE> --out <DIR>
```

```bash
target/debug/voxstrata mesh testdata/studies/lobules/scene.json --out mesh
```

```text
mesh: 5902 triangles, 3093 vertices, min angle 25.46 deg, SICN min 0.641 mean 0.960, edge length / size 0.51 to 1.58
```

A scene of 3D lobules (`dimension: 3`, [Lobules in 3D](methods/meshing.md#lobules-in-3d)):

```bash
target/debug/voxstrata mesh testdata/studies/lobules3d/small.scene.json --out mesh3d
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

A scene of vessel trees (`dimension: 3`, `format: vessels`) meshes the tissue of a block with the
vessel lumina cut out of it. The example scene asks for `"terminals": "points"` and one element
size for the whole block, so no terminal is carved and the tissue is meshed evenly around the
trees ([Why a terminal can be a point](methods/meshing.md#why-a-terminal-can-be-a-point)). With
`"terminals": "beads"`, the default, each terminal is instead carved as a sphere whose faces the
mesh tags.

```bash
target/debug/voxstrata mesh testdata/studies/vessels/vessels_10.scene.json --out mesh-vessels
```

Before the lines of the mesher it prints what the vessels cost: how much it carves out, how much
lumen the radius cutoff leaves in place, and, per tree, how many terminals it has, how many of
them sit on a branch the cutoff dropped, and how many have no tissue where their condition
belongs: inside a carved lumen, outside the block, or at a point another tree's terminal shares.
Where the terminals are beads it also names the closest beads of two trees and the gap between
their surfaces, and where that gap is under `wall_um` the `bead_um` which would open it: beads
which nearly touch are a path around the tissue rather than through it, and the mesh resolves
the gap with elements far below the size field. After the mesher it prints what the `porosity`
field accounts for against an independent estimate of the same volume, and what the terminals of
each tree are for a study.

```text
vessels: 0 segments meshed, 84 pruned by the cutoff (0 of them still thick enough but cut off from the root); 0 mm^3 carved out, and a further 13686 mm^3 (6.84 % of the block) of lumen left in place below the cutoff
vessels: tree A: 11 terminals, 11 of them on a branch the cutoff dropped, 0 inside a carved lumen, 0 reaching outside the block, 0 sharing a point with another tree's
vessels: tree P: 11 terminals, 11 of them on a branch the cutoff dropped, 0 inside a carved lumen, 0 reaching outside the block, 0 sharing a point with another tree's
vessels: tree V: 11 terminals, 11 of them on a branch the cutoff dropped, 0 inside a carved lumen, 0 reaching outside the block, 0 sharing a point with another tree's
meshing: background box: 10952 vertices, 54432 tetrahedra (0.0 s)
meshing: adapted: 20074 vertices, 108964 tetrahedra (1.5 s)
meshing: cut 1 of 1: 22143 vertices, 115600 tetrahedra (7.7 s)
meshing: optimized: 22663 vertices, 117984 tetrahedra (10.7 s)
meshing: tagged: 10844 boundary faces on 6 surfaces (10.8 s)
meshing: quality: 117984 tetrahedra measured (10.9 s)
vessels: porosity: 11307 of 117984 tetrahedra hold unmeshed lumen, 12213 mm^3 of the 13686 mm^3 the cutoff dropped
vessels: tree A: 11 terminals, each a point the mesh carries no face of; a study imposes its condition there as a source
vessels: tree P: 11 terminals, each a point the mesh carries no face of; a study imposes its condition there as a source
vessels: tree V: 11 terminals, each a point the mesh carries no face of; a study imposes its condition there as a source
mesh: 117984 tetrahedra, 22663 vertices, dihedral angles 20.26 to 144.85 deg, 100.0 % at least 15 deg, wall deviation / tol 0.14, edge length / size 0.07 to 1.56
```

The example scene prunes at 4500 um and meshes the block at 3000 um throughout, which costs 416 MB
and 118 thousand tetrahedra, and writes 17 MB into `DIR`. The mesh is the same every run; the time
is not, and repeated runs on one idle workstation took between 10 and 18 seconds with nothing but
the load on it changing. At that cutoff nothing of the trees is cut out: all 84 segments are
thinner than it, so the whole 13,686 mm^3 of lumen, 6.84 % of the block, is carried by the
`porosity` field rather than meshed. That is what the element count buys. With no vessel surface
to resolve and no bead around a terminal, the mesh is the block and the size field alone, so it
does not depend on which set of trees the scene names, and only `porosity`, `terminals.json`,
`terminals.vtu` and `vessels.vtp` differ between the sets. [The vessel files](methods/meshing.md#the-vessel-files) has
the measured sizes and times from the set of 10 to the set of 10000.

The porosity line and the per-tree lines are the ones to read before a study. The `porosity`
field accounts for 12,213 mm^3 of the 13,686 mm^3 the cutoff dropped; the 1473 mm^3 missing from it
is lumen outside the block, since the trees of `Rectangle_quad_10` reach from -5 mm to 110 mm in x
and y while the block is 0 to 100 mm. Each tree then has 11 terminals and no face of the mesh,
which is what `points` means: a study imposes the pressure or the flow of a terminal at its point,
as a source in the tissue, and `terminals.json` carries the point, the pressure and the flow of
each of the 33.

`DIR` is created if missing; the files in it are overwritten. `cells.vtu` is written only
for a mesh which carries a cell field, and `terminals.json`, `terminals.vtu` and `vessels.vtp`
only for a mesh of vessel trees.

| File | Content |
| --- | --- |
| `mesh.json` | 2D: `vertices` (`[x, y]` in um), `triangles` (three vertex indices, counterclockwise), `triangle_tags` (the index of the area tag of each triangle), `edges` (the tagged edges, `[a, b]` with `a < b`, one entry per edge and tag), `edge_tags` (the index of the tag of each), and `tags` (`name`, `value` and `dim`: 2 for an area tag, 1 for an edge tag). 3D: `vertices` (`[x, y, z]`), `tetrahedra` (four vertex indices, positively oriented), `tetrahedron_tags`, `faces` (the tagged boundary faces, `[a, b, c]` ascending, one entry per face and tag), `face_tags`, and `tags` (`dim` 3 for a volume tag, 2 for a face tag) |
| `mesh.vtu` | for ParaView: one cell array per tag of the cells (area tags in 2D, volume tags in 3D), named after it, with the value of the tag in its cells and NaN elsewhere |
| `faces.vtu` | for ParaView: the tagged edges (2D, lines) or faces (3D, triangles) of `mesh.json` on its points (z 0 in 2D), one cell per entry of `edges` or `faces`, and one cell array per edge or face tag, named after it, with the value of the tag in its cells and NaN elsewhere; ASCII. With a threshold on an array ParaView shows the walls of one tag |
| `cells.vtu` | for ParaView: the cells of `mesh.json` with their cell fields, one array per field; a mesh of vessel trees puts `porosity` there, the share of each tetrahedron that is tissue rather than a lumen the radius cutoff left unmeshed. Written only when the mesh carries a field; ASCII |
| `terminals.json` | for a mesh of vessel trees: one row per terminal, with `tree`, `at_um` (the terminal node from the file), `radius_um` and `disc_area_mm2` (the true terminal radius and area), `unmeshed_branch`, `inside_block` (false for a terminal the block does not hold, which only `mesh.clip` lets a mesh be made with at all: there is no tissue there for a study to put its condition in), and `pressure_pa` and `flow_um3_per_s` where the graphs state them (a row whose graph states neither has neither). With `mesh.terminals` at `beads` each row also carries `bead_radius_um` and `bead_area_mm2`, the radius of the bead the mesh carves in the terminal's place and the area of the faces it carries: a solver then scales the transfer at a terminal by `disc_area_mm2 / bead_area_mm2`, and a `bead_area_mm2` of 0 is a terminal with no boundary face at all, swallowed by another lumen or clipped away by the block. With `points` neither is written, because nothing is carved |
| `terminals.vtu` | for ParaView: the rows of `terminals.json` as points, one vertex cell each, with the point arrays `tree` (0 arterial, 1 portal, 2 venous), `radius_um`, `pressure_Pa`, `flow_um3_per_s`, `unmeshed_branch` and `inside_block`; a value the files do not state is NaN. They are point arrays because `Glyph` carries point data onto the glyph it draws, so `Glyph` coloured by `tree` shows where each tree feeds the tissue and scaled by `radius_um` shows how wide it is there; ASCII |
| `vessels.vtp` | for ParaView: the four trees as polylines, one two-point line per segment, with the point arrays `radius_um` and `pressure_Pa` (the pressure the tree's graph states at that node, NaN where it states none) and the cell arrays `tree` (3 is the biliary tree) and `meshed` (whether the mesh carved the segment out or the radius cutoff left it to the `porosity` field). `Tube` varying the radius by `radius_um` draws the trees at their true width, at any set size and whether or not the mesh holds them, and colouring that by `pressure_Pa` shows the gradient down the tree; ASCII |
| `quality.json` | 2D: `triangles`, `vertices`, `min_angle_deg`, `min_sicn`, `mean_sicn`. 3D: `tetrahedra`, `vertices`, `min_dihedral_deg`, `max_dihedral_deg`, `min_dihedral_at` (the centroid of the tetrahedron of the smallest dihedral angle), `dihedral_15_share` (the fraction of the dihedral angles of at least 15 degrees), `components` (the pieces of the mesh, 1 for a generated one) and `wall_deviation` (the largest distance of a vertex of a tagged face from its surface, against the surface's tolerance; null for a gmsh mesh), and for a mesh of vessel trees `vessels` (`union_mm3`, the volume of the whole carved void, the lumina and the terminal beads together; `beads_mm3`, how much of that is tissue the beads take beyond the vessels they stand on; `unmeshed_mm3`, the volume of the vessels the radius cutoff pruned; `below_cutoff`, how many segments those are, and `unreachable`, how many of them the cutoff only cut off from their root; and `terminals`, one entry per inflow or draining tree with its `tree`, `listed` (how many terminals its table lists, which is how many beads it has), `unmeshed_branch` (how many of them end a segment the radius cutoff dropped), `with_face` (how many carry a face of the mesh, which is how many of them are a boundary condition the run actually has), `swallowed` (how many have no tissue where their condition belongs: with beads, how many another lumen covers; with points, how many sit inside a lumen the mesh carved, their own included), `clipped` and `coincident`), which is absent for every other mesh. Both: `edge_ratio`, the smallest and largest ratio of an edge length to the size field (null for a gmsh mesh) |

## Figures

`scripts/render3d.py` renders the 3D output of a mesh or a run as PNG images with pyvista, off
screen, so that a mesh or a result can be checked by eye without opening ParaView. It needs no
display: it starts Xvfb itself.

```bash
# the mesh: the trees, the pressure the graphs state, the mesh cut open, the cells which hold
# unmeshed lumen, the tagged faces
uv run scripts/render3d.py mesh mesh-vessels figures --name set10

# a run: the Darcy pressure with streamlines of the velocity from the inflow terminals
uv run scripts/render3d.py flow out figures --mesh mesh-vessels --name ged

# a run: every field at every output time on a cut through the block, with two cell values
uv run scripts/render3d.py fields out figures --mesh mesh-vessels --name ged \
  --cells ged,SI --contours 2
```

Every figure goes to `FIG_DIR/<name>-<figure>.png` and the script prints each path. `--only`
picks the mesh figures (`trees`, `pressure`, `mesh`, `cut`, `porosity`, `faces`), `--field` names
a field of a run (every field by default) and `--cells` the cell values of `cells_<index>.vtu`
(none by default, `all` for every one of them), `--cut` chooses the axis the block is cut on
(`-` for no cut) and `--contours` draws isosurfaces of a field into its image. A field keeps one
colour range over all its output times, so the images of a run can be compared; `--mesh` names
the mesh directory of a run, whose trees and terminals are then drawn into the picture.

The script parses the VTU files itself rather than through VTK: the mesher writes ASCII, PETSc
writes raw appended data with UInt64 headers, and VTK 9.1 reads that back for neither. Apart
from the few figures the documents embed (`docs/examples/`), the rendered figures are not kept
in the repository; the script regenerates them from a mesh or run directory.

## In the browser

The browser build runs a study in a page, a worker or Node: `wasm/js/voxstrata.mjs`, the live API
declared in `wasm/js/voxstrata.d.ts` ([Contracts](contracts.md#live-api)), over `voxstrata.wasm` and
sbmlsim-core's `compiler.wasm` and `mathlib.wasm` (`scripts/wasm/build.sh`; its `compile.mjs` and
`kernel.mjs` beside the glue in `sbmlsim-core/`). The scene's mesh is generated (`lobules`, in 2D or
3D, the tetrahedra of a 3D lobule bit for bit those of the native build) or given as the `mesh.json`
of `voxstrata mesh`; the cells run on the batched path. The [lobule demo](demo.md) is a page built on
it. A 3D run needs memory: the demo's slab of 32,035 tetrahedra takes 1.8 GiB with two fields and
the cells, its slab of 63,974 about 3.6 GiB, of the 4 GiB a wasm32 memory can have.

```js
import { createSimulation, lobuleScene } from "./voxstrata.mjs";

const scene = lobuleScene({ rings: 0 }, {
  centre: "central_wall", corner: "portal_wall", outer: "field_cut",
  area: "tissue", zonation: "zonation",
});
const sim = await createSimulation({
  voxstrata: await (await fetch("voxstrata.wasm")).arrayBuffer(),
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
time and returns its index, `null` at the end. Errors of voxstrata are thrown as an `Error` with
its message, and the simulation goes on. A trap of the module (a panic, an allocation of Rust or
libCEED past the memory) is an `Error` too, after which that simulation is unusable.
`memory: { maximumPages }` caps the memory of a simulation (at most 65536 pages, 4 GiB); past it,
the `Error` names the cap, whether it is an error (PETSc's or Mmg's allocation) or a trap. Without
it the engine's limit holds: a browser which refuses to grow the memory that far gives an
out-of-memory `Error` too. Compile `voxstrata.wasm` once
(`WebAssembly.compile`) and pass the module to create many simulations, capped or not. A step
blocks its thread, so a page runs the simulation in a worker, as the demo does.

On a cross-origin isolated page that worker can run the cells on all cores with a kernel pool,
created once and kept across simulations (the transport stays on the worker's thread):

```js
import { createKernelPool, createSimulation } from "./voxstrata.mjs";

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
`VOXSTRATA_THREADS`, else the default: the CPUs the process may run on (its affinity mask, or the
CPU quota of its cgroup where that is lower, as in a container), divided between the processes of
its node when their masks overlap, as under an `mpiexec` which does not bind its processes or a
`taskset` around all of them, and all of them when each process is bound to CPUs of its own. With
10 CPUs and 4 processes on them, 2 threads each:

```bash
# 2 threads per process: Open MPI told not to bind (MPICH's mpiexec does not bind by default)
taskset -c 0-9 mpiexec -n 4 --bind-to none target/debug/voxstrata run \
  testdata/studies/lobules/spt.study.json --out out
target/debug/voxstrata run testdata/studies/lobules/spt.study.json --out out --threads 4
```

Bind each process to CPUs of its own, as many as its threads, ideally one hardware thread per
physical core: threads which share a core, or a pool on fewer CPUs than threads, run slower.
Open MPI binds each process to one core by default with up to 2 processes (to a socket with
more), so give it `--bind-to none` and bind the processes yourself, or `--map-by
ppr:<processes>:node:PE=<threads> --bind-to core`; `scripts/bench/scaling.sh` binds each process
by its rank with `taskset` ([development](development.md#the-scaling-study-on-a-large-machine)).

PETSc runs on the thread of the process alone; the other threads run the loops of voxstrata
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
target/debug/voxstrata run testdata/studies/tissue_oxygen/study.json --out out \
  -- -oxygen_ts_monitor
```

Precedence of the options, lowest first: voxstrata's defaults (`-ksp_rtol` of
`solver.linear_rtol`, 1e-10 unless the study sets it, and solvers which do not converge are
errors), `solver.petsc_options` of the study, the options after `--`.
