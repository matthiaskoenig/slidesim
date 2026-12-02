# The native 3D examples

Status: 2026-12-02, slidesim branch `feat/lobule-3d-c` (part C of the 3D lobules, spec
`docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md`: the examples). The first 3D
simulations at the sizes of the examples: part A's meshes ([the meshes of 3D
lobules](2026-11-lobule-3d-meshing.md)) with part B's solvers ([the solvers in
3D](2026-12-lobule-3d-solvers.md)), the studies in `testdata/studies/lobules3d/`.

Verdict:

- **`viewer_example` meets its caps**: one lobule of 300 um height (130,505 tetrahedra) with `S`
  and `P` and the SPT cells for 30 min, its store 157 MB (cap 200 MB), in 132 s on 2 processes on
  4 CPUs; on 1 process, as the docs CI runs it today, 474 s (cap 20 min). It keeps the 2D end time;
  its outputs are every 2 min instead of every minute, since 31 outputs make a store of 299 MB.
- **`spt_capacity` and `spt_flow` meet the cap of 1 h on 10 CPUs at shortened end times** (the
  plan's rule: an example over its time cap shortens its end time, not its mesh): one lobule of
  600 um height (251,069 tetrahedra), `spt_capacity` for 12 h (24 h in 2D) in 21.5 min,
  `spt_flow` for 3 h (24 h in 2D) in 23.6 min, with an output every minute over the first 30 min
  (the uptake before the necrosis) and every 5 min after. The 24 h of 2D would take 40 to 65 min
  (`spt_capacity`, by the load of the machine) and 1.5 to 2 h (`spt_flow`).
- **`perfusion` runs the seven lobules at a height of 150 um (451,779 tetrahedra), not at part
  A's 600 um (1,810,594): those need about 49 GB of memory**, above the cap of 24 GB of a run here
  (the machine has 62 GB, shared). A run of the 3D solvers takes about 27 kB per tetrahedron,
  whatever the number of processes, most of it in the element vectors and quadrature data of
  libCEED ([below](#memory)); a run of part A's seven lobules on 8 processes was killed by the cap
  at the start of the transport. Coarser interiors do not get there (the walls hold the
  tetrahedra: `interior_um` 150 still gives 1,723,545), so the height went down, to the slab's
  ([below](#the-seven-lobules)). At 150 um the run peaked at 12.4 GB and took 214 s on 8
  processes.
- **The Krylov iterations per Newton step do not grow from one lobule to seven**: 3.25 on one
  lobule and 3.37 on seven at the same mesh parameters (the slab and the seven lobules at 150 um),
  1.04 times. No finding.
- **Every result is non-negative and balanced**: no negative value of a field or a cell state, the
  mass balances of the fields closed to 6.4e-13 (`viewer_example`, linear solves to 1e-10), 9.2e-9
  (`spt_capacity`) and 3.1e-8 (`spt_flow`, both 1e-6) of their largest term, the exchange of each
  field with the cells equal to the cells' account within 1.9e-9, no fallback, no recovered step,
  no halving.
- **The pictures are physical**: a tracer enters at the portal tracts and leaves at the central
  vein, the product of SPT grows towards the central vein, CYP2E1 and the toxic metabolite follow
  the zonation; in the capacity regime necrosis starts pericentrally at 3 h and spreads to 66 % of
  the cells by 12 h, sparing a periportal rim; in the flow regime `S` falls to 2.6 mM at the
  central vein in the first minute (flow-limited uptake), necrosis starts at 3 min, 80 % of the
  cells are necrotic at 15 min and all by 2.5 h.
- **On one process the direct solve of the transport dominates.** With `refinements` 0 the
  multigrid of every solve is its coarse level: on one process PETSc's LU of the whole mesh, on
  several algebraic multigrid. On the viewer's lobule the transport took 341 s on 1 process (4
  threads; 9 LU factorizations, 86 s, and 12,701 solves with them, 203 s) and 57 s on 2 processes
  (2 threads each), at the same Newton and Krylov iterations within 10 %. The 3D examples run on
  several processes.

## Setup

- The scenes: part A's measured scenes, one plan for all (`lobule_radius_um` 300, central vein
  30 um, portal tracts 25 um, `jitter` 0.1, `seed` 0, `wall_um` 20, `interior_um` 50, planes every
  300 um), each at its rings and height: `lobule.scene.json` (`rings` 0, 600 um),
  `lobules7.scene.json` (`rings` 1, 600 um), `viewer.scene.json` (`rings` 0, 300 um),
  `slab.scene.json` (`rings` 0, 150 um, the browser's slab of part C's Task 8), and
  `lobules7_h150.scene.json` (`rings` 1, 150 um), the seven lobules at the slab's height, the
  scene of `perfusion.study.json`. Every run meshed its scene itself and got part A's count of
  tetrahedra (451,779 for the seven lobules at 150 um, measured here).
- The studies: those of 2D (`lobules/viewer_example`, `lobules/spt_capacity`,
  `lobules/spt_flow`) on the 3D scenes with `refinements` 0, their end times and outputs as
  [below](#the-runs); `perfusion.study.json` (and `perfusion_one.study.json`, the same on the
  slab) the tracer of `prism_tracer` (1 mM at the portal walls, diffusion 700 um^2/s, porosity
  0.15, the perfusion of the 2D lobules: 390 Pa to 0 Pa) for 60 s in steps of 0.5 s, with outputs
  at 0, 2, 4, 6, 8, 10, 15, 20, 30, 40, 50 and 60 s.
- The runs: `scripts/bench/transport.sh` (`slidesim run` as the example `driven_run`, with the
  work of the solvers per pass, `--pass-counters`, and PETSc's `-log_view`), release build
  against the `native-opt` dependencies, one process per CPU (`--threads 1`) for the perfusion
  and the 600 um lobule, 2 processes of 2 threads for `viewer_example`. The phases are the wall
  times of process 0 from `summary.json`; `setup` includes meshing the scene on process 0.
- The machine: an Intel Core i7-12700 (8 P-cores with 2 threads each, CPUs 0 to 15, 4 E-cores, 16
  to 19), **shared with other sessions**; each run had the CPUs idle at its start (`taskset`, given
  beside it) at `nice -n 10`, its memory capped at 24 GB (`systemd-run --scope -p MemoryMax=24G`).
  The 1-minute load average at the start and the end is given beside each run; other sessions loaded
  the machine up to 89 during the runs of this page, and a first run of `spt_capacity` under that
  load was stopped.

## The runs

| example | tetrahedra (vertices) | simulated, outputs | processes x threads, CPUs, load | wall | setup | pressure | transport | exchange, cells | output | steps per field | Newton per step | Krylov per Newton | pressure iterations | store |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `viewer_example` | 130,505 (25,364) | 30 min (as 2D), 16 | 2 x 2, CPUs 0-3, 4.5 to 8.2 | 132 s | 27.5 s | 2.9 s | 56.8 s | 3.3 s, 18.5 s | 22.1 s | 184 | 9.32 (S), 6.99 (P) | 2.75 (S), 3.59 (P) | 15, 16 (GAMG) | 157 MB |
| `viewer_example`, 1 process | 130,505 (25,364) | 30 min, 16 | 1 x 4, CPUs 4-7, 4.5 to 22 | 474 s | 35.2 s | 13.6 s | 341.0 s | 5.4 s, 21.6 s | 55.9 s | 184 | 8.58 (S), 7.33 (P) | 2.96 (S), 3.78 (P) | 1, 1 (LU) | 157 MB |
| `spt_capacity` | 251,069 (48,168) | 12 h (24 h in 2D), 13 | 10 x 1, CPUs 0,1,3-7,9,11,12, 14.5 to 13.9 | 1290 s | 188.1 s | 3.3 s | 895.8 s | 37.9 s, 143.2 s | 21.2 s | 11,640 | 1.19 (S), 2.27 (P) | 1.06 (S), 2.09 (P) | 15, 16 (GAMG) | 242 MB |
| `spt_flow` | 251,069 (48,168) | 3 h (24 h in 2D), 61 | 10 x 1, CPUs 1,3,5,6,8,11-15, 12.9 to 12.1 (up to 79 at its start) | 1417 s | 144.5 s | 41.6 s | 809.9 s | 67.3 s, 240.3 s | 112.5 s | 3,632 | 2.10 (S), 6.57 (P) | 1.27 (S), 2.55 (P) | 15, 16 (GAMG) | 1,204 MB |
| `perfusion` (seven lobules, 150 um) | 451,779 (88,618) | 60 s, 12 | 8 x 1, CPUs 0,2,4,7,9,10,16,17, 14.9 to 20.1 | 214 s | 143.6 s | 8.1 s | 44.7 s | - | 17.2 s | 120 | 4.01 | 3.37 | 15, 17 (GAMG) | 13.9 MB |
| `perfusion_one` (the slab, 150 um) | 63,974 (12,855) | 60 s, 12 | 8 x 1, CPUs 0,2,4,7,10,16-19, 14.8 to 16.9 | 34 s | 25.8 s | 1.2 s | 4.3 s | - | 2.7 s | 120 | 3.93 | 3.25 | 15, 16 (GAMG) | 1.9 MB |
| the tracer on one lobule of 600 um (first round) | 251,069 (48,168) | 60 s, 12 | 10 x 1, CPUs 0-9, 7.1 to 18.4 | 83 s | 64.2 s | 2.7 s | 9.9 s | - | 5.8 s | 120 | 3.94 | 3.22 | 15, 16 (GAMG) | 7.4 MB |
| part A's seven lobules, 600 um (first round) | 1,810,594 (339,558) | 60 s, 12 | 8 x 1: killed at 24 GB after the pressure | - | 470 s meshing | - | - | - | - | - | - | - | 15, 17 (GAMG) | - |

The steps per field count every pass of the driven coupling (`steps` of the pass counters, the
TSStep events of `-log_view` are their sum over the fields); the Newton iterations are per step
of BDF2 (for the tracer from `-tracer_snes_converged_reason` and `-tracer_ksp_converged_reason`,
121 solves for its 120 steps), the Krylov iterations (GMRES) per Newton iteration; the pressure is
solved twice (one step of iterative refinement). The store is `result.zarr` (`du -sb`); the VTU
files of a run come on top (741 MB for `spt_capacity`, 3.2 GB for the 61 outputs of
`spt_flow`). The run of `viewer_example` on 1 process shared its CPUs with the first run of the
seven lobules over its last 2.5 min (the load rose to 22), so its 474 s are an upper bound; the
load of other sessions rose to 79 at the start of `spt_flow` (its setup and pressure 144 s and 42
s, against 70 s and 3 s in its first run, the same steps and iterations).

The driven coupling: `viewer_example` 60 split steps of 30 s, 92 passes (at most 3 per split
step), 2 split steps accepted after the budget of passes (`unconverged`, their remainder given back
exactly, as in 2D); `spt_capacity` 360 split steps of 120 s, 970 passes (at most 3), 1
`unconverged`; `spt_flow` 720 split steps of 15 s, 1,816 passes (at most 4), 19 `unconverged`
and 1 `guarded` (a try which needed passes beyond the budget). No halving, no clamped drive, no
fallback and no recovered step of the transport.

Why the end times. `viewer_example` keeps the 30 min of 2D (2.2 min on 2 processes, 7.9 min on
1); its 31 outputs of 2D made a store of 299 MB, 16 outputs every 2 min make 157 MB. A probe of
`spt_capacity` over its first 30 min (8 processes, load 11) took 54 s of stepping, and a full run
took 25 to 30 s for the second hour but 1.6 to 2.7 min for each hour from the third on, when the
necrosis starts (the load of the machine between 13 and 18): 24 h would take 40 to 65 min, over or
at the cap with the load of a shared machine, so the example runs 12 h, half the 2D time. A probe
of `spt_flow` over 30 min (8 processes, load 10) took 446 s of stepping (224 s transport, 208 s
cells, split steps of 15 s), 6 h for 24 h at that rate; the full run took 5.7 min for its first
15 min (setup aside), then 0.9 to 2.3 min for each further 15 min as the cells die: 24 h would take
1.5 to 2 h, so the example runs 3 h, by when every cell is necrotic. Both follow the plan's rule
for an example over its time cap: shorten the end time, not the mesh; their meshes are part A's.
The seven lobules of `perfusion` are the one mesh cut, and for memory, not for time: part A's mesh
of 600 um would run its 60 s in minutes but needs about 49 GB, more than a run may take here, and
no end time changes that ([the seven lobules](#the-seven-lobules)).

## The results

| example | minima | largest values | mass balance (residual / largest term) | exchange against the cells |
|---|---|---|---|---|
| `viewer_example` | 0 for `S`, `P` and every cell state | `S` 5.0016 (BDF2 above the 5 mM of the portal walls by 3.2e-4) | 6.4e-13 (S), 2.2e-14 (P) | 5.6e-14 |
| `spt_capacity` | 0 for `S`, `P` and every cell state | `S` 5, `T` 5.15, necrosis 1 | 9.2e-9 (S), 4.6e-9 (P) | 4.3e-14 |
| `spt_flow` | 0 for `S`, `P` and every cell state | `S` 5, `P` 1.24 (at 2 min), `T` 9.09, necrosis 1 | 3.1e-8 (S), 9.7e-9 (P) | 1.9e-9 |
| `perfusion` | 0 | 1.0045 (BDF2 above the 1 mM of the portal walls at 2 s) | 2.6e-13 | - |

The minima are of every value of the store at every output time (`fields/S`, `fields/P` and
every cell value but the exchanges, which are signed: uptake negative); the mass balance is that
of `summary.json` (`storage_rate` against the sources, exchange and wall flows of each interval,
[usage](../usage.md)), the exchange is the field's `exchange` of each interval against the change
of the cells' `exchanged`. The flow through the portal walls is 1,776,089 um^3/s for the lobule of
300 um and 3,553,486 um^3/s for the lobule of 600 um (twice, as the height), no pressure island.

The necrosis of `spt_capacity` (`necrosis` above 0.5, the share of the cells, by the zonation
position of the cell: periportal below 1/3, pericentral above 2/3):

| time (h) | 2 | 3 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| all cells | 0 | 0.246 | 0.335 | 0.478 | 0.571 | 0.623 | 0.661 |
| periportal | 0 | 0 | 0 | 0.007 | 0.184 | 0.283 | 0.355 |
| midzonal | 0 | 0 | 0.369 | 1.000 | 1.000 | 1.000 | 1.000 |
| pericentral | 0 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

In the flow-limited regime (`f_metabolism` 100) the cells take up S faster than the flow brings
it, then die within minutes; the outputs of every minute over the first 30 min (the 2D study has
hourly ones; a first run with an output every 15 min showed none of it) catch the uptake:

| time (min) | 1 | 2 | 3 | 4 | 5 | 10 | 15 | 60 |
|---|---|---|---|---|---|---|---|---|
| smallest `S` (mM) | 2.595 | 3.647 | 4.016 | 4.339 | 4.594 | 4.963 | 4.988 | 4.9996 |
| necrotic share of the cells | 0 | 0 | 0.294 | 0.425 | 0.531 | 0.712 | 0.800 | 0.969 |

`S` falls from 5 mM at the portal tracts to 2.6 mM at the central vein at 1 min, the gradient of
flow-limited uptake; necrosis starts pericentrally at 3 min, reaches 80 % of the cells at 15 min
(62 % of the periportal ones) and all by 2.5 h, and `S` returns to 5 mM as the cells die. At an
output every 5 min the first would show `S` at 4.594 mM and half the cells dead.

## The pictures

Each result was opened in the viewer (its 3D stores on a slice, built from this branch and served
from 127.0.0.1, in headless Chromium) and its VTU rendered with `scripts/render_vtu.py --slice`.

- `viewer_example` at 30 min, z = 150 um (mid-height): `S` from 5 mM at the portal tracts to 4.988
  mM, `P` 0 at the portal tracts (its Dirichlet value) and largest, 0.0125 mM, around the central
  vein, the same picture in the viewer and in the VTU render. The slice x = 0 cuts the central
  vein (the tube wanders by its `jitter`) and two portal tracts: `P` grows from both portal walls to
  the central wall over the whole height. CYP2E1 (`protein`, y = 0) rises from 0.1 at the lateral
  border to 1 at the central vein, the zonation of the cells.
- `spt_capacity` at 12 h, z = 300 um (one of the planes of the mesh, through faces of the
  tetrahedra): necrosis everywhere but a periportal rim around each portal tract; `T` (x = 0) high
  but in a band along the portal walls over the whole height; `S` at 4.999 to 5 mM (the dead cells
  take nothing up), `P` at most 0.00055 mM at 12 h after a pericentral maximum of 0.0130 mM at 1 and
  2 h.
- `spt_flow` at 1 and 2 min, z = 300 um and x = 0: `S` from 5 mM at the portal tracts to 2.6 mM
  (1 min) and 3.7 mM (2 min) around the central vein, over the whole height, in the viewer and in
  the VTU render; at 3 min the first necrosis around the central vein; at 15 min necrosis
  everywhere but a thin rim at the portal tracts; `T` (x = 0, 3 h) highest at the central vein,
  lowest along the portal walls.
- `perfusion` at 4 s, z = 75 um (mid-height): the tracer high around each of the 24 portal tracts
  and low at the 7 central veins, the flow from every portal tract to its neighbouring central
  veins across the seven lobules, in the viewer and in the VTU render (88,618 vertices, the
  slicer's fix below); y = 0 cuts three central veins; steady by 60 s. The slab
  (`perfusion_one`) and the first round's lobule of 600 um look alike.

`render_vtu.py` drew the 600 um lobule wrong at first: the keys of the cut's edges, `a * n + b`,
overflowed the Int32 connectivity of PETSc's VTU beyond 46,341 points (48,168 vertices, 52,266
points in the pieces of 10 processes), and the slice came out as a few huge triangles. The
slicer now takes 64-bit indices (`test_slice_of_int32_cells_beyond_46341_points`).

## The seven lobules

Part A's seven lobules (`lobules7.scene.json`, `rings` 1, 600 um, 1,810,594 tetrahedra) need about
49 GB at 27 kB per tetrahedron ([below](#memory)); the run of this page may take 24 GB, so its
target was at most 600,000 tetrahedra (about 16 GB). The walls hold most of the tetrahedra
(`wall_um` 20 at every vessel, the largest the bound of 0.8 times the portal radius of 25 um
allows), so a coarser interior does not get there, and the height went down instead
(`slidesim mesh`, the seven lobules):

| height | `interior_um` | tetrahedra | smallest dihedral angle | wall deviation / tol | meshing |
|---|---|---|---|---|---|
| 600 um | 50 (part A) | 1,810,594 | 4.80 deg | 0.94 | 470 s |
| 600 um | 100 (part A, before its final pass) | refused: a central wall at 1.01 of its tolerance | | | |
| 600 um | 150 | 1,723,545 | 10.47 deg | 0.99 | 477 s |
| 200 um | 50 | 592,351 | 0.74 deg | 0.95 | 160 s |
| 150 um | 50 | 451,779 | 4.42 deg | 0.99 | 105 s |

`interior_um` 150 saves 4.8 % of the tetrahedra; 200 um meets the target by a few but leaves a
sliver of 0.74 degrees; 150 um, the slab's height (one control interval of the axis, as the slab),
gives 451,779 tetrahedra with every angle but a few of the portal walls above 15 degrees (4.42 at
least, like part A's 4.80 at 600 um). `perfusion.study.json` runs on it
(`lobules7_h150.scene.json`), and `perfusion_one.study.json` on the slab, one lobule at the same
mesh parameters, for the Krylov iterations from one lobule to seven: 3.25 and 3.37 per Newton step
(1.04 times), the Newton iterations per step 3.93 and 4.01, the pressure 15 and 16 against 15 and
17 iterations. The run of the seven lobules peaked at 12.4 GB (27.4 kB per tetrahedron), the slab
at 2.1 GB.

## Memory

A 3D run takes about 27 kB per tetrahedron. A tracer alone (`perfusion.study.json` with `scene`
set to `lobule.scene.json`, the one lobule of 600 um, 251,069 tetrahedra, and `time.end` to 1 s,
its outputs at 0 and 1 s) peaked at 6.7 GB on 2 processes and 7.1 GB on 8 (the resident memory of
all processes, sampled every second); with `scene` set to `viewer.scene.json` (the lobule of 300
um, 130,505 tetrahedra) and `time.end` to 0.5 s, on 1 process, at 3.7 GB, of which PETSc's own
allocations were 0.5 GB (`-malloc_view`). The seven lobules at 150 um (451,779 tetrahedra, 8
processes) peaked at 12.4 GB; at 600 um (1,810,594 tetrahedra) they would take about 49 GB, and on
8 processes the run reached 17.1 GB at the start of the transport and was killed by the cap of 24
GB. A heap profile
(`valgrind --tool=massif`, the tracer on the small 3D lobule of 18,402 tetrahedra) puts 58 % of
the heap at the end of the run, 301 MB (16 kB per tetrahedron), in the arrays of libCEED vectors:
the element vectors of the operators of the `/cpu/self/opt/blocked` backend (in
`CeedOperatorApplyAdd` and `CeedOperatorLinearAssemble`), the data at the quadrature points
(`Discretization::build`) and the assembled quadrature functions. The mesher's own peak (Mmg, 0.66
GB on the small lobule, 1.1 GB on the seven lobules in part A) is freed before the solvers start.

## Reproduce

Every command from the root of the repository, with the `native-opt` dependencies
(`. deps/install/native-opt/env.sh`) and the release build (`cargo build --release -p slidesim`).
The runs of this page were confined to idle CPUs with `taskset -c` and `nice -n 10`, under
`systemd-run --user --scope -p MemoryMax=24G`, which the commands below leave out.

```bash
mpiexec -n 2 --bind-to none target/release/slidesim run \
    testdata/studies/lobules3d/viewer_example.study.json --out viewer_example --threads 2
mpiexec -n 10 --bind-to none target/release/slidesim run \
    testdata/studies/lobules3d/spt_capacity.study.json --out spt_capacity --threads 1
mpiexec -n 10 --bind-to none target/release/slidesim run \
    testdata/studies/lobules3d/spt_flow.study.json --out spt_flow --threads 1
mpiexec -n 8 --bind-to none target/release/slidesim run \
    testdata/studies/lobules3d/perfusion.study.json --out perfusion --threads 1
mpiexec -n 8 --bind-to none target/release/slidesim run \
    testdata/studies/lobules3d/perfusion_one.study.json --out perfusion_one --threads 1
target/release/slidesim mesh testdata/studies/lobules3d/lobules7_h150.scene.json --out mesh
```

With the counters of this page (the steps, Newton and Krylov iterations per field, the
pressure iterations), for example:

```bash
STUDY=testdata/studies/lobules3d/spt_capacity.study.json NPS=10 SLIDESIM_THREADS=1 LIMIT=75m \
    PETSC_ARGS=-perfusion_ksp_converged_reason OUT=out scripts/bench/transport.sh
```

The minima are read from `result.zarr` with `zarr` (every array of `fields/` and `cells/`, every
written time), the necrosis by zone from `cells/necrosis` and `cells/position`. The pictures:

```bash
uv run scripts/render_vtu.py spt_capacity png --field S --slice z=300
cd viewer && npx vite   # then ?result=<the store served with CORS, scripts/serve.ts>&vars=necrosis
```

The stores are not in the repository, the seven lobules' (13.9 MB) neither; `spt_flow`'s is
1,204 MB with its 61 outputs. Part A's seven lobules at 600 um have none (the run did not get past
the start of the transport).
