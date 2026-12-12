# The solvers in 3D

Status: 2026-12-01, slidesim branch `feat/lobule-3d-b` (part B of the 3D lobules, from main ca1c8de;
spec `docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md`: the solvers). The P1
discretization, the Darcy pressure with its equilibrated conservative flux, the transport with
algebraic flux correction and BDF2, and the driven coupling of the cells run on tetrahedra, by the
code path of 2D (the dimension of the mesh selects the QFunctions and the size of the data per
quadrature point), on one and several processes.

Verdict:

- **Goal 2, the solvers run on 3D lobules: met on the test meshes.** Darcy, the transport of
  every field and the driven coupling of SPT run on P1 tetrahedra on 1 and 2 processes, with no
  negative value of any field or cell state, balances that close, and the same counts on 2
  processes as on 1. The first runs and their costs are [below](#the-3d-runs).
  The Krylov iterations per Newton step do not grow from the small lobule to the slab (0.95
  times, no finding); on one process the direct coarse solve of `refinements` 0 is most of the
  time, a point for the larger examples of part C.
- **Goal 3, correct in 3D: the orders met; the prism met for pressure, flows, tracer and S uptake,
  the velocity met as a norm and MISSED in the spec's pointwise reading.** On tetrahedra the
  diffusion converges at the order 1.96 in L2, the Darcy pressure at 1.95 (the velocities at
  0.98), the transport at 1.92. On [the prism](#the-prism), a 3D lobule with straight vessels
  against the 2D lobule it extrudes, the pressure, the wall flows, the outlet and total mass of a
  tracer and the S uptake of SPT agree within 1 % of the largest 2D value, and so does the L2 norm
  of the velocity (0.41 of its bound); the largest pointwise difference of the velocities is 0.29
  of the largest 2D speed (walls of 4 um), and the vertical velocity is 1.67 % of the velocity,
  not below 1 %. Both are the O(h) of the lowest-order velocity on two unrelated meshes; the
  vertical velocity converges to zero at first order. Accepted: the test gates that convergence,
  since a 1 % bound would need meshes of millions of tetrahedra.
- **Goal 4, 2D does not move: within rounding.** The 2D runs of `main` are reproduced
  within 7.2e-11 (generated lobule) to 6.0e-9 (ring1) in `result.zarr` and within 5.6e-12 in the
  summaries except the channel's cell step counts, rounding of the patch equilibration amplified by
  the SPT cells over 120 s; every count of the transport and the coupling is unchanged, and on the
  channel the cells' CVODE took 2 steps fewer of 9723 ([below](#2d-against-main)). Above the 1e-12
  of the goal; accepted as rounding amplified by the coupling, since no count moved.
- **BDF2 overshoots the inflow value on a steep front by 9.6 % in 3D** (2.3 % in 2D; backward Euler
  stays at 1 + 3.9e-10), accepted: the design guarantees non-negativity, not a maximum principle
  in time ([below](#bdf2-above-the-inflow-value)).

## Setup

- The runs: `slidesim run` as the example `driven_run` (the same run, with the work of the solvers
  per pass of the driven coupling) through `scripts/bench/transport.sh`, release build against
  the `native-opt` dependencies, `refinements` 0 (in 3D the fields and cells live on the meshed
  level), with `-perfusion_ksp_converged_reason` and the `snes` and `ksp` converged reasons of
  every field for the iterations. The phases are the wall times of process 0 from `summary.json`
  (`setup` includes meshing the scene: 6.5 s for the small lobule, 10.1 s for the prism, 16.8 s for
  the slab).
- The machine: an Intel Core i7-12700 (8 P-cores with 2 threads each, CPUs 0 to 15, and 4
  E-cores), **shared with other sessions and loaded during every run** (a 1-minute load average
  of 13.6 to 33, given beside each run). Each run had the 4 least busy P-core CPUs of the moment
  (`taskset`, one per core where they allowed), on 1 process with 4 threads or 2 processes with 2
  threads each, at `nice -n 10`. The wall times are those of a shared machine: the 2 process run
  of the slab shows it (below).
- The meshes: the small 3D lobule (`testdata/studies/lobules3d/small.scene.json`: one lobule of
  `lobule_radius_um` 100, vessels 15 and 12 um, walls 8 um, `interior_um` 16, height 20 um), the
  prism (`prism.scene.json`, the same at walls of 6 um), and part A's slab of the browser demo: one
  lobule of `lobule_radius_um` 300, central vein 30 um, portal tracts 25 um, `wall_um` 20,
  `interior_um` 50, `jitter` 0.1, height 150 um ([the meshes of 3D
  lobules](2026-11-lobule-3d-meshing.md)). The plan's slab with portal tracts of 24 um is refused
  by the mesher (`wall_um` 20 is above 0.8 times the radius, 19.2 um).
- The studies: the tracer of `small.study.json` (diffusion 700 um^2/s, porosity 0.15, 1 mM at the
  portal walls, the perfusion of the 2D lobules: 390 Pa to 0 Pa) on the small lobule to 1 s and,
  with the same steps of 0.05 s, on the slab to 60 s; `prism_tracer` (steps of 0.5 s to 60 s) and
  `prism_spt` (S and P with the SPT cells on the batched path, split steps of 60 s, steps of 10 s,
  to 300 s) on the prism.

## The 3D runs

| run | tetrahedra (vertices) | time, steps | CPUs, load | setup | pressure | transport | exchange, cells | output | transport per step | Newton per solve | Krylov per Newton step | pressure iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small lobule, tracer, 1 process | 18,402 (4,163) | 1 s, 20 steps | 13,8,10,14; 15.1 to 24.2 | 11.8 s | 3.4 s | 2.3 s | - | 0.9 s | 0.113 s | 5.57 | 3.75 | 1, 1 (LU) |
| prism, tracer, 1 process | 37,503 (8,036) | 60 s, 120 steps | 3,11,13,0; 15.5 to 16.5 | 13.7 s | 1.4 s | 3.3 s | - | 2.0 s | 0.027 s | 1.69 | 1.76 | 1, 1 (LU) |
| prism, SPT, 1 process | 37,503 (8,036), 37,503 cells | 300 s, 6 split steps, 14 passes, 70 steps per field | 6,8,15,10; 14.2 to 13.6 | 14.6 s | 1.3 s | 15.2 s | 0.3 s, 3.1 s | 3.4 s | 0.108 s | 5.17 (S and P) | 3.21 (S), 3.74 (P) | 1, 1 (LU) |
| slab, tracer, 1 process | 63,974 (12,855) | 60 s, 1200 steps | 7,15,13,11; 13.6 to 17.1 | 16.9 s | 3.2 s | 167.4 s | - | 1.8 s | 0.139 s | 3.37 (6.48 over the first 1 s) | 3.34 (3.57 over the first 1 s) | 1, 1 (LU) |
| slab, tracer, 2 processes | 63,974 (12,855) | 60 s, 1200 steps | 2,0,15,6; 15.4 to 31.3 | 20.6 s | 3.0 s | 632.6 s | - | 1.4 s | 0.527 s | 3.58 (6.67) | 2.89 (2.41) | 15, 16 (GAMG) |

Newton per solve is per step of BDF2 (the steps of every pass with cells); the Krylov iterations
are GMRES per Newton iteration; the pressure is solved twice (one step of iterative refinement).
No run took a step again (fallbacks and recovered steps 0), no solve failed, and on the prism the
coupling needed at most 3 passes per split step, no halving, no unconverged split step, no clamped
drive. The slab on 2 processes ends within 1.1e-11 relative of 1 process in its total mass, its
partition within 4.3 % of balance in owned vertices.

**Where the time goes.** With `refinements` 0 the multigrid of every solve has one level, its coarse
solve: on one process LU. On the slab the LU solves are 121 of the 166 s of the transport (17,598
`MatSolve`, 6.9 ms each), the mat-vecs 6 s. On 2 processes the coarse solve is `PCGAMG` (Krylov
iterations fewer, 2.89 against 3.34), and the run is 3.8 times slower, but by the load: the 1-minute
load average went from 15 to 31 during it (33 over 5 minutes, all but 4 CPUs of 0 to 19 fully busy
at its end), and its log shows the processes waiting, 279 s in `VecScatterEnd` and 157 s in
`KSPSetUp` against 0.002 s on one process. The 2 process number is therefore no measure of the
scaling; part C should time the slab on 2 processes on an idle machine. For the 3D examples of part
C (`refinements` 0, 1.3 x 10^5 to 1.8 x 10^6 tetrahedra) a direct coarse solve on one process will
dominate more as the mesh grows (its fill grows faster than the mesh in 3D): they want several
processes (`PCGAMG`) or a refined level for a real multigrid.

**Iterations from the small lobule to the slab.** The Krylov iterations per Newton step do not
grow from the small lobule (18,402 tetrahedra) to the slab (63,974): 3.75 and 3.57 over the same
first second of the same study, 0.95 times (3.34 over the slab's 60 s). The spec's finding of a
growth above 2 times is not met. At `refinements` 0 these iterations measure the linearization of
the limiter against a direct solve of the low-order matrix, not the multigrid; its growth needs a
refined level and is left to the examples of part C.

## The prism

A 3D lobule with straight vessels (`jitter` 0) is a prism of the 2D lobule, and its solution does
not depend on z: the 3D quantities over the height `H` (flows and amounts) or over `sqrt(H)` (L2
norms) are those of the 2D run. The scenes: one lobule of `lobule_radius_um` 100, central vein 15
um, portal tracts 12 um, `interior_um` 16, `refinements` 0; in 3D `H` 20 um
(`testdata/studies/lobules3d/prism.scene.json`, `prism2d.scene.json`). Each quantity is compared
against 1 % of the largest magnitude of the 2D run, and its deviation is given as a fraction of
that bound. The flow (`crates/pde/tests/prism.rs`) is compared on walls of 4 um, the runs
(`crates/slidesim/tests/prism.rs`) on the committed walls of 6 um.

| meshes | triangles | tetrahedra |
|---|---|---|
| walls of 4 um (the flow) | 2,140 | 88,294 |
| walls of 6 um (the runs) | 1,238 (678 vertices) | 37,503 (8,036 vertices) |

The 3D mesh at walls of 6 um: dihedral angles 20.4 to 146.5 degrees, the walls within 0.52 of the
mesher's tolerance; the 2D mesh: smallest angle 24.7 degrees.

**The flow, walls of 4 um** (`prism_flow_matches_2d`, 1 process):

| quantity | 2D | 3D | deviation | bound | fraction |
|---|---|---|---|---|---|
| pressure, every 3D vertex against the 2D P1 interpolant | | | 1.796 Pa | 3.900 Pa | 0.4605 |
| flow through `portal_wall` (um^2/s; 3D over H) | 7597.39 | 7588.77 | 8.62 | 75.97 | 0.1134 |
| flow through `central_wall` | -7597.39 | -7588.77 | 8.62 | 75.97 | 0.1134 |
| L2 norm of the conservative velocity (3D over sqrt(H)) | 4420.26 | 4402.25 | 18.01 | 44.20 | 0.4074 |
| vertical velocity, `‖u_z‖ / ‖u3‖` at walls of 4 um against 0.6 of the same at walls of 8 um | | 0.016741 | | 0.018775 | 0.8917 |
| *not gated:* largest pointwise difference of the velocities (um/s) | 81.95 (largest speed) | | 23.53 | | 0.287 of the largest speed |

The largest pressure deviation is at a vertex of the central wall, (2.14, -14.88, 10.79) um, where
3D has 0 (the wall's pressure) and the 2D interpolant 1.80 Pa: the 3D wall vertices lie on the
cylinder within the mesher's tolerance, the 2D wall is the chords of the circle, and at the
central vein the pressure gradient is about 11 Pa/um. The ratio of the vertical velocity falls
from 0.031292 at walls of 8 um to 0.016741 at 4 um, by 0.535 (first order is 0.5).

**The runs, walls of 6 um** (each on 1 process):

| quantity | 2D | 3D over H | fraction of the bound |
|---|---|---|---|
| tracer outlet at 15 s (mM um^2/s) | 7362.80 | 7344.40 | 0.2420 |
| tracer outlet at 30, 45, 60 s (steady) | 7601.73 | 7583.45 | 0.2404 |
| tracer total mass at 0 s (mM um^2) | 54.93 | 28.50 | 0.7218 |
| tracer total mass at 15 to 60 s | 3662.01 | 3659.40 | 0.0712 |
| SPT `cells.exchanged.S` at 150 s (mM um^2) | -82246.36 | -82186.45 | 0.0606 |
| SPT `cells.exchanged.S` at 300 s | -98807.50 | -98736.98 | 0.0714 |

The total mass at 0 s is that of the Dirichlet layer of the portal walls (the initial value 0
elsewhere), a quantity of order h of each mesh. The tracer is at its steady state by 15 s.

### The reading of goal 3

Goal 3 asks for "pressure, velocity, the outlet of a tracer and the S uptake of SPT within 1 % of
the 2D run's largest value". Pressure, flows, the outlet and total mass of the tracer and the S
uptake are read literally, each against 1 % of the largest 2D magnitude of that quantity, and
pass. The velocity is read as norms: the L2 norm of the conservative velocity passes (0.41 of its
bound at walls of 4 um, 0.83 at 6 um). **The spec's literal, pointwise reading,
`max |u3(x, y, z) - u2(x, y)| <= 0.01 max |u2|`, is missed**: the largest pointwise difference is
0.29 of the largest 2D speed at walls of 4 um and 0.49 at 6 um, 29 and 49 times the bound. **A
1 % bound on the vertical velocity is missed too**: `‖u_z‖` is 1.67 % of `‖u3‖` at walls of 4 um
(2.31 % at 6 um).

The cause is the discretization, not the 3D code: the lowest-order velocity is piecewise constant in
its normal components and linear in each element, on two meshes that share no element, so a
pointwise difference measures O(h) of either mesh; and in 3D the P1 gradient of a z-independent
pressure and zonation on unstructured tetrahedra (1 to 3 tetrahedra over the 20 um height) and the
tilted facets of the walls give a vertical velocity of order h. Accepted for the prism test, for
that reason: the flow test meshes the prism at walls of 4 um, keeps the 1 % bounds of the pressure,
the flows and the velocity norm, and replaces the 1 % bound of the vertical velocity by a gate on
its convergence, the ratio `‖u_z‖ / ‖u3‖` at walls of 4 um at most 0.6 times that at walls of 8 um
(measured 0.535; first order gives 0.5). The pointwise difference is printed, not gated. By the
trend below a 1 % vertical velocity needs walls of about 1 to 2 um on both meshes (millions of
tetrahedra); if wanted, that is a one-off measurement for part C.

The measurements of the cause, the 2D and 3D scenes changed alike (as fractions of the bounds;
the vertical velocity as the fraction of `‖u_z‖ / ‖u3‖` against 1 %, the ratio in brackets):

| walls, interior (um) | triangles | tetrahedra | pressure | flow | velocity norm | vertical velocity | pointwise (of the largest speed) |
|---|---|---|---|---|---|---|---|
| 8, 16 | 1,035 | 18,402 | 1.4750 | 0.2930 | 1.0443 | 3.13 (0.0313) | 0.550 |
| 6, 16 (the runs) | 1,238 | 37,503 | 1.0049 | 0.2404 | 0.8311 | 2.31 (0.0231) | 0.489 |
| 4, 16 (the flow test) | 2,140 | 88,294 | 0.4605 | 0.1134 | 0.4074 | 1.67 (0.0167) | 0.287 |
| 3, 16 | 3,082 | 149,865 | 0.3115 | 0.0739 | 0.2533 | 1.40 (0.0140) | 0.268 |
| 3, 8 | 3,390 | 160,958 | 0.3041 | 0.0611 | 0.2329 | 1.34 (0.0134) | 0.249 |
| 6, 16, refined once | 4,952 | 300,024 | 1.0674 | 0.1987 | 0.0636 | 1.75 (0.0175) | 0.430 |

The pressure falls with the wall size and not under uniform refinement (its largest deviation
stays at the same wall vertex: refinement keeps the facets of the coarse walls); off the walls it
is within its bound (0.79 at walls of 6 um). The vertical velocity falls about linearly with the
wall size, with the interior size scaled too, and under refinement; at walls of 6 um it is 1.6 %
of `‖u3‖` also beyond 12 um of every wall, so it is not a wall effect alone. The primal velocity
has more (3.4 %).

## BDF2 above the inflow value

A steep front entering a lobule at the cell Peclet number 100 and the Courant number 0.5
(`steep_front_stays_non_negative` and its twin `_3d` in `crates/pde/tests/positivity.rs`: the
toy lobule in 2D, the small 3D lobule) stays non-negative at every step in both dimensions, as the
design guarantees. With BDF2 its largest value overshoots the inflow value 1: by 2.3 % in 2D and
by 9.6 % in 3D (1.096). With backward Euler (`-ts_bdf_order 1`) the 3D maximum is 1 + 3.9e-10 and
the minimum 4.2e-9: the overshoot is the extrapolation of BDF2, of the second order and so not
bound-preserving (Bolley and Crouzeix 1978), not the spatial scheme, whose low-order operator and
limiter keep the bounds. Accepted: the design guarantees non-negativity, not a maximum principle
in time; a bound on the maximum would need a limiter of BDF2.

## The residual of a vertex

The conservative flux is equilibrated on the graph of each vertex patch, in both dimensions
([perfusion](../methods/perfusion.md#conservative-velocity)). Where a vertex has no facet through
which flow may leave the domain (an inner vertex, or one of walls alone) the patch problem is
singular, and its equations hold when the residual of the vertex is zero, which the discrete
Darcy equations make it up to the rounding of the refined pressure solve. That rounding has to
sit in one element of the patch: in the element of the smallest global number now, in the last
element the 2D sweep around the vertex walked before. In 2D the patch problem gives the moments
of the sweep up to rounding, so the residual of a vertex moved from the last-walked element to the
element of the smallest global number, and the 2D results moved by rounding
([below](#2d-against-main)).

## 2D against main

The yardstick of goal 4, `RTOL=1e-12 scripts/bench/bitwise_vs.sh ca1c8de`: this branch against
`main` at the point part B branched off (ca1c8de), release builds, one process and one thread,
each study to 120 s with outputs at 0, 60 and 120 s; `result.zarr` array by array relative to the
largest magnitude of each array, `summary.json` number by number relative to the largest
magnitude of its outermost array element, integers exactly. Measured at the end of part B
(0da0b47), the default studies and a second pair:

| study | result.zarr, largest | where | summary.json, largest | counts |
|---|---|---|---|---|
| generated lobule, SPT (`lobules/spt_flow`) | 7.2e-11 | `cells/S_ext__exchange` (fields: S 6.2e-12, P 3.2e-12) | 3.5e-15 | unchanged |
| ring1, SPT (`lobules/ring1_spt`) | 6.0e-9 | `fields/P` (S 1.3e-10, `cells/P_ext` 4.7e-9) | 3.5e-13 | unchanged |
| toy lobule, SPT (`cells_toy/spt`) | 1.9e-9 | `fields/P` (S 3.7e-11, `cells/P_ext` 1.5e-9) | 5.6e-12 | unchanged |
| channel, first-order uptake (`channel/study`) | 2.9e-11 | `fields/substrate` | 1.7e-13 | `cells.steps` 9721 against 9723 |

Every number of the default studies is that of the patch equilibration (measured when it came: after
its commits lobule 7.2e-11 and ring1 6.0e-9 in `result.zarr`, 3.5e-15 and 3.5e-13 in the summaries;
after the first, the per-facet backflow, 1.8e-10 and 1.4e-8). Nothing after it moved a 2D number.
The deviations sit where the rounding of the flow is amplified by the SPT cells over 120 s (the same
places as the rounding of the first generic geometry of this branch, 1.5e-10 and 1.3e-8, since made
bit for bit in 2D), and none changes a step, a pass, a retake or a build of the transport or the
coupling. In the channel the cells, on the engine path (CVODE, adaptive steps, `rtol` 1e-8), took 2
steps fewer over the run, 9721 against 9723 (with them `cells.attempts`, 6.2e-5 relative): the step
control of CVODE reacting to inputs that differ at 2.9e-11, while no count of the transport, no
split step and no pass moved.

These are above the 1e-12 of goal 4, and every one is accepted: the 2D drift of the patch
equilibration as rounding amplified by the coupling (the per-facet backflow and the residual of a
vertex in the element of the smallest global number are not bitwise by construction; [the residual
of a vertex](#the-residual-of-a-vertex)), and so are the second pair's deviations and the 2 steps of
CVODE. Goal 4 is met within rounding in this sense, not to 1e-12.

## Left for part C

Part C did the first three items and measured the fourth; the fifth stays open. `result/2` is
in [Contracts](../contracts.md#result4), the slicer in [Viewer](../viewer.md#3d-results), the
examples and their times in [the native 3D examples](2026-12-lobule-3d-examples.md), and the
browser slab in [the 3D viewer and the browser slab](2026-12-lobule-3d-viewer.md). The list as
it stood at the end of part B:

- `result/2`: a 3D run writes no `result.zarr` yet (result/1 holds triangles); it writes the VTU
  files (fields over the tetrahedra, cell values per tetrahedron) and `summary.json`. The
  generalised, versioned store with the tagged facets, and every consumer moved to it.
- The slicer: the viewer opening a 3D result on an axis-aligned slice, with the vessel walls cut
  as outlines, the probe and the time course; `scripts/render_vtu.py` renders triangles only.
- The examples: native 3D examples of perfusion and of SPT in `testdata/studies/lobules3d/`
  (`perfusion`, `spt_capacity`, `spt_flow`, `viewer_example`), the 3D example result on the docs
  site, and the slab in the live demo in the browser, at the sizes measured in
  [the meshes of 3D lobules](2026-11-lobule-3d-meshing.md).
- With the examples: their times on 1 and several processes on an idle machine, the coarse solve
  at their sizes (a direct solve on one process, `PCGAMG` on several, or a refined level), and the
  growth of the Krylov iterations per Newton step from the slab to the largest example.
- If wanted, the 1 % of the vertical velocity of the prism as a one-off measurement on fine
  meshes (walls of about 1 to 2 um).

## Reproduce

Every command from the root of the repository, with the `native-opt` dependencies
(`. deps/install/native-opt/env.sh`); the runs of this page were confined to the least busy CPUs
with `taskset -c` and `nice -n 10` (and `systemd-run --user --scope -p MemoryMax=...`), which the
commands below leave out.

The 2D yardstick (Step 1 of this page; prints one line per study and part, `identical` or `within
RTOL (largest <x>)`):

```bash
RTOL=1e-12 scripts/bench/bitwise_vs.sh ca1c8de
RTOL=1e-12 LOBULE=testdata/studies/cells_toy/spt.study.json \
    RING1=testdata/studies/channel/study.json OUT=target/bitwise/ca1c8def0-pair2 \
    scripts/bench/bitwise_vs.sh ca1c8de
```

The 3D runs (each prints the steps, the phases and, for a study with cells, the iterations per
pass; the Newton and Krylov iterations per solve and the iterations of the pressure solve are the
lines `Nonlinear <field>_ solve`, `Linear <field>_ solve` and `Linear perfusion_ solve` of
`<OUT>/<NAME>_np<n>/run.log`):

```bash
cargo build --release -p slidesim --example driven_run --bin slidesim
R=testdata/studies/lobules3d
reasons() { printf -- '-perfusion_ksp_converged_reason'; for id in "$@"; do
    printf -- ' -%s_snes_converged_reason -%s_ksp_converged_reason' "$id" "$id"; done; }
# 4 threads on 1 process, 2 per process on 2 (as in Setup)
export PROC_CPUS=6-9 OUT=target/bench/3d DRIVEN_RUN=target/release/examples/driven_run
export SLIDESIM_THREADS=4
STUDY=$R/small.study.json NPS=1 NAME=small PETSC_ARGS="$(reasons tracer)" scripts/bench/transport.sh
STUDY=$R/prism_tracer.study.json NPS=1 NAME=prism_tracer PETSC_ARGS="$(reasons tracer)" \
    scripts/bench/transport.sh
STUDY=$R/prism_spt.study.json NPS=1 NAME=prism_spt PETSC_ARGS="$(reasons S P)" \
    scripts/bench/transport.sh
# the slab: part A's slab of one lobule, the tracer study of the small lobule on it, to 60 s
jq '.mesh.lobule_radius_um = 300 | .mesh.centre.radius_um = 30 | .mesh.corner.radius_um = 25
    | .mesh.size.wall_um = 20 | .mesh.size.interior_um = 50 | .mesh.jitter = 0.1
    | .mesh.axial = {"height_um": 150, "spacing_um": 300}' $R/small.scene.json > slab.scene.json
jq --arg scene "$PWD/slab.scene.json" '.scene = $scene' $R/small.study.json > slab.study.json
STUDY=slab.study.json END=60 NPS=1 NAME=slab PETSC_ARGS="$(reasons tracer)" \
    scripts/bench/transport.sh
STUDY=slab.study.json END=60 NPS=2 NAME=slab PETSC_ARGS="$(reasons tracer)" SLIDESIM_THREADS=2 \
    scripts/bench/transport.sh
# the meshes alone: tetrahedra, vertices, angles (mesh/quality.json)
target/release/slidesim mesh slab.scene.json --out mesh
```

The prism (prints every number of [its section](#the-prism); `pde::prism` on walls of 4 um and 8
um, about 40 s; `slidesim::prism` 25 s and 66 s, debug build):

```bash
cargo nextest run -p pde -E 'binary_id(pde::prism)' --no-capture
cargo nextest run -p slidesim -E 'binary_id(slidesim::prism)' --no-capture
```

The cause measurements of the prism changed `size.wall_um` and `size.interior_um` of both
`prism.scene.json` and `prism2d.scene.json` alike (or refined both meshes once) and ran
`prism_flow_matches_2d`; the velocity in bands of distance to the walls and the primal velocity
were measured with temporary prints, not committed.

The overshoot of BDF2 (prints the lowest minimum and the highest maximum; with
`-ts_bdf_order 1` the backward Euler numbers, as a temporary change of the test's options):

```bash
cargo nextest run -p pde -E 'test(/^steep_front_stays_non_negative/)' --no-capture
```
