# Voxel simulator

The voxel simulator (the crate `voxel`) computes the perfusion of a block of liver and the
transport of a blood-borne substance through it on a regular grid of cubic voxels: the arterial
(A), portal (P) and venous (V) trees of a vessel set as graphs of vessel pieces, the tissue
between them as a porous medium, and the two coupled where the trees end. It is the second engine
of voxstrata, beside the finite elements of the other [Methods](../index.md) pages. It reads the
same study contract, the same vessel sets and runs from the same `voxstrata run`; it needs no mesh
and no PETSc, and it is built for whole vessel sets at the scale of an organ on GPUs: the
perfusion solve, the transport of the fields, the cell models in every voxel and the MRI and CT
of the tissue run on the CPU and on an NVIDIA GPU today. In its
beads mode it models the physics of the finite element study `vessels_10_ged` ([Example
studies](../../examples.md#gadoxetate-through-the-tissue)); its goal is speed and scale, and the
agreement with the finite elements is not part of its validation.

This section introduces the method to someone joining the work: the model and its equations,
where they come from, how they are discretized and solved, and which parts run today. Each page
opens with what is implemented and what is planned.

## Why voxels

The finite element vessel model meshes the tissue around every terminal of the trees, carves a
bead per terminal and runs a cell model per element. Measured on a shared 256-core machine (32
processes per run, the gadoxetate study `vessels_*_ged`), its cost grows with the terminals:

| Vessel set | Terminals | Tetrahedra | Meshing (one process) | Simulation | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 10 | 33 | 1.13 M | 131 s | about 316 s for 300 s | 40 GB |
| 100 | 303 | 10.5 M | 1363 s | 7109 s for the first 5 s only | 329 GB |
| 1000 | 3003 | 36 M | 68 min | never reached (about 1 TB needed) | - |

Set 10 carves beads of the terminal vessel's radius; set 1000 carves smaller beads of 400 um, so
its count of tetrahedra does not compare directly with the rows above.

The causes are structural: the meshing is serial and superlinear, every terminal is a bead the
mesh must resolve (at set 1000 the beads percolate and sever the domain,
[Meshing](../meshing.md#why-a-terminal-can-be-a-point)), the implicit transport hits its
iteration cap and halves its step, and a cell model per element costs 22 to 35 KB. The target
of the work is far beyond set 1000: synthetic trees of a rat liver with 100,000 terminals per
tree, 400,000 in all. A rat liver is about 12 cm^3 and holds on the order of 100,000 lobules, so
a terminal is roughly the inflow of one lobule. At 20 um the liver is about 1.5e9 voxels, a
lobule about 25 voxels across and a voxel about one hepatocyte; the sinusoids (7 to 10 um) stay
averaged.

A regular grid removes the mesh and with it most of these costs:

- no meshing, and a domain decomposition that is a split of index ranges;
- matrix-free stencils of 7 points with regular memory access, which suit GPUs;
- geometric multigrid for the elliptic solves, by coarsening the grid by 2 along each axis;
- outputs as multi-resolution pyramids by block averaging, and MRI or CT voxels as blocks of
  fine voxels, so that one run gives organ curves and slide-level patterns.

What a grid does not resolve, the model carries in other ways: the vessels as graphs with their
true lengths and radii (no staircase), the lumen as a volume fraction of each voxel, and the
terminals as well-model exchange terms instead of carved beads. The trees mode is checked
against the tree's own graph solution.

## The model

Every voxel holds overlapping compartments with volume fractions that are fixed during a run:

| Compartment | Volume in a voxel | Flow | Unknowns |
| --- | --- | --- | --- |
| vessel lumen of the A, P and V trees | \(\pi r^2 L\) per vessel piece in the voxel | Poiseuille along the graph of pieces | a pressure and a concentration per piece |
| sinusoidal blood | \(\phi\, \theta\, h^3\) | Darcy through the voxel faces | a pressure and a concentration per voxel |
| hepatocytes | \((1 - \phi)\, \theta\, h^3\) | none | the states of a cell model per voxel |

with the voxel edge \(h\), the tissue fraction \(\theta\) (the share of the voxel outside the
vessels' lumen) and the blood share \(\phi\) of the tissue (the porosity of the study, 0.15 in
the gadoxetate studies). The trees and the tissue exchange blood only where the trees end: in
the trees mode through a well per terminal, in the beads mode through Dirichlet balls as the
finite elements do. This is a two-compartment model of a vessel network embedded in a porous
medium, the discrete form of the 1D-3D coupled models of tissue perfusion ([D'Angelo and
Quarteroni 2008](#references); [Koch et al. 2020](#references)) and a relative of the
multi-compartment Darcy models of the liver and of the heart, which treat the vessels as further
porous compartments ([Michler et al. 2013](#references); [Rohan et al. 2018](#references)); for
the liver lobule as a porous medium see [Debbaut et al. (2014)](#references) and the review of
[Ricken and Lambers (2019)](#references). Here the trees keep their topology instead: a vessel
thinner than a voxel keeps its exact resistance, volume and transit time.

!!! note "Assumptions and limits"

    - The perfusion is steady and the geometry rigid: no pulsatility, no compliance of the
      walls, no growth or shrinkage during a run.
    - Blood is a Newtonian fluid of one viscosity in every vessel; the lower apparent viscosity
      of the smallest vessels (the Fåhræus-Lindqvist effect) is not modelled.
    - The tissue is an isotropic porous medium; an anisotropic permeability is refused.
    - Along the vessels a substance is carried by advection alone: no Taylor dispersion.
    - The faces of the box are closed; a vessel cut by the box ends there, a dead end.

**Two terminal modes.** A study chooses how the trees meet the tissue (`mesh.terminals`):

| | Beads | Trees |
| --- | --- | --- |
| Purpose | the finite element study's model on a grid | whole vessel sets, the target |
| Trees | not simulated | graphs of vessel pieces with Poiseuille flow |
| Terminal | Dirichlet voxels within the bead radius, at the pressure of its tree | a well: a conductance from the terminal node to the voxels of a ball |
| Pressures given at | the beads (`A_terminal`, `P_terminal`, `V_terminal`) | the roots (`A_root`, `P_root`, `V_root`) |
| Lumen | not carved, every voxel is tissue | carved from the tissue by the volume fractions |
| Details | [Beads mode](perfusion.md#beads-mode-the-finite-element-equivalent) | [Trees mode](perfusion.md#trees-mode-terminals-as-wells) |

## A run

<figure class="vx-figure">
--8<-- "methods/voxel/run-pipeline.svg"
<figcaption>The steps of a run, all of them implemented. A study with cell models couples them
to the transport in each split step by
<a href="cells/#coupling-strang-splitting">Strang splitting</a>; one without them transports
from stop to stop. The region curves are taken at the curve and output times, the MRI and CT
images at the output times, each after the split step that ends there.</figcaption>
</figure>

The pressure is solved once per run: the volume fractions and the conductances do not change
during a run (growth and shrinkage, which would change them, are a later stage of the work).
The flows of the steady perfusion then drive the transport over every split step of length
\(\tau\).

## What runs today

| Part | Page | State |
| --- | --- | --- |
| Grid, vessel graph, volume fractions | [Grid and geometry](geometry.md) | implemented |
| Perfusion problem: faces, beads, wells, roots | [Perfusion](perfusion.md) | implemented |
| Perfusion solve on the CPU (double precision, the reference) | [Linear solver](solver.md) | implemented |
| Perfusion solve on an NVIDIA GPU (CUDA; conjugate gradient in double, multigrid in single or double) | [Linear solver](solver.md#on-the-gpu) | implemented |
| `result/5` with the properties, the fields over time, the vessels with their lumen concentrations and the totals; `voxstrata run --device auto, cpu or cuda` | [Result store](store.md) | implemented |
| Transport: implicit upwind sweep, CPU and GPU, in `voxstrata run` | [Transport](transport.md) | implemented |
| The vessel trees as pure delays: the routes, the delays and the pieces | [The trees as delays](trees.md) | in progress: the routes, the delays and the pieces built; the transport on them planned |
| Cell models and their coupling | [Cell models](cells.md) | coupling by Strang splitting on the CPU and on the GPU implemented (integrator from sbmlsim-core 0.74.0) |
| The gadoxetate model: its variant, the compartments in litres, the bile phase | [The gadoxetate model](gadoxetate.md) | implemented: the model, its compartments, the bile solve with the calibrated permeability, the bile field, the cells coupled to both phases and their observation; the shipped study of the hepatobiliary phase |
| MRI and CT signal, region curves, on the CPU and on the GPU | [Observation](observation.md) | implemented |
| 3D viewer of the pyramids | [Result store](store.md#reading-the-pyramids) | planned |
| 20 um windows, performance | - | planned |

The work proceeds in stages: the engine (grid, trees, perfusion, transport, store), the GPU
target of the cell models in sbmlsim-core, the coupling of the cell models with the observation
operators (these three done), the 3D viewer, and last the 20 um windows of the liver and the
performance work.
Numbers quoted on these pages as "set 10 measurements" come from runs of the release build of the engine on set 10, on a workstation
(CPU, Intel Core i7-12700) or on a machine with an NVIDIA RTX 4090 and two AMD EPYC 7763 (GPU
and its CPU comparison), with the threads stated with each.

## Units and notation

The engine works in um, s, Pa and mM, as the finite elements do: flows in um^3/s, conductances
in um^3/(s Pa), amounts in mM um^3. The table lists the symbols by the page that introduces
them; a symbol keeps its meaning across the pages. An index \(i\) or \(j\) is a voxel's linear
index (on [Grid and geometry](geometry.md) \((i, j, k)\) are also its indices along the axes),
\(n\) or \(n'\) a node of the trees, \(a\) and \(b\) the two ends of an edge of the trees or a
face of the transport, and \(\chi\) a compartment of a voxel.

| Symbol | Meaning | Units |
| --- | --- | --- |
| **Grid and geometry** | | |
| \(h\) | voxel edge (`mesh.voxel_um`) | um |
| \(\mathbf{x}_{\min}\), \(n_x, n_y, n_z\) | lower corner of the box, voxels along each axis | um, 1 |
| \(\xi\) | an axis, \(x\), \(y\) or \(z\) | |
| \(L_n\), \(r_n\), \(V_n\) | length, radius and lumen volume \(\pi r_n^2 L_n\) of the piece of node \(n\) | um, um, um^3 |
| \(L^{\mathrm{d}}_a\), \(L^{\mathrm{u}}_b\) | part of a piece after (d) or before (u) its pressure point | um |
| \(L_s\), \(r_s\) | length and radius of a whole segment \(s\) | um |
| \(\mu\) | blood viscosity (`perfusion.viscosity`) | Pa s |
| \(G_{ab}\), \(G_{\text{root}}\) | conductance of an edge of the trees, of a root to its node | um^3/(s Pa) |
| \(f_i\), \(\theta_i = 1 - f_i\) | lumen fraction and tissue fraction of voxel \(i\) | 1 |
| **Perfusion** | | |
| \(\kappa\) | permeability of the tissue (`perfusion.k_across`) | um^2 |
| \(\sigma = \kappa / \mu\) | conductivity of the tissue | um^2/(Pa s) |
| \(p_i\), \(p_n\) | pressure of voxel \(i\), of node \(n\) | Pa |
| \(q\) | blood put into the tissue per volume | 1/s |
| \(G_{ij}\) | conductance of the face between voxels \(i\) and \(j\) | um^3/(s Pa) |
| \(Q\) | volumetric flow | um^3/s |
| \(R_b\), \(r_w\) | bead radius, lumen radius of a terminal's vessel | um |
| \(R\), \(r_e = 5R/6\) | radius of a terminal's ball, equivalent radius of the well | um |
| \(G\) (well), \(g_{ni} = G_{\text{eff}}\,\omega_i\) | conductance of a well, the share of voxel \(i\) | um^3/(s Pa) |
| \(p_w\) | pressure at the opening of a terminal's vessel | Pa |
| \(G_{\text{term}}\), \(G_{\text{eff}}\) | terminal conductance of a tree's unresolved vessels, its series with the well | um^3/(s Pa) |
| \(s_i\), \(\omega_i\) | share of the samples of voxel \(i\) in the ball, weight of voxel \(i\) in the well | 1 |
| **Linear solver** | | |
| \(A_{tt}\), \(A_{nn}\), \(A_{tn} = A_{nt}^T\) | blocks of the matrix: tissue, nodes, couplings | um^3/(s Pa) |
| \(P\), \(E\), \(\tilde A_{tt}\) | block diagonal and lower block of the preconditioner, the tissue operator one V-cycle inverts | |
| \(\mathcal{M}\), \(\epsilon_{\text{mach}}\) | sum of \(\lvert A \rvert\, \lvert \mathbf{x} \rvert + \lvert \mathbf{b} \rvert\) over the unknowns, machine epsilon of double precision (\(2^{-52}\)) | um^3/s, 1 |
| \(Q_{\text{in}}\) | flow into the domain | um^3/s |
| \(G^{h}\), \(G^{2h}\) | a face's conductance on a level and on the next coarser one | um^3/(s Pa) |
| **Transport** | | |
| \(u\) | concentration in the blood | mM |
| \(\phi\) | blood share of the tissue (`porosity` of the field) | 1 |
| \(d\) | diffusion coefficient of the field | um^2/s |
| \(\mathbf{w}\) | Darcy flux of the perfusion | um/s |
| \(S_c\) | storage of a cell: blood volume \(\phi\,\theta\,h^3\) or lumen \(V_n\) | um^3 |
| \(Q_f\), \(D_f\), \(F_f\) | flow, diffusive conductance and flux of a face \(f\) | um^3/s, um^3/s, mM um^3/s |
| \(d_c\) | continuity residual of a cell: the net outflow of its faces' flows | um^3/s |
| \(\Delta t\) | time step of the transport (`time.dt`) | s |
| \(\ell\) | a level of a pyramid (voxels of \(2^\ell h\)) | 1 |
| \(q_{\text{in}}\) | sum of the flows into a cell | um^3/s |
| \(N_w\) | number of wavefronts of the sweep (its depth) | 1 |
| **Cell models** | | |
| \(\mathbf{y}_v\), \(\lambda_v\) | states and parameters of the cell model of voxel \(v\) | mM, various |
| \(\tau\) | split step of the coupling | s |
| \(\delta\) | step of the Rosenbrock integrator | s |
| \(J\), \(\gamma\) | Jacobian of the model, the Rosenbrock method's diagonal coefficient | 1/s, 1 |
| **Observation** | | |
| \(T_1\), \(T_2^*\) | relaxation times of a voxel (\(T_{1,0}\), \(T_{2,0}^*\) without agent) | s |
| \(r_{1,\chi}\), \(r_{2,\chi}^*\) | relaxivities of the agent in compartment \(\chi\) | 1/(mM s) |
| \(\epsilon_\chi\), \(u_\chi\) | volume share and concentration of compartment \(\chi\) | 1, mM |
| \(T_R\), \(T_E\), \(\alpha\) | repetition time, echo time, flip angle | s, s, rad |
| \(\mathcal S\) | MRI signal | arbitrary |
| \(\eta_\chi\) | CT attenuation per concentration in compartment \(\chi\) | HU/mM |
| **Result store** | | |
| \(V_i\) | weight of voxel \(i\) in a pyramid: the volume of the quantity's compartment | um^3 |

Two families of subscripted symbols keep the names of their fields and are not radii or the flip
angle: the relaxivities \(r_{1,\chi}\), \(r_{2,\chi}^*\) of the MRI, and the coefficients
\(\alpha_i\), \(a_{ij}\), \(c_{ij}\), \(\gamma_i\), \(m_i\) of the Rosenbrock method.

## Running a study and the tests

A voxel study names a scene of `mesh.format` `voxels`: the vessel set (`path`), the box
(`bounds_um`, a whole number of voxels along each axis), `voxel_um`, the terminal mode
(`terminals`: `beads` or `trees`) and its radius (`bead_um` or `terminal_ball_um`), and whether
the lumen is carved from the tissue (`carve_lumen`). The study's `voxel.precision` (`single` by
default, or `double`) sets the precision on a GPU; the CPU always computes in double. Two
studies of `testdata/studies/voxels` run the transport of set 10 at 400 um for 300 s in each mode,
a third the beads mode for its first 10 s, and two more add the gadoxetate cell model in every
tissue voxel, the MRI at 3 T and the curves of a periportal and a pericentral region
([Observation](observation.md#region-curves)):

```bash
# About 13 s on an RTX 4090; about 140 s on 8 CPU threads (--device auto falls back to
# the CPU without a GPU).
voxstrata run testdata/studies/voxels/vessels_10_ged_trees.study.json --out out
# About 9 s on an RTX 4090; about 100 s on 8 CPU threads.
voxstrata run testdata/studies/voxels/vessels_10_ged_beads.study.json --out out
# About 1 s on an RTX 4090; about 6 s on 8 CPU threads.
voxstrata run testdata/studies/voxels/vessels_10_ged_beads_10s.study.json --out out --device cpu
# With the cells, MRI and the regions: about 170 s with beads and 180 s with trees on 8 CPU
# threads of an Intel Core i7-12700.
voxstrata run testdata/studies/voxels/vessels_10_ged_beads_cells.study.json --out out --device cpu
voxstrata run testdata/studies/voxels/vessels_10_ged_trees_cells.study.json --out out --device cpu
```

The times are those of a release build (set 10 at 400 um, 3.1e6 voxels, 1200 steps of 0.25 s). The
first three studies were measured on 2026-12-06 on 8 threads of an AMD EPYC 7763 and on one RTX 4090
with 32 host threads; the two cell studies on 2026-12-07 on the CPU only, on 8 threads of an Intel
Core i7-12700 (167 s with beads, 182 s with trees, about 1 GB of memory each). A run tells its
progress on stderr: a line at the start of each phase and, during a field's transport, at each
output time and at most every 30 s, with the simulated time, the steps, the wall time and the time
left ([The voxel engine](../../usage.md#the-voxel-engine)).

`--device auto` (the default) runs on CUDA device 0 where one opens and otherwise on the CPU, with
one line on stderr that says why; `--device cpu` and `--device cuda` choose. Once a device has
opened, a failed solve on it fails the run; there is no fallback then. The summary records the
device and the precision used ([voxel-summary/2](../../contracts.md#voxel-summary2)). The scene's
keys, the study's `voxel` options and the checks of a study are in
[the contracts](../../contracts.md#the-voxel-engine), the command line in
[Usage](../../usage.md#the-voxel-engine).

The tests of the engine run with `cargo test -p voxel`. The tests of the GPU (`perfusion_cuda`,
`device_plan`, `sweep_cuda`, `run_cuda`, `residual`, `cells_cuda`, `observe_cuda` and
`exit_cuda`) pass with a message where no CUDA device opens; on a machine with one, `VOXSTRATA_REQUIRE_CUDA=1 cargo test -p
voxel` makes a missing device an error.

| Page | Code (`crates/voxel/`) | Tests (`crates/voxel/tests/`) |
| --- | --- | --- |
| [Grid and geometry](geometry.md) | `src/grid.rs`, `src/clip.rs`, `src/graph.rs`, `src/fractions.rs` | `grid.rs`, `graph.rs`, `fractions.rs` |
| [Perfusion](perfusion.md) | `src/problem.rs` | `problem.rs`, `perfusion.rs` |
| [Linear solver](solver.md) | `src/perfusion/` (`cpu.rs`, `tree.rs`, `multigrid.rs`, `cuda.rs`), `src/cuda/`, `kernels/`, `src/device.rs` (the device and precision of a solve) | `perfusion.rs`, `perfusion_cuda.rs` |
| [Transport](transport.md) | `src/transport/` (`plan.rs`, `order.rs`, `wells.rs`, `sweep.rs`, `device_plan.rs`, `device_plan/view.rs`, `gpu.rs`, `pyramid.rs`), `kernels/` (`plan.cu`, `sweep.cu`, `pyramid.cu`, `scan.cuh`), `src/cuda/scan.rs`, `src/run/transport.rs` | `order.rs`, `sweep.rs`, `accuracy.rs`, `transport.rs`, `device_plan.rs`, `sweep_cuda.rs`, `run_cuda.rs` |
| [The trees as delays](trees.md) | `src/trees/` (`graph.rs`, `routes.rs`, `delay.rs`, `split.rs`, `pieces.rs`), `examples/tree_delays.rs` | `trees.rs`, `accuracy.rs` (the frozen extracts of today's trees mode) |
| [Cell models](cells.md) | `src/cells/` (`model.rs`, `coupling.rs`, `cpu.rs`, `gpu.rs`), `kernels/cells.cu`, `src/run/steps.rs` (the Strang loop) | `cells_model.rs`, `cells.rs`, `cells_run.rs`, `cells_cuda.rs`, `run_cuda.rs` |
| [Observation](observation.md) | `src/observe/` (`mod.rs`, `lumen.rs`, `regions.rs`, `signal.rs`, `cpu.rs`, `gpu.rs`), `kernels/observe.cu`, `src/reduce.rs`, `kernels/reduce.cuh` | `observe.rs`, `observe_cuda.rs`, `reduce.rs`, `cells_run.rs` (the shipped cell studies) |
| [Result store](store.md) | `src/store/` (`mod.rs`, `multiscale.rs`), `src/run.rs`, `src/run/output.rs`, `src/cuda/download.rs` | `store.rs` |

## The pages

- [Grid and geometry](geometry.md): the voxel grid, the trees as graphs of pieces (voxel
  traversal, merging of slivers, pressure points), the volume fractions.
- [Perfusion](perfusion.md): Darcy in the tissue, Poiseuille along the trees, the face
  conductances, the beads and the wells with the derivation of the well conductance, the roots.
- [Linear solver](solver.md): the symmetric positive definite system, the conjugate gradient,
  the block Gauss-Seidel preconditioner with the exact tree solve and the multigrid, precision
  and determinism.
- [Transport](transport.md): conservative finite volumes, the implicit upwind sweep in the order of
  the flows' acyclic graph, the implicit diffusion after it, accuracy and the GPU's wavefronts.
- [The trees as delays](trees.md): the vessel trees as exact plug-flow delays, the routes from
  inlets to outlets with their shares and delays, the sub-step rule, the measured delays of every
  tree and the memory they take.
- [Cell models](cells.md): the per-voxel ODE with Rodas3 on the GPU, the sparse LU, Strang
  splitting with the transport, the closed voxel and the projection onto the conservation laws.
- [The gadoxetate model](gadoxetate.md): the liver model of gadoxetate and its variant, the
  voxel's blood, hepatocytes and bile in litres, the bile phase that flows to the biliary tree,
  the coupling of both fields and the cells over a split step, the balances of fluid and agent.
- [Observation](observation.md): the compartments of a voxel and its lumen, MRI by the spoiled
  gradient echo with fast water exchange, CT as linear Hounsfield units, the region curves.
- [Result store](store.md): `result/5`, OME-Zarr 0.5 multiscale images on Zarr v3, 3D pyramids
  and sharding.

## References

- D'Angelo C, Quarteroni A (2008). On the coupling of 1D and 3D diffusion-reaction equations:
  application to tissue perfusion problems. *Math. Models Methods Appl. Sci.* 18(8):1481-1504.
  [doi:10.1142/S0218202508003108](https://doi.org/10.1142/S0218202508003108)
- Debbaut C, Vierendeels J, Siggers JH, Repetto R, Monbaliu D, Segers P (2014). A 3D porous
  media liver lobule model: the importance of vascular septa and anisotropic permeability for
  homogeneous perfusion. *Comput. Methods Biomech. Biomed. Eng.* 17(12):1295-1310.
  [doi:10.1080/10255842.2012.744399](https://doi.org/10.1080/10255842.2012.744399)
- Koch T, Schneider M, Helmig R, Jenny P (2020). Modeling tissue perfusion in terms of 1d-3d
  embedded mixed-dimension coupled problems with distributed sources. *J. Comput. Phys.*
  410:109370. [doi:10.1016/j.jcp.2020.109370](https://doi.org/10.1016/j.jcp.2020.109370)
- Michler C, Cookson AN, Chabiniok R, Hyde E, Lee J, Sinclair M, Sochi T, Goyal A, Vigueras G,
  Nordsletten DA, Smith NP (2013). A computationally efficient framework for the simulation of
  cardiac perfusion using a multi-compartment Darcy porous-media flow model. *Int. J. Numer.
  Methods Biomed. Eng.* 29(2):217-232. [doi:10.1002/cnm.2520](https://doi.org/10.1002/cnm.2520)
- Ricken T, Lambers L (2019). On computational approaches of liver lobule function and perfusion
  simulation. *GAMM-Mitteilungen* 42(4):e201900016.
  [doi:10.1002/gamm.201900016](https://doi.org/10.1002/gamm.201900016)
- Rohan E, Lukeš V, Jonášová A (2018). Modeling of the contrast-enhanced perfusion test in liver
  based on the multi-compartment flow in porous media. *J. Math. Biol.* 77(2):421-454.
  [doi:10.1007/s00285-018-1209-y](https://doi.org/10.1007/s00285-018-1209-y)
