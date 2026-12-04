# Voxel simulator

The voxel simulator (the crate `voxel`) computes the perfusion of a block of liver and the
transport of a blood-borne substance through it on a regular grid of cubic voxels: the arterial
(A), portal (P) and venous (V) trees of a vessel set as graphs of vessel pieces, the tissue
between them as a porous medium, and the two coupled where the trees end. It is the second
engine of slidesim, beside the finite elements of the other [Methods](../index.md) pages. It
reads the same study contract, the same vessel sets and runs from the same `slidesim run`; it
needs no mesh and no PETSc, and it is built for whole vessel sets at the scale of an organ on
GPUs. In its beads mode it reproduces the physics of the finite element study
`vessels_10_ged` ([Example studies](../../examples.md#gadoxetate-through-the-tissue)), which is
its reference.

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
terminals as well-model exchange terms instead of carved beads. Each of these is checked against
an exact reference: the finite elements in the beads mode, the tree's own graph solution in the
trees mode.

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
porous compartments ([Michler et al. 2013](#references); [Debbaut et al. 2014](#references);
[Rohan et al. 2018](#references); [Ricken and Lambers 2019](#references)). Here the trees keep
their topology instead: a vessel thinner than a voxel keeps its exact resistance, volume and
transit time.

## A run

```mermaid
flowchart TB
  subgraph once["once per run"]
    direction LR
    S["study, scene<br/>and vessel set"] --> G["grid"]
    G --> V["vessel graph"]
    G --> F["volume fractions"]
    V --> P["perfusion problem"]
    F --> P
    P --> Q["steady perfusion"]
  end
  subgraph loop["each split step, to the end time (planned)"]
    direction LR
    T["transport, τ/2"] --> C["cell models, τ"]
    C --> T2["transport, τ/2"]
    T2 -->|next step| T
    T2 --> O["MRI and CT"]
  end
  once --> loop
  once --> R["result/3 and summary.json"]
  loop --> R
  classDef planned stroke-dasharray: 5 4
  class loop,T,C,T2,O planned
```

The steps of the first row and the store run today; the dashed steps are planned, with the
split step \(\tau\) of the coupling ([Cell models](cells.md#coupling-strang-splitting)). The
pressure is solved once per run: the volume fractions and the conductances do not change during
a run (growth and shrinkage, which would change them, are the second project of the roadmap).

## What runs today

| Part | Page | State |
| --- | --- | --- |
| Grid, vessel graph, volume fractions | [Grid and geometry](geometry.md) | implemented |
| Perfusion problem: faces, beads, wells, roots | [Perfusion](perfusion.md) | implemented |
| Perfusion solve on the CPU (double precision, the reference) | [Linear solver](solver.md) | implemented |
| Perfusion solve on an NVIDIA GPU (CUDA, single-precision multigrid) | [Linear solver](solver.md#on-the-gpu) | in progress |
| `result/3` with the static properties and the vessels, `slidesim run --device cpu` | [Result store](store.md) | implemented |
| Transport: explicit finite volumes, multirate, CPU and GPU | [Transport](transport.md) | planned |
| Cell models on the GPU and their coupling | [Cell models](cells.md) | integrator released (sbmlsim-core 0.69.0), coupling planned |
| MRI and CT signal, region curves | [Observation](observation.md) | planned |
| 3D viewer of the pyramids | [Result store](store.md#reading-the-pyramids) | planned |
| 20 um windows, comparison with the finite elements, performance | - | planned |

The work is organized in five plans: the engine (grid, trees, perfusion, transport, store), the
`cuda` target of sbmlsim-core, the cell coupling and the observation, the viewer, and the windows
with the validation. Numbers quoted on these pages as "set 10 measurements" come from the test
runs of the engine on one workstation; the performance gates of the design are judged in the
last plan.

## Units and notation

The engine works in um, s, Pa and mM, as the finite elements do: flows in um^3/s, conductances
in um^3/(s Pa), amounts in mM um^3.

| Symbol | Meaning | Units |
| --- | --- | --- |
| \(h\) | voxel edge (`mesh.voxel_um`) | um |
| \(\theta_i\) | tissue fraction of voxel \(i\), \(1 - f_i\) with the lumen fraction \(f_i\) | 1 |
| \(\phi\) | blood share of the tissue (`porosity` of the field) | 1 |
| \(k\) | permeability of the tissue (`perfusion.k_across`) | um^2 |
| \(\mu\) | blood viscosity (`perfusion.viscosity`) | Pa s |
| \(\sigma = k / \mu\) | conductivity of the tissue | um^2/(Pa s) |
| \(p_i, p_n\) | pressure of voxel \(i\), of vessel node \(n\) | Pa |
| \(G\) | conductance (flow per pressure difference) | um^3/(s Pa) |
| \(Q\) | volumetric flow | um^3/s |
| \(r, L\) | radius and length of a vessel piece | um |
| \(u\) | concentration | mM |

A voxel study names a scene of `mesh.format` `voxels`: the vessel set (`path`), the box
(`bounds_um`, a whole number of voxels along each axis), `voxel_um`, the terminal mode
(`terminals`: `beads` or `trees`) and its radius (`bead_um` or `terminal_ball_um`), and whether
the lumen is carved from the tissue (`carve_lumen`). The two studies of
`testdata/studies/voxels` run set 10 in each mode:

```bash
slidesim run testdata/studies/voxels/vessels_10_ged_beads.study.json --out out --device cpu
```

## The pages

- [Grid and geometry](geometry.md): the voxel grid, the trees as graphs of pieces (voxel
  traversal, merging of slivers, pressure points), the volume fractions.
- [Perfusion](perfusion.md): Darcy in the tissue, Poiseuille along the trees, the face
  conductances, the beads and the wells with the derivation of the well conductance, the roots.
- [Linear solver](solver.md): the symmetric positive definite system, the conjugate gradient,
  the block Gauss-Seidel preconditioner with the exact tree solve and the multigrid, precision
  and determinism.
- [Transport](transport.md): conservative explicit finite volumes, MUSCL with the van Leer
  limiter, SSP-RK2, the CFL condition and multirate face levels.
- [Cell models](cells.md): the per-voxel ODE with Rodas3 on the GPU, the sparse LU, Strang
  splitting with the transport.
- [Observation](observation.md): MRI by the spoiled gradient echo with fast water exchange, CT
  as linear Hounsfield units.
- [Result store](store.md): `result/3`, OME-Zarr 0.5 multiscale images on Zarr v3, 3D pyramids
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
