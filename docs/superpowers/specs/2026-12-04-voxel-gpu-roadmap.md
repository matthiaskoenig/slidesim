# Voxel-grid GPU liver simulation: brainstorm record and roadmap

Status: brainstorm outcome, agreed direction and project order (2026-12-04). This is not yet
the design document for project 1; that is the next step.

## Why

The current unstructured FEM vessel model does not scale. Measured on hu-gpu (c621af5,
32 processes per run, gadoxetate vessel study `vessels_*_ged`):

| Set | Tetrahedra | Meshing (rank 0) | Simulation | Peak memory |
|---|---|---|---|---|
| 10, beads at terminal radius | 1.13 M | 131 s | ~316 s for 300 s | 40 GB |
| 100 | 10.5 M | 1363 s | 7109 s for the first 5 s only (days projected) | 329 GB |
| 1000, 400 µm beads | 36 M | 68 min | never reached (~1 TB needed) | - |

Costs that grow with the number of terminals:

- serial, superlinear meshing on rank 0;
- every terminal is a carved bead the mesh has to resolve (bead radius = max(bead_um,
  terminal radius));
- the gadoxetate KSP hits its iteration cap and halves dt (87 % of KSPSolve); a lower cap
  (`-ged_ksp_max_it 100`) makes the run fail instead of faster;
- 22-35 KB per element for the per-element cell models.

Target: synthetic rat liver trees with 100,000 terminals per tree (400,000 in total), on GPU
clusters. A rat liver is about 12 cm³ with on the order of 100,000 lobules, so a terminal is
roughly one lobule's inflow, not a geometric object to mesh around.

Raw results: `~/results/slidesim/vessels-scaling-c621af5/`.

## Goals

1. **Organ-level curves first:** MRI signal, CT contrast and amounts per region over time,
   on voxels at MRI/CT resolution, driven by the synthetic trees.
2. **Slide-level patterns second:** per-lobule zonation and local composition effects,
   comparable to histology slides.
3. **One system for both,** so every speedup applies to both levels.
4. **Exact small references:** the current unstructured FEM (sets 10 and 100, single
   lobules) stays the benchmark every simplification is measured against.

## Non-goals and anti-goals

- No stress, shear or elasticity. No full mechanics model.
- No anisotropy tensors per voxel. Composition per voxel covers tissue; vessel direction
  lives in face conductances (below).
- Not a tuning of the current FEM to reach 400,000 terminals. The FEM remains the reference
  for small cases only.

## Inputs (decided by the user)

- Trees come from synthetic generation algorithms. The total liver volume and the trees are
  inputs.
- Vessel transport is solved inside the same PDE system as the tissue, not as a separate 1D
  model.

## Agreed direction

### One structured voxel grid

- Regular grid of cubes: no meshing, trivial domain decomposition, matrix-free 6-neighbour
  stencils on GPUs, geometric multigrid for elliptic solves.
- Target resolution 20 µm for the whole liver: about 1.5e9 voxels. Lobules are about 25
  voxels across, about one hepatocyte per voxel. Sinusoids (7-10 µm) stay averaged.
- Development on hu-gpu (5x RTX 4090) at 40-50 µm or in windows; production at 20 µm on
  H100/H200/B200-class GPUs.
- MRI/CT values by block averaging (100-200 µm voxels are 5³-10³ fine voxels), so one run
  gives both the organ curves and the slide-level patterns.
- Output as multi-resolution pyramids (one field at one time is about 6 GB in single
  precision at 20 µm), as the viewer already does for slides.

### Multi-compartment perfusion and transport

- Every voxel holds overlapping compartments with volume fraction, pressure and
  concentrations: arterial, portal, venous blood (optionally split by vessel size),
  sinusoidal blood, hepatocytes, fat and further phases. Multi-compartment Darcy, as in
  Debbaut et al. and Ricken and Lambers.
- **Vessels are their own compartments.** Blood in a vessel compartment flows only to
  neighbours that contain the same compartment, and leaves into the sinusoids only at
  terminals.
- **Vessel direction lives on voxel faces:** the tree is drawn into the grid once, setting
  face conductances from the Poiseuille radius. A vessel in x opens the x faces and leaves
  the others closed, so even vessels about one voxel wide keep their full flow.
  - Caveat: diagonal vessels become staircases up to about 1.7x too long. Fix by setting
    face conductances from the true vessel length, or by connecting diagonal neighbours.
    Decided in the design and checked against the exact model.
- Vessels thinner than a voxel are averaged per voxel into the compartment's volume
  fraction and conductances.
- **Terminals are exchange terms** (the reservoir-simulation "well model") from vessel blood
  into sinusoidal blood in the voxel they end in. No beads, no meshing, no overlapping
  terminals.
- Tissue perfusion starts isotropic; measured sinusoid anisotropy (1.5-2x along the
  portal-central axis) is tested against the exact 3D lobule models before deciding whether
  it matters.
- Transport options from weather and climate codes: semi-Lagrangian advection (stable at
  large time steps), local time stepping, time-scale separation between transport, cell
  models and growth.

### Composition drives everything

- Each voxel has a composition (fractions of hepatocytes, sinusoids, vessel compartments,
  fat, glycogen, collagen, tumour, ...).
- Composition sets the flow permeability (for example Kozeny-Carman), the growth resistance
  and the cell-model parameters (together with the zonation position).

### Growth and shrinkage (Eulerian, resistance based)

- Fat, glycogen, tumour and collagen change over minutes to hours. Each phase has its own
  rate, positive or negative.
- The net volume change per voxel drives a "growth pressure"; tissue moves along its
  gradient with a mobility set by the composition (collagen-rich barely moves, fat-rich
  moves easily). Same Poisson-type equation as perfusion pressure, same multigrid, warm
  started, one or two V-cycles per growth update.
- Part of a voxel's growth can be absorbed locally by squeezing its sinusoid fraction,
  which raises flow resistance without mechanics.
- Volume fractions always sum to 1. Conservative, flux-limited finite-volume advection keeps
  fractions non-negative and volume exact. Shrinkage is the same process with a negative
  rate; neighbouring tissue flows in.
- The liver surface is a moving interface on the fixed grid. **A thin high-resistance
  capsule layer** (Glisson's capsule) and **a surroundings phase with its own resistance**
  hold the organ shape (agreed).
- Trees move with the tissue velocity and are re-drawn into the grid per growth step.
- Optional: growth rate falling with growth pressure (confinement), a one-line addition.
- Known limits of the resistance model (accepted): no elastic memory (tissue has no rest
  shape, so after growth then shrinkage structures can end slightly displaced), no stress.
- Later options: an empty or fluid phase for cavities (necrosis, resection); tree pruning
  and angiogenesis.

### Cell models on the GPU

User decision: cell models of 200-300 states, with reduction approaches; GPU ODE solving is
assumed to exist, the question is states per voxel. Throwaway spike (2026-12-04, one RTX
4090) answered it.

Models: gadoxetate (`gdeobdtpa_liver`, 5 states), `Hepatic_glucose_3` (27 states),
`galactose_30` (26 states), synthetic `glc11` (11 weakly coupled glucose copies, 297 states,
Jacobian 1120 non-zeros, LU 1330). None has events or delays.

glc11, 1e6 voxels, wall per 5 s coupling interval:

| Solver | Precision, rtol | Wall | Max rel. error after 1 h |
|---|---|---|---|
| Rodas3, one thread per voxel, codegen sparse LU | double 1e-6 | 19.5 s | 3.1e-6 |
| Rodas3 | double 1e-4 | 5.1 s | 3.0e-3 |
| Rodas3 | float 1e-4 | 2.8 s (0.74 s quiet) | 2.2e-3 |
| Rodas3 | float 1e-3 | 0.30 s | 2.1e-2 |
| CVODE CUDA + cuSolverSp batched QR | double 1e-6 | 8.1 s at 1e5 voxels | 4.4e-5 |
| CVODE CUDA | float 1e-4 | - | wrong (40 % of voxels off by more than 10 %) |

Findings:

- Float with Rodas3 at rtol 1e-4 matches double at the same rtol: the error comes from the
  tolerance, not rounding. Conserved pools drift about 3e-4 per hour; add a projection onto
  the conservation laws each interval for long runs.
- CVODE on GPU is ruled out: 3-6x slower than Rodas3, about 94 KB per voxel, batched QR fails
  at 1e7 voxels, wrong in single precision.
- Step count (tolerance, rate of input change) dominates cost.
- One thread per voxel spills at 300 states (17-34 KB working set per thread); a 300-state
  model needs a warp or block per voxel with the LU in shared memory.
- Small models are cheap: 27 states, 1e6 voxels, float: 0.013 s per interval.

Extrapolation, 1.5e9 voxels, H100 SXM, float rtol 1e-4 (rough for 50 and 10 states):

| States | GPUs for memory | GPU-hours per simulated hour | Wall per simulated hour |
|---|---|---|---|
| 300 | 31 | 112-425 | 3.6-13.7 h |
| 50 | 6 | 1.5-7.7 | 0.25-1.3 h |
| 10 | 2 | ~0.1 | minutes |

B200: about 2.4x fewer GPUs, about 2x cheaper per GPU-hour.

Design calls from the spike: own batched Rosenbrock solver generated from SBML (sbmlsim-core
code generation of RHS, sparse Jacobian, straight-line sparse LU), float at rtol 1e-4 with
conservation projection; reduce models toward about 50 states.

Reduction approaches, in order of impact:

1. Sparse Jacobians (codegen for the exact sparsity pattern).
2. Store only coupling states per voxel (exchanged with blood, driving growth); run the rest
   per group of similar voxels, splitting groups as they drift (ISAT-style tabulation as in
   combustion codes such as Pele).
3. Quasi-steady-state for fast reactions; multirate stepping for slow states.
4. Structural reduction: conservation laws, lumping, sensitivity-based pruning.
5. Surrogates last, always checked against the exact model.

Raw spike results: `~/results/slidesim/spike-gpu-ode-2026-12-04/` (results.md, tables.md,
extrap.md, accuracy.md, scripts) and on hu-gpu `~/slidesim-work/spike-gpu-ode/`.

### Precision

- Transport and growth: single precision with double-precision sums for mass balances.
- Pressure: single-precision multigrid with iterative refinement in double.
- Cell ODEs: float Rodas3 at rtol 1e-4 (spike above).
- RTX 4090 FP64 is 1/64 of FP32, so hu-gpu is for float and development; H100/B200 run both.

### Benchmark ladder

Each level is validated against the one below on overlapping cases (gadoxetate amounts over
time, MRI signal, zonation):

1. Current exact FEM: sets 10 and 100, single 3D lobules.
2. Voxel grid with compartments, face conductances and terminal exchange.
3. Averaged and grouped variants (sub-voxel vessels, voxel grouping, reduced cell models).
4. Surrogates.

## Approaches considered and set aside

- Tuning the current FEM (fail-fast solves, preconditioners): helps sets 100/1000 as
  benchmarks, cannot reach 400,000 terminals.
- Windows-only slide resolution (nested fine windows in a coarse organ): superseded by the
  whole organ at 20 µm on H100-class GPUs; may still be useful for development on hu-gpu.
- Statistical lobule sampling: cheapest, but no per-lobule map of the organ.
- Moving or deforming meshes for growth: distortion and remapping; material point method:
  more than liver growth needs.
- PINNs as the main solver: slow to train, weak accuracy at this size.

## Project order (agreed 2026-12-04)

1. **Voxel core:** multi-compartment perfusion and transport on the GPU; synthetic trees
   drawn in as compartments with face conductances and terminal exchange; MRI/CT outputs;
   the gadoxetate model (agreed as the first model). Delivers the organ-level curves. The
   comparison with the exact FEM on sets 10 and 100 was dropped on 2026-12-06; the voxel
   engine rests on its own checks (balance, positivity, convergence order, determinism, GPU
   equal to CPU).
2. **Composition and growth:** phases, resistance-driven growth and shrinkage, capsule layer
   and surroundings, trees moving with the tissue.
3. **GPU cell models:** sbmlsim-core GPU back end (generated batched Rosenbrock, warp/block
   per voxel for large models) plus reductions, for 200-300-state models.
4. **Scale-out:** multiple GPUs, then nodes; whole liver at 20 µm; multi-resolution output
   for the viewer. Started on 2026-12-06 with several GPUs of one machine
   (`2026-12-06-voxel-multi-gpu-design.md`); several machines follow once a cluster is
   available.
5. **Slide level:** zonation and slide-matched comparisons with histology.

## Next step

Brainstorm and write the design document for project 1 (voxel core), then the plan. Open
questions for that design include: language and GPU API (Rust with CUDA or wgpu compute),
where the grid code lives (slidesim crate or new crate), tree input format, staircase
correction for diagonal vessels, MRI/CT signal models, result store format for voxel runs.
