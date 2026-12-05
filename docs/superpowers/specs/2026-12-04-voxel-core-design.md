# Voxel core: multi-compartment perfusion and transport on the GPU (project 1)

Status: draft for approval (2026-12-04). Project 1 of the roadmap
`2026-12-04-voxel-gpu-roadmap.md` (same branch), which holds the measurements and the agreed
direction this design builds on.

## Intent

The unstructured FEM vessel model does not scale past vessel set 10: set 100 needs days, set 1000
never reaches the solver, and the target is synthetic rat liver trees with 400,000 terminals.
Project 1 builds the core of a new simulator on a regular voxel grid on NVIDIA GPUs: perfusion
and transport of a contrast agent through the vessel trees and the tissue, the gadoxetate cell
model in every voxel, MRI and CT signal as outputs, a new result store with 3D multi-resolution
pyramids, and a viewer that zooms through those pyramids in 3D as it zooms through slide pyramids
in 2D. It delivers the organ-level curves (amounts per region, MRI signal, CT HU over time) and
is the base the later projects (growth, large GPU cell models, multi-GPU scale-out, slide-level
comparison) extend.

## Goals

1. **Voxel engine, one GPU.** A regular grid of cubic voxels over a box, with per-voxel volume
   fractions of compartments: sinusoidal blood (flowing, Darcy), hepatocytes (cell model, no
   flow) and vessel lumen (the trees, below). Runs from the existing study and vessel-set inputs.
2. **Trees as graph compartments in the same system.** The A, P and V trees of a vessel set
   (Arrow files) are drawn into the grid as graphs of vessel pieces, one node per (segment, voxel)
   piece along the centerline, linked to the next piece with a Poiseuille conductance from the
   true length. Pressure and transport of the trees are solved in the same system as the tissue.
   No staircase: a diagonal vessel has its true length, resistance, volume and transit time.
3. **Terminals as exchange terms.** A terminal of an inflow tree (A, P) feeds the sinusoidal
   blood of the voxels around it, a terminal of the V tree drains them, through a well-model
   exchange conductance spread over a ball. No beads in the trees mode, no meshing.
4. **FEM-equivalent mode for validation.** A beads mode that reproduces the physics of the
   current FEM gadoxetate study (`testdata/studies/vessels/vessels_10_ged.study.json`):
   Dirichlet balls at the terminals for pressure and concentration, one blood field with uniform
   porosity, no tree flow. This mode exists to compare with the FEM, which is the exact reference
   for it.
5. **Perfusion:** steady Darcy pressure in the tissue coupled to Poiseuille flow in the trees,
   solved once per run with a matrix-free geometric multigrid on the GPU; conservative face
   fluxes and tree edge flows from it.
6. **Transport:** conservative explicit finite volumes with multirate local time stepping, so
   fast vessel nodes sub-step and slow tissue takes long steps; exact mass balance, positivity.
7. **Cell models on the GPU:** the gadoxetate model `gdeobdtpa_liver` (5 states) per voxel,
   generated from SBML by a new sbmlsim-core `cuda` target (Rodas3, sparse Jacobian, generated
   sparse LU, one thread per voxel, float or double), coupled by operator splitting.
8. **Observation:** MRI signal (fast water exchange, compartment relaxivities, spoiled gradient
   echo, signal averaged over the fine voxels of each MRI voxel) and CT as a generic linear HU
   output; region curves at a dense time step; amounts per compartment.
9. **Result store `result/3`:** OME-Zarr 0.5 multiscale images on Zarr v3, sharded, one
   pyramid per field, levels by factor 2 in x, y and z.
10. **Viewer:** a 3D brick renderer that streams the pyramid's chunks by level of detail, so
    zooming in loads finer bricks for the visible region as the 2D slide viewer loads finer tiles;
    cutaway, iso-surface and volume modes; vessel tubes; MRI/CT region curves as time courses.
11. **Docs and example:** a voxel example (set 10, and a larger set) on the docs site, its data
    as a pinned release as the vessel page does.

## Non-goals

- Multi-GPU and multi-node runs (project 4). The data layout keeps them possible (below).
- Growth, shrinkage, composition changes, capsule and surroundings (project 2). Volume fractions
  are fixed during a run.
- Cell models beyond thread-per-voxel and the gadoxetate model; warp or block per voxel, model
  reduction, grouping of voxels (project 3).
- Whole-liver runs at 20 um. The vessel sets of this project are 100 x 100 x 20 mm blocks
  (200 cm3, 2.5e10 voxels at 20 um); project 1 runs whole sets at 100 to 400 um and cropped
  windows at 20 um on one RTX 4090.
- Live voxel simulation in the browser. Voxel results are precomputed; the viewer reads them.
- Generating larger trees. Larger trees come from the user's generator in the same Arrow format.
- Stress, mechanics, anisotropy tensors per voxel, Taylor dispersion in the vessels.
- An AMD (HIP) or wgpu back end.

## Anti-goals

- A voxel result that disagrees with the FEM in beads mode beyond the FEM's own discretization
  error, or with the tree's own graph solution in trees mode. Speed without that agreement is a
  failure.
- Mass that is not conserved: the amount balance (inflow, outflow, storage, cell uptake) must
  close to rounding in double precision sums.
- Negative concentrations from the transport.
- A store or viewer that needs the whole field in memory: a 20 um field at one time is several
  GB, and both must work by chunks.
- Non-reproducible runs: two runs of the same build on the same GPU give the same bits (no float
  atomics in reductions).

## Constraints

- Language and API (decided by the user): Rust host with `cudarc` (driver API, NVRTC, dynamic
  loading of libcuda and libnvrtc, so no CUDA toolkit is needed at build time); kernels are
  CUDA C, hand-written for the stencils and transport, generated for the cell models, compiled at
  run time with NVRTC and cached on disk. The kernel layer stays thin (plain CUDA C, no CUDA-only
  libraries in the kernels) so a HIP port stays possible.
- Location (decided by the user): a new crate `crates/voxel` in the slidesim workspace, without
  PETSc. It reuses `crates/vessels` (Arrow reader), `crates/contracts`, `crates/cells` model pins
  where they fit, the result writer conventions, the CLI and the viewer.
- Input (decided by the user): the existing Arrow vessel sets (`{A,P,V,B,T}.arrow`, read by
  `crates/vessels/src/read.rs`); B (biliary, closed, no terminals) is ignored in project 1.
- GitHub CI has no GPU. Every kernel has a CPU reference in Rust (double precision, rayon) that
  runs in CI; the CUDA path runs on hu-gpu (5x RTX 4090, CUDA 12.0 driver 580) and on any NVIDIA
  machine, and its tests are run there before each PR, with the output in the PR.
- RTX 4090: FP64 at 1/64 of FP32, 24 GB. Float for the bulk, double for sums and refinement.
- No backwards compatibility: `result/3` and the study contract change freely; all consumers
  move with them.
- sbmlsim-core: the `cuda` target is a public sbmlsim-core feature; slidesim pins its release.

## Approaches

### GPU API (decided: CUDA)

- **CUDA via `cudarc`, CUDA C kernels** (picked). Equal or faster than wgpu everywhere on NVIDIA:
  memory-bound stencils about the same, the register-heavy Rodas3 kernel an estimated 1.2 to 2x
  faster, large shared memory (99 KB per block on the 4090, 227 KB on H100) for the later
  warp/block cell kernels, native FP64, NCCL and GPU-aware MPI for project 4, Nsight Compute,
  NVRTC for generated kernels; the GPU ODE spike and slidesim's PETSc/libCEED path are CUDA
  already. Cost: NVIDIA only (HIP port later is mechanical for the kernels), no browser.
- **wgpu (WebGPU/Vulkan).** One code for every vendor and the browser. No FP64 in WGSL, 16 KB
  default workgroup memory, no multi-GPU, no kernel profiler, Vulkan often missing on HPC nodes.
- **CubeCL.** Rust kernels compiled to CUDA, HIP and WGSL. Young, and per-model generated
  kernels fit text sources (CUDA C, WGSL) better than Rust macros.

### Diagonal vessels (decided: c, voxel graph)

- a) Face conductances corrected for the true length on a 6-neighbour stencil: right resistance
  and volume, but the transport path stays a staircase (extra numerical diffusion).
- b) 26-neighbour stencil: fixes 45 degrees only.
- **c) Vessel compartments as a graph over the voxels** (picked): each piece links to the next
  along the centerline with the true length; same grid and same solve, exact path. Irregular
  memory access only for the vessel nodes, a small share of the unknowns.

### Transport time stepping (decided: B)

- A) Implicit finite volumes with a flux limiter (like the FEM's AFC): large steps, but a linear
  solve per step on an advection-dominated system and numerical diffusion along the vessels.
- **B) Explicit conservative finite volumes with multirate local time stepping** (picked): exact
  mass balance and positivity, no linear solve, simple memory-bound kernels, deterministic.
- C) Semi-Lagrangian along the graph: any step, but not conservative without mass fixers;
  stays a later option for project 4 if B is too slow at scale.

## How it is built (decided)

### Grid and compartments

- The grid covers a box (`bounds_um`, a multiple of the voxel size `voxel_um`), voxel
  `(i, j, k)` centred at `min + (i + 1/2, j + 1/2, k + 1/2) voxel_um`, index x fastest.
- Per voxel, fixed for the run: lumen fraction `f_lumen` (share of the voxel inside any vessel
  of the trees, by stratified sampling of the capsules as `crates/vessels/src/porosity.rs` does
  for tetrahedra), tissue fraction `1 - f_lumen`, of which a blood share `phi` (sinusoidal blood,
  study input, 0.15 as in the FEM study) and a cell share `1 - phi` (hepatocytes).
- Vessel nodes: every segment of A, P and V is clipped against the voxels along its centerline
  (a 3D DDA); each piece inside one voxel is a node with its true length, radius and lumen volume
  `pi r^2 L`, and links to the pieces before and after it; segment ends link across bifurcations.
  A piece shorter than a quarter of the voxel size (a corner sliver) merges into the neighbouring
  piece of the same segment, which keeps the segment's length and volume exact; only a whole
  segment shorter than that stays a short node.
  The trees stay trees (a node per piece, not per voxel and compartment), so thin vessels below
  the voxel size stay exact and the tree pressure solve is an O(n) sweep.
- Tissue faces: conductance `K / mu` times the harmonic mean of the two voxels' tissue fractions
  over the voxel size; fully lumen voxels (inside a large vessel) close their faces, as carving
  the lumen does in the FEM.
- Data layout: structure of arrays per field, one linear array per subdomain with a halo of 2
  voxels. Project 1 has one subdomain; project 4 adds more without changing the kernels.

### Terminals

- Trees mode: each terminal node exchanges with the sinusoidal blood of the voxels in a ball of
  radius `terminal_radius_um` around the terminal point (study input), weighted by each voxel's
  overlap with the ball and its blood volume. The exchange conductance follows the analytic
  pressure of a spherical source of that radius in a medium of the tissue's permeability (a well
  index), so the result does not depend on the voxel size once the ball spans a few voxels. A and
  P terminals feed, V terminals drain.
- Beads mode (FEM-equivalent): every voxel whose centre lies inside a terminal's bead (radius
  max(`bead_um`, terminal radius), as the FEM's beads) is a Dirichlet voxel with the study's
  terminal pressure and, for A and P beads, inflow concentration; no tree nodes; uniform porosity;
  lumen not carved (the FEM study prunes the trees at 4500 um, above the thickest vessel).
- Mode is a study input: `terminals: "trees" | "beads"`.

### Perfusion (steady, once per run)

- Unknowns: pressure per voxel (tissue Darcy, cell centred) and per vessel node.
- Boundary conditions: tree roots at a fixed pressure (A and P from the root node pressure of the
  Arrow files, V from the study; each overridable in the study), beads at their study pressures,
  domain faces no-flux.
- Solver: preconditioned CG in double on the symmetric positive definite system. Preconditioner:
  symmetric block Gauss-Seidel of an exact tree solve (leaf-to-root elimination, O(n), on the
  host in double: the trees have at most about 1e7 nodes in this project) and a float geometric
  multigrid V-cycle on the tissue (cell-centred, factor 2 coarsening, coarse coefficients by
  harmonic averaging, Dirichlet and well terms restricted as coefficients, red-black Gauss-Seidel
  smoothing). Converged at a relative residual of 1e-10 and an inflow-outflow imbalance below
  1e-10 of the total flow.
- From the pressure: face fluxes in the tissue and edge flows in the trees (double, stored float
  for the transport, with the per-cell divergence residual reported).

### Transport

- Species: one field species per compartment carried by the blood: gadoxetate in sinusoidal
  blood (per voxel) and in the vessel lumen (per node). Hepatocytes do not flow; their states
  belong to the cell model.
- Scheme: cell-centred finite volumes in flux form, upwind with a second-order MUSCL
  reconstruction and a TVD limiter along tissue faces and along graph chains, first-order upwind
  at bifurcations and terminals, SSP-RK2 time stepping. Diffusion in the tissue blood (300
  um^2/s in the FEM study) explicit, sub-stepped where its limit `dx^2 / (6 D)` is below the step.
- Multirate: each cell (voxel compartment or node) gets a level `l` from its own CFL limit, with
  step `dt / 2^l` for the base step `dt`; fluxes across levels are accumulated in flux registers
  so the coarse side applies the time integral of the fine side's flux and the mass balance
  stays exact. Each cell steps once per interval of its level, at the interval's end, with its
  own level's faces and its register (R22). MUSCL is kept across level interfaces (R23). The
  coupling is second order in time (R24): a level's first stage is taken at the start of its
  interval, and within its interval a coarser cell is read linearly in time towards a forward
  Euler prediction of its value at the interval's end, bounded so that its own step stays
  non-negative. The number of levels is capped (study input `levels_max`, default 24, at most 63,
  R25); cells that would need more stop the run with an error naming their number.
- Inflow: concentration at the tree roots (trees mode) or in A and P beads (beads mode) as a
  piecewise-linear table of time per root, which covers the FEM's constant 0.5 mM infusion and a
  bolus.
- Bookkeeping in double: per output and curve time the amount per compartment (blood, lumen,
  each cell species), the inflow and outflow per root or bead tag, and the residual of the
  balance.

### Cell models and coupling

- sbmlsim-core gets a `cuda` target next to the C and QFunction targets, built on the programs of
  the C emitter (`crates/c/src/emit.rs`): constants, right-hand side, sparse Jacobian (the
  exact pattern from `sbmlsim_ir`), a straight-line sparse LU (min-degree order, no pivoting, as
  in the spike), Rodas3 with adaptive step per voxel, one thread per voxel, float or double by a
  template parameter, NVRTC-compilable CUDA C. Refused with a named reason for models the target
  does not cover (events, delays, algebraic rules), as the C target does. Released by sbmlsim-core
  and pinned in slidesim. The spike's kernel (`~/results/slidesim/spike-gpu-ode-2026-12-04/`) is
  the reference for performance and accuracy.
- Per voxel, the model's compartments take the voxel's volumes: plasma (`Vext`) = blood volume,
  liver (`Vli`) = cell volume, as the FEM study maps them (`volumes: blood=Vext, cells=Vli`); the
  coupled species is `ged_ext` with the field `ged`; bile and lumen stay internal states.
- Coupling: Strang splitting at a split step (study input, 5 s as in the FEM study): half a
  split step of transport, the cell models over the whole step with `ged_ext` as a dynamic state
  of a closed voxel (blood plus cells), half a step of transport. The exchange per voxel is the
  change of the blood amount over the cell step, so the balance closes by construction; the
  stiff uptake lives in the implicit Rosenbrock step, which is why the FEM's driven coupling
  (an implicit sink inside the transport solve) is not needed here. Float runs at rtol 1e-4
  project onto the model's conservation laws after each split step (drift measured at 3e-4 per
  hour in the spike); double runs at rtol 1e-6 for validation.

### Observation

- MRI, per fine voxel at each curve and output time: `R1 = R1_0 + sum_c r1_c * v_c * C_c` over
  the compartments `c` (blood, lumen, hepatocyte) with volume fraction `v_c` (fast water
  exchange), likewise `R2*`; signal by the spoiled gradient echo
  `S = M0 sin(a) (1 - E1) / (1 - cos(a) E1) * exp(-TE R2*)`, `E1 = exp(-TR R1)`; the MRI voxel's
  signal is the mean over its fine voxels (signal is averaged, not concentration). Protocol
  (field strength, `TR`, `TE`, flip angle, `R1_0`, `R2*_0`, relaxivities per compartment) is a
  study input; defaults from the gadoxetate model (`r1 = 14.6`, `T1 = 0.55 s`, `T2* = 0.045 s`,
  `TR = 0.1 s`, `TE = 0.005 s`, `a = 80 deg`) and for blood from Ziemian et al. 2021 (rat, 1.41
  to 7 T) at the chosen field strength, cited in the docs.
- CT: `HU = HU_0 + sum_c k_c * v_c * C_c` with `k_c` per agent and compartment from the study
  (generic linear HU).
- Region curves: amounts, mean concentrations, MRI signal and HU over named regions (boxes in
  the study, plus the whole domain) at a dense curve step (study input, default 1 s), reduced on
  the GPU in a fixed order.
- MRI and CT volumes at the MRI resolution (a study input as a multiple of the voxel size) at
  every output time.

### Result store `result/3`

- Zarr v3, zstd, OME-Zarr 0.5 multiscales: one image group per field (blood and hepatocyte
  concentrations, each cell species, pressure, MRI signal, HU, the volume fractions as
  properties), axes `t, z, y, x` with units second and micrometer, level 0 the voxel grid, each
  coarser level a factor 2 in x, y and z until the image fits one chunk.
- Coarser levels: concentrations as the compartment-volume-weighted mean of the 8 children
  (NaN where the compartment is absent), so a coarse value is the compartment's concentration in
  that block; MRI signal and HU as the plain mean (so coarser MRI levels are the MRI at coarser
  resolution); pressure as the plain mean.
- Chunks of 64^3 voxels per time (one brick of the viewer), in shards of 4^3 chunks so a 20 um
  run does not write millions of files. Level 0 and 1 can be limited to chosen output times
  (`full_resolution_times`); coarser levels hold every output time; the viewer falls back to the
  finest level present at a time.
- Per field, level and time: min and max (the viewer's all-times range at no cost).
- Vessels: per node start, end, radius, tree, and per output time the lumen concentration and
  flow, in the shape of `result/2`'s `vessels` group, for the tube overlay.
- `totals/*` time courses at the curve step (amounts, inflow and outflow per tag, residual,
  cell amounts) and the region curves, as in `result/2`; `summary.json` with the perfusion flows
  per root and terminal, the multirate level histogram, timings per phase and device.

### CLI and study

- `slidesim run` accepts a voxel scene: grid (`bounds_um`, `voxel_um`), vessel set path,
  terminal mode, MRI and CT protocol, regions; the rest of the study (fields, cells, time,
  outputs) keeps the shape of `study/1` where the meaning is the same. The voxel scene is a new
  scene variant of the one study contract and its JSON schema. The FEM path is untouched: it
  keeps its scenes and writes `result/2`; `result/3` is the store of voxel runs only.
- `--device cpu | cuda` picks the reference CPU engine or the GPU.

### Viewer: 3D pyramids

- A voxel source (`viewer/src/source/`) opens a `result/3` store with zarrita (as `slide.ts`
  opens OME-Zarr 0.5 slides) and reads chunks as bricks.
- Level of detail: an octree over the bricks of all levels; per frame, the renderer picks for
  each visible region the level whose voxel projects to about one screen pixel, requests the
  missing bricks (nearest first), and draws with the best bricks already resident (the coarsest
  level is always resident, so a frame never waits). Bricks live in a 3D texture atlas with a
  page table and an LRU cache within a GPU memory budget.
- Modes on bricks, beside the tetrahedra ones in `viewer/src/gpu3d`: cutaway or slice planes
  (axis-aligned, as today), iso-surfaces (marching cubes per brick on the GPU), and volume ray
  marching with the step following the level. Shared camera, pins (value at a 3D point from the
  finest resident brick), time playback with prefetch of the next time's visible bricks, URL
  state, light and dark themes, as the existing 3D view.
- Vessel tubes from the `vessels` group (reusing `tubes.ts`), coloured by the lumen
  concentration or flow.
- Region curves (MRI, HU, amounts) as time-course panels.

## Validation and gates

Correctness (CPU reference in CI, CUDA on hu-gpu):

- Darcy in a box with Dirichlet faces: linear pressure exact to the solver tolerance; multigrid
  convergence factor below 0.2 per V-cycle on constant coefficients.
- A single straight tube along an axis and along a diagonal: resistance and transit time equal
  Poiseuille and `volume / flow` for the true length (the staircase gone), to 1e-6 relative.
- Trees mode with the tissue replaced by fixed terminal pressures: terminal flows and node
  pressures equal the generator's graph solution in the Arrow files (`flow_value_*`,
  `nodes_pressures_mmHg`) to 1e-6 relative.
- Transport: a step front along a tube arrives at `volume / flow`; mass conserved to 1e-12
  relative in double sums; no negative value; multirate equal to single-rate at the smallest step
  within the scheme's error.
- Cells: the `cuda` target against the sbmlsim-core engine per voxel (double, rtol 1e-6) to
  1e-5 relative; float at rtol 1e-4 to 1e-3.
- GPU against CPU reference on small cases: double to 1e-10, float to 1e-4 relative.

Agreement with the FEM (beads mode, set 10, `vessels_10_ged` physics):

- Voxel runs at 400, 200 and 100 um converge (differences shrink with the voxel size).
- Compared to the FEM: total flow and flow per terminal; field amount over the output times
  (FEM: 14.950, 12.703, 10.559, 9.632, 9.555, 9.856, 10.521 e12 mM um^3 at 0, 5, 15, 30, 60,
  120, 300 s); cell uptake (106.94e12 mM um^3 by 300 s); MRI region curves from the same
  observation operator applied to the FEM fields resampled onto the voxel grid (a script reading
  `result/2`). The voxel result at 100 um agrees with the FEM within the FEM's own discretization
  error, estimated by one FEM refinement (`mesh.refinements 1`) run on hu-gpu.
- Set 100: perfusion (flows per terminal) and transport over the first 30 s against the FEM
  (300 s of the FEM takes days); the full 300 s too if a background FEM run on hu-gpu finishes
  within 3 days.

Performance (one RTX 4090, hu-gpu):

- Set 10 beads mode at 100 um, 300 s: faster than the FEM on 32 cores (about 13 min) by at
  least 10x end to end.
- Set 1000 (4900 terminals) in trees mode at 100 um, 300 s: completes, with the time per phase
  and the multirate level histogram reported (the FEM never reached the solver).
- A 20 um window (at least 2e8 voxels) of a set in trees mode, nested in a 100 um run of the
  whole set (below): completes; throughput in voxel
  updates per second reported and extrapolated to the 1.5e9-voxel liver for project 4.

Viewer (SwiftShader e2e as the existing 3D view, plus local `perf` gate):

- A frame under 16 ms while turning at 1280 px on the set 10 example.
- After a zoom stops, the finest needed bricks of the visible region resident within 1 s from a
  local server; GPU memory for bricks within the budget (default 1 GiB).
- Correctness: a linear field's slice equals the field; a brick boundary shows no seam; the
  value at a pin equals the stored value at that voxel.
- Screenshots at 1280 and 390 px, light and dark, of each mode, looked at before each PR.

## Settled after the builder check (calls of the designer, open to the user's correction)

- **20 um windows are one-way nested.** A window is a box on the same vessel set. A coarse run of
  the whole set (100 um) goes first; the window takes from it the pressure at the vessel ends cut
  by the window's faces and at the window's tissue faces, and the time course of the inflow
  concentration at the cut ends where blood enters. The window's own perfusion and transport then
  run at 20 um. No feedback from the window to the coarse run.
- **Short pieces merge** (rasterization above), so slivers do not drive the multirate levels;
  the level cap is 24.
- **Float and double gates differ.** Double runs: mass balance closes to 1e-12 relative. Float
  runs: states in float, boundary fluxes and amounts accumulated in double, balance residual at
  most 1e-6 relative over the run. Positivity and bitwise reproducibility (same build, same GPU)
  hold for both.
- **FEM acceptance rule.** For each compared quantity (flow per terminal, field amount and cell
  uptake at each output time, MRI region curves), `|voxel_100um - FEM_ref1| <=
  |FEM_ref1 - FEM_ref0|`, with `FEM_ref0` the published `vessels_10_ged` result and `FEM_ref1` one
  refinement (`mesh.refinements 1`) run on hu-gpu within the CPU budget of the shared machine.
  Beads span at least 12 voxels in radius at 100 um (bead radius at least 1200 um), so the bead
  volume is resolved.
- **Inputs.** Set 10 is in `testdata/studies/vessels/Rectangle_quad_10`; sets 100, 1000 and 10000
  are in `/home/mkoenig/git/slidesim-vessels/Rectangle_quad_{100,1000,10000}` (copied to hu-gpu
  for the runs; published with the example data release where the docs use them).
- **Cells in CI.** The CPU reference of the cell step uses the existing sbmlsim-core engine (as
  `crates/cells` does today), not a second Rodas3 in Rust. Until the `cuda` target is released,
  slidesim pins sbmlsim-core by git revision, as it did before releases in earlier milestones.

## Order of work (suggested)

1. Grid, vessel rasterization, perfusion (CPU reference, then CUDA), `result/3` writer for
   static fields.
2. Transport with multirate, beads and trees modes, inflow tables, bookkeeping.
3. sbmlsim-core `cuda` target and its release; cell coupling.
4. MRI and CT observation, region curves, pyramids over time.
5. Viewer brick renderer and modes.
6. FEM comparison report, performance runs, docs example and data release.

Each step is its own PR against main, green in CI (CPU) and with the CUDA tests run on hu-gpu.

## Left to the builder

- Kernel tuning: block sizes, the multigrid's smoother count and coarsest-level solve, the
  limiter (minmod or van Leer), launch batching or CUDA graphs per step.
- The brick atlas size and eviction details within the budgets above.
- Names of study keys, store paths and CLI flags, within the shapes above.
- The NVRTC cache location and key.
- Whether Galerkin coarse operators replace harmonic averaging if the multigrid misses its
  convergence gate on the beads or well terms.
