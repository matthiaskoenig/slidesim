# Results

Each milestone ends with runs on real slides, recorded with every number, table and figure in one
document per run. The pages of this section are those documents: they live in `docs/results/` of
the repository, their figures in a folder of the same name beside them, and the scripts that made
them are named in their "Reproduce" sections. The slides are not in the repository, so these runs
are not part of CI.

- **[M2: perfusion on a real slide](2026-11-m2-real-slide.md)**: the chain from a slide pair to
  slidesim without manual steps, Darcy flow from 5 portal to 13 central wall pieces of a 1500 um
  field, interstitial velocities against the literature, a sucrose front, the mass balance and
  the non-conservation of the primal velocity.
- **[M3: wall classes on dosed slides](2026-11-m3-wall-classes.md)**: whether the portal and
  central classification of the lumina from CYP2E1 holds on the dosed slides, and the scenes with
  the `cyp2e1` and `necrosis` maps.
- **[M3: performance](2026-11-m3-performance.md)**: profiles of the transport and the changes
  that made a step 29 times faster, the setup and output phases, and the coupled 24 h baseline of
  cells and fields on both paths.
- **[M4: meshing real slides](2026-11-m4-meshing.md)**: slidesim's mesher on slideviz's tagged
  polygons of real slides against slideviz's gmsh meshes (passing, after a cap of the size at
  short boundary segments; slideviz retires its gmsh step), and three real fields as example
  scenes.
- **[M4: transport solves](2026-11-m4-performance.md)**: the linear solves of the transport
  with 5.8 times fewer flops on the generated lobule (coarse solve, initial guess, the linear
  tolerance `solver.linear_rtol` of the studies), measured on small problems.
- **[M4: split step of the coupled SPT runs](2026-11-m4-split-step.md)**: the Strang
  splitting of cells and transport at split steps from 120 to 10 s against a reference at 5 s,
  on the generated lobule and the 7 lobules: first order, 30 s the largest split step within
  1 % of the uptake and 0.01 of the necrosis, at 1.7 times the cost of 60 s.
- **[Driven coupling: regimes and split steps](2026-11-driven-coupling.md)**: the driven
  coupling of the cells to their blood against a reference at 5 s in three regimes of SPT uptake
  (`f_metabolism` 1, 10, 100) on the generated lobule and a coarse lobule: every goal met at
  120 s for `f_metabolism` 1 and 10, 15 s for 100 (30 s at the edge), 60 s on 7 lobules; at 120 s
  3.1, 1.5 and 1.27 times faster than the Strang splitting at 30 s (2.3 times slower at 15 s);
  nothing negative.
- **[The browser on all cores](2026-11-browser-multicore.md)**: the kernel pool of the browser
  build on 1, 7 and 19 lobules in Node and the demo in Chromium: the cells about 3 times faster
  with 4 kernel workers, bitwise as one thread; the run 1.25 to 1.4 times, near the bound of the
  serial transport.
- **[The meshes of 3D lobules](2026-11-lobule-3d-meshing.md)**: `slidesim mesh` of one lobule
  and of seven at the heights of the 3D examples, without the 12-segment floor of the wall size
  in 3D (the user's decision) and with a final optimisation pass of Mmg: at `wall_um` 20 and
  `interior_um` 50 every example meets its cap of tetrahedra, the three of one lobule the goal of
  the dihedral angles (at least 16.1 degrees), the seven lobules (1.8 x 10^6 tetrahedra, 10 min)
  all but 2 tetrahedra at a portal wall (4.80 degrees, accepted); the bound of `wall_um` at 0.8
  times the vessel radius; and the tags at the creases of the portal tracts with the border,
  fixed after these runs found them wrong at large `interior_um`.
- **[The transport and the cells in parallel](2026-11-parallel.md)**: where the fifth of the
  transport in `KSPSetUp` comes from: one Chebyshev eigenvalue estimate per Newton iteration, as
  `PCMG` gives the finest smoother the Newton Jacobian, not the rebuilds of the multigrid (0.4 to
  3.9 % of the estimates); the estimate replaced by a Gershgorin bound of the Jacobian, the
  transport 17 to 20 % faster at unchanged accuracy, the goal of phase 1 met; the flux
  correction, the values of the Jacobian, the mat-vecs and the vector ops on the threads of a
  process, bit for bit the numbers of one thread; the reductions of the vector ops in fixed blocks,
  more accurate than PETSc's serial sums, move the goals by at most 1.9e-10 of a tenth of their
  margins; on several processes the work is balanced (PT-Scotch, owned rows within 1 %), the
  scatter imbalance of 9.3 that of 4 processes on 3 cores, and the insertion of the Jacobian on
  3 threads 47 % faster, bit for bit `MatSetValuesCOO`; the stand-in acceptance: on 5 threads
  the cells 4.7 times faster, the transport 1.75 and the stepping time 2.18 times (PETSc's serial
  half of the transport bounds one process near 2), bit for bit on every thread count.
- **[The solvers in 3D](2026-12-lobule-3d-solvers.md)**: Darcy, the transport and the driven
  coupling on tetrahedra by the code path of 2D: the first 3D runs and their costs (the small
  lobule, the prism and part A's slab of 6.4 x 10^4 tetrahedra: the Krylov iterations per Newton
  step do not grow, on one process the direct coarse solve is most of the time); the prism, a
  straight 3D lobule against the 2D lobule: pressure, flows, the outlet of a tracer and the S uptake
  of SPT within 1 % (0.06 to 0.72 of the bounds), the velocity within 1 % as a norm and missed
  pointwise (0.29 of the largest speed, the O(h) of the lowest-order velocity on two unrelated
  meshes); BDF2 above the inflow value by 9.6 % on a steep 3D front; 2D within rounding of `main`
  (up to 6.0e-9 after 120 s of SPT, every transport count unchanged).
- **[The native 3D examples](2026-12-lobule-3d-examples.md)**: the first 3D runs at the sizes of
  the examples: the viewer's example (one lobule of 300 um height, S and P with the SPT cells for
  30 min) within its caps, a store of 157 MB in 2.2 min on 2 processes; the capacity- and the
  flow-limited regime on one lobule of 600 um height for 12 h and 3 h (cut from 24 h to the cap of
  1 h on 10 CPUs), with pericentral necrosis from 3 h, and the flow-limited uptake of the first
  minutes; nothing negative, the balances closed; a tracer through seven lobules of 150 um height
  (451,779 tetrahedra, 12.4 GB), cut from 600 um since a 3D run takes 27 kB per tetrahedron (most
  in libCEED's vectors) and part A's 1.8 x 10^6 would take 49 GB, the Krylov iterations per Newton
  step 1.04 times those of one lobule; on one process the LU of the whole mesh makes the transport
  up to 6 times slower than algebraic multigrid on two.
- **[The 3D renderer benchmark](2026-12-viewer-3d-benchmark.md)**: the slice of 2 x 10^6
  tetrahedra computed and drawn by the viewer's own WebGPU passes (on the CPU in a worker, or in a
  compute shader) against vtk.js: a slider move in 4.9 ms with the compute shader on an integrated
  GPU, 18.3 ms with the CPU slicer, 31.8 ms with vtk.js, which cannot slice tetrahedra itself;
  the compute shader is taken, every candidate under 100 ms at 10^6 tetrahedra.
- **[The 3D viewer and the browser slab](2026-12-lobule-3d-viewer.md)**: the viewer's slice of
  10^6 tetrahedra in its page within 16.6 to 24.4 ms on an integrated GPU (the spec's 100 ms);
  the browser build meshing a 3D lobule bit for bit as natively; the demo's slabs at about 24 kB
  per tetrahedron and field, 1804 MiB on the 75 um slab (the default, within 2 GiB) and 3658 MiB
  on the 150 um slab (within the 4 GiB of wasm32) in wasmtime, Node, Chromium and Firefox; the
  first frame of the default slab in 10 to 12 s (the spec's 60 s).
- **[What the gadoxetate run costs, and where the cost is](2026-12-vessels-ged-runtime.md)**:
  the coupled run of the vessel trees, 553,482 tetrahedra with a liver cell model in every
  element. The transport is 83 % of it, and it costs a fixed start of 178 s plus 1.661 s per
  simulated second; the start is a transient, over once the field has spread from the inflow
  terminals. One pair of terminals 2484 um apart, whose vessels overlap by 513 um, carries 7
  times the fastest flow more than 2 mm away and every element of the mesh above a Courant rate
  of 1,000 /s. 16 processes, `linear_rtol` 1e-4 and a step of 0.5 s together took the start from
  424 to 181 s at 0.08 % in the mass of the field; of what is left, 85 % of the preconditioner's
  arithmetic is the triangular solve on its coarse grid, which a coarser `gamg` limit cuts by a
  factor of 9.6. The size of the elements is not a lever, and on a shared machine a single
  timing is worth little. The study also found two defects, both fixed here: an option in
  `solver.petsc_options` which carried the field's prefix was dropped in silence, and the mass
  balance's reconstruction of a step followed BDF2 only, so any study with cells died under
  backward Euler.
- **[Cells on dosed slides (deferred)](m3-dosed-slides.md)**: the SPT cell model for 24 h on
  dosed slides, the simulated necrosis against the measured one; deferred to later, larger
  hardware, not part of milestone 3.
- **[Native CPU and GPU performance](2026-12-performance.md)**: shared geometry and assembly
  storage, smaller cell buffers, coarse-solver experiments, and paired CPU/CUDA benchmarks with full
  field and cell result comparisons on `hu-gpu`.
- **[Device transport, coarse solvers and quadrature](2026-12-performance-followup.md)**:
  current 3D and vessel controls, device AFC, incomplete coarse factorizations, lower-quadrature
  memory measurements, and the reusable model initializer.

The [perfusion parameters](../parameters/m2-perfusion-mouse.md) of the mouse liver lobule, from
the literature, are the parameters of these runs.

<figure markdown="span">
  ![Sucrose at 1, 3 and 10 s](2026-11-m2-real-slide/sucrose.png)
  <figcaption>Sucrose entering a real field at the portal walls, at 1, 3 and 10 s (milestone 2).</figcaption>
</figure>
