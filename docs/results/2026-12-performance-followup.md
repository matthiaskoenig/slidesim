# Device transport, coarse solvers and quadrature

Status: 2026-12-04. This follows the [initial CPU/GPU review](2026-12-performance.md) after
porting the implementation onto current `main` (`c569458`). It retains the existing 3D meshes,
vessel transport and threaded CPU kernels. Native and browser model dependencies use
sbmlsim-core v0.68.0 in the final implementation. The performance campaigns below used
v0.67.1 on both sides; their sources and results are preserved. No new vessel or tissue
equations are introduced.

The largest measured memory improvement comes from optional degree-2 quadrature. On a matched
363,140-tetrahedron vessel case, peak RSS falls from 7.72 to 2.95 GiB, with results agreeing
to rounding. A variable-porosity counterexample fails the accuracy comparison, so degree 4
remains the default. Device AFC and coarse ILU also improve substantial transport workloads;
short GPU runs can be slower, and solver tolerances must be checked against conservation.
On the shipped 3D vessel and cell model through its first scheduled output, combined GPU
execution reduces complete wall time from 237.50 to 139.63 s and transport 6.05 times.

## Measurement and validation

All hardware measurements are under `/data/slidesim/performance-2026-12-04` on `hu-gpu`:
AMD EPYC 7763 CPUs, RTX 4090 GPUs, PETSc 3.26.1, libCEED 1.1.2 and CUDA 12.0. Each serial
comparison pins both variants to the same CPU and assigns one visible GPU to a GPU rank.
Other work was active. Transport, solver and quadrature timings are single observations per
variant; the initializer has three runs, and the multiplication benchmark has five alternating
batches. Absolute times from different campaigns or CPUs are not interchangeable.

`compare_results` checks the canonical mesh, tags, cell IDs, output times, vessel geometry,
every saved field and cell array, and pressure and velocity. All values must be finite and
each numerical array must satisfy `max_abs_error <= 1e-9 + 1e-5 * reference_linf`.
Conservation diagnostics are checked separately, including absolute errors near zero.
The reference is the existing implementation at the same inputs and tolerances, not a
space- and time-refined accuracy reference.

The coherent device and geometry implementation passed all 895 native workspace tests,
with ten skipped. The quadrature extension additionally passed all 39 operator tests,
including two- and three-rank tests. Wrapper, kernel and full-result comparisons exercised
real CUDA hardware; CPU and WebAssembly compilation and strict release Clippy checks passed.
After the final v0.68.0 dependency update, all 46 cell tests, 45 simulation tests and six CLI
coupling, conservation and convergence tests pass, together with native and WASI Clippy.

![Measured transport, initialization and multiplication comparisons](2026-12-performance-followup/performance.png)

The [combined measurement data](2026-12-performance-followup/performance.json) retain the
source data and their hashes. The [SVG figure](2026-12-performance-followup/performance.svg)
is available for export. The campaigns below are separate experiments, not successive factors
that can be multiplied into one speedup.

## Shipped 3D vessel and cell model

The shipped `vessels_10_ged.study.json` couples one tissue field, `ged`, to the batched
Gd-EOB-DTPA liver cell model. The only input changes end the run at its first original
output, 5 s, and retain outputs at 0 and 5 s. The vessel graph, maps, model, 0.5 s PDE
step and 5 s coupling interval stay as supplied. Both variants generate the same 553,482
tetrahedra and 103,132 vertices, with 553,482 cell models.

Both runs use pressure GAMG, transport ILU(1), KSP relative tolerance `1e-9`, and degree-4
quadrature. The GPU variant additionally selects CUDA cells, CUDA sparse algebra and device
AFC. This comparison therefore measures the combined accelerator configuration, not any
single component. Both variants use CPU48; the GPU variant uses one RTX 4090, GPU1.

![Matched 3D vessel and cell CPU/GPU comparison](2026-12-performance-followup/vessel-ged.png)

Complete GNU wall time falls from **237.50 to 139.63 s, 1.70 times faster**. Transport falls
from 104.925 to 17.339 s, 6.05 times faster; cell integration falls from 5.634 to 1.090 s.
Setup remains 73.11 versus 73.23 s, and output 9.59 versus 9.69 s. Host peak RSS increases
from 12.75 to 13.43 GiB; this is a speed comparison, with no host-memory saving from CUDA
claimed. Host RSS does not include device allocations.

All 13 field, cell and flow arrays pass. The largest scaled maximum difference is
`2.31e-12`; the MR signal `SI` differs by at most `3.30e-15`. Tissue concentration at 5 s
ranges from 0.11818 to 0.5 mM in both runs. Both recover two field steps and use no positivity
fallbacks. Absolute mass-balance residuals are -0.13934 and -0.13965 mM um³/s against total
absolute flux `3.7873e12`, giving normalized residuals below `3.7e-14`. The two runs have
matching residual, Jacobian, linear-solve and preconditioner-setup counts; GPU execution
performs one additional matrix multiply. These results validate the first coupling interval,
not the complete original simulation or a spatially and temporally converged solution.

## Convex AFC residual and Newton matrix on the GPU

The experimental per-field option `-S_afc_ceed /gpu/cuda/ref` runs edge fluxes, limiter
branches and numeric limited-Jacobian COO assembly on the device. It uses PETSc's native
CUDA vectors, MPI scatters and cuSPARSE matrices. Input cache hits use PETSc object identity
and modification state instead of downloading complete vectors. Bounds and sink changes
invalidate their respective data. FCT retains its host implementation.

Scoped PETSc/libCEED array views detach before returning borrowed storage. CUDA operations
synchronize at library boundaries because the pinned libCEED CUDA backends do not expose
the required shared-stream interface. The path requires exactly one visible GPU per MPI
rank and rejects a different configuration. It is not selected by default.

Both sides below already use GPU cells where present and GPU sparse algebra. Only the AFC
backend changes. The times include first-use compilation in the transport phase.

| Workload | Fields | Cell models | Host AFC transport | Device AFC transport |
| --- | ---: | ---: | ---: | ---: |
| 5,902 triangles | 2 | 5,902 | 0.801 s | 4.463 s |
| 94,432 fine triangles | 2 | 5,902 | 2.709 s | 5.036 s |
| 377,728 triangles | 1 | 0 | 3.721 s | 2.875 s |
| 865,608 fine triangles, 600 simulated seconds | 2 | 216,402 | 128.141 s | 58.240 s |

The largest coupled comparison improves transport 2.20 times. All 19 field, cell and flow
arrays pass; the worst scaled maximum difference is `2.50e-13`. PETSc's logged process
wall time falls from 230.4 to 148.9 s. That clock excludes startup before PETSc initialization;
it is not the GNU time end-to-end clock used in the initial review.

On that run, PETSc records the following transfers. Events include their children, so these
rows must not be added together. The counters cover PETSc-recorded traffic; they are not a
complete CUDA profiler measurement of every library.

| Event | Direction | Host AFC | Device AFC |
| --- | --- | ---: | ---: |
| Residual evaluation | Host to device | 3,870 MB | 102 MB |
| Residual evaluation | Device to host | 10,300 MB | 0 MB |
| Jacobian evaluation | Host to device | 81,800 MB | 1,480 MB |
| Jacobian evaluation | Device to host | 27,400 MB | 18,100 MB |

Some multigrid operations, step bounds, coupling and output still access the host. A two-rank
coupled comparison also passes. On the 377,728-triangle case, the first device step takes
2.234 s versus 0.556 s, including compilation. The final nine steps take 0.194 s versus
0.984 s. Long runs amortize this startup; the small cases above do not.

## Coarse solves and conservation

The existing serial LU / distributed GAMG policy remains the default. Explicit ILU(1)
provides a useful alternative on the tested serial problems, including cuSPARSE's hybrid
CPU factorization and GPU triangular solves.

On the actual vessel graph coarsened to 363,140 tetrahedra and 67,048 vertices, both CPU44
runs use the same equations, 20 steps of 0.5 s, and linear tolerance `1e-10`:

| Transport coarse solver | Transport | Complete wall | Peak RSS |
| --- | ---: | ---: | ---: |
| LU | 178.114 s | 316.72 s | 8.52 GiB |
| ILU(1) | 11.082 s | 152.39 s | 7.73 GiB |

The transport phase improves 16.07 times and complete wall time 2.08 times; peak RSS falls
9.3%. Tracer differs by at most `7.77e-16`; pressure and velocity are bit-identical, and
recovery and preconditioner-rebuild counters match. A separate hypre 3.2.0 AIR trial takes
12.774 s in transport, so it adds a dependency without beating built-in ILU(1) here.
AIR is a method intended for nonsymmetric problems; these results support this measured
choice, not a general ranking of AMG algorithms.
[AIR method](https://doi.org/10.1137/17M1144350),
[PETSc AIR options](https://petsc.org/release/src/ksp/pc/impls/hypre/impl/ihypre.c.html).

Pressure-only controls on CPU132 reduce pressure from 123.344 s with LU to 81.089 s with
Cholesky and 21.960 s with GAMG. Their full fields pass. Setup times also vary substantially,
so these phase comparisons cannot be attributed as complete-run speedups.

The combined pressure-GAMG/transport-ILU configuration completes the shipped vessel tracer
mesh of 1,342,162 tetrahedra in 438.28 s, with 28.47 GiB peak RSS. The LU reference reaches
its 900 s limit before pressure output. Full-mesh paired accuracy and speedup are therefore
unavailable. The completed run has finite outputs, no fallback, recovery or shortened step,
and a relative mass-balance residual at most `2.55e-13`. Tracer ranges from zero to 1.0116;
this is not evidence that the solution stays below its inlet value or is time-converged.

For coupled cells, an unchanged KSP tolerance is not enough to establish unchanged
conservation. The 37-lobule GPU case gives:

| Coarse solver and KSP tolerance | Transport | Maximum absolute substrate balance residual |
| --- | ---: | ---: |
| LU, `1e-6` | 58.240 s | `9.94e-4` mM um²/s |
| ILU(1), `1e-6` | 32.540 s | `1.19e-1` mM um²/s |
| ILU(1), `1e-9` | 40.458 s | `1.37e-5` mM um²/s |

The tighter ILU run is 1.44 times faster in transport and improves this conservation
diagnostic. Its maximum scaled field difference is `1.87e-6`, passing all 19 arrays.
Its maximum normalized substrate balance residual is `6.23e-12`, versus `4.56e-10` for LU.
Normalization divides the absolute residual by the sum of absolute source, exchange,
positivity, advection-defect and individual boundary contributions. ILU requires more
nonlinear and matrix-vector work, so it remains an explicit choice.

## Quadrature storage

The pinned PETSc installation supplies positive degree-4 rules with six points per triangle
and fourteen per tetrahedron. Degree 2 uses three and four, respectively. The former code
passed `qorder=2` to PETSc; that requests exact degree 4, not degree 2. The new global option
`-pde_quadrature_degree 2` chooses the smaller rule. The default remains degree 4.

Geometry reuse now compares the actual quadrature points and weights. Switching the option
while earlier geometries remain live cannot reuse data from a different rule. Tests verify
constant-coefficient P1 mass and diffusion, affine-velocity advection, boundary conditions,
and distributed layouts. Spatially varying coefficients and cell parameter averages can
depend on the rule and require a case-specific accuracy comparison.

![Matched quadrature memory and wall-time measurements](2026-12-performance-followup/quadrature.png)

On the matched-binary 363,140-tetrahedron vessel comparison, degree 2 reduces peak RSS
**61.8%, from 7.72 to 2.95 GiB**, and wall time from 87.13 to 72.51 s. All saved tracer,
pressure and velocity arrays pass, with largest relative L2 difference `1.60e-15`.
The scaled mass-balance residual is `2.48e-13`, versus `2.43e-13` with degree 4.

The full 1,342,162-tetrahedron degree-2 run completes in 365.11 s and uses 10.75 GiB.
All saved arrays pass against the complete degree-4 reference; the largest relative L2
difference is `7.69e-13`, and scaled conservation residual is at most `1.31e-13`.
The earlier 438.28 s / 28.47 GiB reference predates the shared metadata changes, so this
full-run difference includes both changes. The smaller matched-binary pair isolates the
quadrature effect.

A deliberately variable-porosity 3D control fails: its zonation table has interior knots,
and the degree-2 tracer differs by up to `3.32e-4` mM, relative L2 `2.88e-5`, despite both
runs closing mass balance within `1.71e-13`. Conservation alone does not establish accuracy.
The smaller rule can also change raster sampling and the detection of missing pixels.

Exterior-facet geometry is now computed once per geometry and reused without repeated DM
traversals or collectives. Field labels are queried independently. Exact matching numberings
share immutable storage, saving eight bytes per local dof for each additional matching field.
The facet cache retains 72 bytes per owned exterior facet on x86-64; no separate timing or
peak-RSS improvement is claimed for that cache.

## Assembled versus matrix-free P1

A private ignored release benchmark compares the same shifted Galerkin mass, diffusion and
advection operator using cuSPARSE and direct libCEED CUDA-gen application. There are five
alternating batches of 50 warmed global multiplies. Matrix-free timings include its native
DM scatters and the conservative interoperability fences. No PETSc-recorded host transfers
occur in these multiplies or their SF events.

| Mesh | Assembled median | Matrix-free median | Relative L2 difference |
| --- | ---: | ---: | ---: |
| 720,896 triangles, 361,473 dofs | 44.36 us | 481.21 us | `1.99e-16` |
| 384,000 tetrahedra, 68,921 dofs | 20.39 us | 1,344.61 us | `3.63e-16` |

The implementation retains assembled P1 multiplication. This experiment excludes limiter
derivatives and does not rank other polynomial degrees, quadrature rules, synchronization
strategies or matrix-free implementations.

## Reusable model initialization

[sbmlsim-core PR #310](https://github.com/matthiaskoenig/sbmlsim-core/pull/310) adds a reusable
initializer using the same initialization code as `Stepper`. It preserves initial
assignments, overrides, concentration conversions, consistent algebraic states and the
public parameter prefix. All 189 native engine tests and strict Clippy checks pass.

On CPU42 of hu-gpu, 216,000 driven copies of slidesim's SPT liver model with 50 rotating
zonation/volume override sets take median 1.483 s with fresh steppers and 0.076 s with the
initializer, a 19.5-fold improvement over three runs. Every state and parameter is checked
bit for bit outside timing. Compilation is excluded; output writes are included. This is
initialization alone. Slidesim uses released v0.68.0; the initializer API remains in the
separate, unmerged PR and will require a subsequent release before integration.

## Remaining costs

In the shipped 3D GPU run, setup consumes 73.23 of 139.63 s. Pressure adds 35.71 s and output
9.69 s. Faster transport alone has limited remaining effect on this short run. Reusing an
unchanged mesh and compiled model across parameter studies, reducing setup storage and
selecting the required output formats are the next targets to measure. The initializer
microbenchmark does not establish a corresponding speedup of complete setup.

The longer coupled case still records substantial Jacobian traffic. Multigrid, bounds,
coupling and output retain host access, and conservative CUDA fences limit overlap. A
shared-stream interface and further device work should be measured with a CUDA profiler
before changing synchronization. These one- and two-rank controls also do not establish
multi-node scaling or the best CPU/GPU allocation for a different vessel tree.

## Reproduce

Build CUDA dependencies as in [Development](../development.md#native-cuda-build). For fields
`S` and `P`, select device transport explicitly after `--`:

```bash
-use_gpu_aware_mpi 0 -mat_type aijcusparse -dm_vec_type cuda -dm_mat_type aijcusparse \
  -cells_ceed /gpu/cuda/gen \
  -S_afc_ceed /gpu/cuda/ref -P_afc_ceed /gpu/cuda/ref
```

The tested tighter coupled ILU configuration additionally uses:

```bash
-S_mg_coarse_pc_type ilu -S_mg_coarse_pc_factor_levels 1 -S_ksp_rtol 1e-9 \
  -P_mg_coarse_pc_type ilu -P_mg_coarse_pc_factor_levels 1 -P_ksp_rtol 1e-9
```

For the vessel tracer CPU configuration, the flags are:

```bash
-perfusion_mg_coarse_pc_type gamg \
  -tracer_mg_coarse_pc_type ilu -tracer_mg_coarse_pc_factor_levels 1
```

Its supplied linear tolerance remains `1e-10`. Add `-pde_quadrature_degree 2` only after
validating the reduced rule for the study. Use one visible GPU per MPI rank for device AFC.
The shipped GED comparison uses the same pressure option, with the transport prefix `ged`,
KSP tolerance `1e-9`, and `-ged_afc_ceed /gpu/cuda/ref` on its GPU variant. Its exact input
and both option lists are retained in the raw files.

Raw source records are in the [raw data folder](2026-12-performance-followup/raw/device.json)
and under the server's `stage2-current-main`, `stage3-device-afc`, `coarse-hypre`,
`quadrature-degree`, `vessel-ged-validation` and `initializer-api` subfolders. They retain
commands, inputs, comparisons, solver counters, hashes and hardware provenance.
Regenerate the figures and combined JSON
with `python3 scripts/bench/followup_report.py`. The ignored operator benchmark is
`operators::device_bench::assembled_vs_matrix_free_p1` in the `pde` library tests; its source
documents the CUDA environment and mesh-size options.
