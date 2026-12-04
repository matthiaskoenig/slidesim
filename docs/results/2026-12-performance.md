# Native CPU and GPU performance

Status: 2026-12-04. The measurements below compare baseline commit `976f104` with the archived
candidate in `/data/slidesim/performance-2026-12-04/final-source.tar.gz`. The candidate contains
the memory, assembly and optional CUDA changes described below. The model equations,
spatial discretization and study tolerances are unchanged between each pair of runs.

The largest measured case falls from 586.37 to 236.89 s with GPU cells and sparse algebra,
a 2.48-fold end-to-end speedup in a single matched-core comparison. Smaller cases often favor
GPU cells with CPU transport. GPU sparse algebra does not improve every coupled run. The
default remains CPU execution, with explicit options for each GPU path.

These measurements use two-dimensional tissue and coupled cell models. The implementation
was subsequently ported onto `main` at `c569458`, preserving its existing 3D meshes, vessel
transport and threaded CPU kernels. That integration used sbmlsim-core v0.67.1. The
[follow-up report](2026-12-performance-followup.md) covers the final implementation, 3D vessel
validation, device AFC, coarse solvers and quadrature. The published timings below describe
the archived candidate; they do not establish
performance of that integration or its existing 3D vessel systems. No new physics is added.

## Changes

- Discretizations share the geometry, basis, restrictions and quadrature data of the same mesh
  level and libCEED context. PETSc DMs and boundary constraints remain independent. A change
  to the source coordinates or local cell layout invalidates the shared geometry.
- The residual applies lumped mass with PETSc's pointwise vector kernel instead of keeping a
  separate sparse mass matrix. Operators share a reusable COO assembly buffer across fields
  and multigrid levels, and stream edge weights directly into it.
- Native batched cells no longer keep five intermediate staging vectors. Initialization
  fills flat arrays directly, and checkpoints store only the parameters that can change.
  Full overwrites of libCEED input vectors do not first download the old device values.
- The existing coarse policy remains: serial LU and distributed GAMG, with a 5,000-equation
  direct-solve target inside GAMG. Size-based serial GAMG substitutions were rejected after
  benchmarking. Existing PETSc options can override the policy.
- `-cells_ceed` and `-ceed` select independent cell and PDE libCEED backends. PETSc matrix
  selection is applied before COO preallocation, and PDE DMs honor `-dm_vec_type` and
  `-dm_mat_type`, including the matrices used for interpolation.
- `--no-vtu` and `--no-zarr` select the output formats. The cell VTU writer initializes only
  when it is used. These flags were not used for the paired measurements below.

## Setup and validation

All remote source, dependencies, caches, outputs and measurements are under
`/data/slidesim/performance-2026-12-04` on `hu-gpu` (`gpu1`). The server has two AMD EPYC 7763
processors and five NVIDIA GeForce RTX 4090 GPUs with 24 GiB each. The native dependencies are
PETSc 3.26.1 and libCEED 1.1.2. CUDA uses toolkit 12.0, compute capability 8.9 and GCC 12 as
the nvcc host compiler. The system Open MPI is not CUDA-aware; CUDA PETSc runs pass
`-use_gpu_aware_mpi 0`.

The paired harness runs one MPI rank pinned to one CPU, with one visible GPU for a GPU
variant. Each campaign is sequential and rotates the variant order between repetitions.
Other work was active on the server. Separate campaigns used different pinned CPUs, so
their absolute times should not be compared across campaigns. The raw measurements retain
load averages, each wall time and the paired speedups.

Each measured process performs its complete setup, simulation and outputs. A separate cold
start populates the model and driver caches before the repetitions. Both VTU and Zarr are
enabled for every variant. Host memory is peak RSS from GNU time. Device memory is sampled
from NVIDIA's process accounting and reported separately; host RSS alone is not total GPU
memory use.

`compare_results` reads both result stores and checks mesh, tags, element IDs, output times,
and every field and cell array at every saved time. Each array must be finite and satisfy

\[
\max |u - u_{ref}| \leq 10^{-9} + 10^{-5}\max |u_{ref}|.
\]

The comparison uses the unchanged solver as its reference, not a more accurate time- or
mesh-refinement reference. It checks that an optimization preserves results; it does not
establish the absolute accuracy of the study. All completed comparisons in the accompanying
data pass. The native workspace suite passed 575 tests, with two skipped. The final coarse
policy additionally passed all 14 multigrid tests. Workspace Clippy, doctests and the
WebAssembly compilation check passed. A small two-rank run using separate GPUs and a tighter
linear tolerance of `1e-10` also passed the full-result comparison against a serial CPU
reference. A separate two-rank attempt on the largest case reached its 900 s limit without
completion. That run does not demonstrate a multi-GPU speedup; distributed coarse solving
remains an open performance problem.

## Workloads

All cases use generated lobules and require no private slide data. Transport has two fields.
The coupled cases use the batched SPT liver cell model. The linear tolerance is `1e-6`, the
transport step is 10 s, and the maximum coupling interval is 120 s.

| Case | Fine triangles | Cell models | Simulated time | Repetitions |
| --- | ---: | ---: | ---: | ---: |
| PDE, refinement 2 | 94,432 | 0 | 120 s | 3 |
| PDE, refinement 3 | 377,728 | 0 | 120 s | 2 |
| One lobule | 5,902 | 5,902 | 3,600 s | 3 |
| Seven lobules | 41,094 | 41,094 | 1,200 s | 3 |
| Tenfold metabolism | 5,902 | 5,902 | 1,200 s | 3 |
| Thirty-seven lobules | 865,608 | 216,402 | 600 s | 1 |

The larger coupled workload has 865,608 fine triangles and 216,402 cell models on 37 lobules,
with outputs at 0, 300 and 600 s. Those output intervals divide into coupling intervals of
100 s. The accepted GPU controls use the same pinned CPU 40 as the baseline, with explicit
LU overrides matching the final default. There is one measurement per variant, reusing the
completed baseline from the earlier campaign. This is exploratory evidence, without an
estimate of run-to-run variation. Its compact records are under `bench-large-lu/runs`.

## Completed paired results

The table gives median end-to-end wall time in seconds; the largest case has one sample.
GPU cells means CPU transport with
CUDA cell integration. GPU algebra means CUDA PETSc vectors and matrices with CPU cells;
the libCEED PDE backend stays on the CPU. Combined selects both GPU paths.

| Case | Baseline CPU | Optimized CPU | GPU cells | GPU algebra | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| PDE, refinement 2 | 11.73 | 11.53 | - | 11.58 | - |
| PDE, refinement 3 | 51.00 | 46.81 | - | - | - |
| One lobule | 7.42 | 7.44 | **6.05** | 10.45 | 9.04 |
| Seven lobules | 41.29 | 40.60 | 24.50 | 40.78 | **24.42** |
| Tenfold metabolism | 8.46 | 8.39 | **5.68** | 11.08 | 7.95 |
| Thirty-seven lobules | 586.37 | - | 411.03 | - | **236.89** |

At refinement 3, the CPU transport phase falls from 9.19 to 6.44 s, a 1.43-fold speedup.
Peak host RSS falls from 6.48 to 5.60 GiB, a reduction of 13.6%. End-to-end time improves
by 1.09 times because setup, pressure and output remain substantial costs.

On seven lobules, GPU cells reduce the cell phase from about 17.9 to 1.5 s. The complete run
is about 1.69 times faster. GPU cells use about 462 MiB of sampled device memory in that case.
The difference between GPU cells alone and the combined path is small compared with the
variation of these short runs. GPU cells alone is the simpler recommendation for the coupled
SPT examples. On the one-lobule and tenfold-metabolism cases, GPU algebra slows transport.

On 37 lobules, the combined path cuts transport from 373.49 to 121.19 s, a 3.08-fold speedup,
and the cell phase from 78.93 to 2.03 s. Peak host RSS is 13.79 GiB, plus 3.33 GiB of sampled
device memory; the CPU baseline uses 16.07 GiB of host memory. GPU cells alone use 14.01 GiB
of host memory plus 542 MiB on the device. Both accepted GPU runs match all 17 result arrays,
with worst scaled maximum errors below `2.4e-13`.

A separate optimized CPU control on CPU 8 finished in 446.60 s and used 13.85 GiB peak RSS,
13.8% below the baseline. Its full-result comparison passes with a worst scaled maximum error
of `2.19e-13`. Its time is excluded from the matched-core table and figure because it used a
different CPU core. These measurements confirm the memory saving, while the paired PDE cases
provide the cleaner CPU timing comparison. The raw control is stored under
`coarse-review/large-optimized-serial-lu` on the server.

![Transport speedup, end-to-end speedup and host memory relative to the unchanged CPU solver](2026-12-performance/performance.png)

The [machine-readable results](2026-12-performance/performance.json) contain the medians,
individual samples and field comparison summaries. The [SVG figure](2026-12-performance/performance.svg)
is available for export. The host-memory ratio in the figure excludes device memory.

## Solver choices tested and rejected

A serial LU cutoff of 5,000 equations replaced the efficient direct solve on the seven-lobule
mesh with GAMG. Transport rose from about 14.1 to 18.1 s. Raising the cutoff to 25,000 retained
LU for that 21,166-vertex coarse mesh, but the 37-lobule CPU run then exceeded 900 s against
586 s for the baseline. Its combined GPU variant completed in 803.5 s, with field differences
up to `1.77e-4` of the reference peak, failing the result comparison. These experiments
increased transport cost and changed nonlinear recovery decisions. The final implementation
retains the original serial LU policy. The rejected large runs are excluded from the paired
result table.

Forcing GAMG on all CUDA coarse levels also changed nonlinear recovery decisions. In the
refinement-2 PDE case, the field difference reached 0.3% of its peak, failing the result
comparison. Retaining the same coarse policy as the CPU restored agreement to approximately
`1e-14` of the peak. The rejected run is not included in the paired result table.

The limiter, coupling and several setup operations still access host memory. Selecting GPU
matrices does not port those operations. This is why a faster sparse transport phase does not
necessarily make the full coupled simulation faster. Per-cell initialization still uses the
engine's initializer through `Stepper::new`; replacing it without an upstream reusable
initializer would duplicate the SBML rules for overrides, initial assignments and compartment
volumes.

## Remaining bottlenecks and priorities

1. **Keep the nonlinear transport path on the device.** The current GPU sparse option still
   transfers values for host residual, AFC limiter and exchange calculations. Port those
   calculations together with numeric COO assembly, retaining device vectors between solves.
   PETSc explicitly supports device COO assembly and warns that GPU matrices do not move
   application callbacks to the GPU. This is the next architectural change to measure against
   the complete coupled run, rather than a sparse-kernel microbenchmark.
   [PETSc GPU support](https://petsc.org/release/overview/gpu_roadmap/),
   [PETSc matrix assembly](https://petsc.org/release/manual/mat/).
2. **Tune the coarse solver for the transport operator.** The coarse mesh can itself contain
   over 100,000 vertices. Direct factorization eventually limits memory and parallelism, but
   replacing it with one AMG cycle can increase outer iterations and nonlinear retries.
   Test advection-aware preconditioners and convergence-controlled coarse solves with field
   comparisons. hypre provides interpolation and relaxation choices for different operators,
   including GPU-supported choices; its diffusion defaults are not evidence of optimality
   for this transport problem. A hypre build and its tuning remain unmeasured here.
   [hypre BoomerAMG](https://hypre.readthedocs.io/en/stable/solvers-boomeramg.html).
3. **Reuse model initialization and reduce mesh metadata.** A reusable initializer in the
   cell engine would avoid constructing a solver per cell while preserving SBML semantics.
   Further geometry savings require reducing independent PETSc DM metadata and repeated
   per-field state, beyond the shared libCEED arrays implemented here. Measure setup and RSS
   separately so those improvements remain visible even when the solve dominates.
4. **Compare assembled and matrix-free P1 transport on the device.** slidesim already uses
   libCEED operators; a matrix-free residual still needs an effective preconditioner and a
   device limiter. Published low-order GPU kernels perform well for Laplace and elasticity,
   but that result does not establish a speedup for nonlinear, advective AFC transport.
   [Settgast et al., low-order matrix-free kernels](https://arxiv.org/abs/2308.09839).
5. **Preserve separate solver blocks when vessel transport is added.** A design to evaluate
   is a sparse one-dimensional vessel graph coupled conservatively to tissue, with local cell
   Jacobians handled in batches. For strong coupling, test a block preconditioner with tissue
   multigrid and a vessel solve through an approximate Schur complement. PETSc already provides
   graph distribution through DMNetwork and block preconditioning through PCFIELDSPLIT.
   This is a proposed direction, not a measured fastest method or an implemented physics change.
   [PETSc networks](https://petsc.org/release/manual/dmnetwork/),
   [PETSc field splits](https://petsc.org/release/manualpages/PC/PCFIELDSPLIT/).

For smaller coupled workloads, start with CPU transport and GPU cells. For the measured large
case, the combined GPU path is fastest. Retain full-result comparisons and select sparse GPU
algebra when it reduces complete-run time. For large
production runs that do not need VTU files, `--no-vtu` also avoids that output cost and its
cell-writer setup. Both formats remain enabled in the paired measurements above.

## Reproduce

Use the archived candidate source for the historical measurements in this page. For a new
comparison of the integrated code, build a baseline and candidate with the same model,
sbmlsim-core release and result contract. Build the CPU and CUDA dependencies as described in
[Development](../development.md#native-cuda-build), and keep an unchanged release binary from
`976f104`. Build the result comparator with the optimized source:

```bash
cargo build --release -p slidesim --bin slidesim --example compare_results
```

The server campaign used separate CPU and CUDA PETSc installations. Its `gpu-algebra` wrapper
sources the CUDA dependency `env.sh` before executing the CUDA binary, so that the CPU
library path of the parent does not override its run path. Reproduce the measured campaign
on that server with a fresh output directory:

```bash
bench=/data/slidesim/performance-2026-12-04
. /data/slidesim/env.sh
export LD_LIBRARY_PATH="$bench/deps/ceed-cuda/lib:$LD_LIBRARY_PATH"
CUDA_VISIBLE_DEVICES=0 python3 scripts/bench/performance.py \
  --baseline "$bench/target/baseline/release/slidesim" \
  --optimized "$bench/target/optimized/release/slidesim" \
  --gpu-petsc "$bench/gpu-algebra" \
  --compare "$bench/target/optimized/release/examples/compare_results" \
  --out "$bench/reproduce" --mpi-tmp /data/slidesim/perf-mpi-reproduce \
  --cases pde_r2,quick,ring,stiff --repeats 3 --cpu 8 --gpu
```

`--cases pde_r3,large --timeout 900 --repeats 1` selects the larger workloads. The harness stores cold
starts, input studies, commands, logs, resource peaks and comparisons under `OUT/runs`.
After copying the compact measurement files locally, regenerate the figure and data with
`scripts/bench/report.py --runs <campaign>/runs`, repeating `--runs` for `bench-final`,
`bench-large-v1` and `bench-large-lu`.
The script includes only cases with completed median files and reports missing comparisons.
