# Voxel scale-up B: cell models and MRI on the voxel grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The gadoxetate cell model runs in every tissue voxel, integrated by sbmlsim-core's `cuda` target (Rodas3, one thread per voxel) and coupled to the implicit sweep by Strang splitting, with MRI, linear CT and region curves; on the CPU as the reference CI checks, and on one RTX 4090 for set 10 beads and trees at 100 um, 300 s, adding at most 38 s and 30 bytes per voxel.

**Architecture:** sbmlsim-core gives the model's CUDA C source with a per-point device entry and the model's conservation laws. slidesim appends one fused kernel to that source: per slot it reads the blood from the transport, integrates the closed voxel over the split step, clamps and projects onto the laws, and gives the blood the exact remainder, so the balance closes by construction. The CPU reference runs the same source compiled on the host per voxel and the same coupling in Rust. Observation (MRI, CT, region amounts and means) is a per-voxel operator reduced per fixed 16^3 brick of the grid (the `reduce` module shared with scale-up A); its volumes go through the field pyramid, so level `m` of `mri` is the MRI volume.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` 0.19 (driver, NVRTC, dynamic loading), CUDA C kernels compiled by NVRTC, sbmlsim-core (`sbmlsim-c` for `generate_cuda` and the host `Library`, `sbmlsim-engine` for the reference stepper), rayon, zarrs, serde/schemars contracts.

**Spec:** `docs/superpowers/specs/2026-12-06-voxel-cells-design.md`, on top of `docs/superpowers/specs/2026-12-04-voxel-core-design.md` (sections "Cell models and coupling", "Observation", "Result store `result/3`"), which stays the authority where B does not change it. Built beside `docs/superpowers/specs/2026-12-06-voxel-multi-gpu-design.md` (scale-up A). Read all three, and `docs/methods/voxel/{cells,observation,store,transport}.md`, before any task.

## PR boundaries

- **PR 1 (Tasks 1-7): sbmlsim-core and the coupling on the CPU.** The bump to the latest release, the sbmlsim-core release the coupling needs, the study contract, the cell model, the fixed-brick reductions, the coupled step and the run's Strang loop on the CPU with totals and summary. CI checks the coupling from here on. Carries this plan where it is not on main yet.
- **PR 2 (Tasks 8-9): the cells on CUDA.** The fused kernel and the CUDA run with cells, its memory, balance and drift gates.
- **PR 3 (Tasks 10-12): observation.** Regions, MRI and CT in the contract, the lumen map, the per-voxel operators, region curves and the volumes in the store, on the CPU and on CUDA.
- **PR 4 (Tasks 13-14): studies, methods pages, gates.** The shipped cell studies, the methods pages, the hu-gpu gates.

Each PR is green in CI (CPU), carries the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on hu-gpu in its description (PR 1 too: its CPU code must not break the CUDA tests), and merges when green and reviewed.

**Scale-up A runs in parallel** and touches the same places. Whichever merges second rebases onto the other and keeps both behaviours; no task waits for A. The places, by task: `crates/voxel/src/run.rs` and the run loop (Task 7, 9, 11, 12); `crates/contracts/src/voxel_summary.rs` (Tasks 7, 9, 11); the store's fields and `Result3Meta` (Task 11); `transport/pyramid.rs`, `transport/gpu.rs`, `transport/device_plan.rs` (Tasks 8, 12); the reductions (Task 5: the `reduce` module is specified identically in A's Task 2; whichever lands first creates it and the other uses it). `voxel-summary/1` and `result/3` are unreleased (v0.1.0 predates them) and change in place, as the speed plan did; if A has moved the summary's version by then, B's keys go into A's version.

## Global Constraints

- Docs, comments and commits in plain English; never the em dash character (use `-`); no agent attribution anywhere (no Co-Authored-By, no "Generated with" lines) in commits, PRs, code or docs. Conventional commits.
- No backwards compatibility: contracts move, every consumer moves, no aliases. Schemas only via `cargo run -p contracts --example write-schemas`. Never edit CHANGELOG.md or generated files by hand.
- Our own libraries at their latest release: sbmlsim-core (`sbmlsim-abi`, `sbmlsim-c`, `sbmlsim-engine`, and `SBMLSIM_CORE_KERNEL_REV` of `deps/versions.env`, the commit of the same tag) always at the latest release; a fix the `cuda` target needs is made and released in sbmlsim-core first (its `docs/development.md#release`), then bumped here.
- Kernels: plain CUDA C in `crates/voxel/kernels/*.cu` (`include_str!`), compiled by NVRTC with `-DREAL=float|double` and `--fmad=false` fixed in `CudaDevice::ptx`, through `CudaDevice::module`; cudarc; no cuBLAS, CUB, Thrust. A run in double equals the CPU reference (bit for bit where no libm call differs; to 1e-10 relative through the cell model and the MRI's `exp`).
- `crates/voxel` depends on no `petsc`, `ceed`, `pde`, `cells` or `parallel`. This plan rules in `sbmlsim-c` and `sbmlsim-engine` (workspace dependencies, no PETSc behind them) and `sbmlsim-abi`; nothing else new.
- Determinism: no float atomics (integer atomics for failures, step counts and the largest projection as the bits of a non-negative double); every sum over voxels per fixed 16^3 brick of the grid combined in a fixed tree over the brick ids (Task 5, the module shared with scale-up A); two runs give the same bits.
- Units: um, s, Pa, mM; amounts mM um^3; the cell model in its own units, its time in `cells.time_unit_s` s, its compartments the voxel's volume shares (Task 6).
- Values from the design, verbatim: the `cuda` target against the engine per voxel, double at rtol 1e-6 to 1e-5 relative, float at rtol 1e-4 to 1e-3; GPU in double equals the CPU reference to 1e-10 relative; balance (blood, lumen, each cell species, inflow and outflow) closes to 1e-12 relative in double; no negative concentration; conserved pools drift less than 1e-6 per hour in float with the projection; split step 5 s in the shipped studies, an even multiple of the field step (0.25 s); set 10 beads and set 10 trees at 100 um, 300 s, one RTX 4090, single, cells, MRI and region curves, at least 10 % of the card free; cells, coupling and MRI add at most 38 s to set 10 beads (transport-only run today 116.2 s total); B adds at most 30 bytes per voxel to the peak (single); the MRI voxel is `2^m` fine voxels on a side; MRI defaults `r1 = 14.6` 1/(mM s) (cells), `T1 = 0.55 s`, `T2* = 0.045 s`, `TR = 0.1 s`, `TE = 0.005 s`, flip 80 deg, blood from Ziemian et al. 2021 at the field strength.
- Local tests: `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts` (crates on PETSc after `source deps/install/native-check/env.sh`); `scripts/check.sh --fast` per task; full `scripts/check.sh` only before a PR. A test on more than one thread gets its `.config/nextest.toml` entry (default and ci lists). Long descriptive snake_case test names; doc comments on every public item in the repo's prose style.
- A CUDA test starts with `let Some(dev) = voxel::testing::cuda_or_skip() else { return };`.
- hu-gpu (`ssh hu-gpu`) is shared: `source ~/.cargo/env`, `nice -n 10 taskset -c 0-31`, tests there with `-p voxel -p contracts` only and `SLIDESIM_REQUIRE_CUDA=1`, one GPU `nvidia-smi` shows free (`CUDA_VISIBLE_DEVICES`); ncu is admin-only, profile with nsys.
- Temporary files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`, removed after use.
- Where a measurement says a gate is out of reach, stop and report the numbers for a ruling; never loosen a gate in a test.

## Review Focus

1. **An output or curve time inside a split step, and a shortened split step that is no even multiple of `time.dt`** (outputs at 0.3 s and 1.7 s, `split_step` 5, `dt` 0.25): the split step ends at the stop, its halves advance by the transport's rest rule (no sliver, no step above `dt`), the cells run over the shortened step, and the balance closes (Task 7).
2. **A voxel whose cell model fails** (its step below `1e-10` of the interval, or `CELL_MAX_STEPS` attempts): the run stops with `VoxelError::CellStep` naming the voxel `[i, j, k]`, the interval and the reason, on the CPU and on CUDA, and leaves no store behind (Tasks 6, 8).
3. **Voxels without a cell model**: bead voxels and fully lumen voxels hold no cell, keep no cell state and get no exchange; the MRI is NaN in a bead voxel and the lumen's signal in a fully lumen voxel; a thin tissue voxel (tissue 1e-6) neither divides by zero nor goes negative (Tasks 6, 11).
4. **A voxel without agent** (all 0, the shipped infusion's start): the projection is skipped where a law's sum is 0, no NaN (0/0) enters a state or the totals (Task 6).
5. **Names and boxes the study gets wrong**: a field named `mri`, `ct` or `cells.<state>`, a region `all` or named twice, a region box that holds no voxel centre or lies outside the grid, an MRI `level` above the coarsest level: each refused naming the key before the run touches its outputs (Task 10).

---

### Task 1: sbmlsim-core at its latest release

**Files:**
- Modify: `Cargo.toml` (the three `sbmlsim-*` tags and the comment above them), `Cargo.lock`, `deps/versions.env` (`SBMLSIM_CORE_KERNEL_REV` and its comment), `docs/methods/voxel/index.md` and `docs/methods/voxel/cells.md` (the release they name as current)

**Interfaces:** none new. The latest release at planning time is v0.71.0; check again with `npx -y gh-axi release list -R matthiaskoenig/sbmlsim-core` and take the newest.

- [ ] **Step 1:** Set the tags to the latest release and `SBMLSIM_CORE_KERNEL_REV` to the commit of that tag (`git ls-remote https://github.com/matthiaskoenig/sbmlsim-core refs/tags/vX.Y.Z^{}`); `cargo update -p sbmlsim-abi -p sbmlsim-c -p sbmlsim-engine`.
- [ ] **Step 2:** Run `source deps/install/native-check/env.sh && env -u CARGO_TARGET_DIR cargo nextest run -p cells -p simulation -p voxel -p contracts` and `scripts/check.sh --fast`; expect PASS. A failure from the release's changes is fixed here (or, if it is sbmlsim-core's bug, in sbmlsim-core first).
- [ ] **Step 3: Commit** `build: sbmlsim-core vX.Y.Z`.

### Task 2: sbmlsim-core: the per-point entry and the conservation laws of the `cuda` target, released

**Files (repository sbmlsim-core, a worktree `/datam2/worktrees/sbmlsim-core-cuda-laws` from `develop`):**
- Modify: `crates/c/src/cuda.rs`, `crates/c/src/lib.rs` (export), `crates/c/tests/cuda.rs`, `release-notes/x.y.z.md`
- Then in slidesim: as Task 1 Step 1 to the new release.

**Interfaces (sbmlsim-c, produced):**
- `CudaSource::point_function: String`, `<prefix>rodas3_point`, documented as the stable per-point entry of device and host code: `void <prefix>rodas3_point(long long i, long long n, REAL t0, REAL t1, REAL *y, const REAL *p, REAL *h, int *status, int *steps, REAL rtol, REAL atol, int max_steps)`, callable with `i = 0, n = 1` on a thread's own arrays.
- `CudaSource::conservation: Vec<ConservationLaw>`; `pub struct ConservationLaw { pub terms: Vec<(usize, f64)> }`, state indices into `state_ids` ascending, coefficients non-zero: `sum c_k y_k` is constant along every solution for every value of the point parameters. From the stoichiometry of the reactions over the states that hold species amounts (a state that stores a concentration enters with its compartment's size where that compartment is constant and no point parameter; a law through a point-parameter compartment is left out); rate-rule states and parameters are in no law. The basis is the minimal semipositive laws (every coefficient >= 0) where they span the left null space, else the reduced row echelon basis.
- [ ] **Step 1: Write the failing tests** in `crates/c/tests/cuda.rs`: `the_point_function_is_the_per_point_entry` (`point_function == kernel + "_point"`; a host build calling it with `n = 1` per point equals `<prefix>rodas3_host` over the points bit for bit); `an_uptake_and_export_network_conserves_its_four_species` (an inline SBML of the gadoxetate shape: plasma, liver, bile, lumen species, uptake, back export, biliary excretion, a `tsim` rate rule: one law, the four species with coefficient 1, `tsim` in none); `a_decay_has_no_law`; `two_disjoint_pools_give_two_semipositive_laws`; `a_law_holds_along_a_host_integration` (double, rtol 1e-8: `sum c_k y_k` within 1e-12 relative of its start after 100 time units).
- [ ] **Step 2: Run** `cargo nextest run -p sbmlsim-c --test cuda`; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS, then sbmlsim-core's own checks.
- [ ] **Step 5:** PR to `develop`, merge, release per `docs/development.md#release` (release notes name both additions). Then in slidesim the bump of Task 1 Step 1 to that release, the tests of Task 1 Step 2, commit `build: sbmlsim-core vX.Y.Z, the cuda target's point entry and conservation laws`.

### Task 3: A voxel study takes cells

**Files:**
- Modify: `crates/contracts/src/voxel.rs` (`check_voxels` calls the new check), `crates/contracts/src/lib.rs` (export), `crates/contracts/tests/contracts.rs`, `crates/voxel/src/run.rs` (`parts_not_run`), `docs/contracts.md` (the voxel study's `cells` paragraph)

**Interfaces:**
- Produces: `pub fn check_voxel_cells(study: &Study, precision: Precision) -> Result<(), ContractError>`, called by `check_voxels` when `study.cells` is set. `pub const SINGLE_CELLS_RTOL_MIN: f64 = 1e-4`. Refusals (`ContractError::Invalid`, the message naming the key):
  - `cells.species` other than exactly one link: `"cells.species: the voxel engine couples one species of the cell model with one field, got {n}"`;
  - `cells.areas` given: `"cells.areas: a voxel grid has no area tags, every tissue voxel holds a cell"`;
  - a parameter whose value is no number or that has `replace`: `"cells.parameters[{i}] '{id}': the voxel engine takes a number"`;
  - `split_step` not `2 k time.dt` for an integer `k >= 1` (to `1e-9` relative): `"cells.split_step ({s}) must be an even multiple of time.dt ({dt}): the cells run between two halves of whole transport steps"`;
  - single precision with `cells.rtol < 1e-4`: `"cells.rtol ({r}) is below 1e-4, which the cells in voxel.precision single cannot hold: set cells.rtol >= 1e-4 or voxel.precision double"`.
- `parts_not_run` no longer lists `cells`; it lists `cells.solver` where it is `engine` and `cells.outputs` where it is not empty (the voxel engine integrates by Rodas3 on its device and writes the model's states).
- [ ] **Step 1: Write the failing tests** in `crates/contracts/tests/contracts.rs`: one per refusal above (`a_voxel_study_couples_exactly_one_species`, `a_voxel_split_step_must_be_an_even_multiple_of_the_step` with 5 and 0.25 accepted, 0.25 and 0.75 refused, 0.5 accepted, `a_single_precision_voxel_study_needs_a_cells_rtol_of_at_least_1e_4`, `voxel_cells_take_no_areas`, `voxel_cell_parameters_are_numbers`) and `the_fem_cells_study_is_unchanged` (`check_cells` of `testdata/studies/vessels/vessels_10_ged.study.json` still passes); in `crates/voxel/src/run.rs`'s tests, `parts_not_run` of a study with `solver: engine` and `outputs: ["SI"]` is `["cells.solver", "cells.outputs"]`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts -p voxel`; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(contracts): a voxel study couples one cell species at an even split step`.

### Task 4: The cell model of a voxel run

**Files:**
- Create: `crates/voxel/src/cells/mod.rs`, `crates/voxel/src/cells/model.rs`, `crates/voxel/tests/cells_model.rs`
- Modify: `crates/voxel/Cargo.toml` (`sbmlsim-c`, `sbmlsim-abi`, `sbmlsim-engine`), `crates/voxel/src/lib.rs`, `crates/voxel/src/error.rs`

**Interfaces:**
- Consumes: `sbmlsim_c::{generate_cuda, CudaSource, ConservationLaw, Library, BuildOptions}` (Task 2).
- Produces:
  - `VoxelError::Cells(String)` (message `"the cell model: {0}"`).
  - `pub struct CellModel` with `pub source: CudaSource`, `pub link: usize` (state of the coupled species), `pub field: String`, `pub law: Vec<(usize, f64)>` (the law holding `link`), `pub other_laws: Vec<Vec<(usize, f64)>>`, `pub stored: Vec<usize>` (every state but `link`, ascending), `pub species: Vec<bool>` (per state), `pub compartment: Vec<CellCompartment>` (per state), `pub initial: Vec<CellInitial>`, `pub parameters: Vec<f64>` (the study's, in the order of `cells.parameters`), `pub time_unit_s: f64`, `pub rtol: f64`, `pub atol: f64`.
  - `pub enum CellCompartment { Blood, Cells, Fixed(f64), None }` (a species in `volumes.blood`, in `volumes.cells`, in another constant compartment of that size; a non-species state).
  - `pub enum CellInitial { Concentration(f64), Value(f64) }`: a species starts at the concentration the model gives it at its defaults (its initial amount over its compartment's default size), in the voxel's compartment; another state at its value.
  - `CellModel::load(spec: &CellsSpec, study_dir: &Path) -> Result<CellModel, VoxelError>`: `generate_cuda` with the point parameters `[volumes.blood, volumes.cells, parameters' ids...]`.
  - `CellModel::host_library(&self, precision: Precision) -> Result<Arc<Library>, VoxelError>`: the source compiled on the host as C++17 (`BuildOptions::from_env()` with the compiler `"$CXX -x c++ -std=c++17"`, `$CXX` else `c++`), `#define REAL double|float` first, as sbmlsim-c's own tests build it.
  - `pub const CELL_MAX_STEPS: i32 = 10_000` (step attempts per voxel per split step).
- Refusals (`VoxelError::Cells`, naming the cause): sbmlsim-c's `CError` (events, delays, algebraic rules) as its message; the linked species no state or a state that stores a concentration; the linked species in no law (`"... is in no conservation law of the model: the closed voxel and the balance need its total"`); laws with a negative coefficient or sharing a state (`"... the voxel engine projects onto disjoint laws with coefficients >= 0"`).
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/cells_model.rs` (`testdata/models/gdeobdtpa_liver.xml` with the cells section of `testdata/studies/vessels/vessels_10_ged.study.json`):
  - `the_gadoxetate_model_couples_ged_ext_in_one_law_of_its_four_species`: `state_ids` hold `ged_ext, ged, ged_bi, ged_lumen, tsim`; `link` is `ged_ext`; `law` the four species with coefficient 1; `stored` the other four states; `compartment[ged] == Cells`, `[ged_ext] == Blood`, `[ged_bi] == Fixed(1.0)`, `[tsim] == None`.
  - `the_cuda_target_follows_the_engine_in_double` (design: rtol 1e-6, 1e-5 relative): 64 points with `Vext, Vli` from tissue fractions in [0.05, 1] and porosity 0.15, `ged_ext` from 0.5 mM, 30 min: the double host build at rtol 1e-6 against `sbmlsim_engine::Stepper` on the C target's `CModel` at rtol 1e-10 (as `crates/cells/src/engine.rs` builds it), every state within 1e-5 relative (of its largest value over the points).
  - `the_cuda_target_follows_the_engine_in_float`: the float host build at rtol 1e-4, within 1e-3.
  - `a_model_with_an_event_is_refused_naming_events`, `a_linked_species_in_no_law_is_refused` (an inline decay model), `overlapping_laws_are_refused`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test cells_model`; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cell model of a voxel run from sbmlsim-core's cuda target`.

### Task 5: Sums per fixed brick of the grid (shared with scale-up A)

This module is the same one scale-up A's plan (`docs/superpowers/plans/2026-12-06-voxel-multi-gpu.md`, Task 2) defines, with the same interface and shape, so both plans produce one `reduce` module. If A's Task 2 has landed on main, skip Steps 1-4: use A's module as it is. Otherwise create it here with exactly the interface below and only the tests below; A's Task 2 then adds its own moves (sweep amounts, perfusion dot products) onto it.

**Files:**
- Create: `crates/voxel/src/reduce.rs`, `crates/voxel/kernels/reduce.cuh`, `crates/voxel/tests/reduce.rs`
- Modify: `crates/voxel/src/lib.rs`, `crates/voxel/src/perfusion/balance.rs` (`Neumaier` becomes `pub(crate)` of `reduce`)

**Interfaces:**
- Produces (`crate::reduce`, `pub`):
  - `pub const BRICK: usize = 16; pub const LANES: usize = 32;` (A sets `BRICK = ALIGN`, its cut alignment, which is 16.)
  - `pub trait Accumulator: Copy + Default + Send + Sync { fn add(&mut self, x: f64); fn merge(&mut self, other: Self); fn value(self) -> f64; }`, implemented by `Plain(f64)` and `Neumaier`.
  - `bricks(dims: [usize; 3]) -> [usize; 3]`, `brick_of(dims: [usize; 3], ijk: [usize; 3]) -> u64` (bricks x fastest).
  - `brick_sum<A: Accumulator>(dims: [usize; 3], brick: u64, value: impl Fn(u64) -> Option<f64>) -> A`: `value` of each global voxel (64-bit index), `None` adds nothing.
  - `tree_combine<A: Accumulator>(partials: &[A]) -> A`: aligned pairs level by level, an odd last carried up, `A::default()` for none.
  - `grid_sum<A: Accumulator>(dims: [usize; 3], value: impl Fn(u64) -> Option<f64> + Sync) -> A`: every brick on the pool, combined.
- The shape (CPU and `reduce.cuh` alike; the kernels of Tasks 8 and 12 use it):
```text
brick b: voxels at in-brick position q = x + 16 (y + 16 z), x, y, z in 0..16, those inside the grid
lane j (0..32): adds the voxels q = j, j + 32, j + 64, ... ascending; lanes merged 0, 1, .., 31
bricks: tree_combine over the brick ids (the tree may run on the device, same bits)
```
- [ ] **Step 1: Write the failing tests** in `tests/reduce.rs`: `a_grid_sum_is_the_same_on_one_and_eight_threads` (nextest entry); `a_grid_sum_does_not_depend_on_slabs` (random values, one in ten `None`, on dims `[83, 47, 37]`; the voxels split into 2 to 5 slabs along x, y or z at multiples of 16; each slab's brick partials placed by brick id and `tree_combine`d equal `grid_sum` bit for bit, for `Plain` and `Neumaier`); `a_brick_sums_in_32_lanes_of_every_32nd_voxel` (one full brick equals a hand-written lane loop bit for bit); `grid_sum_of_ones_counts_the_voxels` (exact).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test reduce`; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): sums per fixed brick of the grid, the same on any partition`.

### Task 6: The coupled cell step on the CPU

**Files:**
- Create: `crates/voxel/src/cells/coupling.rs`, `crates/voxel/src/cells/cpu.rs`, `crates/voxel/tests/cells.rs`
- Modify: `crates/voxel/src/cells/mod.rs`, `crates/voxel/src/transport/mod.rs` (the blood access), `crates/voxel/src/error.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `CellModel` (Task 4), `grid_sum::<Neumaier>` (Task 5), the transport's `TransportPlan::{storage, tissue, voxel_cell, tissue_cells, porosity, volume}`.
- Produces:
  - `Transport::blood(&mut self) -> Blood<'_>`, `pub(crate) enum Blood<'a> { Cpu { u: &'a mut [f64], plan: &'a TransportPlan }, Cuda(DeviceBlood) }` (`DeviceBlood` is Task 8's; on the CPU `u` is the tissue cells' values).
  - `pub enum Cells { Cpu(CpuCells), Cuda(DeviceCells) }` (`Cuda` from Task 8) with `Cells::new(model: Arc<CellModel>, transport: &mut Transport, threads: usize, precision: Precision) -> Result<Cells, VoxelError>` (every tissue cell's stored states from `CellInitial`, its step 0), `step(&mut self, transport: &mut Transport, t0: f64, t1: f64) -> Result<(), VoxelError>`, `amounts(&self) -> Result<CellAmounts, VoxelError>`, `states(&self) -> Result<Vec<Vec<f32>>, VoxelError>` (per species state of `stored`, its concentration in its compartment per voxel in `Grid::index` order, NaN where no cell), `stats(&self) -> CellStats`.
  - `pub struct CellAmounts { pub states: Vec<f64>, pub coupled: f64 }`: per species state of `stored`, `H sum_v y_k`; and the coupled field's amount in the cells, `H sum_v sum_{k in law, k != link} (w_k / w_link) y_k` (each a `grid_sum::<Neumaier>`, `H` the voxel volume).
  - `pub struct CellStats { pub split_steps: u64, pub accepted: u64, pub rejected: u64, pub projection: f64 }` (`projection` the largest `|T / s - 1|` of a law over voxels and steps).
  - `VoxelError::CellStep { voxel: [usize; 3], t0: f64, t1: f64, reason: String }`, message `"the cell model of voxel {voxel:?} failed between {t0} s and {t1} s: {reason}"`, reasons `"its step fell below 1e-10 of the interval"` and `"it made 10000 step attempts"`; on the CPU the lowest failing voxel.
  - `cells::coupling::couple(...)`: the per-voxel step below in Rust, the reference Task 8's kernel repeats operation for operation.
- The step of the tissue cell `c` in voxel `v` (the CPU in double: `REAL` is `f64` and `R_c` is 0):
```text
t     = the voxel's tissue fraction (f32 to f64); S = porosity * t * volume (the sweep's storage)
p     = [porosity * t, (1 - porosity) * t, parameters...]        point parameters
A     = S * u_c + R_c                                          blood amount, double
y     = [stored states of c], y[link] = REAL(A / volume)
T_j   = sum_{k in law j} w_k * y_k                             double, k ascending, every law
integrate y from t0 / time_unit_s to t1 / time_unit_s: point_function(0, 1, ...) on the
      cell's own arrays, h_c the cell's step (kept between split steps), rtol, atol,
      CELL_MAX_STEPS; status != 0 -> VoxelError::CellStep
species states below 0 -> 0
each law j: s_j = sum_{k in j} w_k * y_k (double); if s_j > 0: y_k = REAL(y_k * (T_j / s_j))
      for k in j but link; record |T_j / s_j - 1|
law of link: A' = volume * (T - sum_{k in law, k != link} w_k * y_k) / w_link   (double)
u_c   = A' <= 0 ? 0 : REAL(A' / S);  R_c = A' - S * u_c (single only)
store y_k for k != link
```
  The voxel's total is exact in double by construction; the exchange is `A - A'`. Bead voxels and fully lumen voxels are no tissue cells and hold no cell.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/cells.rs` (a CPU transport of a box `common::box_with_bead_faces` or set 10 at 1000 um, the gadoxetate model):
  - `a_closed_voxel_follows_the_cell_model`: `advection = false`, diffusion 0, initial 0.5 mM, split steps of 5 s to 1800 s: per voxel blood and each cell state within 1e-5 relative of the engine (as Task 4) run over the whole interval from the same start.
  - `the_cell_step_conserves_each_voxel_to_1e_12`: random blood values, one step of 5 s: per voxel `A' + H sum_{k != link} w_k y_k` equals `A + H sum_{k != link} w_k y_k` before, to 1e-12 relative.
  - `no_state_goes_negative`: a 0.5 mM bolus over 60 s at rtol 1e-4: every blood value and species state `>= 0` after every step.
  - `a_voxel_without_agent_stays_without_agent` (Review Focus 4): all 0, five steps: every value 0, no NaN, `projection == 0`.
  - `voxels_without_tissue_hold_no_cell` (Review Focus 3): set 10 beads at 1000 um: `states()` is NaN in every bead voxel; a thin voxel (tissue 1e-6) has finite, non-negative states.
  - `a_failing_cell_model_names_its_voxel` (Review Focus 2): a parameter scaling the uptake by 1e12 with `CELL_MAX_STEPS` reached: `Err(VoxelError::CellStep { .. })` naming `[i, j, k]` and the reason.
  - `the_cell_step_is_bitwise_alike_on_one_and_four_threads` (nextest entry).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement** `couple` and `CpuCells` (cells in blocks on the pool, each a host-library call with `n = 1`, the library from `CellModel::host_library(Precision::Double)`). **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cell models coupled to the blood of each voxel on the CPU`.

### Task 7: The run's Strang loop, cell totals and summary on the CPU

**Files:**
- Create: `crates/voxel/src/run/steps.rs`, `crates/voxel/tests/cells_run.rs`
- Modify: `crates/voxel/src/run.rs`, `crates/voxel/src/run/transport.rs`, `crates/contracts/src/voxel_summary.rs`, `crates/contracts/src/lib.rs`, `crates/contracts/tests/contracts.rs`, `schemas/voxel-summary-1.schema.json` (regenerated), `crates/voxel/src/host.rs`, `crates/slidesim/tests/cli.rs`, `docs/contracts.md`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `Cells` (Task 6), `stops` and `Curves` of `run/transport.rs`.
- Produces:
  - `run::steps` drives every field of the study together from stop to stop (the sequential per-field loop goes; one path). Between two stops: split steps of `min(cells.split_step, to the stop)` without cells the whole interval; each split step: every field `advance(t + tau / 2)`, the cells `step(coupled transport, t, t + tau)`, every field `advance(t + tau)`. `ensure_fields_fit` counts every field's transport at once.
  - Totals, after the coupled field's: `<id>.amount.cells` (`CellAmounts::coupled`) and per stored species state `cells.<state>.amount` (mM um^3); `<id>.residual` becomes `(blood + lumen + cells) - start - inflow + outflow - continuity` over `start + inflow`, with `start` including the cells at time 0.
  - `VoxelSummary.cells: Option<VoxelCellsSummary>`; `pub struct VoxelCellsSummary { pub model: String, pub field: String, pub species: String, pub states: Vec<String>, pub law: Vec<String>, pub split_step: f64, pub split_steps: u64, pub rtol: f64, pub atol: f64, pub steps_accepted: u64, pub steps_rejected: u64, pub projection: f64, pub timings: VoxelCellsTimings }`, `pub struct VoxelCellsTimings { pub setup: f64, pub steps: f64 }` (setup: generation and compilation; steps: the cell steps' wall time, on CUDA from events around each launch). `VoxelPhases.cells: f64`.
  - `HostRun.cells: Option<usize>` (stored states), and the host phases count `8 (stored + 1)` bytes per voxel on the CPU and none on CUDA.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/cells_run.rs` (`voxel::run::run`, CPU, `common::studies::shipped_study` with the cells section of the FEM study, `rtol` 1e-6, double):
  - `a_coupled_run_closes_its_balance_to_1e_12`: beads and trees at 1000 um, a 20 s bolus of 0.5 mM, 60 s: every `ged.residual <= 1e-12`; `ged.amount.cells` at 60 s above 0; each `cells.<state>.amount` finite and `>= 0`.
  - `outputs_inside_a_split_step_end_it` (Review Focus 1): `split_step` 5, `dt` 0.25, outputs `[0, 0.3, 1.7, 5]`, `curve_dt` 5: totals at exactly those times, `steps` as the rest rule gives (the test computes them), residual `<= 1e-12`, `summary.cells.split_steps == 4`.
  - `the_split_error_falls_with_the_split_step`: trees at 1000 um, the bolus, end 20 s, `curve_dt` 20, `dt` 0.25, `split_step` 4, 2 and 1 against 0.5: the error of `ged.amount.cells` at 20 s falls by at least 2.8 per halving (`log2 >= 1.5`, Strang's second order).
  - `a_failed_cell_model_leaves_no_store` (Review Focus 2): the run errs with `CellStep`, `out` holds no `result.zarr` and no `summary.json`.
  - contracts: `the_voxel_summary_schema_has_the_cells` (schema regenerated, a summary with `cells` validates); cli: `the_voxel_summary_reports_the_cells` (a study with cells: `cells.split_steps > 0`, `phases.cells >= 0`).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts -p slidesim`; expect FAIL. **Step 3: Implement**; regenerate the schemas; `docs/contracts.md`: the new totals, `voxel-summary/1`'s `cells` and `phases.cells`, the run paragraph. **Step 4: Run**; expect PASS; `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(voxel): the run couples the cells to the transport by Strang splitting`; then the hu-gpu test run and PR 1.

### Task 8: The coupled cell step on CUDA

**Files:**
- Create: `crates/voxel/kernels/cells.cu`, `crates/voxel/src/cells/gpu.rs`, `crates/voxel/tests/cells_cuda.rs`
- Modify: `crates/voxel/src/cells/mod.rs`, `crates/voxel/src/transport/{mod,gpu,device_plan,pyramid}.rs`, `crates/voxel/src/cuda/memory.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `CellModel::source` (with `point_function`), the sweep's buffers.
- Produces:
  - `pub(crate) struct DeviceBlood { pub u: u64, pub register: u64, pub word: u64, pub voxel_slot: u64, pub slots: u64, pub porosity: f64, pub volume: f64, pub single: bool }` from `Transport::blood` on CUDA (the current values' buffer after the steps queued, the slots' registers and words).
  - The voxel-to-slot map moves from each sweep's `Pyramid` to the flows (`Flows::voxel_slots: Buffer<u32>`), one per run, shared by the pyramid, the cells and the observation.
  - `DeviceCells`: the program is `CellModel::source.code` followed by `cells.cu`, compiled through `CudaDevice::module` under the name `cells-<first 16 hex of the SHA-256 of the program>` with `-DCELL_POINT=<point_function>`, `-DCELL_N=<states>`, `-DCELL_LINK=<link>`, `-DCELL_MAX_STEPS=10000` and the laws as constant arrays the Rust side writes into the program; one thread per slot, nodes skipped; per slot the stored states in the precision's `REAL` (`y[k * slots + s]`) and its step `h`; a failure as `atomicMin` on `slot << 2 | status` (u64); step counts by integer `atomicAdd`; the largest projection by integer `atomicMax` on the bits of the non-negative double. Errors name the failing slot's voxel through the host's `voxel_slot`.
  - `DeviceCells::amounts` per brick through `voxel_slots`, in Task 5's shape, partials combined on the host by `tree_combine`.
  - `cuda::memory::cells_bytes(sizes: &PlanSizes, stored: usize, precision: Precision) -> u64` (granule-rounded, as `transport_bytes`), checked before allocation; `pub const CELLS_BYTES_PER_VOXEL_MAX: u64 = 30`.
- Budget per voxel in single (a guide): four stored states 16 B, the step 4 B; the voxel-to-slot map is the pyramid's, moved, not new.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/cells_cuda.rs` (set 10 beads and trees at 1000 and 400 um, the 20 s bolus, 60 s, split step 1 s):
  - `gpu_double_cells_equal_the_cpu_to_1e_10`: after every split step, blood and `states()` within 1e-10 relative (of each quantity's largest value) of the CPU's; `amounts()` within 1e-10.
  - `two_gpu_runs_of_the_cells_give_the_same_bits` (single and double).
  - `gpu_cells_follow_the_engine` (the design's per-voxel check on the device): Task 4's points on the device, double rtol 1e-6 within 1e-5, single rtol 1e-4 within 1e-3.
  - `a_failing_cell_model_on_the_gpu_names_its_voxel` (Review Focus 2).
  - `the_cells_program_is_cached_per_model` (two models, two modules, the same model once).
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cell models coupled on the GPU, one thread per voxel`.

### Task 9: The CUDA run with cells: memory, balance and drift

**Files:**
- Modify: `crates/voxel/src/run.rs`, `crates/voxel/src/run/steps.rs`, `crates/voxel/src/run/transport.rs` (`ensure_fields_fit` with the cells), `crates/voxel/tests/run_cuda.rs`, `crates/voxel/tests/cells_cuda.rs`, `crates/voxel/src/host.rs`, `docs/usage.md` (memory per voxel with cells)

**Interfaces:**
- Consumes: Task 7's loop, Task 8's `DeviceCells`.
- Produces: the run's early device check adds `cells_bytes`; the summary's cell timings from CUDA events.
- [ ] **Step 1: Write the failing tests:**
  - `a_cuda_run_with_cells_equals_the_cpu_run_to_1e_10_in_double` (run level, set 10 trees at 400 um, 60 s): every total within 1e-10 relative.
  - `a_cuda_run_with_cells_closes_its_balance`: double `<= 1e-12`; single `<= 1e-6` (the register makes it rounding of double sums; record the value).
  - `conserved_pools_drift_less_than_1e_6_per_hour_in_single`: a closed box at 400 um (no advection, diffusion 0), initial 0.5 mM, single, rtol 1e-4, split 5 s, 3600 s: per voxel `|(S u + R + H sum_{k != link} w_k y_k)(3600) - (...)(0)|` over its start `<= 1e-6`; the same run with the projection off (a `#[doc(hidden)]` test switch of `DeviceCells`) prints its drift for the PR (the spike measured 3e-4 per hour).
  - `no_concentration_goes_negative_on_the_gpu`: single, the bolus, every stop: blood, lumen and states `>= 0`.
  - `the_cells_take_at_most_30_bytes_per_voxel`: set 10 trees at 200 um single: the device peak of the run with cells minus without, over the voxels, `<= CELLS_BYTES_PER_VOXEL_MAX`; `cells_bytes` at or above the measured addition within 2 %.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement**; update `host.rs`'s CUDA phases if the measured host peak moves; `docs/usage.md`. **Step 4: Run on hu-gpu**; expect PASS. `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(voxel): the CUDA run with cells, its memory and its drift`; then PR 2 with the drift and memory numbers.

### Task 10: The observation contract: regions, MRI and CT

**Files:**
- Modify: `crates/contracts/src/voxel.rs`, `crates/contracts/src/lib.rs`, `crates/contracts/tests/contracts.rs`, `schemas/study.schema.json` (regenerated), `docs/contracts.md`

**Interfaces:**
- Produces (in `VoxelOptions`, all optional, `deny_unknown_fields`):
  - `regions: Vec<VoxelRegion>`, `pub struct VoxelRegion { pub id: String, pub min_um: [f64; 3], pub max_um: [f64; 3] }`: a voxel belongs to a region where its centre lies in `[min, max)`; `all`, the whole grid, is implicit.
  - `mri: Option<MriProtocol>`, `pub struct MriProtocol { pub level: u32 (default 0), pub field_t: Option<f64>, pub tr_s: f64 (0.1), pub te_s: f64 (0.005), pub flip_deg: f64 (80), pub m0: f64 (1), pub t1_s: f64 (0.55), pub t2s_s: f64 (0.045), pub agents: Vec<MriAgent> }`, `pub struct MriAgent { pub field: String, pub cell_species: Option<String>, pub r1: Shares, pub r2s: Shares }`, `pub struct Shares { pub blood: Option<f64>, pub lumen: Option<f64>, pub cells: Option<f64> }` (1/(mM s)). Defaults: `r1.cells` 14.6 (the model's `r1_ged`), `r1.blood` from `ZIEMIAN_2021_BLOOD_R1` at `field_t`, `r1.lumen` the blood's; every `r2s` 0 (the model fixes T2*).
  - `ct: Option<CtProtocol>`, `pub struct CtProtocol { pub hu0: f64, pub agents: Vec<CtAgent> }`, `pub struct CtAgent { pub field: String, pub cell_species: Option<String>, pub k: [f64; 3] }` (HU per mM in blood, lumen, cells; all required).
  - `pub const ZIEMIAN_2021_BLOOD_R1: [(f64, f64); N]`: gadoxetate's r1 in rat blood at 37 C per field strength (T, 1/(mM s)), transcribed from Ziemian et al. 2021 (NMR Biomed 34:e4401, doi:10.1002/nbm.4401), the table cited in the comment; `MriProtocol::blood_r1(&self) -> Option<f64>` (`None` where `field_t` is absent or no strength of the table).
- Refusals (each naming the key; checks needing the grid in `check_voxels`): more than `REGIONS_LIMIT` (1000) regions, whose boxes are constants of the observation's CUDA program; a region id empty, `all`, holding `/` or `.`, or given twice; a box with `min >= max` on an axis or holding no voxel centre of the grid; an agent's field not a field of the study, or the field of a second agent of the same protocol; `cell_species` given without `cells`, absent with `cells` for the coupled field, or not a species state in `cells.volumes.cells` (checked when the model loads); `field_t` absent while `r1.blood` is absent, or not one of the table's strengths (the message lists them); `level` above the coarsest level of the grid (`multiscale::level_dims`); `tr_s`, `te_s`, `t1_s`, `t2s_s`, `m0` not finite and > 0, `flip_deg` not in (0, 180); a study field named `mri`, `ct` or starting with `cells.` (Review Focus 5).
- [ ] **Step 1: Transcribe** the table from the paper into `ZIEMIAN_2021_BLOOD_R1` (every field strength it reports for blood). If the paper gives no blood r1 at some strength, leave it out; if it gives none, stop and report.
- [ ] **Step 2: Write the failing tests**, one per refusal, and `the_mri_defaults_are_the_gadoxetate_models` (a protocol with `field_t` from the table: 14.6 for cells, the table's value for blood and lumen, 0.1, 0.005, 80, 0.55, 0.045, r2* 0).
- [ ] **Step 3: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts`; expect FAIL. **Step 4: Implement**; regenerate the schemas; `docs/contracts.md` (the `voxel` table's new keys, the Ziemian citation). **Step 5: Run**; expect PASS.
- [ ] **Step 6: Commit** `feat(contracts): regions, MRI and CT protocols of a voxel study`.

### Task 11: Observation on the CPU: the lumen map, the signals, region curves and volumes

**Files:**
- Create: `crates/voxel/src/observe/{mod,signal,lumen,regions,cpu}.rs`, `crates/voxel/tests/observe.rs`
- Modify: `crates/voxel/src/lib.rs`, `crates/voxel/src/run.rs`, `crates/voxel/src/run/{steps,output}.rs`, `crates/voxel/src/store/mod.rs`, `crates/contracts/src/{result3,voxel_summary}.rs`, `crates/contracts/tests/contracts.rs`, `schemas/*` (regenerated), `docs/contracts.md`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `grid_sum::<Neumaier>` (Task 5), `Cells::states` and `CellAmounts` (Task 6), `VesselGraph::nodes[].voxel`, the transport's states, Task 10's options.
- Produces:
  - `observe::signal`: `pub struct MriConstants { m0, sin_a, cos_a, tr, te, r1_0, r2s_0 }` (sin and cos of the flip once on the host), `pub fn spgr(c: &MriConstants, r1: f64, r2s: f64) -> f64` (`m0 sin_a (1 - E1) / (1 - cos_a E1) exp(-te r2s)`, `E1 = exp(-tr r1)`), `pub fn rate(base: f64, terms: &[(f64, f64, f64)]) -> f64` (`base + sum r v C`, terms in agent then blood, lumen, cells order), `pub fn hounsfield(hu0: f64, terms: &[(f64, f64, f64)]) -> f64`. All in double.
  - Shares of a voxel: blood `porosity t`, cells `(1 - porosity) t`, lumen `1 - t` in the trees mode and 0 with beads (the lumen is not transported there); a bead voxel's signal and HU are NaN.
  - `observe::lumen::LumenMap::new(graph: &VesselGraph, grid: &Grid, tissue: &[f32], storage: &[f64]) -> LumenMap`: per voxel holding pieces, its pieces (CSR); every voxel with lumen share > 0 gets a group: its own pieces, else those of the nearest voxel holding pieces reached through lumen voxels (a multi-source breadth-first search over 26 neighbours from the voxels holding pieces in ascending order, ties to the lower source); lumen voxels no search reaches count with concentration 0 and in `unreached()`. `concentration(group, nodes: &[f64]) -> f64` is the storage-weighted mean of the group's nodes. Sorted lumen voxels (u32), a group per lumen voxel, the groups' CSR over nodes: what Task 12 uploads.
  - `observe::regions::Regions::new(grid: &Grid, regions: &[VoxelRegion]) -> Regions` (`all` first, then the study's, each as a voxel index box from the centres).
  - `Observation::new(problem: &PerfusionProblem, options: &VoxelOptions, fields: &[FieldSpec], model: Option<&CellModel>) -> Result<Observation, VoxelError>`; `Observation::at<'a>(&'a self, transports: &[&'a Transport], cells: Option<&'a Cells>) -> Result<Snapshot<'a>, VoxelError>`, the observation of the states now, on the CPU or on a CUDA device: `Snapshot::curves(&self) -> Result<Vec<f64>, VoxelError>` (the region curves at a stop, in the order of `Observation::names()`), `Snapshot::signals(&self) -> Result<Signals, VoxelError>` (the MRI and the CT per voxel in double, for the tests) and `Snapshot::images(&self, levels: FieldLevels, each: &mut dyn FnMut(Image) -> Result<(), VoxelError>) -> Result<(), VoxelError>` (at an output time, each image's levels handed on once made, one image at a time).
  - Totals per region `r` (`all` first) and field `id`: `region.<r>.<id>.amount.blood|lumen|cells`, `region.<r>.<id>.mean.blood|lumen|cells` (amount over the compartment's volume, NaN where 0), and with the protocols `region.<r>.mri` and `region.<r>.ct` (the mean over the region's voxels of finite signal). Lumen amounts per voxel count only its own pieces; nodes outside the box count in `all` alone, summed over their indices ascending.
  - Store images: `fields/cells.<state>` per stored species state (mM in its compartment, coarse levels weighted by its compartment volume `vc` or plain for a fixed one), `fields/mri` and `fields/ct` (plain mean). `pub enum ImageWeight { Blood, Cells, Plain }`. `Result3Meta.mri_level: Option<u32>` (`fields/mri`'s level `m` is the MRI volume). `OutputJob::Image { name, time, levels }`.
  - `VoxelSummary.observation: Option<VoxelObservationSummary>`, `{ regions: Vec<String>, mri_level: Option<u32>, lumen_voxels: u64, lumen_unreached: u64, timings: { curves: f64, volumes: f64 } }`; `VoxelPhases.observation`.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/observe.rs`:
  - `a_uniform_field_gives_the_closed_form_signal`: blood, lumen and cells at fixed concentrations everywhere (trees at 1000 um, set with `set_state` and a cell state): every tissue voxel's `mri` equals `spgr` of the hand-computed rates to 1e-15 relative; with every concentration 0 the signal is `m0 sin a (1 - E1) / (1 - cos a E1) exp(-te / t2s)` of the protocol.
  - `an_mri_voxel_is_the_mean_of_its_fine_voxels`: a random state, `level` 2: level 2 of the written `mri` equals, per block of 4^3 voxels, the mean of level 0's finite values computed by the test, to 1e-6 (float storage).
  - `ct_is_linear_in_the_concentrations`: `HU(a x + b y) - hu0 == a (HU(x) - hu0) + b (HU(y) - hu0)` per voxel to 1e-12 relative.
  - `the_regions_sum_to_the_domain`: regions tiling the box in 2 x 2 x 1: their amounts sum to `all`'s within 1e-12 relative; `all`'s blood amount equals the transport's within 1e-12.
  - `a_wide_vessel_lends_its_pieces_to_its_wall_voxels`: `common::transport::tube` of radius 3 voxels at 100 um: every lumen voxel of the tube is reached, its lumen concentration that of the piece of its cross-section's centre voxel; `unreached == 0`.
  - `bead_voxels_have_no_signal` (Review Focus 3); `a_fully_lumen_voxel_shows_its_lumen`.
  - `observation_is_bitwise_alike_on_one_and_four_threads` (nextest entry).
  - contracts: `result3_meta_takes_the_mri_level`; the summary schema with `observation`.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement**; the run takes the curves at every stop and the volumes at every output time; `docs/contracts.md` (`result/3`'s images and totals, `voxel-summary/1`'s `observation`). **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): MRI, CT and region curves on the CPU, their volumes in the store`.

### Task 12: Observation on CUDA

**Files:**
- Create: `crates/voxel/kernels/observe.cu`, `crates/voxel/src/observe/gpu.rs`, `crates/voxel/tests/observe_cuda.rs`
- Modify: `crates/voxel/kernels/pyramid.cu`, `crates/voxel/src/transport/pyramid.rs`, `crates/voxel/src/cells/gpu.rs` (the cell images), `crates/voxel/src/observe/mod.rs`, `crates/voxel/src/run/steps.rs`, `crates/voxel/src/cuda/memory.rs`

**Interfaces:**
- Consumes: Task 8's `DeviceBlood` and `voxel_slots`, Task 11's `LumenMap` arrays, `Regions`, the formulas of `observe::signal`.
- Produces:
  - `observe.cu`: one warp per brick of Task 5's shape; per voxel its slot, shares, concentrations (blood from the slot, cells from the cell states, lumen by binary search of the voxel in the sorted lumen voxels, then its group's weighted mean), the rates, signal and HU in double; per brick and region the partial sums (amounts, volumes, signal sums and counts) to a buffer the host combines by `tree_combine` per region and quantity; at an output time it also writes level 0 of `mri` and `ct` (`float`) into the pyramid's level 0.
  - `Pyramid::image(&self, weight: ImageWeight, porosity: f64, first: usize, write: impl FnOnce(u64) -> Result<(), VoxelError>) -> Result<PendingLevels, VoxelError>`: the levels from a level 0 that `write` queues on the device at the address it is given, weighted by `porosity` (blood) or `1 - porosity` (cells) of the tissue fractions, the coarse levels weighted per `ImageWeight` from the slots' words, the bits of `multiscale::levels_from`; the run's one pyramid (with the flows) serves the field, the cell states and the observation's images one after the other, each waiting for the copies before as today.
  - `cuda::memory::observe_bytes(observe: &ObserveSizes) -> u64` (`ObserveSizes { dims, lumen_voxels, groups, pieces, outside, fields, regions, quantities, beads }`, from `Observation::device_sizes`) in the early check, where the build of the flows counts it too: the observation holds its arrays through the perfusion and the build.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/observe_cuda.rs` (set 10 trees and beads at 1000 and 400 um, no cells unless named):
  - `gpu_region_amounts_equal_the_cpu_bit_for_bit_in_double` (no libm in the amounts) and `gpu_mri_within_1e_13_of_the_cpu_in_double` (its `exp`, `pow`).
  - `gpu_ct_equals_the_cpu_bit_for_bit_in_double`.
  - `the_device_images_equal_the_host_images_bit_for_bit` (`mri`, `ct`, a cell state, from the same level 0).
  - `two_gpu_observations_give_the_same_bits` (single).
  - `observation_with_cells_follows_the_cpu_to_1e_10` (set 10 trees at 400 um, 60 s, double).
  - `cells_and_observation_take_at_most_30_bytes_per_voxel` (as Task 9's, now with MRI, CT and four regions).
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS; `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(voxel): MRI, CT and region curves on the GPU`; then PR 3.

### Task 13: The shipped cell studies and the methods pages

**Files:**
- Create: `testdata/studies/voxels/vessels_10_ged_beads_cells.study.json`, `testdata/studies/voxels/vessels_10_ged_trees_cells.study.json`
- Modify: `crates/voxel/tests/common/studies.rs` (a study name beside the mode), `crates/voxel/tests/cells_run.rs`, `docs/methods/voxel/{cells,observation,store,index,transport}.md`, `docs/methods/voxel/strang.svg` (only if the figure disagrees with the loop), `docs/usage.md`, `docs/examples.md` (the voxel run with cells)

The studies: the transport-only studies' fields, perfusion and time (`dt` 0.25, end 300, outputs 0, 5, 15, 30, 60, 120, 300), plus the FEM study's `cells` with `split_step` 5, `rtol` 1e-4, `atol` 1e-9, no `outputs`; `voxel.precision` single; `voxel.mri` with `field_t` from the table (3 T if listed, else the strength nearest 3 T), `level` 2 and one agent `ged` with `cell_species: "ged"`; two regions (a periportal and a pericentral box around one A and one V bead or root of set 10, the coordinates read from `T.arrow`).
- [ ] **Step 1: Write the failing test** `the_shipped_cell_studies_run_on_the_cpu_at_1000_um` (each, 30 s: balance `<= 1e-12`, the regions' MRI curves finite and rising after the inflow reaches them).
- [ ] **Step 2: Run**; expect FAIL (no files). **Step 3: Write** the studies and the pages: `cells.md` (status, the coupling of Task 6 with its formula, the projection decided: clamp then scale each disjoint law, the blood taking the remainder; the measured drift and the Strang order of Task 7), `observation.md` (implemented, shares, the lumen map and its search, `level`, defaults with the Ziemian citation, region curves and their reduction), `store.md` (the new images, `mri_level`, totals), `index.md` (status table, files and tests), `transport.md` (the run's loop with cells). Every anchor others link to resolves (`rg -n "cells.md#|observation.md#|store.md#" docs`).
- [ ] **Step 4: Run** the test and `scripts/check.sh`; expect PASS.
- [ ] **Step 5: Commit** `docs(methods): the cell models, MRI and CT on the voxel grid`.

### Task 14: The gates on hu-gpu

**Files:**
- Modify: `docs/usage.md` (measured times and memory), `docs/methods/voxel/cells.md` (the performance paragraph)

- [ ] **Step 1: Run** the release CLI (`slidesim run --device cuda`, `nice -n 10 taskset -c 0-31`, one free 4090, single, 300 s) on copies of the shipped studies at 100 um: set 10 beads and set 10 trees with cells, MRI and regions, and set 10 beads transport-only, in one session on the same card. Record from each `summary.json` the phases (setup, perfusion, transport, cells, observation, output, total), the device peak per voxel and the least free memory.
- [ ] **Step 2: Check the gates:** both cell runs complete with at least 10 % of the card free; beads with cells total minus beads transport-only total `<= 38 s`; the device peak with cells minus without `<= 30` bytes per voxel; residual `<= 1e-6` (single); no negative value (`min` of every written field `>= 0`). A miss: profile with nsys (`cells`, `observe`, the pyramid and the writer), fix within this task if the cause is local, else report the numbers for a ruling.
- [ ] **Step 3: Write** the figures into the two pages; `scripts/check.sh`; on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts`.
- [ ] **Step 4: Commit** `docs(voxel): measured times of the cells and the MRI on one RTX 4090`; PR 4 with the per-phase table, the hu-gpu test output and the profiles; review (superpowers:requesting-code-review), fix, merge when green and reviewed.
