# Voxel speed: an implicit transport sweep and a device-side pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The voxel transport becomes first-order upwind backward Euler solved by one sweep in pressure order (explicit diffusion, a step chosen by accuracy), on the CPU and bit for bit on CUDA, with the plan built on the device and the output overlapped, so set 10 beads at 100 um runs 300 s in at most 78 s end to end.

**Architecture:** Every flow is `g (p_a - p_b)` of one pressure field, so the upwind graph is acyclic: cells are ordered by their depth in it (`SweepOrder`), and one pass over the wavefronts solves the lower triangular system exactly. The CPU sweep (f64) is the reference; the CUDA sweep runs the same per-cell formula one wavefront per launch in a CUDA graph. The explicit multirate scheme is removed once the sweep runs on both devices; its results survive as frozen extracts for the agreement tests. Then the plan moves onto the device and the output off the critical path.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` 0.19 (driver, NVRTC, dynamic loading, pinned host memory), CUDA C kernels compiled by NVRTC, rayon, zarrs, serde/schemars contracts.

**Spec:** `docs/superpowers/specs/2026-12-05-voxel-speed-design.md` (amends `docs/superpowers/specs/2026-12-04-voxel-core-design.md`, transport decision B). Read both, and the measurements the design cites, before any task.

## PR boundaries

- **PR A (Tasks 1-2): measurement and frozen data.** The sweep order with the measured depth D of the three cases, and the frozen explicit extracts, committed while the explicit scheme still runs. Lands the spec and this plan.
- **PR B (Tasks 3-7, 4c, and 5b where triggered): the sweep replaces the multirate scheme.** CPU sweep, accuracy gates and the default step, CUDA sweep, the run and the contract switched, the explicit path deleted, docs. Main never carries two schemes.
- **PR C (Tasks 8-11): the device pipeline and the performance gates.** Device-built plan, overlapped output, the perfusion's device imbalance and well CSR, the hu-gpu runs.

Each PR branches from main after the previous one merges (or stacks on it while it is in review), is green in CI (CPU) and carries the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel` on hu-gpu in its description.

The suggested order put the contract change (step key, `cfl` and `levels_max` removed) second. The explicit plan, `plan_field`, the memory bound and the summary read `cfl` and `levels_max` until the sweep runs on CUDA, so the contract change moves into Task 6, where the run switches and the explicit code goes; its default step is then the one Task 4 measured, set once.

## Global Constraints

- `crates/voxel` depends on no `petsc`, `ceed`, `pde`, `cells` or `parallel`; it may depend on `contracts`, `vessels` (`default-features = false`, R3), rayon, `cudarc`, zarrs, serde, serde_json, thiserror. No new dependency without a ruling.
- `cudarc` features `driver`, `nvrtc`, `dynamic-loading`, `cuda-12000`; no CUDA toolkit at build time; the crate builds and its CPU tests run without NVIDIA.
- Kernels are plain CUDA C in `crates/voxel/kernels/*.cu`, embedded with `include_str!`, compiled by NVRTC with `-DREAL=float` or `-DREAL=double` and `--fmad=false`, PTX cached as today (`CudaDevice::module`). No cuBLAS, CUB or Thrust.
- A test that needs CUDA starts with `let Some(dev) = voxel::testing::cuda_or_skip() else { return };`; hu-gpu runs with `SLIDESIM_REQUIRE_CUDA=1`.
- CPU reference always f64. GPU `Precision::Single` (default) or `Precision::Double`. Amounts, balances and every cell's sums in f64; in single the rounding remainder is carried in the per-cell register (R26).
- Determinism: no float atomics (integer atomics only for tickets, ready flags and histograms); reductions in a fixed order; two runs give the same bits; GPU double equals the CPU bit for bit.
- Units: um, s, Pa, mM; flows um^3/s; amounts mM um^3.
- Rulings of plan 1 (`.superpowers/sdd/2026-12-04-voxel-core-1-engine/progress.md`): R19, R26, R27, R29 hold; R20-R25, R28 and R32 are retired by the design; the others hold where they do not concern levels.
- No backwards compatibility: `voxel.cfl` and `voxel.levels_max` are removed, not aliased; `voxel-summary/1` is changed in place (unreleased); no explicit scheme after Task 6.
- No flow is dropped from the upwind graph to shorten D. Where a measurement says a target is out of reach, stop and report it for a ruling.
- The FEM path is untouched; a FEM comparison is not part of this plan (its own plan, sets 10 and 100).
- Values from the design, verbatim: mass balance 1e-12 relative in double, 1e-6 in single; single within 1e-5 of double; property steps 1, 10, 100 times the old explicit limit; diffusion bound `dt <= 0.45 S_c / sum_f D_f` (about 1.25 s at 100 um, 0.05 s at 20 um); candidate steps 0.1, 0.25, 0.5 and 1 s; time error within 3 % of the dt/16 implicit run; agreement within 3 % (amounts), 2 s (front arrival, time to half the plateau), 5 % (bolus peak) (Amendment 1, which also fixes the default step at 0.25 s); order 1.0 +- 0.15; at most 100 B per voxel in single, set 1000 trees at 100 um with at least 10 % of the 24 GB free; a well CSR entry 8 B per link; set 10 beads 100 um at most 78 s end to end with the transport phases at most 40 s; set 10 trees 200 um under 20 s; sets 100 and 1000 trees at 100 um complete in minutes (expected under 4 min); the sweep kernel at least 50 % of the card's memory bandwidth.
- Repo rules: `scripts/check.sh --fast` per task, `scripts/check.sh` before each PR (fmt, `comment_width.py`, clippy `-D warnings`, nextest, doctests, rustdoc `-D warnings`). A test on more than one thread gets an entry in `.config/nextest.toml` (default and ci lists; `scripts/tests/nextest_config.py` checks). Long descriptive snake_case test names. Doc comments on every public item, the repo's prose style. No em dash anywhere. No agent attribution. Conventional commits. Never touch CHANGELOG.md or generated files by hand (schemas come from `cargo run -p contracts --example write-schemas`).
- Heavy runs on hu-gpu: `ssh hu-gpu`, `source ~/.cargo/env`, a checkout of the branch under `~/slidesim-work/speed`, `nice -n 10 taskset -c 0-31`, one GPU that `nvidia-smi` shows free (`CUDA_VISIBLE_DEVICES`). Set 1000's study: `~/slidesim-work/runs/t15/trees1000_100_300.study.json`; set 100's is made beside it from the same template.
- Worktree `/datam2/worktrees/slidesim-voxel-speed` on branch `feat/voxel-speed`, from main after PR #40 merges.

## Review Focus

1. **A flow whose sign disagrees with its pressures** (a planted face flux, or a negative conductance on the device): refused with `VoxelError::Cycle` naming both cells and their pressures, never a wrong order (Task 1; device side Task 8).
2. **Backflow at a boundary or a well:** blood entering at a V root or V bead carries 0 (the contract takes no inflow at a V tag, `check_voxels`); blood leaving into a P bead carries the cell's value and counts as P outflow; an arterial ball voxel above its node's pressure feeds the node (Task 3).
3. **A step above the diffusion bound:** refused before any step, naming the field, the step, the bound and the worst voxel; in a study of several fields each field is checked with its own diffusion coefficient (Task 3 for the plan, Task 6 for the run).
4. **Output and curve times the step does not divide** (`time.dt` 0.4 s with `curve_dt` 1 and outputs at 1 and 3 s; a step above `curve_dt`): the transport stops exactly at each, no step is longer than `time.dt`, the balance closes (Task 6).
5. **Zero-flow faces and isolated cells** (a field without advection, a tissue voxel with no open face): depth 0, the sweep reduces to forward Euler diffusion and a cell without faces keeps its value (Tasks 1 and 3).

---

### Task 1: Sweep order and the measured depth D

**Files:**
- Create: `crates/voxel/src/transport/order.rs`, `crates/voxel/examples/sweep_depth.rs`, `crates/voxel/tests/order.rs`
- Modify: `crates/voxel/src/transport/mod.rs` (`pub mod order; pub use order::SweepOrder;`), `crates/voxel/src/error.rs`
- Add: `docs/superpowers/specs/2026-12-05-voxel-speed-design.md`, `docs/superpowers/plans/2026-12-05-voxel-speed.md`

**Interfaces:**
- Consumes: `TransportPlan` (its `faces`, `boundary_faces`, `wells` via `well_links_of`), `PerfusionSolution::{tissue_pa, node_pa}`.
- Produces:
  - `voxel::transport::SweepOrder` with `SweepOrder::new(plan: &TransportPlan, flow: &PerfusionSolution) -> Result<SweepOrder, VoxelError>`, `depth(&self) -> usize` (the number of wavefronts D), `wavefront(&self, d: usize) -> &[u32]` (its cells, ascending), `depth_of(&self, c: usize) -> u32`, `largest_wavefront(&self) -> usize`.
  - `VoxelError::Cycle { up: String, down: String, up_pa: f64, down_pa: f64 }`, message `"the flow from {up} ({up_pa} Pa) to {down} ({down_pa} Pa) runs against their pressures: the upwind graph would have a cycle"`; a cell is named `voxel [i, j, k]` or `node n`.

The order (host, the reference the device build of Task 8 must equal):
```text
p_c = tissue_pa[voxel of c] for a tissue cell, node_pa[n] for a node
visit the cells by (p_c descending, c ascending)
for c in that order:
    depth_c = 0
    for each upwind cell u of c (a face, edge or well link with flow > 0 into c):
        if not (p_u > p_c): Err(Cycle { u, c })
        depth_c = max(depth_c, depth_u + 1)
D = 1 + max depth_c; wavefront d = the cells of depth d, ascending
```
Boundary faces (beads, roots) are no cells and add no edge.

- [ ] **Step 1: Commit the spec and this plan** under the paths above (`docs: the voxel speed design and plan`).
- [ ] **Step 2: Write the failing tests** in `crates/voxel/tests/order.rs`:
  - `every_upwind_cell_lies_in_an_earlier_wavefront`: set 10 trees and beads at 1000 um (`common::transport::set_10_flow`); for every face and well link with flow > 0, `depth_of(up) < depth_of(down)`; the wavefronts together hold every cell once, each ascending.
  - `a_flow_against_its_pressures_is_refused_naming_both_cells`: set 10 trees at 1000 um with one open tissue face's `face_flux` negated; `TransportPlan::new` then `SweepOrder::new` is `Err(VoxelError::Cycle { .. })` whose message contains both `voxel [` names.
  - `a_field_without_advection_is_one_wavefront`: `field.advection = false`, `depth() == 1`.
  - `the_nodes_of_a_tube_follow_the_flow`: `common::transport::tube`, the node depths strictly increase from inlet to outlet and `depth() >= 40`.
- [ ] **Step 3: Run** `cargo nextest run -p voxel --test order`; expect compile errors.
- [ ] **Step 4: Implement** `SweepOrder::new` (the sort with `par_sort_unstable_by` on the total order above, the depth pass sequential) and `VoxelError::Cycle`.
- [ ] **Step 5: Run**; expect PASS.
- [ ] **Step 6: Write the example** `sweep_depth`: `--study PATH --voxel-um UM --device cpu|cuda`; assembles the problem, solves the perfusion on the device, builds the plan and the order, prints `cells, D, largest wavefront, median wavefront, order built in T s (sort S s, depth P s)`.
- [ ] **Step 7: Measure on hu-gpu** set 10 beads at 100 um, set 10 trees at 200 um, set 1000 trees at 100 um (`--device cuda`, release). Record D and the wavefront sizes in the PR description. If D for set 10 beads at 100 um exceeds 25 000 (at 1 us per wavefront and 1200 steps of 0.25 s the synchronizations alone take 30 of the 40 s), stop and report for a ruling.
- [ ] **Step 8: Commit** `feat(voxel): the sweep order of the upwind graph and its measured depth`.

### Task 2: Frozen explicit reference extracts

**Files:**
- Create: `crates/voxel/tests/common/reference.rs`, `crates/voxel/tests/reference.rs`, `testdata/voxels/explicit/set10_{trees,beads}_{1000,400}um_{bolus,infusion}.json` (8 files)
- Modify: `crates/voxel/tests/common/mod.rs`

**Interfaces:**
- Consumes: the explicit `Transport` and `common::transport::{set_10_flow_at, plan_at_base_step}`.
- Produces (test support, used by Tasks 4 and 4b):
  - `Regions::columns(grid: &Grid, lumen: bool) -> Regions`: 4 x 4 columns of the box in x and y over all z, a voxel by its centre (`c00` .. `c33`), and `lumen` (the nodes) in the trees mode. The code has no named regions yet (plan 3 brings the study's); these are fixed here and written into each extract.
  - `region_amounts(regions: &Regions, plan: &TransportPlan, state: &[f64]) -> Vec<f64>`: `sum S_c u_c` per region, f64, in cell order.
  - `Case { mode: &'static str, voxel_um: f64, bolus: bool }`, `Case::ALL: [Case; 8]`; `Case::options(&self) -> VoxelOptions`: the bolus is `voxel.inflow` on the A and P tags (beads `A_terminal`, `P_terminal`; trees `A_root`, `P_root`) with points `[[0, 0.5], [20, 0.5], [21, 0]]`; the infusion is the shipped study as it is (initial 0, Dirichlet 0.5). End 300 s, curve times every 1 s.
  - `Extract { scheme: String, commit: String, case: String, device: String, times: Vec<f64>, regions: Vec<String>, amounts: Vec<Vec<f64>> }` (`amounts[region][time]`, 10 significant digits), `Extract::load(path) -> Extract`, `Extract::write(&self, path)`, `Extract::path(case: &Case) -> PathBuf`.
- [ ] **Step 1: Write the format test** `the_frozen_extracts_cover_300_s_at_every_second` in `tests/reference.rs`: each of the 8 files loads, `times == 0, 1, .., 300`, 16 regions (17 in the trees mode), every amount finite and `>= 0`, every infusion region's amount at 300 s above 0.
- [ ] **Step 2: Write the generator** `write_the_frozen_explicit_reference_extracts`, `#[ignore = "writes testdata: run on hu-gpu with SLIDESIM_WRITE_REFERENCE=1"]`: per case the explicit transport at its base step (CPU at 1000 um; CUDA in double at 400 um, which matches the CPU to 1e-10), advanced to each second, `region_amounts` recorded, written with `scheme = "explicit multirate MUSCL, Heun"` and the commit.
- [ ] **Step 3: Run the generator on hu-gpu**, copy the 8 files into `testdata/voxels/explicit/` (expect about 0.5 MB together), run the format test; expect PASS.
- [ ] **Step 4: Commit** `test(voxel): frozen extracts of the explicit transport for the agreement gates`; then `scripts/check.sh`, the hu-gpu test run, PR A with D and the extracts' provenance, review, merge.

### Task 3: The implicit sweep on the CPU

**Files:**
- Create: `crates/voxel/src/transport/sweep.rs`, `crates/voxel/tests/sweep.rs`, `crates/voxel/tests/common/sweep.rs`
- Modify: `crates/voxel/src/transport/plan.rs`, `crates/voxel/src/transport/mod.rs`, `crates/voxel/src/transport/wells.rs`, `crates/voxel/src/error.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `SweepOrder` (Task 1).
- Produces:
  - `TransportPlan::new` builds the plan's `SweepOrder` at its end (`TransportPlan::order(&self) -> &SweepOrder`).
  - `TransportPlan::with_step(self, dt: f64) -> Result<TransportPlan, VoxelError>`: the sweep with the step `dt`; `TransportPlan::with_dt` stays the multirate one until Task 6 deletes it. `Transport::new` runs whichever the plan was given (a `pub(crate)` scheme of the plan).
  - `TransportPlan::bound_dt(&self) -> f64`: `DIFFUSION_SAFETY * min_c S_c / sum_f D_f` over the cells, bead links included, infinite where nothing diffuses; `pub const DIFFUSION_SAFETY: f64 = 0.45`.
  - `TransportPlan::courant(&self, dt: f64) -> f64`: `dt * max_c sum_in Q / S_c`.
  - `VoxelError::Step { field: String, dt: f64, bound: f64, voxel: [usize; 3] }`, message `"the transport step {dt} s of field '{field}' is above its diffusion bound {bound} s (0.45 S / sum D at voxel {voxel:?})"`.
  - `transport::wells::row_tree_sum(rows: &[f64]) -> f64`, the venous node's sum shape the GPU repeats.
  - `common::sweep::explicit_limit(plan: &TransportPlan) -> f64` (`0.45 / plan.courant(1.0)`) and `common::sweep::cpu(plan: TransportPlan) -> Transport`.

The step of a cell `c` (the CPU in double; Task 5 repeats it with `REAL` products):
```text
row order: tissue faces -z, -y, -x, +x, +y, +z, edges ascending, well links (a voxel's in
the order of the wells, a node's over its wells and each well's ball rows), boundary faces
q_in = sum over in-flows of q_f                                   (f64, row order)
adv  = sum over in-flows of (q_f * v_f)                           (product in REAL, sum f64)
       v_f = u_up^{n+1}; at a boundary face the tag's inflow at t^{n+1}
dif  = sum over diffusive faces of (D_f * (w_f - u_c^n))          (product in REAL, sum f64)
       w_f = u_nb^n; at an arterial or portal bead link the tag's inflow at t^n
num  = S_c * u_c^n + R_c + dt * (adv + dif)
den  = S_c + dt * q_in
u_c^{n+1} = num <= 0 ? 0 : round_REAL(num / den)
R_c  = num - den * u_c^{n+1}          (single only; 0 in double)
continuity += dt * d_c * u_c^{n+1}    (d_c = TransportPlan::continuity, R19 at u^{n+1})
a boundary face: inflow += dt q c_in(t^{n+1}), or outflow += dt |q| u_c^{n+1}; a bead
link's diffusive amount dt D (c_in(t^n) - u_c^n) to inflow if positive, else to outflow (R27)
```
A venous node's well terms: each ball row summed left to right, the row sums combined by `row_tree_sum`:
```text
while len > 1: pair (0+1), (2+3), ...; an odd last carried up unchanged
```
The cells of a wavefront run in blocks on the pool's threads, reading `u^n` and the earlier wavefronts' `u^{n+1}`; no cell is written by two threads. `Transport::advance` keeps `base_steps` (a rest of one to two steps in two halves).

- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/sweep.rs` (set 10 at 1000 um unless named; `k` in 1, 10, 100 with `dt = k * explicit_limit(&plan)`, each asserted `<= plan.bound_dt()`):
  - `the_sweep_solves_the_backward_euler_upwind_system`: one step from a random state in [0, 1]; for every cell `|S (u' - u) - dt sum_in Q (u_up' - u') - dt sum D (u_nb - u)| <= 1e-12 S` (inflow terms with the tag's value).
  - `a_constant_field_stays_constant_at_any_step`: initial and inflow 0.5, 20 steps, trees and beads, `max |u - 0.5| <= 0.5e-12`.
  - `values_stay_within_the_initial_and_inflow_range_at_any_step`: random initial in [0, 1] (`set_state`), inflow 0.3, every value in [0, 1] after every step, none negative.
  - `mass_balance_closes_to_1e_12_at_any_step`: the bolus of Task 2, trees and beads, `|common::transport::balance| <= 1e-12` after 50 steps.
  - `the_front_through_a_tube_arrives_at_volume_over_flow_within_one_step`: `tube`, an inflow step 0 to 1, `dt = V / Q / 20`, the outlet's crossing of 0.5 within `dt` of `V / Q`.
  - `without_advection_the_sweep_is_forward_euler_diffusion`: `advection = false`, one wavefront, one step equals `u + dt / S sum D (u_nb - u)` computed by the test to 1e-15 relative; with `diffusion = 0` every value is kept bit for bit (Review Focus 5).
  - `a_voxel_without_open_faces_keeps_its_value`: a box whose centre voxel's six faces are closed, its value unchanged after 10 steps.
  - `boundaries_take_their_value_by_the_sign_of_their_flow` (Review Focus 2): `common::box_with_bead_faces([12, 4, 4], 100.0, 0.0, 1.0)` (the venous face above the other), the low face retagged 2 (portal), initial 0.5: the blood entering at the venous face carries 0 (its tag's inflow total stays 0) and the cells beside it fall towards 0; the portal face's amount is all outflow of `P_terminal`, its inflow 0; balance 1e-12.
  - `an_arterial_ball_voxel_above_its_node_feeds_the_node` (Review Focus 2): set 10 trees, a well link with `q < 0` at an A or P well (assert one exists: R17's draining P terminal), all cells 0 but that voxel 1: after one step the node's value equals `dt |q| u_voxel' / (S_node + dt q_in)` to 1e-15 relative.
  - `a_step_above_the_diffusion_bound_is_refused_naming_the_bound` (Review Focus 3): beads, `with_step(1.01 * bound_dt)` is `Err(VoxelError::Step { .. })` whose message holds the bound and the voxel; `with_step(bound_dt)` is `Ok`.
  - `a_thin_tissue_voxel_between_full_ones_bounds_the_step`: a 3 x 3 x 3 box at 100 um, no flow, `d = 300`, the centre's tissue 1e-6 and the rest 1: `bound_dt` equals `0.45 * 100^2 * (1 + 1e-6) / (12 * 300)` to 1e-9 relative (the docs' 1.25 s).
  - `the_sweep_is_bitwise_alike_on_one_and_four_threads` (nextest entry).
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test sweep`; expect compile errors.
- [ ] **Step 3: Implement** `with_step`, `bound_dt`, `courant`, `row_tree_sum`, `VoxelError::Step` and the sweep in `transport/sweep.rs` as above.
- [ ] **Step 4: Run**; expect PASS; `cargo nextest run -p voxel` still passes (the multirate tests untouched).
- [ ] **Step 5: Commit** `feat(voxel): the implicit upwind sweep on the CPU`.

### Task 4: Accuracy gates and the default step

**Files:**
- Create: `crates/voxel/tests/accuracy.rs`
- Modify: `crates/voxel/tests/common/reference.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: Task 2's `Case`, `Regions`, `region_amounts`, `Extract`; Task 3's `with_step`.
- Produces: `run_case(case: &Case, dt: f64, end: f64) -> Extract` (the sweep on the CPU at `dt`, region amounts every second); `Gates { time: f64, amounts: f64, arrival_s: f64, peak: f64 }` and `compare(run: &Extract, reference: &Extract, outputs: &[f64]) -> Gates`; the default step `DEFAULT_DT`, a constant of `tests/common/reference.rs` (Tasks 4 and 5 read it) until Task 6 makes it the contract's default and the tests read `VoxelOptions::default().dt`.

The measures (the design gives the tolerances, not the normalisation; this plan fixes it): a region's peak `P_r = max_t a_ref_r(t)`; regions with `P_r < 1e-3 max_r P_r` are skipped. Amount errors are `max_r max_t |a_r(t) - a_ref_r(t)| / P_r` over the output times 0, 5, 15, 30, 60, 120, 300. Front arrival (infusion) is the first time a region reaches half its amount at 300 s, linear between seconds, compared in s. Bolus peak is `|max_t a_r - max_t a_ref_r| / P_r`.

- [ ] **Step 1: Write the tests:**
  - `the_front_error_halves_with_the_step` (CI): set 10 trees at 1000 um, the 20 s bolus, end 60 s, steps 1, 0.5, 0.25 s against 0.015625 s; `e(dt) = max_r sum_t |a_r - a_ref_r| / P_r` over the seconds; `log2(e(1) / e(0.5))` and `log2(e(0.5) / e(0.25))` each in `[0.85, 1.15]`.
  - `the_default_step_stays_near_the_frozen_explicit_results_at_1000_um` (CI): the four 1000 um cases at `DEFAULT_DT` against their extracts; bounds are the measured `Gates` times 1.25, the measured table in the test's comment (a regression guard; the design's gate is at 400 um).
  - `the_default_step_meets_the_accuracy_gates_at_400_um`, `#[ignore = "heavy: hu-gpu CPU"]`: for each candidate step 0.1, 0.25, 0.5, 1 s and each 400 um case, the time error against `run_case` at `dt / 16` and the agreement against the frozen extract; prints the table; asserts `DEFAULT_DT` meets time error `<= 0.01`, amounts `<= 0.02`, arrival `<= 2 s`, peak `<= 0.05`, and that the next larger candidate (if any) misses one of them.
- [ ] **Step 2: Run the 400 um test on hu-gpu** (`--run-ignored only`, `nice -n 10 taskset -c 0-31`); read the table; set `DEFAULT_DT` to the largest candidate meeting every gate. If none meets the agreement gates, Task 4b runs and this step repeats after it. If none meets the time error, or a step that passes leaves the performance targets out of reach, stop and report the table for a ruling.
- [ ] **Step 3: Run** the CI tests and the 400 um test; expect PASS. Keep the table for Task 7 and the PR.
- [ ] **Step 4: Commit** `test(voxel): accuracy gates of the sweep and its default step`.

### Task 4b: void (design Amendment 1)

The user decided on 2026-12-06 that the scheme stays first order. The default step is 0.25 s,
and the gates are 3 % for the time error and the amounts. A builder check showed the second-order
corrector cannot work at production Courant numbers. No correction is built.

### Task 4c: frozen explicit extracts of set 10 beads at 100 um

**Files:** Modify `crates/voxel/tests/common/reference.rs` (the 100 um beads cases, apart from
`Case::ALL`) and `crates/voxel/tests/reference.rs` (the format test covers them). Create
`testdata/voxels/explicit/set10_beads_100um_bolus.json` (the infusion was dropped, Amendment 2).

- [ ] **Step 1:** Extend `Case` with the two 100 um beads cases (`Case::PRODUCTION`). The
  generator writes them on CUDA in single precision, with `precision = "single"` recorded. Double
  does not fit the 24 GB card at 100 um.
- [ ] **Step 2:** Commit the cases. Then run the generator on hu-gpu on one free GPU, about
  85 min per case. Commit the two files, which are checked by the format test:
  `test(voxel): frozen explicit extracts of set 10 beads at 100 um`.
- This must land before Task 6 deletes the explicit scheme.

### Task 5: The sweep on the GPU

**Files:**
- Create: `crates/voxel/kernels/sweep.cu`, `crates/voxel/src/transport/gpu.rs`, `crates/voxel/tests/sweep_cuda.rs`
- Modify: `crates/voxel/src/transport/mod.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/cuda/mod.rs`, `crates/voxel/tests/common/sweep.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: a plan from `with_step` (Task 3), its `SweepOrder`, `row_tree_sum`.
- Produces:
  - `Transport::new(plan, &Device::Cuda(dev), precision)` runs the sweep on the device: the plan's arrays uploaded (Task 8 replaces the upload), the wavefronts as index lists (or the cells permuted by depth, the builder's call within the budget), one launch per wavefront captured into one CUDA graph, the step read from a device scalar so one graph serves every step length; `u^n` and `u^{n+1}` in two buffers; register and continuity per cell in double; boundary totals per boundary face (R27); amounts `sum (S u + R)` in a fixed order. The `Transport` API is unchanged.
  - `cuda::memory::sweep_buffers(sizes: &PlanSizes, wavefronts: u64, precision: Precision) -> Vec<u64>` and `sweep_bytes(sizes: &PlanSizes, wavefronts: u64, precision: Precision) -> u64` (granule-rounded as `transport_bytes` is, the graph at `GRAPH_NODE_BYTES` per wavefront); the run's early check before the solve counts no graph, and `Transport::new` checks again with the order's D (the early and exact checks of today, R31); `pub const SWEEP_BYTES_PER_VOXEL_MAX: u64 = 100`.
  - `common::sweep::on_cuda(problem, flow, field, options, dt, dev, precision) -> Transport`, the one place the CUDA tests build a transport (Task 8 changes it alone).
- Budget per voxel in single (a guide): `u^n`, `u^{n+1}` 8; register and continuity 16; tissue fraction 4; signed flows per axis 12; diffusive conductances per axis in `REAL` 12; wavefront list 4: 56 B, plus 8 B per well link with the CSR.
- [ ] **Step 1: Write the failing tests** in `tests/sweep_cuda.rs` (cases: set 10 trees and beads at 1000 and 400 um, the bolus, 60 s at `DEFAULT_DT`):
  - `gpu_double_sweep_equals_the_cpu_bit_for_bit`: `state()`, `amounts()` and `boundary()` equal the CPU's exactly.
  - `gpu_single_sweep_within_1e_5_of_double`: `max |u_single - u_double| <= 1e-5 * max u_double`.
  - `gpu_single_balance_closes_to_1e_6`.
  - `two_gpu_runs_give_the_same_bits`: single and double.
  - `the_gpu_sweep_takes_at_most_100_bytes_per_voxel_in_single`: set 10 trees at 200 um, the device's peak over the transport over the voxels `<= SWEEP_BYTES_PER_VOXEL_MAX`, and `sweep_bytes` at or above the peak within 2 %.
  - `gpu_sweep_timings_on_set_10`, `#[ignore]`: prints the per-step time and the graph's launch time at 200 um.
- [ ] **Step 2: Decide the wells by memory:** on hu-gpu, `sweep_bytes` of set 1000 trees at 100 um (`PlanSizes::of` its problem) with a CSR of `(well u32, flow REAL)` per link; if it is at most 100 B per voxel and leaves 10 % of 24 GB free, the arterial in-flows read the CSR, else they are recomputed from the balls as today. Record the numbers in the PR. Venous nodes sum their ball rows with `row_tree_sum` either way.
- [ ] **Step 3: Run on hu-gpu**; expect FAIL. **Step 4: Implement.** **Step 5: Run on hu-gpu**; expect PASS.
- [ ] **Step 6: Profile** 20 steps of set 10 beads at 100 um (single): `nsys` for the share of the step spent between wavefront kernels, `ncu` for the sweep kernel's DRAM throughput (`dram__throughput.avg.pct_of_peak_sustained_elapsed`). Record both.
- [ ] **Step 6b: Measure the default step at 100 um** (Amendment 1, trimmed by Amendment 2): `the_default_step_at_100_um`, `#[ignore = "heavy: hu-gpu CUDA"]`, set 10 beads at 100 um in single on CUDA, the bolus. It measures the time error at `DEFAULT_DT` against the sweep at `DEFAULT_DT / 16` (end 60 s, as in Task 4) and the agreement against Task 4c's bolus extract (300 s), and prints them for the PR. It asserts nothing against the gates and does not stop the plan.
- [ ] **Step 6c: Check that a dropped transport frees its device memory:** two CUDA transports of set 10 beads at 200 um built and dropped one after the other in one process; the device's free memory after the second drop is within 1 % of before the first (Task 4c saw 14.4 GB still held on GPU 0 after a 100 um transport ended).
- [ ] **Step 7: Commit** `feat(voxel): the implicit sweep on the GPU, wavefronts in a CUDA graph`.

### Task 5b: the sweep's memory layout and its launch floor (design Amendment 3)

**Trigger:** met. Task 1's D for set 10 beads at 100 um is 12690 (above 5 500), and Task 5 measured 296 ms a step there, 355 s for 1200 steps against the 40 s budget. Task 5's profile (`task-5-report.md`, Step 6) says why: the 1213 wavefronts above 32k cells take 56 % of the step at 0.4 cells/ns, since a front's cells and their upwind neighbours lie scattered over the grid and their sectors do not stay in the 72 MB L2; and every front pays a floor of about 3 us, about 40 ms a step. The gaps between launches are 0.19 %, so a persistent kernel alone removes only the floor.

**Files:** Modify `crates/voxel/kernels/sweep.cu`, `crates/voxel/src/transport/gpu.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/transport/sweep.rs` (only if the continuity order follows the new slots), `crates/voxel/tests/sweep_cuda.rs`, `.config/nextest.toml`.

**Interfaces:** unchanged outward. `DeviceTransport`, `Sweep<R>`, `sweep_buffers`, `sweep_bytes` keep their signatures; the state is read back in voxel order. Inside, the graph schedule and the voxel-ordered slots are replaced, not kept beside them.

- [ ] **Step 1: Measure the layouts before building one.** On hu-gpu, set 10 beads at 200 um and at 100 um, prototype at least these two and record the step time and the bytes each cell moves (counted from the kernel's loads and stores, since hu-gpu has no hardware counters):
  - **Wavefront order:** device slots renumbered by (wavefront, cell ascending), so a front is one contiguous range and its upwind cells lie in the fronts just written. Neighbours then need explicit slot indices (or a compact encoding of them).
  - **Bricked voxel order:** the voxels stored in small bricks (for example 4x4x4, or a Morton order), so a stencil's neighbours share sectors while addressing stays implicit.

  Pick the faster one that keeps the memory gates: at most 100 B per voxel in single, and set 1000 trees at 100 um with at least 10 % of the 24 GB free. Storing only the tissue cells (no empty voxels) is allowed if it pays for the neighbour indices. Record the table in the report.
- [ ] **Step 2: The persistent schedule** (the floor), on the chosen layout: one launch per step; blocks take an integer ticket in wavefront order; a cell waits on integer ready flags of its upwind cells (or on its front's counter), runs the same per-cell function, publishes its value, a fence, then its flag. A block never waits on a block that has not started, so the ticket order alone guarantees progress. The ball-row tasks of Task 5 fit the same scheme (their last finisher publishes the node's flag).
- [ ] **Step 3: Tests.** Task 5's tests are the tests and still pass unchanged (double equal to the CPU bit for bit; single within 1e-5 of double, measured 3.4e-7; balance; memory; drop). Add `the_persistent_sweep_runs_on_one_block`: a launch of a single block gives the same bits. Add `the_sweep_reads_back_the_state_in_voxel_order` if the layout is not voxel order: a random state written and read back unchanged.
- [ ] **Step 4: Run on hu-gpu**, `SLIDESIM_REQUIRE_CUDA=1`; expect PASS. Profile as in Task 5 Step 6 at 200 um and 100 um, set 10 beads and set 1000 trees, and report the projected 1200 steps against 40 s, the effective bandwidth (bytes moved per step over the step's time, against the card's 1008 GB/s), and the floor per front.
- [ ] **Step 5: Commit** `perf(voxel): the sweep in a wavefront-local layout and one persistent kernel per step` (or two commits, one per step). If set 10 beads at 100 um is still above 40 s, record the numbers for the PR and continue: the next plan revisits it.

### Task 6: The run on the sweep, the multirate path removed

**Files:**
- Modify: `crates/contracts/src/voxel.rs`, `crates/contracts/src/voxel_summary.rs`, `crates/contracts/src/lib.rs`, `crates/contracts/tests/contracts.rs`, `schemas/*.schema.json` (regenerated), `crates/voxel/src/run.rs`, `crates/voxel/src/run/transport.rs`, `crates/voxel/src/transport/{mod,plan}.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/host.rs`, `crates/voxel/src/error.rs`, `crates/voxel/tests/{transport,run_cuda,reference,accuracy}.rs`, `crates/voxel/tests/common/transport.rs`, `crates/slidesim/tests/cli.rs`, `docs/usage.md`, `docs/contracts.md`, `.config/nextest.toml`
- Delete: `crates/voxel/src/transport/{levels,cpu,cuda,layout}.rs`, `crates/voxel/kernels/transport.cu`, `crates/voxel/tests/{multirate,transport_cuda}.rs`, the generator test of Task 2 (the extracts and their loader stay)

**Interfaces:**
- Produces:
  - The transport step is the study's `time.dt` (already required in every study, `crates/contracts/src/study.rs`; one step key for the FEM and the voxel paths, controller ruling S1). `contracts::VoxelOptions { precision, inflow, full_resolution_times, curve_dt }`: `cfl`, `levels_max` and `LEVELS_MAX_LIMIT` gone (an old key is an unknown field). The shipped voxel studies (`testdata/studies/voxels/*.study.json`) set `time.dt` to Task 4's chosen step (`DEFAULT_DT`); `DEFAULT_DT` stays a test constant naming the measured default, not a contract default.
  - `VoxelTransportSummary { field, dt, bound_dt, steps, depth, courant, residual, timings }` (`courant` = `TransportPlan::courant(dt)`); `VoxelLevel` gone; `VoxelTransportTimings { plan, steps, output }` as today.
  - `TransportPlan::new(..)` then `with_step(options.dt)` is the only plan; `with_dt`, `levels`, `base_dt`, `stable_dt`, `longest_dt`, `CUDA_LEVELS_LIMIT`, `VoxelError::Levels` and `TransportCounts` go; `ensure_fields_fit(problem, fields, options, precision, free)` bounds with `sweep_bytes`; `host.rs`'s phases re-measured for the sweep.
  - The run checks every field's plan (`with_step`) before the first field steps.
- [ ] **Step 1: Write the failing tests:**
  - contracts: `the_shipped_voxel_studies_step_at_the_measured_default` (each `testdata/studies/voxels/*.study.json` has `time.dt == DEFAULT_DT`), `a_voxel_study_step_must_be_finite_and_positive` (0, -1, NaN refused naming `time.dt`, if `Study::load` does not already refuse them; else assert the existing refusal), `the_multirate_keys_are_refused` (`cfl`, `levels_max` each refused naming the key).
  - run (`voxel::run::run`, CPU, beads at 1000 um): `outputs_and_curve_times_the_step_does_not_divide_are_hit_exactly` (Review Focus 4): `dt 0.4`, `curve_dt 1`, outputs `[0, 1, 3]`, end 3: the totals' `time` is `0, 1, 2, 3`, `steps == 9`, residual `<= 1e-12`; and `dt 1` with `curve_dt 0.5`: `steps == 6`, residual `<= 1e-12`.
  - `each_field_of_a_study_is_checked_against_its_own_diffusion_bound` (Review Focus 3): two fields, diffusion 300 and 3e5, `time.dt` 1 s (between their bounds, about 125 s and 0.125 s at 1000 um): `Err(VoxelError::Step)` naming the second field, before any step (no `fields/` written).
  - cli: `the_voxel_summary_reports_the_step_and_the_depth` (a study with `time.dt` 0.25: `transport[0].dt == 0.25`, `depth >= 1`, no `levels` key).
  - Port the tests of `tests/transport.rs` that hold for the sweep (inflow tables, the rest of one to two steps, venous bead links without diffusion, uneven tissue fractions, the trees entering the box, the voxel-less terminal) to `with_step`; drop the multirate and MUSCL ones with the code (`a_front_stays_sharp_along_a_chain` among them: first order smears by design, Task 4 measures it).
- [ ] **Step 2: Run** `cargo nextest run -p contracts -p voxel -p slidesim`; expect FAIL.
- [ ] **Step 3: Implement**, delete the files above, regenerate the schemas (`cargo run -p contracts --example write-schemas`), update `docs/usage.md` (steps, the bound, the line per field, the memory figures from Task 5) and `docs/contracts.md` (the `voxel` table's `dt` row, the run paragraph, `voxel-summary/1`). The shipped studies set neither old key and keep the default step.
- [ ] **Step 4: Run** the tests, `scripts/check.sh --fast`; on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel`; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel)!: the transport is the implicit sweep; the multirate scheme and its keys are removed`.

### Task 7: The methods pages of the sweep

**Files:**
- Modify: `docs/methods/voxel/transport.md` (rewrite), `docs/methods/voxel/index.md` (symbols: `dt`, the bound in place of `cfl`; the file and test table), `docs/methods/voxel/geometry.md` (its link to the step section)
- Delete: `docs/methods/voxel/multirate.svg`

The page covers: the equation and finite volumes (kept); the upwind graph, its acyclicity from one pressure field, the order and the depth with Task 1's D; backward Euler upwind with explicit diffusion as a convex combination (positivity, maximum principle, constants); the diffusion bound with its worst-cell figures (1.25 s at 100 um, 0.05 s at 20 um) and the error; conservation with R19 at `u^{n+1}` and the R26 register; Task 4's accuracy table, the order 1.0 +- 0.15 and the choice of `DEFAULT_DT`; the GPU's wavefronts; the run. References kept where cited.
- [ ] **Step 1: Write** the pages; every anchor others link to resolves (`rg -n "transport.md#" docs`).
- [ ] **Step 2: Run** `scripts/check.sh`; expect PASS.
- [ ] **Step 3: Commit** `docs(methods): the implicit transport sweep`; then the hu-gpu test run, PR B with Task 1's D, Task 4's table, Task 5's profile and memory numbers, review (superpowers:requesting-code-review), fix, merge when green and reviewed.

### Task 8: The plan built on the device

**Files:**
- Create: `crates/voxel/kernels/plan.cu`, `crates/voxel/src/transport/device_plan.rs`, `crates/voxel/tests/device_plan.rs`
- Modify: `crates/voxel/src/perfusion/{mod,cuda}.rs`, `crates/voxel/src/transport/{mod,gpu}.rs`, `crates/voxel/src/run.rs`, `crates/voxel/src/run/transport.rs`, `crates/voxel/src/host.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/common/sweep.rs`

**Interfaces:**
- Produces:
  - `voxel::perfusion::DevicePerfusion` (the voxels' pressures and the faces' conductances per axis in f64 on the device); `perfusion::solve_on_device(problem: &PerfusionProblem, device: &CudaDevice, precision: Precision, rtol: f64) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError>`, the solution without `face_flux` (empty) and with every other field, every buffer of the solve but the pressures and the conductances freed before it returns; `perfusion::solve` on CUDA is `solve_on_device` plus the host flows, one solve; `DevicePerfusion::upload(problem: &PerfusionProblem, solution: &PerfusionSolution, device: &CudaDevice) -> Result<DevicePerfusion, VoxelError>` (tests).
  - `voxel::transport::DeviceFlows::build(problem: &PerfusionProblem, perfusion: DevicePerfusion, device: &CudaDevice) -> Result<DeviceFlows, VoxelError>`: the flows per axis `g (p_v - p_w)` in f64 rounded to `REAL` once, the edges', roots', bead links' and (Task 5's choice) the well CSR's, the order and the wavefront lists; it frees the conductances after the flows and the pressures after the order. `DeviceFlows::depth(&self) -> usize`. Shared by every field of a run.
  - `Transport::on_device(flows: &DeviceFlows, problem: &PerfusionProblem, field: &FieldSpec, options: &VoxelOptions, dt: f64, precision: Precision) -> Result<Transport, VoxelError>`: storages and diffusive conductances from the tissue fraction on the device, the bound checked there (a fixed-order minimum). `Transport::new` with `Device::Cuda` and the host plan's upload go.
- The order on the device (the bits of Task 1's host order):
```text
keys: (p descending, cell ascending) as 64-bit sortable keys of -p, the cell as the value
sort: LSD radix, 8 passes of 8 bits, stable (per-block histograms with integer atomics,
      an exclusive scan, block-local ranks by a scan for the scatter)
depth: thread i takes sorted[i]; blocks take an integer ticket in sorted order; for each
       upwind cell u: wait for ready[u], check p_u > p_c (else record the first cycle by an
       integer atomicMin on the sorted position), depth_c = max(depth_c, depth_u + 1);
       write depth_c, __threadfence(), ready[c] = 1
lists: counting sort by depth, stable by cell (histogram, scan, block-local ranks)
```
- [ ] **Step 1: Write the failing tests** in `tests/device_plan.rs`:
  - `the_device_flows_equal_the_host_plan_bit_for_bit`: set 10 trees and beads at 1000 and 400 um from an uploaded CPU perfusion: every flow (in double), each cell's depth and every wavefront list equal `TransportPlan::new` and its `SweepOrder`.
  - `a_negative_conductance_is_refused_as_a_cycle`: one face's conductance negated before `build`: `Err(VoxelError::Cycle { .. })` naming both voxels (Review Focus 1).
  - `a_run_on_the_device_plan_equals_the_cpu_bit_for_bit`: double, set 10 trees at 400 um, 60 s (the Task 5 comparison through `common::sweep::on_cuda`, now on `DeviceFlows`).
  - `the_device_plan_peaks_within_100_bytes_per_voxel`: set 10 trees at 200 um single, the device peak from `build` through the transport `<= 100` B per voxel.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement**; the run uses `solve_on_device`, `DeviceFlows::build` once and `Transport::on_device` per field on CUDA; re-measure `host.rs`'s CUDA phases on set 10 beads at 100 um (peak VmHWM, about 10 % margin as R36) and update `docs/usage.md`'s host figures. **Step 4: Run on hu-gpu**; expect PASS; the plan phase of set 10 beads at 100 um is 1-3 s (record).
- [ ] **Step 5: Commit** `perf(voxel): the transport's plan built on the device from the perfusion's pressures`.

### Task 9: Overlapped output

**Files:**
- Create: `crates/voxel/kernels/pyramid.cu`, `crates/voxel/src/run/output.rs`
- Modify: `crates/voxel/src/store/{mod,multiscale}.rs`, `crates/voxel/src/transport/{mod,gpu}.rs`, `crates/voxel/src/run.rs`, `crates/voxel/src/run/transport.rs`, `crates/contracts/src/voxel_summary.rs` (the `output` timings' meaning), `crates/voxel/tests/store.rs`, `crates/voxel/tests/run_cuda.rs`, `docs/contracts.md`

**Interfaces:**
- Produces:
  - `Store::write_field_levels(&mut self, name: &str, time_index: usize, levels: &[Vec<f32>], first: usize) -> Result<(), VoxelError>`; `write_field` computes the levels with `multiscale::coarsen` and calls it (one write path).
  - `Transport::field_levels(&mut self, levels: FieldLevels) -> Result<PendingLevels, VoxelError>`: on CUDA the pyramid made on the device (`pyramid.cu`, the weights `porosity * tissue`, the sums in `coarsen`'s order in f64) and downloaded into one of `PINNED_BUFFERS = 2` pinned buffers (`CudaContext::alloc_pinned`) on a second stream after an event on the sweep's stream; on the CPU `coarsen` on the pool. `PendingLevels::wait(self) -> Result<Vec<Vec<f32>>, VoxelError>`.
  - `run::output::Writer::new(store: Store, threads: usize) -> Writer` owning the store on its own threads; `submit(&self, job: OutputJob) -> Result<(), VoxelError>` blocks while `PINNED_BUFFERS` jobs are pending; `finish(self) -> Result<(Store, f64), VoxelError>` (the store and the wall time the run waited). Properties, vessels and lumen fields go through it too; the first error ends the run with it.
  - `VoxelTransportTimings.output` and `VoxelPhases.output`: the wall time the run waited for output.
- [ ] **Step 1: Write the failing tests:**
  - `the_device_pyramid_equals_the_host_pyramid_bit_for_bit`: random fields with NaN and zero weights on dims `[7, 5, 3]` and on set 10 beads at 400 um.
  - `the_store_does_not_depend_on_the_writer_threads`: a CPU run with writers of 1 and 4 threads gives equal array bytes.
  - `an_output_error_in_the_background_fails_the_run`: the store's field directory made read-only after `Store::create`; the run returns `VoxelError::Store`, it does not hang.
  - `a_cuda_run_writes_what_its_fields_read`: a CUDA run's `fields/ged/0` at each output time equals the field's `tissue()` at that time (stepped again in a second transport).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** (CPU locally, CUDA on hu-gpu); expect PASS; set 10 beads at 100 um output waits at most 2-4 s (record).
- [ ] **Step 5: Commit** `perf(voxel): output downloaded, downsampled and written while the device steps`.

### Task 10: The perfusion's imbalance and wells on the device

**Files:**
- Modify: `crates/voxel/src/perfusion/cuda.rs`, `crates/voxel/kernels/{wells.cu,wells.cuh}`, `crates/voxel/src/cuda/{wells,memory}.rs`, `crates/voxel/tests/perfusion_cuda.rs`

**Interfaces:**
- Produces: the imbalance check without host sums: the wells' per-well sums (`host_sums`) and the nodes' magnitude rows reduced on the device in the order the CPU sums them, one scalar pair downloaded per check. `cuda::wells::WellCsr` (per voxel a u32 offset; per link a u32 of `well << 8 | inside`, `inside` at most `SAMPLES = 64`), built once from the balls: the matvec's well terms and, with Task 5's CSR choice, the transport's arterial flows read it; the conductance `G w / W` computed from it as `Wells::conductance` does, so the bits do not change. The matvec uses it only if `perfusion_bytes` plus the CSR of set 1000 trees at 100 um leave 10 % of 24 GB free (record the numbers); else the balls stay.
- [ ] **Step 1: Write the failing tests:** `the_device_imbalance_equals_the_host_imbalance` (set 10 trees and beads at 1000 um, bit for bit in double); `the_well_csr_matvec_keeps_the_bits` (the solution in double equal bit for bit to the one before this task, set 10 trees at 400 um, pinned by its pressures' hash recorded first); `gpu_perfusion_timings_on_set_10` stays ignored and prints the per-iteration time.
- [ ] **Step 2: Record the hash, then run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS; the perfusion of set 10 beads at 100 um about 4 s and of set 1000 at 100 um about 8 s (record).
- [ ] **Step 5: Commit** `perf(voxel): the perfusion's imbalance and well terms on the device`.

### Task 11: Performance gates on hu-gpu, PR C

**Files:**
- Modify: `docs/usage.md` (measured times and memory per case), `docs/methods/voxel/transport.md` (the performance paragraph)

- [ ] **Step 1: Run** the release CLI (`slidesim run`, `--device cuda`, single, 300 s) with `nice -n 10 taskset -c 0-31` on one free 4090: set 10 beads at 100 um, set 10 trees at 200 um, set 100 and set 1000 trees at 100 um. From each `summary.json` record the phases (setup, perfusion, plan, steps, output, total), D and the device peak.
- [ ] **Step 2: Check the gates:** beads at 100 um total `<= 78 s` and plan plus steps `<= 40 s`; trees at 200 um `< 20 s`; sets 100 and 1000 complete in minutes; set 1000 leaves at least 10 % of the 24 GB free; `ncu` of the sweep kernel at least 50 % of peak DRAM bandwidth. A miss: profile, fix within this task if the cause is local, else report the numbers for a ruling.
- [ ] **Step 3: Write** the measured figures into the two pages; `scripts/check.sh`; on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel`.
- [ ] **Step 4: Commit** `docs(voxel): measured times of the sweep on one RTX 4090`; push, PR C with the per-phase table, the hu-gpu test output and the profiles, review, fix, merge when green and reviewed.
