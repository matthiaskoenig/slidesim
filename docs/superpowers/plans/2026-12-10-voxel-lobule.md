# The Voxel Lobule and the TPM Models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The voxel engine runs the PDE engine's idealized lobules (the 2D hexagon one voxel thick and the 3D slabs) from the same study/1, with several species per compartment, cell parameters per voxel from the zonation map and implicit diffusion; a native test and the lobule demo (FEM, Voxel or Both, in the browser) compare the two engines; the other TPM models run in small lobule cases on both.

**Architecture:** The cell coupling generalizes from one link per phase to any number of links, each law closed by one of its links. The transport splits each step into the upwind sweep (advection, exact) and a backward Euler diffusion solved by conjugate gradients with the tissue multigrid (a V-cycle where the diffusion couples, Jacobi where it hardly does). The lobule geometry moves from the mesher into a PETSc-free crate `lobules`, which the voxel engine voxelizes: tissue fractions by the existing samples, the veins as held voxels (the beads' mechanism generalized) with face conductances that take the distance to the wall, the zonation per voxel. One function in `contracts` maps a lobule study/1 to the voxel engine's study and lists every difference. The browser gets a second wasm module, `voxel.wasm`, whose cells run on sbmlsim-core's batched kernel and whose result/3 store lives in memory, read by the voxel viewer's existing reader.

**Tech Stack:** Rust 2024 (contracts, lobules, voxel, mesher, kernel, cells, slidesim), CUDA C via NVRTC and `cudarc`, rayon, zarrs, sbmlsim-core 0.74.0 (C target, CUDA target, batched kernel `kernel/2`), wasm32-wasip1 with wasi-sdk, wasmtime (`wasm/host`), Node (`wasm/js`), TypeScript/Vue/WebGPU (viewer), Playwright; Python with uv for `pkdb_models`.

**Spec:** `docs/superpowers/specs/2026-12-10-voxel-lobule-design.md`. Read it, `docs/methods/voxel/{transport,perfusion,solver,cells,geometry,store}.md`, `docs/methods/meshing.md#ideal-lobules` and `docs/demo.md` before any task. The scale design (`2026-12-10-voxel-scale-design.md`) takes implicit diffusion from here and moves it to several cards later.

## PR boundaries

- **PR 1 (Tasks 1-3): several species per compartment.** Contracts, the CPU coupling and the run's balance, the CUDA kernel. Useful alone: the SPT model runs on vessel sets.
- **PR 2 (Tasks 4-6): implicit diffusion.** CPU, CUDA, accuracy and the regenerated extracts. Useful alone: the diffusion bound is gone for every voxel run (20 um windows).
- **PR 3 (Tasks 7-11): the lobule in the voxel engine.** The geometry crate, the contract and the mapping, the voxelized lobule with its walls, cell parameters per voxel (merged in here: see Rulings), the run, the CLI and the viewer's flat stores. Useful alone: `slidesim run --engine voxel` on any lobule study.
- **PR 4 (Tasks 12-13): one study, two engines, measured convergence.** The native comparison in 2D and 3D, the default voxel edges, the tolerances, the methods page.
- **PR 5 (Tasks 14-17): the browser.** The kernel crate and the voxel crate without native code, the stepping API with an in-memory store, `voxel.wasm` with its glue and host tests, the app with FEM/Voxel/Both.
- **PR 6 (Tasks 18-20): the TPM models.** The cell variants in `pkdb_models`, their studies and refusals, the comparison per model.

Each PR is green in CI on its own, branches from main after the previous one merges (or stacks on it while it is in review), and carries in its description the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on one free hu-gpu card where it touches `crates/voxel`.

## Rulings made for this plan

- Cell parameters per voxel (the user's item 2) ship in PR 3: the only map a voxel grid has is the lobule's zonation, so before the lobule they would be testable only on made-up maps.
- The lobule geometry moves out of `crates/mesher` into a new crate `crates/lobules`: `crates/voxel` may not depend on the mesher (`scripts/tests/voxel_deps.sh`), which brings PETSc.
- The kernel/2 layout and imports move out of `crates/cells` into a new crate `crates/kernel`: the voxel engine may not depend on `cells` either.
- Walls are held voxels: a voxel whose centre lies inside a vein is held at that wall's pressure and concentration, as beads are today; the faces from free voxels to it use the distance to the wall.
- In a law with several links, the first link of the blood phase (in `cells.species` order) closes the law and the others take their integrated amounts; a linked species in no law is allowed. Linked fields of the blood phase must share one porosity.
- The diffusion is preconditioned by the V-cycle where `kappa = dt max_c sum_f D_f / S_c > 0.01`, by Jacobi below: the same solution to the same tolerance, and the vessel-set runs (kappa about 1e-5) do not pay a V-cycle per step.
- The browser voxel run writes result/3 into an in-memory zarr store, which the viewer opens with `openVoxelStore` through a reader that asks the voxel worker for each key.
- `voxel-summary/1` shipped in v0.1.1, so the summary's cells section moves to `voxel-summary/2`.
- The portal (corner) tag is the lobule's inflow wall and the central (centre) tag its outflow wall; a Dirichlet concentration is taken on the portal tag only.

## Global Constraints

- Docs, comments, commits and PRs in plain English; never the em dash character; never any agent attribution (no Co-Authored-By, no "Generated with" lines) in commits, PRs, code or docs. Conventional commits.
- No backwards compatibility: contracts move, every consumer moves (the CLI, the viewer, the wasm glue, the tests, the docs); no aliases, no second path beside the new one. The one-species-per-phase restriction goes, it is not kept beside the new form; explicit diffusion goes, no switch.
- Schemas only via `cargo run -p contracts --example write-schemas`; never edit CHANGELOG.md or generated files by hand.
- The voxel engine's guarantees stay: the closed balance (exact in fixed point in single, to rounding in double), positivity, CPU = CUDA bit for bit in double, determinism (no float atomics, brick sums of `crate::reduce`). Kernels are plain CUDA C in `crates/voxel/kernels/*.cu`, compiled by NVRTC with `--fmad=false`.
- `crates/voxel` depends on none of petsc, ceed, mmg, mesher, mesh, pde, parallel, cells, simulation (`scripts/tests/voxel_deps.sh`); `crates/lobules` and `crates/kernel` depend on none of them either.
- Every wasm32 build has 4 GiB of memory (65536 pages, `--max-memory=4294967296`); no 2 GiB cap anywhere (loaders, hosts, JS reads addresses with `>>> 0`).
- The PDE engine's results do not change and it does not get slower; the mesher's meshes keep their pinned hashes.
- Values from the design, verbatim: the PDE lobule's `k_along` 0.0156 and `k_across` 0.0175 um^2; the SPT diffusion 700 um^2/s; the study's step 10 s; blood = porosity x tissue, cells = (1 - porosity) x tissue per voxel; the two engines' total blood and cell volumes within 1 % at the default voxel edge; the 2D lobule with 0 to 2 rings and the 3D 75 um slab within 4 GiB in the browser, the 150 um slab if it fits, else the app says why not.
- Local tests: `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts` (and `-p lobules -p mesher -p kernel` where touched; the `slidesim` CLI tests and the PDE crates need `source deps/install/native-check/env.sh` first). Per task the focused tests and `scripts/check.sh --fast`; the full `scripts/check.sh` only before a PR. A test on more than one thread gets an entry in `.config/nextest.toml` (default and ci lists; `scripts/tests/nextest_config.py` checks). Long descriptive snake_case test names; doc comments on every public item.
- Workstation CPU budget: at most 10 CPUs (`taskset -c 0-9 nice -n 10`, cargo `-j 10`, nextest `--test-threads 4`, MPI `-n` at most 4); idle CPUs 10-19 only when checked idle right before a heavy run; before every heavy run wait for a 1-min load below 16 and 12 GB available, and wrap it in `systemd-run --user --scope -p MemoryMax=<n>G -p MemorySwapMax=0`; one benchmark at a time; Playwright with `--workers=2` on port 5198 (`SLIDESIM_VIEWER_PORT=5198`); stop dev servers when idle; no child process outlives its launcher (`scripts/lib/proc.sh`).
- hu-gpu (`ssh hu-gpu`) is shared: `source ~/.cargo/env`, checkout of the branch under `~/slidesim-work/voxel-lobule`, `nice -n 10 taskset -c 0-31`, tests with `-p voxel -p contracts` only (no PETSc there) and `SLIDESIM_REQUIRE_CUDA=1`, on one GPU that `nvidia-smi` shows free (`CUDA_VISIBLE_DEVICES`); no GitHub key there (push from the workstation); ncu is admin-only (nsys). hu-hpc: work in `/lustre/biologie/<user>`, never `/home`; builds and runs through `sbatch` only, `--mem` at most 8 GB per CPU.
- Temp files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`; heavy voxel runs on hu-gpu, FEM runs (PETSc) on the workstation within the budget.

## Review Focus

1. **A voxel edge too coarse for a vein** (portal radius 25 um at a 60 um voxel, or a corner vein cut by the border to a sliver): refused before any solve, naming the vein's kind, its centre and the edge, never a run whose wall holds no voxel (Task 9).
2. **A law whose closing field runs empty while another link of it stays high** (S fully converted to P in a voxel): the closing link's remainder never goes below 0 beyond rounding, a remainder below 0 is read as 0 and booked, the law's pool and the balance stay closed (Task 2).
3. **A grid one voxel thick everywhere a 3D grid was assumed**: the multigrid's levels, the store's and the MRI's levels, the CUDA launch shapes, the viewer's slice and volume views (Tasks 4, 11).
4. **A field with nothing to diffuse** (diffusion 0 in an engine test, or kappa about 1e-5 on a vessel set): diffusion 0 skips the solve and keeps the sweep's bits; a tiny kappa converges in at most 3 Jacobi iterations and the step time of set 1000 stays within its gate (Tasks 4, 6).
5. **A browser that cannot hold the run** (a page not cross-origin isolated, the 150 um slab past 4 GiB): the voxel run goes on one thread and says so, or the app says why the scene does not run on voxels; never a blank panel or a trapped worker (Tasks 16, 17).

---

## PR 1: several species per compartment

### Task 1: The contract takes any number of links per phase

**Files:**
- Modify: `crates/contracts/src/voxel.rs:1201-1303` (`check_voxel_cells`), `crates/contracts/src/study.rs:563-566` (`CellsSpec::species` doc), `docs/contracts.md` (the cells of a voxel study), schemas via the generator
- Test: `crates/contracts/tests/contracts.rs` (replace `cells_link_at_most_one_species_per_phase` at 3993 and `a_voxel_study_without_bile_couples_exactly_one_species` at 3099)

**Interfaces:**
- Produces: `check_voxel_cells` accepts any number of links per phase, still at least one to a field of the blood phase; refuses a field linked twice (`"cells.species[{i}]: field '{f}' is linked to '{s}' already (cells.species[{j}]): a field holds one species of the model"`), a species linked twice (`"cells.species[{i}]: species '{s}' is linked already (cells.species[{j}])"`) and blood links of different porosities (`"cells.species: the cells' blood compartment is one share of the tissue, and the fields of the blood phase they link give two: '{a}' porosity {pa}, '{b}' porosity {pb}"`). Bile links still need `cells.volumes.bile`.

- [ ] **Step 1: Write the failing tests:** `cells_link_any_number_of_species_per_phase` (a voxels study with S_ext to S and P_ext to P, both porosity 0.15: `Ok`; with the bile section and two bile links: `Ok`); `a_voxel_study_without_bile_needs_a_blood_link`; `a_field_linked_twice_is_refused_naming_both_links` (message holds `cells.species[1]` and `cells.species[0]`); `a_species_linked_twice_is_refused`; `blood_links_of_different_porosities_are_refused_naming_both_fields` (0.15 and 0.2: message holds both ids and both values).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts cells_link a_field_linked a_species_linked blood_links a_voxel_study_without_bile`; Expected: FAIL.
- [ ] **Step 3: Implement** the rules; the schema text of `cells.species` via `write-schemas`; `docs/contracts.md` says the voxel engine couples any number of species per phase.
- [ ] **Step 4: Run** the tests and `scripts/check.sh --fast`; Expected: PASS (the voxel crate's own guard in `cells/model.rs` still refuses: Task 2 moves it).
- [ ] **Step 5: Commit** `feat(contracts): a voxel study links any number of species per phase`.

### Task 2: The coupling on the CPU, laws closed by one link, and the run's balance

**Files:**
- Modify: `crates/voxel/src/cells/model.rs` (`linked_phases` at 566-616, `laws`, `CellModel`, `blood_link`, `bile_link`, `law_weight`, `bile_weight`), `crates/voxel/src/cells/coupling.rs` (`Voxel`, `LinkState`, `CellState`, `CellScratch`, `couple` and its doc block), `crates/voxel/src/cells/{mod.rs,cpu.rs}` (`Cells::new` takes the transports of every linked field), `crates/voxel/src/run.rs:810-830`, `crates/voxel/src/run/steps.rs:250-360,520-535` (`blood_and_bile` becomes `linked_fields`), `crates/voxel/src/run/transport.rs` (`Held`), `crates/voxel/src/observe/mod.rs:338-358`, `crates/voxel/src/provenance/images.rs` (`cell_state_info`), `crates/voxel/src/transport/mod.rs` (fixed-point scale of a linked field), `crates/contracts/src/voxel_summary.rs` (`voxel-summary/2`), `docs/methods/voxel/cells.md` ("Coupling"), `docs/contracts.md` (voxel-summary/2, the totals with cells), schemas
- Test: `crates/voxel/tests/cells_model.rs`, `crates/voxel/tests/cells.rs`, `crates/voxel/tests/cells_run.rs`, `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Consumes: Task 1's contract.
- Produces:
  - `pub struct CellLink { pub state: usize, pub field: String, pub phase: Phase, pub law: Option<usize> }` (links in `cells.species` order);
  - `pub struct CellLaw { pub states: Vec<(usize, f64)> /* ascending */, pub closing: Option<usize> /* index into links */ }`; `CellModel { links: Vec<CellLink>, laws: Vec<CellLaw>, .. }` replaces `law` and `other_laws`; `blood_link`, `bile_link`, `bile_weight`, `law_weight` are deleted;
  - `impl CellModel { pub fn closes(&self, link: usize) -> bool; pub fn link_weight(&self, link: usize) -> f64 /* w_link / w_closing of its law, 1 for the closing link, 0 in no law */; pub fn phase_links(&self, phase: Phase) -> impl Iterator<Item = (usize, &CellLink)> }`;
  - `coupling::Voxel { tissue, shares, volume, storage: [f64; 2] /* blood, bile */ }`; `coupling::CellState<'a, R> { links: Vec<LinkState<'a, R>> /* one per link, in link order */, stored, h }`;
  - `Cells::new(model: Arc<CellModel>, transports: &[(&str, &Transport)], ..)` (each linked field's transport by id; same-phase fields share their cell order);
  - `contracts::VoxelCellsSummary { model, links: Vec<VoxelCellLink>, states, laws: Vec<Vec<String>>, .. }`, `VoxelCellLink { field: String, species: String, phase: Phase, closes: bool }`, `VOXEL_SUMMARY_VERSION = "voxel-summary/2"`.

The coupling of a voxel (replacing the doc block of `couple`; the CUDA kernel repeats it in Task 3):
```text
per link l:  A_l = S_phase(l) * u_l + register_l (double);  y[state_l] = REAL(A_l / volume)
T_j        = sum_{k in law j} w_k * x_k, x_k = A_l / volume for a linked state, else y_k
integrate; species below 0 -> 0; each law j: scale its states but its links by T_j / s_j
links that do not close (in link order): A'_l = volume * y[state_l]; write back (single: rint)
closing link c of law j: A'_c = volume * (T_j - sum_{k in j, k != c} w_k * y'_k) / w_c,
  y'_k of another link the value its written-back amount gives (single: after the rint)
A' <= 0 -> u = 0, booked from the amount as it was
```
The closing link of a law is its first link of the blood phase, else its first link; a link in no law is written back like one that does not close. The gadoxetate models (one blood link closing, one bile link) give the bits of today. A field the cells feed takes the fixed-point scale of the largest initial or inflow concentration of the fields of its law (times `BILE_ENRICHMENT` in the bile phase), so P of the SPT model takes S's 5 mM. The closing field's totals and residual count every other link of its law as the blood's count the bile's today (`steps.rs` 258-351); `<id>.amount.cells` is written for closing fields only.

- [ ] **Step 1: Write the failing tests:**
  - `cells_model.rs`: `the_spt_model_couples_s_ext_and_p_ext_in_one_law_closed_by_s_ext` (`testdata/models/spt_liver_cell.xml`, links S_ext to S and P_ext to P: one law holds both links' states, `closing == Some(0)`, `link_weight(1) == 1.0`); `a_linked_species_in_no_law_takes_its_integrated_amount` (replaces `a_linked_species_in_no_law_is_refused`: loads, `links[0].law == None`); `links_in_different_laws_each_close_their_own` (replaces `links_in_different_laws_are_refused`); `the_gadoxetate_variant_couples_ged_ext_and_ged_bi` keeps passing with `closes(0)` and not `closes(1)`.
  - `cells.rs`: `two_blood_links_keep_each_field_and_the_law` (one closed SPT voxel, 120 s, double: `S_ext + S + P + P_ext` before and after equal to 1e-15 relative; `P`'s new amount is `volume * y[P_ext]` exactly); `the_closing_link_at_0_keeps_the_law` (Review Focus 2: S at 0 and P at 5 mM in the voxel: the blood remainder is at least `-1e-15 * T`, read as 0, the booked exchange equals old minus new).
  - `cells_run.rs`: `an_spt_run_with_two_fields_balances_to_rounding` (set 10 beads at 1000 um, SPT with `pattern` 7 and `protein_ext` 1, S 5 mM and P 0 at `A_terminal` and `P_terminal`, 600 s, `time.dt` 0.25, split step 5 s, CPU: every `<id>.residual` at most 1e-12; `S.amount.cells` present, `P.amount.cells` absent; `P.amount.blood` > 0 at 600 s).
  - `contracts.rs`: `a_voxel_summary_2_round_trips_with_its_links`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test cells_model --test cells --test cells_run` and `-p contracts voxel_summary`; Expected: FAIL.
- [ ] **Step 3: Implement** the model, the coupling, the transports' map, the balance, the summary, the docs ("Coupling: Strang splitting" states the rule above and its single-precision rounding).
- [ ] **Step 4: Run** the tests, the whole `-p voxel -p contracts` (the gadoxetate pins hold), `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cells couple any number of species, each law closed by one of its links`.

### Task 3: The CUDA cells with any number of links

**Files:**
- Modify: `crates/voxel/kernels/cells.cu` (the `CELL_LINK`, `CELL_BILE_LINK` defines and the blood/bile arguments become per-link tables), `crates/voxel/src/cells/gpu.rs:900-1000` (defines, argument struct, per-link slot maps), `crates/voxel/src/cuda/memory.rs:1063,1448` (estimates per link), `docs/methods/voxel/cells.md` ("Performance": bytes per voxel per link)
- Test: `crates/voxel/tests/cells_cuda.rs`, `crates/voxel/tests/run_cuda.rs`

**Interfaces:**
- Consumes: Task 2's `CellModel::{links, laws, closes}` and the coupling's order.
- Produces: defines `CELL_LINKS`, `CELL_LINK_STATE` (array), `CELL_LINK_PHASE`, `CELL_LINK_CLOSES`; a `LinkArgs { REAL* u; long long* amount; double scale; long long* exchanged; u64* overflow; const u32* slot; }` per link in device memory (`slot` null for the blood phase, the bile transport's slot of the voxel for a bile link, 4 bytes per voxel per bile-phase transport as today).

- [ ] **Step 1: Write the failing tests** in `cells_cuda.rs`: `gpu_double_spt_cells_equal_the_cpu_to_1e_10` (set 10 beads at 1000 um, the SPT setup of Task 2, 60 s); `a_single_precision_spt_run_balances_exactly` (every field's fixed-point balance 0 exactly over 600 s; P passes 1 mM without tripping its overflow word); `gpu_double_bile_cells_equal_the_cpu_to_1e_10` and `gpu_double_cells_equal_the_cpu_to_1e_10` keep passing.
- [ ] **Step 2: Run** on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel --test cells_cuda`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** on hu-gpu the whole `-p voxel -p contracts` (one free card), locally `scripts/check.sh --fast`; record `the_cells_and_the_observation_take_at_most_30_bytes_per_voxel` still passing; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the CUDA cells couple any number of species`; PR 1: review, fix, full `scripts/check.sh`, PR with the hu-gpu output, CI green, merge.

## PR 2: implicit diffusion

### Task 4: Implicit diffusion on the CPU

**Files:**
- Create: `crates/voxel/src/transport/diffusion.rs`, `crates/voxel/tests/diffusion.rs`
- Move: `crates/voxel/src/perfusion/multigrid.rs` to `crates/voxel/src/multigrid.rs` (shared by the perfusion and the diffusion)
- Modify: `crates/voxel/src/transport/{mod.rs,sweep.rs,plan.rs}` (the sweep without `dif`; `check_step`, `step_within`, `diffusion_bound`, `bound_dt`, `DIFFUSION_SAFETY` deleted; the sink's check stays), `crates/voxel/src/perfusion/{mod.rs,cpu.rs}` (the perfusion builds an `Operator`), `crates/voxel/src/run/transport.rs` (`check_steps` without the bound; the diffusion after each sweep), `crates/voxel/src/error.rs`, `crates/voxel/src/partition/emulate.rs` (the emulated parts sweep, the diffusion runs on the whole grid), `.config/nextest.toml`
- Test: `crates/voxel/tests/diffusion.rs`, `crates/voxel/tests/perfusion.rs`, `crates/voxel/tests/transport.rs`, `crates/voxel/tests/sweep.rs`

**Interfaces:**
- Produces:
  - `pub struct Operator { pub dims: [usize; 3], pub face: [Vec<f64>; 3], pub held: Vec<f64> /* diagonal from faces to held voxels, scales as a face */, pub volume: Vec<f64> /* diagonal volume terms (wells, S/dt), scale as a sum */, pub unknown: Vec<bool> }`; `Multigrid::of_operator(op: &Operator) -> Multigrid` (the perfusion's `Multigrid::new` builds its operator and calls it; its bits stay);
  - `pub struct Diffusion` with `Diffusion::new(plan: &TransportPlan, problem: &PerfusionProblem, dt: f64, precision: Precision) -> Result<Option<Diffusion>, VoxelError>` (`None` for a field of diffusion 0: no solve, the sweep's bits) and `Diffusion::step(&mut self, u: &mut [f64], inflow_at_end: &[f64] /* per boundary */, totals: &mut BoundaryTotals) -> Result<DiffusionStats, VoxelError>`; `pub struct DiffusionStats { pub iterations: u32, pub residual: f64, pub preconditioner: Preconditioner }`, `pub enum Preconditioner { Jacobi, VCycle }`;
  - `pub const DIFFUSION_RTOL_DOUBLE: f64 = 1e-12; pub const DIFFUSION_RTOL_SINGLE: f64 = 1e-6; pub const DIFFUSION_MAX_ITERATIONS: u32 = 200; pub const KAPPA_VCYCLE: f64 = 0.01;`
  - `VoxelError::Diffusion { field: String, iterations: u32, residual: f64 }` for a solve that does not reach its tolerance.

The step, after the sweep (`u'`) to the step's end (`u''`), over the tissue cells:
```text
(S_c / dt) u''_c + sum_f D_f (u''_c - w_f) = (S_c / dt) u'_c
  w_f = u''_nb across a tissue face; the inflow concentration at t + dt across an inflow held link;
  no term across an outflow held link (the venous beads, the central wall), as today
solve: CG, dot products by reduce::grid_sum::<Plain>; preconditioner one V-cycle of
  Multigrid::of_operator if kappa = dt max_c sum_f D_f / S_c > KAPPA_VCYCLE, else Jacobi
stop:  ||r|| <= rtol * ||b|| (rtol by precision), at most DIFFUSION_MAX_ITERATIONS
apply in flux form: F_f = dt D_f (u''_c - w_f); amount_c = S_c u'_c - sum_f F_f;
  a held link's F_f booked as the boundary's diffusive inflow (negative: outflow); u = amount / S
```
The CPU path computes every sum and every cell's operations in the order the device repeats (Task 5). The multigrid coarsens a one-voxel-thick axis not at all (`ceil(1 / 2) = 1`), and the coarse face rule `G^2h = 1/2 sum G^h` holds there with two fine faces per coarse face.

- [ ] **Step 1: Write the failing tests:**
  - `diffusion.rs`: `a_pure_diffusion_step_solves_backward_euler_to_its_tolerance` (a 32^3 block without flow, a pulse in the middle, d 700 um^2/s, h 5 um, dt 10 s: the residual of the system at most 1e-12 of `||b||`, the V-cycle chosen); `implicit_diffusion_keeps_a_constant_field_constant` (every value 5 mM, held links at 5 mM: every value within 1e-14 of 5 after 10 steps); `implicit_diffusion_stays_positive_and_within_the_range_at_any_step` (the pulse at `d dt / h^2 = 280`: min >= 0, max <= the pulse's); `a_field_without_diffusion_skips_the_solve` (`Diffusion::new` gives `None`; the sweep's bits); `a_tiny_kappa_converges_by_jacobi_in_3_iterations` (set 10 beads at 1000 um, the shipped step: `Preconditioner::Jacobi`, `iterations <= 3`); `the_split_error_falls_with_the_step` (a tube with flow and diffusion against a run at dt/64: errors at dt, dt/2, dt/4 fall by at least 2^0.9 per halving).
  - `perfusion.rs`: `a_flat_grid_vcycle_contracts_by_at_least_five` (256 x 256 x 1 voxels held at two edges: factor at most 0.2); `vcycle_contracts_by_at_least_five` and the perfusion's pinned hashes keep passing.
  - `transport.rs`: `the_balance_closes_with_implicit_diffusion` (set 10 beads and trees at 1000 um, 60 s: `<id>.residual` at most 1e-13); `a_step_past_the_old_diffusion_bound_runs` (the test that expected `VoxelError::Step` for diffusion now expects `Ok`).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test diffusion --test perfusion --test transport --test sweep`; Expected: FAIL.
- [ ] **Step 3: Implement**; delete the explicit diffusion from the sweep and its bound, with every test that only checked the bound.
- [ ] **Step 4: Run** the tests, the whole `-p voxel -p contracts` (accuracy pins fail until Task 6: list them, expected), `scripts/check.sh --fast`; Expected: PASS but the pins.
- [ ] **Step 5: Commit** `feat(voxel): implicit diffusion, split from the upwind sweep, solved by CG with the tissue multigrid`.

### Task 5: Implicit diffusion on CUDA

**Files:**
- Create: `crates/voxel/kernels/diffusion.cu` (matrix-free fine level from the tissue samples and the held links, CG vectors, `reduce.cuh` brick sums, Jacobi), `crates/voxel/src/transport/diffusion_gpu.rs`
- Modify: `crates/voxel/kernels/multigrid.cu` (levels from an `Operator`), `crates/voxel/kernels/sweep.cu` (no `dif`), `crates/voxel/src/transport/gpu.rs`, `crates/voxel/src/cuda/{mod.rs,memory.rs}` (the diffusion's buffers in the transport's estimate), `docs/methods/voxel/transport.md` ("On the GPU")
- Test: `crates/voxel/tests/sweep_cuda.rs`, `crates/voxel/tests/memory_cuda.rs`

**Interfaces:**
- Consumes: Task 4's `Operator`, `Diffusion`, the step's algorithm and constants.
- Produces: the device path of `Diffusion::step` (same signature, `Transport::on_device` holds it). Double: CG in double, the CPU's bits and iteration counts. Single: CG in `float`, each face's flux rounded once to the field's fixed point and given and taken as integers, so the balance stays exact; the fine level stores no coefficients (from the samples, as the sweep reads them), the coarse levels do.

- [ ] **Step 1: Write the failing tests:** `gpu_double_diffusion_equals_the_cpu_bit_for_bit` (the four 1000 and 400 um bolus cases and the 32^3 pulse at kappa 280, 60 s: values, amounts, boundary totals and iteration counts equal); `gpu_single_balance_closes_exactly_with_implicit_diffusion`; `gpu_single_sweep_within_1e_5_of_double`, `the_single_step_kernels_have_no_double_instruction` (now with the diffusion's single kernels), `the_sweep_takes_at_most_64_bytes_per_voxel_in_single` and `the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel` keep passing.
- [ ] **Step 2: Run** on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel --test sweep_cuda --test memory_cuda`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** on hu-gpu the whole `-p voxel -p contracts`, plain and with freed buffers poisoned (`every_sweep_keeps_its_bits_with_its_freed_buffers_poisoned`). **Stop rule:** if a 64 bytes per voxel gate fails, stop and report the measured bytes per buffer for a ruling.
- [ ] **Step 5: Commit** `feat(voxel): implicit diffusion on CUDA, the CPU's bits in double, an exact balance in single`.

### Task 6: Accuracy, the regenerated extracts and the docs

**Files:**
- Modify: `crates/voxel/tests/accuracy.rs` (gates re-measured), `testdata/voxels/sweep/*.json` (regenerated), `docs/methods/voxel/transport.md` ("The implicit step", "Time step and the diffusion bound" becomes "Time step and the implicit diffusion", "Accuracy and the default step"), `docs/methods/voxel/solver.md` ("The tissue multigrid": the shared operator, the flat grid, the diffusion's preconditioners)
- Test: `crates/voxel/tests/accuracy.rs`, `crates/voxel/tests/reference.rs`

- [ ] **Step 1: Measure** the splitting error: the four 1000 um cases and set 10 trees at 400 um at the default step against dt/16 (`the_front_error_halves_with_the_step`, `the_default_step_meets_the_accuracy_gates_at_400_um`); record the time error and its change from the explicit diffusion in a table.
- [ ] **Step 2: Set** the gates of `accuracy.rs` from the table (each at its measured value plus 10 %), and state the splitting error in transport.md.
- [ ] **Step 3: Regenerate** the extracts from a clean commit: `SLIDESIM_WRITE_SWEEP=1 cargo nextest run -p voxel --test accuracy --run-ignored only -E 'test(=write_the_sweep_extracts_at_the_default_step)' --no-capture`; the pins pass.
- [ ] **Step 4: Measure** on hu-gpu (release CLI, one free RTX 4090, single, 300 s) set 1000 trees at 100 um against main: per-phase times from `summary.json`. **Gate:** end to end at most 5 % slower; else stop with the per-phase times for a ruling. Record in transport.md with the commit.
- [ ] **Step 5: Run** `scripts/check.sh --fast`, then the full `scripts/check.sh`; hu-gpu `-p voxel -p contracts`; Expected: PASS.
- [ ] **Step 6: Commit** `test(voxel): the transport's gates and extracts with implicit diffusion` with the body "The extracts change by the splitting error of the implicit diffusion, measured in docs/methods/voxel/transport.md."; PR 2: review, fix, PR, CI green, merge.

## PR 3: the lobule in the voxel engine

### Task 7: The lobule geometry in a crate of its own

**Files:**
- Create: `crates/lobules/{Cargo.toml,src/lib.rs,src/error.rs}`; move from `crates/mesher/src/`: `lobules.rs`, `lobules3d.rs` (all but `domain()`), `curve.rs`, `random.rs`, `vector.rs`, `size.rs`'s `ramp`; `crates/lobules/tests/geometry.rs`
- Modify: `crates/mesher/src/{lib.rs,error.rs,size.rs,volume.rs}` (`mesher::lobule_domain(&Lobules) -> Domain`, `mesher::lobule_size(&Lobules) -> Size`, `mesher::lobule_volume_domain(&Lobules3d, &LobuleSpec) -> VolumeDomain`), every consumer (`crates/mesh`, `crates/simulation`, `crates/slidesim`, `crates/slidesim-wasm`: `rg -l "mesher::(Lobules|Lobules3d|Curve|Vessel|MAX_WALL_OVER_RADIUS)"`), `scripts/tests/voxel_deps.sh` (also checks `lobules` and its normal dependencies free of the stack), `docs/methods/meshing.md` (where the code lives)

**Interfaces:**
- Produces (crate `lobules`, depends on `contracts`, `spade`, `rstar`, `robust`, `thiserror`): `Lobules::new(spec: &LobuleSpec) -> Result<Lobules, LobuleError>` with `veins()`, `corners()`, `polygons() -> &contracts::Polygons`, `position(x: [f64; 2]) -> f64`, new `wall_distance(x: [f64; 2]) -> (f64, Vessel)` (signed, negative inside a vein), `border_distance(x: [f64; 2]) -> f64` (`(d_g - d_t) / 2`, as in 3D), `level_set(x) -> f64` (the smaller of the two), `bounds() -> [[f64; 2]; 2]` (the box of the corners widened by the corner radius); `Lobules3d` as today but `domain()`; `pub enum Vessel { Central(usize), Portal(usize) }`; `pub enum LobuleError` with the geometry's variants moved from `MesherError` (their messages unchanged), and `MesherError::Lobules(#[from] LobuleError)`.

- [ ] **Step 1: Write the failing tests** in `crates/lobules/tests/geometry.rs`: `the_2d_level_set_is_zero_on_the_walls_and_the_border` (the demo scene with jitter 0.1, rings 1: points on each vein circle and on each border Voronoi edge, `|level_set| <= 1e-9`); `the_2d_wall_distance_names_the_nearest_vein` (a point 10 um from the central wall: `(10.0, Vessel::Central(0))` within 1e-12); `the_2d_bounds_hold_every_tissue_point` (a 2 um grid over twice the bounds: no point with `level_set > 0` outside).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p lobules`; Expected: FAIL (no crate).
- [ ] **Step 3: Implement** the move (git moves, so the history follows), the new functions, the mesher's wrappers and every consumer.
- [ ] **Step 4: Run** `-p lobules -p mesher` (the pinned mesh hashes, `straight_lobule_is_a_prism`, unchanged), `scripts/tests/voxel_deps.sh`, `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `refactor(lobules): the geometry of the ideal lobules in a crate free of PETSc`.

### Task 8: The voxel study of a lobule scene, and the mapping

**Files:**
- Create: `crates/contracts/src/lobule_voxels.rs`
- Modify: `crates/contracts/src/voxel.rs` (`VoxelOptions::voxel_um`; `check_voxels` accepts `MeshSource::Lobules`; `check_observation_grid` public over `dims`; `names_voxel_scene` becomes `runs_on_voxels`), `crates/contracts/src/result3.rs:278-290` (`SimulationRecord::vessels: Option<InputFile>`), `crates/contracts/src/lib.rs`, `crates/slidesim/src/main.rs:245`, `docs/contracts.md`, schemas
- Test: `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Produces:
  - `VoxelOptions { voxel_um: Option<f64>, .. }`: the voxel edge of a lobules scene, required there, refused with a voxels scene (`"voxel.voxel_um: a voxels scene sets its voxel edge in mesh.voxel_um"`);
  - `check_voxel_lobules(study: &Study, spec: &LobuleSpec) -> Result<(), ContractError>` (from `check_voxels`): perfusion with the pressures of `corner.tag` and `centre.tag`, the corner's above the centre's; isotropic (no `k_along`, no `direction`); fields' `dirichlet` on `corner.tag` only (`"field '{id}': boundary '{tag}': the voxel engine takes a concentration where the blood enters a lobule, at '{corner}'"`); no `bile`; cell parameter tables and `replace` over `zonation.map` only (Task 10 reads them); the observation grid is checked by the engine once it has the grid;
  - `pub fn lobule_voxel_study(study: &Study, scene: &Scene, voxel_um: f64) -> Result<LobuleMapping, ContractError>`; `pub struct LobuleMapping { pub study: Study, pub differences: Vec<SetupDifference> }`; `pub struct SetupDifference { pub key: String, pub fem: String, pub voxel: String, pub why: String }`; `pub fn isotropic_study(study: &Study) -> Study` (`k_along` and `direction` removed, `k_across` kept). The mapping refuses with the key and the reason anything without a voxel counterpart (`time.adaptive`, `cells.areas`, a flux boundary, a decay or source, a coefficient table on a field, a Dirichlet on the central tag), drops what only the FEM reads (`mesh`, `solver`, `result.raster`) and lists, in this order, `perfusion` (the anisotropy and its size, 11 %), `mesh` (refinements and wall/interior sizes against the voxel edge), `cells.solver` (the FEM's kernel or engine against the voxel engine's Rodas3), `solver` (the linear tolerance against the voxel engine's own), `result.raster` where given;
  - `pub fn runs_on_voxels(study_path: &Path) -> bool`: a voxels scene, or a study with a `voxel` section.

- [ ] **Step 1: Write the failing tests:** `the_spt_lobule_study_maps_with_its_differences_listed` (`testdata/studies/lobules/spt_batched.study.json` at 5 um: `Ok`; difference keys `["perfusion", "mesh", "cells.solver", "solver"]`; the `perfusion` line's `fem` holds `0.0156` and `0.0175`; the mapped study has `voxel.voxel_um == Some(5.0)`, no `k_along`); `a_lobule_study_with_a_flux_boundary_is_refused_naming_it`; `a_dirichlet_on_the_central_wall_is_refused`; `a_portal_pressure_not_above_the_central_is_refused`; `a_parameter_table_over_another_map_is_refused`; `a_voxels_scene_refuses_voxel_um`; `a_lobules_scene_on_voxels_needs_voxel_um`; `a_study_with_a_voxel_section_runs_on_voxels`; `a_provenance_without_vessels_round_trips`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts lobule voxel_um runs_on_voxels provenance`; Expected: FAIL.
- [ ] **Step 3: Implement**; schemas via `write-schemas`; `docs/contracts.md`: `voxel.voxel_um`, the lobule rules, the mapping and its differences.
- [ ] **Step 4: Run** the tests, `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(contracts): a lobule study on the voxel engine, mapped by one function that lists every difference`.

### Task 9: The voxelized lobule, its walls and its perfusion

**Files:**
- Create: `crates/voxel/src/lobule.rs`, `crates/voxel/tests/lobule.rs`
- Modify: `crates/voxel/Cargo.toml` (`lobules`), `crates/voxel/src/problem.rs` (`bead_tag`, `bead_pa` become `held_tag`, `held`; `wall_faces`; `PerfusionProblem::assemble_lobule`), every reader of `bead_tag`/`bead_pa` (`rg -l "bead_tag|bead_pa" crates`: perfusion CPU and CUDA, `transport/{plan,device_plan}.rs`, `kernels/plan.cu`, `perfusion/balance.rs`, `observe`, `provenance`, `run.rs`, the CLI and its tests), `docs/methods/voxel/geometry.md` (a section "Lobules")
- Test: `crates/voxel/tests/lobule.rs`, `crates/voxel/tests/problem.rs`

**Interfaces:**
- Consumes: Task 7's `Lobules`, `Lobules3d`; Task 8's contract.
- Produces:
  - `pub struct HeldBoundary { pub tag: String, pub pressure_pa: f64, pub inflow: bool }`; `PerfusionProblem { held_tag: Vec<u8> /* 0 free, k: held[k - 1] */, held: Vec<HeldBoundary>, wall_faces: Vec<WallFace> /* sorted by key, empty for vessel sets */, .. }`; `pub struct WallFace { pub key: u64 /* 6 voxel + direction, as bead_link_key */, pub theta: f32 }`. The beads mode fills `held` with `A_terminal`, `P_terminal`, `V_terminal` (inflow, inflow, outflow) and keeps its bits.
  - `pub struct LobuleVoxels { pub grid: Grid, pub fractions: Fractions, pub held_tag: Vec<u8>, pub wall_faces: Vec<WallFace>, pub zonation: Vec<f32> }`; `LobuleVoxels::new(spec: &LobuleSpec, dimension: u8, voxel_um: f64) -> Result<LobuleVoxels, VoxelError>`; `PerfusionProblem::assemble_lobule(voxels: &LobuleVoxels, spec: &LobuleSpec, perfusion: &Perfusion) -> Result<PerfusionProblem, VoxelError>`.

The voxelization:
```text
grid:     min = the geometry's lower corner (2D: z = 0); dims = ceil(extent / h) per axis;
          2D: one voxel, z in [0, h]; 3D: z in [0, ceil(H / h) h]
samples:  a sample is tissue where level_set > 0 (3D: and z <= H); tissue fraction from the
          4^3 samples as Fractions::from_lumen_samples does
held:     a voxel whose centre lies in a vein (wall_distance < 0): held_tag 1 (corner.tag,
          inflow) or 2 (centre.tag, outflow); a vein holding no voxel centre is refused
wall face between a free voxel v (tissue > 0, not held) and a held neighbour w:
          d = the distance from v's centre to the wall along the axis (bisection of the signed
          distance between the two centres to 1e-6 h); theta = max(d / h, 1/8)
          conductance sigma h t_v / theta (in place of the harmonic mean), and in the
          transport D_f = d phi h t_v / theta
zonation: position(centre) per voxel, f32
```

- [ ] **Step 1: Write the failing tests** in `lobule.rs`: `the_2d_lobule_s_tissue_is_its_area_within_half_a_percent` (`testdata/studies/lobules/scene.json` at 5 um: `sum t h^3 / h` within 0.5 % of 227072.43 um^2, the hexagon less the central disc and six thirds of the portal discs); `a_2d_lobule_is_one_voxel_thick`; `the_slab_s_top_voxels_are_partial` (`lobules3d/slab_h75.scene.json` at 10 um: 8 layers, the top layer's free voxels at tissue 0.5); `every_vein_holds_voxels_of_its_tag` (rings 0: 1 central and 6 portal veins each hold at least one voxel centre); `a_vein_without_a_voxel_centre_is_refused_naming_it` (Review Focus 1: 60 um voxels: the message holds `portal`, the vein's centre and `voxel_um 60`); `a_wall_face_carries_the_distance_to_the_wall` (a free voxel whose centre lies 2 um from the central wall along x at h 5: `theta == 0.4` within 1e-6); `the_zonation_of_a_voxel_is_the_position_at_its_centre`; `the_lobule_perfusion_conserves_its_flow` (2D at 5 um, the spt study's pressures, isotropic k 0.0175: the portal inflow equals the central outflow within 1e-9 relative, both > 0). `problem.rs`: the beads' problem hashes unchanged.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test lobule --test problem`; Expected: FAIL.
- [ ] **Step 3: Implement** the rename (every consumer, no alias), the walls in the CPU and device face conductances and the plan's held links, the voxelization.
- [ ] **Step 4: Run** the tests, the whole `-p voxel -p contracts`, `scripts/check.sh --fast`; hu-gpu `perfusion_cuda` and `device_plan` (the held links read `wall_faces`); Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the voxelized lobule, its veins held at their walls`.

### Task 10: Cell parameters per voxel from the zonation

**Files:**
- Modify: `crates/contracts/src/voxel.rs:1276-1283` (tables and `replace` over the lobule's zonation pass; any other map, and any table on a voxels scene, refused), `crates/voxel/src/cells/{model.rs,cpu.rs,gpu.rs,mod.rs}`, `crates/voxel/kernels/cells.cu` (a value per cell for each mapped parameter), `crates/voxel/src/cuda/memory.rs`, `docs/methods/voxel/cells.md`, `docs/contracts.md`
- Test: `crates/voxel/tests/cells.rs`, `crates/voxel/tests/cells_cuda.rs`, `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Consumes: Task 9's `LobuleVoxels::zonation`.
- Produces: `pub enum CellParameterValue { Constant(f64), Mapped { value: Coefficient, replace: Option<Replace> } }`; `CellModel::parameters: Vec<CellParameterValue>`; `CellParameterValue::at(&self, map: f64) -> f64` (the table at the voxel's map value; `replace.value` at it where the value is above `replace.above`: the PDE's element mean is the voxel's own value); `Cells::new(.., map: Option<&[f32]> /* per voxel of the grid */)`, the mapped values per cell in the cells' order (CPU) and per slot (device: `REAL` each, `4` or `8` bytes per voxel per mapped parameter).

- [ ] **Step 1: Write the failing tests:** `a_zonated_parameter_takes_its_table_at_each_voxel` (CPU cells on the 2D lobule at 10 um with the spt study's parameters: `position` equals the voxel's zonation exactly, `protein_ext == 0.1 + 0.9 z` to 1e-15); `replace_takes_its_value_above_the_threshold_per_voxel`; `gpu_double_zonated_cells_equal_the_cpu_to_1e_10` (hu-gpu); contracts: `a_parameter_table_on_a_voxels_scene_is_refused`, `a_zonated_parameter_on_a_lobule_scene_is_accepted`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test cells` and `-p contracts parameter`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** locally and on hu-gpu (`--test cells_cuda`); `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): cell parameters per voxel from the lobule's zonation`.

### Task 11: A lobule run end to end, the CLI and flat stores in the viewer

**Files:**
- Modify: `crates/voxel/src/run.rs` (a lobules scene: `LobuleVoxels` in place of the vessel set; the observation grid checked on its dims), `crates/voxel/src/store/mod.rs` (no `vessels` group without trees; `properties/held_tag` with the attribute `tags`, `properties/zonation`), `crates/voxel/src/provenance/{mod.rs,images.rs}` (no vessels input; infos of `held_tag` and `zonation`), `crates/slidesim/src/main.rs` (`run --engine fem|voxel`, `--voxel-um UM`: a lobule study is mapped by `lobule_voxel_study` and its differences printed before the run), `viewer/voxel/ui/{VoxelApp.vue,VoxelPanel.vue}` and `viewer/voxel/render/engine.ts` (a flat store opens in the slice view; the volume and iso views say they need more than one layer), `scripts/fixture-voxel.ts` (a flat fixture), `docs/usage.md`, `docs/methods/voxel/store.md`, `docs/viewer.md`
- Test: `crates/voxel/tests/lobule.rs`, `crates/voxel/tests/run_cuda.rs`, `crates/slidesim/tests/cli.rs`, `viewer/e2e/voxel-slice.spec.ts`

**Interfaces:**
- Consumes: Tasks 8-10.
- Produces: totals of a lobule run named by its walls (`<id>.inflow.portal_wall`, `<id>.outflow.central_wall`); `slidesim run STUDY --engine voxel --voxel-um UM [--device cpu|cuda]`.

- [ ] **Step 1: Write the failing tests:** `lobule.rs`: `a_2d_spt_lobule_runs_and_balances` (spt_batched mapped at 10 um, 600 s, CPU: every `<id>.residual` at most 1e-12; `S.inflow.portal_wall > 0` and `P.outflow.central_wall > 0` at 600 s; the store has `properties/zonation` and no `vessels`); `a_slab_runs_and_balances` (slab_h75 at 10 um, 300 s); `a_flat_grid_s_levels_stay_one_voxel_thick` (Review Focus 3: the 2D lobule with `voxel.images` at level 2 and `voxel.mri.level` 1: every stored level has z = 1, the MRI image is written). `run_cuda.rs`: `a_2d_lobule_runs_on_cuda_as_on_the_cpu` (double: the fields' amounts bit for bit, the cells within 1e-10; single: balance exact). `cli.rs`: `slidesim_run_engine_voxel_maps_a_lobule_study` (stdout lists the four differences; exit 0; store written). `voxel-slice.spec.ts`: `a_flat_store_opens_in_the_slice_view` (the flat fixture: slice drawn, its pixels the fixture's values; the volume view's notice says one layer).
- [ ] **Step 2: Run** the voxel tests, `source deps/install/native-check/env.sh && cargo nextest run -p slidesim --test cli slidesim_run_engine_voxel`, and `cd viewer && SLIDESIM_VIEWER_PORT=5198 npx playwright test e2e/voxel-slice.spec.ts --workers=2`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests, hu-gpu `-p voxel -p contracts`, `scripts/check.sh --fast`; check the flat store by eye in the voxel viewer (no stretched pixels, legend and units right).
- [ ] **Step 5: Commit** `feat(voxel): lobule studies run on the voxel engine from the CLI, and the viewer shows flat stores`; PR 3: review, fix, full `scripts/check.sh`, PR with the hu-gpu output, CI green, merge.

## PR 4: one study, two engines

### Task 12: The native comparison in 2D, its convergence and its tolerances

**Files:**
- Create: `crates/slidesim/tests/lobule_engines.rs`, `crates/slidesim/tests/common/engines.rs`, `crates/slidesim/examples/lobule_convergence.rs`, `docs/methods/voxel/lobule.md`
- Modify: `zensical.toml` (nav: "The lobule"), `docs/methods/voxel/index.md`, `.config/nextest.toml`

**Interfaces:**
- Consumes: Task 8's `lobule_voxel_study`, `isotropic_study`; Task 11's run.
- Produces: `pub struct EngineTotals { pub times: Vec<f64>, pub amount: BTreeMap<String, Vec<f64>> /* per field and cells.<species>, mM um^2 in 2D */, pub central_outflow: BTreeMap<String, Vec<f64>> /* cumulative, per field */, pub elements: u64, pub wall_s: f64 }`; `fn fem_totals(study: &Study, scene: &Scene) -> EngineTotals` (the FEM's `<f>.amount`, `cells.<s>.amount`, the outflow as the cumulative integral of `-<f>.inflow.central_wall` over the output intervals); `fn voxel_totals(study: &Study, scene: &Scene, voxel_um: f64) -> EngineTotals` (`<f>.amount.blood` and the cells' amounts divided by the voxel edge in 2D, `<f>.outflow.central_wall`); `fn gap(a: &EngineTotals, b: &EngineTotals, key: &str) -> f64` (largest difference over time over the largest of `b`).

- [ ] **Step 1: Write the example** `lobule_convergence --scene 2d --end 1800 --outputs 60`: the isotropic spt_batched (end 1800 s) on the FEM at refinements 0, 1, 2 and on voxels of 10, 5, 2.5, 1.25 um (CPU); prints per quantity each engine's change between successive refinements and the gap between the two finest, with run times, as JSON.
- [ ] **Step 2: Measure** on the workstation within the budget (FEM with MPI at most 4); write the table into `lobule.md`.
- [ ] **Step 3: Rule** from the table: the tolerance of each quantity is 2 x (the voxel's change between its two finest edges + the FEM's between its two finest refinements); the default 2D edge is the coarsest whose blood and cell volumes agree with the FEM's within 1 % and whose totals lie within that tolerance of the finest voxel run. **Finding rule:** a converged gap above 3 x the sum of the two changes is a finding: look in the voxel engine first (walls, held voxels, zonation, splitting), fix the defect in the engine that has it, or name a difference of the model in `lobule.md` and in `SetupDifference` with its size; without a cause, stop for a ruling with the table.
- [ ] **Step 4: Write the failing tests:** `the_lobule_volumes_agree_within_1_percent` (2D, default edge: total blood `sum phi t h^3 / h` against the FEM's `sum phi |cell|`, the cells with `1 - phi` likewise); `the_spt_lobule_agrees_between_the_engines_in_2d` (the default edge against the study's refinement 1, 1800 s: each field's amount, each cell species' amount and each field's central outflow within its measured tolerance, held as constants `LOBULE_2D_TOLERANCE_*` with the table in their doc comment).
- [ ] **Step 5: Run** `source deps/install/native-check/env.sh && taskset -c 0-9 nice -n 10 cargo nextest run -p slidesim --test lobule_engines`; Expected: PASS (each under 60 s; if longer, the test runs in the full tier only, noted in `.config/nextest.toml`).
- [ ] **Step 6: Write** `lobule.md`: the voxelization and the walls, the 2D thickness, the mapping and its differences, the convergence table, the tolerances, the run times of both engines; `scripts/check.sh --fast`.
- [ ] **Step 7: Commit** `test(slidesim): the lobule on both engines in 2D, converged and compared`.

### Task 13: The 3D slab on both engines

**Files:**
- Modify: `crates/slidesim/examples/lobule_convergence.rs` (`--scene slab75`), `crates/slidesim/tests/lobule_engines.rs`, `docs/methods/voxel/lobule.md`

- [ ] **Step 1: Measure** `lobule_convergence --scene slab75 --end 1800`: the FEM at the scene's sizes and at `wall_um`, `interior_um` halved (in memory, no second scene file); voxels of 10, 5, 2.5 um, the 2.5 um run on hu-gpu (CUDA, double). FEM runs on the workstation under `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`.
- [ ] **Step 2: Rule** the default 3D edge and the tolerances by Task 12's rules, the finding rule included.
- [ ] **Step 3: Write the failing tests:** `the_slab_volumes_agree_within_1_percent`; `the_spt_slab_agrees_between_the_engines_in_3d` (constants `LOBULE_3D_TOLERANCE_*`).
- [ ] **Step 4: Run** as Task 12; `scripts/check.sh --fast`, then the full `scripts/check.sh`; Expected: PASS.
- [ ] **Step 5: Commit** `test(slidesim): the 3D slab on both engines, converged and compared`; PR 4: review, fix, PR, CI green, merge.

## PR 5: the browser

### Task 14: The kernel crate and the voxel engine without native code

**Files:**
- Create: `crates/kernel/{Cargo.toml,src/lib.rs}` (moved from `crates/cells/src/kernel.rs`: `KernelLayout` and the `slidesim_kernel` imports), `crates/voxel/src/cells/kernel.rs`
- Modify: `crates/cells/src/{kernel.rs,lib.rs}` and `crates/cells/Cargo.toml` (use `kernel`), `crates/voxel/Cargo.toml` (`[features] default = ["native"]`: `native` holds `cudarc` and the host integrator's C compile; `kernel` always), `crates/voxel/src/cells/coupling.rs` (`couple` split into `prepare`, integrate, `close`), `crates/voxel/src/{cuda/mod.rs,device.rs}` (without `native`: `Device::Cuda` refused naming the build), `scripts/check.sh` (`cargo check -p voxel --no-default-features --target wasm32-wasip1`), `scripts/tests/voxel_deps.sh`

**Interfaces:**
- Produces: `coupling::prepare<R: CellReal>(model, voxel, cell: &CellState<R>, scratch: &mut CellScratch<R>)`, `coupling::close<R: CellReal>(model, voxel, cell: CellState<R>, scratch: &CellScratch<R>, integrated: Integrated) -> Coupled` (`couple` = prepare, `HostIntegrator::integrate`, close: its bits unchanged); `KernelCells::step(&mut self, t0: f64, t1: f64, transports: &mut [(&str, &mut Transport)]) -> Result<CellStats, VoxelError>` (wasm only: prepare every cell, one `advance` of all points, close every cell); the voxel kernel of a model is compiled without driven species.

- [ ] **Step 1: Write the failing check:** `cargo check -p voxel --no-default-features --target wasm32-wasip1` (fails today on `cudarc` and the host compile); test `couple_is_prepare_integrate_close` (cells.rs: bits of both against the previous `couple` on the gadoxetate and SPT voxels).
- [ ] **Step 2: Run** them; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `-p voxel -p contracts -p cells -p kernel`, `scripts/tests/voxel_deps.sh`, the wasm check, `scripts/check.sh --fast`; hu-gpu `-p voxel -p contracts`; Expected: PASS.
- [ ] **Step 5: Commit** `refactor(voxel): the cells on sbmlsim-core's batched kernel where there is no native code`.

### Task 15: A run stepped by output times, into a store in memory

**Files:**
- Modify: `crates/voxel/src/run.rs` (`run` becomes `Simulation::new`, a loop of `next_output`, `finish`), `crates/voxel/src/run/output.rs` (`Writer::inline`), `crates/voxel/src/store/mod.rs` (`Store::create_in` over any zarrs storage, `inputs/` as raw keys), `crates/slidesim/src/main.rs`
- Test: `crates/voxel/tests/store.rs`, `crates/voxel/tests/lobule.rs`

**Interfaces:**
- Produces: `pub struct RunInputs { pub study: Study, pub scene: Scene, pub study_dir: Option<PathBuf>, pub files: BTreeMap<String, Vec<u8>> /* the study, scene and model bytes by name */, pub kernel: Option<kernel::KernelLayout> }`; `pub enum Threads { Count(usize), Caller }` in `RunOptions`; `Simulation::new(inputs: RunInputs, storage: Arc<dyn zarrs::storage::ReadableWritableListableStorageTraits>, options: RunOptions) -> Result<Simulation, VoxelError>`, `Simulation::next_output(&mut self) -> Result<Option<usize>, VoxelError>`, `Simulation::time(&self) -> f64`, `Simulation::finish(self) -> Result<VoxelSummary, VoxelError>`; `Store::create_in(storage, grid, meta, inputs)`; `Writer::inline(store: Store) -> Writer` (writes on the calling thread).

- [ ] **Step 1: Write the failing tests:** `a_simulation_stepped_by_outputs_writes_the_store_run_writes` (2D lobule at 10 um, 600 s, CPU: every array's bytes equal; `zarr.json` equal but `runtimes`, `infrastructure`, `run`); `a_store_in_memory_holds_the_keys_of_one_on_disk` (`MemoryStore` against `FilesystemStore`: same keys, same bytes); `the_inline_writer_writes_what_the_threads_write`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test store --test lobule`; Expected: FAIL.
- [ ] **Step 3: Implement**; the CLI runs through `Simulation`.
- [ ] **Step 4: Run** the whole `-p voxel -p contracts`, the CLI tests, `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `refactor(voxel): a run stepped by its output times, its store on any zarr storage`.

### Task 16: voxel.wasm, its glue and its host tests

**Files:**
- Create: `crates/voxel-wasm/{Cargo.toml,build.rs,src/lib.rs}` (excluded from the workspace, its own lock, as `slidesim-wasm`), `wasm/js/voxel.mjs`, `wasm/js/test/voxel.test.mjs`, `wasm/host/tests/voxel.rs`
- Modify: `Cargo.toml` (`exclude`), `scripts/wasm/build.sh` (`target/wasm/voxel.wasm`; `CC_wasm32_wasip1` from wasi-sdk for zstd; `KERNELS` gets `spt_liver_cell.xml:` without driven species into `kernels/spt_liver_cell.voxel/`), `scripts/wasm/bundle.sh` (voxel.wasm, voxel.mjs), `wasm/js/slidesim.d.ts`, `wasm/js/package.json` (test list), `docs/demo.md` ("The API under it"), `docs/development.md`

**Interfaces:**
- Consumes: Tasks 14-15.
- Produces: exports `voxel_alloc(len) -> ptr`, `voxel_free(ptr, len)`, `voxel_map(ptr, len) -> ptr` (`{"study", "scene", "voxel_um"}` to `{"study", "differences"}`, the JSON of `lobule_voxel_study`), `voxel_create(ptr, len) -> i32` (`{"study", "scene", "sbml", "kernel"}`, the mapped study), `voxel_next_output(h) -> i32`, `voxel_time(h) -> f64`, `voxel_get(h, key_ptr, key_len) -> ptr` with `voxel_len() -> u32` (the bytes of a store key, null for none), `voxel_error_ptr()`, `voxel_error_len()`, `voxel_destroy(h)`; imports `slidesim_kernel.{init,advance,assign}` (the pool binds them as for `slidesim.wasm`); memory imported, maximum 4 GiB. JS: `createVoxelSimulation({ module, compiler, mathlib, sbml, scene, study, voxelUm, pool })` resolving to `{ differences, nextOutput(), time(), readable(): AsyncReadable, voxels, voxelUm, destroy() }`.

- [ ] **Step 1: Write the failing tests:** `wasm/host/tests/voxel.rs`: `a_voxel_run_without_cells_has_the_native_bits_in_wasm` (the 2D lobule at 5 um, S and P without cells, 600 s: every array of the in-memory store equal bit for bit to the native CLI's store); `the_voxel_spt_run_agrees_with_native_within_1e_4` (cells on the kernel against native Rodas3: each total within 1e-4 of its largest value); `the_lobule_runs_fit_in_4_gib` (2D rings 0, 1, 2 and the 75 um slab at their default edges, 1800 s: peak memory below 4 GiB; the 150 um slab measured and its peak recorded in the test's doc comment). `voxel.test.mjs`: `createVoxelSimulation runs the 2D lobule and zarrita opens its store` (root `zarr.json`, a field's brick at the last output).
- [ ] **Step 2: Run** `scripts/wasm/build.sh`, `CARGO_TARGET_DIR=target/wasm/host cargo test --manifest-path wasm/host/Cargo.toml --test voxel`, `npm test --prefix wasm/js`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them and the existing host and Node tests (`slidesim.wasm` unchanged), `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(wasm): the voxel engine in the browser, its store in memory`.

### Task 17: The app with FEM, Voxel and Both

**Files:**
- Create: `docs/demo/lobule/voxel-worker.mjs`, `viewer/voxel/store/worker-store.ts` (an `AsyncReadable` that asks the voxel worker for each key), `viewer/src/ui/EngineTotals.vue`, `viewer/src/ui/SetupDifferences.vue`, `viewer/e2e/live-engines.spec.ts`
- Modify: `viewer/src/live/study.ts` (`Engine = 'fem' | 'voxel' | 'both'`, `VOXEL_UM: Record<SceneId, number>` from Tasks 12-13, the memory of each scene on voxels), `viewer/src/live/run.ts` (the voxel worker; with Both, the cores split, the FEM taking the odd one), `viewer/src/ui/{LivePanel.vue,LiveViewer.vue}` (the engine control; side by side with one time bar at the latest output both reached; each panel's size and run time), `viewer/voxel/ui/VoxelPanel.vue` (a live store), `docs/demo/lobule/index.html`, `docs/demo.md`, `scripts/wasm/bundle.sh`

**Interfaces:**
- Consumes: Task 16's `createVoxelSimulation`, `voxel_map`; Task 11's flat stores in the viewer.
- Produces: URL parameter `?engine=fem|voxel|both` (default `fem`); the voxel panel is the voxel viewer's slice view for the 2D lobule and its volume view for a slab; the panel labels `N triangles` or `N tetrahedra`, `N voxels of h µm`, `run time m:ss`, the cores each engine had; the totals plot: each quantity of `EngineTotals`' keys for both engines (the voxel amounts per unit thickness in 2D, divided by the edge) and their difference `(voxel - FEM) / max |FEM|`; the differences list beside the results (the mapping's `SetupDifference`s; with Both the FEM runs `isotropic_study` and the list says so, FEM alone keeps the study's anisotropic perfusion).

- [ ] **Step 1: Write the failing tests** in `live-engines.spec.ts` (the bundled site, as `live.spec.ts` serves it): `the_engine_choice_offers_fem_voxel_and_both`; `voxel_runs_the_2d_lobule_in_the_slice_view`; `both_runs_side_by_side_on_one_time_bar` (stepping the bar moves both panels to the same time); `the_totals_plot_shows_both_engines_and_their_difference`; `every_setup_difference_is_listed_beside_the_results` (texts hold `isotropic`, `0.0156` and the voxel edge); `each_panel_names_its_size_and_run_time`; `a_scene_too_large_for_voxels_says_why` (the 150 um slab if Task 16 measured it past 4 GiB, else it runs); `without_isolation_the_voxel_run_says_it_runs_on_one_thread` (Review Focus 5).
- [ ] **Step 2: Run** `scripts/wasm/build.sh --browser`, then `cd viewer && SLIDESIM_VIEWER_PORT=5198 npx playwright test e2e/live-engines.spec.ts --workers=2`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the spec, `live.spec.ts` and `site.spec.ts` (the FEM-only demo unchanged), `npm test --prefix viewer`, `scripts/check.sh --fast`; check every layout by screenshot at 1400 and 900 px wide, light and dark (aligned panels, no clipped labels, the plot's legend readable).
- [ ] **Step 5: Commit** `feat(demo): the lobule on FEM, voxels or both, side by side`; PR 5: review, fix, full `scripts/check.sh`, PR with the hu-gpu output, CI green, merge.

## PR 6: the TPM models

### Task 18: Cell variants of the TPM models in pkdb_models

**Files (repo `~/git/pkdb_models`, its own branch and PR):**
- Modify: `pkdb_models/tpm/icg/models/{model_liver.py,factory.py}`, `pkdb_models/tpm/iri/models/{iri_liver.py,factory.py}`, `pkdb_models/tpm/acetaminophen/models/{apap_liver_minimal.py,factory.py}`, `pkdb_models/tpm/fat/models/{model_droplets_spt_liver.py,model_droplets_iri_liver.py,factory.py}`, `pkdb_models/tpm/tumor_growth/models/{tumor_growth_liver.py,factory.py}`, their tests

**Interfaces:**
- Produces: per model `build_model(cell_variant: bool = False)` as `spt/models/spt_liver.py` has it: sid `<mid>_cell`, no `comp` ports, no `distrib` draws (a constant in their place, named in the notes), each zonated enzyme amount (for example APAP's `CYP2E1`) a parameter `<enzyme>_ext` the study sets per element; each factory writes the variant beside the model.

- [ ] **Step 1: Write the failing tests** in pkdb_models: per model `test_<mid>_cell_has_no_comp_and_no_distrib` (the SBML has neither package; every species of the external compartment is a species, every zonated enzyme a parameter).
- [ ] **Step 2: Run** `uv run pytest -q pkdb_models/tpm -k cell`; Expected: FAIL.
- [ ] **Step 3: Implement**, following `spt_liver.py`'s `cell_variant`.
- [ ] **Step 4: Run** the tests and the repo's checks; release pkdb_models by its documented release process (the user's step where it asks for one).
- [ ] **Step 5: Commit** in pkdb_models `feat(tpm): cell variants of the icg, iri, apap, fat and tumor growth models`.

### Task 19: The TPM studies, their refusals and the extended paths

**Files:**
- Create: `scripts/models/tpm_cell_models.py` (writes `testdata/models/<mid>_cell.xml` from the released pkdb_models, `uv run --with pkdb_models==<version>`), `scripts/tests/tpm_models_current.sh` (the files equal a fresh generation, as `bile_variant_current.sh`), `testdata/studies/lobules/tpm/<mid>.study.json` per model (scene `../scene.json`, rings 0, 2D, 1800 s, outputs every 300 s, every species of the external compartment linked to a field with its portal concentration, zonated parameters over `zonation`)
- Modify: `scripts/check.sh` (the generator check), the voxel engine's load where a refusal is a limit of ours (Step 3)
- Test: `crates/voxel/tests/tpm.rs`

- [ ] **Step 1: Write the failing tests:** `every_tpm_study_runs_on_the_voxel_engine_or_is_refused_as_listed` (per model: a 2D lobule run at the default edge to 300 s, or the refusal whose message equals the one recorded for it in `docs/methods/voxel/lobule.md`'s table).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test tpm`, and each study on the FEM (`slidesim run`); Expected: FAIL (no models).
- [ ] **Step 3: Classify** each refusal of either engine: by design (events, delays, algebraic rules on the batched and wasm paths; rates not homogeneous of degree 1 in the voxel load check) goes into the table with its message; a limit of ours (several species, a parameter map, a compartment the voxel does not size) is extended in the path that refuses, with its own test. **Stop rule:** an extension past about 300 lines or into the contract stops for a ruling naming the model and the limit.
- [ ] **Step 4: Run** the tests, `scripts/tests/tpm_models_current.sh`, `scripts/check.sh --fast`; hu-gpu `-p voxel -p contracts` where Step 3 touched the cells; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the TPM models in lobule studies, every refusal listed`.

### Task 20: The TPM models on both engines

**Files:**
- Modify: `crates/slidesim/tests/lobule_engines.rs` (a case per model), `docs/methods/voxel/lobule.md` (a section "The TPM models": per model its links, the results of both engines, the gaps, the refusals)

- [ ] **Step 1: Write the failing tests:** `the_<mid>_lobule_agrees_between_the_engines` per model that runs on both (1800 s: each field's amount and central outflow within Task 12's 2D tolerances for that kind of quantity; a model whose gap exceeds them is a finding under Task 12's finding rule).
- [ ] **Step 2: Run** `source deps/install/native-check/env.sh && taskset -c 0-9 nice -n 10 cargo nextest run -p slidesim --test lobule_engines`; Expected: FAIL until the models are in.
- [ ] **Step 3: Implement** the cases, and fix or name every finding.
- [ ] **Step 4: Run** them, `scripts/check.sh --fast`, then the full `scripts/check.sh`; Expected: PASS.
- [ ] **Step 5: Commit** `test(slidesim): the TPM models on both engines`; PR 6: review, fix, PR, CI green, merge.
