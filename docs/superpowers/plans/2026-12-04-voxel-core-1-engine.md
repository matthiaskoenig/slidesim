# Voxel core, plan 1 of 5: the engine (grid, trees, perfusion, transport, result/3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `slidesim run` on a voxel study computes steady perfusion through the vessel trees and the tissue and the transport of one blood-borne field on a regular voxel grid, on the CPU (reference) and on one NVIDIA GPU, and writes a `result/3` store with 3D pyramids.

**Architecture:** A new PETSc-free crate `crates/voxel`. Vessel trees become graphs of (segment, voxel) pieces; terminals couple to the tissue as star-shaped wells (beads mode: Dirichlet balls as the FEM). Perfusion: double PCG preconditioned by an exact tree solve and a geometric multigrid on the tissue. Transport: explicit conservative finite volumes with face-level multirate stepping. Every kernel has a Rust CPU reference (f64, rayon) and a CUDA C version (float or double) driven by `cudarc` and NVRTC.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` (driver, NVRTC, dynamic loading), CUDA C kernels, rayon, zarrs 0.23 (filesystem, zstd, sharding), arrow (via `crates/vessels`), serde/schemars contracts.

**Spec:** `docs/superpowers/specs/2026-12-04-voxel-core-design.md` (and its roadmap `2026-12-04-voxel-gpu-roadmap.md`). Read both before any task.

## The five plans of project 1

1. **This plan:** engine without cells or observation. PR A = Tasks 1-8, PR B = Tasks 9-12.
2. `2026-12-04-voxel-core-2-sbmlsim-cuda.md`: the sbmlsim-core `cuda` target and its release. Independent of this plan; runs in parallel.
3. Cells coupling (Strang, closed voxel, float conservation projection), MRI and CT observation, region curves. Written when plans 1 and 2 are merged, against their real interfaces.
4. Viewer: 3D brick renderer for `result/3`. Written when plan 1's store has landed.
5. The 20 um windows nested one way in a coarse run (cut-end pressures and inflow from the coarse result), validation against the FEM, performance runs, docs example and data release.

## Global Constraints

- New crate `crates/voxel`, no dependency on `petsc`, `ceed`, `pde`, `cells` or `parallel`. It may depend on `contracts`, `vessels`, rayon, `cudarc`, zarrs, serde, thiserror.
- `cudarc` latest release, features `driver`, `nvrtc`, `dynamic-loading` and the CUDA version feature for hu-gpu's toolkit 12.0 (`cuda-12000`; check the feature names against the release's docs). No CUDA toolkit at build time; the crate builds and its CPU tests run on machines without NVIDIA.
- Kernels are plain CUDA C in `crates/voxel/kernels/*.cu`, embedded with `include_str!`, compiled with NVRTC at run time with `-DREAL=float` or `-DREAL=double`, PTX cached under `$XDG_CACHE_HOME/slidesim/nvrtc/<sha256 of source and options>.ptx`. No CUDA-only libraries (cuBLAS, CUB, Thrust) inside kernels.
- GPU tests: a test that needs CUDA calls `voxel::testing::cuda_or_skip()`, which returns `None` and prints `SKIP: no CUDA device` when no device opens, and panics instead when `SLIDESIM_REQUIRE_CUDA=1`. hu-gpu runs `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel` before each PR; the output goes into the PR description.
- CPU reference: always f64. GPU: `Precision::Single` (default) or `Precision::Double`; sums of amounts and balances always f64.
- Determinism: no float atomics; reductions in a fixed tree order; two runs of the same build on the same device give the same bits.
- Units: um, s, Pa, mM; flows um^3/s; amounts mM um^3 (as the FEM).
- The FEM path is untouched; it keeps `result/2`.
- Repo rules: `scripts/check.sh --fast` per task, `scripts/check.sh` before each PR (fmt, `comment_width.py`, clippy `-D warnings`, nextest, doctests, rustdoc `-D warnings`). A test using more than one thread needs an entry in `.config/nextest.toml` (default and ci lists; `scripts/tests/nextest_config.py` checks). Long descriptive snake_case test names. Doc comments on every public item, prose style of the repo. No em dash anywhere. No agent attribution in commits or PRs.
- Heavy runs on hu-gpu (`ssh hu-gpu`, `source ~/.cargo/env`, shared machine: `nice`, a core subset, at most one GPU unless free).
- Work in a worktree under `/datam2/worktrees/` on branch `feat/voxel-engine`, branched from `docs/voxel-gpu-roadmap` so the spec and plans land with PR A.

## Review Focus

1. A vessel set larger than the grid box: segments are clipped to the box, a terminal outside the box is an error naming the tree and the point (Task 2).
2. `bounds_um` not a multiple of `voxel_um`: an error naming both numbers, never a silent rounding (Task 1).
3. A terminal ball that reaches the box faces or fully-lumen voxels: weights renormalised over its valid tissue voxels; a ball with no valid voxel is an error naming the terminal (Task 4).
4. Overlapping terminal balls (two terminals within one ball radius): both couple, flows add, mass balance holds (Task 4 and Task 10).
5. A grid that does not fit the GPU: the memory need is computed before any allocation and the run stops with `VoxelError::Memory { needed, free }` (Task 7).

---

### Task 1: Crate, grid and the voxel study contract

**Files:**
- Create: `crates/voxel/Cargo.toml`, `crates/voxel/src/lib.rs`, `crates/voxel/src/error.rs`, `crates/voxel/src/grid.rs`, `crates/voxel/tests/grid.rs`
- Modify: `crates/contracts/src/scene.rs` (new `MeshSource::Voxels`), `crates/contracts/src/study.rs` (new `Study.voxel`), `crates/contracts/tests/contracts.rs`, `schemas/scene-1.schema.json`, `schemas/study-1.schema.json` (regenerated by `cargo run -p contracts --example write-schemas`)
- Create: `testdata/studies/voxels/vessels_10_ged_beads.study.json`, `.scene.json`; `testdata/studies/voxels/vessels_10_ged_trees.study.json`, `.scene.json`

**Interfaces:**
- Produces:
  - `voxel::Grid { pub min_um: [f64; 3], pub voxel_um: f64, pub dims: [usize; 3] }` with `Grid::new(bounds_um: [[f64; 3]; 2], voxel_um: f64) -> Result<Grid, VoxelError>`, `len()`, `index([usize; 3]) -> usize` (x fastest: `i + nx (j + ny k)`), `ijk(usize) -> [usize; 3]`, `centre_um([usize; 3]) -> [f64; 3]`, `voxel_of([f64; 3]) -> Option<[usize; 3]>`, `voxel_volume_um3() -> f64`.
  - `voxel::VoxelError` (thiserror): `Grid(String)`, `Vessels(#[from] vessels::VesselError)`, `Topology { tree: TreeId, message: String }`, `Terminal { tree: TreeId, at_um: [f64; 3], message: String }`, `Levels { cells: usize, needed: u32, cap: u32 }`, `Memory { needed: u64, free: u64 }`, `Cuda(String)`, `Store(String)`, `Solver(String)`, `Contract(#[from] contracts::ContractError)`.
  - `contracts::VoxelSpec` (scene, `format: "voxels"`): `path: PathBuf` (vessel set dir), `bounds_um: [[f64; 3]; 2]`, `voxel_um: f64`, `terminals: VoxelTerminals` (`"beads"` | `"trees"`), `bead_um: Option<f64>` (beads mode, bead radius = max(bead_um, terminal radius)), `terminal_ball_um: Option<f64>` (trees mode), `carve_lumen: bool` (default true in trees mode, must be false in beads mode).
  - `contracts::VoxelOptions` (study, key `voxel`, optional): `precision: "single" | "double"` (default single), `levels_max: u32` (default 24), `cfl: f64` (default 0.45), `inflow: Vec<Inflow { tag: String, field: String, points: Vec<[f64; 2]> }>` (time s, concentration mM, piecewise linear, constant after the last point), `full_resolution_times: Option<Vec<f64>>`, `curve_dt: f64` (default 1.0).
  - Tags: beads mode `A_terminal`, `P_terminal`, `V_terminal` (as the FEM); trees mode `A_root`, `P_root`, `V_root`. Pressures come from `study.perfusion.boundaries` by tag; in trees mode `A_root` and `P_root` default to the root node pressure of the Arrow files, `V_root` is required. Inflow concentration: an `inflow` entry for the tag wins over a constant `dirichlet` boundary of the field on that tag.

- [ ] **Step 1: Write failing tests** in `crates/voxel/tests/grid.rs`:
  - `index_and_ijk_are_inverse_with_x_fastest`: `Grid::new([[0.,0.,0.],[400.,300.,200.]], 100.)` has dims `[4,3,2]`, `index([1,2,1]) == 1 + 4*(2 + 3*1)`, `ijk` round-trips every index.
  - `centre_of_a_voxel_is_its_middle`: `centre_um([0,0,0]) == [50.,50.,50.]`.
  - `bounds_not_a_multiple_of_the_voxel_size_are_refused`: `Grid::new([[0.,0.,0.],[250.,300.,200.]], 100.)` is `Err(VoxelError::Grid(m))` with `m` containing `"250"` and `"100"`.
  - `a_point_on_the_upper_face_is_outside`: `voxel_of([400.,0.,0.]) == None`, `voxel_of([399.9,0.,0.]) == Some([3,0,0])`.
  In `crates/contracts/tests/contracts.rs`: `voxel_studies_in_testdata_load` (both new studies load with `Study::load` and their scenes with `Scene::load`), `beads_mode_refuses_carving_the_lumen`, `trees_mode_needs_a_v_root_pressure`, `fem_run_refuses_a_voxel_scene_and_voxel_options` (a study with `voxel` options on a `lobules` scene is an error naming `voxel`).
- [ ] **Step 2: Run** `cargo nextest run -p voxel -p contracts`; expect compile failures / FAIL.
- [ ] **Step 3: Implement** the crate skeleton, `Grid`, `VoxelError`, the contract types, their checks in `Study::load` / scene validation (voxels only for `dimension: 3`), and the four testdata files. The beads study copies `vessels_10_ged` physics exactly (bounds `[[0,0,0],[100000,100000,20000]]`, `voxel_um 400`, `bead_um 1200`, viscosity `0.0024`, `k_across 107.4`, pressures A 939.7, P 1113.9, V 540.4 Pa, field `ged` diffusion 300, porosity 0.15, advection, initial 0.5, Dirichlet 0.5 on A/P terminals, end 300, outputs `[0,5,15,30,60,120,300]`), no cells yet (plan 3 adds them). The trees study uses the same set with `terminal_ball_um 1200`, `V_root` 540.4 Pa.
- [ ] **Step 4: Regenerate schemas** with `cargo run -p contracts --example write-schemas`; run the tests; expect PASS (including the stale-schema test).
- [ ] **Step 5: Commit** `feat(voxel): crate, grid and the voxel study contract`.

### Task 2: Vessel graph: tree topology and rasterization into pieces

**Files:**
- Create: `crates/voxel/src/graph.rs`, `crates/voxel/src/clip.rs`, `crates/voxel/tests/graph.rs`

**Interfaces:**
- Consumes: `vessels::{VesselTrees, RawTree, RawSegment, RawTerminal, TreeId, radius_um}` (coordinates mm, volumes litres; convert with `VOLUME_UNIT_MM3`, 1000 um/mm).
- Produces:
  - `voxel::clip::Piece { pub voxel: u32, pub t0: f64, pub t1: f64 }`, `voxel::clip::clip_segment(grid: &Grid, a_um: [f64; 3], b_um: [f64; 3]) -> Vec<Piece>` (Amanatides-Woo traversal; the part outside the box is dropped; pieces in order from a to b), `pub const MIN_PIECE_OVER_VOXEL: f64 = 0.25`.
  - `voxel::VesselGraph { pub nodes: Vec<Node>, pub edges: Vec<Edge>, pub roots: Vec<Root>, pub terminals: Vec<GraphTerminal> }`, `VesselGraph::rasterize(raw: &VesselTrees, grid: &Grid, viscosity_pa_s: f64) -> Result<VesselGraph, VoxelError>` (trees A, P, V; B ignored).
  - `Node { pub tree: TreeId, pub voxel: u32, pub centre_um: [f64; 3], pub length_um: f64, pub radius_um: f64, pub volume_um3: f64 }`; `Edge { pub a: u32, pub b: u32, pub conductance: f64 }` (um^3/(s Pa)); `Root { pub tree: TreeId, pub node: u32, pub pressure_pa: Option<f64> }`; `GraphTerminal { pub tree: TreeId, pub node: u32, pub at_um: [f64; 3], pub radius_um: f64, pub pressure_pa: Option<f64>, pub flow_um3_per_s: Option<f64> }`.

Rules the tests pin:
- Topology from the segment end points (exact bit match of the mm coordinates, as `read.rs` keys node pressures); the root is `RawTree::root`; every segment must be reachable from the root, a cycle or a dangling segment is `VoxelError::Topology` naming the tree.
- Radius: `radius_mm` when present, else `radius_um(volume_l, length_mm)`.
- Pieces shorter than `MIN_PIECE_OVER_VOXEL * voxel_um` merge into the neighbouring piece of the same segment (the longer neighbour); the merged node keeps the summed length and sits in the voxel of its midpoint. A whole segment shorter than that stays one node.
- Node volume `pi r^2 L`. Edge conductance between consecutive pieces: series of the two half pieces, `1/G = 8 mu / pi * (L_a / (2 r_a^4) + L_b / (2 r_b^4))`; the same formula across a bifurcation (parent's last piece to each child's first piece).
- A terminal of `T.arrow` maps to the last piece of the segment ending at its point; a terminal outside the box is `VoxelError::Terminal`.

- [ ] **Step 1: Write failing tests** in `crates/voxel/tests/graph.rs` (fixture sets via `vessels::fixture::write_fixture` into a temp dir under `/datam2/tmp` or the target dir, and hand-built `VesselTrees` for single segments):
  - `a_diagonal_segment_keeps_its_true_length`: a segment from `[10,10,10]` to `[390,390,390]` um on a 100 um grid: sum of piece lengths equals `|b - a|` to 1e-12 relative, and so does the series resistance `sum 8 mu L / (pi r^4)` equal Poiseuille of the full length.
  - `slivers_merge_into_their_neighbour`: a segment crossing a voxel corner gives no node shorter than `0.25 * voxel_um` unless the segment is shorter.
  - `each_tree_is_a_tree`: on a fixture set, per tree `edges == nodes - 1` and every node is reachable from its root.
  - `bifurcations_link_parent_to_children`: a hand-built Y gives the parent's last node degree 3.
  - `a_segment_leaving_the_box_is_clipped` and `a_terminal_outside_the_box_is_an_error_naming_it` (Review Focus 1).
  - `a_cycle_is_a_topology_error_naming_the_tree`.
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test graph`; expect FAIL.
- [ ] **Step 3: Implement** `clip_segment` and `VesselGraph::rasterize`.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): vessel trees as graphs of voxel pieces`.

### Task 3: Volume fractions

**Files:**
- Create: `crates/voxel/src/fractions.rs`, `crates/voxel/tests/fractions.rs`

**Interfaces:**
- Consumes: `vessels::Capsule { a, b, r }` (um), built from the raw segments of A, P, V.
- Produces: `voxel::Fractions { pub lumen: Vec<f32>, pub tissue: Vec<f32> }` (`tissue = 1 - lumen`; with `carve_lumen: false` lumen is 0 everywhere), `voxel::fractions::lumen_fraction(grid: &Grid, capsules: &[Capsule]) -> Vec<f32>`, `pub const SAMPLES_PER_AXIS: usize = 4` (stratified samples per voxel axis, as `porosity.rs`). Only voxels within a capsule's bounding box are sampled (rstar or per-capsule box walk, rayon over capsules into a per-voxel max-merge of sample bitmasks so overlapping capsules are not counted twice).

- [ ] **Step 1: Write failing tests:** `a_cylinder_along_x_has_its_volume` (r = 300 um, L = 2000 um, 100 um voxels: `sum lumen * V_voxel` within 1 % of `pi r^2 L` plus the caps); `overlapping_capsules_are_counted_once` (two identical capsules give the same fractions as one); `fractions_are_between_zero_and_one`.
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): lumen and tissue volume fractions`.

### Task 4: The perfusion problem: faces, beads, wells, roots

**Files:**
- Create: `crates/voxel/src/problem.rs`, `crates/voxel/tests/problem.rs`

**Interfaces:**
- Consumes: `Grid`, `VesselGraph`, `Fractions`, `contracts::{VoxelSpec, Perfusion}`, `vessels::VesselTrees`.
- Produces:
  - `voxel::PerfusionProblem { pub grid: Grid, pub face_g: [Vec<f64>; 3], pub fixed_pa: Vec<f64>, pub bead_tag: Vec<u8>, pub wells: Vec<Well>, pub graph: VesselGraph, pub root_pa: Vec<f64>, pub fractions: Fractions }`, built by `PerfusionProblem::assemble(spec: &VoxelSpec, perfusion: &Perfusion, raw: &VesselTrees) -> Result<PerfusionProblem, VoxelError>`.
  - `face_g[d][i]`: conductance of the face between voxel `i` and its `+d` neighbour, `sigma * A / dx * hmean(tissue_i, tissue_j)` with `sigma = k_across / viscosity`, `A = dx^2`; 0 on the upper box face and where either side has tissue 0.
  - `fixed_pa[i]`: NaN for free voxels, the tag's pressure for bead voxels (beads mode: voxel centre within `max(bead_um, terminal radius)` of a terminal point); `bead_tag[i]`: 0 none, 1 A, 2 P, 3 V.
  - `Well { pub terminal: u32, pub node: u32, pub voxels: Vec<u32>, pub g: Vec<f64> }` (trees mode): node coupled to each voxel of its ball with `g_i = G w_i`, `w_i` = (ball overlap by 4^3 samples) x tissue fraction, normalised to sum 1 over the ball (Review Focus 3).
  - `voxel::problem::well_conductance(sigma: f64, r_w: f64, ball_r: f64) -> Result<f64, VoxelError>` = `4 pi sigma / (1/r_w - 6/(5 ball_r))`, an error when `ball_r < 2 r_w`. Derivation (for the doc comment): a source spread uniformly over a ball of radius R has a mean pressure over the ball equal to the exterior point-source solution at `r_e = 5R/6`; the node pressure is the pressure at the lumen radius `r_w`.
  - `root_pa`: per root, the study's `*_root` pressure or the Arrow root node pressure.

- [ ] **Step 1: Write failing tests:** `well_conductance_matches_the_formula_and_refuses_small_balls`; `ball_weights_sum_to_one_and_skip_lumen_voxels`; `a_ball_reaching_the_box_face_renormalises_its_weights`; `a_ball_without_tissue_is_an_error_naming_the_terminal` (Review Focus 3); `bead_voxels_fill_the_bead_volume` (count x voxel volume within 5 % of `4/3 pi R^3` at R = 6 voxels); `faces_into_full_lumen_voxels_are_closed`; `overlapping_balls_both_couple` (Review Focus 4: two terminals 1 voxel apart, both wells list the shared voxels).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement** `assemble` and `well_conductance`.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): assemble the perfusion problem of beads and trees modes`.

### Task 5: Perfusion solver on the CPU

**Files:**
- Create: `crates/voxel/src/device.rs`, `crates/voxel/src/perfusion/mod.rs`, `crates/voxel/src/perfusion/multigrid.rs`, `crates/voxel/src/perfusion/tree.rs`, `crates/voxel/src/perfusion/cpu.rs`, `crates/voxel/tests/perfusion.rs`
- Modify: `.config/nextest.toml` (threads-required for the multi-threaded tests)

**Interfaces:**
- Produces:
  - `voxel::Device` enum: `Cpu { threads: usize }`, `Cuda(CudaDevice)` (the variant is added in Task 7; here only `Cpu`), and `voxel::Precision { Single, Double }`.
  - `voxel::perfusion::solve(problem: &PerfusionProblem, device: &Device, precision: Precision, rtol: f64) -> Result<PerfusionSolution, VoxelError>`.
  - `PerfusionSolution { pub tissue_pa: Vec<f64>, pub node_pa: Vec<f64>, pub face_flux: [Vec<f64>; 3], pub edge_flow: Vec<f64>, pub well_flow: Vec<Vec<f64>>, pub bead_flow: Vec<f64>, pub root_flow: Vec<f64>, pub terminal_flow: Vec<f64>, pub iterations: u32, pub residual: f64, pub imbalance: f64 }` (flows um^3/s, `face_flux[d][i]` positive in `+d`, `well_flow[w][k]` from the node into voxel `wells[w].voxels[k]`, `bead_flow` per bead tag 1-3 out of the beads into the tissue).
  - `voxel::perfusion::tree::TreeSolver::new(graph: &VesselGraph, wells: &[Well], root_pa: &[f64])` with `solve(&self, rhs_nodes: &[f64], tissue_pa_at_wells: &[Vec<f64>]) -> Vec<f64>` (exact O(n) leaf-to-root elimination, double, host).

Algorithm (the parts the signature does not fix):
- Unknowns: free tissue voxels and all graph nodes; bead voxels and roots are Dirichlet, eliminated into the right-hand side. Inactive voxels (tissue 0, padding) are identity rows.
- Outer PCG in f64 to `rtol` relative residual. Preconditioner, symmetric block Gauss-Seidel: tree solve with the current tissue pressures, tissue V-cycle on the residual with the node pressures fixed, tree solve again.
- Tissue V-cycle: cell-centred, grid padded to a multiple of `2^levels` with inactive voxels, coarsest level at most 8^3; coarse face conductance = half the sum of the 4 fine face conductances on the coarse face; Dirichlet and well couplings restricted as sums of the children's diagonal terms; red-black Gauss-Seidel, 2 pre and 2 post sweeps; coarsest level solved by 50 sweeps. On the CPU in f64.
- Post-processing: fluxes from the pressures; `imbalance = |sum inflow - sum outflow| / sum inflow` over roots and beads.

- [ ] **Step 1: Write failing tests:** `darcy_box_with_two_bead_faces_is_linear` (beads replaced by a fixed-pressure layer on x = 0 and x = max: pressure linear to 1e-10, flux uniform); `vcycle_contracts_by_at_least_five` (residual factor per V-cycle below 0.2 on constant coefficients, 64^3); `a_tube_along_x_and_along_a_diagonal_has_its_poiseuille_flow` (single segment, roots at both ends, no tissue coupling: flow equals `pi r^4 dp / (8 mu L_true)` to 1e-6 for both directions); `tree_flow_shares_match_the_generator` (set 10, trees mode with every terminal node fixed at its `T.arrow` pressure and the roots at their Arrow pressures, tissue off: each terminal's share of its tree's total flow equals the share from `flow_um3_per_s` to 1e-6; a failure is reported to the designer, not loosened: it means the generator's flow model differs); `inflow_equals_outflow` (set 10 fixture, trees mode: `imbalance < 1e-10`); `beads_mode_set_10_flows_like_the_fem_in_total` (400 um: total flow within 10 % of the FEM's 0.20 L/min = 3.33e12 um^3/s; the tight comparison is plan 5's).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement** `Device::Cpu`, the tree solver, the CPU multigrid and the PCG.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): steady perfusion on the CPU, PCG with tree solve and multigrid`.

### Task 6: `result/3` writer (static fields) and the CLI path

**Files:**
- Create: `crates/voxel/src/store/mod.rs`, `crates/voxel/src/store/multiscale.rs`, `crates/voxel/src/run.rs`, `crates/voxel/tests/store.rs`, `crates/contracts/src/result3.rs`, `crates/contracts/src/voxel_summary.rs`, `schemas/result-3.schema.json`, `schemas/voxel-summary-1.schema.json`
- Modify: `crates/slidesim/src/main.rs` (dispatch before `Petsc::init`, `--device auto|cpu|cuda`), `crates/slidesim/tests/cli.rs`, `crates/contracts/examples/write-schemas.rs`, `docs/contracts.md` (section `result/3`)

**Interfaces:**
- Produces:
  - `contracts::Result3Meta { pub contract: String, pub grid: GridMeta { min_um, voxel_um, dims }, pub times: Vec<f64>, pub fields: Vec<String>, pub properties: Vec<String> }` (the root attrs below, with its schema) and `voxel::store::Total { pub name: String, pub units: String, pub description: String, pub values: Vec<f64> }`.
  - `voxel::store::Store::create(out: &Path, grid: &Grid, meta: &Result3Meta) -> Result<Store, VoxelError>`; `write_property(&mut self, name: &str, values: &[f32], weight: Option<&[f32]>)`; `write_field(&mut self, name: &str, time_index: usize, values: &[f32], weight: Option<&[f32]>)` (Task 12 uses it); `write_vessels(&mut self, graph: &VesselGraph, flows: &[f64])`; `write_totals(&mut self, totals: &[Total])`; `finish(self)`.
  - `voxel::run::run(study_path: &Path, out: &Path, device: DeviceChoice, threads: Option<usize>) -> Result<VoxelSummary, VoxelError>`; `DeviceChoice { Auto, Cpu, Cuda }` (auto: CUDA when a device opens, else CPU; the choice is in the summary).
  - Store layout (pinned by the tests): Zarr v3 root attrs `{"slidesim": {"contract": "result/3", "grid": {"min_um", "voxel_um", "dims"}, "times": [...], "fields": [...], "properties": [...]}}`; `fields/<name>` and `properties/<name>` are OME-Zarr 0.5 multiscale image groups (`"ome": {"version": "0.5", "multiscales": [...]}`), axes `t` (time, second; fields only), `z`, `y`, `x` (space, micrometer); level `k` array path `"k"`, scale `voxel_um * 2^k`, translation `min_um + voxel_um * 2^k / 2` per space axis; float32, fill NaN, chunk `[1, 64, 64, 64]` (`[64,64,64]` for properties) in shards of `[1, 256, 256, 256]`, zstd level 3; levels until the image fits one chunk. Coarse value of 8 children: weighted mean with `weight` (NaN when the weight sum is 0) or the plain mean of the non-NaN children. `range` attribute per level and time: `[min, max]` of the non-NaN values. `vessels/{start,end,radius,tree,flow}` per node (start/end = piece end points). `totals/<name>` f64 over `totals/time`.
  - Properties of plan 1: `pressure` (tissue, weight none), `lumen_fraction`, `tissue_fraction`, `bead_tag` (as f32).
- [ ] **Step 1: Write failing tests:** `pyramid_levels_halve_until_one_chunk` (dims 300x200x100: level shapes and count); `coarse_level_is_the_weighted_mean_and_nan_without_weight`; `ome_metadata_has_scale_and_translation_per_level` (read back the attrs as JSON and check exact values); `shards_hold_four_chunks_per_axis` (zarrs metadata of level 0 lists the sharding codec with inner chunk 64); in `crates/slidesim/tests/cli.rs`: `voxel_study_runs_without_petsc_and_writes_result_3` (beads study at 4000 um on set 10, `--device cpu`: exit 0, `summary.json` validates against `voxel-summary-1`, `result.zarr` has `properties/pressure/0`).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement** the store (zarrs with features `filesystem`, `zstd`, `sharding`), the summary contract (perfusion: flows per root and bead tag, per terminal, iterations, residual, imbalance; device; precision; phase timings), `run` and the CLI dispatch.
- [ ] **Step 4: Regenerate schemas, run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): result/3 store with 3D pyramids and the voxel run in the CLI`.

### Task 7: CUDA device, NVRTC and perfusion on the GPU

**Files:**
- Create: `crates/voxel/src/cuda/mod.rs` (device, module cache, launch helpers), `crates/voxel/src/cuda/memory.rs`, `crates/voxel/kernels/common.cuh`, `crates/voxel/kernels/multigrid.cu`, `crates/voxel/kernels/vector.cu`, `crates/voxel/src/perfusion/cuda.rs`, `crates/voxel/src/testing.rs`, `crates/voxel/tests/perfusion_cuda.rs`

**Interfaces:**
- Produces: `voxel::CudaDevice::open(ordinal: usize) -> Result<CudaDevice, VoxelError>` (context, stream, free and total memory); `CudaDevice::module(&self, name: &str, source: &str, precision: Precision) -> Result<Arc<Module>, VoxelError>` (NVRTC with `-DREAL=...`, `--gpu-architecture` from the device's compute capability, PTX cache); `voxel::testing::cuda_or_skip() -> Option<CudaDevice>`; `voxel::cuda::memory::perfusion_bytes(problem: &PerfusionProblem, precision: Precision) -> u64` checked against free memory before allocating (Review Focus 5). `perfusion::solve` accepts `Device::Cuda`.
- GPU layout: tissue vectors on the device; PCG vectors f64; the V-cycle in `REAL` (iterative refinement: the outer f64 PCG makes the single-precision preconditioner converge to the f64 tolerance); dot products by a fixed-shape two-pass reduction; the node unknowns and the tree solve on the host, gathering and scattering only the well voxels each iteration.
- [ ] **Step 1: Write failing tests** (each starts with `let Some(dev) = cuda_or_skip() else { return };`): `gpu_double_perfusion_matches_the_cpu` (set 10 trees and beads at 1000 um: pressures to 1e-10 relative); `gpu_single_perfusion_reaches_the_same_tolerance` (same, `Precision::Single`, residual below 1e-10, pressures to 1e-8); `gpu_perfusion_is_bitwise_reproducible` (two solves, identical bits); `a_grid_larger_than_the_gpu_is_refused_before_allocating` (a problem whose `perfusion_bytes` exceeds free memory returns `VoxelError::Memory`, built from `Grid` dims alone without allocating the host arrays first: `perfusion_bytes` takes dims and counts).
- [ ] **Step 2: Run on hu-gpu** `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel --test perfusion_cuda`; expect FAIL. Locally without a GPU the tests print SKIP.
- [ ] **Step 3: Implement** the device, the kernels (red-black smoother, residual, restriction, prolongation, axpy, dot) and the GPU PCG.
- [ ] **Step 4: Run on hu-gpu**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): CUDA device with NVRTC and perfusion on the GPU`.

### Task 8: PR A

- [ ] **Step 1:** `scripts/check.sh` locally; on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel`; a timing of set 10 beads at 100 um perfusion on one 4090 (CPU vs GPU, single and double) recorded for the PR.
- [ ] **Step 2:** Push `feat/voxel-engine` (includes the roadmap, spec and these plans), open the PR against main with the hu-gpu test output and timings, request review (superpowers:requesting-code-review), fix findings, merge when green and reviewed.

### Task 9: Transport, single rate, on the CPU

**Files:**
- Create: `crates/voxel/src/transport/mod.rs`, `crates/voxel/src/transport/plan.rs`, `crates/voxel/src/transport/cpu.rs`, `crates/voxel/tests/transport.rs`

**Interfaces:**
- Consumes: `PerfusionProblem`, `PerfusionSolution`, `contracts::{FieldSpec, VoxelOptions}`.
- Produces:
  - `voxel::transport::TransportPlan` built by `TransportPlan::new(problem: &PerfusionProblem, flow: &PerfusionSolution, field: &FieldSpec, options: &VoxelOptions) -> Result<TransportPlan, VoxelError>` (its stable and base steps known, `with_dt(dt)` giving it the step a transport takes): cells = free tissue voxels (storage `phi * tissue * V_voxel`) then graph nodes (storage `volume_um3`); faces = tissue faces, graph edges, well links (node to ball voxel), bead links (bead voxel to free neighbour; bead voxels are boundary cells: A/P beads hold the inflow concentration, V beads absorb); each face with its volumetric flux and, for tissue faces, its diffusive conductance `D * phi * A / dx * hmean(tissue)`.
  - `voxel::transport::Transport::new(plan: TransportPlan, device: &Device, precision: Precision) -> Result<Transport, VoxelError>`; `advance(&mut self, t_end: f64) -> Result<(), VoxelError>`; `time(&self) -> f64`; `tissue(&self) -> Vec<f32>` (per voxel, NaN outside the blood compartment); `nodes(&self) -> Vec<f32>`; `amounts(&self) -> Amounts { blood: f64, lumen: f64 }`; `boundary(&self) -> BoundaryTotals { inflow: Vec<f64>, outflow: Vec<f64> }` (per root / bead tag, mM um^3, cumulative, f64).
  - Inflow concentration per tag from `VoxelOptions::inflow` (piecewise linear in time, evaluated at the stage time) or the field's constant Dirichlet boundary.

Scheme per step `dt` (Heun, conservative by faces):
```text
F0_f = upwind flux of f from u (MUSCL with limiter where f is interior to a tissue line or a
       graph chain and the upwind side has an upwind neighbour; first order at bifurcations,
       wells, beads) + diffusive flux
u*_c = u_c + dt * sum_f(+-F0_f) / S_c
F1_f = the same from u*
u_c  = u_c + dt * sum_f(+-(F0_f + F1_f)/2) / S_c
```
Limiter van Leer. `dt` must satisfy `dt * (outflow_c + sum diffusive conductances_c) <= cfl * S_c` for every cell; here the step is chosen globally (Task 10 makes it per face).

- [ ] **Step 1: Write failing tests:** `a_front_arrives_at_volume_over_flow` (single tube, 40 pieces, inflow step 0 to 1: the time the outlet reaches 0.5 equals `V/Q` within 2 %); `mass_balance_closes_to_1e_12` (set 10 fixture, trees, 100 steps: `amount(t) - amount(0) - inflow + outflow` over the total within 1e-12); `concentrations_never_go_negative` (inflow pulse with a sharp drop, every cell >= 0 at every step); `a_constant_field_stays_constant` (initial 0.5, inflow 0.5: max deviation below 1e-9 given the perfusion residual 1e-10); `diffusion_alone_spreads_a_spike_symmetrically` (no flow, D = 300: second moment grows `2 D t` per axis within 2 %); `inflow_table_is_piecewise_linear_and_constant_after_the_end`.
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement** the plan builder and the CPU stepper.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): conservative explicit transport through tissue and trees`.

### Task 10: Multirate: face levels

**Files:**
- Create: `crates/voxel/src/transport/levels.rs`, `crates/voxel/tests/multirate.rs`
- Modify: `crates/voxel/src/transport/cpu.rs`, `crates/voxel/src/transport/plan.rs`

**Interfaces:**
- Produces: `voxel::transport::levels::Levels { pub cell: Vec<u8>, pub face: Vec<u8>, pub max: u8 }`, `Levels::new(plan: &TransportPlan, dt: f64, cfl: f64, cap: u32) -> Result<Levels, VoxelError>`; `Levels::histogram(&self) -> Vec<u64>` (cells per level, for the summary). The base step `dt` is the largest step that keeps the tissue median cell at level 0 and is at most the next output or split time.

Algorithm:
```text
cell level l_c = max(0, ceil(log2(dt * rate_c / (cfl * S_c)))),  rate_c = outflow_c + diffusive_c
smooth: raise levels until neighbouring cells differ by at most 1 (deterministic sweep order)
l_c > cap -> VoxelError::Levels { cells, needed, cap }
face level l_f = max(l_a, l_b)
for s in 0 .. 2^max:                       // finest substeps
    for l in max down to 0:                 // finest first, fixed order
        if s % 2^(max - l) == 0:
            Heun update of every face of level l with dt_l = dt / 2^l (scheme of Task 9),
            each face's flux applied to both its cells; MUSCL only where both cells and the
            upwind neighbour have level l, first order otherwise
```
Each event keeps every cell positive because a cell's faces of level `l` move at most its CFL share in `dt_l`; mass is exact because every flux is applied to both sides.

- [ ] **Step 1: Write failing tests:** `multirate_equals_single_rate_at_the_finest_step` (set 10 fixture, trees, 60 s: multirate vs Task 9 at `dt / 2^max` everywhere, max relative difference below 1e-3 and both conserve to 1e-12); `levels_of_neighbours_differ_by_at_most_one`; `a_cell_beyond_the_cap_is_an_error_naming_the_count` (cap 2 on a fast tube); `multirate_stays_positive_and_conservative` (inflow pulse, set 10 trees: no negative value, balance 1e-12); `overlapping_wells_conserve_mass` (Review Focus 4).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): multirate transport by face levels`.

### Task 11: Transport on the GPU

**Files:**
- Create: `crates/voxel/kernels/transport.cu`, `crates/voxel/src/transport/cuda.rs`, `crates/voxel/tests/transport_cuda.rs`
- Modify: `crates/voxel/src/cuda/memory.rs` (transport bytes)

**Interfaces:**
- Produces: `Transport::new` accepts `Device::Cuda`. Faces grouped by level and kind (tissue x/y/z, graph, wells, beads) in device arrays so one launch handles one level's faces of one kind; per-cell flux accumulation without atomics: two passes, fluxes per face to a face array, then each cell gathers its faces (CSR from cells to faces, built on the host once). Concentrations in `REAL`; boundary inflow and outflow accumulated per tag in f64 per event (a fixed-order reduction).
- [ ] **Step 1: Write failing tests** (with `cuda_or_skip`): `gpu_double_transport_matches_the_cpu` (set 10 trees at 1000 um, 60 s: max relative difference 1e-10); `gpu_single_transport_within_1e_4` (same, single); `gpu_single_balance_residual_below_1e_6` (float gate of the spec: states float, sums f64); `gpu_transport_is_bitwise_reproducible`.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run on hu-gpu**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): transport on the GPU`.

### Task 12: Transport in the run, fields over time, PR B

**Files:**
- Modify: `crates/voxel/src/run.rs`, `crates/voxel/src/store/mod.rs`, `crates/contracts/src/voxel_summary.rs`, `crates/slidesim/tests/cli.rs`, `docs/contracts.md`, `docs/usage.md` (voxel runs: study keys, `--device`, the store)
- Create: `docs/methods/voxels.md` (grid, trees as graphs, wells, beads mode, perfusion solver, multirate transport; with the well-conductance derivation)

**Interfaces:**
- Produces: the run advances transport output to output; writes `fields/<field>` at every output time (weight = blood volume `phi * tissue`) with `full_resolution_times` limiting levels 0 and 1; the lumen concentrations to `vessels/<field>` `[T, nodes]`; `totals/` at `curve_dt`: `<field>.amount.blood`, `<field>.amount.lumen`, `<field>.inflow.<tag>`, `<field>.outflow.<tag>`, `<field>.residual`; summary gains the level histogram, steps and face events per level, transport timings.
- [ ] **Step 1: Write failing tests:** `voxel_run_writes_fields_at_every_output_time` (CLI, beads study at 4000 um, 30 s, outputs 0/15/30: `fields/ged/0` shape `[3, nz, ny, nx]`, ranges present); `full_resolution_times_limit_the_two_finest_levels` (level 0 at the listed times holds values, other times NaN chunks absent); `totals_close_the_balance` (from the store: residual below 1e-12 for `--device cpu`).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement**, write the docs pages.
- [ ] **Step 4: Run**; expect PASS. On hu-gpu: the beads study at 100 um and the trees study on set 1000 at 100 um, 300 s each, `--device cuda`; record wall time per phase and the level histogram for the PR (the performance gates are judged in plan 5, but a run that does not complete blocks the PR).
- [ ] **Step 5: Commit** `feat(voxel): transport in the voxel run, fields over time in result/3`; then `scripts/check.sh`, push, PR B against main with the hu-gpu output, review, fix, merge when green and reviewed.
