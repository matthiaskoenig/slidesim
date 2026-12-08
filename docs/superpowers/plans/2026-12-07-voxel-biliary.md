# Voxel biliary phase: bile secretion, bile flow and biliary excretion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The hepatocytes of every tissue voxel secrete bile fluid and gadoxetate into a bile phase (`beta` of the tissue), which flows by Darcy's law to the biliary tree B and leaves at its root; the cells couple a blood and a bile species, the MRI counts the bile, the fluid balance `A + P = V + B` closes, the model's compartments take litres, and dense outputs fit: 1800 s with outputs every 10 s for sets 10, 100 and 1000 at 100 um on one A100 80 GB and set 10 at 200 um on one RTX 4090.

**Architecture:** The bile is a second instance of what the blood has: a perfusion problem of the bile phase (the B tree, wells at its terminals, one Dirichlet root, a volume source `s theta V` in the right-hand side) solved by the same CG and preconditioner, and transport fields of the bile phase swept by the same implicit upwind sweep on the bile flows. The blood solve gets the matching sink. The transport moves to the conservative form with volume sources (`q_out = q_in + Q_source`), which is today's step bit for bit when there are none. The cells link one species per phase: the bile species exactly, the blood species by the projection's residual, so a voxel stays closed.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` 0.19 with NVRTC, CUDA C kernels, sbmlsim-core (`sbmlsim-c`, `sbmlsim-abi`, `sbmlsim-engine`), rayon, zarrs, serde/schemars contracts, hand-drawn SVG figures in the docs (zensical).

**Spec:** `docs/superpowers/specs/2026-12-07-voxel-biliary-design.md` (binding, including "Settled after the builder check"). Read it, `docs/methods/voxel/{perfusion,transport,cells,observation,store}.md` and, for PR 2, scale-up A's plan `docs/superpowers/plans/2026-12-06-voxel-multi-gpu.md` (Tasks 1 to 6) before any task.

## PR boundaries

- **PR 1 (Tasks 1-7), on main now:** sbmlsim-core's `atol` as a concentration, released; dense outputs that fit (goal 10); the contracts of the bile phase with checks and schemas; physical volumes in litres, `atol` as a concentration and the model variant `gdeobdtpa_liver_bile.xml`; the transport's conservative form with volume sources on CPU and GPU (bit for bit today's without sources, pinned by a test); the model page `docs/methods/voxel/gadoxetate.md` with SVG figures. The run refuses `study.bile` until Task 10 (one named error, removed there). Carries the spec and this plan.
- **PR 2 (Tasks 8-15), after scale-up A's PR 1 (A's Tasks 1-6) and this PR 1 merge:** B in the graph and its lumen carved; the bile problem and solve with the blood's sink; the bile field; two coupled species in the cells; observation of bile; memory; the calibration of `k` and the shipped bile study; the runs and gates of goal 9.

Each PR is green in CI and carries in its description the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on one free hu-gpu card; it merges when green and reviewed (superpowers:requesting-code-review). Branches: PR 1 `feat/voxel-bile-1` in `/datam2/worktrees/slidesim-bile-1` from `origin/main`; PR 2 `feat/voxel-bile-2` in `/datam2/worktrees/slidesim-bile-2` from `origin/main` once both merged.

**What PR 2 consumes of scale-up A (main after A's PR 1):** `crate::reduce::{grid_sum, brick_sum, tree_combine, Plain, Neumaier, Accumulator}` for every new sum over voxels (secretion total, dry tissue, bile amounts); `wells::{segments, ball_sum}` for the B wells' ball sums (through the shared `Wells` code); `partition::{Partition, Axis, ALIGN}`, `Transport::on_parts`, `SweepOrder::of_part`, `PassStats` and `count_crossings`/`PassCount` (a bile field cut into parts equals the whole bit for bit); the 64-bit positions (`PerfusionSolution::well_flows -> (Vec<u64>, Vec<f64>)`, `BoundaryFace::outside: u64`). A's later PRs (perfusion and sweep on several cards) then carry the bile phase too, as they carry every `PerfusionProblem` and `TransportPlan`. Where A's merged names differ from these, use A's.

**The perfusion calibration** (branch `feat/perfusion-calibration`: `k_across`, per-tree terminal conductances as totals the engine divides by each tree's terminal count, in place of the user's earlier `5.45e7 * 11 / T_A` for the arterial tree) changes the shipped studies. Tasks 14 and 15 take the values it ships once it has merged; they do not calibrate the blood themselves. If it has not merged when Task 14 starts, stop and report.

## Where the spec leaves a gap, as this plan resolves it

- `bile.k` has a calibrated default, but the contract lands in PR 1 and the calibration in PR 2: `k` is required until Task 14 makes `BILE_K_UM2` its default.
- `atol` as a concentration needs a per-state error weight the `cuda` target lacks (its `atol` is one scalar): sbmlsim-core gains it first (Task 1). `cells.atol` is shared with the finite elements, which keep it absolute; the docs say so per engine.
- PR 1 ships contracts the engine cannot run yet: the run refuses them with one named error (Task 3), removed in Tasks 10 and 11.
- The summary keeps `B_root` in `perfusion.roots` (the four roots of the fluid balance) and the bile solve's figures in `perfusion.bile`; with the sink equal to the secretion, "A + P - V - B - secretion-sink" is `(A + P - V - B) / (A + P)` (`perfusion.fluid.residual`).
- A tissue component without a B ball would make the bile problem singular (no Dirichlet value): its faces are closed in the bile problem (Task 9).
- B's lumen is carved in every trees-mode scene, with or without `bile` (the spec: "changes every result").
- The per-cell source is a `REAL` per slot on the device (4 bytes per voxel in single for each field with a source), not in the spec's memory estimate; Task 13 counts it.
- The r1 of gadoxetate in bile is unstated: it defaults to the blood's at the field strength (Task 12).

## Global Constraints

- Plain English in docs, comments and commits; never the em dash character (use `-`); no agent attribution in commits, PRs, code or docs (no Co-Authored-By, no "Generated with" lines). Conventional commits.
- No backwards compatibility: `cells.species`, the volume link, `voxel.full_resolution_times` and every changed signature move with every consumer; no compat paths, no aliases. Schemas only via `cargo run -p contracts --example write-schemas`. Never edit CHANGELOG.md or generated files by hand (the model variant is generated by its script).
- Kernels: plain CUDA C in `crates/voxel/kernels/*.cu` through NVRTC with `--fmad=false`; no float atomics. Double precision equals the CPU bit for bit (to 1e-10 relative through the cell model's and the MRI's `exp`); two runs give the same bits; every new sum over voxels is a brick sum (`reduce`) or a ball segment sum.
- Per task: focused tests plus `scripts/check.sh --fast`; the full `scripts/check.sh` only before a PR. Local cargo with `env -u CARGO_TARGET_DIR`; wait while the load is above 16 or free memory below 12 GB (`uptime`, `free -g`).
- GPU tests on hu-gpu: `source ~/.cargo/env`, `nice -n 10 taskset -c 0-31`, one GPU `nvidia-smi` shows free via `CUDA_VISIBLE_DEVICES`, `SLIDESIM_REQUIRE_CUDA=1`, only `-p voxel -p contracts`. A CUDA test starts with `let Some(dev) = voxel::testing::cuda_or_skip() else { return };`.
- Our own libraries at their latest release: sbmlsim-core (`sbmlsim-abi`, `sbmlsim-c`, `sbmlsim-engine` tags and `SBMLSIM_CORE_KERNEL_REV` of `deps/versions.env`); a change the `cuda` target needs is released in sbmlsim-core first.
- Values from the spec, verbatim: `beta` default 0.005; `s` default 4.8e-6 per s; bile viscosity 0.001 Pa s; `B_root` 400 Pa, the measured value (the user's decision of 2026-12-08, in place of 1000 Pa); `k` calibrated for a highest bile pressure of about 2 kPa in set 10, one `k` for all sets, 0.0609 um^2 with the root at 400 Pa; the shipped bile study keeps the constant 0.5 mM inflow at A's and P's roots, to show how ged distributes in the tissue (the user, 2026-12-08); `V = h^3`, 1 um^3 = 1e-15 L; `Vext = phi theta V`, `Vbi = beta theta V`, `Vli = (1 - phi - beta) theta V`; fluid `A + P = V + B` to relative 1e-9; agent balance to 1e-12 relative in double; no negative concentration in any phase; 1800 s, outputs every 10 s (181 output times), single precision; bile solve at most the blood solve's time, bile field at most one more advected field's; at most about 30 GB of store per run at 100 um.
- Units: um, s, Pa, mM; amounts mM um^3 in the engine; the cell model in its own units (litres, mmol) with the conversion in one place (`cells::LITRES_PER_UM3`).
- Test names long, descriptive, snake_case; doc comments on every public item; a test on more than one thread gets its `.config/nextest.toml` entry (default and ci lists).
- Temporary files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`, removed after use. Where a measurement says a gate is out of reach, stop and report the numbers for a ruling; never loosen a gate in a test.

## Review Focus

1. **A blood cell whose sink exceeds its in-flow** (a stagnant voxel, or the perfusion's residual at a voxel of little flow): `q_out = q_in + Q_source` may be slightly negative; the step stays exact in balance and positive while `S_c + dt q_out > 0`, and `TransportPlan::with_step` refuses a step at which a cell breaks that, naming the voxel, its in-flow and its source (Task 5).
2. **A tissue component without a B terminal's ball** (tissue cut off by the lumen or the box): it secretes nothing, its blood has no sink, its bile voxels are no unknowns (no singular pure-Neumann block), its bile pressure is NaN, and the summary reports its tissue volume (Task 9).
3. **An image selection the run cannot serve**: an image name the run does not make (a typo, `mri` without the protocol, `cells.<state>` of a linked or unknown state), a time not in `time.outputs`, a level above the coarsest: refused naming the key before the perfusion; an image no entry selects at a time is left NaN with `null` ranges, never written half (Task 2).
4. **Bile studies the engine cannot run**: bile with beads, a vessel set without B, `phi + beta >= 1`, a bile field without `study.bile` or with a dirichlet boundary or its own porosity, two links in one phase, a bile link without `cells.volumes.bile`: each refused naming the key, the contract ones before the vessel set is read (Tasks 3, 9).
5. **Tiny physical amounts in single precision** (a 20 um voxel: `Vext` about 1e-12 L, states about 1e-15 mmol): the float cells with `atol` as a concentration follow the double ones to 1e-3 relative and take the steps the 400 um voxel takes (Task 4).

---

### Task 1: sbmlsim-core: `atol` as a concentration in the `cuda` target, released and bumped

**Files (repository sbmlsim-core, worktree `/datam2/worktrees/sbmlsim-core-atol` from `develop`):** Modify `crates/c/src/cuda.rs`, `crates/c/src/lib.rs` (export), `crates/c/tests/cuda.rs`, `release-notes/x.y.z.md`. **Then in slidesim:** `Cargo.toml` (the three `sbmlsim-*` tags), `Cargo.lock`, `deps/versions.env`, `docs/methods/voxel/{index,cells}.md` (the release named).

**Interfaces (sbmlsim-c, produced):**
- `pub struct CudaOptions { pub atol_in_concentration: bool }` (`Default`: false) and `pub fn generate_cuda_with(sbml: &str, point_parameters: &[String], options: &CudaOptions) -> Result<CudaSource, CError>`; `generate_cuda(sbml, point_parameters)` is `generate_cuda_with` with the default.
- With `atol_in_concentration`, the error weight of a state that holds a species' amount is `atol * size + rtol * |y_k|`, `size` the value of its compartment at the point (a point parameter or the compartment's constant size); every other state keeps `atol + rtol * |y_k|`. The per-point entry's signature is unchanged.

- [ ] **Step 1: Check the latest release** (`npx -y gh-axi release list -R matthiaskoenig/sbmlsim-core`; v0.74.0 at planning) and branch from `develop`.
- [ ] **Step 2: Write the failing tests** in `crates/c/tests/cuda.rs`: `a_model_scaled_in_volume_takes_the_same_steps_with_atol_in_concentration` (the inline uptake and export model of the existing tests, double host build, rtol 1e-6, atol 1e-9: compartments as point parameters at 1 and at 1e-12 with the amounts scaled alike: equal accepted and rejected counts, and `y / scale` equal to 1e-12 relative after 100 time units); `without_the_option_atol_is_absolute` (the same scaled run with the default options takes more steps than the unscaled one).
- [ ] **Step 3: Run** `cargo nextest run -p sbmlsim-c --test cuda`; expect FAIL. **Step 4: Implement.** **Step 5: Run**; expect PASS, then sbmlsim-core's own checks.
- [ ] **Step 6:** PR to `develop`, merge, release per its `docs/development.md#release`. In slidesim set the tags and `SBMLSIM_CORE_KERNEL_REV` (`git ls-remote https://github.com/matthiaskoenig/sbmlsim-core refs/tags/vX.Y.Z^{}`), `cargo update -p sbmlsim-abi -p sbmlsim-c -p sbmlsim-engine`; run `source deps/install/native-check/env.sh && env -u CARGO_TARGET_DIR cargo nextest run -p cells -p simulation -p voxel -p contracts` and `scripts/check.sh --fast`; expect PASS.
- [ ] **Step 7: Commit** `build: sbmlsim-core vX.Y.Z, atol as a concentration in the cuda target`.

### Task 2: Dense outputs that fit: images by output, level and time

**Files:**
- Modify: `crates/contracts/src/voxel.rs` (`VoxelOptions`, `check_voxels`), `crates/contracts/tests/contracts.rs`, `crates/voxel/src/store/mod.rs` (`FieldLevels` replaced), `crates/voxel/src/run/steps.rs`, `crates/voxel/src/run.rs`, `crates/voxel/src/transport/mod.rs` (`field_levels`), `crates/voxel/src/observe/mod.rs` (`first_level`, `images`), `crates/voxel/tests/{store,observe,run_cuda}.rs`, `crates/slidesim/tests/cli.rs` (the `full_resolution_times` test moves), `docs/methods/voxel/store.md`, `docs/contracts.md`, `docs/usage.md`, `schemas/`

**Interfaces:**
- Produces (contracts): `VoxelOptions::full_resolution_times` removed; `pub images: Vec<ImageOutput>` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`) with
  `pub struct ImageOutput { pub images: Option<Vec<String>>, pub times: Option<Vec<f64>>, pub level: u32 }` (`deny_unknown_fields`; `images` absent: every image; `times` absent: every output time; `level` default 0, the finest level written).
- The rule: image `i` at output time `t` is written from the least `level` of the entries that hold both, to the coarsest; no entry holds them: not written at `t` (NaN, ranges `null`). `images` empty: every image at every output time from level 0. `mri` and `ct` from at most `voxel.mri.level` (today's rule, so the MRI volume is there whenever `mri` is).
- Contract refusals (`ContractError::Invalid`, naming `voxel.images[{k}]`): a time not one of `time.outputs`, times not strictly increasing, a level above the coarsest level of the grid (`level_dims(dims).len() - 1`), an image name other than a field id, `mri` (with `voxel.mri`), `ct` (with `voxel.ct`) or `cells.<id>` (with `cells`). `cells.<state>` against the model's stored species is checked when the model loads (`VoxelError::Contract`, before the perfusion).
- Produces (voxel): `pub struct OutputPlan` in `store/mod.rs`, `OutputPlan::new(options: &VoxelOptions, times: &[f64], images: &[String], levels: usize, mri_level: Option<u32>) -> Result<OutputPlan, VoxelError>`, `OutputPlan::first(&self, image: &str, time: usize) -> Option<usize>`; `Store::write_field(name, time_index, values, weight, first: usize)`, `Transport::field_levels(first: usize)`, `Snapshot::images(plan: &OutputPlan, time: usize, each)`. `FieldLevels` and `FULL_RESOLUTION_LEVELS` are deleted.

- [ ] **Step 1: Write the failing tests:**
  - contracts: `voxel_images_name_output_times_and_levels_of_the_grid` (a time 7 not in the outputs, `[30, 15]`, level 9 on a grid of 8 levels, image `mir`: each refused, the message holding `voxel.images[0]`); `an_mri_image_without_the_protocol_is_refused`.
  - store: `an_image_no_entry_selects_stays_nan_with_null_ranges` (two entries `{images: ["a"], level: 1}` and `{times: [0], level: 0}` over times `[0, 10]`: `a` at 10 from level 1, `b` at 10 not written, every level's range of `b` at 10 `null`, both at 0 from level 0); `the_least_level_of_the_entries_holding_an_image_wins`; `mri_is_written_from_at_most_its_level`.
  - cli: `an_image_selection_writes_what_it_names` (the beads study at 1000 um with `"images": [{"images": ["ged"], "level": 1}, {"times": [0]}]`: `fields/ged/0` holds no chunk at times after 0, `fields/ged/1` one per time).
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts -p voxel --test store` and the cli test (after `source deps/install/native-check/env.sh`); expect FAIL.
- [ ] **Step 3: Implement**; regenerate schemas with `cargo run -p contracts --example write-schemas`; the shipped studies that set `full_resolution_times` move to `images`.
- [ ] **Step 4: Run** the tests of Step 2 and `-p voxel -p contracts`; expect PASS; on hu-gpu the `run_cuda` and `observe_cuda` tests that wrote coarse levels.
- [ ] **Step 5: Measure on hu-gpu** (release CLI, one free card, single): `vessels_10_ged_trees_cells.study.json` at 100 um, 300 s, outputs every 10 s, `images` = every 10 s `ged`, `cells.ged`, `mri` from level 1, all images from level 0 at 0 and 300 s. Record `du -sb result.zarr`, the bytes per image per level per output time and the projection to 181 output times with a bile field added in `docs/methods/voxel/store.md`. If the projection exceeds 30 GB, report it with the table (Task 15 then needs a ruling on the shipped selection).
- [ ] **Step 6: Commit** `feat(voxel): images chosen per output time and level, dense outputs that fit`.

### Task 3: The contracts of the bile phase

**Files:**
- Modify: `crates/contracts/src/study.rs` (`Study`, `FieldSpec`, `VolumeLink`, `CellsSpec` docs), `crates/contracts/src/voxel.rs` (`check_voxels`, `check_voxel_cells`, `voxel_field`, `Shares`, `MriAgent` docs), `crates/contracts/src/lib.rs`, `crates/contracts/tests/contracts.rs`, `crates/voxel/src/run.rs` (the temporary refusal), the FEM check (`check_fem`, `check_cells`), `docs/contracts.md`, `schemas/`

**Interfaces:**
- Produces:
  - `#[serde(rename_all = "lowercase")] pub enum Phase { #[default] Blood, Bile }`; `FieldSpec.phase: Phase` (`#[serde(default, skip_serializing_if = ...)]`).
  - `Study.bile: Option<Bile>`; `pub struct Bile { pub fraction: f64 /* 0.005 */, pub secretion_per_s: f64 /* 4.8e-6 */, pub viscosity: f64 /* 0.001 */, pub k: f64 /* required until Task 14 */, pub root_pressure_pa: f64 /* 1000 */, pub terminal_ball_um: Option<f64>, pub terminal_conductance_total_um3_per_s_pa: Option<f64> }`, each default a `fn` in `study.rs`, the docs stating the spec's derivations.
  - `VolumeLink.bile: Option<String>`; `Shares.bile: Option<f64>` (a bile field's phase; default the blood table's r1 at `field_t`).
  - `pub fn check_voxel_bile(study: &Study, spec: &VoxelSpec) -> Result<(), ContractError>`, called by `check_voxels`; `voxel_field(field: &FieldSpec, bile: Option<&Bile>) -> Result<VoxelField, ContractError>` with `VoxelField.phase: Phase` (a bile field's porosity is `bile.fraction`).
  - `voxel::run` refuses a study with `bile` or a bile field: `VoxelError::Contract` "bile: the voxel engine does not run the bile phase yet (docs/superpowers/plans/2026-12-07-voxel-biliary.md, Task 10)"; removed by Task 10.
- Refusals (`ContractError::Invalid`; messages exactly):
  - `"bile: the bile phase drains through the biliary tree, which mesh.terminals 'beads' does not simulate: use 'trees'"`;
  - `"bile.fraction must be in (0, 1), got {f}"`; `"bile.{key} must be finite and > 0, got {v}"` for `secretion_per_s`, `viscosity`, `k`, `terminal_conductance_total_um3_per_s_pa`; `"bile.root_pressure_pa must be finite, got {p}"`; `"bile.terminal_ball_um ({r}) is below the voxel ({h} um)"`;
  - `"field '{id}': porosity {phi} and bile.fraction {beta} leave the hepatocytes no share of the tissue: porosity + fraction must be below 1"` (every blood field);
  - `"field '{id}': phase 'bile' needs the study's bile section"`; `"field '{id}': a field of the bile phase has no inflow, its one boundary is the outflow at B_root: remove boundary '{tag}'"`; `"field '{id}': a field of the bile phase lives in bile.fraction of the tissue: leave out its porosity"` (porosity not the default 1);
  - cells: `"cells.species: the voxel engine couples at most one species per phase, got {n} in '{phase}'"`; `"cells.species: the cells need a species linked to a field of the blood phase"`; `"cells.species[{i}] '{s}': the species of the bile field '{f}' lives in cells.volumes.bile, which the study does not give"`; `"cells.volumes.bile: the bile's volume is bile.fraction of the tissue, and the study has no bile section"`;
  - mri/ct: `"voxel.mri.agents[{i}] (field '{f}', phase bile): {key} is for a field of the blood phase"` for `cell_species`, `r1.blood`, `r1.cells` (and `r2s`, CT `k` alike);
  - the finite elements: `"bile: the finite elements have no bile phase"`, `"field '{id}': the finite elements have no bile phase"`.

- [ ] **Step 1: Write the failing tests** in `crates/contracts/tests/contracts.rs`, one per refusal above (e.g. `bile_needs_the_trees`, `bile_fraction_and_porosity_leave_the_hepatocytes_a_share` with `phi = 0.15`: `beta = 0.85` refused, `0.849` accepted, `a_bile_field_has_no_inflow`, `a_bile_field_takes_its_porosity_from_the_bile_fraction`, `cells_link_at_most_one_species_per_phase`, `a_bile_link_needs_the_bile_volume`, `a_bile_agent_has_no_cell_species`, `the_finite_elements_refuse_the_bile_phase`), `the_bile_defaults_are_the_specs` (a `bile` of `{"k": 1.0}` loads `0.005`, `4.8e-6`, `0.001`, `1000`), `voxel_field_of_a_bile_field_takes_the_bile_fraction` (porosity `0.005`, phase `Bile`), and in `run.rs`'s tests `a_bile_study_is_refused_until_the_bile_solve`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts -p voxel --lib`; expect FAIL. **Step 3: Implement**; regenerate the schemas. **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(contracts): the bile phase of a voxel study`.

### Task 4: Physical volumes in litres, `atol` as a concentration, the model variant

**Files:**
- Create: `scripts/models/bile_variant.py`, `testdata/models/gdeobdtpa_liver_bile.xml` (generated)
- Modify: `crates/voxel/src/cells/{mod,model,coupling,cpu,gpu}.rs`, `crates/voxel/kernels/cells.cu`, `crates/voxel/src/observe/mod.rs` (concentrations of the cells' images), `crates/voxel/tests/{cells_model,cells,cells_run,cells_cuda}.rs`, `crates/voxel/tests/common/cells.rs`, `docs/methods/voxel/cells.md`, `docs/contracts.md` (`cells.atol` in the voxel engine)

**Interfaces:**
- Consumes: `sbmlsim_c::{generate_cuda_with, CudaOptions}` (Task 1), `Phase`, `VolumeLink.bile`, `Bile` (Task 3).
- Produces:
  - `pub const LITRES_PER_UM3: f64 = 1e-15;` in `cells/mod.rs`, the one conversion.
  - `CellCompartment::{Blood, Cells, Bile, Fixed(f64), None}`; `pub struct PhaseShares { pub blood: f64, pub bile: f64 }` (`phi`, `beta`; `bile` 0 without `study.bile`); `cells::size(model: &CellModel, shares: PhaseShares, k: usize, tissue: f64, volume_um3: f64) -> f64` in litres: `phi t V`, `(1 - phi - beta) t V`, `beta t V` times `LITRES_PER_UM3`, a fixed compartment its model size in litres, 1 for a non-species state.
  - `CellModel::load` generates with `CudaOptions { atol_in_concentration: true }` and the point parameters `[volumes.blood, volumes.cells, volumes.bile (where given), parameters' ids...]`.
  - `couple`: `y[link] = A * LITRES_PER_UM3` (mmol), `A' = (T - rest) / w_link / LITRES_PER_UM3`; `Voxel` gains `shares: PhaseShares` in place of `porosity`. `cells.cu` repeats it operation for operation.
  - `scripts/models/bile_variant.py`: `uv run --with python-libsbml==5.20.4 python3 scripts/models/bile_variant.py testdata/models/gdeobdtpa_liver.xml testdata/models/gdeobdtpa_liver_bile.xml` removes `GEDBIEX`, `ged_lumen`, `Vlumen` and their ports, sets the model id `gdeobdtpa_liver_bile`, and writes a note "Generated by scripts/models/bile_variant.py from gdeobdtpa_liver.xml: the pass-through of bile into the intestinal lumen removed for the voxel engine's bile phase. Do not edit."

- [ ] **Step 1: Write the failing tests:**
  - `cells_model.rs`: `compartments_are_litres_of_the_voxel` (`h = 100`, tissue 0.8, `phi = 0.15`, `beta = 0.005`: blood `1.2e-10`, cells `0.8 * 0.845 * 1e-9`, bile `0.8 * 0.005 * 1e-9`, each to 1e-15 relative); `the_bile_variant_conserves_ged_ext_ged_and_ged_bi_in_one_law` (states `ged_ext, ged, ged_bi, tsim`; one law of the three species with coefficient 1); `the_cuda_target_follows_the_engine_in_double` and `..._in_float` re-run with litre volumes at their tolerances (1e-5, 1e-3).
  - `cells.rs`: `the_cells_take_the_same_steps_at_any_voxel_size` (double, one voxel of tissue 0.9 at `h = 400` and `h = 100`, 0.5 mM blood, 30 min: equal accepted and rejected counts, the states' concentrations equal to 1e-12 relative); `the_float_cells_hold_at_20_um` (Review Focus 5: float at `h = 20` within 1e-3 relative of double, and its step counts equal to float's at `h = 400`).
  - `cells_cuda.rs`: the existing double-equals-CPU tests pass unchanged in shape.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test cells_model --test cells`; expect FAIL. **Step 3: Implement** (and generate the variant). **Step 4: Run** those and `--test cells_run`; on hu-gpu `--test cells_cuda --test observe_cuda`; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cell model's compartments in litres and atol as a concentration`.

### Task 5: The transport's conservative form with volume sources (CPU)

**Files:**
- Modify: `crates/voxel/src/perfusion/mod.rs` (`VolumeSource`, `PerfusionSolution::volume_source`), `crates/voxel/src/transport/{plan,sweep,mod}.rs`, `crates/voxel/tests/{sweep,transport}.rs`, `crates/voxel/tests/common/sweep.rs`, every literal `PerfusionSolution` of the tests, `docs/methods/voxel/transport.md` ("The implicit step", "Conservation")

**Interfaces:**
- Produces:
  - `pub struct VolumeSource { pub rate_per_s: f64, pub voxels: Option<Arc<[u64]>> }` (a bit per voxel, `None` every tissue voxel) with `VolumeSource::at(&self, v: usize, tissue: f32, volume_um3: f64) -> f64` = `rate_per_s * f64::from(tissue) * volume_um3` where the voxel's bit is set, else 0. Positive adds volume (bile), negative removes it (the blood's sink).
  - `PerfusionSolution.volume_source: Option<VolumeSource>`, the source its flows balance (`None` from today's solves).
  - `TransportPlan` per tissue cell `source: Vec<f64>` (empty without a source); `continuity = net_outflow - source`; the step `u' = u + h (adv + dif - q_out u) / (S + h q_out)`, `q_out = q_in + source_c`. With `volume_source` `None` the code computes exactly today's operations (no `+ 0.0`).
  - `TransportPlan::with_step` refuses a step at which a tissue cell has `S_c + dt q_out <= 0`: `VoxelError::Contract` "the cell of voxel {ijk}: its in-flow {q_in} um^3/s cannot carry its sink {source} um^3/s at the step {dt} s".
  - `common::sweep::source_channel(n: usize, q0: f64, rate_per_s: f64) -> (PerfusionProblem, PerfusionSolution)`: a row of `n` full tissue voxels at 100 um between an A and a V bead, face flows `q0 + i * rate * h^3`, the source on every voxel.

- [ ] **Step 1: Pin today's bits** in `tests/sweep.rs`: `without_sources_the_sweep_keeps_its_bits`: set 10 trees and beads at 1000 um, the bolus case, 40 steps, double, one thread: the FNV-1a hash (as `perfusion_cuda.rs`'s `fnv1a`) of `state()` equals `SWEEP_TREES_1000_BITS` and `SWEEP_BEADS_1000_BITS`. Run it on main's code with 0 pins, read the printed hashes, pin them; run again; expect PASS before any change.
- [ ] **Step 2: Write the failing tests:** `agent_free_water_dilutes_a_steady_channel_by_its_flow` (`n = 20`, `q0 = 1e4`, `rate = 4.8e-6`, inflow 1 mM, diffusion 0, after `200 n S / q0` s: `u_i = q0 / (q0 + (i + 1) rate h^3)` to 1e-12 relative); `a_sink_concentrates_a_steady_channel_by_its_flow` (`rate = -4.8e-6`, the same formula: `u_i = q0 / (q0 - (i + 1) 4.8e-6 h^3)`); `mass_balance_closes_with_sources_to_1e_12_at_any_step` (both signs, at `common::sweep::MULTIPLES` of the explicit limit); `a_zero_source_keeps_the_bits_of_none` (a channel solution with `rate = 0` and with `None`: equal states bit for bit); `a_cell_whose_sink_exceeds_its_inflow_is_refused_naming_the_voxel` (Review Focus 1: the flows of `source_channel(3, 0.0, 0.0)` given a `VolumeSource` of rate `-0.2` they do not carry, porosity 0.15, `dt = 1`: `S + dt q_out = 1.5e5 - 2e5 < 0`; the error names `[1, 0, 0]`).
- [ ] **Step 3: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test sweep --test transport`; expect FAIL. **Step 4: Implement**; the methods page states the source form, `q_out`, the dilution and the concentration by a sink, and that the balance of "Conservation" holds unchanged with `d_c` the residual net of the source.
- [ ] **Step 5: Run** the tests and `-p voxel`; expect PASS, `SWEEP_*_BITS` unchanged.
- [ ] **Step 6: Commit** `feat(voxel): the implicit sweep in conservative form with volume sources`.

### Task 6: Volume sources on the GPU

**Files:**
- Modify: `crates/voxel/src/transport/{device_plan,gpu}.rs`, `crates/voxel/kernels/{plan,sweep}.cu`, `crates/voxel/src/perfusion/cuda.rs` (`DevicePerfusion::upload` takes the solution's source), `crates/voxel/src/cuda/memory.rs` (`sweep_bytes`, `flows_bytes`), `crates/voxel/tests/{sweep_cuda,run_cuda}.rs`, `docs/methods/voxel/transport.md` ("On the GPU", the memory section)

**Interfaces:**
- Consumes: `VolumeSource`, `PerfusionSolution::volume_source`, `source_channel` (Task 5).
- Produces: the rows phase computes per tissue slot `source = rate * (double)tissue * volume` (the CPU's `VolumeSource::at`, the bit set uploaded for the build and freed after) into `DeviceRows::source: Buffer<R>` rounded to `REAL` as the residual is; `Arrays::source` (a null pointer without a source; `Arrays` grows by 8 bytes, its `static_assert` and the Rust `ArraysArg` with it); `finish` takes `q_out = q_in + a.source[s]` where the pointer is set. `sweep_bytes` counts `size_of::<R>()` per cell for a plan with a source.

- [ ] **Step 1: Pin today's single bits** in `sweep_cuda.rs`: `without_sources_the_float_sweep_keeps_its_bits` (set 10 trees at 400 um, bolus, 40 steps, single, on an RTX 4090: the FNV-1a hash of `state()` pinned as `SWEEP_TREES_400_FLOAT_BITS`, recorded on main's code on hu-gpu; the doc comment says how to re-pin on another device as `TREES_400_PRESSURES` does).
- [ ] **Step 2: Write the failing tests:** `gpu_double_sweep_with_sources_equals_the_cpu_bit_for_bit` (`source_channel` both signs and set 10 trees at 1000 um with a uniform source of `-1e-9` per s on its unchanged flows, 40 steps: `state()`, `amounts()`, `boundary()`, continuity equal the CPU's bit for bit); `gpu_single_sweep_with_sources_balances_to_1e_6`; `the_counted_sweep_bytes_include_the_source` (a plan with a source counts 4 more bytes per cell in single, 8 in double).
- [ ] **Step 3: Run** on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel --test sweep_cuda`; expect FAIL. **Step 4: Implement.** **Step 5: Run** `-p voxel -p contracts` on hu-gpu; expect PASS with `SWEEP_TREES_400_FLOAT_BITS` and every existing GPU test unchanged.
- [ ] **Step 6: Commit** `feat(voxel): volume sources in the sweep on the GPU`.

### Task 7: The gadoxetate model page; PR 1

**Files:**
- Create: `docs/methods/voxel/gadoxetate.md`, `docs/methods/voxel/voxel-compartments.svg`, `docs/methods/voxel/coupling-split-step.svg`, `docs/methods/voxel/fluid-and-agent.svg`
- Modify: `zensical.toml` (nav: "The gadoxetate model" after "Cell models on the GPU"), `docs/methods/voxel/index.md` (link), `docs/examples.md` (the variant)

**Interfaces:** none in code. The page, in the prose style of the methods pages: the model's states, reactions and parameters (`gdeobdtpa_liver_bile.xml` and what the variant drops from `gdeobdtpa_liver.xml`); the voxel's three compartments of its tissue and their volumes in litres (Task 4's formulas, `LITRES_PER_UM3`); `atol` as a concentration; the coupling over one split step (blood field half step, bile field half step, cells, both halves again; the bile species linked exactly, the blood by the projection's residual); the trees A, P, V and B and where fluid and agent enter and leave; the fluid balance and the agent balance; the bile phase's parameters with their derivations from the spec (`beta`, `s`, `B_root`, viscosity; `k` named as calibrated in Task 14, which fills in its value). Figures hand-drawn as `run-pipeline.svg` (theme colours of `docs/stylesheets/extra.css`, included with `--8<--`): the voxel's compartments (tissue `theta V` split into blood, bile, hepatocytes; lumen `1 - theta`); the coupling scheme of a split step; fluid and agent from the A and P roots through tissue, hepatocytes and bile to the V and B roots.

- [ ] **Step 1: Write** the page and the figures.
- [ ] **Step 2: Run** `uvx --from zensical==0.1.3 zensical build --clean --strict`; expect no warning; open the built page and check each figure in the light and the dark theme (labels inside their boxes, no overlap, arrows meeting their boxes).
- [ ] **Step 3: Commit** `docs(voxel): the gadoxetate model page with its compartments, coupling and trees`.
- [ ] **Step 4: PR 1:** `scripts/check.sh`; on hu-gpu `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts`; PR with Task 2's store table and that output; review, fix, merge when green and reviewed.

---

### Task 8: B in the graph, its lumen carved

**Files:**
- Modify: `crates/voxel/src/graph.rs` (`rasterize`, `lumen_capsules`), `crates/voxel/src/problem.rs`, `crates/voxel/src/run.rs` (`tree_tag`), `crates/voxel/src/observe/lumen.rs`, `crates/voxel/tests/{graph,problem,perfusion,perfusion_cuda,accuracy}.rs` (re-recorded pins), `docs/methods/voxel/geometry.md`

**Interfaces:**
- Produces: `VesselGraph::rasterize(raw: &VesselTrees, grid: &Grid, viscosity_pa_s: f64, trees: &[TreeId]) -> Result<VesselGraph, VoxelError>` (the pieces, roots and terminals of `trees` alone; the blood passes `&[TreeId::A, TreeId::P, TreeId::V]`); `lumen_capsules(raw)` carves every tree, B included, in every trees-mode scene with `carve_lumen`; `tree_tag(TreeId::B) == "B_root"`. `terminal_points` (beads) keeps A, P and V.

- [ ] **Step 1: Write the failing tests:** `the_bile_graph_holds_the_biliary_tree_alone` (set 10 at 400 um, `&[TreeId::B]`: every node of tree B, one root, 11 terminals); `the_biliary_lumen_is_carved_from_the_tissue` (set 10 trees at 400 um: the summed lumen exceeds the A, P and V capsules' alone, made in the test with `Fractions::new`, by the B capsules' sampled volume to 1e-12 relative).
- [ ] **Step 2: Run** `--test graph --test problem`; expect FAIL. **Step 3: Implement.**
- [ ] **Step 4: Re-record** every pin the tissue change moves: on hu-gpu read and re-pin `TREES_400_PRESSURES` and `SWEEP_TREES_400_FLOAT_BITS`, locally `SWEEP_TREES_1000_BITS` and the pinned values of `accuracy.rs` and `perfusion.rs`; list each old and new value in the commit message.
- [ ] **Step 5: Run** `-p voxel -p contracts` locally and on hu-gpu; expect PASS.
- [ ] **Step 6: Commit** `feat(voxel): the biliary tree in the graph and its lumen carved from the tissue`.

### Task 9: The bile problem and its solve, the blood's sink

**Files:**
- Create: `crates/voxel/src/bile.rs` (`secreting`), `crates/voxel/tests/bile.rs`, `crates/voxel/tests/bile_cuda.rs`, `crates/voxel/tests/common/bile.rs`
- Modify: `crates/voxel/src/problem.rs`, `crates/voxel/src/perfusion/{mod,balance,cpu,cuda}.rs` (`Tissue::new` rhs, the imbalance with sources), `crates/voxel/src/run.rs` (the order of the solves), `crates/voxel/src/host.rs` (the bit set and the second problem), `crates/voxel/src/lib.rs`, `.config/nextest.toml`, `docs/methods/voxel/perfusion.md` (section "The bile phase")

**Interfaces:**
- Consumes: `Bile`, `Phase` (Task 3), `VolumeSource` (Task 5), `rasterize(.., trees)` (Task 8), `reduce::grid_sum` (A).
- Produces:
  - `PerfusionProblem` gains `pub phase: Phase` and `pub volume_source: Option<VolumeSource>`; `fractions` becomes `Arc<Fractions>` (the bile problem shares the blood's).
  - `PerfusionProblem::assemble_bile(spec: &VoxelSpec, bile: &Bile, raw: &VesselTrees, blood: &PerfusionProblem) -> Result<PerfusionProblem, VoxelError>`: `blood`'s grid and fractions; graph of B at `bile.viscosity`; faces with `sigma_b = k / viscosity`; wells at B's terminals (`bile.terminal_ball_um` else the scene's, B's share of `bile.terminal_conductance_total_um3_per_s_pa` from `voxel::problem::terminal_share(&graph, TreeId::B, total)`, the one division of every tree's total, which the blood's `terminal_conductances` calls too and which refuses a total on a graph without a B terminal, naming the key and tree 'B'; no second copy of the count); root at `root_pressure_pa`; no source yet.
  - `pub struct Secreting { pub voxels: Arc<[u64]>, pub dry_tissue_um3: f64 }`, `pub fn secreting(bile: &PerfusionProblem) -> Secreting` in `bile.rs`: the tissue voxels connected through open faces to a voxel of a B terminal's ball; `dry_tissue_um3` the tissue volume of the others (a brick sum).
  - `PerfusionProblem::with_secretion(self, secreting: &Secreting, rate_per_s: f64) -> PerfusionProblem`: the source on the secreting voxels; the bile problem takes `+s` and closes the faces of its dry voxels (no unknowns there), the blood takes `-s`.
  - `Tissue::new` adds each voxel's source to `rhs`; the imbalance (`balance.rs`, CPU and device) counts the sources with the roots, beads and wells; every solve fills `PerfusionSolution::volume_source` from the problem.
  - Errors: `VoxelError::Contract` "bile: the vessel set {path} has no biliary tree B (graphs/B.arrow), which drains the bile" and "bile: no tissue voxel reaches a ball of a terminal of B: nothing can secrete".
  - The run: assemble blood, then bile, `secreting`, `with_secretion` on both; on the CPU solve blood then bile; on a device solve blood, build its flows (freeing the solve's arrays), then solve bile (Task 10 builds its flows).

- [ ] **Step 1: Write the failing tests** in `tests/bile.rs` (set 10 trees at 1000 um, CPU, double, `k` 1e-3 um^2 for the tests): `the_bile_root_drains_what_the_tissue_secretes` (B root's outflow equals `s` times the secreting tissue volume to 1e-9 relative); `bile_pressures_above_the_root_scale_with_the_secretion` (`s` and `2 s`: every voxel's `p - p_root` doubles to 1e-9 relative); `arterial_and_portal_inflow_equal_venous_and_biliary_outflow` (`|A + P - V - B| / (A + P) <= 1e-9`); `a_tissue_component_without_a_biliary_ball_secretes_nothing` (Review Focus 2: before `secreting`, the test closes the bile problem's faces across a plane one side of which holds no B ball voxel: that side's bits unset, `dry_tissue_um3` its tissue volume, the solve converges, its bile pressures NaN, its blood without sink); `a_vessel_set_without_a_biliary_tree_is_refused_naming_it` (a copy of set 10 without `B.arrow`); `secreting_is_the_same_on_one_and_four_threads`. In `tests/bile_cuda.rs`: `the_bile_solve_on_the_gpu_in_double_matches_the_cpu` (`perfusion_cuda.rs`'s `assert_matches` at 1e-10); `the_blood_solve_with_its_sink_on_the_gpu_matches_the_cpu`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test bile`; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and `--test bile_cuda --test perfusion_cuda` on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the bile solve with secretion and the blood's matching sink`.

### Task 10: The bile field, the summary of the bile and the fluid balance

**Files:**
- Modify: `crates/contracts/src/voxel_summary.rs`, `crates/voxel/src/transport/plan.rs` (`voxel_field` with the bile, boundaries by the plan), `crates/voxel/src/run.rs` (fields by phase, the two flows, the summary, the refusal of Task 3 removed for fields; a bile link stays refused until Task 11), `crates/voxel/src/run/{steps,transport}.rs` (totals by phase and boundary), `crates/voxel/tests/{bile,bile_cuda,run_cuda}.rs`, `crates/slidesim/tests/cli.rs`, `docs/methods/voxel/transport.md`, `docs/usage.md`, `schemas/`

**Interfaces:**
- Consumes: the bile problem and solution (Task 9), `Transport::on_parts` (A).
- Produces:
  - A field of the bile phase is planned on the bile problem and flows (`TransportPlan::new(bile_problem, bile_flow, field, options)`): storage `beta theta V`, diffusion `d beta h hmean(theta)`, its own sweep order, B's lumen as its nodes, the one boundary `B_root` (inflow 0). On a device the bile flows are built after the bile solve (`DeviceFlows::build(&bile_problem, bile_on_device, gpu)`), shared by every bile field.
  - Totals by phase: `<id>.amount.<phase>` (`blood` or `bile`), `<id>.amount.lumen`, `<id>.inflow.<tag>` and `<id>.outflow.<tag>` per boundary of its plan; for a bile field `<id>.outflow.B_root` is the excreted amount.
  - Summary: `VoxelPerfusionSummary.roots` holds `B_root` (pressure and flow from the bile solve); `VoxelPerfusionSummary.bile: Option<VoxelBileSummary>` with `iterations, residual, imbalance, imbalance_tolerance, secretion_um3_per_s, dry_tissue_um3, highest_pressure_pa, terminal_flows`; `VoxelPerfusionSummary.fluid: Option<VoxelFluidBalance>` with `inflow_um3_per_s` (A + P), `venous_um3_per_s`, `biliary_um3_per_s`, `secretion_um3_per_s`, `residual` (`(A + P - V - B) / (A + P)`); `VoxelTransportSummary.phase: Phase`; `VoxelPhases.bile` (the bile solve's time). `voxel-summary/1` changes in place (unreleased); if A has moved the version, these keys go into A's.

- [ ] **Step 1: Write the failing tests:** `a_bile_field_leaves_through_the_biliary_root_and_balances` (set 10 at 1000 um, a bile field at 1 mM initially, 600 s, double: the field's residual within 1e-12, `outflow.B_root` positive and increasing); `agent_free_secretion_dilutes_the_bile` (that field never exceeds 1 mM and its amount falls at every curve time); `a_blood_field_with_the_sink_still_balances_to_1e_12`; `the_partitioned_cpu_sweep_of_a_bile_field_equals_the_whole_bit_for_bit` (A's `Transport::on_parts`, X with 3 cards and Z with 2: `state()`, `amounts()`, `boundary()` bit for bit); `gpu_double_bile_field_equals_the_cpu_bit_for_bit` (`bile_cuda.rs`); in `cli.rs` `a_bile_study_reports_the_bile_and_the_fluid_balance` (summary: roots `A_root, P_root, V_root, B_root`, `bile.secretion_um3_per_s` equal to `B_root`'s flow to 1e-9, `fluid.residual <= 1e-9`, totals hold `ged_bile.outflow.B_root`).
- [ ] **Step 2: Run** `--test bile` and the cli test; expect FAIL. **Step 3: Implement**; regenerate the schemas. **Step 4: Run** locally and `--test bile_cuda --test run_cuda` on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): fields of the bile phase, the excreted amount and the fluid balance`.

### Task 11: Cells with two coupled species

**Files:**
- Modify: `crates/voxel/src/cells/{mod,model,coupling,cpu,gpu}.rs`, `crates/voxel/kernels/cells.cu`, `crates/voxel/src/run.rs` (the refusal of a bile link removed), `crates/voxel/src/run/{steps,transport}.rs`, `crates/voxel/tests/{cells_model,cells,cells_run,cells_cuda}.rs`, `docs/methods/voxel/cells.md`, `docs/methods/voxel/gadoxetate.md`

**Interfaces:**
- Produces:
  - `CellModel.link`/`field` replaced by `pub links: Vec<CellLink>` (the blood link first), `pub struct CellLink { pub state: usize, pub field: String, pub phase: Phase }`; `law` is the law holding the blood link, which must hold the bile link (refused: `VoxelError::Cells` "the cells' bile species '{b}' and blood species '{s}' are in different conservation laws: the voxel closes through one law"); `stored` every state but the links.
  - `couple`: before, `y[bile] = A_bile * LITRES_PER_UM3` and its term of `T` from `A_bile` in double; after, species below 0 to 0, each law's states but the links scaled onto its total, the bile field takes `A_bile' = y[bile] / LITRES_PER_UM3` (`u = A' / S_bile`, register in single), the blood `A' = (T - rest - w_bile y[bile]) / w_blood / LITRES_PER_UM3` (0 below 0, as today). `cells.cu` repeats it; the cells hold the bile field's voxel-to-slot map.
  - `Cells::step(&mut self, blood: &mut Transport, bile: Option<&mut Transport>, t0: f64, t1: f64) -> Result<(), VoxelError>`; `steps.rs` advances both linked fields to the half, the cells, both to the end.
  - With a bile link the blood field's `<id>.residual` is the balance of the law over both fields and the cells (blood, lumen, cells, bile, B lumen; inflow at A and P, outflow at V and B, both continuities); the bile field reports no residual of its own.

- [ ] **Step 1: Write the failing tests:** `two_links_keep_every_voxel_closed` (`cells.rs`: random voxels, double: the law's total in mmol before and after `couple` equal to 1e-15 relative, the bile amount after equals `y[bile] / LITRES_PER_UM3` bit for bit); `links_in_different_laws_are_refused` (inline model); `the_gadoxetate_variant_couples_ged_ext_and_ged_bi` (`cells_model.rs`); `a_bile_study_with_cells_balances_to_1e_12` (`cells_run.rs`: set 10 at 1000 um, the variant, 300 s, double: the residual within 1e-12, no negative concentration in any field or state); `gpu_double_two_links_equal_the_cpu_bit_for_bit` and `two_links_in_float_drift_less_than_1e_6_per_hour` (`cells_cuda.rs`, as B's one-link tests).
- [ ] **Step 2: Run** `--test cells --test cells_model --test cells_run`; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and `--test cells_cuda` on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the cells coupled to the blood and the bile`.

### Task 12: Observation of the bile

**Files:**
- Modify: `crates/voxel/src/observe/{mod,cpu,gpu,lumen,signal}.rs`, `crates/voxel/kernels/observe.cu`, `crates/voxel/tests/{observe,observe_cuda}.rs`, `docs/methods/voxel/observation.md`

**Interfaces:**
- Produces: the lumen map per phase (`LumenMap::of(problem)` for the blood and the bile problem); per agent its terms by its field's phase, in a fixed order: a blood field its blood (`phi theta`), its lumen (A, P, V) and its cells (`(1 - phi - beta) theta`); a bile field its bile (`beta theta`, r1 `Shares.bile`, default the blood table's at `field_t`) and its lumen (B, r1 `Shares.lumen`, default its bile's). A bile field's images and region curves come as any field's; the image weight of a bile field is its bile volume (`ImageWeight::Bile`).

- [ ] **Step 1: Write the failing tests:** `the_mri_counts_the_agent_in_bile_with_its_share` (one voxel of tissue 0.9, `phi = 0.15`, `beta = 0.005`, bile 2 mM, nothing else: `r1 = r1_0 + r1_bile * 0.005 * 0.9 * 2` exactly, the signal `spgr` of it); `the_hepatocytes_share_shrinks_by_the_bile` (cells' term with `(1 - phi - beta)`); `a_bile_field_has_region_curves_and_images`; `gpu_mri_with_bile_matches_the_cpu_to_1e_10` (`observe_cuda.rs`).
- [ ] **Step 2: Run** `--test observe`; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and `--test observe_cuda` on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the MRI, CT and regions count the agent in bile`.

### Task 13: Memory of the bile phase

**Files:**
- Modify: `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/run/transport.rs` (`ensure_fields_fit`), `crates/voxel/src/host.rs`, `crates/voxel/tests/run_cuda.rs`, `docs/methods/voxel/transport.md` (memory), `docs/usage.md`

**Interfaces:**
- Produces: `memory::bile_solve_bytes(problem: &PerfusionProblem, precision: Precision) -> u64` (the perfusion solve's count for the bile problem); `ensure_fields_fit` counts in order the blood solve, the blood flows with the bile solve, both flows with every field's transport, the cells (the second link's map) and the observation, and refuses the largest that does not fit with the phase named; the host count adds the secreting bit set and the bile problem.

- [ ] **Step 1: Write the failing tests:** `a_bile_study_that_cannot_fit_is_refused_before_the_solve` (fake free memory one granule below the count: the error names the bile phase); in `run_cuda.rs` `the_bile_phase_counts_what_it_adds` (set 10 trees with bile at 400 um, single and double: counted `>= added` and `<= 1.02 * added`, as the existing gates).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the device and host memory of the bile phase counted`.

### Task 14: The permeability of the bile, the shipped bile study

**Files:**
- Create: `crates/voxel/examples/bile_calibration.rs`, `testdata/studies/voxels/vessels_10_ged_trees_bile.study.json`
- Modify: `crates/contracts/src/study.rs` (`Bile::k` default with its derivation), `crates/contracts/tests/contracts.rs`, `docs/methods/voxel/{perfusion,gadoxetate}.md`, `docs/examples.md`, `schemas/`

**Interfaces:**
- Consumes: the perfusion values of `feat/perfusion-calibration` on main (stop if not merged).
- Produces: `bile_calibration --study PATH --voxel-um UM --target-pa 2000 [--device cpu|cuda]`: secant iterations on `log k` of the bile solve alone until the highest bile pressure is within 1 % of the target; prints each `k` and highest pressure. `pub const BILE_K_UM2: f64` (the set 10 value at 100 um, its derivation in the doc comment), `Bile.k` defaults to it. The shipped study: the trees scene at 400 um, the variant model, `cells.species` `ged_ext -> ged` and `ged_bi -> ged_bile`, `volumes.bile: "Vbi"`, a bile field `ged_bile` (`phase: bile`, diffusion 300), `bile` with the defaults, the MRI agents `ged` (cells `ged`) and `ged_bile`, 1800 s, outputs every 10 s with the `images` selection of Task 2's measurement (every 10 s `ged`, `ged_bile`, `cells.ged`, `mri` from level 1; all from level 0 at 0, 600, 1200 and 1800 s), single.

- [ ] **Step 1: Write the example** `bile_calibration` and run it once on set 10 at 1000 um on the CPU; expect it to converge and print its iterations.
- [ ] **Step 2: Calibrate** on hu-gpu (one free card): set 10 at 400, 200 and 100 um; record the table (`k`, highest pressure, iterations) in `perfusion.md`; the 100 um value is `BILE_K_UM2`.
- [ ] **Step 3: Write the failing tests:** `the_bile_k_defaults_to_the_calibrated_value`; in `bile.rs` `the_calibrated_k_gives_a_highest_bile_pressure_near_2_kpa` (set 10 at 400 um: within 10 % of 2000 Pa, the 400 um value of the table); `the_shipped_bile_study_is_checked` (`Study::load` and `check_voxels`).
- [ ] **Step 4: Run**; expect FAIL. **Step 5: Implement** the default and the study; regenerate the schemas. **Step 6: Run**; expect PASS.
- [ ] **Step 7: Commit** `feat(voxel): the calibrated permeability of the bile and the shipped bile study`.

### Task 15: The runs of the hepatobiliary phase; PR 2

**Files:**
- Modify: `docs/methods/voxel/{transport,gadoxetate,store}.md`, `docs/usage.md`, `docs/slurm.md` (the bile runs as an example), `scripts/slurm/bile.list`

**Interfaces:** none in code; the gates are the spec's.

- [ ] **Step 1: Run set 10 at 200 um on one RTX 4090 on hu-gpu** (release CLI, single): the shipped bile study with `--voxel-um 200`; and the same study without `bile` (and without the bile field and link) as the reference of the blood solve's and one field's time.
- [ ] **Step 2: Run sets 10, 100 and 1000 at 100 um on one A100 80 GB** through `docs/slurm.md`: the vessel sets 100 and 1000 (`/data/koeniglab/vascular_trees/julia/julia_vessel_trees/Rectangle_quad/Rectangle_quad_{100,1000}`) copied under `/lustre/biologie/<user>/vessels/`, scenes pointing at them, studies derived from the shipped one; `GPU=a100 scripts/slurm/submit.sh array scripts/slurm/bile.list`; then `scripts/slurm/fetch.sh` with `--no-store` for the logs and the summaries. Set 10000 once its perfusion solves in single (fixed separately); otherwise record why not.
- [ ] **Step 3: Check the gates** from each `summary.json` and `du -sb result.zarr`: bile solve time at most the blood solve's; the bile field's steps at most the blood field's; `fluid.residual <= 1e-9`; every field's residual within 1e-6 in single; store at most 30 GB per run at 100 um; the device peak against Task 13's count and the spec's estimate (about 180 bytes per voxel, 36 GB for set 1000). A missed gate: stop and report the numbers for a ruling.
- [ ] **Step 4: Record** the table (per run: voxels, device peak per voxel, phase times, bile pressure range, excreted fraction at 1800 s, store bytes) in `transport.md` (memory), `gadoxetate.md` (results) and `usage.md`.
- [ ] **Step 5: Commit** `docs(voxel): the hepatobiliary runs of sets 10, 100 and 1000`; then `scripts/check.sh`, the hu-gpu test run, PR 2 with the table and that output; review, fix, merge when green and reviewed.
