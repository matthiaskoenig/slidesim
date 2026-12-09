# Voxel Runs That Explain Themselves Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every voxel run writes into its store a run record (simulation, engine, voxels, composition, settings, runtimes, infrastructure), its inputs and a description of each image; the voxel viewer shows them, draws the vessels as tubes and plays smoothly at chosen speeds with a loop; new reference runs carry it all.

**Architecture:** The engine builds the record from what the run already holds (the study as loaded, the problem, the graph, the device) in a new module `voxel::provenance`, writes its fixed parts with `Store::create` and its runtimes with `Store::finish`, and writes each image's description where the image group is made. The contracts crate defines the record's and the descriptions' types (schemas via the generator). The viewer reads them with the store's metadata.

**Tech Stack:** Rust (voxel, contracts), zarrs, serde/schemars; TypeScript/Vue/WebGPU (viewer/voxel), Playwright.

**Spec:** `docs/superpowers/specs/2026-12-09-voxel-provenance-design.md`

## Global Constraints

- The contract stays `result/3`; the additions are attributes and files only.
- The run record lives under the root attribute `slidesim.provenance`; each image's description in its group's attribute `slidesim`; the inputs as plain files under `inputs/`.
- No secrets: no environment variables, no tokens; inputs by file name and SHA-256, never by absolute path.
- A store is byte for byte the same on any number of threads except the record's `runtimes`, `infrastructure` and `run` sections.
- The commit at build time (`git rev-parse HEAD`, dirty flag); without `.git`: `commit: null`.
- Infrastructure read without root rights and without new system dependencies.
- Playback speeds 0.5, 1, 2, 5, 10 output times per second; default 1; loop off by default.
- Schemas only through `cargo run -p contracts --example write-schemas`.
- Never the em dash; no attribution lines anywhere.

## Review Focus

1. **A run that fails after the store is created** (a cell step error at the last split step): no half-written record is left behind; the store is removed as today.
2. **A study without cells, MRI or bile**: the record and the descriptions name only what the run has; no empty or `null`-filled sections for absent parts beyond the documented ones.
3. **A store written before this plan** opened in the viewer: every panel works, the About panel and the info buttons say "not recorded".
4. **A run on the CPU**: the infrastructure has no devices, the NVRTC version is absent, nothing fails for want of CUDA.
5. **Playback at 10 output times per second on the integrated GPU**: it slows to what the bricks allow instead of showing blank or stale frames, and says so.

---

## PR 1: the engine writes the record, the inputs and the descriptions

### Task 1: The record's and the descriptions' contract types

**Files:**
- Modify: `crates/contracts/src/result3.rs`, `crates/contracts/src/lib.rs` (exports), `docs/contracts.md` (result/3: the new keys), schemas via the generator
- Test: `crates/contracts/tests/contracts.rs`

**Interfaces:**
- Produces (in `contracts`): `pub struct Provenance { pub simulation: SimulationRecord, pub engine: EngineRecord, pub voxels: VoxelsRecord, pub composition: CompositionRecord, pub settings: serde_json::Value, pub run: RunRecord, pub runtimes: Option<RuntimesRecord>, pub infrastructure: InfrastructureRecord }`;
  `SimulationRecord { study: InputFile, scene: InputFile, vessels: InputFile, cell_model: Option<InputFile> }`, `InputFile { name: String, sha256: String, bytes: u64, stored: Option<String> /* path under inputs/ */ }`;
  `EngineRecord { version: String, commit: Option<String>, dirty: Option<bool>, profile: String, rustc: String, cuda: bool }`;
  `VoxelsRecord { min_um: [f64;3], voxel_um: f64, dims: [usize;3], levels: Vec<[usize;3]>, voxels: u64 }`;
  `CompositionRecord { tissue_voxels: u64, tissue_um3: f64, blood_um3: f64, bile_um3: Option<f64>, lumen_um3: BTreeMap<String /* tree letter */, f64>, pieces: BTreeMap<String, u64>, terminals: BTreeMap<String, u64>, roots: BTreeMap<String, u64>, beads: u64, secreting_voxels: Option<u64> }`;
  `RunRecord { started_utc: String, ended_utc: Option<String>, command: Vec<String>, threads: usize, ranks: usize }`;
  `RuntimesRecord { phases: BTreeMap<String, f64>, fields: Vec<FieldRuntime>, host_peak_bytes: Option<u64>, device_peak_bytes: Vec<u64> }`, `FieldRuntime { field: String, plan_s: f64, steps_s: f64, output_s: f64 }`;
  `InfrastructureRecord { host: String, os: String, kernel: String, cpu: String, cores: usize, memory_bytes: u64, devices: Vec<DeviceRecord> }`, `DeviceRecord { index: usize, name: String, compute_capability: [i32;2], memory_bytes: u64, driver: String, cuda_runtime: Option<String>, nvrtc: Option<String> }`;
  `pub struct ImageInfo { pub long_name: String, pub units: String, pub kind: ImageKind /* field | cell_state | observation | property */, pub description: String, pub derivation: Derivation }`, `Derivation { method: String, inputs: Vec<DerivationInput>, parameters: Vec<Parameter>, level: Option<u32> }`, `DerivationInput { name: String, compartment: Option<String>, role: String }`, `Parameter { name: String, value: f64, units: String, source: Option<Source> }`, `Source { citation: String, doi: Option<String> }`; `Result3Meta` gains `provenance: Option<Provenance>` (`skip_serializing_if = "Option::is_none"`).

- [ ] **Step 1: Write the failing tests:** `a_result3_meta_with_provenance_round_trips` (serialize, deserialize, equal; `provenance` absent when `None`), `an_image_info_round_trips_with_its_sources`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p contracts provenance image_info`; Expected: FAIL (types missing).
- [ ] **Step 3: Implement** the types with rustdoc per field (units in the doc), schemas via `write-schemas`, `docs/contracts.md` result/3: a table of the record's sections and of `ImageInfo`.
- [ ] **Step 4: Run** the tests and `scripts/check.sh --fast`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(contracts): the run record and the image descriptions of result/3`.

### Task 2: Engine and infrastructure, read where the run runs

**Files:**
- Create: `crates/voxel/build.rs` (commit, dirty, rustc, profile into `env!`s), `crates/voxel/src/provenance/mod.rs`, `crates/voxel/src/provenance/host.rs`
- Modify: `crates/voxel/src/lib.rs`, `crates/voxel/src/cuda/mod.rs` (driver, runtime and NVRTC versions of a `CudaDevice`)
- Test: `crates/voxel/tests/provenance.rs` (new), `crates/voxel/tests/run_cuda.rs`

**Interfaces:**
- Produces: `pub fn engine_record() -> contracts::EngineRecord`; `pub fn infrastructure(devices: &[&CudaDevice]) -> contracts::InfrastructureRecord` (host name from `/proc/sys/kernel/hostname`, OS from `/etc/os-release` `PRETTY_NAME`, kernel from `/proc/sys/kernel/osrelease`, CPU from `/proc/cpuinfo` `model name`, cores `std::thread::available_parallelism`, memory `/proc/meminfo` `MemTotal`; each unreadable item `"unknown"` / 0, never an error); `impl CudaDevice { pub fn versions(&self) -> (String /*driver*/, Option<String> /*runtime*/, Option<String> /*nvrtc*/) }` (driver from `cuDriverGetVersion`, NVRTC from `nvrtcVersion`, as `"13.0"`).
- `build.rs`: `cargo:rerun-if-changed` on `.git/HEAD` and the ref it names; `git` absent or failing: no commit.

- [ ] **Step 1: Write the failing tests:** `the_engine_record_names_this_build` (version = `CARGO_PKG_VERSION`, commit 40 hex chars or `None`, profile `debug`/`release`, rustc starts with `rustc `); `the_infrastructure_of_a_cpu_run_has_no_devices` (host non-empty, cores >= 1, memory > 0, devices empty); in run_cuda.rs `a_device_record_names_its_card_and_versions` (name non-empty, cc >= [7,0], driver like `\d+\.\d+`, nvrtc `Some`).
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test provenance`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** locally, and on hu-gpu `-p voxel --test run_cuda a_device_record` (one free card, `SLIDESIM_REQUIRE_CUDA=1`); Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the engine and the machine a run runs on, read for its record`.

### Task 3: The run record and the inputs in the store

**Files:**
- Modify: `crates/voxel/src/provenance/mod.rs` (record assembly), `crates/voxel/src/run.rs` (assemble at `Store::create`, runtimes at the end), `crates/voxel/src/store/mod.rs` (`Store::create` writes `inputs/`, `Store::finish_with(runtimes)` rewrites the root attributes), `crates/slidesim/src/...` (the CLI passes its argv), `docs/methods/voxel/store.md`
- Test: `crates/voxel/tests/provenance.rs`, `crates/voxel/tests/store.rs` (thread-identity test leaves out the three sections), `crates/slidesim/tests/cli.rs`

**Interfaces:**
- Consumes: Task 1's types, Task 2's `engine_record`, `infrastructure`.
- Produces: `pub fn composition(problem: &PerfusionProblem, bile: Option<&PerfusionProblem>, secreting: Option<&Secreting>) -> CompositionRecord` (tissue volume = Σ tissue fraction × h³, blood = porosity × tissue, bile = bile fraction × tissue, lumen per tree from the lumen samples, graph counts per tree); `pub fn input_file(path: &Path, stored: Option<&str>) -> io::Result<InputFile>` (SHA-256 via the `sha2` crate already in the workspace, else add it); `Store::create(out, grid, meta, inputs: &[(&str, &[u8])])` writes each as `inputs/<name>`; `Store::finish_with(self, runtimes: RuntimesRecord)`; `RunOptions.command: Vec<String>` (from the CLI; tests pass `[]`).
- Settings: `serde_json::to_value(&study)` of the loaded `Study` (defaults filled); written also as `inputs/study.resolved.json`; the study, scene and cell model files as written under `inputs/` by name.

- [ ] **Step 1: Write the failing tests:** `a_run_s_store_holds_its_record_and_inputs` (CPU, set 10 trees 1000 um, 1 s: `provenance.simulation.study.sha256` equals the file's; `inputs/<study name>` bytes equal the file; `inputs/study.resolved.json` parses as a `Study`; `voxels.dims` the grid's; `composition.tissue_um3` equals Σ tissue fraction × h³ within 1e-9 relative; `pieces` per tree equal the graph's; `runtimes.phases` has `transport` and `total`; `engine.version` set; no absolute path anywhere in the record (scan the JSON for `/home`, `/datam2`, `/tmp`)); `a_bile_run_s_record_has_the_bile` (bile volume and secreting voxels present); store.rs `the_store_does_not_depend_on_the_writer_threads` keeps passing with the three sections removed before comparing `zarr.json`; `a_failed_run_leaves_no_record` (the existing failing-run test also asserts no store).
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test provenance --test store`; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests, `scripts/check.sh --fast`; hu-gpu `-p voxel -p contracts` plain and poisoned; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the store holds the run's record and its inputs`.

### Task 4: A description of every image

**Files:**
- Create: `crates/voxel/src/provenance/images.rs`
- Modify: `crates/voxel/src/store/mod.rs` (`image()` takes an `&ImageInfo` and writes it as the group's `slidesim` attribute), `crates/voxel/src/run.rs` and `crates/voxel/src/observe/*` (the infos made where the images are), `crates/voxel/src/cells/model.rs` (the model's id, name, MIRIAM references and SBO terms, and each stored species' name, compartment, units, from the SBML file: an XML reader already in the workspace, else `roxmltree`), `docs/methods/voxel/store.md`, `docs/methods/voxel/observation.md`
- Test: `crates/voxel/tests/provenance.rs`, `crates/voxel/tests/observe.rs`

**Interfaces:**
- Produces: `pub fn field_info(field: &FieldSpec, study: &Study) -> ImageInfo`; `pub fn cell_state_info(model: &ModelInfo, state: &str, coupling: &CellsSpec) -> ImageInfo`; `pub fn mri_info(protocol: &MriProtocol, agents: &[ResolvedAgent]) -> ImageInfo` (method "spoiled gradient echo"; inputs per agent and compartment — blood, cells, bile, lumen of A, P, V, B as the run has them — with role `"agent concentration"`; parameters TR, TE, flip, M0, T1, T2*, field strength, and per agent and compartment r1 and r2* with source: the study's own value → `Source { citation: "the study", doi: None }`, the default tables → Ziemian 2021 `10.1002/nbm.4401`; `level` the MRI level); `pub fn ct_info(...)`; `pub fn property_info(name: &str, perfusion: &Perfusion, bile: Option<&Bile>) -> ImageInfo` for pressure, pressure_bile, the velocities, the fractions, bead_tag; `pub struct ModelInfo { id, name, references: Vec<String>, sbo: Vec<String>, species: BTreeMap<String, (name, compartment, units)> }`.
- Every image group a store writes has its `slidesim` attribute; `Store::finish` refuses a store with an image without it.

- [ ] **Step 1: Write the failing tests:** `the_mri_says_where_its_signal_comes_from` (bile study at 1000 um, MRI and cells: `fields/mri` info's inputs include `ged` in `blood`, `cells.ged` in `cells`, `ged_bile` in `bile` and the lumen of `B`; parameters include `r1` for each with the value the signal used (5.6 for bile at 3 T, with DOI `10.1002/nbm.4401`) and TR, TE, flip; `level` = the protocol's); `every_image_of_a_store_has_its_description` (for each name in `fields` and `properties`: `long_name`, `units`, non-empty `description`); `a_cell_state_names_its_sbml_species_and_model` (`cells.ged`: the species id, its compartment, the model's id); `a_study_without_mri_has_no_mri_description`.
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test provenance --test observe`; Expected: FAIL.
- [ ] **Step 3: Implement**; the texts in English, one paragraph each, in the project's style.
- [ ] **Step 4: Run** the tests, `scripts/check.sh --fast`, hu-gpu suites; Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): every image of a store says what it is and where it comes from`; PR 1: review, fix, full `scripts/check.sh`, PR, CI green, merge.

## PR 2: the viewer shows it, draws tubes and plays

### Task 5: The About panel and the information of a variable

**Files:**
- Modify: `viewer/voxel/store/meta.ts` (`provenance?: Provenance`, `VoxelImage.info?: ImageInfo`, read from the attributes), `viewer/voxel/store/open.ts` (`inputUrl(name): string`), `viewer/voxel/ui/VoxelApp.vue` (an "About this run" button and panel), `viewer/voxel/ui/VoxelPanel.vue` (an `i` button by the variable opening its description, derivation, parameters with sources; units in the legend from `info.units`), `scripts/fixture-voxel.ts` (provenance and infos in fixtures), `docs/viewer.md`
- Create: `viewer/voxel/ui/AboutRun.vue`, `viewer/voxel/ui/ImageInfo.vue`
- Test: `viewer/test/voxel-store.test.ts`, `viewer/e2e/voxel-app.spec.ts`

**Interfaces:**
- Consumes: Task 1's JSON shapes (TS interfaces mirror the Rust types' serde names).
- Produces: `interface Provenance`, `interface ImageInfo` in `meta.ts`.

- [ ] **Step 1: Write the failing tests:** unit `a_store_s_provenance_and_image_infos_are_read`, `a_store_without_them_reads_as_not_recorded`; e2e `the_about_panel_shows_the_run_s_record` (sections Simulation, Engine, Voxels, Composition, Settings, Runtimes, Infrastructure; an input's link downloads its bytes), `the_mri_info_names_its_inputs_and_r1_with_sources` (texts from the fixture's info), `an_old_store_says_not_recorded`.
- [ ] **Step 2: Run** `npx vitest run test/voxel-store.test.ts` and the e2e; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the voxel viewer shows how a run and each of its variables came about`.

### Task 6: The vessels as tubes

**Files:**
- Modify: `viewer/voxel/render/engine.ts` (tubes in the volume and iso views, from `vessels()` with the lumen colours), `viewer/voxel/gpu/volume-pass.ts` and `shaders/volume.wgsl` (a depth input: a ray ends at the tubes' depth), `viewer/voxel/gpu/iso-pass.ts` (tubes in its depth), `viewer/voxel/ui/VoxelPanel.vue` (a menu: tubes, lines, none; colour by lumen or tree)
- Consumes: `viewer/src/gpu3d/tubes.ts` (`tubeSet`, `TubePass`) as they are.
- Test: `viewer/e2e/voxel-app.spec.ts`, `viewer/e2e/voxel-volume.spec.ts`

- [ ] **Step 1: Write the failing tests:** `the_vessels_are_tubes_of_their_radius` (fixture vessels of radius 20 and 10 um at a known place: the screenshot's tube width in pixels at the fixture's scale within 2 px of 2 r / um per px), `the_volume_ends_at_a_tube` (harness: a volume behind a tube shows the tube's colour, not the volume's, in the tube's pixels), `the_cutaway_cuts_the_tubes`.
- [ ] **Step 2: Run**; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**, and the perf gates (turning stays under 16 ms with tubes on the 200 um run); Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): the voxel viewer draws the vessels as tubes of their radii`.

### Task 7: Playback at a speed, in a loop, without blank frames

**Files:**
- Modify: `viewer/voxel/ui/VoxelApp.vue` (speed menu 0.5, 1, 2, 5, 10 per s; loop toggle; the clock steps only when `shownAt(next)` at the playback level; a note when the store cannot keep the speed), `viewer/voxel/render/engine.ts` (`prefetch` of the next `k` times, `k = ceil(speed × 1 s)` up to 8, at the playback level: the coarsest level whose bricks the measured brick rate delivers within the step), `viewer/voxel/ui/state.ts` (`speed`, `loop` in the URL), `docs/viewer.md`
- Test: `viewer/test/voxel-ui.test.ts`, `viewer/e2e/voxel-app.spec.ts`, `viewer/e2e/voxel.perf.ts`

- [ ] **Step 1: Write the failing tests:** unit `the_speed_and_loop_round_trip_in_the_url`; e2e `playback_loops_to_the_first_time`, `playback_at_a_speed_steps_at_its_interval` (fixture, 2 per s over 6 steps: intervals 500 ms within 15 %); perf `playback_of_the_reference_runs_shows_every_time` (200 and 100 um, 4 panels, 2 per s, 20 steps: no step drawn before its time's bricks at the playback level, intervals within 10 % of 500 ms; at 10 per s the viewer slows and its note says so).
- [ ] **Step 2: Run**; Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): playback at a speed and in a loop, the next times loaded ahead`; PR 2: review, fix, full `scripts/check.sh`, PR, CI green, merge.

## After the PRs

### Task 8: The reference runs

**Files:**
- Create: `/datam2/workspaces/slidesim-reference/<name>/` (four runs), `docs/viewer.md` (a section listing them and how to open them)

- [ ] **Step 1:** On hu-gpu (one free RTX 4090, single precision), from main: set 10 trees with bile over 1800 s at 200 um and at 100 um, set 10 trees without bile at 200 um, the docs example at 1000 um.
- [ ] **Step 2:** Copy the stores to `/datam2/workspaces/slidesim-reference/`; check each with the viewer: the About panel complete, `mri`'s info as Task 4 specifies, the flow on, the tubes on, playback at 2 per s smooth.
- [ ] **Step 3:** Point the perf gates' default stores at them (`viewer/e2e/voxel.perf.ts`), run the gates, update the gate table in `docs/viewer.md`; PR, CI, merge.
