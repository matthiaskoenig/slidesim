# slidesim: driven coupling of the cells to their blood - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the cells of a slidesim run follow the transported blood instead of keeping their own
copy, so that split steps of 120 s are as accurate as 5 s, the states at the outputs are
meaningful, every concentration stays non-negative, in the capacity-limited and the flow-limited
regime.

**Architecture:** sbmlsim-core gains driven species (a load-time transform of the IR: a driven
species reads a linear path given through parameters, an accumulator state counts its exchange)
on the engine, the C QFunction and the kernel (contract `kernel/2`), released as 0.44.0. slidesim
makes its transport positivity preserving (algebraic flux correction instead of SUPG, lumped
mass, BDF2 with a BDF1 fallback), gives `pde::Problem` per-element sink and source terms,
checkpoints and an `exchange` balance term, and replaces the Strang coupling by the driven
coupling: transport with a predicted clearance coefficient, cells driven by the field's path,
accept or repeat, exact correction.

**Tech Stack:** as milestone 4 (Rust 1.100.0, PETSc v3.26.1 with Mmg, libCEED v1.1.2, MPI,
cargo-nextest, zarrs, wasi-sdk 34.0, wasmtime in `wasm/host`, Node 24, Playwright), sbmlsim-core
crates by git `tag`.

**Spec:** `docs/superpowers/specs/2026-11-28-slidesim-driven-coupling-design.md` (binding).

## Global Constraints

- Every constraint of the milestone 4 plan holds (MIT, pinned PETSc/libCEED, fmt, clippy with
  `-D warnings`, all tests at every commit, collective errors, `MPI_Abort` in the CLI, units um,
  s, mM, no liver-specific code outside test data and studies, deterministic meshes).
- No agent attribution anywhere (no `Co-Authored-By`, no "Generated with"); never the em dash.
- No backwards compatibility (the user's rule): `kernel/1` is replaced by `kernel/2`; SUPG is
  replaced, not kept as an option; `cells.coupling: "split"` exists only until Task 11 removes it.
- No negative concentrations, in fields and cell states, in every regime, on 1, 2 and 3
  processes. Mass balances exact over every output interval.
- Parity: 1, 2 and 3 processes within 1e-10 relative at the test settings (fixed transport
  steps, linear solves and cells to 1e-12).
- The browser build agrees with native as in M4 (mesh bitwise, fields within 1e-5 of their
  maximum, cells within `1e-4 |y| + 1e-8`; Node against the wasmtime host bitwise).
- Machine (shared, the user's rule): at most 10 CPUs in total. Two tracks run in parallel, each
  capped at 5 CPUs: track A (sbmlsim-core) `taskset -c 0-4 nice -n 10`, track B (slidesim pde)
  `taskset -c 5-9 nice -n 10`; `CARGO_BUILD_JOBS=5`, nextest `--test-threads 2`, MPI -n <= 3.
  When one track runs alone it may use 0-9 with `CARGO_BUILD_JOBS=10` and `--test-threads 4`.
  Short runs only; no child process outlives its launcher (`scripts/lib/proc.sh`, check with
  `pgrep -fa 'slidesim|mpiexec|nextest'` after every run).
- slidesim before every push: `scripts/check.sh` (CI runs the fast profile only).
- Repositories and branches:
  - slidesim: `feat/driven-coupling` (holds the spec and this plan), pushed with a pull request
    to `main` at the end (Task 11); the user merges.
  - sbmlsim-core: a worktree `~/git/sbmlsim-core-driven` on branch `feat/driven-species` from
    `origin/develop` (c68a9f5 or newer; the main checkout `~/git/sbmlsim-core` is someone else's
    and stays untouched). Pull request to `develop`; Claude merges it after green CI and cuts
    the release 0.44.0 by the repository's process (user's decision 2026-11-28).
- sbmlsim-core's checks: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D
  warnings`, `cargo test --all-features`, the wasm lines of its `ci.yml` (engine on
  wasm32-wasip1, `sbmlsim-wasm`), `node --test js/test`, `cd js && npm ci && node build.mjs
  --check`, and the C target `cargo test -p sbmlsim-cli -p sbmlsim-sbml -p sbmlsim-ir -p
  sbmlsim-c --features sbmlsim-cli/native`.

## Plan decisions (within what the spec leaves to the builder)

- **The drive goes through parameters.** For each driven species `X` the transform adds the
  parameters `X__value` and `X__slope` and, once, `driven__t_ref`; wherever the math read `X` it
  reads `X__value + X__slope * (time - driven__t_ref)` (in `X`'s concentration, or amount when
  `hasOnlySubstanceUnits`). The accumulator state is `X__exchange` (an amount). All three
  targets already take per-point, per-call parameters, so no new array is needed: `kernel/2`
  keeps the arrays of `kernel/1` and changes the description and the meaning. The spec's
  separate `drive` array is replaced by these parameter slots (a layout, left to the builder).
- **One transport scheme.** Algebraic flux correction replaces SUPG for every transported field
  (not only the linked ones): one scheme, positivity everywhere. The Darcy pressure solve is
  elliptic and unchanged.
- **Limiter:** monolithic convex limiting (Kuzmin 2020) is the default; Zalesak's FCT is compared
  on the manufactured cases in Task 7 and wins only if it is clearly better there.

## Review Focus

1. A linked species whose blood compartment size is a per-element parameter (`Vext` = porosity
   from a map): the drive is a concentration and the amount is `concentration * size` with that
   element's size (Task 2 `driven_species_in_parameter_compartment`).
2. A field that is exactly zero where the cells sit (the lobule starts at S = 0; the front
   arrives later): no division by zero in `kappa_i`, no NaN, the passes converge, nothing
   negative (Task 10 `front_arrival_from_zero_field`).
3. Output times that do not fall on a multiple of the split step, and adaptive transport steps:
   split steps end on the outputs, a repeated pass restores the transport exactly (Task 8
   `restore_repeats_bitwise`, Task 10 `outputs_off_the_split_grid`).
4. A cell integration that fails on one process during a pass: every process stops with the
   same error, none hangs (Task 10 `cell_failure_in_pass_stops_all`).
5. A step that is never accepted (halved down to `time.dt`): an error naming the element, the
   species and the time on every process, no negative values written (Task 10
   `unaccepted_step_is_an_error`).

---

### Task 1: slidesim on sbmlsim-core 0.42.0

**Files:** `Cargo.toml` (sbmlsim-abi, sbmlsim-c, sbmlsim-engine `tag = "v0.42.0"`), `Cargo.lock`,
`crates/slidesim-wasm/Cargo.lock`, `deps/versions.env` (`SBMLSIM_CORE_KERNEL_REV` = the commit of
`v0.42.0`, `bf56fec`'s merge commit as the tag resolves), docs naming the version.

- [ ] **Step 1:** Bump (the user's rule: our libraries at their latest release).
- [ ] **Step 2: Run** `scripts/check.sh` (full suite, wasm host, npm tests). Expected: PASS,
  agreement numbers as before.
- [ ] **Step 3: Commit** `build: sbmlsim-core 0.42.0`.

### Task 2 (track A): sbmlsim-core: driven species in the IR

**Files (sbmlsim-core worktree):**
- Create: `crates/ir/src/driven.rs`, `crates/ir/tests/driven.rs`
- Modify: `crates/ir/src/lib.rs` (module, re-exports), `crates/abi/src/lib.rs`
  (`ModelDescription.driven: Vec<DrivenSpecies>`), the description builders in `crates/codegen`

**Interfaces:**
- Produces:
  - `sbmlsim_ir::driven::apply(model: Model, driven: &[String]) -> Result<Model, CompileError>`:
    removes each driven species from `states` (and its rate), adds the parameters `X__value`,
    `X__slope`, `driven__t_ref` (initial values: `X__value` the species' initial concentration
    or amount, slope 0, t_ref 0), substitutes the path into every expression that read `X`
    (rates, assignment rules, initial assignments, selections), adds the state `X__exchange`
    (initial 0) whose rate is the amount rate `state_rate` built for `X`.
  - `sbmlsim_abi::DrivenSpecies { id: String, value: u32, slope: u32, exchange: u32, amount: bool }`
    (parameter indices, state index, whether the path is an amount);
    `ModelDescription.driven: Vec<DrivenSpecies>` plus `t_ref: Option<u32>` (empty / None
    without driven species).
  - Refusals (`CompileError::Unsupported`, message names the species and the reason): unknown
    id; not a species; boundary or constant species; target of a rate, assignment or algebraic
    rule or of an event assignment; species in a compartment whose size is a rule or event
    target; a species read by `rateOf`.

- [ ] **Step 1: Write the failing tests** in `crates/ir/tests/driven.rs`:
  `driven_species_leaves_the_states` (a two-species model `X -> C`, rate `k * X` with `X` in
  `blood`: after `apply(["X"])` the states are `C, X__exchange`, the parameters contain
  `X__value, X__slope, driven__t_ref`, the rate of `X__exchange` is minus the rate of `C` times
  the conversion); `driven_species_in_parameter_compartment` (`blood` size a parameter `Vb`: the
  path is a concentration, the rates read `(X__value + X__slope (t - t_ref)) * Vb` as amount);
  `driven_amount_species` (`hasOnlySubstanceUnits`: `amount: true`, no compartment factor);
  `refuses_*` for each refusal above (message contains the species id);
  `without_driven_species_unchanged` (`apply(&[])` returns an equal `Model`).
- [ ] **Step 2: Run** `cargo test -p sbmlsim-ir --test driven`. Expected: FAIL.
- [ ] **Step 3: Implement** `apply` in `crates/ir/src/driven.rs` as a post-pass on `Model` (after
  `build`); every new `Symbol` use is `Param` or `State`, so `optimize`, `derive::jacobian` and
  the emitters need no new variant.
- [ ] **Step 4: Run** the sbmlsim-core checks. Expected: PASS.
- [ ] **Step 5: Commit** `feat(ir): driven species`.

### Task 3 (track A): sbmlsim-core: driven species on the engine and in the compiler options

**Files:** `crates/compiler/src/lib.rs` (`CompileOptions.driven: Vec<String>`, applied before
emit), `crates/codegen/src/lib.rs` (`emit_with_options` takes it), `crates/engine/src/stepper.rs`,
`crates/engine/tests/driven.rs` (create), `crates/cli/src/main.rs` (`compile --driven ID...`)

**Interfaces:**
- Consumes: `driven::apply`, `ModelDescription.driven`, `t_ref` (Task 2).
- Produces:
  - `CompileOptions { ..., driven: Vec<String> }`; `sbmlsim_compiler::compile_with_options(sbml:
    &str, options: &CompileOptions) -> Result<Compiled, CompileError>` (or the existing options
    entry point extended).
  - `Stepper::set_parameters(&mut self, values: &[(u32, f64)]) -> Result<(), EngineError>`
    (between advances; the integrator restarts at the next advance, as after a state change).

- [ ] **Step 1: Write the failing tests** `crates/engine/tests/driven.rs`:
  `exchange_matches_closed_form` (the Task 2 model, `k = 0.7`, `Vb = 0.15`, path value 2,
  slope -0.5, t_ref 0, advance 0 to 1.5: `X__exchange = -k Vb (2 * 1.5 - 0.5 * 1.5^2 / 2)` within
  `1e-8` relative at rtol 1e-10, atol 1e-14; `C` gains exactly minus that);
  `parameters_change_between_advances` (two advances with different paths equal one analytic
  piecewise integral); `driven_spt_model_compiles` (the SPT cell model of slidesim's test data,
  driven `S_ext, P_ext`, compiles and advances 60 time units without failure).
- [ ] **Step 2: Run** `cargo test -p sbmlsim-engine --test driven`. Expected: FAIL.
- [ ] **Step 3: Implement** the option plumbing and `Stepper::set_parameters`.
- [ ] **Step 4: Run** the sbmlsim-core checks. Expected: PASS.
- [ ] **Step 5: Commit** `feat(engine): driven species and parameters between advances`.

### Task 4 (track A): sbmlsim-core: driven species on the C QFunction

**Files:** `crates/c/src/qfunction.rs` (`generate_qfunction_model` on a driven model; nothing
else changes, the parameters input carries the drive), `crates/c/tests/qfunction.rs`

**Interfaces:**
- Consumes: `driven::apply` (Task 2).
- Produces: `sbmlsim_c::generate_qfunction_with(sbml: &str, driven: &[String]) -> Result<QSource, CError>`.

- [ ] **Step 1: Write the failing tests:** `driven_matches_stepper` (the Task 3 closed-form model
  and the driven SPT model, 200 SplitMix64 points with random paths, `run_points` against
  `Stepper` within `4e-6 |y| + 4e-9`, accumulators included); `driven_time_derivative` (a path
  with a large slope: RODAS4 order check passes as `order_of_the_method` does).
- [ ] **Step 2: Run** the C target test command (Global Constraints). Expected: FAIL.
- [ ] **Step 3: Implement.** The path contains `time`, so the emitted `dfdt` must be non-zero for
  driven models; check the existing time-derivative emission covers parameters times `time`.
- [ ] **Step 4: Run** the sbmlsim-core checks. Expected: PASS.
- [ ] **Step 5: Commit** `feat(c): driven species in the QFunction`.

### Task 5 (track A): sbmlsim-core: `kernel/2`

**Files:** `crates/abi/src/lib.rs` (`KERNEL_CONTRACT = "kernel/2"`, `KernelDescription` with
`driven: Vec<DrivenSpecies>`, `t_ref: Option<u32>`), `crates/codegen/src/kernel.rs`,
`crates/compiler/src/lib.rs` (`compile_kernel(sbml: &str, options: &KernelOptions)`,
`KernelOptions { driven: Vec<String> }`), `crates/wasm/src/lib.rs` (export takes the options as
JSON), `js/compile.mjs` (`compileKernel(sbml, { driven = [] } = {})`), `js/kernel.mjs`,
`crates/cli` (`compile --kernel --driven ID...`), `crates/codegen/tests/kernel.rs`,
`js/test/kernel.test.mjs`, `python/sbmlsim_core/web/sbmlsim-core.js` (regenerated by
`node build.mjs`), `docs/javascript.md` ("The batched kernel")

**Interfaces:**
- Consumes: Tasks 2 to 4.
- Produces: the `kernel/2` module: imports and exports as `kernel/1` (`init`, `advance`,
  `assign`, same argument lists); the drive is written into the parameters per point before an
  advance; `KernelDescription.version == "kernel/2"`.

- [ ] **Step 1: Write the failing tests:** `kernel_driven_matches_qfunction` (the Task 4 cases,
  kernel against `run_points`, `4e-6 |y| + 4e-9`); `kernel_description_names_driven` (indices
  equal `ModelDescription.driven`); `kernel_contract_is_2`; every existing kernel test on
  `kernel/2`; JS: "a driven kernel exchanges the closed form" (the Task 3 model in Node,
  `X__exchange` within 1e-6), `compileKernel` bytes with `driven` equal the CLI's.
- [ ] **Step 2: Run** `cargo test -p sbmlsim-codegen --test kernel` and `node --test js/test`.
  Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the sbmlsim-core checks. Expected: PASS.
- [ ] **Step 5: Commit** `feat(kernel): kernel/2 with driven species`.

### Task 6 (track A): sbmlsim-core: docs, pull request, merge, release 0.44.0

**Files:** `docs/semantics.md` (section "Driven species": meaning, the path, the accumulator,
refusals, an example), `docs/rust.md` (the stepper and QFunction sections), `docs/compiling.md`
(`--driven`), `release-notes/0.44.0.md`, the version places of `docs/development.md` "Release".

- [ ] **Step 1:** Write the docs; push `feat/driven-species`; open the pull request to `develop`
  `Driven species: a species that follows a given path, with its exchange counted (kernel/2)`.
- [ ] **Step 2:** Wait for CI green; fix what fails; review (controller); merge (the repository's
  squash convention).
- [ ] **Step 3:** Release 0.44.0 exactly by `docs/development.md` "Release" (release branch, all
  version places, `node build.mjs --check`, the checks, PR, merge, tag `v0.44.0`, `publish.yml`
  green, GitHub release present), then its demo-assets step.
- [ ] **Step 4:** Verify `gh-axi release list -R matthiaskoenig/sbmlsim-core` shows 0.44.0 and
  npm/PyPI published.

### Task 7 (track B): slidesim: positivity-preserving transport (algebraic flux correction)

**Files:**
- Create: `crates/pde/src/afc.rs` (low-order operator by discrete upwinding, the limiter),
  `crates/pde/tests/positivity.rs`
- Modify: `crates/pde/src/problem.rs` (residual and Jacobian from the assembled low-order
  operator plus limited antidiffusive fluxes; lumped mass), `crates/pde/src/operators.rs` and
  `crates/pde/qfunctions/*` (SUPG terms removed: `tau`, the stabilized source and mass),
  `crates/pde/src/coefficients.rs` (`PointData::stabilized` removed), `crates/pde/src/balance.rs`,
  `docs/methods/transport.md`

**Interfaces:**
- Produces: `Problem` keeps its public API (`new`, `step_to`, `modify`, `source_mut`,
  `interval_balance`, ...); internally `afc::LowOrder::new(steady: &Matrix) -> LowOrder`
  (artificial diffusion `d_ij = max(a_ij, 0, a_ji)` so that the operator is an M-matrix) and
  `afc::limit(...)` (monolithic convex limiting with local bounds from the neighbours).

- [ ] **Step 1: Write the failing tests** `crates/pde/tests/positivity.rs`:
  `steep_front_stays_non_negative` (a step profile advected on the tagged test mesh with
  `time.dt` such that the cell Peclet number is 100: minimum >= 0 at every step, today's SUPG
  fails it); `discrete_maximum_principle` (no new extrema without sources: values within the
  initial bounds); `afc_converges` (the existing manufactured solutions: errors fall with the
  mesh at observed rates reported by the test, at least 1 in L2 for the smooth cases, and the
  rate table written into the test output); `fct_against_convex_limiting` (both limiters on the
  manufactured cases; the test prints errors and the minimum; the plan decision stands unless
  FCT is better by more than 20 % in error with the same positivity).
- [ ] **Step 2: Run** `cargo nextest run -p pde --test positivity`. Expected: FAIL.
- [ ] **Step 3: Implement** AFC; update every pde, cells, simulation and slidesim test whose
  numbers change (tolerances only where the change is explained by the scheme; list them in the
  report); the parity tests stay at 1e-10.
- [ ] **Step 4: Run** `scripts/check.sh`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(pde): algebraic flux correction instead of SUPG`.

### Task 8 (track B): slidesim: sink, source, checkpoint, BDF1 fallback, exchange balance

**Files:** `crates/pde/src/problem.rs`, `crates/pde/src/balance.rs` (`MassBalance.exchange` also
carries the sink/source), `crates/pde/src/exchange.rs`, `crates/pde/tests/coupling_terms.rs`
(create)

**Interfaces:**
- Consumes: Task 7.
- Produces:
  - `Problem::set_element_terms(&mut self, kappa: &[f64], release: &[f64], exchange: &Exchange) -> Result<()>`:
    per coarse element `i` an implicit sink `-kappa_i u` (1/s, lumped) and an explicit source
    with total amount rate `release_i` (amount/s), constant over the element until changed;
    reassembles the reaction part of the operator, keeps the multigrid under the reuse rule.
  - `Problem::carried(&self, exchange: &Exchange, out: &mut [f64]) -> Result<()>`: per element
    the amount the terms moved since the last `start_carried()` (BDF-weighted, Dirichlet nodes
    excluded and reported through `resupply`), sign: positive into the field.
  - `Problem::checkpoint(&self) -> Checkpoint` and `Problem::restore(&mut self, c: &Checkpoint) -> Result<()>`
    (solution, time, TS history, integrals, interval and carried accumulators).
  - Positivity fallback inside `step_to`: a BDF2 step whose solution has a negative entry is
    redone as BDF1 from the same start; `Problem::fallbacks(&self) -> u64`.
  - `Exchanged` unchanged; the sink/source amounts are booked as `exchange` in `MassBalance`.

- [ ] **Step 1: Write the failing tests:** `sink_matches_closed_form` (uniform field, no flow,
  `kappa = 2`: `u(t) = u0 exp(-2 t)` within the BDF2 error, carried amount equals the field's
  loss to 1e-12 relative); `stiff_sink_stays_non_negative` (`kappa * dt = 1500`: minimum >= 0,
  `fallbacks() > 0`); `release_adds_its_amount` (`release_i` over 10 s adds `10 release_i`
  exactly); `balance_books_terms_as_exchange` (interval balance closes to 1e-12 with the terms);
  `restore_repeats_bitwise` (step, restore, step again: bitwise equal fields and balance,
  fixed and adaptive steps); `dirichlet_share_is_resupply`.
- [ ] **Step 2: Run** `cargo nextest run -p pde --test coupling_terms`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `scripts/check.sh`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(pde): element sink and source, checkpoints, positivity fallback`.

### Task 9: slidesim: sbmlsim-core 0.44.0, `kernel/2`, driven cells

Depends on Task 6 (release) and runs after Tasks 7 and 8 are merged into the branch.

**Files:** `Cargo.toml`, locks, `deps/versions.env` (0.44.0), `crates/cells/src/{lib.rs,model.rs,
engine.rs,batched.rs,kernel.rs}`, `crates/cells/tests/driven.rs` (create), `wasm/js/slidesim.mjs`,
`wasm/js/slidesim.d.ts`, `wasm/host`, `docs/contracts.md`

**Interfaces:**
- Consumes: `CompileOptions.driven`, `Stepper::set_parameters`, `generate_qfunction_with`,
  `compileKernel(sbml, { driven })`, `DrivenSpecies` (Tasks 3 to 5).
- Produces (on `CellSolver`, all three paths; the linked species are the driven set):
  - `fn advance_driven(&mut self, t0: f64, t1: f64, path: &[[f64; 2]], exchange: &mut [f64]) -> Result<CellStats>`:
    `path[i * ns + s] = [value, slope]` (concentration, `t_ref = t0`), `exchange[i * ns + s]` the
    amount the cell gave to its blood over the step (model amounts; negative for uptake).
  - `fn checkpoint(&mut self)` and `fn restore(&mut self)` (states, step control, counts).
  - `advance` (the old blood-copy step) stays until Task 11 removes it with `split`.

- [ ] **Step 1: Write the failing tests** `crates/cells/tests/driven.rs`:
  `driven_paths_agree` (engine, batched and kernel on the SPT model with random paths: states
  and exchanges within `4e-6 |y| + 4e-9`); `restore_repeats_bitwise`; `exchange_is_conserved`
  (the model's total amount changes by exactly minus the exchange); wasm host
  `driven_lobule_matches_native` (as `lobule_matches_native`, driven); Node test on `kernel/2`.
- [ ] **Step 2: Run** `cargo nextest run -p cells --test driven`. Expected: FAIL.
- [ ] **Step 3: Implement** (compile the cell model with the linked species driven; write
  `X__value`, `X__slope`, `driven__t_ref` into each point's parameters before an advance).
- [ ] **Step 4: Run** `scripts/check.sh`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(cells): driven cells on sbmlsim-core 0.44.0 and kernel/2`.

### Task 10: slidesim: the driven coupling

**Files:** `crates/simulation/src/coupled.rs` (a `Driven` scheme beside the Strang one),
`crates/contracts/src/study.rs` (`cells.coupling: "split" | "driven"`, default `"driven"`),
schemas, `crates/simulation/src/summary.rs` (`CellsSummary.passes`, `halvings`,
`fallbacks`), `crates/slidesim/tests/driven.rs` (create), `testdata/` (the channel scene and the
linear uptake model)

**Interfaces:**
- Consumes: Tasks 8 and 9.
- Produces: the scheme of the spec's "slidesim: the driven coupling", steps 1 to 6, with the
  internal constants `ACCEPT_TOL` and `MAX_PASSES` (values from measurements, documented in
  `docs/methods/cells.md`).

- [ ] **Step 1: Write the failing tests** in `crates/slidesim/tests/driven.rs`:
  `driven_conservation` (every interval balance closes to 1e-10 of its largest term, toy lobule
  and generated lobule); `driven_non_negative` (minimum of every field and cell state >= 0 at
  every output, `f_metabolism` 1 and 100); `channel_parallel_tube` (straight channel, uniform
  flow, linear uptake, steady outlet `c_in exp(-k L / v)` within 1 % for `k L / v` = 0.1, 1 and
  10 at split step 120 s, and the error falling with the mesh); `driven_parity` (1, 2 and 3
  processes within 1e-10); `front_arrival_from_zero_field`; `outputs_off_the_split_grid`;
  `cell_failure_in_pass_stops_all` (an injected failure on process 1 of 2); and
  `unaccepted_step_is_an_error` (`MAX_PASSES` forced to 1 on a flow-limited case: the error names
  element, species, time on every process).
- [ ] **Step 2: Run** `cargo nextest run -p slidesim --test driven`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `scripts/check.sh`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(simulation): the driven coupling`.

### Task 11: slidesim: regimes, the split-step study, `split` removed, pull request

**Files:** `testdata/studies/lobules/spt_capacity.study.json`, `spt_intermediate.study.json`,
`spt_flow.study.json` (`f_metabolism` 1, 10, 100 as a cell parameter), `scripts/bench/` (the
split-step study script of M4 extended by the regimes), `docs/methods/regimes.md` (create),
`docs/results/2026-11-driven-coupling.md` (create), `docs/methods/cells.md`,
`docs/methods/transport.md`, `docs/examples.md`, `docs/contracts.md`, `zensical.toml` (nav),
the example studies' `split_step`; removal of `cells.coupling`, the Strang scheme,
`CellSolver::advance` and their tests

- [ ] **Step 1:** Run the split-step study (generated lobule 1 h; coarse lobule 4 h for the
  necrosis) for the three regimes at split steps 120, 60, 30 s against the driven scheme at 5 s,
  within the CPU cap (one run at a time). Write the results page: the goal table per regime (S
  uptake, P given back, necrotic share, Dice, output states within 5 % of the reference's
  largest value), the speed against 30 s with the old scheme, passes per split step, halvings,
  fallbacks, field minima, the lobule extraction ratio against `1 - exp(-CL_int / Q)` and
  `CL_int / (Q + CL_int)`, the penetration length against the mesh size.
- [ ] **Step 2:** If 120 s misses a goal: tune `ACCEPT_TOL` (more passes) and report; if still
  missed, report the largest split step meeting the goals per regime and set the examples to it
  (the spec's 60 s fallback); never loosen a goal silently.
- [ ] **Step 3:** Write `docs/methods/regimes.md` (the spec's Regimes section with the measured
  numbers and the references) and update the other docs.
- [ ] **Step 4:** Remove `split` (contract field, scheme, `advance`, tests, docs); regenerate the
  schemas.
- [ ] **Step 5: Run** `scripts/check.sh`. Expected: PASS.
- [ ] **Step 6: Commit** `feat: driven coupling results, regimes, the Strang coupling removed`;
  push; open the pull request to `main`.
