# Voxel core, plan 2 of 5: the sbmlsim-core `cuda` target

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sbmlsim-core generates, from an SBML model, one CUDA C source with a batched Rodas3 integrator (one GPU thread per point, sparse Jacobian, straight-line sparse LU, float or double), released as sbmlsim-core 0.69.0 and pinned in slidesim.

**Architecture:** A new module `crates/c/src/cuda.rs` next to the C and QFunction targets, built on the same IR plan (`sbmlsim_ir::optimize::plan`) and printer (`emit.rs`). A symbolic sparse LU (`crates/c/src/sparse.rs`) turns the exact Jacobian pattern into straight-line factor and solve code. The source also compiles as plain C++ on the host (a loop over points), so CI tests it against the engine without a GPU; nvcc tests run on hu-gpu.

**Tech Stack:** Rust (edition 2024), C++17 / CUDA C (NVRTC- and nvcc-compilable), sbmlsim-core crates `ir`, `abi`, `c`, `engine`.

**Spec:** `docs/superpowers/specs/2026-12-04-voxel-core-design.md` in slidesim (section "Cell models and coupling"), and the spike `~/results/slidesim/spike-gpu-ode-2026-12-04/` (`gen.py`: `min_degree_order`, `symbolic_lu`; `src/rodas3.h`: the Rodas3 kernel; `results.md`: accuracy and speed to match).

## Global Constraints

- Repo `/home/mkoenig/git/sbmlsim-core`, base branch `develop`; work in a worktree `/datam2/worktrees/sbmlsim-core-cuda` on `feat/cuda-target`; PR into `develop`. The user allowed Claude to merge and release sbmlsim-core for this work.
- No CUDA dependency in any crate: the target emits text. GitHub CI has no GPU and no nvcc; nvcc tests are `#[ignore]`d unless `SBMLSIM_NVCC` names an nvcc binary, and run on hu-gpu (`ssh hu-gpu`, CUDA 12.0, RTX 4090 sm_89) before the PR.
- The C target's output stays byte for byte unchanged (its existing tests and golden files must pass untouched).
- The emitted source compiles with NVRTC (no system headers when `__CUDACC_RTC__` is defined; use the existing `INFINITY`/`NAN` shim of docs/rust.md), with nvcc, and with the host C++ compiler as C++17 with `-Wall -Wextra -Werror`.
- `REAL` (default `double`) is the only floating type in generated arithmetic: literals print as `((REAL)<literal>)`, helpers and temporaries are `REAL`, so a `-DREAL=float` build does no f64 arithmetic.
- Refused like the QFunction target, with `CError::Unsupported` naming the feature: events, algebraic rules, delays, no states, no analytic Jacobian.
- Repo rules: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, doc comments on every public item in the repo's prose style, no em dash, no agent attribution. Release notes are hand-written in `release-notes/X.Y.Z.md` (there is no CHANGELOG file).

## Review Focus

1. A stage value overshooting into a domain error (`log` or a non-integer `pow` of a negative number gives NaN): the step is rejected and retried smaller, never accepted, never NaN in the state (Task 3).
2. A model whose rates depend on time (assignment rules of `time`): the non-autonomous Rodas3 terms are used and order 3 holds (Task 3).
3. A 300-state model (the spike's `glc11`): the source compiles with NVRTC/nvcc within 120 s and the generated straight-line LU stays within the spike's LU nnz (1330) (Task 2 and Task 4).
4. Per-point parameters that the optimizer would fold as constants (compartment volumes set per point): they stay inputs when listed as point parameters (Task 2).
5. A point whose integration fails (step below `h_min`, step budget exhausted): its status flags it and other points are unaffected (Task 3).

---

### Task 1: Symbolic sparse LU

**Files:**
- Create: `crates/c/src/sparse.rs`, `crates/c/tests/sparse.rs`
- Modify: `crates/c/src/lib.rs` (module, doc)

**Interfaces:**
- Consumes: `sbmlsim_abi::SparsityPattern { n, col_ptr, row_idx }` (CSC, rows ascending).
- Produces: `pub fn min_degree_order(pattern: &SparsityPattern) -> Vec<u32>` (symmetrised graph, minimum degree, ties to the lowest index: exactly `gen.py`'s rule); `pub struct SymbolicLu { pub n: usize, pub order: Vec<u32>, pub rows: Vec<Vec<u32>>, pub slot: HashMap<(u32, u32), u32>, pub nnz: usize }` with `SymbolicLu::new(pattern: &SparsityPattern, order: &[u32]) -> SymbolicLu` (the diagonal always present, fill by `gen.py`'s `symbolic_lu`), `factor_reference(&self, values: &mut [f64])` and `solve_reference(&self, values: &[f64], rhs: &mut [f64])` (Rust reference, no pivoting) for tests, and `emit_factor(&self) -> String`, `emit_solve(&self) -> String` (straight-line `REAL` C statements over an array `A` of `nnz` slots and a vector `b`).
- [ ] **Step 1: Write failing tests:** `lu_reproduces_the_matrix` (patterns of `cell_model()` and of a random sparse 50x50 with a dominant diagonal: `L U` equals `P A P^T` to 1e-12); `fill_matches_dense_elimination` (the slots equal the non-zeros of a dense elimination without pivoting in that order); `min_degree_breaks_ties_by_index`; `glc11_lu_fits_the_spike` (the spike's pattern from `~/results/slidesim/spike-gpu-ode-2026-12-04/gen/model_glc11.json` if present, else skip with a note: `nnz <= 1330`).
- [ ] **Step 2: Run** `cargo test -p sbmlsim-c --test sparse`; expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(c): symbolic sparse LU with minimum degree ordering`.

### Task 2: The `cuda` source

**Files:**
- Create: `crates/c/src/cuda.rs`, `crates/c/include/sbmlsim_rodas3.h`, `crates/c/tests/cuda.rs`
- Modify: `crates/c/src/emit.rs` (a printing flavour for `REAL`), `crates/c/src/lib.rs` (re-exports)

**Interfaces:**
- Produces: `pub fn generate_cuda(sbml: &str, point_parameters: &[String]) -> Result<CudaSource, CError>`, `pub fn generate_cuda_model(model: &Model, point_parameters: &[String]) -> Result<CudaSource, CError>`; `pub struct CudaSource { pub code: String, pub kernel: String, pub host_function: String, pub state_ids: Vec<String>, pub parameter_ids: Vec<String>, pub description: ModelDescription, pub jacobian_nnz: usize, pub lu_nnz: usize }`. `parameter_ids` are exactly `point_parameters` (each must be a parameter or constant compartment of the model, else `CError::Invalid`); they are not folded into constants.
- The kernel, `extern "C" __global__ void <prefix>rodas3(int n, REAL t0, REAL t1, REAL *y, const REAL *p, REAL *h, int *status, int *steps, REAL rtol, REAL atol, int max_steps)`: structure of arrays (`y[k * n + i]`, `p[k * n + i]`), `h[i]` the step to start with and the last accepted step on return (0 asks for a first-step estimate), `status[i]` 0 ok, 1 `h` below `h_min`, 2 step budget exhausted, `steps[2 i]` accepted and `steps[2 i + 1]` rejected steps added. The host function `<prefix>rodas3_host(...)`, same arguments, loops over the points, compiled when `__CUDACC__` and `__CUDACC_RTC__` are undefined.
- `sbmlsim_rodas3.h`: the spike's `rodas3` (KPP coefficients, `gamma = 0.5`, error estimate `K4`, NaN or infinite error rejects hard, step factor bounds 0.2 to 6, 1 after a rejection, keeps the proposal across a clipped last step) generalised to non-autonomous models with the KPP Rodas3 time terms (`ros_Gamma = [0.5, 1.5, 0, 0]` times `h * dfdt`, check against KPP's `Rodas3` and by the order test of Task 3) and to `h_min`/budget statuses; the model hooks are the generated `rhs`, `dfdt` (only when rates depend on time), `jac_into_lu` (writes `I/(gamma h) - J` into the LU slots), `lu_factor`, `lu_solve`.
- [ ] **Step 1: Write failing tests:** `c_target_output_is_unchanged` (existing golden and `c_target` tests run untouched; this test regenerates `cell_model()` C and compares to the committed golden bytes if one exists, else it is the existing suite); `float_build_has_no_double_literals` (generated code with `REAL` flavour contains no unwrapped floating literal: a regex over the code finds every literal inside `((REAL)...)`); `point_parameters_stay_inputs` (a compartment listed as a point parameter appears in `parameter_ids` and changing it changes the RHS on the host build); `unknown_point_parameter_is_invalid`; `refuses_events`, `refuses_algebraic_rules_and_delays`, `refuses_a_model_without_states`; `source_compiles_on_the_host_without_warnings` (`c++ -std=c++17 -Wall -Wextra -Werror` both with `-DREAL=double` and `-DREAL=float`).
- [ ] **Step 2: Run** `cargo test -p sbmlsim-c --test cuda`; expect FAIL.
- [ ] **Step 3: Implement** the flavour in `emit.rs` (C output unchanged), `cuda.rs`, the header.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(c): the cuda target, batched Rodas3 with a sparse LU`.

### Task 3: Accuracy on the host build

**Files:**
- Modify: `crates/c/tests/cuda.rs`, `crates/c/tests/common/mod.rs` (a helper that compiles a `CudaSource` as a host shared library and calls `<prefix>rodas3_host`; reuse the crate's build helper, extended with a C++ mode if it has none)

**Interfaces:**
- Consumes: Task 2's `CudaSource`; `common::{cell_model, cell_parameter_sets, blow_up, uptake}`; the engine `Stepper`.
- [ ] **Step 1: Write failing tests:** `rodas3_matches_stepper_in_double` (`cell_model()`, the 50 parameter sets, 1 h in 5 s intervals with the restart semantics of the spike: rtol 1e-6, atol 1e-9 vs `Stepper` at 1e-12/1e-14: relative error below 2e-5); `rodas3_in_float_stays_within_1e_3` (rtol 1e-4, atol 1e-7: below 1e-3 relative, as the spike's float runs); `order_three_on_an_autonomous_problem` and `order_three_on_a_non_autonomous_problem` (fixed steps by setting a huge tolerance budget off: error ratio of halved steps between 6.5 and 9.5); `a_nan_stage_is_rejected_not_accepted` (Review Focus 1: a model with `log` of a state driven towards 0: no NaN in the result, `status` 0); `a_failing_point_does_not_touch_the_others` (Review Focus 5: one point with a parameter that blows up gets status 1 or 2, the other points equal a run without it bit for bit).
- [ ] **Step 2: Run**; expect FAIL.
- [ ] **Step 3: Implement** the harness and fix what the tests find.
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `test(c): the cuda target against the engine on the host`.

### Task 4: nvcc and GPU checks on hu-gpu

**Files:**
- Create: `crates/c/tests/cuda/run_points.cu` (a small driver: reads points from a binary file, runs the kernel, writes results), `crates/c/tests/cuda_nvcc.rs`

**Interfaces:**
- Tests are `#[ignore]` with a reason; run with `SBMLSIM_NVCC=/usr/local/cuda/bin/nvcc cargo test -p sbmlsim-c --test cuda_nvcc -- --ignored` on hu-gpu.
- [ ] **Step 1: Write the tests:** `sources_compile_with_nvcc` (`cell_model()` and the spike's `glc11` SBML if present: `nvcc -std=c++17 -arch=sm_89 -ptx` succeeds, under 120 s, Review Focus 3); `float_ptx_has_no_f64` (the PTX of `-DREAL=float` contains no `.f64` instruction); `gpu_matches_the_host_build` (`cell_model()`, 1e4 points with the 50 parameter sets repeated: double on the GPU equals the host build to 1e-12 relative, float to 1e-5); `nvrtc_compiles_the_source` (if `libnvrtc` is found next to nvcc: compile through a tiny C driver calling `nvrtcCompileProgram` with `-DREAL=float`).
- [ ] **Step 2: Run on hu-gpu**; expect the new tests to FAIL or not compile before the driver exists, then implement the driver.
- [ ] **Step 3: Run on hu-gpu**; expect PASS. Record the time per 5 s interval for `cell_model()` at 1e6 points in float, for the PR (compare with the spike's figures of a 27-state model).
- [ ] **Step 4: Commit** `test(c): nvcc, nvrtc and GPU checks of the cuda target`.

### Task 5: Docs, PR, release 0.69.0, slidesim pin

**Files:**
- Modify: `docs/rust.md` (the `cuda` target: API, kernel contract, `REAL`, refusals, how to run the nvcc tests), the release files listed in `docs/development.md` "Release"
- Create: `release-notes/0.69.0.md`
- slidesim (worktree from main, branch `chore/sbmlsim-core-0.69.0`): root `Cargo.toml` (`sbmlsim-abi`, `sbmlsim-c`, `sbmlsim-engine` tag `v0.69.0`), `Cargo.lock`, `deps/versions.env` (`SBMLSIM_CORE_KERNEL_REV`), any other pin `grep -rn v0.68.0` finds outside history.

- [ ] **Step 1:** Write the docs section; `cargo fmt --check`, clippy, the full test suite; PR `feat/cuda-target` into `develop` with the hu-gpu output of Task 4; request review (superpowers:requesting-code-review), fix, merge when green and reviewed.
- [ ] **Step 2:** Release per `docs/development.md`: branch `release/0.69.0` from `develop`, release notes, version bumps in every listed place, fmt/clippy/tests, PR, merge, tag `v0.69.0`; watch `publish.yml` until all jobs pass (re-run a transient upload failure once, report anything else).
- [ ] **Step 3:** slidesim pin: bump to `v0.69.0`, `scripts/check.sh`, PR against main, merge when green and reviewed.
