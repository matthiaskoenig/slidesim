# The voxel engine's vessel trees as pure delays Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The A, P, V and B trees carry every field as exact plug-flow delays (routes from inlets to outlets, an exact integer split of each packet, linear interpolation in time), on the CPU and on CUDA devices, on top of the batched transport, so that a step sweeps the tissue alone and the trees' wavefronts, the chain and its kernels go.

**Architecture:** A new module `crate::trees` builds, per phase, the routes of every tree from the perfusion's flows in double (depth-first, contiguous ranges per piece), and runs per batch a `Delays<P>` state: inlet rings `[slot][K]`, outlets `[outlet][K]` (value, units, taken), content counters per tree and lane. The transport's terminals' passes (the batched project's Task 9) read the outlets and write the inlet slots instead of nodes' rows; the plan holds tissue cells only. The pieces' values (store, observation) are their contents over their storage, computed at curve and output times.

**Tech Stack:** Rust 1.100 (edition 2024), rayon, `cudarc` 0.19, CUDA C through NVRTC (`--fmad=false`), serde/schemars contracts, zarrs, nextest, Slurm (`scripts/slurm`).

**Spec:** `docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md` (design 319b6726, Ruling T-a folded in 4e84d877, the batched transport's contracts and rows in 79433d3d). Read it with the batched transport's design and plan (`docs/superpowers/specs/2026-12-12-voxel-batched-transport-design.md`, `docs/superpowers/plans/2026-12-12-voxel-batched-transport.md` as revised at adb082c7 on `feat/voxel-batched-transport`, on main once batched PR 1 has merged; until then in `/datam2/worktrees/slidesim-batched`; this plan's batched task numbers and names are that revision's), `docs/methods/voxel/transport.md` ("The trees and the chain", "Precision, balance and determinism", "Across several cards") and the ledger `.superpowers/sdd/2026-12-12-voxel-delay-trees/progress.md` before any task.

## Global Constraints

- Plain English in docs, comments, commits and PRs; never the em dash character; never any agent attribution (no Co-Authored-By, no "Generated with" lines). Conventional commits. Implementers never push; the controller pushes, opens the PRs and merges.
- No backwards compatibility (design ruling 7): the tree PDE, the orders apart, the chain and their kernels are removed, not kept behind a flag; no study key for the delays or the sub-step rule. Schemas only via `cargo run -p contracts --example write-schemas`. Never edit CHANGELOG.md or generated files by hand.
- Bits: the CPU in double equals the device in double bit for bit; the device in single equals `partition::emulate`; any number of threads, parts and cards give the same bits; no float atomics, integer atomics on i64 allowed; kernels compiled with `--fmad=false`, `LANES` a compile-time constant as the batched project's are.
- Balance: in single the fixed-point balance is exactly 0 per lane after every step, the trees' content counters included (`fixed_balance(k) == Some(0)`); in double at most 1e-12 relative. The trees' content counters are never negative.
- Values from the spec: prefix weights in 63-bit fixed point (`PREFIX_ONE = 1 << 63`), time fractions in 32-bit (`FRACTION_ONE = 1 << 32`); a packet's route parts and time parts are floors of the magnitude with the packet's sign; a route from a tissue inlet to a tissue outlet takes `tau = max(tau, dt)` (lagged); the value an outlet carries is `c[s-d] + f * (c[s-d-1] - c[s-d])` in the increment form; a piece's value is its content over its storage; the routes are built on the host from double flows in every precision.
- Pins: the batched transport's pins live in `crates/voxel/tests/common/fields.rs` (`PINS: &[(&str, &str, u32, u64)]`, read by `pin(case, field, steps)`, hashed by `pin_hash(state, fixed, totals)`). The trees-mode entries (cases `cpu-trees-*`, `cpu-six-trees-400`, `cpu-still-trees-400`, `cpu-still-chain-400`, `gpu-{double,single}-*trees*`, `gpu-*-still-chain-400`, `gpu-single-trees-200`, and the `run-*` cases on trees studies) move exactly once, where a task says "re-take", each with the old value in a comment and the reason "delay trees"; the `*-still-chain-400` cases (the draining perfusion, today on the chain) are renamed `*-still-draining-400` when re-taken. `SWEEP_TREES_400_FLOAT_BITS`, the trees' hash of `without_sources_the_sweep_keeps_its_bits` and `testdata/voxels/sweep/set10_trees_*` likewise. Every beads-mode and lobule pin stays unchanged and a task that moves one is wrong.
- Memory (Ruling T-a): the batched rule `B <= 40 + 16 F + s_m F_D` bytes per voxel (single, one advective phase) holds with the draining trees' rings counted in the early check's need and in every measured peak.
- Tests run on hu-gpu, never on the workstation:
  - `SYNC`: `rsync -a --checksum --exclude=/.git --exclude=/target --exclude=/.superpowers --exclude=node_modules /datam2/worktrees/slidesim-delay-trees/ hu-gpu:slidesim-work/check/slidesim-delay-trees/`
  - `HG <args>`: `ssh hu-gpu 'cd ~/slidesim-work/check/slidesim-delay-trees && source ~/.cargo/env && export CARGO_TARGET_DIR=$PWD/target && nice -n 10 taskset -c 0-31 cargo nextest run <args>'` (after `SYNC`; the CLI's tests add `source deps/install/native-check/env.sh &&`).
  - A name filter applies to every test binary of one run: `--lib <module>::` and `--test <binary>` without a filter that matches the binary's tests go in two runs.
  - `HGC <args>`: `HG` with `CUDA_VISIBLE_DEVICES=<a card nvidia-smi shows free> SLIDESIM_REQUIRE_CUDA=1` exported; plain, then with `SLIDESIM_POISON_FREED=1` where a task says "poisoned".
  - `FAST`: `/datam2/workspaces/slidesim-remote/remote-check.sh /datam2/worktrees/slidesim-delay-trees --fast`; `FULL`: the same without `--fast`. Pass: the last line reads `==> remote-check slidesim-delay-trees on hu-gpu: status 0`.
  - Per task: focused runs and `FAST`; `FULL` only before a PR. A test on more than one thread gets an entry in `.config/nextest.toml`. Long descriptive snake_case test names; doc comments on every public item.
- Set 1000 and set 10000 vessels are outside the repository: on hu-gpu `~/slidesim-work/calib-data/trees/Rectangle_quad_{1000,10000}`, on hu-hpc under `$SLIDESIM_PREFIX/vessels`; tests that need them read `SLIDESIM_VESSELS_1000` and `SLIDESIM_VESSELS_10000` and are `#[ignore]` heavy tests.
- hu-gpu (shared): `source ~/.cargo/env`; scratch in `mktemp -d ~/slidesim-work/agent.XXXXXXXX`, removed alone at the end; `nice -n 10 taskset -c 0-31`; one free card.
- hu-hpc (Slurm, `docs/slurm.md`): the batched plan's agent-build procedure (its Global Constraints, "hu-hpc"), work in `/lustre/biologie/<user>`, `--mem` at most 8 GB per CPU, the agent directory removed after its runs are fetched.
- Workstation: editing and `cargo check` only (at most 10 CPUs, load below 16).

## Review Focus

1. **An output time that `time.dt` does not divide** (a shortened step, or two half steps before a stop): every packet leaves its route exactly once, the outlet's value is the linear interpolation in time, the ring grows if a short step would overwrite a slot still read, the balance stays exact (Task 2 `unequal_steps_deliver_every_packet_exactly_once`, `a_tiny_rest_step_grows_the_ring_and_keeps_the_bits`; Task 6 `an_output_at_an_odd_time_keeps_the_trees_balance`).
2. **A field whose initial value is not 0** (the batched `six_fields`' `f2`, initial 0.1): the trees start full, a constant inflow equal to the initial value keeps every outlet and slot at it to the bit and every piece within 1e-9 relative in both precisions, `amount(0)` holds the trees' initial content (Task 2 `a_tree_at_its_initial_value_stays_there_to_the_bit`; Task 6 `a_field_at_its_inflow_value_stays_constant_in_the_trees_mode`).
3. **A field without advection in the trees mode**: no route carries anything, its pieces stay at the initial value, `amount.lumen` constant, nothing allocated per ring slot (Task 6 `a_field_without_advection_keeps_its_trees_at_the_initial_value`).
4. **A draining perfusion** (set 10's frozen references, an uncalibrated study): the lagged routes, an exact balance, `lagged > 0` in the summary, and results within one step's shift of the PDE's on that perfusion (Task 1 `a_terminal_draining_its_ball_takes_lagged_routes`; Task 6 `the_draining_perfusion_runs_on_lagged_routes`).
5. **A tissue inlet's packet below 0** (a cell whose amount floored at 0 keeps a few units below it): the route and time parts keep the packet's sign and sum to it (Task 3 `the_split_of_a_negative_packet_sums_to_it`).

---

## PR boundaries and the batched transport

| PR | Tasks | Needs from the batched transport | May start |
| --- | --- | --- | --- |
| **PR 1**, the trees module | 1-5 | nothing | **before the batched transport lands** (only `crates/voxel/src/trees/`, an example, tests, testdata, a new docs page; one visibility change in `transport/mod.rs`) |
| **PR 2**, the transport on delays (CPU, then device) | 6-11 | batched PR 1 (Tasks 2-7: the pins, `PhasePlan`, `Lanes`, the batched CPU sweep, the partitioned sweep over K, the run on batches, `voxel-summary/3`, `TransportPlan` removed) and batched PR 2 (Tasks 8-14: device lanes in 8, the terminals' passes in 9, the mid-size fronts' staged record in 10, the batched CG by Jacobi in 11 and by the V-cycle in 12, the consumers on lanes and `DeviceField` in 13, the memory rule and a stream per batch in 14) | after batched PR 2 has merged |
| **PR 3**, accuracy, gates, docs | 12-14 | batched PR 3 (Tasks 15-16: `derive_study.py --fields K` and `batched.list` in 15, the shipped gates and docs in 16) and Task 8's `SLIDESIM_TIMINGS_FIELDS` | after batched PR 3 has merged |

Of batched PR 2, Tasks 11 and 12 (the diffusion) touch no file of this plan; they are needed only because they merge with the rest of that PR. Batched Task 1 is a checkpoint spike that never reaches main. Inside PR 2, between Task 6 and Task 11, the CUDA tests whose case is a trees study and which compare with the CPU, with the emulation or with a trees-mode pin carry `#[ignore = "delay trees: the device follows in Task 10"]` or `"... in Task 11"`; Tasks 10 and 11 remove them, and Task 11's last step checks none is left. PR 2 merges only with none left. Each PR: `FULL` green, `HGC -p voxel -p contracts` plain and poisoned on one free card in its description.

## File Structure

| File | Responsibility | Tasks |
| --- | --- | --- |
| `crates/voxel/src/trees/mod.rs` (new) | the module and its re-exports | 1-4, 9 |
| `crates/voxel/src/trees/graph.rs` (new) | `TreeGraph`: pieces, edges, roots, wells' link sums from a problem and its flows | 1, 10 |
| `crates/voxel/src/trees/routes.rs` (new) | `Routes::build`: inlets, routes, outlets, shares, prefixes, delays, piece blocks; `TreeStats` | 1 |
| `crates/voxel/src/trees/delay.rs` (new) | `Packet`, `Delays<P>`: rings, the time ring and its growth, outlets, books, counters | 2, 3 |
| `crates/voxel/src/trees/split.rs` (new) | `part`, `fraction`, `left_by` | 3 |
| `crates/voxel/src/trees/pieces.rs` (new) | the pieces' amounts and values | 4 |
| `crates/voxel/src/trees/gpu.rs` (new), `crates/voxel/kernels/trees.cu` (new) | `DeviceDelays`: the device's rings, outlets, books and pieces | 9, 11 |
| `crates/voxel/examples/tree_delays.rs` (new) | the delays of every tree of a study, measured | 5 |
| `crates/voxel/src/transport/{plan.rs,order.rs,sweep.rs,wells.rs,mod.rs}` | `PhasePlan` without nodes, the tissue's order alone, the CPU sweep with the delays | 6 |
| `crates/voxel/src/transport/{parts.rs,pass_loop.rs}`, `crates/voxel/src/partition/{mod.rs,passes.rs,emulate.rs}` | parts, passes and the single emulation without nodes | 7 |
| `crates/voxel/src/run/steps.rs`, `crates/voxel/src/observe/{mod.rs,cpu.rs}`, `crates/contracts/src/voxel_summary.rs`, `schemas/voxel-summary-3.schema.json`, `crates/slidesim/src/main.rs` | pieces into `VesselRows` and the observation, the summary's `trees` | 8 |
| `crates/voxel/kernels/{sweep.cu,plan.cu}`, `crates/voxel/src/transport/{gpu.rs,device_plan.rs}` | the device without nodes, the passes onto the trees' arrays, the tree kernels removed | 10 |
| `crates/voxel/kernels/observe.cu`, `crates/voxel/src/observe/gpu.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/run/transport.rs` | the device's pieces into the observation and the outputs, the rings in the early check | 11 |
| `crates/voxel/tests/{trees.rs,trees_cuda.rs}` (new); `tests/tree_split.rs` (removed) | the module's tests; the draining case moves to `trees.rs` | 1-11 |
| `testdata/voxels/trees_pde/` (new) | today's trees-mode infusion extracts (the PDE), for Task 12 | 5 |
| `testdata/studies/voxels/vessels_10_ged_trees{,_cells,_bile}.study.json` | `time.dt` by Task 12's step study | 12 |
| `scripts/slurm/delay_trees.list` (new), `scripts/tests/test_slurm.py` | the trees-mode gates' runs | 13 |
| `docs/methods/voxel/trees.md` (new), `delay-routes.svg` (new), `zensical.toml`; `docs/methods/voxel/{transport,perfusion,observation,store,gadoxetate,geometry,index}.md`, `docs/{contracts,usage,slurm}.md` | the method and the measurements | 5, 14 |

---

### Task 1: The trees' graph and their routes (may start before the batched transport)

**Files:**
- Create: `crates/voxel/src/trees/{mod.rs,graph.rs,routes.rs}`, `crates/voxel/tests/trees.rs`
- Modify: `crates/voxel/src/lib.rs` (`pub mod trees;`), `.config/nextest.toml`

**Interfaces:**
- Consumes: `PerfusionProblem` (`graph.nodes[n].volume_um3`, `graph.edges`, `graph.roots`, `wells`, `fractions`), `PerfusionSolution` (`node_pa`, `tissue_pa`, `edge_flow`, `root_flow`), `Wells::sum_links` and `BallSum` (the shape of every ball sum), `vessels::TreeId`.
- Produces:
  - `pub struct TreeGraph { pub pieces: Vec<GraphPiece>, pub edges: Vec<GraphEdge>, pub roots: Vec<GraphRoot>, pub wells: Vec<GraphWell> }`; `pub struct GraphPiece { pub tree: TreeId, pub storage_um3: f64 }`; `pub struct GraphEdge { pub a: u32, pub b: u32, pub flow: f64 }` (um^3/s, > 0 from `a` to `b`); `pub struct GraphRoot { pub piece: u32, pub boundary: u32, pub flow: f64 }` (> 0 into the piece; `boundary` the index in the plan's boundaries); `pub struct GraphWell { pub piece: u32, pub out: f64, pub into: f64 }` (the ball's link flows out of the piece and into it, each a sum of the links of that sign in the shape of every ball sum, each >= 0); `TreeGraph::of(problem: &PerfusionProblem, flow: &PerfusionSolution) -> TreeGraph` (empty without wells).
  - `pub const PREFIX_ONE: u64 = 1 << 63;` `pub enum End { Root { boundary: u32 }, Well { well: u32 } }`; `pub struct Inlet { pub end: End, pub tree: TreeId, pub tissue: bool, pub flow: f64, pub routes: Range<u32> }`; `pub struct Route { pub inlet: u32, pub outlet: u32, pub share: f64, pub prefix: u64, pub tau: f64, pub tissue_to_tissue: bool }` (`prefix` the cumulative share of the inlet's routes up to and including this one times `PREFIX_ONE`, the last exactly `PREFIX_ONE`); `pub struct Outlet { pub end: End, pub tree: TreeId, pub tissue: bool, pub flow: f64 }`; `pub enum Window { FromInlet(f64), ToOutlet(f64) }`; `pub struct PieceBlock { pub span: Range<u32>, pub window: Window }` (PR 1 fix wave: by inlet a range of `routes`, by outlet a range of `outlet_routes`, read in the fixed order of `Routes::block_routes`); `pub struct RoutePiece { pub storage_um3: f64, pub own: f64 }` (`own = S / q_in`, `f64::INFINITY` on no route).
  - `pub struct Routes { pub inlets, pub routes, pub outlets, pub outlet_routes: Vec<u32>, pub outlet_offsets: Vec<u32>, pub pieces: Vec<RoutePiece>, pub blocks: Vec<PieceBlock>, pub block_offsets: Vec<u32>, pub well_outlet: Vec<u32>, pub well_inlet: Vec<u32> }` (`u32::MAX` where a well is no outlet or no inlet); `Routes::build(graph: &TreeGraph) -> Result<Routes, VoxelError>`; `Routes::stats(&self, dt: f64) -> Vec<TreeStats>`; `pub struct TreeStats { pub tree: TreeId, pub inlets: u32, pub outlets: u32, pub routes: u32, pub lagged: u32, pub tau_s: [f64; 3], pub ring_slots: u64, pub path_pieces: [u32; 2], pub path_sum: u64 }` (`tau_s` min, median, max; `lagged` the tissue-to-tissue routes with `tau < dt`; `ring_slots` the sum over inlets of `floor(tau_max / dt) + 2`; `path_pieces` median and max).

- [ ] **Step 1: Write the failing tests.** Unit tests in `routes.rs` on hand-built `TreeGraph`s, each storage and flow chosen so delays are exact binary fractions:
  - `one_pipe_delays_by_its_volume_over_its_flow`: root into piece 0, edges 0 -> 1 -> 2, well 0 out of piece 2; storages 1, 2, 1 um^3, flow 4: one route, `share == 1.0`, `prefix == PREFIX_ONE`, `tau == 1.0`.
  - `a_split_shares_by_flow_in_depth_first_order`: piece 0 splits into 1 (flow 1) and 2 (flow 3), wells out of 1 and 2: routes in the order of the edges, shares `[0.25, 0.75]`, prefixes `[PREFIX_ONE / 4, PREFIX_ONE]`, each piece's block one contiguous range (`pieces[0]`'s range covers both routes, `Window::FromInlet(0.0)`).
  - `a_converging_tree_routes_each_terminal_to_the_root`: wells into pieces 1 and 2, edges to 0, root out of 0: two inlets, one outlet, `outlet_routes` both, each `share == 1.0`, `tau` the path's sum, `pieces[0]`'s block `Window::ToOutlet(own_0)`.
  - `a_terminal_draining_its_ball_takes_lagged_routes` (Review Focus 4): an A tree whose well 1 has `into > 0` and an edge flowing up to the junction: well 1 is an inlet whose routes reach the other A outlets with `tissue_to_tissue == true`.
  - `a_piece_without_flow_is_on_no_route`: a dead end's `own == f64::INFINITY` and no block.
  - `two_roots_of_one_tree_split_their_own_packets`: two inlets of one tree, each with its routes' prefixes ending at `PREFIX_ONE`.
  - `the_route_build_refuses_a_piece_reached_twice_on_one_walk` (a hand-built cycle): `VoxelError::Contract` naming the piece.
  In `tests/trees.rs`: `the_tree_graph_of_set_10_balances_each_piece` (set 10 trees at 1000 um, CPU double: for every piece `|in - out| <= 1e-6 * max(in, out)`); `every_inlet_s_shares_sum_to_one` (set 10 trees and the bile study at 1000 um: per inlet `|sum(share) - 1| <= 1e-12` and the last prefix `== PREFIX_ONE`).
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --lib trees::`, then `HG -p voxel --test trees` (two runs: a name filter applies to every binary of a run, so `--lib trees:: --test trees` would filter out the integration tests). Expected: FAIL to compile (`trees` missing).
- [ ] **Step 3: Implement** `graph.rs` and `routes.rs`. Orientation by the flows' signs; a depth-first walk from each inlet along the flow, children in edge order; `tau` accumulates `S / q_in` per piece, the outlet's piece included; V and B inlets ordered depth-first from their root so each piece's upstream inlets are contiguous; prefixes from the double cumulative sum rounded once, the last set to `PREFIX_ONE`.
- [ ] **Step 4: Run** the same two. Expected: PASS (9 tests: 7 unit, 2 in `tests/trees.rs`).
- [ ] **Step 5: Commit** `feat(voxel): the vessel trees' routes from the perfusion, for the delay trees`.

### Task 2: Delays in double (may start before the batched transport)

**Files:**
- Create: `crates/voxel/src/trees/delay.rs`
- Modify: `crates/voxel/src/trees/mod.rs`, `crates/voxel/tests/trees.rs`

**Interfaces:**
- Consumes: Task 1's `Routes`.
- Produces:
  - `pub trait Packet: Copy + Default + Send + Sync + 'static { type Value: Copy + Default + Send + Sync; type Total: Default + Clone + Send; }` with the route part, the time part, the add to a `Total` and the value interpolation as methods; `impl Packet for f64` (`Value = f64`, `Total = Neumaier`).
  - `pub struct Delays<P: Packet>`; `Delays::new(routes: Arc<Routes>, lanes: usize, dt: f64, window: usize, prefill: impl Fn(usize, usize) -> (P, P::Value)) -> Delays<P>` (`prefill(inlet, lane)`: the packet and value of a step before time 0); `begin(&mut self, t: f64, h: f64, roots: &[(P, P::Value)])` (the root inlets' packets `[root inlet][K]`, then every outlet's delivery; grows a ring where the step would overwrite a slot still read); `outlet(&self, o: usize, k: usize) -> (P::Value, P)`; `take(&mut self, o: usize, k: usize, taken: P)`; `collect(&mut self, i: usize, k: usize, packet: P)` (adds into the inlet's slot for the step); `finish(&mut self) -> StepBooks<'_, P>` with `root_outflow(b, k) -> P` and `continuity(k) -> P` (per outlet terminal `units - taken`, summed over outlets in their order); `content(&self, k: usize) -> P::Total`; `ring_len(&self, i: usize) -> usize`; `#[doc(hidden)] pub fn rewind_for_tests(&mut self, steps: usize)` (moves the head back, as DRIVEN's restore will).
  - In double a route delivers `x * share` of a packet, split in time by the cumulative fraction as a double; a lagged route uses `max(tau, dt)`.

- [ ] **Step 1: Write the failing tests** (unit, `delay.rs`, a fake consumer that takes every outlet's whole delivery and collects given packets):
  - `a_pipe_delivers_its_packets_after_its_delay`: Task 1's pipe at `dt = 0.25`, `tau = 1.0`, prefill 0: a packet of 1 entered in step 0 (from `t = 0` to `0.25`) is delivered whole in step 4 (the step ending at `0.25 + tau`), nothing in steps 0 to 3; with `tau = 1.125` (piece 1's storage 2.5), `0.5` of it in step 4 and `0.5` in step 5, and the outlet's value in step 4 the mean of packet 0's value and the prefill's.
  - `a_tree_at_its_initial_value_stays_there_to_the_bit` (Review Focus 2): prefill and roots at 0.1 for 100 steps: every outlet's value `to_bits() == 0.1f64.to_bits()`.
  - `unequal_steps_deliver_every_packet_exactly_once` (Review Focus 1): random step lengths in `[dt / 64, dt]` (a seeded `SplitMix64`), random packets: the sum of every delivery over the run equals the sum of entered packets within 1e-12, `content == entered - delivered`.
  - `a_tiny_rest_step_grows_the_ring_and_keeps_the_bits`: a run with a step of `1e-6` s after 40 even steps gives the same deliveries as the same run on a ring built 4 times longer, bit for bit, and `ring_len` grew.
  - `a_lagged_route_delivers_from_the_next_step`: a tissue-to-tissue route with `tau = 0.1 < dt`: a packet collected in step s appears at the outlet from step s + 1 only.
  - `a_drivens_window_keeps_the_slots_a_restored_pass_reads`: `window = 20`: after 60 steps, rewind the head 20 steps (`testing` hook `Delays::rewind_for_tests(steps)`), repeat them with the same packets: every delivery equals the first pass's bits.
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --lib trees::delay`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Rings per inlet `[slot][K]` at offsets in one `Vec<P>`, length `floor(tau_max / dt) + 2 + window`; one time ring of the steps' starts and lengths; the cumulative fraction `clamp((T - tau - t_j) / h_j, 0, 1)`; the value `c[a] + f * (c[b] - c[a])` with `f` the time fraction between packet ends.
- [ ] **Step 4: Run** the same. Expected: PASS (6 tests).
- [ ] **Step 5: Commit** `feat(voxel): delays in double over a tree's routes, rings that grow with short steps`.

### Task 3: Delays in fixed point (may start before the batched transport)

**Files:**
- Create: `crates/voxel/src/trees/split.rs`
- Modify: `crates/voxel/src/trees/{delay.rs,mod.rs}`

**Interfaces:**
- Consumes: Task 2's `Packet`, `Delays<P>`.
- Produces: `pub const FRACTION_ONE: u64 = 1 << 32;` `pub fn part(x: i64, before: u64, upto: u64) -> i64` (`sign(x) * (floor(|x| upto / 2^63) - floor(|x| before / 2^63))`, 128-bit products); `pub fn fraction(t: f64, tau: f64, start: f64, h: f64) -> u64` (floor of `clamp((t - tau - start) / h, 0, 1) * 2^32`, exactly `FRACTION_ONE` once `t - tau >= start + h`); `pub fn left_by(x: i64, phi: u64) -> i64` (`sign(x) * floor(|x| phi / 2^32)`); `impl Packet for i64` (`Value = f32`, `Total = i128`), the route part `part(x, prev.prefix, route.prefix)`, the time part a difference of `left_by` at two fractions.

- [ ] **Step 1: Write the failing tests** (unit, `split.rs` and `delay.rs`):
  - `the_route_parts_of_a_packet_sum_to_it`: 10 000 seeded packets in `[-2^62, 2^62]` and random prefix sequences of 1 to 64 routes ending at `PREFIX_ONE`: `parts.iter().sum::<i64>() == x`.
  - `the_split_of_a_negative_packet_sums_to_it` (Review Focus 5): `x = -3`, prefixes `[PREFIX_ONE / 3, PREFIX_ONE]`: parts `[-1, -2]`; every part's sign is `x`'s or 0.
  - `the_time_parts_of_a_packet_sum_to_it`: over random cut fractions ascending to `FRACTION_ONE`, the differences of `left_by` sum to `x`.
  - `fraction_is_one_exactly_past_the_packet`: `fraction(1.25, 0.0, 1.0, 0.25) == FRACTION_ONE`, `fraction(1.0, 0.0, 1.0, 0.25) == 0`.
  - `fixed_delays_keep_their_content_never_negative`: Task 2's `unequal_steps_deliver_every_packet_exactly_once` with i64 packets: `content(k) == entered - delivered` exactly, `content(k) >= 0` after every step.
  - `fixed_and_double_delays_deliver_alike`: the same run in both: every delivery within one unit times the routes of its outlet.
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --lib trees::`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same. Expected: PASS (all of `trees::`).
- [ ] **Step 5: Commit** `feat(voxel): delays in fixed point, every packet split exactly`.

### Task 4: The pieces' amounts and values (may start before the batched transport)

**Files:**
- Create: `crates/voxel/src/trees/pieces.rs`
- Modify: `crates/voxel/src/trees/mod.rs`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: `impl<P: Packet> Delays<P> { pub fn piece_amounts(&self, k: usize) -> Vec<P>; pub fn piece_values(&self, k: usize, scale: f64, initial: f64) -> Vec<f64> }`: a piece's amount the parts of its blocks' routes' pending packets whose age lies in `[a, a + own)` (`a = d` for `Window::FromInlet(d)`, `tau_r - d` for `Window::ToOutlet(d)`), each cut a floor of the cumulative fraction (fixed) or the fraction's product (double); its value `amount / (scale * storage)`, `initial` on a piece of no route.

- [ ] **Step 1: Write the failing tests:** `the_pieces_tile_the_content_exactly` (fixed: Task 3's random run on Task 1's split, converging and draining graphs: after every step `piece_amounts(k).iter().map(|&x| i128::from(x)).sum() == content(k)`); `the_pieces_tile_the_content_to_rounding` (double: within 1e-12 relative); `a_pipe_piece_holds_its_share_of_a_front` (the pipe, own transits 0.25, 0.5 and 0.25 s, prefill 0, inflow 1 from time 0, at `t = 0.5`: piece 0's value 1, piece 1's 0.5 (half of its window filled), piece 2's 0); `a_piece_of_no_route_keeps_the_initial_value`.
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --lib trees::pieces`. Expected: FAIL.
- [ ] **Step 3: Implement.** Inflow trees: one prefix difference per packet over a block; draining trees: a gather over the block's routes, fixed order.
- [ ] **Step 4: Run** `HG -p voxel --lib trees::`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the vessel pieces' amounts tile the trees' content`.

### Task 5: The delays measured, today's PDE extracts, the method page (may start before the batched transport)

**Files:**
- Create: `crates/voxel/examples/tree_delays.rs`, `testdata/voxels/trees_pde/{set10_1000um_infusion.json,set1000_1000um_infusion.json,set10_draining_1000um_bolus.json}`, `docs/methods/voxel/trees.md`, `docs/methods/voxel/delay-routes.svg`
- Modify: `crates/voxel/tests/{trees.rs,accuracy.rs}`, `crates/voxel/src/transport/mod.rs` (`steps_to` to `pub(crate)`, for Task 2's schedule tests if needed), `zensical.toml` (the page under the voxel methods)

**Interfaces:**
- Consumes: Tasks 1-4; today's `Transport` (whichever API main has).
- Produces: `tree_delays --study PATH --voxel-um UM [--threads N] [--dt S]`, one line per tree from `Routes::stats`; the PDE extracts (every second: the tissue amount, the lumen amount, the `V_root` outflow total; JSON `{ "case", "commit", "t": [...], "tissue": [...], "lumen": [...], "v_out": [...] }`): the shipped 0.5 mM infusion to 300 s on sets 10 and 1000, which Task 12 compares with, and a 1 mM bolus of 20 s to 60 s on the draining perfusion (`set_10_recorded_flow_at("trees", 1000.0)`), which Task 6 compares with.

- [ ] **Step 1: Write the failing tests** in `trees.rs`: `the_routes_of_set_10_have_the_measured_delays` (the bile study `vessels_10_ged_trees_bile.study.json` at 1000 um, CPU: `stats(0.25)` per tree, `tau_s` within 1e-3 s of constants taken on main (Ruling T-d, Step 3); the design's values, measured on the spike's base, are what to expect within 1 %: A 11 outlets, `tau_s` `[0.614, 3.537, 5.302]`, `ring_slots` 23; P 11, `[0.641, 2.394, 4.264]`, 19; V 11 inlets, `[0.214, 2.569, 3.158]`, 105; B 11 inlets, `[4.204, 19.941, 28.740]`, 739; `lagged == 0` everywhere). Heavy (`#[ignore]`, `SLIDESIM_VESSELS_10000`): `set_10000_s_biliary_tree_has_feeding_terminals` (B: 10 001 inlets, `lagged >= 1` at 0.25 s, every lagged route's inlet a B well whose `out > 0`, 1723 such wells, `tau_s[2]` within 1 s of the value taken on main, expected near 709.479). In `accuracy.rs`: `write_the_tree_pde_extracts` (`#[ignore = "writes testdata: run with SLIDESIM_WRITE_TREES_PDE=1"]`) and `the_tree_pde_extracts_cover_their_times` (reads the three files: the infusions 301 times to `300.0`, the bolus 61 to `60.0`, every value finite).
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --test trees --test accuracy the_routes the_tree_pde`. Expected: FAIL (example and files missing).
- [ ] **Step 3: Implement** the example; take the test's constants on main (Ruling T-d): run `tree_delays` on hu-gpu at this task's base and paste its values into the tests (a value more than 1 % from the design's is reported to the controller with both, before it is pasted); write the extracts on hu-gpu before any transport change (`SLIDESIM_WRITE_TREES_PDE=1 SLIDESIM_VESSELS_1000=~/slidesim-work/calib-data/trees/Rectangle_quad_1000 HG -p voxel --test accuracy write_the_tree_pde_extracts --run-ignored only`), copy them back, record main's commit in each file; run the example on sets 10, 1000 and 10000 (bile study, 1000 um and 100 um) and write the table into `trees.md` with the design's sections "The routes", "The sub-step rule" (its measured table), "Memory", under `!!! warning "In progress"` naming what is built (the routes, the delays, the pieces) and what is not (the transport on them); draw `delay-routes.svg` (an inlet ring, two routes and their taps, a piece's window) in the style of `vessel-pieces.svg`.
- [ ] **Step 4: Run** `HG -p voxel --test trees --test accuracy the_routes the_tree_pde`; `FULL` (PR 1's gate; the docs build is part of it). Expected: PASS; status 0.
- [ ] **Step 5: Commit** `feat(voxel): the delays of every tree measured, today's trees-mode extracts kept`. **PR 1** (Tasks 1-5).

### Task 6: The CPU transport on delays

**Files:**
- Modify: `crates/voxel/src/transport/{plan.rs,order.rs,sweep.rs,wells.rs,mod.rs}`, `crates/voxel/src/testing.rs`, `crates/voxel/tests/{sweep.rs,transport.rs,batch_pins.rs,accuracy.rs,trees.rs,order.rs}`, the CUDA tests listed by `rg -l 'trees' crates/voxel/tests/*cuda*.rs` (interim ignores)
- Delete: `crates/voxel/tests/tree_split.rs` (its draining perfusion's case moves to `trees.rs`)

**Interfaces:**
- Consumes: batched Task 3's `PhasePlan` (`PhasePlan::new(problem, flow, advection)`, its `node_storage` and `boundary_tags`), `Lanes`, `Lane`; batched Task 4's `Transport::new(plan: Arc<PhasePlan>, lanes: Lanes, threads: usize)`, `lanes()`, `field(k)`, `lane_of(field)`, the per-lane queries, the `[cell][K]` rows, `update`, `links_before`/`balls_after` over K; batched Task 2's `common::fields::{six_fields, six_fields_still, pin_hash, pin, PINS}`; batched Task 7's removal of `TransportPlan`; Tasks 1-4.
- Produces:
  - `PhasePlan` holds tissue cells only: no `node_storage`, edge faces, node rows, `node_tree`, `TreesApart`; `pub trees: Option<Arc<Routes>>` built by `Routes::build(&TreeGraph::of(problem, flow))` where the problem has wells; its order the tissue's alone (`SweepOrder::of_tissue`); a well link's other end is its well (`Routes::well_outlet`, `well_inlet`).
  - The CPU step per batch: the roots' packets (`h * (q * c_end)`, the bits of the root's inflow booking) and `Delays::begin`; the pass before the tissue reading `outlet(well_outlet[w], k).0`, each well's `taken` `h * (out_w * c)`; the tissue's fronts; the pass after into `collect(well_inlet[w], k, h * sums[1])`; `finish`: the roots' outflow into their boundary totals, the trees' continuity into the continuity total.
  - Per lane: `nodes(k)` the pieces' values (f32), `amounts(k).lumen` the content plus the constant of pieces of no route, `boundary(k)` with the roots from the trees.
  - Removed: `SweepOrder::of_tree`, `TreesApart`, the chain order and its lane loop (batched Ruling B-e), `Sweep::apart`.

- [ ] **Step 1: Write the failing tests:**
  - `trees.rs`: `the_cpu_delay_trees_close_the_balance` (set 10 trees at 1000 and 400 um, the bile study at 1000 um, `six_fields()` batched, 80 steps: every lane's balance within 1e-12, content never negative); `a_front_along_one_vessel_arrives_at_its_volume_over_its_flow` (set 10 trees at 1000 um, a step inflow at the A root: the first A outlet's value is 0 before its route's `tau` minus a step and 1 after `tau` plus a step); `the_draining_perfusion_runs_on_lagged_routes` (Review Focus 4: `set_10_recorded_flow_at("trees", 1000.0)`: `stats(dt)` has `lagged > 0`, the balance within 1e-12, and every output's tissue amount within one step's shift of today's: `|a(t) - a_pde(t')| <= |a_pde(t + dt) - a_pde(t - dt)|` for some `t'` in `[t - dt, t + dt]`, against Task 5's `set10_draining_1000um_bolus.json`); `an_output_at_an_odd_time_keeps_the_trees_balance` (Review Focus 1: outputs at 10.1 and 20 s); `a_field_at_its_inflow_value_stays_constant_in_the_trees_mode` (Review Focus 2: initial and inflow 0.5: every tissue value and piece value `== 0.5` to the bit after 40 steps); `a_field_without_advection_keeps_its_trees_at_the_initial_value` (Review Focus 3: `nodes(k)` all equal `initial`, `amounts(k).lumen` constant).
  - `transport.rs`: `the_delay_trees_give_the_same_bits_on_1_8_and_32_threads` (K = 6, 20 steps: state, amounts, totals, `nodes(k)`).
  - `batch_pins.rs`: `batched_lanes_equal_their_pins_on_the_cpu` keeps its beads cases and re-takes its CPU trees cases, `cpu-still-chain-400` renamed `cpu-still-draining-400` (Global Constraints); `batched_runs_keep_the_pins` re-takes its `run-cpu-*` trees cases; `batched_delay_trees_lanes_equal_each_lane_alone` (`six_fields()` on set 10 trees at 400 um, K = 6 against six runs of K = 1: `pin_hash(&t.state(k)?, None, &t.boundary(k)?)` equal per lane).
  - `order.rs`: `the_phase_order_holds_the_tissue_alone` (no index past the tissue cells; depth equals `SweepOrder::of_tissue`'s).
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --test trees --test transport --test batch_pins --test order`. Expected: FAIL.
- [ ] **Step 3: Implement**; the device builds its operator from `DeviceFlows` and holds no `PhasePlan` (batched Task 7), so it keeps today's trees until Task 10 untouched; re-take the CPU trees-mode pins (the CPU trees entries of `PINS`, the trees' hash of `without_sources_the_sweep_keeps_its_bits`, `testdata/voxels/sweep/set10_trees_1000um_{bolus,infusion}.json` with `SLIDESIM_WRITE_SWEEP=1` and `write_the_sweep_extracts_at_the_default_step`, `time_gate_1000`'s trees values at their measured value plus 10 %); mark each CUDA test that compares a trees case with the CPU, the emulation or a trees pin `#[ignore = "delay trees: the device follows in Task 10"]` (sweep and plan) or `"... in Task 11"` (observation, outputs, cells, memory).
- [ ] **Step 4: Run** `HG -p voxel`. Expected: PASS; every beads and lobule pin unchanged. Then `FAST`.
- [ ] **Step 5: Commit** `feat(voxel)!: the CPU transport carries the trees as delays, the tissue swept alone`.

### Task 7: Parts, passes and the single emulation without nodes

**Files:**
- Modify: `crates/voxel/src/transport/{parts.rs,pass_loop.rs}`, `crates/voxel/src/partition/{mod.rs,passes.rs,emulate.rs,emulate/fixed.rs}`, `crates/voxel/tests/{parts.rs,emulate.rs,partition.rs,trees.rs}`, `docs/methods/voxel/transport.md` ("Across several cards": the passes count tissue alone)

**Interfaces:**
- Consumes: batched Task 6's `Transport::on_parts(plan: Arc<PhasePlan>, lanes: Lanes, partition: &Partition, threads: usize)` with any K, `PartedSweep::new(plan: Arc<PhasePlan>, lanes: Lanes, partition: &Partition, precision: Precision)` and the K-wide exchange (`[cut cell][K]`, `[segment][K]`); Task 6; Task 3's `Delays<i64>`.
- Produces: every rank holds the routes and the rings and computes every outlet itself; the draining inlets' packets are the ranks' segment sums gathered once after the last pass (today's venous segments path, `[segment][K]`); booking by part 0; `partition::passes` counts tissue faces alone (`x_v = max_{u -> v} x_u + [part(u) != part(v)]`); `Partition::trees_apart` and the nodes' copies removed; `PartedSweep` in single runs `Delays<i64>` with the device's packets (`rint(k * (q * c))` in `f32`).

- [ ] **Step 1: Write the failing tests:** `parts.rs` `the_parts_with_delay_trees_equal_the_whole_sweep_per_lane` (`six_fields()` on set 10 trees at 400 um, 3 cards of 2 blocks along y, 20 steps, double: every lane's state, amounts, totals, continuity, content and `nodes(k)` equal the whole sweep's); `partition.rs` `the_trees_add_no_pass` (set 10 trees at 400 um, 3 slabs along y: the counted passes equal those of the tissue's crossings alone, and `PassCount::of` names no node); `emulate.rs` `the_emulation_with_fixed_delays_equals_the_whole_in_single` (5 slabs, single, 20 steps: values, amounts and content bits equal one slab's; `fixed_balance(k) == Some(0)` every step); `trees.rs` `the_draining_perfusion_settles_on_parts` (Task 6's draining case on 3 slabs equals the whole).
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --test parts --test emulate --test partition --test trees`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same and `FAST`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): parts and passes without the trees' nodes, the emulation on fixed delays`.

### Task 8: The run, the summary and the outputs on the CPU

**Files:**
- Modify: `crates/voxel/src/run/steps.rs` (`VesselRows` from `nodes(k)`), `crates/voxel/src/observe/{mod.rs,cpu.rs}`, `crates/contracts/src/{voxel_summary.rs,lib.rs}`, `crates/contracts/tests/contracts.rs`, `schemas/voxel-summary-3.schema.json` (generated), `crates/slidesim/src/main.rs`, `crates/slidesim/tests/cli.rs`, `crates/voxel/tests/{store.rs,observe.rs,trees.rs}`, `docs/contracts.md`

**Interfaces:**
- Consumes: batched Task 7's `VoxelTransportBatch`, `BatchRun`, `FieldRef`; Tasks 6-7.
- Produces: `VoxelTransportBatch` loses `order`, gains `pub trees: Option<Vec<VoxelTreeSummary>>`; `pub struct VoxelTreeSummary { pub tree: String, pub inlets: u32, pub outlets: u32, pub routes: u32, pub lagged: u32, pub tau_s: VoxelSpread, pub ring_slots: u64 }`, `pub struct VoxelSpread { pub min: f64, pub median: f64, pub max: f64 }`, `deny_unknown_fields`; `VoxelSweepOrder` removed; version per ruling R7 (`/3` in place while no release carried it). A device run's `trees` is `None` until Task 10 gives the device its routes. The CLI prints per batch `trees: A 11 routes (tau 0.61 to 5.30 s), P ..., V ..., lagged 0`.

- [ ] **Step 1: Write the failing tests:** contracts `a_voxel_summary_batch_lists_its_trees` (round trip; a batch with `order` refused; `trees: null` accepted); CLI `the_cli_prints_the_trees_of_a_batch` (set 10 trees study at 1000 um on the CPU, 10 s: stdout holds `trees: A 11 routes`); `store.rs` `the_store_s_vessel_rows_are_the_pieces_mean_values` (set 10 trees at 1000 um, CPU: `vessels/ged` at each output equals `nodes(0)`'s bits; NaN rows of the other phase as before); `observe.rs` `the_lumen_amount_of_all_equals_the_trees_content` (region `all`'s `amount.lumen` within 1e-12 of `<id>.amount.lumen` at every curve time).
- [ ] **Step 2: Run** `SYNC`; `HG -p contracts -p voxel -p slidesim --test contracts --test store --test observe --test cli`. Expected: FAIL.
- [ ] **Step 3: Implement**; regenerate the schema; `rg -n 'VoxelSweepOrder|\.order\b' crates viewer --glob '!node_modules'` lists every reader to move.
- [ ] **Step 4: Run** the same and `FAST`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel)!: the summary lists each batch's trees; the pieces' values in the store and the observation`.

### Task 9: The device's delays, alone

**Files:**
- Create: `crates/voxel/kernels/trees.cu`, `crates/voxel/src/trees/gpu.rs`, `crates/voxel/tests/trees_cuda.rs`
- Modify: `crates/voxel/src/trees/mod.rs` (`trees/gpu.rs` holds `const SOURCE: &str = include_str!("../../kernels/trees.cu")`, compiled as `observe/gpu.rs` compiles its own), `.config/nextest.toml`

**Interfaces:**
- Consumes: Tasks 1-4; batched Task 8's `LANES` compilation, per-lane constants (`LaneConst`) and the `Arrays` lane fields.
- Produces: `pub(crate) struct DeviceDelays` with `upload(routes: &Routes, lanes, dt, window, precision)`, launches recorded on a stream: `tree_outlets` (the roots' packets from the step's buffer, then a thread per (outlet route, lane)), `tree_book` (a thread per (outlet, lane) for the mismatch, a two-level fixed-tree sum per root outlet over its routes, the counters), `tree_pieces` (a thread per (piece, lane), fixed order over its blocks); device arrays `outlet_value [outlet][K]` (REAL), `outlet_units`, `outlet_taken` (i64 in single, f64 in double), `inlet_units [slot][K]`, `inlet_values [slot][K]`, counters `[tree][K]`; `DeviceDelays::download_for_tests()` returning the CPU `Delays<P>`'s observable state.

- [ ] **Step 1: Write the failing tests** (`trees_cuda.rs`, behind `cuda_or_skip`, a seeded host consumer feeding the same `take` and `collect` to both): `device_delays_equal_the_cpus_in_double` (Task 1's graphs and set 10 trees' and the bile study's routes at 1000 um, K = 1 and 6, 200 steps with an odd step: every outlet's value and units, root outflows, continuity, content, bit for bit); `device_fixed_delays_equal_the_cpus_fixed` (single: the same with `i64`/`f32`); `device_pieces_equal_the_cpus` (both precisions); `the_tree_kernels_take_no_local_memory` (the kernels' local bytes 0 for `LANES` 1, 6, 40).
- [ ] **Step 2: Run** `SYNC`; `HGC -p voxel --test trees_cuda`. Expected: FAIL.
- [ ] **Step 3: Implement.** The arithmetic repeats `split.rs` and `delay.rs` operation for operation (`__umul64hi` for the 128-bit products); a ring's growth reallocates outside the step's graph and re-captures it.
- [ ] **Step 4: Run** the same, plain and poisoned; `/usr/local/cuda-13.0/bin/compute-sanitizer --tool memcheck` on `device_delays_equal_the_cpus_in_double`. Expected: PASS, 0 errors.
- [ ] **Step 5: Commit** `feat(voxel): the delay trees on the device, equal to the CPU's`.

### Task 10: The device's sweep on delays

**Files:**
- Modify: `crates/voxel/kernels/{sweep.cu,plan.cu}`, `crates/voxel/src/transport/{gpu.rs,device_plan.rs,mod.rs}`, `crates/voxel/src/trees/{graph.rs,gpu.rs}`, `crates/voxel/tests/{sweep_cuda.rs,device_plan.rs,batch_pins.rs,emulate.rs,trees_cuda.rs}`

**Interfaces:**
- Consumes: batched Task 7's `Transport::on_device(flows: &DeviceFlows, problem: &PerfusionProblem, lanes: Lanes, precision: Precision)`; batched Tasks 8 (lanes, the `for_each_lane` helper of the chain kernels), 9 (the terminals' passes over K and their `[node][K]` rows), 10 (the staged record, `StagedCell`); Tasks 6, 7, 9.
- Produces: the device's build sorts, deepens and slots tissue cells only; `DeviceFlows::well_sums(&self) -> Result<Vec<[f64; 2]>, VoxelError>` (each well's out and into link flow sums in double, today's `node_rows` sums) and `TreeGraph::with_well_sums(problem, flow, sums)`, so a device run builds its routes without walking the links on the host; the step's graph: `tree_outlets`, per part the pass before reading `outlet_value[o * K + k]` with the warp-combined atomics on `outlet_taken[o * K + k]`, the tissue's fronts, the pass after adding into `inlet_units[slot * K + k]` (single) or `balls_after`'s sums into the inlet packets (double), `tree_book`, the booking; removed: `tree_wavefronts`, `node_balls`, `record_trees`, `wavefront_chain`, `wavefront_table`, `wavefront_walked` (and `common.cuh`'s `for_each_lane` if nothing else calls it), `depths_apart`, `apart_levels`, the per-node `E` and `node_even`, the `[node][K]` rows of batched Task 9 (their place taken by the trees' `[outlet][K]` and `[inlet slot][K]`).

- [ ] **Step 1: Write the failing tests:** `device_plan.rs` `the_device_tissue_order_equals_the_cpus` (set 10 trees at 1000 and 400 um: depth and every wavefront); `trees_cuda.rs` `the_device_well_sums_equal_the_hosts_in_double` (set 10 trees and the bile study at 400 um, bit for bit); `sweep_cuda.rs` `gpu_double_delay_trees_equal_the_cpu_bit_for_bit` (`six_fields()` on set 10 trees at 400 um and the bile study at 1000 um, 40 steps: every lane's state, amounts, totals, continuity, content); `the_device_in_single_equals_the_emulation_with_delay_trees` (set 10 trees at 200 um, K = 1 and 6, 40 steps, `fixed_balance(k) == Some(0)` every step); `the_draining_perfusion_runs_on_lagged_routes_on_the_card` (double equals the CPU); `no_tree_wavefront_kernel_is_left` (the sweep module's functions lack the seven removed names).
- [ ] **Step 2: Run** `SYNC`; `HGC -p voxel --test device_plan --test sweep_cuda --test trees_cuda`. Expected: FAIL.
- [ ] **Step 3: Implement**; re-take `SWEEP_TREES_400_FLOAT_BITS` and the `gpu-*` trees entries of `PINS` (`gpu-*-still-trees-400`, `gpu-single-trees-200`, `gpu-*-still-chain-400` renamed `gpu-*-still-draining-400`), which batched Tasks 8 and 9's `batched_still_lanes_equal_their_pins_*` tests read; remove every `"delay trees: the device follows in Task 10"` ignore.
- [ ] **Step 4: Run** `HGC -p voxel --test sweep_cuda --test batch_pins --test device_plan --test emulate --test trees_cuda`, plain and poisoned; memcheck on `gpu_double_delay_trees_equal_the_cpu_bit_for_bit`. Expected: PASS, 0 errors.
- [ ] **Step 5: Commit** `feat(voxel)!: the device sweeps the tissue alone, its terminals on the delay trees`.

### Task 11: The device's pieces, observation, outputs, cells and memory

**Files:**
- Modify: `crates/voxel/kernels/observe.cu`, `crates/voxel/src/observe/gpu.rs`, `crates/voxel/src/transport/{mod.rs,pyramid.rs}`, `crates/voxel/src/run/{steps.rs,transport.rs}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/testing.rs`, `crates/voxel/tests/{observe_cuda.rs,run_cuda.rs,cells_cuda.rs,bile_cuda.rs,memory_cuda.rs}`

**Interfaces:**
- Consumes: batched Task 13 (`DeviceField`, `Transport::device_field(k)`, the observation's `(base, stride, lane)` views, `Transport::levels`, the run's device batches of any K) and Task 14 (`pub fn bytes_per_voxel_max(phases: u32, fields: u32, tile_scratch: f64, tile_lanes: u32) -> f64`, `ensure_fields_fit`, `diffusion_tile`, a stream per batch); Tasks 9-10.
- Produces: the device's `nodes(k)` and the observation's lumen from `tree_pieces` at curve and output times; `pub(crate) fn tree_bytes(routes: &Routes, lanes: usize, precision: Precision, window: usize) -> u64` (the rings, outlets, counters and the static route and piece arrays) added to the early check's need; `testing::early_need(study) -> u64` for tests.

- [ ] **Step 1: Write the failing tests:** `observe_cuda.rs` `the_device_lumen_observation_equals_the_cpus` (double, set 10 trees at 400 um, regions and MRI: bit for bit with the CPU, `all`'s lumen equal to the content within 1e-12); `run_cuda.rs` `a_run_on_the_card_writes_the_cpus_vessel_rows` (double, set 10 trees at 1000 um: `vessels/ged` equal to a CPU run's); `cells_cuda.rs` `the_cells_on_the_card_keep_their_laws_with_delay_trees` (gadoxetate cells and the bile study at 1000 um, single: the laws' balances, `fixed_balance(k) == Some(0)`); `batch_pins.rs` `batched_runs_keep_the_pins_on_the_card` with its `run-gpu-*` trees cases re-taken; `memory_cuda.rs` `the_draining_rings_count_in_the_early_check` (the bile study at 1000 um, K = 1 and a 40-field derivation: `early_need == bytes_per_voxel_max(..) x voxels + tree_bytes(..)` for the tile `diffusion_tile` chose), `the_device_memory_of_each_phase_stays_within_the_rule_with_the_trees` (set 10 trees at 200 um walking the bins, K = 1, 4, 16: the peak within `bytes_per_voxel_max`, K = 1 at most 64 with three granules of margin).
- [ ] **Step 2: Run** `SYNC`; `HGC -p voxel --test observe_cuda --test run_cuda --test cells_cuda --test bile_cuda --test memory_cuda`. Expected: FAIL.
- [ ] **Step 3: Implement**; remove every `"delay trees: the device follows in Task 11"` ignore.
- [ ] **Step 4: Run** `rg -n 'the device follows in Task 1[01]' crates` (expected: no output); `FULL` (PR 2's gate); `HGC -p voxel -p contracts` plain and poisoned. Expected: status 0, PASS.
- [ ] **Step 5: Commit** `feat(voxel): the device's pieces feed the observation and the outputs; the rings in the early check`. **PR 2** (Tasks 6-11).

### Task 12: Accuracy and the default step

**Files:**
- Modify: `crates/voxel/tests/{accuracy.rs,trees.rs}`, `crates/voxel/tests/common/reference.rs` (`DEFAULT_DT_TREES`), `testdata/studies/voxels/vessels_10_ged_trees{,_cells,_bile}.study.json` (`time.dt`), `testdata/voxels/sweep/set10_trees_1000um_*.json` (re-taken at the new step), `docs/methods/voxel/trees.md` (the accuracy section)

**Interfaces:**
- Consumes: PR 2; Task 5's PDE extracts.
- Produces: the measured accuracy, the shipped trees studies' step, `DEFAULT_DT_TREES` (the beads keep `DEFAULT_DT = 0.25`).

- [ ] **Step 1: Write the tests** (`#[ignore]`, heavy, hu-gpu CPU): `the_delay_trees_meet_the_spikes_step_accuracy` (1 mM bolus for 20 s at A and P, 1000 um, 60 s, against a run at a 32nd of the step: the largest tissue amount difference in % of its peak at most, for set 10 trees, 0.45 / 0.95 / 1.94 at dt 0.25 / 0.5 / 1, and for set 1000 trees (`SLIDESIM_VESSELS_1000`) 0.57 / 1.22 / 2.50); `the_delay_trees_against_the_pde_on_the_infusions` (the shipped 0.5 mM infusion, 1000 um, 300 s, sets 10 and 1000, against Task 5's extracts: the tissue amount within 1.5 % of the plateau at every output second and within 0.1 % from 30 s; the `V_root` outflow and lumen differences printed); `the_default_step_meets_the_accuracy_gates_at_400_um` run for the trees cases at 0.1, 0.25, 0.5 and 1 s.
- [ ] **Step 2: Run** `SYNC`; `HG -p voxel --test accuracy the_delay_trees the_default_step_meets --run-ignored only --no-capture`. Expected: the first two PASS; the third prints the gates' table per step.
- [ ] **Step 3: Decide the step** (the design's call): the largest of 0.1, 0.25, 0.5 and 1 s that passes all four gates (3 % time error, 3 % amounts against the frozen extracts, 2 s arrival, 5 % bolus peak) on both trees cases; set it as `time.dt` of the three shipped trees studies and `DEFAULT_DT_TREES`; re-take the trees sweep extracts at it (`SLIDESIM_WRITE_SWEEP=1`) and `time_gate_1000`'s trees values; record the table and the choice in `trees.md` and the ledger. A step below 0.25 s fails the task: report to the controller.
- [ ] **Step 4: Run** `HG -p voxel --test accuracy --test trees` and `FAST`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(voxel): the trees studies step at <dt> s, the delay trees' accuracy measured`.

### Task 13: The gates on hu-hpc (Ruling T-a and the design's)

**Files:**
- Create: `scripts/slurm/delay_trees.list`
- Modify: `scripts/tests/test_slurm.py`, `docs/methods/voxel/trees.md` (the gates' table), `docs/slurm.md` ("The delay trees' runs")

**Interfaces:**
- Consumes: batched Task 15's `derive_study.py STUDY DIR --fields K` (K copies of the first field, ids `<id>_<k>`, diffusion alternating 300 and 700, porosity alternating its own and half of it, inflows delayed by `2 k` s) and its `batched.list` format; batched Task 8's `SLIDESIM_TIMINGS_FIELDS=K` in `gpu_sweep_timings_on_set_10` (`SLIDESIM_TIMINGS_CASES=<mode or study>:<um>`); Task 12's step.
- Produces: `delay_trees.list`: set 1000 trees at 100 um K = 1 and 8 (`--vessels`, `--fields`), set 10 trees at 200 um K = 1 and 40, set 10 and set 1000 trees at 100 um K = 1 (300 s end to end), the bile study on set 10 at 200 um (1800 s); each single.

- [ ] **Step 1: Write the failing test** `test_the_delay_trees_list_runs_the_trees_mode_gates` (`test_slurm.py`: the list's rows, their `--fields` and `--voxel-um`, each derivation valid by `derive_study.py`). Run `ssh hu-gpu 'cd ~/slidesim-work/check/slidesim-delay-trees && uvx --with numpy --with matplotlib pytest -q scripts/tests/test_slurm.py'` after `SYNC`. Expected: FAIL; implement; PASS.
- [ ] **Step 2: The runs** on hu-hpc (agent build; main built in the same job, alternating, three rounds): the step harness `SLIDESIM_TIMINGS_CASES=<case> SLIDESIM_TIMINGS_FIELDS=<K>` in `run.sbatch` jobs on `GPU=a100,h100` for the many-field gates and `GPU=l40` for K = 1; the CLI runs through `submit.sh array`. Expected (the design's gates):
  - set 1000 trees at 100 um, K = 8: the sweep per field at most 1/3 of K = 1's (Ruling T-a);
  - set 10 trees at 200 um, K = 40: the sweep per field at most 1/10 of K = 1's (Ruling T-a), the whole step per field reported;
  - both: the steps' peak, the rings included, within `bytes_per_voxel_max`;
  - K = 1 at Task 12's step against main at its own step: the step of set 1000 trees at 100 um at most 94 % of main's, set 10 at most 96 %;
  - the transport's time of the shipped set 1000 study at 100 um (300 s) at most 55 % of main's if Task 12 moved the step, else reported;
  - the bile study: the excreted amount at 1800 s within 1 % of main's; the `V_root` and `B_root` outflow curves and the totals reported beside main's.
  A miss: the measured table and a stop for the controller.
- [ ] **Step 3: Write** the table (gate, card, commit, main, branch) into `trees.md` and `docs/slurm.md`.
- [ ] **Step 4: Commit** `perf(voxel): the delay trees' gates measured on hu-hpc`.

### Task 14: The docs

**Files:**
- Modify: `docs/methods/voxel/{trees.md,transport.md,perfusion.md,observation.md,store.md,gadoxetate.md,geometry.md,index.md}`, `docs/{contracts.md,usage.md}`

**Interfaces:**
- Consumes: Tasks 1-13.
- Produces: `trees.md` marked `!!! success "Implemented"`; `transport.md`'s "The trees and the chain" replaced by a short history and a pointer to `trees.md`, and "The equation", "Finite volumes", "The upwind graph and its order" (tissue alone; the depth table's trees rows re-measured), "Conservation", "Precision, balance and determinism", "In a run" and "Across several cards" moved to the delays; `perfusion.md` a pointer from the wells; `observation.md` and `store.md` the pieces' mean; `gadoxetate.md` B as delays and the hepatobiliary table re-measured from Task 13; `geometry.md` the slivers' reason; `index.md` the overview; `contracts.md` the summary's `trees`; `usage.md` memory and run times.

- [ ] **Step 1: Write** the pages; `rg -n 'tree_wavefronts|trees apart|TreesApart|wavefront_chain|VoxelSweepOrder' docs crates --glob '!docs/superpowers/**'` prints only the history paragraph.
- [ ] **Step 2: Run** `FULL` (PR 3's gate, the docs build strict). Expected: status 0.
- [ ] **Step 3: Commit** `docs(voxel): the vessel trees as delays`. **PR 3** (Tasks 12-14).

---

## Self-review

- **Spec coverage.** Rulings 1-2 and "The routes", "The sub-step rule", "Fixed point": Tasks 1-4; ruling 3 (the measured rule): Tasks 2, 3, 5, 12; ruling 4 (the device): Tasks 9-11; ruling 5 (other projects): the PR table and its dependencies; ruling 6 (the interface): Task 2's `outlet`, `take`, `collect` and Task 1's `Routes` public; ruling 7: Tasks 6 and 10 remove the PDE and the chain; ruling 8 and Ruling T-a: Tasks 12-13; "The ring lengths" and DRIVEN's window: Task 2 (`window`, `rewind_for_tests`); "Several cards": Task 7; "The pieces' values": Tasks 4, 8, 11; "What goes": Tasks 6, 10, 14; contracts: Task 8; tests and docs: every task, Task 14.
- **Not in a task, by the spec:** the host-resident history (a lever, not built); dispersion kernels (non-goal); DRIVEN's checkpoint of the trees (DRIVEN's, after this project: its state is the counters and the rings' heads, and Task 2's window test is the contract it relies on).
- **Type consistency.** `TreeGraph`, `GraphPiece`, `GraphEdge`, `GraphRoot`, `GraphWell`, `Routes`, `Inlet`, `Route`, `Outlet`, `End`, `Window`, `PieceBlock`, `RoutePiece`, `TreeStats`, `PREFIX_ONE` (Task 1); `Packet`, `Delays`, `StepBooks` (Task 2); `FRACTION_ONE`, `part`, `fraction`, `left_by` (Task 3); `piece_amounts`, `piece_values` (Task 4); `PhasePlan::trees` (Task 6); `VoxelTreeSummary`, `VoxelSpread` (Task 8); `DeviceDelays` (Task 9); `DeviceFlows::well_sums`, `TreeGraph::with_well_sums` (Task 10); `tree_bytes`, `testing::early_need` (Task 11). Each is defined once and used under that name.
- **Proportion.** Shorter than the spec; no function bodies.

## Pre-flight check: shared files and interfaces

Each row is a pair of tasks that share a file or an interface; "later needs earlier" confirms that the later task's tests run with only the tasks before it.

| Pair | Shared | Later task's tests need | OK |
| --- | --- | --- | --- |
| 1, 2 | `trees/mod.rs`; `Routes` | Task 1's hand-built graphs | yes |
| 2, 3 | `trees/delay.rs`; `Packet`, `Delays` | Task 2's run harness, Task 1's graphs | yes |
| 3, 4 | `trees/mod.rs`; `Delays<i64>` | Tasks 1-3 | yes |
| 1, 5 | `tests/trees.rs`; `Routes::stats` | Task 1 (stats), Task 2 (none) | yes |
| 5, 6 | `tests/trees.rs`; the draining perfusion's PDE extract | Task 5's file, written before Task 6 changes the transport | yes |
| 5, 12 | `tests/accuracy.rs`; the PDE extracts | Task 5's files, written before Task 6 changes the transport | yes |
| 5, 14 | `docs/methods/voxel/trees.md` | none (docs) | yes |
| 6, 7 | `transport/{mod.rs,sweep.rs}`, `tests/trees.rs` | Task 6's CPU sweep and `PhasePlan::trees` | yes |
| 6, 8 | `transport/mod.rs` (`nodes(k)`), `run/steps.rs` | Task 6's `nodes(k)` and `amounts(k)` | yes |
| 6, 10 | `tests/batch_pins.rs`, the interim ignores | Task 6's CPU pins and Task 9's device delays | yes |
| 7, 10 | `partition/emulate.rs`; `Delays<i64>` in the emulation | Task 7's emulation | yes |
| 6 and the device code of batched PR 2 | `PhasePlan`'s fields | Task 6's tests are CPU tests; the device holds no `PhasePlan` (batched Task 7) and keeps today's trees until Task 10, its trees tests ignored by name | yes, by the interim ignores (Ruling T-b) |
| 6, 10 and batched 2 | `common/fields.rs`'s `PINS` | Task 6 re-takes the CPU trees entries, Task 10 the GPU ones, Task 11 the `run-gpu-*` ones; each re-take runs only its own cases | yes |
| 8, 11 | `run/steps.rs`, `observe/`; the summary's `trees` | Task 8's CPU outputs (compared against) | yes |
| 9, 10 | `trees/gpu.rs`, `tests/trees_cuda.rs`; `DeviceDelays` | Task 9's kernels | yes |
| 10, 11 | `transport/{gpu.rs,mod.rs}` | Task 10's step graph | yes |
| 11, 13 | `cuda/memory.rs`; `tree_bytes` in the peak | Task 11 | yes |
| 12, 13 | the trees studies' `time.dt` | Task 12's step | yes |
| 6-11 and batched 2-14 | `PhasePlan`, `Lanes`, `Transport`, `on_device`, `sweep.cu`, `plan.cu`, the terminals' passes, `DeviceField`, `bytes_per_voxel_max` | batched PRs 1 and 2 merged (this PR 2 starts after batched PR 2) | yes |
| 12-14 and batched 15-16 | `derive_study.py --fields`, `batched.list`, `SLIDESIM_TIMINGS_FIELDS`, the docs batched Task 16 writes (`transport.md`, `usage.md`, `slurm.md`) | batched PR 3 merged | yes |
| 1-5 and batched 4 | `transport/mod.rs` (`steps_to`'s visibility, Task 5 only if needed) | nothing of batched; a one-line merge either way | yes |
