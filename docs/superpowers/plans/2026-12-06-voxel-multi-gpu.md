# Voxel scale-up A: several GPUs and finer grids Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Set 1000 in the trees mode at 50 um (1.6e9 voxels) runs 300 s in 1200 steps on the five RTX 4090 of hu-gpu in at most 10 minutes, at most 64 bytes per voxel per card in single, with the same bits on 1 to 5 cards.

**Architecture:** The grid is cut into slabs along one axis (one per card, cuts at multiples of 16 voxels), and each slab optionally into `K` blocks. Every card runs the same program on its slab (one host thread per card): the perfusion's conjugate gradient with halo exchanges, then per step the implicit sweep of its slab repeated in passes until no value crossing a cut changes, every value crossing a cut going through one `Exchange` interface. Every sum spread over cards is taken per fixed 16^3 brick of the global grid (or per fixed segment of a ball's row) and combined in a fixed tree, so one card and five give the same bits; a partitioned CPU reference checks this in CI.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` 0.19 (driver, NVRTC, dynamic loading, pinned host memory), CUDA C kernels compiled by NVRTC, rayon, `libc` (thread affinity, already in the workspace), zarrs, serde/schemars contracts.

**Spec:** `docs/superpowers/specs/2026-12-06-voxel-multi-gpu-design.md`. Read it, the speed design (`2026-12-05-voxel-speed-design.md`) and the methods pages `docs/methods/voxel/{transport,perfusion,solver,store}.md` before any task.

## PR boundaries

- **PR 1 (Tasks 1-6): measured first; partition, deterministic sums, the partitioned CPU reference.** The pass count with its stop rule, the `Partition`, brick sums and ball segments (CPU and the one-card CUDA path together, so CPU = GPU stays bit for bit), 64-bit global indices, the `Exchange` and its host implementation, the partitioned CPU sweep. CI checks partition equality bit for bit.
- **PR 2 (Tasks 7-11): one card under 64 bytes per voxel, fixed point in single.** Perfusion, plan build, sweep and output each under the limit; the sweep's single path without double precision; the one-card memory gate on set 1000 trees at 100 um.
- **PR 3 (Tasks 12-16): several cards.** Cards and the CUDA exchange, the perfusion on cards, plan and sweep on cards (with `K` blocks on the device), contracts and CLI, the run.
- **PR 4 (Tasks 17-18): gates.** The carried one-card targets with the measured default `K`; the five-card gates and the final docs.

Each PR is green in CI (CPU) on its own and carries in its description the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on one free hu-gpu card. Each PR branches from main after the previous one merges (or stacks on it while it is in review).

## Parallel work with scale-up B

B (`2026-12-06-voxel-cells-design.md`) is built at the same time. Whichever merges second rebases; these tasks touch B's ground:

- **Task 2** adds `crate::reduce` (brick sums and the fixed tree). B's plan (`2026-12-06-voxel-cells.md`, Task 5) specifies the same module with the same interface and shape; whichever lands first creates it, and the other uses it as it is (if B's landed first, Task 2 only adds its moves of the sweep's and the perfusion's sums onto it).
- **Tasks 9 and 10** change the device sweep's state (fixed point in single) and the output path (levels up to `ALIGN_LEVELS` on the device). B's cell step reads the transport's values per voxel and writes MRI through `Store::write_field_levels`.
- **Task 15** changes `contracts::VoxelOptions` and `voxel_summary.rs`. If B already moved the summary to `voxel-summary/2` and no release carried it, A joins `/2`; else A takes the next number.
- **Task 16** moves the run's loop into one closure per card (`run/cards.rs`). B's Strang loop in `run.rs` moves into that closure at the rebase.

## Global Constraints

- Docs, comments, commits and PRs in plain English; never the em dash character; never any agent attribution (no Co-Authored-By, no "Generated with" lines) in commits, PRs, code or docs. Conventional commits.
- No backwards compatibility: contracts move, every consumer moves, no aliases, no second one-card path beside the card path. Schemas only via `cargo run -p contracts --example write-schemas`. Never edit CHANGELOG.md or generated files by hand.
- Kernels: plain CUDA C in `crates/voxel/kernels/*.cu`, embedded with `include_str!`, compiled by NVRTC with `--fmad=false` fixed in `CudaDevice::module` (`FIXED_OPTIONS`), driven by `cudarc`; no cuBLAS, CUB, Thrust, NCCL or MPI. Double runs equal the CPU reference bit for bit.
- `crates/voxel` depends on no `petsc`, `ceed`, `pde`, `cells`, `parallel`; the only new dependency is `libc = "0.2.191"` (the workspace's version) for thread affinity.
- Determinism: no float atomics; every sum whose terms may lie on two cards is a brick sum or a ball segment sum (Tasks 2, 3) combined in the fixed tree; two runs give the same bits; 1 to 5 cards and any `K` give the one-card bits, in single and in double.
- Values from the design, verbatim: block 100 x 100 x 20 mm at 50 um = 2000 x 2000 x 400 = 1.6e9 voxels; 300 s in 1200 steps of 0.25 s in at most 10 minutes end to end; at least 10 % of every card free throughout; at most 64 bytes per voxel on the device in single in every phase, the output's levels included; double runs keep about 100 bytes per voxel; single within 1e-5 of double; carried one-card targets: set 10 beads at 100 um plan and steps at most 40 s and the run at most 78 s, set 10 trees at 200 um under 20 s, the sweep at 50 % or more of DRAM bandwidth; global indices 64-bit (20 um is 2.5e10 voxels), indices inside a slab 32-bit; stop rule: more than 8 passes for set 1000 trees at 50 um on the best axis stops the build for a ruling.
- Cuts at multiples of `ALIGN = 2^ALIGN_LEVELS = 16` voxels (`ALIGN_LEVELS = 4`): the output levels 0 to 4 and the multigrid levels 0 to 3 are made per slab; coarser ones from level 4 gathered (Tasks 9, 13).
- The run takes `--device cuda --gpus 0,1,2,3,4`; default one card, GPU 0. All traffic between cards goes through `Exchange` (Task 5); the first implementation stages through pinned host buffers, one stream and one host thread per card, the thread pinned to the card's NUMA node.
- Local tests: `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts` (the `slidesim` CLI tests and the pde and PETSc crates need `source deps/install/native-check/env.sh` first); `scripts/check.sh --fast` per task; full `scripts/check.sh` only before a PR. A test on more than one thread gets an entry in `.config/nextest.toml` (default and ci lists; `scripts/tests/nextest_config.py` checks). Long descriptive snake_case test names; doc comments on every public item.
- hu-gpu (`ssh hu-gpu`) is shared: `source ~/.cargo/env`, checkout of the branch under `~/slidesim-work/scale-up-a`, `nice -n 10 taskset -c 0-31`, tests with `-p voxel -p contracts` only and `SLIDESIM_REQUIRE_CUDA=1`, on one GPU that `nvidia-smi` shows free (`CUDA_VISIBLE_DEVICES`). Several ranks on that one card stand in for several cards in tests. Runs on all five cards only when all five are idle, with a `taskset` holding 16 CPUs of each NUMA node (`lscpu -p=CPU,NODE`). ncu is admin-only: use nsys or bytes over time. No peer-to-peer between cards (every exchange through host memory); GPUs 0-2 on NUMA node 0, 3-4 on node 1.
- Temp files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`; heavy runs on hu-gpu, not the workstation.

## Review Focus

1. **More slabs or blocks than aligned layers along the axis** (set 10 at 400 um has 50 voxels along z: at most 3 slabs of 16): refused before any allocation, naming the axis, its voxels and the alignment (Task 1).
2. **A slab or block without tissue** (a card whose part of the box is empty): it takes part in every exchange with empty buffers, the run neither hangs nor divides by zero, and the result equals one card's (Task 6 on the CPU, Task 14 on the device).
3. **A ball across a cut whose node is fed from both sides** (a draining A or P terminal, R17): the node's value is the same on every card and equals one card's (Task 6, Task 14).
4. **A GPU list the machine cannot serve** (`--gpus 0,0`, `--gpus 7` on five cards, `--gpus` without `--device cuda`): refused with the ordinal and the reason before the study is read (Task 15).
5. **One card running out of room while the others have it** (the card of the densest slab): the run refuses before it allocates, naming the card and its slab, when any card would fall under 10 % free (Task 16).

---

### Task 1: The partition and the measured passes

**Files:**
- Create: `crates/voxel/src/partition/mod.rs`, `crates/voxel/src/partition/passes.rs`, `crates/voxel/examples/cut_passes.rs`, `crates/voxel/tests/partition.rs`
- Modify: `crates/voxel/src/lib.rs` (`pub mod partition;`), `crates/voxel/src/error.rs`, `docs/methods/voxel/transport.md` (new section "Across several cards" with the measured table)

**Interfaces:**
- Produces:
  - `pub const ALIGN_LEVELS: usize = 4; pub const ALIGN: usize = 1 << ALIGN_LEVELS;`
  - `pub enum Axis { X, Y, Z }` with `index(self) -> usize` and `letter(self) -> char`.
  - `layer_weights(problem: &PerfusionProblem, axis: Axis) -> Vec<u64>`: the free tissue voxels (the transport's tissue cells) per layer along `axis`.
  - `Partition::new(dims: [usize; 3], axis: Axis, cards: usize, blocks: usize, weights: &[u64]) -> Result<Partition, VoxelError>`, `Partition::whole(dims: [usize; 3]) -> Partition`; `axis()`, `cards()`, `blocks()`, `parts() -> usize` (`cards * blocks`, part `p` on card `p / blocks`), `part_range(p: usize) -> Range<usize>` (layers along the axis), `part_of(ijk: [usize; 3]) -> usize`, `slab(card: usize) -> Slab`.
  - `Slab { axis: Axis, range: Range<usize>, origin: [usize; 3], dims: [usize; 3] }` (its own voxels, no halo) with `voxels() -> u64`, `halo_below() -> bool`, `halo_above() -> bool`.
  - `VoxelError::Partition { axis: char, voxels: usize, parts: usize }`, message `"cannot cut the {voxels} voxels along {axis} into {parts} parts at multiples of 16 voxels: each part needs at least 16"`.
  - `partition::passes::Crossings { tissue: Vec<u8>, nodes: Vec<u8> }` (`nodes[n * parts + q]`, node `n`'s copy on part `q`), `count_crossings(problem: &PerfusionProblem, flow: &PerfusionSolution, partition: &Partition) -> Result<Crossings, VoxelError>`, `PassCount { passes: u32, revisited: Vec<u64> }`, `PassCount::of(c: &Crossings) -> PassCount`.

The cuts (cards first, then each card's slab into its blocks by the same rule on its layers):
```text
groups: the layers along the axis in runs of ALIGN (the last may be shorter); W_g their weights
error Partition if groups < parts
cut k (k = 1 .. parts-1) after the group g_k in (g_{k-1}, groups - (parts - k)] whose prefix
weight is closest to k * W / parts (ties: the lower)
```
The count, lean (no `TransportPlan`, so it fits set 1000 at 50 um on the host), its upwind relation the plan's (tissue faces from `flow.face_flux`, edges from `flow.edge_flow`, well links from `flow.well_flows`, each with flow > 0):
```text
visit the cells by (p descending, cell ascending) as SweepOrder does; Cycle as it does
tissue v in part Q: x_v = max over upwind u: x_u + [part(u) != Q] (tissue u), x_{n,Q} (node n)
node n, copy on part Q: x_{n,Q} = max over upwind: x_{m,Q} (edge from m), x_v + [part(v) != Q]
                        (ball link from voxel v); 0 for nothing upwind
passes = 1 + max over tissue v of x_v; revisited[p - 1] = #{tissue v : x_v >= p}, p = 1 .. passes-1
```
Nodes upwind of no tissue (the venous tree) count only through tissue, so they add no pass (they are finished after the last pass, Task 6).

- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/partition.rs`:
  - `cuts_sit_at_multiples_of_16_and_balance_the_tissue`: dims `[250, 250, 50]`, axis X, uniform weights, 5 cards: every inner cut `% 16 == 0`; each slab's weight within the weight of one group of 16 layers of `W / 5`.
  - `a_partition_with_more_parts_than_aligned_groups_is_refused_naming_the_axis` (Review Focus 1): dims `[250, 250, 50]`, axis Z: 4 cards is `Err(VoxelError::Partition { .. })` whose message holds `z`, `50` and `16`; 3 cards is `Ok`; X with 3 cards and `K = 6` (18 parts > 16 groups) is `Err`.
  - `blocks_cut_each_slab_again_by_the_same_rule`: X, 2 cards, `K = 3`: 6 parts, block cuts inside each slab at multiples of 16, `part_of` agrees with `part_range` for every layer.
  - `one_part_takes_one_pass`: set 10 trees at 1000 um (`common::transport::set_10_flow_at`), `Partition::whole`: `passes == 1`, `revisited` empty.
  - `the_crossings_follow_the_plans_upwind_graph`: set 10 trees and beads at 1000 um, X with 3 cards and `K = 2`: per cell the test's own DP over `TransportPlan::upwind_flows()` in `plan.order()` (the rule above) equals `count_crossings` for every tissue cell and node copy.
  - `a_tube_cut_three_times_along_its_flow_takes_four_passes`: `common::transport::tube`, 4 parts along its axis: `passes == 4`; along an axis across it: `passes == 1`.
- [ ] **Step 2: Run** `env -u CARGO_TARGET_DIR cargo nextest run -p voxel --test partition`; expect compile errors.
- [ ] **Step 3: Implement** the module, the error, the cuts and the count (the sort with `par_sort_unstable_by` as `SweepOrder`, the DP by wavefront on the pool).
- [ ] **Step 4: Run**; expect PASS.
- [ ] **Step 5: Write the example** `cut_passes`: `--study PATH --voxel-um UM [--device cpu|cuda] [--threads N] [--axes x,y,z] [--cards 2,3,4,5] [--blocks 1,2,4,8,16]`; assembles the problem, solves the perfusion (CUDA only where it fits one card; `face_flux` from `cpu::face_fluxes` as `solve_with` does), prints per (axis, cards, K) the passes, the mean of `revisited` over the repeated passes and the slab weights' imbalance (largest over mean).
- [ ] **Step 6: Locate set 100 and set 1000 on hu-gpu:** `ssh hu-gpu 'find ~/slidesim-work -maxdepth 4 \( -name "Rectangle_quad_1000" -o -name "Rectangle_quad_100" -o -name "*1000*.study.json" \) 2>/dev/null'` (the speed plan's study was `~/slidesim-work/runs/t15/trees1000_100_300.study.json`); make the 50 um variant by `--voxel-um 50`.
- [ ] **Step 7: Measure on hu-gpu** (release, `nice -n 10 taskset -c 0-31`): set 10 beads and trees at 200 and 100 um, set 1000 trees at 100 um (perfusion on one free card) and at 50 um (perfusion on the CPU, in the background; check `free -g` first and stop if the process would take more than 1 TB). Record the table.
- [ ] **Step 8: Apply the stop rule:** if set 1000 trees at 50 um with 5 cards and `K = 1` needs more than 8 passes on every axis, stop and report the table for a ruling. Else set `pub const DEFAULT_AXIS: Axis` to the axis with the fewest passes there (ties: the fewest revisited cells), with the table in its doc comment.
- [ ] **Step 9: Record the one-card baseline** on hu-gpu from main (release CLI, one free card, single, 300 s): set 10 beads at 100 um, set 10 trees at 200 um, set 1000 trees at 100 um; per phase time and device peak from `summary.json`. The anti-goal (no slower one-card path) is checked against it in Tasks 8, 10 and 17.
- [ ] **Step 10: Write** the table and the baseline into `docs/methods/voxel/transport.md` ("Across several cards": slabs, the alignment, passes, the count's rule, the table).
- [ ] **Step 11: Commit** `feat(voxel): the partition into slabs and the measured passes of a cut sweep`.

### Task 2: Partition-independent sums

**Files:**
- Create: `crates/voxel/src/reduce.rs`, `crates/voxel/kernels/reduce.cuh`, `crates/voxel/tests/reduce.rs`
- Modify: `crates/voxel/src/lib.rs`, `crates/voxel/src/perfusion/balance.rs` (`Neumaier` becomes `pub(crate)` of `reduce`), `crates/voxel/src/transport/sweep.rs`, `crates/voxel/src/transport/gpu.rs`, `crates/voxel/kernels/sweep.cu`, `crates/voxel/kernels/vector.cu`, `crates/voxel/src/perfusion/cuda.rs`, `crates/voxel/src/cuda/mod.rs` (`-DBRICK`, `-DLANES`), `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{sweep,sweep_cuda,perfusion_cuda}.rs`

**Interfaces:**
- Consumes: `ALIGN` (Task 1).
- Produces (`crate::reduce`, `pub` for B and the tests):
  - `pub const BRICK: usize = ALIGN; pub const LANES: usize = 32;`
  - `pub trait Accumulator: Copy + Default + Send + Sync { fn add(&mut self, x: f64); fn merge(&mut self, other: Self); fn value(self) -> f64; }`, implemented by `Plain(f64)` and `Neumaier`.
  - `bricks(dims: [usize; 3]) -> [usize; 3]`, `brick_of(dims: [usize; 3], ijk: [usize; 3]) -> u64` (bricks x fastest).
  - `brick_sum<A: Accumulator>(dims: [usize; 3], brick: u64, value: impl Fn(u64) -> Option<f64>) -> A`: `value` of each global voxel, `None` adds nothing.
  - `tree_combine<A: Accumulator>(partials: &[A]) -> A`: the shape of `row_tree_sum` (aligned pairs, an odd last carried up), `A::default()` for none.
  - `grid_sum<A: Accumulator>(dims: [usize; 3], value: impl Fn(u64) -> Option<f64> + Sync) -> A`: every brick on the pool, combined.

The shape (CPU and `reduce.cuh` alike):
```text
brick b: voxels at in-brick position q = x + 16 (y + 16 z), x, y, z in 0..16, those inside the grid
lane j (0..32): adds the voxels q = j, j + 32, j + 64, ... ascending; lanes merged 0, 1, .., 31
bricks: tree_combine over the brick ids (on one card the tree may run on the device, same bits)
```
Moved onto it: the CPU and device sweep's amounts (tissue `S_c u_c` per brick; the lumen in node order as one Neumaier per 4096 nodes, tree-combined), the compensation's amount (per brick a Neumaier over the steps; nodes as the lumen); the device perfusion's dot products (`Plain`, replacing `dot_partial`'s strided shape). The boundary faces' totals sum per boundary in the order of the key (the face's cell's global voxel `u64`, then its direction; roots by root index after the bead links). The CPU perfusion keeps its own sums (it is not partitioned and matches the device only to tolerance).

- [ ] **Step 1: Write the failing tests:**
  - `reduce.rs`: `a_grid_sum_does_not_depend_on_the_partition`: random values (one in ten `None`) on dims `[83, 47, 37]`; for X, Y, Z with 1 to 3 cards and `K` 1 or 2 where `Partition::new` accepts it, each part's brick partials placed by brick id and `tree_combine`d equal `grid_sum` bit for bit, for `Plain` and `Neumaier`. `a_brick_sums_in_32_lanes_of_every_32nd_voxel`: one full brick, `brick_sum` equals a hand-written lane loop bit for bit. `the_tree_combine_is_the_row_tree_sum`: for 0 to 300 `Plain` values equal `row_tree_sum`.
  - `sweep.rs`: `the_amounts_are_brick_sums_of_the_state`: set 10 trees at 1000 um after 20 steps, `amounts()` equals `grid_sum::<Neumaier>` of `storage * state` over the tissue cells (and the node blocks) computed in the test, bit for bit.
  - `sweep_cuda.rs`: `gpu_double_amounts_equal_the_cpu_bit_for_bit`: the four 1000 and 400 um bolus cases, 60 s: `amounts()`, `boundary()` and the continuity equal the CPU's exactly (today only the values do).
  - `perfusion_cuda.rs`: `the_well_csr_matvec_keeps_the_bits` re-pinned (Step 4).
- [ ] **Step 2: Run** locally (`--test reduce --test sweep`); expect FAIL.
- [ ] **Step 3: Implement** `reduce`, `reduce.cuh` (a warp per brick, lane `j` as above, the voxel's slot through a voxel-to-slot map on the device, which Task 8 keeps in place of the neighbour slots), and move the sums above; delete `dot_partial`/`dot_final` and `book_continuity`'s slot blocks (no second shape). `transport_buffers` counts brick partials in place of slot blocks.
- [ ] **Step 4: Run** locally; expect PASS. On hu-gpu run `perfusion_cuda` once to read the new `TREES_400_PRESSURES` hash, re-pin it (the design's one-time change), then the whole `-p voxel`; expect PASS. Record the step and perfusion times of set 10 beads at 200 um against Task 1's baseline (at most 2 % slower).
- [ ] **Step 5: Commit** `feat(voxel): sums per fixed brick of the grid, the same on any partition`.

### Task 3: Ball sums in segments of the global grid

**Files:**
- Modify: `crates/voxel/src/wells.rs`, `crates/voxel/src/transport/wells.rs`, `crates/voxel/src/transport/sweep.rs`, `crates/voxel/src/perfusion/cpu.rs` (`well_sums`, `well_magnitude`), `crates/voxel/kernels/{wells.cuh,wells.cu,sweep.cu}`, `crates/voxel/src/cuda/wells.rs`, `crates/voxel/src/transport/device_plan.rs` (ball tasks), `crates/voxel/tests/{wells,sweep,perfusion_cuda,sweep_cuda}.rs`, `docs/methods/voxel/perfusion.md` (trees mode, the sum's shape)

**Interfaces:**
- Consumes: `ALIGN`, `row_tree_sum`.
- Produces: `wells::segments(origin_x: usize, len: usize) -> impl Iterator<Item = Range<usize>>` (a box row's voxels split at the global multiples of `ALIGN`, box-relative ranges); `wells::ball_sum(rows: &[Vec<f64>]) -> f64` (per row its segments' sums, rows in today's order). Every ball sum (the perfusion's well sums and magnitudes, the transport's node in-flows) on the CPU and the device has this shape:
```text
segment: its terms left to right, as a row is summed today (its first term first)
row: its segments' sums left to right
ball: the rows' sums by row_tree_sum (rows along x, by y then z)
```
A card holding part of a ball sums its segments; the rows and the tree are combined from all cards' segment sums (Tasks 6, 13, 14).

- [ ] **Step 1: Write the failing tests:** in `tests/wells.rs` `a_ball_row_splits_at_multiples_of_16_of_the_grid` (origin 13, length 40: `[0..3, 3..19, 19..35, 35..40]`) and `a_ball_sum_does_not_depend_on_where_its_box_is_cut` (random terms on a box at x 13 of 40 x 7 x 5; segment sums made per part for cuts at x 16, 32, 48 along X and at y and z cuts, combined, equal `ball_sum` of the whole bit for bit).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement** the shape on the CPU and in `wells.cuh`/`sweep.cu` (a task of the ball tasks covers whole segments; the warp's tree unchanged).
- [ ] **Step 4: Run** locally; on hu-gpu read and re-pin `TREES_400_PRESSURES` again, then `-p voxel`: `the_device_imbalance_equals_the_host_imbalance` and `gpu_double_sweep_equals_the_cpu_bit_for_bit` pass with both sides moved; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): ball sums in segments aligned to the grid`.

### Task 4: 64-bit indices into the whole grid

**Files:**
- Modify: `crates/voxel/src/{grid.rs,wells.rs,problem.rs}`, `crates/voxel/src/transport/{plan.rs,wells.rs,device_plan.rs}`, `crates/voxel/src/perfusion/{cuda.rs,mod.rs}`, `crates/voxel/src/store/{mod.rs,multiscale.rs}`, `crates/voxel/src/partition/mod.rs`, `crates/voxel/kernels/*.cu` where a global position is held; `crates/voxel/tests/{grid,partition,reduce}.rs`

**Interfaces:**
- Produces: on the host a global voxel position, brick id or store position is `u64` (or `usize`), never `u32` (`BoundaryFace::outside: u64`, `PlanWells` voxels `u64`, `PerfusionSolution::well_flows -> (Vec<u64>, Vec<f64>)`); on the device a global position is `u64` and a position inside a slab `u32`. `Slab::local(global: u64) -> Option<u32>`, `Slab::global(local: u32) -> u64`. `Partition::new` refuses a slab whose voxels with its halo pass `u32::MAX` (`VoxelError::Capacity` naming the card), and every other 32-bit check names a card's slab, not the grid.
- [ ] **Step 1: Audit** `rg -n "as u32|: u32|Vec<u32>|u32 \*|u32 at|u32 i" crates/voxel/src crates/voxel/kernels` and list in the commit message each global position moved to 64 bits.
- [ ] **Step 2: Write the failing tests:** `grid_indices_pass_32_bits` (`Grid` of dims `[200_000, 200_000, 1]`, no data: `index`/`ijk` round trip at `4e10 - 1`); `a_partition_of_2_5e10_voxels_cuts_by_its_weights` (dims `[5000, 5000, 1000]`, 20 um over the block, synthetic weights, 16 cards along X: the slabs' `voxels()` sum to `2.5e10`, each at most `u32::MAX`; in the last slab `Slab::local` of a global position above `2^32` is `Some` and `Slab::global` takes it back); `brick_ids_pass_32_bits` (`brick_of` at `[4999, 4999, 999]` equals the arithmetic); `a_slab_past_32_bits_is_refused_naming_the_card` (5 cards on that grid: `Partition::new` is `VoxelError::Capacity` naming `card 0` and its voxels).
- [ ] **Step 3: Run**; expect FAIL. **Step 4: Implement.** **Step 5: Run** locally and on hu-gpu; expect PASS.
- [ ] **Step 6: Commit** `refactor(voxel): 64-bit positions in the whole grid, 32-bit inside a slab`.

### Task 5: The exchange and its host implementation

**Files:**
- Create: `crates/voxel/src/partition/exchange.rs`, `crates/voxel/tests/exchange.rs`
- Modify: `crates/voxel/src/partition/mod.rs`, `crates/voxel/src/error.rs`, `.config/nextest.toml`

**Interfaces:**
- Produces:
  - `pub trait Exchange: Send + Sync { fn ranks(&self) -> usize; fn swap(&self, rank: usize, sends: &[Outgoing<'_>], receives: &mut [Incoming<'_>]) -> Result<(), VoxelError>; fn all_gather(&self, rank: usize, mine: &[u8], all: &mut Gathered) -> Result<(), VoxelError>; fn abort(&self, rank: usize, reason: &str); }`
  - `Outgoing<'a> { to: usize, bytes: &'a [u8] }`, `Incoming<'a> { from: usize, bytes: &'a mut [u8] }` (sizes agreed by both sides), `Gathered { bytes: Vec<u8>, offsets: Vec<usize> }` (rank `r`'s at `offsets[r]..offsets[r + 1]`, reused between calls).
  - `HostExchange::new(ranks: usize) -> Arc<HostExchange>`: a barrier per call, the receiver copies from the sender's slice; no allocation after the first call of a size.
  - `on_ranks<T: Send>(exchange: Arc<dyn Exchange>, f: impl Fn(usize) -> Result<T, VoxelError> + Sync) -> Result<Vec<T>, VoxelError>`: one scoped thread per rank; a rank's error aborts the exchange and is returned (the first by rank).
  - `VoxelError::Exchange(String)`, message `"the exchange between cards: {0}"`.
- [ ] **Step 1: Write the failing tests** (nextest entries for each):
  - `a_swap_delivers_each_neighbours_bytes`: 5 ranks in a line, 100 rounds of random lengths: every rank receives from `r - 1` and `r + 1` exactly what they sent that round.
  - `all_gather_gives_every_rank_the_same_bytes_in_rank_order`: lengths `3 r + 1`.
  - `a_failing_rank_ends_the_others_with_an_error_not_a_hang`: rank 2 returns `Err` before its first swap; `on_ranks` returns rank 2's error within 5 s and the others' calls returned `VoxelError::Exchange`.
  - `one_rank_swaps_with_no_one`: `HostExchange::new(1)`, empty sends, `all_gather` of its own bytes.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the exchange between cards and its host implementation`.

### Task 6: The partitioned CPU reference

**Files:**
- Create: `crates/voxel/src/transport/parts.rs`, `crates/voxel/src/transport/pass_loop.rs`, `crates/voxel/tests/parts.rs`
- Modify: `crates/voxel/src/transport/{mod,order,sweep,plan}.rs`, `crates/voxel/src/error.rs`, `crates/voxel/tests/common/sweep.rs`, `.config/nextest.toml`, `docs/methods/voxel/transport.md` ("Across several cards": the pass loop, the reductions)

**Interfaces:**
- Consumes: `Partition`, `count_crossings`, `reduce`, ball segments, `Exchange`, `on_ranks`.
- Produces:
  - `Transport::on_parts(plan: TransportPlan, partition: &Partition, threads: usize) -> Result<Transport, VoxelError>`: the CPU sweep cut into the partition's parts, one rank per card on `HostExchange`, each rank's blocks in it; every other `Transport` method as for `Transport::new` (`state()` gathered in cell order).
  - `Transport::passes(&self) -> PassStats` with `pub struct PassStats { pub min: u32, pub mean: f64, pub max: u32 }` (over the steps so far; 1 for an unpartitioned transport).
  - `SweepOrder::of_part(plan: &TransportPlan, flow: &PerfusionSolution, partition: &Partition, part: usize) -> Result<SweepOrder, VoxelError>`: the part's tissue cells and every node, depths from upwind cells of the same part only.
  - `transport::pass_loop::{PartSweep, step_on_rank, MAX_PASSES}` (`pub(crate)`; the device implements `PartSweep` in Task 14), values as bytes so one trait serves both precisions:
    ```rust
    trait PartSweep {
        fn part(&self) -> usize;
        fn neighbours(&self) -> &[usize];                 // the parts it shares a cut with
        fn begin(&mut self, t: f64, h: f64) -> Result<(), VoxelError>; // its u^n cut layers out
        fn sweep(&mut self) -> Result<(), VoxelError>;
        fn outgoing(&self, to: usize) -> &[u8];           // its cut values for part `to`
        fn segments(&self) -> &[u8];                      // its cut balls' segment sums
        fn incoming(&mut self, from: usize) -> &mut [u8]; // part `from`'s cut values
        fn set_segments(&mut self, all: &Gathered);       // every part's segment sums
        fn settle(&mut self) -> bool;                     // received != used, bitwise; then used = received
        fn finish(&mut self) -> Result<(), VoxelError>;   // venous nodes, booking, commit
    }
    ```
    `step_on_rank(rank: usize, exchange: &dyn Exchange, blocks: &mut [impl PartSweep], t: f64, h: f64) -> Result<u32, VoxelError>` returns the passes; `const MAX_PASSES: u32 = 64`.
  - `VoxelError::Passes { field: String, passes: u32 }`, message `"the sweep of field '{field}' did not settle after {passes} passes across the cuts"`.

The step on a rank (the rule every device repeats; "cut values" are those crossing a card's or a block's cut):
```text
begin: each block's halo gets its neighbours' u^n (in-card by copy, across cards by swap), which
       is the diffusion's halo and the first guess of the cut inflows; remote ball segment sums
       start at the previous step's final ones (0 at the first step)
loop pass = 1, 2, ..:
    sweep every block whose received values changed (all in pass 1), reading local upwind cells'
        new values, remote ones from what it received, nodes from all segment sums combined
    exchange the cut values and the cut balls' segment sums (in-card copy; swap and all_gather)
    changed = some received value differs in its bits from the one used; all_gather(changed)
    stop when no rank changed; Passes error above MAX_PASSES
finish: all_gather the segment sums of nodes upwind of no tissue (the venous tree) and finish
        them; book the boundary faces, the bricks' amounts and the compensation; commit
```
A pass never writes what a later pass of the same step reads as the step's start (`u^n`, the register).

- [ ] **Step 1: Write the failing tests** in `tests/parts.rs` (`common::reference::Case` bolus options, 20 steps of 0.25 s, double; nextest entries):
  - `the_partitioned_cpu_sweep_equals_the_whole_bit_for_bit`: set 10 beads and trees at 400 um; partitions X with 2, 3, 4, 5 cards; X 2 cards `K = 3`; Y 3 cards `K = 2`; Z 2 and 3 cards: `state()`, `amounts()`, `boundary()` and the continuity equal `Transport::new`'s bit for bit.
  - `the_passes_never_exceed_the_count`: each of those partitions: every step's passes in `1..=PassCount::of(&count_crossings(..)).passes`.
  - `a_part_without_tissue_takes_part_in_every_exchange` (Review Focus 2): `common::box_with_bead_faces([48, 4, 4], 100.0, 0.0, 1.0)` with the tissue fraction 0 in `x < 16`, 3 parts along X: runs, equals the whole bit for bit.
  - `a_field_without_advection_takes_one_pass_and_equals_the_whole`: `advection = false`, X 4 cards: every step 1 pass, bits equal.
  - `a_ball_across_a_cut_feeds_its_node_from_both_sides` (Review Focus 3): set 10 trees at 400 um, X 3 cards: assert some well's box crosses a cut and has a link with `q < 0`; bits equal the whole.
  - In `pass_loop.rs`: `a_pass_loop_that_never_settles_stops_with_an_error` (a fake `PartSweep` whose received values change every pass: `VoxelError::Passes` with `passes == MAX_PASSES`).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement** (`sweep.rs`'s `Step::value` reads its upwind values through one lookup that tells local from received; no second per-cell formula).
- [ ] **Step 4: Run** `-p voxel`; expect PASS; `scripts/check.sh --fast`.
- [ ] **Step 5: Commit** `feat(voxel): the partitioned CPU sweep, equal to the whole bit for bit`; then `scripts/check.sh`, the hu-gpu test run, PR 1 with Task 1's table and baseline, review (superpowers:requesting-code-review), fix, merge when green and reviewed.

### Task 7: The perfusion within 64 bytes per voxel

**Files:**
- Modify: `crates/voxel/src/perfusion/cuda.rs`, `crates/voxel/kernels/{vector,multigrid,wells}.cu`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/perfusion_cuda.rs`

**Interfaces:**
- Produces: `pub const BYTES_PER_VOXEL_MAX: u64 = 64` in `cuda::memory` (replacing `SWEEP_BYTES_PER_VOXEL_MAX`, every use moved; Tasks 8-11 bound by it); `perfusion_buffers`/`perfusion_bytes` describe the new layout. The levers are the builder's, measured against the tolerance: the preconditioned residual and `A p` sharing a vector (8 B), the diagonal recomputed from the faces and the well diagonal (8 B), the multigrid's finest iterate held in the conjugate gradient's vector, vectors that may hold `REAL` in single. The operator's faces stay in double.
- [ ] **Step 1: Write the failing tests:** `the_perfusion_peaks_within_64_bytes_per_voxel_in_single` (set 10 trees at 200 um: `peak_bytes() / voxels <= 64`, and `perfusion_bytes` at or above the peak within 2 %); `gpu_single_perfusion_reaches_the_same_tolerance` and `gpu_double_perfusion_matches_the_cpu` unchanged.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS; the double hash re-pinned only if a lever changes double's bits (say which in the commit); the perfusion time of set 10 beads at 100 um within 5 % of Task 1's baseline.
- [ ] **Step 5: Commit** `perf(voxel): the perfusion within 64 bytes per voxel in single`.

### Task 8: The plan build and the sweep within 64 bytes per voxel

**Files:**
- Modify: `crates/voxel/src/transport/{device_plan.rs,device_plan/view.rs,gpu.rs}`, `crates/voxel/kernels/{plan.cu,sweep.cu,pyramid.cu}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/src/run.rs` (`ensure_fields_fit`), `crates/voxel/tests/{device_plan,sweep_cuda}.rs`

**Interfaces:**
- Produces: `Flows<R>` holds per slot its voxel and per voxel its slot (8 B) in place of the six neighbour slots (24 B); a neighbour's slot is `voxel_slot[voxel ± stride]`, a bead link found from the voxel's bead tag. The well links: the CSR stays only where `flows_bytes + transport_bytes` with it keeps the run within `BYTES_PER_VOXEL_MAX` and 10 % free; else the sweep walks the balls (as the perfusion already does). `plan_build_bytes` peaks within the limit (the sort's keys and the perfusion's arrays freed or narrowed as the builder measures). `flows_buffers`, `transport_buffers`, `plan_build_bytes` match the new layout.
- [ ] **Step 1: Write the failing tests:** `the_plan_build_peaks_within_64_bytes_per_voxel_in_single` and `the_sweep_takes_at_most_64_bytes_per_voxel_in_single` (set 10 trees at 200 um, peak over the build and over 10 steps, estimates at or above within 2 %); `the_device_flows_equal_the_host_plan_bit_for_bit` and `gpu_double_sweep_equals_the_cpu_bit_for_bit` unchanged.
- [ ] **Step 2: Measure the wells' choice** on hu-gpu: `flows_bytes` and `transport_bytes` of set 1000 trees at 100 um with and without the CSR; record in the commit which holds.
- [ ] **Step 3: Run on hu-gpu**; expect FAIL. **Step 4: Implement.** **Step 5: Run on hu-gpu**; expect PASS; the step of set 10 beads at 200 um within 5 % of Task 1's baseline (else profile and fix, or report).
- [ ] **Step 6: Commit** `perf(voxel): the plan and the sweep within 64 bytes per voxel in single`.

### Task 9: Output levels up to the alignment on the device

**Files:**
- Modify: `crates/voxel/src/transport/{pyramid.rs,mod.rs}`, `crates/voxel/kernels/pyramid.cu`, `crates/voxel/src/store/{mod.rs,multiscale.rs}`, `crates/voxel/src/run/output.rs`, `crates/voxel/src/cuda/memory.rs` (`output_buffers`), `crates/voxel/tests/{store,run_cuda}.rs`, `docs/methods/voxel/store.md`

**Interfaces:**
- Produces: the device makes levels `0..=min(ALIGN_LEVELS, last)` of a slab and downloads each as it is made (not all held at once), with level `ALIGN_LEVELS`'s means and weights in double; `multiscale::levels_past(level: &Level, dims: &[[usize; 3]]) -> Vec<Level>` makes the coarser levels on the host with `coarsen`'s bits; `PendingLevels::wait` returns all levels. `output_bytes` within the limit with the sweep.
- [ ] **Step 1: Write the failing tests:** `levels_past_the_alignment_from_level_4_equal_the_host_pyramid` (CPU: random field with NaN and zero weights on dims `[300, 200, 70]`, levels 5.. from level 4's means and weights equal `coarse_levels` bit for bit); `the_device_pyramid_equals_the_host_pyramid_bit_for_bit` and `a_cuda_run_writes_what_its_fields_read` unchanged; `the_output_stays_within_64_bytes_per_voxel_with_the_sweep` (set 10 trees at 200 um).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and on hu-gpu; expect PASS.
- [ ] **Step 5: Commit** `perf(voxel): output levels to the alignment on the device, the coarser on the host`.

### Task 10: Fixed point in single

**Files:**
- Modify: `crates/voxel/kernels/sweep.cu`, `crates/voxel/src/transport/{gpu.rs,mod.rs}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/sweep_cuda.rs`, `docs/methods/voxel/transport.md` ("Precision, balance and determinism")

**Interfaces:**
- Produces: in single the wavefront kernel uses no double precision; `Transport::fixed_balance(&self) -> Option<i128>` (single on a device: the balance residual in fixed-point units, `None` otherwise). Double keeps today's arithmetic. The planned route (the builder may replace it by one meeting the same tests):
```text
scale 2^-e mM um^3 per unit, e fixed per run: the largest e with
    sum_c S_c * c_max * 2^e <= 2^61 and dt * max_f q_f * c_max * 2^e <= 2^61   (c_max: initial and inflow maxima)
a face's amount over the step: a_f = rint(2^e * dt * q_f * v_f) from float operands, rounded once,
    computed alike by both cells (diffusion: rint(2^e dt D_f (w - u)), antisymmetric)
cell: num = A_c + sum_in a_f + sum_dif a_f (i64, exact, no order); u_c' = float(num) / (S_c + dt q_in)
      in float, 0 below 0; A_c' = num - sum_out a_f(u_c') - rint(2^e dt d_c u_c') (continuity, booked)
boundary in/out, continuity and amounts in i64: the balance closes exactly
```
- [ ] **Step 1: Write the failing tests:**
  - `the_single_wavefront_kernel_has_no_double_instruction`: the PTX of `sweep.cu` with `-DREAL=float`, the wavefront kernel's body: no `.f64` operand type.
  - `gpu_single_balance_closes_exactly`: the four bolus cases, 60 s: `fixed_balance() == Some(0)` after every step.
  - `gpu_single_sweep_within_1e_5_of_double` unchanged; `gpu_single_keeps_a_constant_field_and_the_range` (initial and inflow 0.5: every value 0.5 bit for bit; random initial in [0, 1] and inflow 0.3: every value in [0, 1]).
  - `the_front_through_a_tube_arrives_on_the_gpu_in_single_as_in_double` (`tube`, the outlet's crossing of 0.5 within one step of double's).
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS; the step of set 10 beads at 200 um measured against Task 1's baseline (record; the target is Task 17's).
- [ ] **Step 5: Commit** `perf(voxel): fixed point amounts in single, no double on the sweep's path`.

### Task 11: The one-card memory gate

**Files:**
- Create: `crates/voxel/tests/memory_cuda.rs`
- Modify: `docs/usage.md` (device memory per voxel and phase), `.config/nextest.toml`

- [ ] **Step 1: Write** `the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel`, `#[ignore = "heavy: hu-gpu, SLIDESIM_STUDY"]`: the study at `SLIDESIM_STUDY`, single; per phase (perfusion, plan build, sweep of 20 steps, output of one time) `reset_peak_bytes` then `peak_bytes() / voxels <= 64` and `lowest_free_memory() >= total / 10`; prints the table.
- [ ] **Step 2: Run on hu-gpu** on one free card for set 10 trees at 200 um and set 1000 trees at 100 um; expect PASS. A miss: fix in the owning task's code, else report for a ruling.
- [ ] **Step 3: Write** the table into `docs/usage.md`; `scripts/check.sh`.
- [ ] **Step 4: Commit** `test(voxel): the one-card memory gate of 64 bytes per voxel`; PR 2 with the table, the single-vs-double error and the step times against the baseline; review, fix, merge when green and reviewed.

### Task 12: Cards and the CUDA exchange

**Files:**
- Create: `crates/voxel/src/cuda/cards.rs`, `crates/voxel/src/cuda/exchange.rs`, `crates/voxel/tests/cards_cuda.rs`
- Modify: `crates/voxel/Cargo.toml` (`libc`), `crates/voxel/src/cuda/{mod,memory,download}.rs`, `crates/voxel/src/testing.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `Exchange`, `HostExchange`, `on_ranks`, `Partition`.
- Produces:
  - `CudaDevice::open` gives each `CudaDevice` its own stream (`ctx.new_stream()`), so ranks sharing a card share no stream; the safety comment is rewritten for it.
  - `Cards::open(ordinals: &[usize]) -> Result<Cards, VoxelError>` (an ordinal may repeat: ranks on one card, for tests), `Cards::one(device: CudaDevice) -> Cards`, `Cards::len()`, `Cards::run<T: Send>(&self, partition: Arc<Partition>, f: impl Fn(&Card) -> Result<T, VoxelError> + Sync) -> Result<Vec<T>, VoxelError>`: one thread per card pinned to the CPUs of its NUMA node within the process's mask (the mask unchanged and a `log::warn!` where they do not meet), the exchange a `HostExchange`.
  - `Card { device: CudaDevice, rank: usize, partition: Arc<Partition>, exchange: Arc<dyn Exchange>, numa_node: Option<usize> }` with `slab() -> Slab`, `swap_device(&self, sends: &[(usize, u64, usize)], receives: &[(usize, u64, usize)]) -> Result<(), VoxelError>` (rank, device address, bytes: down to pinned buffers on the card's copy stream, `swap`, up again), `all_gather_device`, and `exchange_time(&self) -> f64`.
  - `cuda::cards::numa_node(device: &CudaDevice) -> Option<usize>` (PCI bus id to `/sys/bus/pci/devices/<id>/numa_node`), `node_cpus(list: &str) -> Vec<usize>` (parses `cpulist`).
  - `testing::cards_or_skip(ranks: usize) -> Option<Cards>`: `ranks` ranks on the test's GPU 0.
  - The memory checks sum the needs of the ranks on one physical card.
- [ ] **Step 1: Write the failing tests:** CPU: `a_cpu_list_parses_ranges_and_singles` (`"0-3,8,10-11"`). hu-gpu: `ranks_on_one_card_swap_device_buffers_through_the_host` (3 ranks, a buffer of 1e6 `f64` each, rank patterns, line swaps, downloads equal the neighbours' patterns); `the_cards_know_their_numa_node` (`numa_node` is `Some` on hu-gpu); `a_card_that_is_not_there_is_named` (`Cards::open(&[0, 99])` is `VoxelError::Cuda` containing `99`).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and on hu-gpu; expect PASS; every existing CUDA test still passes on the per-device stream.
- [ ] **Step 5: Commit** `feat(voxel): cards, their threads and the exchange through pinned host memory`.

### Task 13: The perfusion on several cards

**Files:**
- Modify: `crates/voxel/src/perfusion/{cuda.rs,mod.rs}`, `crates/voxel/kernels/{vector,multigrid,wells}.cu`, `crates/voxel/src/cuda/wells.rs`, `crates/voxel/tests/perfusion_cuda.rs`, `docs/methods/voxel/solver.md` ("On several cards")

**Interfaces:**
- Consumes: `Card`, brick sums, ball segments, `Slab`.
- Produces: `perfusion::solve_on_card(problem: &PerfusionProblem, card: &Card, precision: Precision, rtol: f64) -> Result<(PerfusionSolution, DevicePerfusion), VoxelError>` replacing `solve_on_device` (every caller moves); its `tissue_pa` holds the card's slab, every other field the same bits on every card. `Slab::place(&self, global: &mut [f64], slab: &[f64])`. `perfusion::solve` with `Device::Cuda(dev)` runs `Cards::one(dev)`. On a card:
```text
upload: the slab and one halo layer of voxels (faces, fractions, beads), the wells whose box meets it
matvec: halo of x by swap, then the slab; ball sums from all cards' segment sums (all_gather)
dots: brick partials by all_gather, tree_combine on every rank
tree solve, node vectors, imbalance: on every rank's host, the same bits
V-cycle: levels 0..=3 on the slab, red-black colour from global coordinates, the halo swapped after
         each half sweep; level 4's right-hand side gathered by all_gather, levels 4.. on every
         card alike (as one card runs them), level 4's correction taken back on the slab; the
         builder may gather at a finer level where measured faster, never at a coarser one
```
- [ ] **Step 1: Write the failing tests** (ranks on one GPU, `cards_or_skip`):
  - `the_perfusion_on_2_to_5_ranks_gives_the_one_card_hash`: set 10 trees and beads at 400 um, double and single; X 2 to 5 cards, Z 2 and 3 cards: the assembled pressures' hash, the iterations and the imbalance's bits equal one card's.
  - `a_well_across_a_cut_sums_as_on_one_card`: the X 3-card case asserts a well's box crosses a cut.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu**; expect PASS.
- [ ] **Step 5: Commit** `feat(voxel): the perfusion on several cards with the one-card bits`.

### Task 14: The plan and the sweep on several cards

**Files:**
- Modify: `crates/voxel/src/transport/{device_plan.rs,gpu.rs,mod.rs,pass_loop.rs}`, `crates/voxel/kernels/{plan.cu,sweep.cu}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{device_plan,sweep_cuda}.rs`, `crates/voxel/tests/common/sweep.rs`, `.config/nextest.toml`

**Interfaces:**
- Consumes: `Card`, `solve_on_card`'s `DevicePerfusion`, `PartSweep`, `step_on_rank`, `SweepOrder::of_part` (the reference of the per-part depths).
- Produces: `DeviceFlows::build(problem: &PerfusionProblem, perfusion: DevicePerfusion, card: &Card) -> Result<DeviceFlows, VoxelError>`: per block of the card its order (upwind cells of the same block only, as `SweepOrder::of_part`), the cut faces as inflows read from receive buffers, every node, the cut balls' segments; `Transport::on_device` unchanged in signature, its step `step_on_rank` over the card's blocks with launch `d` running wavefront `d` of every block; `DeviceFlows::depth()` is the largest block depth. `common::sweep::on_cuda` builds through `Cards::one`.
- [ ] **Step 1: Write the failing tests** (ranks on one GPU):
  - `the_depths_of_each_block_equal_the_cpu_parts`: set 10 trees and beads at 400 um, X 3 cards `K = 2`: each cell's depth equals `SweepOrder::of_part`'s.
  - `a_sweep_on_2_to_5_ranks_equals_one_card_bit_for_bit`: set 10 trees and beads at 400 um in double and single, at 200 um in single, the bolus, 40 steps: `state()`, `amounts()`, `boundary()` and the continuity (or `fixed_balance`) equal one card's; in double the passes per step equal `Transport::on_parts`'s.
  - `k_blocks_on_one_card_equal_one_block`: `K` 2, 4, 8 on one rank, both precisions.
  - `a_double_sweep_on_ranks_equals_the_cpu_bit_for_bit`: X 3 cards vs `Transport::new`.
  - `an_empty_slab_on_a_card_takes_part_in_every_exchange` (Review Focus 2) and `a_ball_across_a_cut_feeds_its_node_on_every_card` (Review Focus 3), the device side of Task 6's.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement** (whether a repeated pass restarts at the first wavefront reading a changed value: measured, the builder's). **Step 4: Run on hu-gpu**; expect PASS; one card with `K = 1` within 5 % of Task 10's step time.
- [ ] **Step 5: Commit** `feat(voxel): the sweep on several cards and blocks, repeated until the cuts settle`.

### Task 15: Contracts, CLI and the summary

**Files:**
- Modify: `crates/contracts/src/{voxel.rs,voxel_summary.rs,lib.rs}`, `crates/contracts/tests/contracts.rs`, `schemas/*.schema.json` (regenerated; `voxel-summary-1` replaced), `crates/slidesim/src/main.rs`, `crates/slidesim/tests/cli.rs`, `docs/contracts.md`, `docs/usage.md`

**Interfaces:**
- Produces:
  - `VoxelOptions.partition: VoxelPartition { axis: PartitionAxis, blocks: u32 }` (`#[serde(default)]`), `PartitionAxis { X, Y, Z }` whose `Default` is Task 1's measured axis (`partition::DEFAULT_AXIS` moves here; the voxel crate reads `PartitionAxis::default()` and maps it to `Axis`), `blocks` defaulting to `DEFAULT_BLOCKS = 1` (Task 17 sets the measured value), `BLOCKS_LIMIT = 64`; refused outside `1..=64` naming `voxel.partition.blocks`.
  - `VOXEL_SUMMARY_VERSION = "voxel-summary/2"`; `DeviceSummary { requested, used, precision, cards: Vec<CardSummary> }`, `CardSummary { ordinal: u32, name: String, numa_node: Option<u32>, voxels: u64, active_cells: u64, peak_bytes: u64, least_free_bytes: u64, phases: VoxelPhases, exchange_s: f64 }`; `VoxelSummary.partition: PartitionSummary { axis: PartitionAxis, cuts: Vec<u64>, blocks: u32 }`; `VoxelTransportSummary.passes: PassesSummary { min: u32, mean: f64, max: u32 }`. A CPU run reports no cards and passes 1.
  - CLI: `--gpus <LIST>` (comma-separated ordinals, default `0`), passed as `voxel::run::run(study, out, device, gpus: &[usize], threads)`; refused before the study is read: without `--device cuda`, a repeated ordinal, an empty list.
- [ ] **Step 1: Write the failing tests:** contracts `the_partition_keys_default_to_the_measured_axis_and_one_block`, `blocks_outside_1_to_64_are_refused_naming_the_key`, `an_unknown_partition_axis_is_refused`, `a_voxel_summary_2_round_trips_with_cards_and_passes`; CLI (`source deps/install/native-check/env.sh`) `gpus_take_a_list_of_ordinals`, `gpus_without_device_cuda_are_refused_naming_both` and `a_repeated_gpu_is_refused_naming_it` (Review Focus 4).
- [ ] **Step 2: Run** `cargo nextest run -p contracts -p slidesim`; expect FAIL. **Step 3: Implement**, regenerate the schemas (`cargo run -p contracts --example write-schemas`), update `docs/contracts.md` (the `voxel.partition` rows, `voxel-summary/2`) and `docs/usage.md` (`--gpus`). The run fills the new fields with one card until Task 16.
- [ ] **Step 4: Run**; expect PASS. **Step 5: Commit** `feat(contracts)!: the partition keys, --gpus and voxel-summary/2 with cards and passes`.

### Task 16: The run on several cards

**Files:**
- Create: `crates/voxel/src/run/cards.rs`, `crates/voxel/tests/run_cards_cuda.rs`
- Modify: `crates/voxel/src/run.rs`, `crates/voxel/src/run/{transport.rs,output.rs}`, `crates/voxel/src/host.rs`, `crates/voxel/src/cuda/memory.rs` (`ensure_fields_fit` per card), `crates/voxel/tests/run_cuda.rs`, `docs/usage.md` (host memory), `docs/methods/voxel/store.md` ("Writing from several cards"), `.config/nextest.toml`

**Interfaces:**
- Consumes: Tasks 12-15.
- Produces: `run::run(study_path, out, device, gpus: &[usize], threads)`; the run assembles the problem and the `Partition` (the study's axis and blocks, `layer_weights`) on the host, checks every card's need against its free memory (the sum of the ranks on a physical card, the 10 % margin) before the perfusion, then `Cards::run` with one closure per card (`run/cards.rs`): perfusion, flows, each field's steps, levels to the writer. The main thread owns the writer: per output it places each card's levels `0..=ALIGN_LEVELS` at the slab's offset, makes the coarser ones with `levels_past` from the assembled level 4 and submits as today; the property `pressure` from `Slab::place`. A CPU run ignores the partition (the reference is unpartitioned). `HostPhases` count the assembled levels.
- [ ] **Step 1: Write the failing tests:**
  - CPU (`run.rs` tests): `a_cpu_run_ignores_the_partition_keys` (set 10 beads at 1000 um with `partition` X 3 cards: the store equals the run without them).
  - hu-gpu (ranks on one GPU, `gpus: &[0, 0, 0]`): `a_run_on_3_ranks_writes_the_store_of_one_card` (set 10 trees at 400 um, single and double: every file of `result.zarr` byte-equal, the summary's totals and amounts equal); `the_summary_reports_each_card_and_the_passes` (3 cards, voxels sum to the grid's, passes `min >= 1`, `exchange_s > 0`); `a_card_that_would_fall_under_a_tenth_free_is_refused_before_the_perfusion` (Review Focus 5: memory taken as `a_transport_beyond_the_free_memory_is_refused_before_the_perfusion` does; `VoxelError::Memory` naming the card's rank and slab; no output).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally and on hu-gpu; expect PASS; `scripts/check.sh`.
- [ ] **Step 5: Commit** `feat(voxel): the run on several cards`; PR 3 with the hu-gpu test output; review, fix, merge when green and reviewed.

### Task 17: One card: blocks and the carried targets

**Files:**
- Modify: `crates/contracts/src/voxel.rs` (`DEFAULT_BLOCKS`), `schemas/*.schema.json` (regenerated), `docs/methods/voxel/transport.md` (the one-card figures), `docs/usage.md`

- [ ] **Step 1: Measure** on one free card (release CLI, single, 300 s): set 10 beads at 100 um, set 10 trees at 200 um, set 1000 trees at 100 um, each with `K` 1, 2, 4, 8, 16: phases, passes, steps; the sweep's bandwidth as bytes moved per step over the step's time against 1008 GB/s, with an nsys timeline of 20 steps at the best `K`.
- [ ] **Step 2: Set** `DEFAULT_BLOCKS` to the `K` with the shortest steps on set 10 beads at 100 um that is not slower than `K = 1` on the others; regenerate the schemas.
- [ ] **Step 3: Check the carried targets:** beads at 100 um plan and steps `<= 40 s`, run `<= 78 s`; trees at 200 um `< 20 s`; bandwidth `>= 50 %`; each not slower than Task 1's baseline. A miss: profile, fix if the cause is local, else record the measured cause in the docs and the PR (the design calls these targets, not gates).
- [ ] **Step 4: Commit** `perf(voxel): the measured default of blocks per card and the one-card figures`.

### Task 18: The five-card gates

**Files:**
- Modify: `crates/voxel/tests/run_cards_cuda.rs`, `docs/methods/voxel/{transport,perfusion,solver,store}.md`, `docs/usage.md`

- [ ] **Step 1: Write** `physical_cards_equal_one_card`, `#[ignore = "hu-gpu: all five cards idle, SLIDESIM_GPUS"]`: for the GPU list in `SLIDESIM_GPUS`, runs on its first 1 to 5 cards give byte-equal stores and equal totals: single on set 10 beads and trees at 200 and 100 um and set 1000 trees at 100 um (study at `SLIDESIM_STUDY`); double on set 10 beads and trees at 400 and 200 um; one card in double equals the CPU's store.
- [ ] **Step 2: Run** it when `nvidia-smi` shows all five idle, `taskset` with 16 CPUs per NUMA node; expect PASS.
- [ ] **Step 3: The gates:** set 1000 trees at 50 um on five cards (release CLI, single, 300 s in 1200 steps): total `<= 600 s`, every card's `least_free_bytes >= total / 10`, every card's peak `<= 64` bytes per voxel of its slab (from `summary.json`); the same memory check on set 1000 trees at 100 um. Strong scaling: set 1000 trees at 100 um on 1 to 5 cards (table of phases, passes, exchange time). A miss: profile, fix if local, else report the numbers with their measured cause for a ruling.
- [ ] **Step 4: Write** the figures into the methods pages and `docs/usage.md` (every page's "On several cards" or "Across several cards" section names the partition, the passes, the exchange and the measured table; anchors others link to still resolve, `rg -n "voxel/(transport|perfusion|solver|store).md#" docs`); `scripts/check.sh`.
- [ ] **Step 5: Commit** `docs(voxel): the five-card figures of set 1000 at 50 um`; PR 4 with the gate table, the scaling table and the hu-gpu test output; review, fix, merge when green and reviewed.
