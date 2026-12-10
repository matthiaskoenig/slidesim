# Scaling the voxel transport to very large trees Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The voxel transport of very large trees runs as fast as the hardware allows: well links walked from the balls at the stored table's speed with no 32-bit limit (set 10000 at 100 um on one A100 80 GB), the trees taken off the wavefront chain (or the nodes ordered better), the mid-size fronts at full speed, then the multi-GPU plan's several cards and, last, several Slurm nodes, every result equal to one card's bit for bit.

**Architecture:** The device holds no table of well links: the sweep and the perfusion walk the balls (or, if the walk misses its gate, read one compact table that scales), and every index that grows with the links or the balls' rows is 64-bit or relative to a ball. A step sweeps the A and P trees, the tissue and the V tree as separate parts, each in its own pressure order, repeating the passes of the multi-GPU design until the values crossing back (ball voxels draining into an A or P node) settle bitwise. On several cards every card holds and sweeps all trees identically as parts of each pass, exchanging the balls' in-flow sums per pass; across machines the same `Exchange` runs over TCP between processes started by `srun`.

**Tech Stack:** Rust 1.100 (edition 2024), `cudarc` 0.19, CUDA C kernels through NVRTC (`--fmad=false`), rayon, `libc`, `std::net` (TCP, no new crate), zarrs, serde/schemars contracts, Slurm (`scripts/slurm`), Nsight Systems and Nsight Compute.

**Spec:** `docs/superpowers/specs/2026-12-10-voxel-scale-design.md`, which extends `docs/superpowers/specs/2026-12-06-voxel-multi-gpu-design.md`. Read both, the multi-GPU plan `docs/superpowers/plans/2026-12-06-voxel-multi-gpu.md` (Tasks 1-11 merged in #47-#71; its Tasks 12-18 are this plan's Tasks 10-16, adapted), its ledger `/datam2/worktrees/slidesim-scale-up-a/.superpowers/sdd/2026-12-06-voxel-multi-gpu/progress.md` (rulings A10b, A10c, A10e, A10f, A10g, A11b, A11f), and `docs/methods/voxel/transport.md` ("On the GPU", "The wavefront chain", "Across several cards") before any task.

## PR boundaries and checkpoints

- **PR 1 (Tasks 1-4): one way to the links, 64-bit.** The walk at the table's speed (**checkpoint**, Task 1), the compact table only if the walk misses (Task 2, **checkpoint**), the stored table removed from the transport and the perfusion with every consumer, 64-bit link and row indices, and the acceptance run: set 10000 at 100 um, bile study, 1800 s on one A100 80 GB of hu-hpc.
- **PR 2 (Tasks 5-7): the trees off the chain.** The measurement of the chain without the trees on sets 10, 1000 and 10000 (**checkpoint**, Task 5, decides branch S or R of Tasks 6 and 7 and sets the goal's gate), then the split (S) or better ordered nodes (R) on the CPU reference and on one card.
- **PR 3 (Tasks 8-9): the mid-size fronts.** The profiling session's output read and the bound named (**checkpoint**, Task 8, sets the gate), the levers it points to, and the end-to-end target of set 1000 at 100 um.
- **PR 4 (Tasks 10-14): several cards.** The multi-GPU plan's Tasks 12-16 with walked links and the trees as parts of each pass.
- **PR 5 (Tasks 15-16): the multi-GPU gates.** The multi-GPU plan's Tasks 17-18.
- **PR 6 (Tasks 17-19): several machines.** The TCP exchange, the run across Slurm nodes, the several-machine gates.
- **PR 7 (Task 20, conditional): implicit diffusion on several cards**, once the lobule track's implicit diffusion is on main.

A checkpoint task ends with its numbers in the docs and the ledger, and the decision it states taken before the next task starts. Each PR is green in CI (CPU) on its own, carries in its description the output of `SLIDESIM_REQUIRE_CUDA=1 cargo nextest run -p voxel -p contracts` on one free hu-gpu card (plain and with `SLIDESIM_POISON_FREED=1`), branches from main after the previous PR merges (or stacks on it in review), and merges when green and reviewed.

## Global Constraints

- Docs, comments, commits and PRs in plain English; never the em dash character; never any agent attribution (no Co-Authored-By, no "Generated with" lines) in commits, PRs, code or docs. Conventional commits.
- No backwards compatibility: contracts move, every consumer moves, no aliases, no second path kept beside the new one (anti-goal: "A second, stored-links path kept beside the walked one"). Schemas only via `cargo run -p contracts --example write-schemas`. Never edit CHANGELOG.md or generated files by hand.
- Kernels: plain CUDA C in `crates/voxel/kernels/*.cu`, through NVRTC with `--fmad=false` (`FIXED_OPTIONS`), driven by `cudarc`; no cuBLAS, CUB, Thrust, NCCL or MPI in `crates/voxel`. No float atomics. Determinism: two runs give the same bits; 1 to N cards, any `K`, the trees apart or in the chain, and one or several machines give the one-card, one-chain bits, in single and in double. Double runs equal the CPU reference bit for bit. Every sum spread over cards or parts is a brick sum, a ball segment sum or an exact integer (fixed point) sum.
- The results stay the one-card, one-chain results bit for bit (in single and double), except where implicit diffusion changes them by its measured splitting error (Task 20). Faster runs never lose the closed balance (`fixed_balance() == Some(0)`), positivity or determinism.
- Values from the designs, verbatim: walked step `<= 112 ms` and walked chain `<= 221 ms` on set 1000 trees at 100 um (single, one RTX 4090); fallback a compact table; neither within `1.25 x 112 = 140 ms` stops the work for the user's ruling; set 1000 at 100 um, 300 s, end to end `<= 120 s` on one RTX 4090 (today 183 s); set 10000 at 100 um, bile study, 1800 s on one A100 80 GB; set 1000 trees at 50 um, 300 s in 1200 steps, five RTX 4090 in `<= 10 min` end to end, every card at least 10 % free; at most 64 bytes per voxel per card in single for blood-only runs (bile runs: a measured budget of their own, as many cards as they need, ruling A11f and the design's budget call); set 10000 at 100 um on 4 A100 nodes (8 cards) at least 3 times faster than on one node (2 cards), equal bit for bit, the exchange time per pass measured and stated.
- Indices: every index that grows with the links, the balls' rows, their segments or the balls' tasks is 64-bit or relative to a ball; global voxel positions 64-bit; positions inside a card's slab 32-bit (`Slab::local`).
- Measurement: GPU timings on the same harness in the same session, alternating at least 3 rounds of main and the branch (hu-gpu moved to NVRTC 13 on 2026-12-09; numbers across that date do not compare). A step is the median of `SLIDESIM_TIMINGS_STEPS=20` steps of `gpu_sweep_timings_on_set_10` (`crates/voxel/tests/sweep_cuda.rs`, `SLIDESIM_TIMINGS_CASES=<study>:100`); a chain is the sum of the wavefront kernels of one step in an `nsys` trace with the graph's kernels traced one by one. Every gate is measured on hu-gpu or hu-hpc and recorded in the docs with the commit.
- Local tests: `env -u CARGO_TARGET_DIR cargo nextest run -p voxel -p contracts` (the `slidesim` CLI tests need `source deps/install/native-check/env.sh` first); `scripts/check.sh --fast` per task; full `scripts/check.sh` only before a PR. A test on more than one thread gets an entry in `.config/nextest.toml` (default and ci lists). Long descriptive snake_case test names; doc comments on every public item.
- hu-gpu (`ssh hu-gpu`, shared): `source ~/.cargo/env`; one directory per agent, `mktemp -d ~/slidesim-work/agent.XXXXXXXX`, removed alone at the end (never a glob in `~/slidesim-work`, ruling A8e); `nice -n 10 taskset -c 0-31`; one card that `nvidia-smi` shows free (`CUDA_VISIBLE_DEVICES`); all five cards only when all five are idle, `taskset` with 16 CPUs of each NUMA node. GPUs 0-2 on NUMA node 0, 3-4 on node 1; no peer-to-peer. compute-sanitizer: `/usr/local/cuda-13.0/bin/compute-sanitizer` (`docs/development.md`). Nsight Compute needs `sudo` there: only the user runs it.
- hu-hpc (`ssh hu-hpc`, Slurm, `docs/slurm.md`, `scripts/slurm/`): work in `/lustre/biologie/<user>`, never `/home` (90 % full); never heavy work on the login node (builds through `build.sbatch` or a job); `--mem` at most 8 GB per CPU; `gpu_a100`: 11 nodes, A100 80 GB, most with 2 cards; `gpu_l40`: 18 nodes, L40S 48 GB; `gpu_h100`: 1 node; 100 GbE, no InfiniBand.
- Workstation: at most 10 CPUs for builds and tests, wait for load below 16 and 12 GB free, temp files in `mktemp -d /datam2/tmp/agent.XXXXXXXX`; heavy runs on hu-gpu or hu-hpc.

## Review Focus

1. **A voxel under more balls than the walk keeps** (set 10000 has about 37 links per tissue cell, `WALKED_OUT = 4`, `WALK_BATCH = 4`): it walks again and books every link once; the bits equal the CPU's in double and the balance closes in single (Task 1).
2. **A venous ball with voxels below its node's pressure** (a V node that feeds tissue): the V tree is not finished once after the last pass but joins the passes; the bits equal the one-chain sweep's (Task 6 S, Task 7 S).
3. **A plan with an empty tree part** (the beads mode with no wells, a study without a portal tree): the trees-apart step runs one pass and equals the one-chain bits (Task 6 S, Task 7 S).
4. **A bile run on fewer cards than its measured budget needs:** refused before the perfusion, naming the cards it would need and the bytes per voxel (Task 14).
5. **A machine lost mid-run** (one process killed): the others end within 30 s with `VoxelError::Exchange` naming the rank, no `summary.json` is written (Tasks 17, 18).

---

### Task 1: The walk at the table's speed (checkpoint)

**Files:**
- Modify: `crates/voxel/kernels/sweep.cu` (`Walk`, `walk_covering`, `tissue_fixed<_, true>`, `walked_row`, `WALK_BATCH`, `WALKED_OUT`), `crates/voxel/kernels/wells.cuh` (`ball_inside`, `bin_of`, the bins), `crates/voxel/src/transport/device_plan.rs` (`WalkedLinks`, `WalkArg`), `crates/voxel/src/cuda/wells.rs` (`DeviceWells`, `WellsArg`), `crates/voxel/src/wells.rs` (bins), `crates/voxel/src/cuda/memory.rs` (`walked_buffers`, `WALK_BYTES`), `crates/voxel/tests/{sweep_cuda,device_plan}.rs`, `docs/methods/voxel/transport.md` ("The wavefront chain")

**Interfaces:**
- Consumes: the walked layout (`FlowLinks::Walked`, `WalkedLinks`, `wavefront_walked`), `testing::rewalk_every_out_link`, `gpu_sweep_timings_on_set_10` with `SLIDESIM_TIMINGS_LINKS=walked|stored`.
- Produces: the walked layout at its measured speed, with the same bits as today (`SWEEP_TREES_400_FLOAT_BITS` and every double pin unchanged); `WalkArg` may change its fields (its size stays asserted equal to `WALK_BYTES`); `walked_buffers` describes the new layout and the 64 B rule still holds for it (`the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel`). The levers, each measured alone against the one before and kept only where faster at equal bits ("How the walk reaches the table's speed" is the builder's, by the design):
  1. per-ball constants in one aligned record per ball (`WalkBallArg`, at most 48 bytes: box origin and size, the node's slot, `G / W` in float, the node's pressure as its float pair), one load per candidate in place of the five scattered loads of `walk_covering` today (`Ball`, `gw`, `well_p`, `node_slots`, the bin entry);
  2. bins cut to the balls (candidates per tissue cell close to its links: measure both on set 1000 first);
  3. a ball's inside count from its row's runs (`BallRow` `first/inner/outer/end`) without the samples' load inside the full run;
  4. the walk of a front's cells ahead of the chain (the pre-walk window of ruling A10e, +1 to 2 bytes per voxel), only if 1-3 leave the gate unmet and the bytes keep the 64 B rule;
  5. what the profile's walked windows (Task 8's input) name, where it is in before this task ends.

- [ ] **Step 1: Read the profile if it is in.** `ssh hu-gpu 'cat ~/slidesim-work/agent.CIayqLvK/out/profile.log'`: if it ends in `done:`, the key metrics of `walked-natural` and `walked-d<k>` (key.py lines) say where the walked per-cell term goes; note them in the ledger. Else go on from nsys.
- [ ] **Step 2: Measure the baseline** on one free hu-gpu card, alternating 3 rounds of main and the branch: set 1000 trees at 100 um (the study of the profile, `~/slidesim-work/agent.CIayqLvK/studies/trees1000_100.study.json`, or `~/slidesim-work/runs/t15/trees1000_100_300.study.json`), single: the step stored and walked, the chain stored and walked (nsys), the candidates and the links per tissue cell (a counter build of `walk_covering`, not committed). Expected near the design's: stored step 112 ms, walked 330 ms.
- [ ] **Step 3: Write the failing test** in `crates/voxel/tests/sweep_cuda.rs` (Review Focus 1): `a_voxel_under_many_balls_walks_as_the_cpu_bit_for_bit`: a problem from `common` with 40 terminals within one ball radius of one voxel (every one of its links in one bin, more than `WALK_BATCH` and `WALKED_OUT`), the bolus, 20 steps: in double `state()`, `amounts()`, `boundary()` equal `Transport::new`'s bit for bit; in single walked equals stored bit for bit and `fixed_balance() == Some(0)` after every step. It fails only if the levers break it, so write it first and keep it green.
- [ ] **Step 4: Apply each lever** (above), each with `walked_well_links_step_as_the_stored_bit_for_bit`, `a_cell_that_walks_its_balls_again_books_as_the_stored_links`, `walked_nodes_take_their_amounts_from_the_cells`, `gpu_double_sweep_equals_the_cpu_bit_for_bit` and Step 3's test passing on hu-gpu, and the step and chain measured as in Step 2; one commit per kept lever (`perf(voxel): <lever>, set 1000 walked step <a> -> <b> ms`).
- [ ] **Step 5: The gate** (same harness, 3 alternating rounds against main stored): walked step `<= 112 ms` and walked chain `<= 221 ms` on set 1000 at 100 um. Where main's stored step measures more than 2 % above 112 ms in the same session, the gate is that session's stored step (ruling R1).
- [ ] **Step 6: Decide (checkpoint).** Met: Task 2 is skipped, Task 3 removes the stored table. Missed: Task 2 builds the compact table. Record the levers' table (lever, step, chain, bytes per voxel) in `transport.md` ("The wavefront chain", a paragraph "The walk at the table's speed") and the decision in the ledger.
- [ ] **Step 7: Commit** the docs `docs(voxel): the walked links measured against the table`.

### Task 2 (conditional on Task 1 missing its gate): The compact table (checkpoint)

**Files:**
- Modify: `crates/voxel/src/cuda/wells.rs` (`CompactLinks` replaces `WellCsr`), `crates/voxel/kernels/{wells.cu,wells.cuh,sweep.cu,plan.cu}`, `crates/voxel/src/perfusion/cuda.rs`, `crates/voxel/src/transport/device_plan.rs`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{sweep_cuda,perfusion_cuda,device_plan}.rs`

**Interfaces:**
- Produces: `pub(crate) struct CompactLinks { start: Buffer<u64>, well: Buffer<u32> }`: per voxel (`start`, voxels + 1 entries) its links as the wells whose balls hold a sample of it, in the order of the wells (`Wells::for_each_covering`); the flow and conductance recomputed from the pressures and the ball at each use (`link_flow_single`, `link_of_row_at`), the inside count from the ball's row. `compact_links(problem: &PerfusionProblem, device: &CudaDevice, wells: &DeviceWells, lumen: &Buffer<u8>) -> Result<CompactLinks, VoxelError>` built once per run, read by the perfusion's operator and, through each slot's voxel, by the sweep (ruling R3). 4 bytes per link and 8 per voxel; no 32-bit count of links anywhere.
- [ ] **Step 1: Write the failing tests:** `compact_links_list_each_voxels_wells_in_order` (set 10 trees at 400 um: per voxel the wells equal `Wells::for_each_covering`'s); `a_compact_table_start_passes_32_bits` (host: the starts' type is `u64` and `compact_link_bytes(voxels: 2e8, links: 6.7e9)` equals `6.7e9 * 4 + (2e8 + 1) * 8`); the sweep and perfusion bit pins unchanged.
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: The gate** as Task 1 Step 5. Met: the table is the one way (Task 3 removes the walk of the sweep and the stored table). Missed but step `<= 140 ms` (1.25 x 112): keep the faster of walk and compact table, record. Both above 140 ms: **stop** and report the measurements to the user for a ruling.
- [ ] **Step 6: Commit** `perf(voxel): the compact table of well links, 64-bit starts`.

### Task 3: One way to the links

**Files:**
- Modify: `crates/voxel/src/cuda/wells.rs` (`WellLinks` and `WellCsr` removed), `crates/voxel/src/perfusion/{cuda.rs,mod.rs}` (`voxel_links`, `stores_links`, `fitting_wells`, `indexed`, `LINKS_HEADROOM` removed; `solve_timed` without `links`), `crates/voxel/kernels/{wells.cu,vector.cu,multigrid.cu}` (the CSR operator paths), `crates/voxel/src/transport/{device_plan.rs,device_plan/view.rs,gpu.rs,mod.rs}` (`FlowLinks`, `StoredLinks`, `OutLinks`, `DeviceFlows::stores_well_links`, `FlowsIn::well_links`, `Transport::well_links` removed), `crates/voxel/kernels/{sweep.cu,plan.cu}` (`link_start/link_index/link_flow/segment_start` of `Arrays`, `book_links_out`, the stored branches of `ball_task`, `ball_task_fixed`, `tissue_fixed`; `link_fill`, `row_fill`), `crates/voxel/src/cuda/memory.rs` (`can_store_well_links`, `stores_well_links`, `keeps_links`, `FlowCounts::{stored_links, well_links, out_links, out_cells}`, `LINKS_HEADROOM` removed), `crates/voxel/src/run/{transport.rs,steps.rs}`, `crates/voxel/src/run.rs`, `crates/voxel/src/testing.rs`, `crates/contracts/src/{voxel_summary.rs,lib.rs}`, `crates/contracts/tests/contracts.rs`, `crates/contracts/examples/write-schemas.rs`, `schemas/voxel-summary-*.schema.json`, `crates/slidesim/src/main.rs` (the "(well links ...)" note), `crates/slidesim/tests/cli.rs`, `crates/voxel/tests/{device_plan,sweep_cuda,perfusion_cuda,run_cuda,memory_cuda,cells_run,sweep}.rs`, `docs/{contracts.md,usage.md}`, `docs/methods/voxel/{transport,perfusion,observation,index}.md`

**Interfaces:**
- Consumes: Task 1's walk (or Task 2's table).
- Produces: `DeviceFlows::build(problem: &PerfusionProblem, perfusion: DevicePerfusion, device: &CudaDevice) -> Result<DeviceFlows, VoxelError>` (no `links`); `perfusion::cuda::solve_timed(problem, device, precision, tolerances)` (no `links`); one layout in `flows_buffers`/`perfusion_buffers`. `contracts::VoxelWellLinks` and `VoxelTransportSummary::well_links` removed; `VOXEL_SUMMARY_VERSION = "voxel-summary/2"` (v0.1.1 shipped `/1`), schema `voxel-summary-2.schema.json` in place of `-1`. The CPU reference keeps its host plan's links (`PlanWells`): the one way concerns the device (ruling R2). Double keeps its ball tasks over walked rows (`walked_row`), the shape of every ball sum.
- [ ] **Step 1: Write the failing tests:** contracts `a_voxel_summary_2_has_no_well_links` (a `/2` summary round-trips; a document with `well_links` is refused by `deny_unknown_fields`; the version string is `"voxel-summary/2"`); the CLI's "(well links ...)" note goes with the enum (a compile error until moved); `rg -n "WellLinks|WellCsr|StoredLinks|stores_well_links|stored_links|VoxelWellLinks" crates docs schemas` is empty (a check in the commit message, not a test).
- [ ] **Step 2: Run** `cargo nextest run -p contracts`; expect FAIL.
- [ ] **Step 3: Remove** the stored layout everywhere; move the tests that compared stored with walked (`walked_well_links_step_as_the_stored_bit_for_bit`, `each_stored_link_into_a_node_is_held_once_by_the_cell_it_flows_from`, `links_are_stored_where_they_fit_and_walked_where_not`, `a_run_short_of_room_for_the_stored_links_walks_them`, `the_stored_links_in_single_keep_the_bits_and_peak_at_their_estimate`, `the_links_are_stored_only_with_a_tenth_of_the_card_free_after`) onto the pins they implied: walked single bits equal `SWEEP_TREES_400_FLOAT_BITS`, walked double equals the CPU, the perfusion's hashes unchanged; delete what only compared the two layouts. Regenerate the schemas.
- [ ] **Step 4: Run** locally and on hu-gpu (plain and poisoned); expect PASS; the perfusion of set 1000 at 100 um in single timed against main (stored there): record the difference in the commit.
- [ ] **Step 5: Update** `docs/usage.md` (the memory table of one layout, the run log line), `docs/contracts.md` (`voxel-summary/2`), `transport.md` and `perfusion.md` (one way to the links); `scripts/check.sh --fast`.
- [ ] **Step 6: Commit** `feat(voxel)!: one way to the well links, walked from the balls; voxel-summary/2`.

### Task 4: 64-bit link and row indices, and set 10000 on one A100

**Files:**
- Modify: `crates/voxel/src/transport/device_plan.rs` (`check` around 950-990: the `well links` and `segments of the wells' boxes' rows` refusals removed; `WellRowsArg`, `BallTaskArg`), `crates/voxel/kernels/{sweep.cu,wells.cuh,plan.cu}` (`WellRows`, `BallTask`, `Wells::bin_offsets`), `crates/voxel/src/wells.rs` (`Bins::offsets: Vec<u64>`, the `u32::MAX` refusal of binned wells removed), `crates/voxel/src/cuda/wells.rs` (`wells_buffers`), `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{device_plan,wells}.rs`, `docs/usage.md`, `docs/slurm.md` ("The hepatobiliary runs"), `scripts/slurm/bile.list`, `docs/methods/voxel/gadoxetate.md` ("The hepatobiliary runs")

**Interfaces:**
- Consumes: Task 3.
- Produces: `fn check_sizes(sizes: &PlanSizes, wells: &WellSizes) -> Result<(), VoxelError>` split out of `check` (pure, testable on sizes alone); `WellRowsArg { first: u64, count: u32, segments: u32 }` (16 bytes kept); `BallTaskArg` with `first: u64` and `count: u32` (its size asserted in Rust and C); bin offsets `u64`. Indices that stay 32-bit and why, listed in `check_sizes`'s doc comment: per-slab cells, voxels and boundary faces (`NONE`), nodes (`BALL`), a ball's own samples and rows (relative to the ball, `BallRow`).
- [ ] **Step 1: Audit** `rg -n "u32" crates/voxel/kernels/{sweep.cu,wells.cuh,plan.cu,wells.cu} crates/voxel/src/{wells.rs,cuda/wells.rs,transport/device_plan.rs}` for indices that grow with links, rows, segments, bins or tasks; list each move in the commit message.
- [ ] **Step 2: Write the failing tests:** `a_plan_of_set_10000_sizes_passes_the_checks` (`check_sizes` with `well_links = 6_700_000_000`, `segments = 5_000_000_000`, `binned = 5_000_000_000`, cells `1.8e8`: `Ok`); `a_slab_past_32_bits_is_still_refused_naming_the_card` (cells `u32::MAX as u64 + 1`: `VoxelError::Capacity` naming `card 0`); `the_row_and_task_records_are_64_bit_where_they_grow` (`offset_of!(WellRowsArg, first) == 0`, `size_of::<WellRowsArg>() == 16`, the `BallTaskArg` size equals the kernel's `static_assert`).
- [ ] **Step 3: Run**; expect FAIL. **Step 4: Implement.** **Step 5: Run** locally and on hu-gpu (plain, poisoned); expect PASS with every pin unchanged.
- [ ] **Step 6: The acceptance run on hu-hpc** (A100 80 GB): build via `scripts/slurm/setup.sh` from the branch, set 10000's graphs in the site's `VESSELS_DIR` (copy them if missing, `perfusion.md`, "the vessel sets"), add a set 10000 line to `scripts/slurm/bile.list`, then `GPU=a100 RUN_MEM=128G RUN_TIME=12:00:00 scripts/slurm/submit.sh run scripts/slurm/bile_100um.study.json bile-10000-100um single 100 <set 10000 dir>`. Expected: `summary.json` written, the balance residual as the smaller sets', the device peak and least free memory recorded. Fetch with `scripts/slurm/fetch.sh`.
- [ ] **Step 7: Measure on hu-gpu** set 1000 at 100 um, 300 s, end to end, one RTX 4090, single (release CLI): record (183 s today; the 120 s target is Task 9's). Measure the bile budget again (the shipped bile study on set 10 at 200 um and set 1000 at 100 um, A100): bytes per voxel per phase.
- [ ] **Step 8: Write** the row of set 10000 into `gadoxetate.md`'s table and `docs/slurm.md`, the memory tables and the bile budget into `docs/usage.md`; `scripts/check.sh`.
- [ ] **Step 9: Commit** `feat(voxel): 64-bit link and row indices; set 10000 at 100 um on one A100`; PR 1 with Task 1's table, the gate, the acceptance run and the end-to-end time; review, fix, merge when green and reviewed.

### Task 5: The chain without the trees (checkpoint)

**Files:**
- Create: `crates/voxel/examples/tree_split.rs`, `crates/voxel/tests/tree_split.rs`
- Modify: `crates/voxel/src/partition/{mod.rs,passes.rs,emulate.rs}`, `crates/voxel/src/transport/order.rs`, `docs/methods/voxel/transport.md` (new section "The trees and the chain")

**Interfaces:**
- Consumes: `Partition`, `count_crossings`, `PassCount`, `PartedSweep` (`partition::emulate`), `SweepOrder`.
- Produces:
  - `Partition::trees_apart(self) -> Partition` and `Partition::has_trees_apart(&self) -> bool`: the A and P nodes are swept before every part's tissue and the V nodes after it, each tree in its own pressure order; for the slabs and blocks nothing changes. `Partition::whole(dims).trees_apart()` is the one-card split.
  - The crossing rule with the trees apart (`count_crossings` and `PartedSweep` both follow it):
    ```text
    A or P node n: x_n = max over upwind: x_m (edge from node m), x_v + 1 (ball link from voxel v), 0 (root)
    tissue v in part Q: x_v = max over upwind: x_u + [part(u) != Q] (tissue u), x_n (A or P node n),
                        x_n + 1 (V node n: a venous ball feeding tissue, which puts the V tree in the passes)
    V node n: x_n = max over upwind: x_m (edge), x_v (ball link from voxel v)
    passes = 1 + max over tissue v of x_v
    ```
  - `SweepOrder::of_tree(plan: &TransportPlan, flow: &PerfusionSolution, tree: TreeId) -> Result<SweepOrder, VoxelError>` (a tree's nodes, depths from upwind nodes of that tree), `SweepOrder::of_tissue(plan, flow) -> Result<SweepOrder, VoxelError>` (tissue depths from upwind tissue alone).
  - `SweepOrder::with_node_runs(plan, flow) -> Result<SweepOrder, VoxelError>` (branch R's order, ruling R5): a node whose only upwind node is `m` continues `m`'s run in `m`'s front, swept after `m` by the same thread; `depth(n) = max(depth(m), max over other upwind u: depth(u) + 1)`.
  - `transport::chain_model(a_us: f64, b_ns: f64, fronts: &[u64]) -> f64`: the time of a chain whose fronts hold `fronts[d]` cells, `sum_d (a + b c_d)`.
- [ ] **Step 1: Write the failing tests** in `crates/voxel/tests/tree_split.rs`:
  - `the_tissue_order_has_no_node`: set 10 trees at 1000 um: `of_tissue` holds every tissue cell and no node; its depth `<=` the plan's.
  - `each_tree_order_holds_its_nodes`: `of_tree(TreeId::A)`, `of_tree(TreeId::P)`, `of_tree(TreeId::V)` partition the nodes.
  - `the_crossings_with_the_trees_apart_follow_the_rule`: set 10 trees at 1000 um, `Partition::whole(..).trees_apart()`: the test's own DP over `upwind_flows()` in `plan.order()` (the rule above) equals `count_crossings` for every tissue cell and node.
  - `a_venous_ball_feeding_tissue_puts_the_v_tree_in_the_passes` (Review Focus 2): `common::transport::tube` with a V terminal whose ball holds a voxel below its node's pressure: `count_crossings(..).passes >= 2` and `PartedSweep` settles to the one-chain bits.
  - `node_runs_keep_every_upwind_before_its_cell`: `with_node_runs` on set 10 trees at 1000 um: every cell's upwind cells are in earlier fronts or earlier in its run; depth `<=` the plan's.
  - `the_emulated_trees_apart_step_equals_the_chain_bit_for_bit`: set 10 trees at 400 um, 20 steps, double and single: `PartedSweep` with the trees apart equals the whole sweep.
- [ ] **Step 2: Run** `cargo nextest run -p voxel --test tree_split`; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS.
- [ ] **Step 5: Write the example** `tree_split`: `--study PATH --voxel-um UM [--device cpu|cuda] [--threads N] [--steps LIST]`; prints today's fronts, the tissue's fronts, each tree's fronts, the fronts with node runs, the draining links into A and P nodes (count, share of the links), the structural passes, the passes on data (`PartedSweep`, the steps of `--steps`: max and mean), the cells each repeated pass revisits, and `chain_model` for today, for the split (whole-part repeats and repeats from the first front reading a changed value) and for node runs, with `a` and `b` from the walked chain's fit after Task 1 (`transport.md`, "The wavefront chain").
- [ ] **Step 6: Measure:** sets 10 and 1000 at 100 um on hu-gpu (`nice -n 10 taskset -c 0-31`, perfusion on one free card, data passes at every step of the first 5 s and at 30 and 120 s); set 10000 at 100 um in a `gpu_a100` job on hu-hpc (perfusion on the card, data passes at 0, 5 and 30 s).
- [ ] **Step 7: Decide (checkpoint; ruling R4).** Branch S (the split) where the modelled split chain, mean data passes times its fronts and cells, is below today's on sets 1000 and 10000; else branch R where node runs are; else neither, and Tasks 6-7 are skipped with the table as the result. Set the goal's gate from the table (the modelled chain of the chosen branch on set 1000 at 100 um, within 10 %), recorded in the ledger before Task 6 starts.
- [ ] **Step 8: Write** the table and the decision into `transport.md` ("The trees and the chain"); commit `feat(voxel): the chain of the tissue apart from the trees, measured`.

### Task 6: The trees off the chain on the CPU reference

**Branch S (split).**

**Files:**
- Modify: `crates/voxel/src/transport/{parts.rs,pass_loop.rs,order.rs,mod.rs}`, `crates/voxel/tests/parts.rs`, `docs/methods/voxel/transport.md` ("Across several cards": the trees' parts)

**Interfaces:**
- Consumes: `Partition::trees_apart`, `SweepOrder::{of_tree, of_tissue}`, `PartSweep`, `step_on_rank`.
- Produces: `Transport::on_parts(plan, &partition.trees_apart(), threads)` sweeps per pass: the A and P trees (each in `of_tree` order, the in-flows from their balls' draining voxels as last pass's combined segment sums, the previous step's final ones in pass 1), then every block's tissue, then exchanges; after the last pass the V tree (or in every pass where Task 5's rule put it there), then booking. `PartSweep` gains `fn trees(&mut self) -> Result<(), VoxelError>` and `fn venous(&mut self) -> Result<(), VoxelError>`; `PassStats` unchanged.
- [ ] **Step 1: Write the failing tests** (`tests/parts.rs`, 20 steps of 0.25 s, double; nextest entries): `the_trees_apart_equal_the_chain_bit_for_bit` (set 10 beads and trees at 400 um, one part and X 3 cards `K = 2`: `state()`, `amounts()`, `boundary()`, the continuity equal `Transport::new`'s); `a_plan_without_trees_runs_one_pass_apart` (Review Focus 3: the beads case and a study without the P tree: every step 1 pass, bits equal); `a_venous_ball_feeding_tissue_sweeps_the_v_tree_in_every_pass` (Review Focus 2, the device side in Task 7); `the_passes_apart_never_exceed_the_count`.
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS; `scripts/check.sh --fast`.
- [ ] **Step 5: Commit** `feat(voxel): the trees swept apart from the tissue on the CPU, equal to the chain`.

**Branch R (node runs).** Files: `crates/voxel/src/transport/{order.rs,sweep.rs}`, `crates/voxel/tests/{order,sweep}.rs`. The CPU sweep takes `SweepOrder::with_node_runs` as its order; tests `the_cpu_sweep_with_node_runs_equals_the_plain_order_bit_for_bit` (set 10 trees at 400 um, double, 20 steps) and `node_runs_shorten_the_depth_of_set_10_trees` (depth below the plain order's). Commit `feat(voxel): runs of nodes in one front on the CPU`.

### Task 7: The trees off the chain on one card

**Branch S.**

**Files:**
- Modify: `crates/voxel/src/transport/{device_plan.rs,gpu.rs,pass_loop.rs}`, `crates/voxel/kernels/{plan.cu,sweep.cu}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{device_plan,sweep_cuda}.rs`, `.config/nextest.toml`, `docs/methods/voxel/transport.md`, `docs/usage.md` (bile budget)

**Interfaces:**
- Consumes: Task 6 S, `DeviceFlows`.
- Produces: `DeviceFlows` builds three orders (A and P nodes, tissue, V nodes) and `DeviceFlows::depth()` returns the tissue's plus the trees' fronts; the device implements `PartSweep::{trees, venous}`; a pass is one CUDA graph (trees, tissue), the loop in `step_on_rank` with a 4-byte changed flag read back per pass. In single the draining voxels add their units to a per-pass in-flow (`i64` per A or P node), not to the booked amount: integer atomics are not idempotent across passes, so the amounts are booked once after the last pass (carried from A10b). In double the draining sums are the ball segment sums of today's ball tasks.
- [ ] **Step 1: Write the failing tests** (hu-gpu): `the_device_trees_apart_equal_the_chain_bit_for_bit` (set 10 trees and beads at 400 um double, at 200 um single, 40 steps: `state()`, `amounts()`, `boundary()`, `fixed_balance() == Some(0)` per step, the passes per step equal `Transport::on_parts`'s in double); `the_depths_apart_equal_the_cpu_orders` (each cell's depth equals `of_tree`/`of_tissue`'s); `an_empty_tree_part_takes_one_pass_on_the_card` (Review Focus 3); `a_venous_ball_feeding_tissue_on_the_card` (Review Focus 2).
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run on hu-gpu** (plain, poisoned, and `compute-sanitizer --tool memcheck` on `sweep_cuda`); expect PASS.
- [ ] **Step 5: The gate** (Task 5 Step 7's number) on set 1000 at 100 um, with the step and chain measured as in Task 1 and the passes per step; sets 10 and 10000 reported. A miss: profile, fix if local, else stop for a ruling with the measurements.
- [ ] **Step 6: Measure** the bile budget again (as Task 4 Step 7), write it and the figures into `docs/usage.md` and `transport.md`; `scripts/check.sh`.
- [ ] **Step 7: Commit** `perf(voxel): the trees swept apart from the tissue on the card`; PR 2 with Task 5's table and the gate; review, fix, merge when green and reviewed.

**Branch R.** Files: `crates/voxel/kernels/{plan.cu,sweep.cu}`, `crates/voxel/src/transport/device_plan.rs`, `crates/voxel/tests/{device_plan,sweep_cuda}.rs`. The device's depth pass takes the node-run rule; a front's node runs swept by one thread each in their order; tests `the_device_node_runs_equal_the_cpu_order` and the existing bit pins unchanged (no value depends on the fronts). Gate and PR as Steps 5-7.

### Task 8: The mid-size fronts' bound (checkpoint)

**Files:**
- Modify: `docs/methods/voxel/transport.md` ("The wavefront chain": "What bounds it is not measured" and "Open questions" replaced by the measured bound)

**Interfaces:**
- Consumes: the profiling session of 2026-12-10 on hu-gpu (script `/home/mkoenig/slidesim-work/agent.CIayqLvK/profile.sh`, started by the user with `sudo`): its output in `/home/mkoenig/slidesim-work/agent.CIayqLvK/out/`: `profile.log` (the run log and, at its end, `key.py`'s key metrics), `{walked,stored}-natural.ncu-rep` (all 7347 launches of one step: DRAM sectors, L2 hits and misses, atomics and reductions, warps active), `{walked,stored}-d{300,700,1500,3000,4300,6100,7343}.ncu-rep` (windows of 3 or 4 fronts, full sections), and their `*.raw.csv`. The binary is `feat/voxel-multi-gpu-2` at 7dc3c5b4 (before #69's Task 11b and before Tasks 1-7 here).
- Produces: the bound of the mid-size fronts (4096 to 65 535 cells) named from counters, and the goal's gate.
- [ ] **Step 1: Read** `ssh hu-gpu 'tail -60 ~/slidesim-work/agent.CIayqLvK/out/profile.log; ls ~/slidesim-work/agent.CIayqLvK/out'`. Not finished or failed (`ERR_NVGPUCTRPERM`, a card short of 18000 MiB): ask the user to run it again (`sudo CUDA_VISIBLE_DEVICES=<free card> bash .../profile.sh`), and go on from nsys and bytes over time meanwhile.
- [ ] **Step 2: Tabulate** per window (cells per front, time, DRAM GB/s, L2 hit rate, sectors per cell, warps active, the top stall reasons, achieved occupancy) and per natural step (DRAM sectors, L2 hits, atomics), walked and stored, from the raw CSVs.
- [ ] **Step 3: Re-profile where stale:** where Tasks 1-7 changed the walked kernel's loads, copy the script to a new `mktemp -d ~/slidesim-work/agent.XXXXXXXX` with `BIN` and `src/HEAD` at the branch's head and ask the user to run it; the bound is then named on the new binary.
- [ ] **Step 4: Decide (checkpoint).** Name the bound (DRAM bandwidth, L2, latency at the measured occupancy, atomics, the walk) and set the gate for Task 9: the step of set 1000 at 100 um the levers it points to should reach, from the counters (for example the step at the DRAM traffic of the mid-size fronts at a stated share of 1008 GB/s); record in the ledger before Task 9.
- [ ] **Step 5: Commit** `docs(voxel): the bound of the mid-size fronts, measured with the card's counters`.

### Task 9: The mid-size fronts at full speed

**Files:**
- Modify: `crates/voxel/kernels/{sweep.cu,plan.cu}`, `crates/voxel/src/transport/{device_plan.rs,gpu.rs,order.rs}`, `crates/voxel/src/cuda/memory.rs`, `crates/voxel/tests/{sweep_cuda,device_plan}.rs`, `docs/methods/voxel/transport.md`, `docs/usage.md`

**Interfaces:**
- Consumes: Task 8's bound and gate.
- Produces: the levers the bound points to, each measured alone and kept only where faster at equal bits: a front's cells contiguous in memory (a wavefront-local layout of the per-cell arrays, the Morton order within a front kept), the block size and occupancy (`WAVEFRONT_THREADS` 64 and 128, or several fronts' warps per block), fewer bytes per cell. The 64 B rule and every pin hold.
- [ ] **Step 1: Write** `the_wavefront_local_layout_keeps_the_bits` (if that lever is taken: set 10 trees at 200 um single and double, 40 steps, the pins unchanged) before the lever.
- [ ] **Step 2: Apply each lever** with the hu-gpu suite passing and the step measured as in Task 1; one commit per kept lever.
- [ ] **Step 3: The gates:** Task 8's on set 1000 at 100 um; then set 1000 at 100 um, 300 s, end to end on one RTX 4090 `<= 120 s` (release CLI, single, `summary.json`'s total; ruling R10). A miss: per-phase times with their measured cause, then stop for a ruling.
- [ ] **Step 4: Write** the figures into `transport.md` and `docs/usage.md`; `scripts/check.sh`.
- [ ] **Step 5: Commit** `perf(voxel): the mid-size fronts at <bound>`; PR 3; review, fix, merge when green and reviewed.

### Task 10: Cards and the CUDA exchange

The multi-GPU plan's **Task 12**, as written there (files, interfaces, tests, steps). Changes: none to its content; it branches from main after PR 3. Its tests run plain and poisoned on hu-gpu.

### Task 11: The perfusion on several cards

The multi-GPU plan's **Task 13**, with these changes:
- The links: each card walks the balls that meet its slab (Task 3; no `WellCsr`, no `WellLinks` argument), or reads its slab's part of Task 2's table where that is the one way. `solve_on_card(problem, card, precision, rtol)` replaces `solve_on_device`.
- Carried (ledger, Task 9 of the multi-GPU plan): the 16^3 block records gathered across slabs along y before `levels_past`.
- Links past 32 bits on a card are covered by Task 16's set 10000 runs (one A100, then 2), not by a CI test.

### Task 12: The plan and the sweep on several cards

The multi-GPU plan's **Task 14**, with these changes:
- Walked links only: a card walks the balls meeting its slab; in double a node's in-flow from its ball is the ball segment sums (Task 3 of that plan) all-gathered per pass; in single the draining voxels' units into a node are an `i64` per node and card, all-gathered per pass and summed as integers (no order), booked once after the last pass (A10b's carried note).
- Trees (Task 5's branch): S: every card sweeps the A and P trees as the first part of each pass from the combined in-flow sums, identically, then its blocks' tissue; the V tree after the last pass (or in the passes where Task 5's rule put it), on every card from the combined sums. R: every card holds every node as in that plan, ordered by node runs. Either way `DeviceFlows::build(problem, perfusion, card)`.
- Added tests: `the_trees_apart_on_2_to_5_ranks_equal_one_card_bit_for_bit` (set 10 trees at 400 um double, 200 um single, X 3 ranks `K = 2`: `state()`, `amounts()`, `boundary()`, `fixed_balance`) and `a_draining_ball_across_a_cut_feeds_its_node_on_every_card` (Review Focus 2 and 3 of that plan, with the trees apart).
- The one-card step with `K = 1` within 5 % of Task 9's.

### Task 13: Contracts, CLI and the summary

The multi-GPU plan's **Task 15**, with these changes:
- The summary: its fields join `voxel-summary/2` (Task 3) where no release carried `/2` in between, else they take `/3` (ruling R7).
- Added: `VoxelPartition { axis, blocks, trees_apart: bool }`, `trees_apart` defaulting to true (branch S; under branch R the key is not added); test `the_partition_keys_default_to_the_measured_axis_one_block_and_the_trees_apart`.

### Task 14: The run on several cards

The multi-GPU plan's **Task 16**, with these changes:
- The bile budget (A11f, the design's call): the early check sums each card's need with its phase's measured bytes (Tasks 4 and 7); a run whose need leaves any card under 10 % free is refused before the perfusion, naming the card, its slab and the least number of the run's cards that would fit. Test (Review Focus 4): `a_bile_run_on_too_few_cards_is_refused_naming_the_cards_it_needs` (memory capped by `testing::cap_free_memory` on 2 ranks: `VoxelError::Memory` whose message holds the cards needed and the bytes per voxel; no output).
- The output (ruling A10g, folded here): the copy-stream gather of the output (field first, then cells and observation) on each card, gated on a 181-output bile run (set 10 at 100 um): the output's share of the run measured before and after.
- Carried: each card's thread pinned before its first download (pinned buffers are allocated by the first downloading thread); the output re-measured on GPU 3.

### Task 15: One card: blocks and the carried targets

The multi-GPU plan's **Task 17**, with these changes:
- Added to Step 3's targets: set 1000 at 100 um, 300 s end to end `<= 120 s` on one RTX 4090 (Task 9's gate, measured again with the default `K`).
- Set 1000 at 100 um runs walked (the one way).

### Task 16: The five-card gates

The multi-GPU plan's **Task 18**, with these changes:
- Added to `physical_cards_equal_one_card`: the trees apart (branch S) or node runs (R) in every case.
- Added to Step 3: set 10000 at 100 um, bile study, 1800 s on one A100 80 GB and on 2 A100 of one hu-hpc node (`gpu_a100`), equal bit for bit: the reference of Task 19.
- Step 4 also writes the bile budget per card and the cards a bile run of each set needs into `docs/usage.md`.

### Task 17: The exchange over TCP

**Files:**
- Create: `crates/voxel/src/partition/tcp.rs`, `crates/voxel/tests/exchange_tcp.rs`
- Modify: `crates/voxel/src/partition/{mod.rs,exchange.rs}`, `crates/voxel/src/error.rs`, `.config/nextest.toml`, `docs/methods/voxel/transport.md` (new section "Across several machines")

**Interfaces:**
- Consumes: `Exchange` (`ranks`, `swap`, `all_gather`, `abort`, `open`, `returned`), `Outgoing`, `Incoming`, `Gathered`, `on_ranks`.
- Produces:
  - `pub struct Rendezvous { pub process: usize, pub processes: usize, pub ranks_per_process: usize, pub root: SocketAddr }` and `Rendezvous::from_slurm() -> Result<Rendezvous, VoxelError>` (`SLURM_PROCID`, `SLURM_NTASKS`, the first host of `SLURM_STEP_NODELIST` as `scontrol show hostnames` lists it, the port `20000 + SLURM_JOB_ID % 20000`; ruling R8).
  - `TcpExchange::connect(rendezvous: &Rendezvous, timeout: Duration) -> Result<Arc<TcpExchange>, VoxelError>`: ranks `process * ranks_per_process + local`; ranks of one process exchange in memory as `HostExchange` does, ranks of different processes over one TCP stream per pair of neighbouring processes (`swap`) and through the root (`all_gather`, in rank order); every message length-prefixed; `TCP_NODELAY`; no allocation after the first call of a size.
  - A process that fails or disappears ends every other within `timeout` (default 30 s) with `VoxelError::Exchange("rank {r} ({host}) ...")`.
- [ ] **Step 1: Write the failing tests** (localhost, processes spawned from the test binary as in `common`; nextest entries): `tcp_swaps_deliver_each_neighbours_bytes` (3 processes of 2 ranks, 100 rounds of random lengths); `tcp_all_gather_gives_every_rank_the_same_bytes_in_rank_order` (lengths `3 r + 1`); `a_lost_process_ends_the_others_with_its_rank_within_30_s` (Review Focus 5: process 1 exits after its 10th swap; the others return `VoxelError::Exchange` naming rank 2 or 3 within 30 s); `the_partitioned_cpu_sweep_over_tcp_equals_the_whole_bit_for_bit` (`Transport::on_parts` with a `TcpExchange` of 3 processes, set 10 trees at 400 um, double, 20 steps).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS; `scripts/check.sh --fast`.
- [ ] **Step 5: Commit** `feat(voxel): the exchange between machines over TCP`.

### Task 18: The run across machines

**Files:**
- Create: `scripts/slurm/multi.sbatch`
- Modify: `crates/voxel/src/cuda/cards.rs` (`Cards::run` with an `Arc<dyn Exchange>`), `crates/voxel/src/run.rs`, `crates/voxel/src/run/{cards.rs,output.rs}`, `crates/slidesim/src/main.rs`, `crates/slidesim/tests/cli.rs`, `crates/contracts/src/voxel_summary.rs` (`CardSummary.host: String`), `schemas/*.schema.json`, `scripts/slurm/{submit.sh,lib.sh,site.env.example}`, `docs/{slurm.md,usage.md,contracts.md}`, `docs/methods/voxel/store.md` ("Writing from several machines")

**Interfaces:**
- Consumes: Task 17, Tasks 10-14.
- Produces: CLI `--launcher slurm` (with `--device cuda --gpus <the node's cards>`; refused without `--device cuda`, and outside a Slurm step naming `SLURM_PROCID`); `voxel::run::run(study, out, device, gpus, threads, launcher: Launcher)` with `pub enum Launcher { Local, Slurm }`. Every process assembles the problem and the partition (the same bits on every host), runs its cards; the levels of every slab go to process 0 over the exchange, whose main thread alone owns the writer and writes `summary.json` (with each card's host); a failed run writes no `summary.json` on any host. `multi.sbatch`: `--nodes N --ntasks-per-node 1 --gres <GPU_*_GRES with the node's cards> --cpus-per-task`, `srun slidesim run ... --launcher slurm`; `submit.sh multi STUDY OUT NODES [PRECISION [VOXEL_UM [VESSELS]]]`.
- [ ] **Step 1: Write the failing tests:** CLI `a_slurm_launcher_outside_a_slurm_step_is_refused_naming_slurm_procid` and `a_slurm_launcher_without_device_cuda_is_refused`; voxel (CPU-only path of the run with `Launcher::Slurm` faked by env in 2 processes on localhost, set 10 beads at 1000 um): `a_run_of_two_processes_writes_one_store_equal_to_one_process`; `a_run_whose_process_fails_writes_no_summary` (Review Focus 5).
- [ ] **Step 2: Run**; expect FAIL. **Step 3: Implement.** **Step 4: Run** locally; then on hu-hpc one `gpu_a100` job of 2 nodes with set 10 trees at 200 um single: the store byte-equal to one card's.
- [ ] **Step 5: Write** `docs/slurm.md` ("Runs across nodes": the script, the launcher, the ports, what fails how) and `docs/usage.md` (`--launcher`); regenerate schemas; `scripts/check.sh`.
- [ ] **Step 6: Commit** `feat(voxel): runs across Slurm nodes over TCP`.

### Task 19: The several-machine gates

**Files:**
- Modify: `docs/methods/voxel/transport.md` ("Across several machines"), `docs/slurm.md`, `docs/usage.md`

- [ ] **Step 1: Run** on hu-hpc `gpu_a100` (release, single): set 10000 at 100 um, bile study, 1800 s on 1 node (2 cards) and on 4 nodes (8 cards); set 1000 trees at 50 um, 300 s on 1 node (2 A100 hold its 1.6e9 voxels at 64 B per voxel) and on 2 and 4 nodes. Each: phases, passes per step, exchange time per pass (from `summary.json`).
- [ ] **Step 2: The gates:** set 10000 at 100 um on 4 nodes at least 3 times faster than on 1 node; every store byte-equal to the 1-node store of the same commit (set 10000 also equal to Task 16's one-card run; set 1000 at 50 um to the 1-node run, ruling R9); the exchange time per pass stated. A miss: stop for a ruling with the measurements.
- [ ] **Step 3: Write** the table (nodes, cards, total, steps, passes, exchange per pass, speed-up) into `transport.md` and `docs/slurm.md`; `scripts/check.sh`.
- [ ] **Step 4: Commit** `docs(voxel): set 10000 and set 1000 at 50 um across hu-hpc nodes`; PR 6 with the gate table; review, fix, merge when green and reviewed.

### Task 20 (conditional): Implicit diffusion on several cards

Starts when the lobule track's implicit diffusion (`2026-12-10-voxel-lobule-design.md`, goal 5) is on main; it does not hold back Tasks 10-19.

**Files:**
- Modify: the implicit diffusion solve of the lobule track, `crates/voxel/src/perfusion/{cuda.rs,multigrid.rs}` (the halo exchange and the coarse gather of Task 11), `crates/voxel/tests/sweep_cuda.rs`, `docs/methods/voxel/{transport,solver}.md`

**Interfaces:**
- Consumes: Task 11's multigrid on cards (halo swaps after each half sweep, level 4 gathered), the brick sums.
- Produces: the implicit diffusion step on every card with the one-card bits.
- [ ] **Step 1: Write the failing test** `implicit_diffusion_on_2_to_5_ranks_equals_one_card_bit_for_bit` (set 10 trees at 400 um, double and single, 40 steps).
- [ ] **Step 2: Run on hu-gpu**; expect FAIL. **Step 3: Implement.** **Step 4: Run**; expect PASS; Task 16's and Task 19's equality runs repeated on the commit (every cross-card gate compares with the one-card result of the same commit).
- [ ] **Step 5: Commit** `feat(voxel): implicit diffusion on several cards`; PR 7; review, fix, merge when green and reviewed.

## Rulings made in this plan (open to the user's correction)

- **R1** The step and the chain are measured on one harness (`gpu_sweep_timings_on_set_10`, nsys), alternating with main; where main's stored step drifts more than 2 % above 112 ms in that session, the gate is that session's number. Cost: a drifting card loosens the gate by its drift.
- **R2** The CPU reference keeps its host plan's links (`PlanWells`); "one way to the links" concerns the device. Cost: CPU runs of set 10000 stay out of reach (no goal asks for them).
- **R3** The compact table, if built, is one per run per voxel (64-bit starts, a 32-bit well per link, flows recomputed), shared by the perfusion and the sweep. Cost: 4 bytes per link and 8 per voxel (set 10000 at 100 um: about 28 GB).
- **R4** Task 5 decides by a model of the chain's time, `sum (a + b c)` over the fronts of every pass with the walked fit's `a` and `b`, and the mean passes on data over the measured steps, comparing today's chain with the split (whole-part repeats, or repeats from the first front reading a changed value) and with node runs. Cost: the model's error; Task 7's gate on the device catches it.
- **R5** "Order the nodes better" is runs of nodes with one upwind node each, swept by one thread within one front. Cost: a serial thread per run, its length bounded by the longest run.
- **R6** The V tree is finished once after the last pass only where no V node feeds tissue (checked per plan); else it joins the passes. Cost: one more part per pass in such plans.
- **R7** `voxel-summary/2` comes with PR 1 (the well links leave it); PR 4's summary fields join `/2` if no release carried it, else take `/3`. Cost: none.
- **R8** Across machines: one process per node started by `srun`, ranks `process x cards + card`, the rendezvous from Slurm's variables and a port from the job id, process 0 writes the store, `--launcher slurm`. Cost: a cluster without Slurm needs another launcher.
- **R9** Set 1000 at 50 um across machines compares with one node (2 A100 hold it), since one card cannot. Cost: its equality with one card rests on the card-count tests of the cases that fit one card.
- **R10** The 120 s end-to-end target of set 1000 at 100 um is a gate at the end of PR 3 and again in Task 15, a miss stopping for a ruling. Cost: a possible stop on a number the design calls a target.
- **R11** Implicit diffusion on several cards is a conditional last task, not a blocker of PR 4-6. Cost: until it lands, a run with implicit diffusion is one card only.
- **R12** The bins' offsets become 64-bit with the links. Cost: 4 bytes per bin.
