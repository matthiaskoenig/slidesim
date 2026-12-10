# Scaling the voxel transport to very large trees: design

Date: 2026-12-10. The user asked to "do the scale-out and scale up": the transport in the trees
together with the exchange in the tissue as fast as possible, scaling to very large trees with
minimal run time. Of the three directions laid out, the user chose option 2 (2026-12-10): finish the
multi-GPU plan, plus well links that need no stored table, plus the trees taken off the voxel chain.
Items marked **(call)** are Claude's calls, made for the user and open to correction.

This design extends `docs/superpowers/specs/2026-12-06-voxel-multi-gpu-design.md` (approved; PR 1
and PR 2 of its plan merged) and does not replace it.

## Where it stands (main b3f2aef8, RTX 4090, single precision)

- Set 1000 trees at 100 um (1.8e8 tissue cells, 1.8e5 nodes, 6.7e8 well links): 300 s in 183 s.
  The steps are about 90 % of a run.
- A step is the upwind sweep in pressure order: 7346 wavefronts for set 1000 at 100 um, 12 690 for
  set 10 beads at 100 um, 13 323 for the set 1000 slab at 50 um. The per-front floor (about 3 us)
  is 6-10 % of the chain at set 1000; launches are not the cost (one CUDA graph per step, 0.04 us
  gaps). The time is per cell within the mid-size fronts (4096 to 65 535 cells: 63 % of the 50 um
  slab's step), at 50 % occupancy, with its bound unmeasured because the GPU counters need admin
  rights on hu-gpu (`docs/methods/voxel/transport.md`, "The wavefront chain").
- Well links (a terminal's ball to each voxel in it): stored as 8 B per link (a 4 B index and a 4 B
  flow) in a table built on the device, or walked from the balls at each use. For set 1000 at
  100 um: stored 19.9 GB in all and 112 ms per step; walked 12.4 GB and 330 ms per step (chain
  221 ms against 372 ms). The table and its segments are indexed in 32 bits: set 10000 at 100 um
  (6.7e9 links, about 54 GB stored) is refused at the plan build
  (`crates/voxel/src/transport/device_plan.rs` around 975), even where the sweep would walk them.
- Trees are cells of the same upwind graph as the tissue: the nodes are 0.1 % of the cells, but the
  longest path of set 1000 runs through 2434 nodes and 4912 tissue cells in 17 runs (down an inflow
  tree, through tissue, through ball voxels, up the venous tree), so the trees lengthen the chain
  far beyond their share of the work.
- The flow is steady (one perfusion solve per run). Trees exchange with the tissue only at the
  terminals' balls.

## Goals

1. **Well links that need no table, at the speed of the table.** The walk of the balls becomes the
   only way the transport and the perfusion use the links: the table, its 32-bit indices and its
   memory go. Gate: the walked step of set 1000 at 100 um no slower than today's stored step
   (112 ms), the walked chain no slower than today's stored chain (221 ms). All indices that grow
   with the links or the balls' rows are 64-bit or relative to a ball. Set 10000 at 100 um then
   builds and runs on one 80 GB card.
2. **The trees off the voxel chain.** The A and P trees, the tissue and the V tree are swept as
   separate parts of each step, in that order, each part in its own pressure order: the trees as
   graphs of nodes, the tissue as voxels. The few links against that order (a ball voxel above its
   node's pressure, which drains into an A or P node) are cut values, met by the repeated passes of
   the multi-GPU design, so the result stays the one-chain result bit for bit. **(call)** The trees
   keep the implicit upwind scheme on their graph; a transit-time (Lagrangian) scheme for pieces is
   left out, because the trees exchange only at terminals and their sweep is short once separate.
   Gate: measured first (the chain's fronts with the trees taken out, on sets 10, 1000 and 10000),
   then set from that measurement before the work is reviewed.
3. **The mid-size fronts at full speed.** One profiling session with GPU counters (the user runs
   the prepared `sudo` script on hu-gpu, or a counters-enabled job on hu-hpc) names their bound;
   then the levers that the bound points to: cells of a front contiguous in memory (a
   wavefront-local layout), block sizes and occupancy, fewer bytes per cell. Gate: set after the
   measurement, before the work.
4. **Several cards (the multi-GPU plan, PR 3 and PR 4 as planned):** cards and the CUDA exchange,
   the perfusion, the plan and the sweep on several cards, contracts and CLI (`--gpus`), the run,
   the one-card blocks and the five-card gates. With goals 1 and 2, the trees' parts become
   further blocks of the same pass scheme.
5. **Several machines (scale-out on hu-hpc).** The same `Exchange` interface across nodes, so a run
   uses the cards of several Slurm nodes (2 GPUs per node on most of hu-hpc, 100 GbE, no
   InfiniBand). **(call)** The exchange between machines goes over TCP between the run's
   processes, started by `srun`, staging through the same pinned host buffers; no MPI in
   `crates/voxel`, as the multi-GPU design rules. Gate: set 10000 at 100 um and set 1000 at 50 um
   on several hu-hpc nodes, the result equal to one card's bit for bit, and the time measured
   against one node.
6. **Implicit diffusion** is built once, in the voxel lobule design
   (`2026-12-10-voxel-lobule-design.md`), and serves here: it lifts the diffusion bound on fine
   grids (0.05 s at 20 um in the worst cell today).

## Targets

- Set 1000 trees at 100 um, 300 s, one RTX 4090: from 183 s to at most 120 s **(call)**, the rest
  to come from the measurements of goals 2 and 3.
- Set 10000 at 100 um, bile study, 1800 s: runs on one A100 80 GB, then on several cards and nodes.
- Set 1000 at 50 um, 300 s: the multi-GPU design's target (five cards, at most 10 minutes end to
  end).
- Every gate is measured on hu-gpu or hu-hpc and recorded in the docs with the commit.

## Settled after the builder check

- **The grid does not grow with the trees.** The block is the same for every vessel set (100 x 100
  x 20 mm, 2e8 voxels at 100 um); a larger set adds nodes and balls, hence links, not voxels. Set
  10000 at 100 um passed the perfusion's early memory check on an A100 (43.3 GB needed of 84.2 GB
  free) and failed only at the 32-bit link index. So goal 1's acceptance is a full run of set
  10000 at 100 um, 1800 s, bile study, on one A100 80 GB, which is also the reference for the
  several-card and several-machine gates.
- **If the walk misses the table's speed (call).** The aim stays: one way to use the links, no
  32-bit limit. If the walk cannot reach the stored step, the fallback is a compact table that
  scales (links indexed relative to their ball's row runs, flows recomputed from the pressures,
  64-bit row starts), still the only path. If neither reaches 1.25 times today's stored step on
  set 1000 at 100 um, the work stops for the user's ruling.
- **The trees off the chain has a checkpoint (call).** Its first task measures, on sets 10, 1000
  and 10000: the fronts of the tissue alone, the fronts of each tree, and the passes the draining
  ball voxels need. If passes times the tissue chain is not below today's chain, the split is not
  built; the alternative is to keep the nodes in the chain and order them better, measured the same
  way. Either result goes to the docs.
- **Trees on every card.** The multi-GPU design governs: every card holds and sweeps all the trees
  identically; "further blocks" means only that the trees' sweeps are separate parts of each pass on
  each card, with the balls' in-flow sums exchanged per pass as that design says.
- **Implicit diffusion and the cards.** PR 3 and PR 4 of the multi-GPU plan build on today's explicit
  diffusion and do not wait. Implicit diffusion lands on one card in the lobule track, then moves to
  several cards on the perfusion's multigrid exchange (the multi-GPU plan's Task 13). Every
  cross-card gate compares with the one-card result of the same commit.
- **The profiling session runs beside the work, not before it.** The user runs the prepared script
  on hu-gpu when convenient; until then goal 3 works from nsys timings and bytes over time, and its
  gate is set when the counters are in.
- **hu-hpc for goal 5.** `gpu_a100`: 11 nodes with A100 80 GB, most with 2 cards; `gpu_l40`: 18
  nodes with L40S 48 GB; `gpu_h100`: 1 node; one node holds 4 H100 and 4 A100. 100 GbE, no
  InfiniBand. **(call)** The several-machine gate: set 10000 at 100 um on 4 A100 nodes (8 cards) at
  least 3 times faster than on one node (2 cards), equal bit for bit; the exchange time per pass is
  measured and stated. A miss stops for a ruling with the measurements.
- **Times are end to end.** 183 s is the whole run of set 1000 at 100 um, 300 s, on one RTX 4090
  (perfusion, plan, steps and output); the 120 s target is end to end too.

## Non-goals

- Coarse voxels carrying a lobule model each (option 3): a different model, not a faster solver.
- Comparisons with the FEM on large trees.
- Changing the physics: the results stay the one-card, one-chain results bit for bit (in single
  and double), except where implicit diffusion changes them by its measured splitting error.

## Anti-goals

- A second, stored-links path kept beside the walked one.
- Faster runs that lose the closed balance, positivity or determinism.
- Runs that freeze a shared machine: the CPU and memory budgets on the workstation, hu-gpu and
  hu-hpc hold.

## Approaches

1. Finish the multi-GPU plan as designed. Lowest risk, but the stored links fill memory as trees
   grow, and the trees still lengthen every chain.
2. **Option 1, plus walked links at the table's speed, plus the trees off the chain (chosen).**
   Removes the memory limit and the trees' share of the chain at their root, and the trees become
   blocks of the same pass scheme.
3. Coarse voxels with a lobule model inside. Largest speed-up, but a different model. Dropped.

## The hepatobiliary memory budget (call)

The multi-GPU design's 64 B per voxel per card holds for blood-only runs. The bile phase adds its
own pressure, flows and field (measured 185 B per voxel for the shipped bile study). **(call)** The
64 B gate stays for blood-only runs; bile runs get a measured budget of their own and scale by
cards: with walked links and the trees off the chain, the budget is measured again and stated in
the docs, and a bile run takes as many cards as it needs.

## Constraints

- The multi-GPU design's global constraints hold: plain CUDA C kernels via NVRTC with
  `--fmad=false`, no cuBLAS, CUB, Thrust, NCCL or MPI in `crates/voxel`; no float atomics;
  determinism across cards and blocks; double equals the CPU reference bit for bit.
- No backwards compatibility: contracts move, every consumer moves.
- Plain English, never the em dash, never any agent attribution.
- hu-gpu and hu-hpc rules: one free card per run, `nice` and `taskset` on hu-gpu, work in
  `/lustre/biologie/<user>` on hu-hpc, never heavy work on its login node.

## Left to the builder

- How the walk reaches the table's speed (row runs per ball, per-ball constants, where node
  pressures live).
- The trees' part of the pass scheme in detail, and how it shares the cut values with the slabs.
- The order of the work and the PR boundaries. A sensible order: walked links at speed and 64-bit
  indices (unblocks set 10000); the measurement of the chain without the trees, then the trees off
  the chain; the profiling session and the mid-size fronts; the multi-GPU plan's PR 3 and PR 4;
  several machines.
