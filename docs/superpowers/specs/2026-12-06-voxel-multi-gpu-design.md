# Voxel scale-up A: several GPUs and finer grids

Status: draft for the user's review, 2026-12-06. Follows the speed plan (#42, #43, #44,
`2026-12-05-voxel-speed-design.md`). Its sibling is scale-up B, cell models and MRI on the voxel
grid (`2026-12-06-voxel-cells-design.md`), built in parallel.

## Intent

The user wants to simulate large vascular trees at high spatial resolution, fast. One RTX 4090
already sets the limit: set 1000 in the trees mode at 100 um peaks at 106 bytes per voxel and
leaves 14 % of the card free. Halving the voxel size multiplies the voxels by 8, so 50 um needs
the grid spread over several cards and fewer bytes per voxel. Several machines (20 um over the
whole block, H100-class) come later, once the user has cluster access; this design must not
block that step.

The speed plan also left its latency targets unmet. A step is a chain of 12 690 wavefronts (set
10 beads, 100 um) at about 3.2 us each, and the 4090 runs double precision at 1/64 of its single
rate. The way this design splits the sweep over cards also shortens that chain on one card, so
those targets move here.

## Goals

1. **Set 1000 in the trees mode at 50 um on the five RTX 4090 of hu-gpu.** The block of 100 x
   100 x 20 mm at 50 um is 2000 x 2000 x 400 = 1.6e9 voxels. A run of 300 s in 1200 steps of 0.25
   s finishes in at most 10 minutes end to end, with at least 10 % of every card free throughout.
2. **The same answer on any number of cards.** A run on 2, 3, 4 or 5 cards equals the run on one
   card bit for bit, in single and in double, on every case that fits one card.
3. **At most 64 bytes per voxel on the device in single precision**, in every phase, the
   output's levels included (today 72.5 to 106). On five cards that holds 1.6e9 voxels with 19 %
   of each card free. Double runs are for checks and keep their size (about 100 bytes per voxel
   in the sweep); the cells of scale-up B come on top of the 64.
4. **No double precision on a step's critical path in single runs**, with the balance still exact.
5. **The speed plan's carried targets on one card**, measured and reported: set 10 beads at 100
   um, plan and steps at most 40 s and the run at most 78 s; set 10 trees at 200 um under 20 s;
   the sweep at 50 % or more of DRAM bandwidth.
6. **Ready for several machines.** All traffic between cards goes through one exchange interface,
   so an MPI or NCCL implementation can follow without touching the solvers. Indices into the
   whole grid (global voxel positions, reduction chunks, store positions) are 64-bit, since 20
   um over the block is 2.5e10 voxels; indices inside a card's slab stay 32-bit.

## Non-goals

- Runs across several machines (the interface only), and 20 um over the whole block.
- New physics: species, phases and cell models are scale-up B and later projects.
- The 3D viewer's bricks.
- A different transport scheme. The sweep stays first-order upwind backward Euler with explicit
  diffusion; only how it is ordered and where it runs change.
- Comparisons with the FEM or with older schemes as gates.

## Anti-goals

- A multi-card result that differs from the one-card result, even in the last bit. A split that
  changes answers makes every later scaling question a numerical one.
- Holding a card for minutes while other users of hu-gpu wait: runs on all five cards are taken
  when the cards are idle.
- A one-card path that gets slower to make room for the multi-card one.

## Constraints

- hu-gpu: five RTX 4090 (24 GB, 25.3 GB usable), on two CPU sockets (GPUs 0-2 on NUMA node 0,
  GPUs 3-4 on node 1). **No peer-to-peer between the cards** (`nvidia-smi topo -p2p r` gives
  "chipset not supported"): every byte from one card to another goes through host memory, about
  10 us or more per exchange plus about 20 GB/s. The host has 2 TB of RAM, 256 cores, and is
  shared.
- Everything from the speed plan holds: kernels in CUDA C through NVRTC with `--fmad=false`,
  driven by `cudarc`; double runs equal the CPU reference bit for bit; no backwards
  compatibility; schemas only through `cargo run -p contracts --example write-schemas`.
- CI has no GPU, so whatever the partition changes must also run on the CPU reference.

## Approaches

How the implicit sweep crosses from one card to another. The sweep updates cells in pressure
order (wavefronts); a cell needs its upwind neighbours' new values first. Upwind neighbours on
another card are the problem.

1. **Repeated sweeps per slab (picked by the user).** Each card sweeps its own slab of the grid,
   reading the values at its cut faces from the previous pass. The cards then exchange the cut
   faces through the host and repeat until no cut value changes. On an acyclic upwind graph this
   ends after at most one pass more than the largest number of cuts any flow path crosses, and
   the converged values are the one-card values bit for bit, since every cell then computes from
   the same inputs in the same order. Few exchanges per step; it works the same between
   machines; and the same blocks inside one card shorten the chain of wavefronts. Its cost, the
   number of passes, is measured first (below).
2. **One global sweep, handed from card to card per wavefront.** Exact in one pass, but the
   cards meet at every wavefront: at least 12 690 meetings per step at 10 us each through the
   host, over 0.1 s per step on hu-gpu. Fits machines with NVLink, so a candidate for the
   cluster later.
3. **Exchange once per step, no repeat.** Cheapest, but the cut faces become explicit in time
   and need a Courant number of at most 1, which the implicit sweep exists to avoid.

## How it is built (decided)

### The partition

- The grid is cut into **slabs**, one per card, along one axis; each slab is a box of whole
  voxels. The axis and the cut positions come from the pass measurement (below); the default is
  the axis whose cuts give the fewest passes, then cuts that balance the active cells (tissue and
  nodes) between the cards.
- Cuts sit at multiples of `2^L` voxels, `L` the number of pyramid levels made on the device, so
  no voxel of a level the device makes straddles two cards.
- Inside a card the slab may be cut again into `K` **blocks** by the same rule. Blocks are
  swept as independent chains that run together on the card and meet like cards do, through
  device memory. `K` is measured per case; `K = 1` is the plain sweep.
- A partition is a value of its own (`Partition`: axis, cuts, blocks per card), built on the host
  from the grid and the order measurement, and used by the CPU reference too, so CI checks it.

### The exchange

- One interface (`Exchange`) carries every value that crosses a cut: halo layers of the
  perfusion's vectors, the sweep's cut-face values, partial sums, and the gather of the coarse
  multigrid levels. Its first implementation stages through pinned host buffers, one stream per
  card, one host thread per card pinned to the card's NUMA node. MPI or NCCL implementations
  later need no change elsewhere.
- Each card's context, modules, kernels and buffers live with that card; nothing reaches into
  another card's memory.

### Setup on the host

- Clipping, fractions and wells stay on the host as today; each card receives its slab plus a
  halo of one voxel. The host holds the grid once (today 47 bytes per voxel at its peak with a
  GPU, about 75 GB at 1.6e9 voxels, which hu-gpu has).

### Perfusion across cards

- The conjugate gradient runs over all cards: matrix-vector products with a halo exchange,
  dot products as partial sums per fixed chunk combined on the host (below), the tree solve on
  the host in double as today.
- The multigrid preconditioner smooths each level on its cards with halo exchanges; below a
  size threshold the coarse levels are gathered onto one card (or the host) and solved there.
- A well's ball may span cards. Each card sums its part of a ball in the fixed shape of today's
  sum (rows of the ball's box, 32 voxels a warp), and the host combines the rows in the same tree
  as today, so the sum does not depend on where the cut falls.
- The perfusion's memory also comes under 64 bytes per voxel per card; which vectors move to
  single precision or are recomputed is the builder's, provided the pressures keep today's
  tolerance. The new partition-independent sums (below) change today's pressures' hash once;
  from then on every card count gives the new one-card hash.

### The sweep across cards

- **Plan.** Each card builds the plan of its slab on the device as today, treating the faces it
  receives across a cut as inflows: its own flows, wavefronts and cells in wavefront order. No
  global order is built.
- **Trees.** The trees are small, so every card holds and sweeps all of them, identically. They
  are not independent of the tissue: a ball voxel whose pressure lies above its node's flows
  into the node and on into the rest of the ball (transport.md, "The upwind graph and its
  order"), and a portal terminal may drain the tissue. So a node's inflow from its ball's voxels
  is a cut value like a face: each card sums its part of the ball in the fixed shape below, the
  sums travel with each pass's exchange (one value per node and card), and every card finishes
  the node from the same combined sum. A flow path from tissue on one card through a tree to
  tissue on another counts as a crossing. The venous tree, which feeds no tissue, is finished
  once after the last pass.
- **Passes.** A step sweeps every slab with the cut-face values of the neighbour's previous step
  as the first guess, exchanges the cut faces, and repeats on the cards whose received values
  changed, until no cut value changes in its bits. A repeated pass may start at the first
  wavefront that reads a changed face; whether it does is the builder's, by measurement.
- **Diffusion** stays explicit: the old values of the halo travel with the first exchange of
  the step.
- **Booking** (the boundary faces, the continuity and the region amounts) is summed per fixed
  chunk as below.

### Determinism across cards

- Every sum whose terms are spread over cards is taken in a shape that does not depend on the
  partition: partial sums per fixed chunk of the global voxel order (or per fixed row of a ball's
  box), combined in a fixed tree on the host. A sum may instead use exact fixed point, which has
  no order. Today's reductions, whose shape depends on the grid's length, are replaced by these
  in the one-card path too, so one card and five give the same bits.

### Precision

- In single runs the face products and the cell's sums leave double precision. The planned
  route is fixed point: a face's amount over the step as a 64-bit integer in a scale fixed per
  run, so what one cell loses its neighbour gains exactly, the balance is exact by construction,
  and the sums have no order. The builder may pick another route that keeps the balance exact
  and the result independent of the partition; the single run stays within 1e-5 of the double
  run, as today.
- Double runs keep today's arithmetic and equal the CPU reference bit for bit.

### Memory

- At most 64 bytes per voxel per card in every phase, the output's levels included. The levers,
  in the order of their weight:
  - The well links of the trees mode grow with the balls' voxels: 6.7e8 links (6.2 GB) at 100
    um, about 5.4e9 at 50 um. The sweep finds them from the balls at each use, as the perfusion
    already does when the table does not fit, unless the table fits under the limit.
  - A slot stores its six neighbours' slots (24 bytes); a map from voxel to slot and back (8
    bytes) can replace them. Recomputing conductances from fractions took 43 % more time and
    stays out.
  - The output's levels (9 bytes per voxel) are made per slab and leave the card as they are
    made.
- A dropped solver still gives its memory back, and the run refuses before it allocates when a
  card would fall under 10 % free, as today.

### Output

- Each card makes the levels of its slab on the device; the writer places them in the store by
  their position, and the levels coarser than the cut alignment are made on the host from the
  finest level the cards share. The store's content does not depend on the number of cards.

### CLI, study and summary

- The run takes a list of cards (`--device cuda --gpus 0,1,2,3,4`; one card, GPU 0, by default).
  `K` and the partition axis are study inputs with automatic defaults.
- `voxel-summary` reports per card: voxels and active cells, peak and least free memory, time in
  each phase, time in exchanges; per field: the passes per step (minimum, mean, maximum). Its
  version moves on and every consumer moves with it.

## Measured first

Before the partition is built, the number of passes is counted on the CPU from the upwind graph
(no GPU needed): for set 10 beads and trees at 200 and 100 um and set 1000 trees at 100 and 50
um, for cuts along x, y and z into 2 to 5 slabs, and for `K` up to 16 blocks per card. The
count is the largest number of crossings on any flow path (cut faces, and ball links into a node
whose ball or tree reaches another card), plus one, and the cells each repeated pass would
revisit. If set 1000 at 50 um needs more than 8 passes on the best axis, the
build stops for a ruling on the partition (for example cutting along the drainage basins of the
venous tree instead of straight slabs). The table goes into the docs.

## Validation and gates

Correctness (CPU reference in CI, CUDA on hu-gpu):

- The partitioned CPU reference equals the unpartitioned one bit for bit, for 2 to 5 slabs and
  `K` blocks, on set 10 beads and trees at 400 um, in double.
- On hu-gpu, 2 to 5 cards equal one card bit for bit: in single on set 10 beads and trees at
  200 and 100 um and on set 1000 trees at 100 um; in double on set 10 beads and trees at 400 and
  200 um (double at 100 um does not fit one card). One card equals the CPU in double.
- The perfusion on several cards gives the one-card pressures' hash.
- Fixed point (or its replacement): the balance closes exactly in single; single stays within
  1e-5 of double; the existing transport tests (positivity, maximum principle, constants kept,
  time order) pass.
- The store written by 1 and 5 cards is the same.

Performance (hu-gpu, all five cards idle, single, 300 s in 1200 steps):

- **Gate:** set 1000 trees at 50 um on five cards in at most 10 minutes end to end, every card
  at least 10 % free.
- **Gate:** at most 64 bytes per voxel per card in every phase, measured, on that run and on set
  1000 trees at 100 um.
- Reported: set 1000 trees at 100 um on 1 to 5 cards (strong scaling); the speed plan's carried
  targets on one card (goal 5), each a target, and a miss recorded with its measured cause.

## Settled by the designer (open to the user's correction)

- Slabs along one axis, not a 2D or 3D tiling: one or two neighbours per card, the simplest
  exchange, and the box is 5 times longer in x and y than in z.
- Bit-for-bit equality across card counts as a gate, which forces partition-independent sums
  everywhere, the one-card path included.
- Fixed point as the planned route off double precision.
- The default stays one card, GPU 0; all five are taken only when the run asks for them.
- The 10-minute gate is an estimate: per card 3.2e8 voxels (1.6 times today's set 1000) and
  about twice today's wavefronts per pass, at 2 to 3 passes. The pass measurement comes first
  and may move it, by ruling.

## Left to the builder

- The exchange's buffers, streams and threads; whether repeated passes restart at the first
  changed wavefront.
- The perfusion's precision split under its tolerance, and the coarse-level threshold.
- The fixed-point scale, or a replacement route that meets the precision requirements.
- How the neighbour slots are replaced, and whether the sweep stores the well links or walks the
  balls, per case, by measurement under the memory limit.
- Task order and PR split.
