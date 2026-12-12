# The voxel engine's vessel trees as pure delays: design

Date: 2026-12-12. Status: design, ordered to be built by the user. Base: main aa99423a. Items
marked **(call)** are Claude's calls, each with its reason, made for the user and open to
correction.

Inputs:

- the vascular transport spike (`/datam2/workspaces/slidesim-vascular-spike/report.md`; the 1D
  plug-flow prototype on the local branch `spike/vascular-1d`, c72c07c2,
  `crates/voxel/src/transport/spike1d.rs` and `crates/voxel/examples/vascular_1d.rs`);
- the speed and streaming proposal
  (`/datam2/worktrees/slidesim-proposal/docs/superpowers/specs/2026-12-11-voxel-speed-and-streaming-proposal.md`,
  "The vessels as 1D plug flow", approach T2);
- the liver-at-scale studies (`/datam2/workspaces/slidesim-liver-scale/prior-art.md` item 2,
  "Vascular trees as transit-time kernels", and `architectures.md` A1, "Liver = vascular graph
  (1D plug flow) + independent lobule units");
- `docs/methods/voxel/{transport,perfusion,observation,gadoxetate,geometry,store}.md` and the
  tree code in `crates/voxel/src/transport`, `crates/voxel/kernels/{sweep,plan}.cu`,
  `crates/voxel/src/{graph,wells}.rs`, `crates/voxel/src/observe`, `crates/voxel/src/run`;
- new measurements for this design (section "Measurements"), on hu-gpu, 2026-12-12.

## Intent

Today's trees mode carries a field along the vessel pieces of A, P, V (and B in the bile phase)
by the implicit upwind sweep: every piece is a cell of the sweep, the trees' wavefronts are part
of each step (with the trees apart since #90: the A and P nodes' wavefronts before the tissue's,
the V and B nodes' after), and each terminal exchanges with the tissue through its well, the
links to the voxels of its ball. Along the trees the model is advection alone (no diffusion in
the lumen, no Taylor dispersion), so plug flow is the trees' own exact solution: the value
leaving a piece is its inlet's value delayed by the transit time \(\tau = \sum S/Q\) along the
path. The swept pieces act as mixing tanks instead and smear an arrival with a spread of about
\(\sqrt{\Delta t\,\tau}\), a time-step error, not physics (median 1.1 s on a median transit of
4.6 s, set 1000).

This design replaces the tree transport with exact delays. Arterial and portal trees carry their
roots' inflow to their terminals, the venous tree (and the biliary tree) carries what its
terminals collect from the tissue to its root, each with the plug-flow delay of the path. The
wells and balls stay as the coupling to the tissue.

## The controller's rulings (decided)

1. **Delays replace the tree transport.** The value at a tree's outlet is its inlet's signal
   delayed by \(\tau = \sum S/Q\) along the path. A and P: inlet (root) to terminals. V and B:
   the outflow collected from the tissue's sinks (the terminals' balls) to the outlet (root).
   The coupling to the tissue (wells and balls at the terminals) stays as today unless the
   design shows a reason (it does not; see "The coupling to the tissue").
2. **Determinism and exactness, as the repo demands.** Fixed-point amounts in single, exact
   balance with the amount in transit inside the trees counted in it, the same bits on the CPU
   and CUDA (in double), on any threads, cards and blocks, no float atomics.
3. **Delays that are not whole steps need a rule**, decided from measured error, the balance
   exact (section "The sub-step rule").
4. **Where the trees live** (CPU or GPU) is decided with numbers for 10k and 400k terminals and K
   fields (section "Where the trees live").
5. **Other projects on the same kernels**: the batched one-pass transport
   (`/datam2/worktrees/slidesim-batched`, being designed, implemented first), the DRIVEN cell
   coupling (`/datam2/worktrees/slidesim-coupling`, design 402dabfb, built on the batched
   transport), the scale track (its Task 9 levers moved into the batched project). The delay
   trees remove `tree_wavefronts` and the trees' part of the chain (section "Other projects:
   files and order").
6. **Lobule units later (architecture A1)**: the interface from a terminal's delayed signal to
   what it feeds serves lobule units without redesign (section "The interface to what the trees
   feed").
7. **No backwards-compatible path.** The tree PDE is replaced, not kept as an option. Nothing the
   delays cannot do needs it (section "What the PDE did that the delays must also do").
8. **Gates**: all tests on hu-gpu; benchmarks and long runs on hu-hpc GPUs through Slurm;
   comparison with today's trees mode on the shipped tree studies (set 10, set 1000, the bile
   study): outflow curves, totals, run times; accepted numbers from the spike's measurements
   (section "Gates and accepted numbers").
9. **(decided, Ruling T-a) The trees-mode gates of the batched transport for K > 1 are this
   project's.** The batched project runs its many-field gates in the beads mode as interim gates
   (its Ruling B-d); their trees-mode versions are gated here, once the delay trees are on the
   batched transport: set 1000 trees at 100 um at K = 8 on an hu-hpc 80 GB card through Slurm,
   the sweep per field at most 1/3 of K = 1's; set 10 trees at 200 um at K = 40, the sweep per
   field within the batched project's threshold at 200 um (at most 1/10 of K = 1's); the
   draining trees' per-field rings count in the memory rule and in these gates' measured peak.
   Reason: otherwise no trees-mode gate for K > 1 exists. Cost: one Slurm phase and the
   trees-mode pins for K > 1.

## Goals

1. **Exact plug flow in every tree**, on the CPU and on CUDA devices, in double and in single.
2. **One sweep of the tissue alone.** The step sweeps the tissue's wavefronts; the trees take no
   wavefront. The chain order, its link-carrying kernels and `tree_wavefronts` go.
3. **Exact balance.** In single the fixed-point balance is exactly 0 after every step, the
   trees' content included; in double it closes to rounding (1e-12 in the tests).
4. **The same bits everywhere**: CPU and CUDA in double, the single emulation and the device,
   any threads, one card and several, as today.
5. **Faster per simulated second**: the trees' launches leave the step, and the step's error
   falls enough for a larger `time.dt` (section "Gates and accepted numbers").
6. **The interface to lobule units**: a terminal's feed and collection are a documented,
   per-terminal, per-step contract that wells serve today and lobule units can serve later.

## Non-goals

- Dispersion in the vessels (Taylor or other). The model has none today and this design adds
  none; it leaves the hook (n-tap kernels) and asks the user (open question 1).
- Lobule units, templates or time-shift reuse (A1 itself). Only the interface they need.
- Changes to the perfusion, the wells' geometry, the link table or the bins, the tissue's
  upwind scheme or its implicit diffusion.
- Several fields in one sweep: the batched project's. This design lays its arrays out for it.

## What today's trees mode does

- **Cells.** `TransportPlan` holds the tissue cells, then one cell per vessel piece (node), the
  edges between pieces as faces, the roots as boundary faces, the well links found from the
  balls (`transport/plan.rs`, `transport/wells.rs`).
- **The order.** With the trees apart (`TreesApart`, `transport/order.rs`; on the device
  `depths_apart` and `apart_levels` in `plan.cu`): the A and P nodes' wavefronts, the tissue's,
  then the V and B nodes'. Where a tissue cell drains into an A or P terminal or a V or B
  terminal feeds tissue, the plan keeps everything in one chain with the links on it (`chain`,
  `wavefront_chain`, `wavefront_table`, `wavefront_walked`).
- **A step on the device** (`gpu.rs`, `sweep.cu`): `tree_wavefronts` for the A and P nodes (up
  to 256 wavefronts a launch); the pass before the tissue (`links_before_table` or `_bins`: each
  tissue cell's in-flows from its wells' nodes; in single the links' units taken from the nodes'
  amounts by integer atomics combined within the warp); the tissue's `wavefront` kernel, which has
  no link code; the pass after the tissue (`links_after_*` in single, `balls_after` in double:
  each V or B terminal's in-flow from its ball); `tree_wavefronts` for the V and B nodes, each
  adding its ball's sums after its edges (`node_balls`).
- **Cost.** Set 1000 trees at 100 um, single, table, RTX 4090: the step is 89.2 ms; the trees'
  3973 wavefronts take 17 launches and 6.7 ms of it (46fd1adc, tag `measured/scale-pr2-trees`).
  The trees' own arithmetic is negligible. The chain fallback's kernels carry 174 to 192
  registers.
- **Readers of the nodes.** `Transport::nodes()` feeds the store's `vessels/<field>` through
  `VesselRows` (`run/steps.rs`); the observation's lumen map takes the storage-weighted mean of
  each voxel's group of pieces (`observe/lumen.rs`, `observe.cu`); `Amounts::lumen` is
  \(\sum S_n u_n\).

## Measurements

### The sub-step rule: rounding against linear interpolation

The spike's example at c72c07c2, run on hu-gpu (4 threads per run), 1 mM bolus for 20 s at the A
and P roots, 1000 um, 60 s, set 10 (`vessels_10_ged_trees.study.json`) and set 1000 (its vessels
swapped by `derive_study.py --vessels`, the calibrated perfusion). Error: the largest difference of
the tissue amount from a plug-flow run at 1/32 of the step, in % of its peak (the spike's
`acc.py`), and the L1 of the cells' difference over the same peak. "Linear" interpolates between
two step samples (the spike's default, its report's numbers reproduced to the digit), "rounded"
rounds the delay to whole steps (`--whole-steps`, its fine reference rounded too):

| Case | dt (s) | Today: amount, L1 | Plug, linear: amount, L1 | Plug, rounded: amount, L1 |
| --- | --- | --- | --- | --- |
| set 10 | 0.25 | 1.63, 4.31 | **0.41, 2.22** | 0.42, 2.27 |
| set 10 | 0.5 | 2.80, 6.94 | **0.86, 4.34** | 1.00, 4.41 |
| set 10 | 1 | 4.39, 10.92 | **1.76, 7.85** | 2.74, 8.22 |
| set 1000 | 0.25 | 1.91, 2.15 | **0.52, 0.58** | 0.53, 0.61 |
| set 1000 | 0.5 | 3.23, 3.55 | **1.11, 1.22** | 1.12, 1.27 |
| set 1000 | 1 | 5.55, 5.87 | 2.27, 2.47 | 2.23, 2.50 |

With 1000 terminals per tree the rounding errors of the terminals average out; with set 10's 11
per tree they do not, and rounding costs 16 % more at 0.5 s and 56 % more at 1 s. Linear
interpolation is never worse than rounding by more than the noise (set 1000 at 1 s: 2.27 against
2.23).

The spike's shipped infusions (0.5 mM, 1000 um, 300 s): plug flow differs from today by 1.0 to
1.3 % of the plateau at 2 to 5 s, 0.4 % at 15 s, under 0.06 % from 30 s.

### The delays of every tree

A throwaway example over the spike's `spike1d::upwind_of` (CPU, double, the bile study
`vessels_10_ged_trees_bile.study.json` on sets 10, 1000 and 10000, 1000 um): per tree the
plug-flow delay from the root to each A or P outlet terminal, and from each V or B inlet terminal
to the root; the pieces on each path; the ring slots \(\lfloor \tau/\Delta t \rfloor + 2\):

| Set, tree | Terminals | \(\tau\) min, median, max (s) | Pieces per path, median (max) | Ring slots at 0.25 s | at 0.5 s |
| --- | --- | --- | --- | --- | --- |
| 10, A | 11 | 0.61, 3.54, 5.30 | 111 (159) | 23 (one ring) | 12 |
| 10, P | 11 | 0.64, 2.39, 4.26 | 99 (177) | 19 (one ring) | 10 |
| 10, V | 11 | 0.21, 2.57, 3.16 | 103 (129) | 105 (9.5 a terminal) | 61 |
| 10, B | 11 | 4.20, 19.9, 28.7 | 124 (182) | 739 (67 a terminal) | 377 |
| 1000, A | 1001 | 0.44, 5.59, 10.8 | 127 (213) | 45 | 23 |
| 1000, P | 1001 | 0.57, 3.95, 10.5 | 147 (250) | 43 | 22 |
| 1000, V | 1001 | 0.41, 3.48, 6.83 | 136 (211) | 15 213 (15.2) | 8350 |
| 1000, B | 1001 | 2.31, 32.6, 158 | 145 (235) | 148 336 (148) | 74 915 |
| 10000, A | 10 001 | 0.60, 6.72, 13.3 | 162 (262) | 55 | 28 |
| 10000, P | 10 001 | 0.56, 4.68, 9.48 | 182 (286) | 39 | 20 |
| 10000, V | 10 001 | 0.27, 4.20, 9.25 | 166 (301) | 182 610 (18.3) | 98 827 |
| 10000, B | 10 001 | 2.51, 46.1, 709 | 180 (283) | 2 243 541 (224) | 1 129 296 |

No terminal of A or P drains the tissue and no V terminal feeds it on any set. Set 10000's B tree
has 1723 terminals whose balls are partly fed by their node (a draining tree's terminal feeding
tissue): today that keeps the bile phase on the chain; here it is a lagged route (below). Every V
and B node has one downwind node: the draining trees converge.

### Device against host: a micro-benchmark

`delaybench.cu` (throwaway, hu-gpu GPU 1, RTX 4090, CUDA 13, 2000 launches back to back; the host
loop on `taskset -c 0-31`): per step the outlets of the inflow trees (two taps of a shared root
ring, the exact integer split, the value), and the inlets of a draining tree (a write into the
terminal's ring of 64 slots, two taps, a fixed-tree sum over the terminals). "PCIe" is what a
tree kept on the host would copy per step: the outlets' values and units down, the inlets' units
up (pinned buffers).

| Terminals | Fields K | Device (ms) | Host, 1 thread (ms) | Host, 32 threads (ms) | PCIe (ms, MB) |
| --- | --- | --- | --- | --- | --- |
| 10 000 | 1 | 0.007 | 0.18 | 1.67 | 0.023, 0.2 |
| 10 000 | 16 | 0.010 | 2.91 | 1.83 | 0.14, 3.2 |
| 400 000 | 1 | 0.111 | 6.85 | 1.98 | 0.33, 8 |
| 400 000 | 4 | 0.170 | 41.9 | 3.09 | 1.22, 32 |
| 400 000 | 16 | 0.359 | 116 | 6.22 | 4.86, 128 |

The 32-thread figures include spawning the threads each step (about 1.5 ms); a pool would take
less, the copies and two host round trips per step would stay.

## Approaches

| | What | Accuracy | Memory | Cost per step | Fit |
| --- | --- | --- | --- | --- | --- |
| **Routes with shared inlet rings (pick)** | Each tree's inlets (roots, draining terminals) keep a ring of their per-step packets; each route (inlet to outlet) reads its two taps at its delay; a packet is split among the inlet's routes and between the two taps in integers that sum to it | Exact plug flow, one linear interpolation per route | O(\(\tau_{\max}/\Delta t\)) per inflow root; \(\sum_t \tau_t/\Delta t\) for draining trees | one thread per route and field | Exact balance by construction; any orientation of flow; the A1 interface is the route table |
| Ring buffer per terminal | Each terminal keeps its own ring of its arriving signal | Exact | \(\sum_t \tau_t/\Delta t\) for every tree, A and P included | as the pick | A special case of the pick that wastes memory on the inflow trees |
| Per-edge queues | Each piece keeps a queue of packets and hands them on after its own \(S/Q\) | The sub-step split compounds per piece: 100 to 300 pieces a path give a spread of up to \(\sqrt{300}/2\,\Delta t\), 2.2 s at 0.25 s, worse than today's 1.1 s; exact only with time-stamped packets, which is the pick by another name | \(\sum_n S_n/(Q_n \Delta t)\), the least | one thread per piece, sequential along paths | Rejected: accuracy |
| Convolution with transit-time kernels | Each outlet is a sum over inlets of a kernel times the inlet's history | Exact for any kernel | taps times routes | taps per route | The pick is this with a 2-tap kernel; longer kernels (dispersion) are a data change of it, not a new design |
| Keep today's PDE | Trees as cells of the sweep | Smears arrivals (the table above) | nodes as cells | 6.7 ms on set 1000; the chain fallback's heavy kernels | Rejected by ruling 7 |

**(call) The pick: routes with shared inlet rings and two-tap delays.** Reasons: it is the exact
plug flow of the model; the inflow trees, the large majority of the routes, need one ring per root
and field (55 slots at most measured) instead of one per terminal; the same code serves both
directions of flow and every mixed case (drains into A or P, feeding V or B terminals); its
balance is exact in integers by construction; and its route table is the transit-time kernel
table that A1 needs.

## Design

### Terms

- **Inlet**: where a field enters a tree, with a history of per-step packets. A root with inflow
  (A and P roots; any root into which blood flows), or a terminal whose ball drains tissue into
  its node (V and B terminals; an A or P terminal into which tissue drains).
- **Outlet**: where a field leaves a tree. A terminal with links out into the tissue (A and P
  terminals; a V or B terminal whose node feeds tissue), or a root with outflow (V and B roots;
  any root out of which blood flows).
- **Packet**: what an inlet takes in during one step \([t_s, t_{s+1}]\): an amount (in single an
  `i64` of the fixed point's units, in double an `f64` in mM um^3) and the value it carries (the
  inflow concentration at \(t_{s+1}\) at a root, the collected concentration at a terminal).
- **Route** \(r\): the unique path in the tree (the trees stay trees, `graph.rs`) from an inlet
  to an outlet along the flow. Its **share** \(w_r\), the fraction of the inlet's flow that
  reaches the outlet (the product of the out-flow fractions at each piece on the path), and its
  **delay** \(\tau_r = \sum_{n \in \text{path}} S_n / q_n\), with \(q_n\) the piece's in-flow.
  The shares of an inlet's routes sum to 1.
- **Tap**: with \(\tau_r = (d_r + f_r)\,\Delta t\), \(d_r\) whole steps and \(f_r \in [0, 1)\),
  the route delivers a packet in two parts, \(1 - f_r\) of it \(d_r\) steps after it entered and
  \(f_r\) one step later.
- **Lagged route**: a route from a tissue inlet to a tissue outlet whose delay is below one step,
  taken at one step (below).

### The routes of a tree

The routes are built once per run and phase, on the host, from each piece's flows in double:
its edges', its roots', and its ball's in-flow and out-flow sums (the shape of every ball sum).
The CPU has them from its plan; a CUDA device has them from its build of the flows (`node_rows`
computes the balls' sums today) and copies down 32 bytes a piece. **(call)** Build on the host
from double flows in every precision. Reasons: the table is small (one route per terminal in
every shipped case), its build is sequential depth-first work, and one table for single and
double makes the two precisions take the same delays and shares.

1. **Orientation.** Each edge, root and well link is oriented by the sign of its flow, as the
   upwind graph orients it today. A piece without in-flow along the tree (a dead end, or a piece
   no flow reaches) belongs to no route and keeps the field's initial value.
2. **Traversal.** From each inlet, a depth-first walk along the flow, which is a tree because the
   graph is one: at each piece the walk descends into each edge out of it with the share of the
   piece's out-flows that edge carries, and ends a route at each outlet (a well with links out, a
   root with outflow). The walk visits each piece's out-edges in the order of the edges, so the
   routes of an inlet come in a fixed depth-first order.
3. **Delays.** \(\tau_r\) accumulates \(S_n / q_n\) piece by piece, the outlet's own piece
   included (the value leaving a piece is the value at its outflow end, as today's cell value).
4. **Contiguity.** In depth-first order the routes through any piece are one contiguous range of
   the inlet's routes. For the converging trees (V, B) the inlets themselves are ordered
   depth-first from the root, so the inlets upstream of any piece are one contiguous range. Each
   piece keeps its ranges and its delay offset (below), which is what makes the pieces' amounts
   cheap and exact.
5. **Shares in fixed point.** Each inlet's routes take 64-bit prefix weights \(P_r\), the
   cumulative shares in depth-first order times \(2^{64}\) (the double sum rounded once, the last
   one the whole). A packet \(X\) is split as
   \(X_r = \lfloor X P_r / 2^{64} \rfloor - \lfloor X P_{r-1} / 2^{64} \rfloor\) (a 64 by 64 bit
   high product, on the magnitude with the packet's sign), so the parts sum to \(X\) exactly and
   each route computes its own part without the others. A piece's part of a packet over its range
   \([lo, hi)\) is \(\lfloor X P_{hi-1}/2^{64} \rfloor - \lfloor X P_{lo-1}/2^{64} \rfloor\),
   one subtraction. In double the part is \(X w_r\).
6. **Lagged routes.** A route from a tissue inlet to a tissue outlet would need, at a delay below
   one step, the tissue's new values of the same step: a cycle that today's chain solves
   implicitly. Such a route takes \(\tau_r = \max(\tau_r, \Delta t)\): its packet arrives in the
   next step at the earliest. **(call)** Reasons: it keeps one order (the tissue swept once,
   alone) for every study, so the chain fallback and its kernels go; the amount stays exact (the
   delay moves, the packet does not); the error is at most one step on those routes alone; no
   shipped blood study has such a route, and the one measured case (set 10000's B tree at 1000 um,
   1723 terminals) is a bile terminal's ball fed by its own node, where a one-step lag of a few
   seconds' transit is within the step's own error. The summary counts them (`lagged`).

### The sub-step rule

**(call) Linear interpolation in time, as two taps with an exact integer split.** Reasons: it is
never measurably worse than rounding and clearly better with few terminals (set 10 at 1 s: 1.76 %
against 2.74 %); it keeps the mean delay of every route exact (rounding biases each terminal by up
to half a step); its own spread is at most \(\Delta t/2\) (variance \(f(1-f)\,\Delta t^2\)),
against today's \(\sqrt{\Delta t\,\tau}\); and its balance is as exact as rounding's.

- **Values.** The value an outlet's links carry in step \(s\) is the inlet's value at
  \(t_{s+1} - \tau_r\), linear between the packets' end values:
  \(c = c_{s-d} + f\,(c_{s-d-1} - c_{s-d})\) for equal steps, in the precision's type, no fused
  multiply-add. This increment form keeps a constant inflow's value to the bit, as the sweep's
  increment form does.
- **Amounts.** Packet \(j\)'s part \(X_r\) is delivered by a cumulative fraction of time: by the
  time \(T\), \(\lfloor X_r\,\varphi_j(T) \rfloor\) of it has left, with
  \(\varphi_j(T) = \text{clamp}((T - \tau_r - t_j)/h_j, 0, 1)\) in 32-bit fixed point (computed
  in double, rounded down, exactly 1 once \(T - \tau_r \ge t_{j+1}\)). A step delivers the
  difference of two such floors per packet it overlaps, so every packet leaves exactly once,
  whole. For equal steps this is \(X_r - \lfloor X_r F \rfloor\) of packet \(s - d\) and
  \(\lfloor X_r F \rfloor\) of packet \(s - d - 1\), \(F = f\, 2^{32}\).
- **Unequal steps.** A run shortens the step before an output or a curve time that \(\Delta t\)
  does not divide. Each inlet's ring keeps its packets' end times (one ring of times per run), the
  value is the same linear interpolation in time, and the amounts the same cumulative fractions,
  which may then cover more than two packets; with equal steps it is the two taps. The ring's
  length is set from the run's schedule of steps, known before the first (the outputs and the
  curve times).
- **Dispersion later.** An n-tap kernel with integer weights summing to \(2^{32}\) is the same
  split with more cut points. Not built (non-goal, open question 1).

### The step

Per step \(s\), per field (per K fields once the batched project has landed), on the device or
the CPU:

1. **Inlet packets of the roots.** Each root with inflow writes its packet into its ring's slot
   for \(s\): today's booking of the root face, \(\text{rint}(k\, Q\, c_{in}(t_{s+1}))\) units in
   single (\(k = \Delta t\, 2^e\)), \(\Delta t\, Q\, c_{in}(t_{s+1})\) in double, and the value
   \(c_{in}(t_{s+1})\). The root's inflow total books the same packet, as today.
2. **Outlets.** Each outlet terminal sums its routes' deliveries (one route in every shipped
   case) into its `units` and computes its `value`, and clears its `taken`. A lagged route reads
   slots up to \(s - 1\) only.
3. **The pass before the tissue**, as today, but each link reads its well's outlet `value`
   instead of its node's new value, and in single adds its units \(\text{rint}(k\,q\,c)\) to the
   well's `taken` (the integer atomics combined within the warp, now on a per-well counter
   instead of the node's amount).
4. **The tissue's wavefronts**, `wavefront` without link code, as today. Nothing else.
5. **The pass after the tissue**, as today, but each link out of a tissue cell adds its units at
   the cell's new value to its well's **inlet slot** for \(s\) (single: the same integer atomics;
   double: `balls_after`'s ball sums in the fixed tree, the inlet packet \(\Delta t \sum q u'\)).
6. **The trees' booking.** Per outlet terminal, the mismatch between what the tree handed over
   and what the links took (`units - taken` in single; in double the delivered amount less
   \(\sum \Delta t\, q\, c\) over the links) is the trees' continuity amount, added to the
   transport's continuity slots: it is the terminal's continuity residual \(d_n c\) of today plus
   the rounding of the links, and booking it keeps the trees' content the pending packets exactly.
   Each root outlet gathers its routes' deliveries (a fixed-tree sum over its routes in
   depth-first order: all of a V tree's terminals) and books them as the root's outflow. The
   trees' content counter (an `i128` per tree and field) adds the inlets' packets and subtracts
   the outlets' deliveries.

The step launches two or three small kernels where today it launches 17 of `tree_wavefronts`
(set 1000): the roots' packets and the outlets (1 and 2) in one, the booking (6), and where a
tree's root gathers many routes a second level of its fixed-tree sum.

### Fixed point and exact balance

The fixed point is today's: an `i64` of \(2^{-e}\) mM um^3 per amount, \(e\) chosen per field from
its bounds. The trees add:

- the inlets' packets (`i64` per slot), which are boundary amounts (roots) or the links' units
  (terminals), the same integers the books and the tissue already move;
- the split of a packet into routes and taps, floors of 128-bit products whose parts sum to the
  packet: no unit is made or lost;
- the outlets' `taken` and the mismatch, integers booked as continuity.

So, with \(C\) the trees' content counters (the packets in transit, never negative),

\[
\text{tissue} + C - \text{amount}(0) - \text{inflow} + \text{outflow} - \text{continuity} -
\text{exchanged} = 0
\]

exactly after every step. The bound of the fixed point gains the trees' content: \(\sum S\,
c_{\max}\) over the lumen counts as today (the lumen's volume is the trees' content at
\(c_{\max}\)), and a packet is at most \(k\, Q\, c_{\max}\), already within the per-step bound.
The overflow word covers the outlets' and inlets' integers as it covers the cells'.

At time 0 every route's history before 0 holds the field's initial value: the ring's slots before
the first step hold the packets \(\text{rint}(k\,Q\,c_0)\) of the initial value, and \(C(0)\) is
the pieces' content of them; a piece on no route holds \(\text{rint}(2^e S_n c_0)\), a constant
of the books.

In double the same formulas run on `f64` amounts, the split a product by the route's share, the
counters compensated sums: the balance closes to rounding.

### Where the trees live

**(call) On the device that runs the tissue; on the host for the CPU's runs.** Reasons, from the
micro-benchmark above: the trees' work per step on an RTX 4090 is 0.01 ms at 10 000 terminals and
0.36 ms at 400 000 terminals with 16 fields, under 0.5 % of today's 89 ms step; on the host it is
0.2 to 116 ms on one thread, and a tree there would copy 0.2 to 128 MB per step and break the
step's graph with two host round trips (the outlets' values before the pass before the tissue,
the inlets' units after the pass after it). The prior-art sketch put the trees on the CPU for a
template architecture run over a whole time horizon; for a step-coupled engine the device wins.
The host keeps the route build and the CPU reference.

### Data structures and memory

All arrays are structures of arrays, fields interleaved last (`[i][K]`) as the batched project
lays out the cells.

| What | Per | Bytes | Shared by the K fields |
| --- | --- | --- | --- |
| Route: inlet, outlet (u32 each), delay \(d\) (u32) and \(f\) (u32), prefix weight (u64), share (f64), delay \(\tau\) (f64) | route | 40 | yes |
| Inlet: kind and index (root or well), ring offset (u64), ring length (u32) | inlet | 16 | yes |
| Outlet: kind and index, route range (2 u32) | outlet | 16 | yes |
| Piece: storage (f64), own transit (f64), delay offset (f64), route range (2 u32) | piece | 32 | yes |
| Time ring: end time and length of each step | ring slot | 16 | yes |
| Inlet ring: units (i64 single, f64 double) | ring slot | 8 | no |
| Inlet ring: value (REAL), for inlets with routes to tissue outlets (roots, drains) | ring slot | 4 or 8 | no |
| Outlet: value (REAL), units and taken (i64) | outlet | 20 or 24 | no |
| Content counter (i128) and the outlets' booking | tree | 16 | no |

The rings, per field, single, at 0.25 s, from the measured delays (400 000 terminals per tree
extrapolated from set 10000 by 40; delays grow with the depth of a tree, so a lower bound):

| | Set 10 | Set 1000 | Set 10000 | 400 000 terminals |
| --- | --- | --- | --- | --- |
| A and P root rings | 42 slots, 0.5 kB | 88, 1 kB | 94, 1.1 kB | about 100, 1.2 kB |
| V terminal rings | 105, 0.8 kB | 15 213, 122 kB | 182 610, 1.5 MB | 7.3e6, 58 MB |
| B terminal rings (bile field) | 739, 5.9 kB | 148 336, 1.2 MB | 2 243 541, 18 MB | 9.0e7, 0.72 GB |
| DRIVEN's window (20 more slots per draining terminal at a split step of 5 s) | 3.5 kB | 0.32 MB | 3.2 MB | 128 MB |
| Routes (static, all trees) | 1.8 kB | 160 kB | 1.6 MB | 64 MB |
| Pieces at 100 um (static) | 0.35 MB (11 067) | 5.7 MB (179 449) | 27 MB (841 515) | scales with the pieces |

At 0.5 s the rings halve. Against today: every piece stops being a slot of the sweep (its value,
next value, amount, storage, row and links, and the per-node `E` of single), and the trees'
wavefronts leave the step's graph (some 7 kB a launch). On set 10000 at 100 um the blood's trees
take under 0.2 bytes per voxel, below what the nodes take as slots today; the 64-byte rule holds
with room. The bile's B rings at 400 000 terminals are the largest item (0.72 GB per bile field);
should they bind, the draining trees' history can live in host memory, copied up asynchronously
per step, since only the root's outflow (booked at curve times) and the pieces' amounts (at curve
and output times) read it (a lever, not built).

**(decided, Ruling T-a) The rings count in the memory rule.** The batched transport's rule
(its Ruling B-a: \(40 + 16\,F + s_m F_D\) bytes per voxel in single for one advective phase) has
no term for the trees. The draining trees' rings are per field, so they count in its per-field
term: the early check adds each batch's ring bytes (the slots of every draining inlet times 8
bytes, times its lanes, the outlets' 20 bytes a lane besides) to the need it tests, and the
measured peak of every gate includes them. On the shipped sets they are far below a byte per
voxel (set 1000 at 100 um, K = 8: about 1 MB against 1.8e8 voxels), so the rule's 16 bytes per
field keep them with room; a study whose rings would break the rule is refused by the early
check, naming the fields and the ring bytes.

### The ring lengths

- A root ring: \(\lfloor \tau_{\max}/h_{\min} \rfloor + 2\) slots over its routes, \(h_{\min}\) the
  shortest step of the run's schedule.
- A terminal inlet's ring: \(\lfloor \tau_{\text{inlet}}/h_{\min} \rfloor + 2\), its longest route,
  plus, under DRIVEN, \(m - 1\) slots for the steps of a split step: a pass restored to \(t_0\)
  rewrites the slots of steps \(s_0 \ldots s_0 + m - 1\), and the routes still read slots back to
  \(s_0 - d - 1\), which the ring must not have overwritten.

A root ring needs no such room: its packets are a function of the inflow table, rewritten with the
same bits by a repeated pass.

### The coupling to the tissue

The wells and balls stay as they are: the link table or the bins, the link flags per group of 32
slots, the pass before the tissue and the pass after it, their shapes of sums and their integer
atomics. Only their other end moves, from a node's slot to the well's outlet arrays (before) and
inlet slot (after). Reason to keep them: the ball is the model's stand-in for the territory of the
unresolved vessels below a terminal (`perfusion.md`, "Trees mode: terminals as wells"), it is
independent of how the trees carry the field, and the two passes are already off the chain and
measured (#90).

### The interface to what the trees feed

The contract between the trees and their consumers is per terminal, per step and per field:

- **Feed** (an outlet terminal to its consumer): `value` (REAL, the concentration the consumer's
  in-flows carry in the step), `units` (the amount the tree hands over: `i64` in single, `f64` in
  double) and the terminal's flow \(Q\); the consumer returns `taken`, what its in-flows took; the
  trees book `units - taken` as continuity.
- **Collect** (a consumer to an inlet terminal): the amount it hands into the tree in the step,
  written to the inlet's slot for \(s\) (in single an integer sum in any order).
- **Routes**: `trees::Routes` exposes each route's inlet, outlet, share, flow and \(\tau\).

Today's consumer is the well: the pass before the tissue reads Feed, the pass after it writes
Collect. A lobule unit of A1 is another consumer of the same arrays: its portal inflow boundary
takes the Feed of its A and P terminals (the value as its inflow concentration, the units
booked), its central veins write the Collect of its V terminal. A unit run over a whole time
horizon (a template) reads the inlet's history directly: the root's history is a function of its
inflow, so the template's input is \(c_{in}(t - \tau_r)\) at the route's delay, and the classes
of A1 group terminals by the route table's \(Q\), shares and \(\tau\). An inlet fed by something
other than a root's table or a ball (a coarser run feeding a window's cut ends, a systemic
recirculation) writes its packets the same way. **(call)** The trees get their own module,
`crate::trees`, beside `crate::transport`, not inside it. Reason: the transport is one consumer,
lobule units are the next, and the trees' routes are an organ-level structure.

### The pieces' values: the store and the observation

The store's `vessels/<field>` and the observation's lumen read one value per piece. **(call)** A
piece's value becomes its mean concentration, its content over its storage, \(m_n / S_n\), where
today it is the value at its outflow end. Reason: the lumen map weighs pieces by storage to make
amounts (`region.<r>.<id>.amount.lumen`, the MRI's lumen term), and with the mean the pieces'
amounts tile the trees' content exactly.

- **The content of a piece** is the part of each route's pending packets whose age lies in the
  piece's window \([a_r(n), a_r(n) + S_n/q_n)\), \(a_r(n)\) the route's delay to the piece's
  inflow end. The windows of a route's pieces tile \([0, \tau_r)\), and each cut is a floor of
  the cumulative fraction of the packets (the same floors as the delivery), so the pieces'
  amounts sum to the counter \(C\) exactly in single and to rounding in double.
- **Inflow trees.** All routes through a piece share its window (they share the inlet), so its
  content is the piece's range part of each packet in the window: O(window) work per piece, one
  subtraction of two prefix floors per packet.
- **Draining trees.** The routes through a piece share its outlet: route \(r\)'s window starts
  at \(\tau_r - T_n\), \(T_n\) the piece's delay to the root from its inflow end. Its content is a
  gather over its contiguous range of inlets: \(\sum_t \text{path}(t)\) work per tree (1.6e6 on
  set 10000 at 1000 um, about 1e7 at 100 um), a thread per piece, fixed order, no atomics.
- **When.** At curve and output times only, into one buffer of piece values that the observation
  (`observe.cu`'s groups) and `Transport::nodes()` (for `VesselRows`) read as they read the
  nodes' values today. `VesselRows`, the lumen maps and the store's layout do not change.
- `Amounts::lumen` is the counter \(C\) (plus the constant of pieces on no route); the test that
  `all`'s lumen amount equals it to 1e-12 stays.

### Several cards

Each card holds the routes, the pieces and every inlet ring (tiny) and computes every outlet of
the inflow trees itself, with the same bits: an outlet depends on its inlet's packets alone, which
are the roots' (a function of the inflow tables) or the draining inlets' (gathered below). The
draining inlets' packets of a step are the sums over the cards of each ball's segments, the shape
today's venous segment sums already have (`venous_segments`, `set_venous_segments` in
`pass_loop.rs`), integers in single, segment sums in the fixed tree in double, gathered once
after the last pass. Booking stays with part 0. Consequences:

- the trees add no pass: no path crosses a cut through a tree within a step (a lagged route reads
  the step before);
- `partition::passes` counts tissue alone: \(x_v = \max_{u \to v} x_u + [\text{part}(u) \neq
  \text{part}(v)]\) over tissue faces, and the copies of every node per part go;
- the scale track's Task 12 loses its trees items (branches S and R, the in-flow sums per pass),
  and its Task 13's `VoxelPartition.trees_apart` is not added.

### DRIVEN's passes

A DRIVEN pass restores the linked fields to \(t_0\) and runs the split step again. The trees'
state at \(t_0\) is: the counters (`i128` per tree and field), the rings' head, and the outlets'
booking totals. The rings themselves need no checkpoint (the window rule above). A restored pass
with the same coefficients gives the first pass's bits, trees included.

### What goes

- The nodes as cells: their slots, storage, rows, edges as faces, roots as boundary faces, the
  per-node `E`, `node_tree` in the plan; the nodes in the device's sort, depth pass and Morton
  pass (`plan.cu`: the warp per ball node in the depth pass, `node_rows` reduced to the route
  build's sums).
- The orders apart and the chain: `TreesApart`, `SweepOrder::of_tree`, the crossing rule's node
  terms, `Partition::trees_apart`, `depths_apart`, `apart_levels`; `tree_wavefronts`,
  `node_balls`, `record_trees`; `wavefront_chain`, `wavefront_table`, `wavefront_walked` and the
  in-sweep link code they carry; the summary's `order` and `VoxelSweepOrder`.
- The well-link-against-the-pressures checks of nodes (a link's sign now makes its terminal an
  inlet or an outlet); the tissue's own cycle check stays.
- The slivers' merge stays (`geometry.md`), its reason rewritten: fewer pieces for the perfusion
  and the routes; a sliver no longer costs the transport anything (its transit adds exactly).

### What the PDE did that the delays must also do

- **Advection along the trees**: exact now (the model's own solution, ruling 1).
- **Mixing at junctions**: flow-weighted, as the PDE mixes (a merging piece's value is the
  flow-weighted mean of its in-flows'); the routes' shares do exactly that.
- **Diffusion in the vessels**: the model has none (nodes do not diffuse); none lost.
- **Dispersion**: the model has none; the PDE's spread was numerical. Lost on purpose; the hook
  for a physical kernel exists (open question 1).
- **Back-flow** (tissue draining into an A or P terminal, a V or B terminal feeding tissue): the
  PDE solved it within the step on the chain. The routes carry it exactly in amount, with the
  one-step lag where a route's delay is below a step (lagged routes). This is the one
  approximation the delays add; it touches no calibrated blood study and set 10000's bile.
- **Stagnant pieces and dead ends**: hold the initial value, as the PDE's cells without in-flow
  did.
- **Steady flow**: the routes are built per run from the steady perfusion; a run whose flows
  changed would rebuild them (none does).
- **Positivity, the maximum principle, constants**: each delivery is a convex combination of
  packets (two taps with weights \(1 - f\) and \(f\)): positivity and range hold; a constant
  inflow gives the constant to the bit (the increment form).

### Contracts and schemas

- **The summary** (`crates/contracts/src/voxel_summary.rs`). On top of the batched transport the
  summary is its `voxel-summary/3`, whose `transport_batches[]` (`VoxelTransportBatch`) carry the
  sweep's `depth` and `order`: `order` and `VoxelSweepOrder` go; `depth` is the tissue's
  wavefronts; each field's `courant` (on `VoxelTransportSummary`) is over the tissue cells; a new
  `trees` on the batch (`null` with beads and lobules; the trees are the batch's phase's) lists
  per tree its `tree` letter, `inlets`, `outlets`, `routes`, `lagged`, `tau_s` (`min`, `median`,
  `max`) and `ring_slots`. The version follows the scale design's ruling R7: in place in
  `voxel-summary/3` while no release carried it since, else `/4`; the schema is regenerated
  (`schemas/voxel-summary-3.schema.json`). Consumers move: the CLI's transport line
  (`crates/slidesim/src/main.rs`), the CLI and contract tests, the provenance record if it lists
  the order (it does not today).
- **The terminals' rows.** The batched transport makes the terminals' interface `[node][K]` rows
  of values and amounts (its Task 9). Here the nodes are no cells: the rows become the trees'
  `[outlet][K]` (value, units, taken) and `[inlet slot][K]` arrays, indexed by the well's outlet
  and inlet, with the same lane addressing and the same warp-combined integer atomics.
- **`result/3`**: no layout change. `vessels/<field>` becomes each piece's mean concentration;
  `<id>.amount.lumen` the trees' content; the region lumen amounts from the pieces' contents.
  The contract text in `docs/contracts.md` says so.
- **Study**: no key changes. **(call)** No study key to choose the PDE or the sub-step rule.
  Reason: ruling 7, and the rule is numerical, not a model choice.

### Tests

All on hu-gpu through the remote check of the worktree
(`/datam2/workspaces/slidesim-remote/remote-check.sh`), the CUDA tests one free card each.

- **Routes, by hand** (`crates/voxel/src/trees`, unit): one pipe (a front arrives at \(V/Q\),
  exactly, to the interpolation); a Y split (shares, delays, depth-first ranges); a converging
  pair; a dead end and a stagnant piece; an A terminal draining its ball (a lagged route through
  the junction to the other terminals); a V terminal feeding its ball (lagged to itself); two
  roots in one tree.
- **The split** (property tests): random packets, signs, prefix weights and fractions: the route
  parts and the taps sum to the packet; over random unequal step schedules every packet leaves
  exactly once; the cumulative fraction is 1 exactly past the packet.
- **Exact balance**: the fixed-point balance is 0 after every step, the counters never negative
  and equal to the pieces' contents to the unit: set 10 trees at 1000 and 400 um, set 1000 at
  1000 um, the bile study at 1000 um, the cells studies, the frozen references' draining
  perfusion (`tests/tree_split.rs`'s case, moved), with a DRIVEN pass restored if DRIVEN has
  landed. Double: 1e-12.
- **Bits**: CPU = CUDA in double (values, amounts, totals, piece values, counters) on set 10
  trees at 1000 and 400 um and the bile study; the device in single = `partition::emulate`; 1 and
  8 threads; one card = 2, 3 and 5 ranks and blocks (`tests/parts.rs`).
- **Physics**: positivity, range and constants at steps of 0.25, 1 and 10 s; the lagged routes'
  results within one step's shift of the chain's on the draining perfusion (measured once against
  main before the chain goes, then pinned).
- **Accuracy**: the time-error order on set 10 trees at 1000 um (1.0 +- 0.15, re-pinned); the
  spike's step study as an ignored heavy test with the accepted numbers below; the pinned extracts
  `testdata/voxels/sweep/set10_trees_1000um_*.json` re-pinned (beads unchanged).
- **Memory**: `the_sweep_takes_at_most_64_bytes_per_voxel_in_single` and the run's per-phase test
  hold with the trees' arrays; a test that the rings' lengths follow the schedule and DRIVEN's
  window.
- **Contracts**: the summary's `trees`, no `order`; the CLI's line.
- **Removed**: `tests/tree_split.rs` (its draining case moves), the device-depths-apart and
  links-off-the-chain bit tests (replaced by the above), the chain kernels' tests, the
  `VoxelSweepOrder` contract tests.

### Docs to change

- `docs/methods/voxel/transport.md`: "The equation" (plug flow along the trees), "Finite volumes"
  (the cells are the tissue's; the trees' inlets and outlets), "The upwind graph and its order"
  (tissue alone; the depth table's trees rows), "Conservation" (the trees' counters and their
  continuity), "Accuracy and the default step" (re-measured), "On the GPU" (the build without
  nodes), "The trees and the chain" rewritten as "The trees as delays" (this design's step, the
  sub-step rule with its table, the lag rule, the route build, the measurements; the history of
  the chain kept short), "Precision, balance and determinism" (the trees' fixed point), "In a
  run", "Across several cards" (the passes without nodes, the draining sums).
- `docs/methods/voxel/perfusion.md`: a pointer from the wells to the trees' transport.
- `docs/methods/voxel/observation.md` and `store.md`: a piece's value is its mean concentration.
- `docs/methods/voxel/gadoxetate.md`: the bile field (B as delays) and the hepatobiliary runs'
  table re-measured.
- `docs/methods/voxel/geometry.md`: the slivers' reason.
- `docs/methods/voxel/index.md`: the overview's trees mode.
- A figure `docs/methods/voxel/delay-routes.svg`: a tree's inlet ring, two routes with their taps,
  a piece's window.
- `docs/contracts.md`, `docs/usage.md` (memory, run times), `docs/slurm.md` (the measured runs).

### Gates and accepted numbers

- **Tests** on hu-gpu; **benchmarks and long runs** on hu-hpc GPUs through Slurm (`gpu_l40`
  L40S first, A100 80 GB where a run needs more than 48 GB), each against main built in the same
  job, the builds alternating, medians of three rounds.
- **Accuracy** (the spike's measurement, the tissue amount against a run at 1/32 of the step, %
  of its peak, 1 mM bolus 20 s, 1000 um), at most the spike's plus 10 %:

  | | dt 0.25 s | dt 0.5 s | dt 1 s |
  | --- | --- | --- | --- |
  | set 10 trees | 0.45 % (spike 0.41) | 0.95 % (0.86) | 1.94 % (1.76) |
  | set 1000 trees | 0.57 % (0.52) | 1.22 % (1.11) | 2.50 % (2.27) |

- **Against today's trees mode** on the shipped 0.5 mM infusions (set 10 and set 1000 at
  1000 um, 300 s): the tissue amount within 1.5 % of the plateau at every output (spike: 1.3 %),
  within 0.1 % from 30 s on (spike: under 0.06 %); the V root's outflow curve and the totals
  reported beside today's.
- **The bile study** (set 10 at 200 um, 1800 s, single): the excreted amount at 1800 s within 1 %
  of today's (**(call)**: the B tree's smear of 2 to 6 s shifts an outflow that grows over
  minutes), the B outflow curve reported.
- **The step** (set 1000 and set 10 trees at 100 um, single, the table, calibrated perfusion): at
  most 94 % of main's on the same card (set 1000: the trees' launches are 7.5 % of the step,
  89.2 to an expected 82.6 ms on an RTX 4090), set 10 at most 96 %.
- **The default step.** The 400 um step study of "Accuracy and the default step" re-run for the
  trees cases at 0.1, 0.25, 0.5 and 1 s with today's gates (3 % time error, 3 % amounts against
  the frozen extracts, 2 s arrival, 5 % bolus peak). **(call)** The shipped trees studies take
  the largest step that passes (expected 0.5 s from the table above: plug flow at 0.5 s is more
  accurate than today at 0.25 s); the beads studies keep 0.25 s. Then the transport's time of
  the shipped set 1000 study at 100 um (300 s) is gated at 55 % of main's (expected about 46 %:
  half the steps, each about 7 % cheaper), the run end to end reported beside it.
- **Balance** exactly 0 in single, at most 1e-12 in double; **bits** as in Tests; **memory** the
  steps' peak per voxel not above main's on set 10 trees at 200 um.
- **(decided, Ruling T-a) Many fields in the trees mode**, on hu-hpc's 80 GB cards (A100 or
  H100) through Slurm, the synthetic studies of the batched project (`derive_study.py --fields
  K`) on the trees studies, medians of three alternating rounds, the sweep per field measured as
  the batched project measures it:
  - set 1000 trees at 100 um, K = 8: the sweep per field at most 1/3 of K = 1's;
  - set 10 trees at 200 um, K = 40: the sweep per field at most 1/10 of K = 1's (the batched
    project's threshold at 200 um), the whole transport step per field reported;
  - in both, the steps' peak (the draining trees' rings included) within the batched memory
    rule, and the trees-mode pins for K > 1 taken (each lane equal to its run alone, bit for
    bit).

## Other projects: files and order

| File | Batched (first) | Delay trees | DRIVEN |
| --- | --- | --- | --- |
| `kernels/sweep.cu` | `wavefront` and the passes over K fields | `tree_wavefronts`, `node_balls`, the chain kernels go; the passes' other end moves to the trees' arrays | the terms in `wavefront` (tissue only) |
| new `kernels/trees.cu`, `src/trees/` | | all | |
| `kernels/plan.cu`, `transport/device_plan.rs` | the flows shared per phase | nodes out of the sort, depth and slots | |
| `transport/{plan,order,sweep}.rs` | the CPU reference over K | nodes out of the plan, the orders apart and the chain go | the terms in `new_value` |
| `transport/{gpu,mod}.rs` | the step's graph over K | the step's graph without the trees' launches; `nodes()`, `Amounts` | checkpoint and restore |
| `transport/{parts,pass_loop}.rs`, `partition/` | | nodes' copies out, draining sums once | booking once per step |
| `observe/`, `run/steps.rs` | | piece values from the trees | the split step's passes |
| `contracts`, schema | | `trees`, no `order` | `VoxelCellsSummary` |
| `kernels/cells.cu`, `crates/driven` | | | all |

- **Batched first** (ruling 5). The delay trees then lay their per-field arrays out as `[i][K]`
  and run one thread per route for all K fields; the passes before and after the tissue, which
  the batched project makes K-wide, keep their shape and change their other end only.
- **(call) The delay trees before DRIVEN.** Reasons: the delays remove the chain and its three
  link-carrying kernels and `tree_wavefronts`, which DRIVEN would otherwise carry its terms
  through (its "chain = trees apart" test goes with them); and DRIVEN's checkpoint then covers one
  small tree state (counters, ring heads) instead of nodes as cells. If DRIVEN lands first, the
  delay trees take over its node checkpoint and drop that test; nothing else of either design
  changes.
- **The scale track's multi-card tasks** (10 to 14 of its plan) come after the delay trees: their
  trees items (Task 12's branches S and R, Task 13's `trees_apart` key) go, and the passes count
  tissue alone.
- **The viewer**: no change (the store's layout holds; the viewer does not show the sweep order).
- **`crates/vessels`**: no change.

## Left to the builder

- The order of the work and the PR boundaries. A sensible order:
  1. `crate::trees` on the CPU in double: routes, rings, the step, the booking, the pieces'
     values; the transport's CPU sweep on the tissue alone; the CPU tests;
  2. the single emulation (`partition::emulate`) with the fixed point;
  3. the device: `trees.cu`, the passes retargeted, the plan without nodes, the chain kernels
     removed; bits against the CPU and the emulation;
  4. several parts and cards; the passes' count;
  5. contracts, the summary, the observation and the store;
  6. the default step study, the benchmarks on hu-hpc, the docs and the figure.
- How the outlets' launch and the booking fold into the step's graph (one or two launches).
- Whether the route build runs on the rayon pool per tree.
- The thread mapping of the root outlets' gather (one block per root, or a two-level fixed tree).

## Open questions for the user

1. **Dispersion in the vessels.** The model is advection alone along the trees, and the delays
   make that exact; today's numerical spread (about \(\sqrt{\Delta t\,\tau}\)) goes. A physical
   dispersion (Taylor's, or a measured transit-time spread) would be a short kernel per route on
   the same machinery, with a parameter per tree. Should one be added later, and from which
   source? This does not block the build.
