# The trees as delays

!!! warning "In progress"

    Built: the routes of every tree from the perfusion's flows, the delays that carry a field's
    packets along them in double and in fixed point, and the pieces' amounts and values
    (`crates/voxel/src/trees`, measured by the example `tree_delays`). Not built yet: the
    transport on them. A run still carries the trees by the implicit sweep, every vessel piece a
    cell of it ([Transport](transport.md#the-trees-and-the-chain)), and none of the numbers below
    is a run's yet.

Along the vessel trees the model is advection alone: no diffusion in the lumen and no Taylor
dispersion. Plug flow is then the trees' own exact solution: the value leaving a piece is the
value at its tree's inlet, delayed by the transit time \(\tau = \sum S/q\) along the path, each
piece's storage \(S\) over the flow \(q\) through it. The implicit sweep treats each piece as a
mixing tank instead and smears an arrival by about \(\sqrt{\Delta t\,\tau}\), an error of the step,
not physics (a median of 1.1 s on a median transit of 4.6 s on set 1000). The trees as delays
carry every field along them exactly: the arterial and portal trees carry their roots' inflow to
their terminals, the venous and the biliary tree carry what their terminals collect from the
tissue to their root, each with the plug-flow delay of the path. The wells and their balls stay
the coupling to the tissue ([Perfusion](perfusion.md#trees-mode-terminals-as-wells)).

Today's trees mode is frozen on three cases before the delays replace it, every second the
tissue's amount, the lumen's and what left through the venous root
(`testdata/voxels/trees_pde`): the shipped 0.5 mM infusion at 1000 um to 300 s on set 10 and on
set 1000, which the delays' accuracy is measured against, and a 1 mM bolus of 20 s to 60 s on
set 10's draining perfusion (that of the frozen explicit references, whose arterial terminals
drain their balls), which the delays' lagged routes must follow within a step. The extracts hold
main's transport as of aa99423a: the commit they record, 19630ce5, is a branch commit from before
a rebase whose transport is that of aa99423a (it only made one function of the transport visible
to the trees' module), and main's `crates/voxel/src` is unchanged from aa99423a to 08b5251b.

## The routes

- **Inlet**: where a field enters a tree, with a history of one packet per step. A root with
  inflow (the A and P roots), or a terminal whose ball drains the tissue into its piece (the V
  and B terminals; an A or P terminal into which the tissue drains).
- **Outlet**: where a field leaves a tree. A terminal with links out into the tissue (the A and
  P terminals; a V or B terminal whose piece feeds the tissue), or a root with outflow (the V
  and B roots).
- **Packet**: what an inlet takes in during one step \([t_s, t_{s+1}]\): an amount (in single an
  `i64` of the fixed point's units, in double an `f64` in mM um^3) and the value it carries (the
  inflow concentration at \(t_{s+1}\) at a root, the collected concentration at a terminal).
- **Route** \(r\): the one path along the flow from an inlet to an outlet (the trees stay
  trees). Its **share** \(w_r\) is the fraction of the inlet's flow that reaches the outlet, the
  product of the out-flow fractions at each piece on the path; its **delay** is
  \(\tau_r = \sum_{n \in r} S_n / q_n\), \(q_n\) the piece's in-flow. The shares of an inlet's
  routes sum to 1.
- **Tap**: with \(\tau_r = (d_r + f_r)\,\Delta t\), \(d_r\) whole steps and \(f_r \in [0, 1)\), the
  route delivers a packet in two parts, \(1 - f_r\) of it \(d_r\) steps after it entered and
  \(f_r\) one step later.
- **Lagged route**: a route from a tissue inlet to a tissue outlet whose delay is below one step,
  taken at one step.

<figure class="vx-figure">
--8<-- "methods/voxel/delay-routes.svg"
<figcaption>Two routes of an arterial tree. The root is the inlet; each terminal is an outlet,
and the path to it a route with its share of the root's flow and its delay. The root's ring holds
one packet per step, the newest first. Each piece holds the packets of every route through it
whose age lies in its window, its storage over its flow long; a route's windows tile the ages
from 0 to its delay, and a piece before the fork (piece n) has the same window on both routes.
In step s a route delivers the packets aged from its delay to its delay plus a step: two taps,
1 - f of one packet and f of the one before it.</figcaption>
</figure>

The routes are built once per run and phase, on the host, from each piece's flows in double: its
edges', its roots', and its ball's in-flow and out-flow sums in the shape of every ball sum. One
table serves single and double precision, so the two take the same delays and shares.

1. **Orientation.** Each edge, root and well link is oriented by the sign of its flow, as the
   upwind graph orients it. A piece no flow reaches belongs to no route and keeps the field's
   initial value; an edge into a dead end, whose flow is the solve's round-off, is left out.
2. **Traversal.** From each inlet a depth-first walk along the flow, a tree because the graph is
   one: at each piece the walk ends a route at its outlet, where it has one (a well with links
   out, a root with outflow), then descends into each edge out of it with the share of the
   piece's out-flows that edge carries, in the order of the edges. The routes of an inlet come in
   a fixed depth-first order, and a walk that reaches a piece twice is refused (the flows make no
   tree).
3. **Delays.** \(\tau_r\) adds \(S_n / q_n\) piece by piece, the outlet's own piece included (the
   value leaving a piece is the value at its outflow end). Each piece's own transit \(S_n/q_n\)
   is rounded once onto a grid of powers of two (about \(2^{-51}\) of the longest delay), so the
   sums along a route are exact and a piece's window ends where the next one's starts to the bit.
4. **Contiguity.** In depth-first order the routes through any piece from one inlet are one
   contiguous range of that inlet's routes. In the converging trees (V, B) the inlets upstream
   of a piece are one contiguous range of the inlets, and each outlet lists its routes in the
   order of their inlets, so the piece's routes to one outlet are one contiguous range of that
   outlet's routes, also where a terminal's inlet takes a second route back to its own ball (set
   10000's biliary tree). Each piece keeps its blocks, as few as either grouping gives (by inlet
   on a tie): ranges of an inlet's routes, whose windows start at the delay from the inlet to
   the piece, or ranges of an outlet's routes, whose windows start at each route's delay less
   the delay from the piece to the outlet. Its window holds the packets of a route aged from that
   start to the start plus its own transit. On set 10000's biliary tree at 1000 um every piece
   on a route takes one block, 36 537 in all; ranges of the routes themselves, broken by every
   route back to a ball, would take 347 451. A piece's routes are read in one fixed order, its
   blocks in turn and each block's routes in the order of its range, so its amount and its value
   are the same bits on every run.
5. **Shares in fixed point.** Each inlet's routes take prefix weights \(P_r\), the cumulative
   shares in depth-first order times \(2^{63}\) (the double sum rounded once, the last one the
   whole). A packet \(X\) is split as
   \(X_r = \lfloor X P_r / 2^{63} \rfloor - \lfloor X P_{r-1} / 2^{63} \rfloor\) on the magnitude,
   with the packet's sign, so the parts sum to \(X\) exactly and each route computes its own part
   without the others. In double the part is \(X c_r - X c_{r-1}\), \(c_r = P_r / 2^{63}\):
   the first \(c\) is exactly 0 and the last exactly 1, so the parts telescope to \(X\) to
   their rounding even where the shares in double do not sum to exactly 1, and the content keeps
   no part of a packet that no piece shows (over an hour of steps of 0.25 s, measured, the
   pieces stay within 4e-15 of the content, relative).
6. **Lagged routes.** A route from a tissue inlet to a tissue outlet would need, at a delay below
   one step, the tissue's new values of the same step: a cycle the implicit sweep solves in one
   chain. Such a route takes \(\max(\tau_r, \Delta t)\): its packet arrives in the next step at
   the earliest. The tissue is then swept once, alone, for every study; the amount stays exact
   (the delay moves, the packet does not), and the error is at most one step on those routes
   alone. No shipped blood study has such a route. A route that is lagged holds a step of flow,
   so its last piece's value divides its amount by its storage stretched by the lag, and a
   constant inflow reads its value in every piece.

A piece's amount is its part of the packets in its window, summed over its blocks of routes; in
fixed point the parts are floors of the exact integer split, so the pieces' amounts tile the
trees' content to the unit. A piece's value, its mean concentration for the result store and the
observation, is what its window holds over the storage its routes fill: the packets are cut in
double by their ages (not by the amounts' floors, so a sliver of a piece reads its share to
double rounding), and the storage is the effective one, each route's flow times its window. That
is the piece's lumen volume to rounding, except on the last piece of a lagged route, which holds
the route's packets older than \(\tau_r\) up to \(\max(\tau_r, \Delta t)\): its storage is
stretched by the route's wait, so a constant inflow reads its value there too.

### The delays of every tree

The example `tree_delays` builds the routes of a study's phases and prints, per tree, what
`Routes::stats` counts. The bile study `vessels_10_ged_trees_bile` on sets 10, 1000 and 10000
(the sets 1000 and 10000 swapped in by `scripts/slurm/derive_study.py --vessels`), on the CPU in
double, at the steps 0.25 and 0.5 s:

```bash
cargo run --release -p voxel --example tree_delays -- \
  --study testdata/studies/voxels/vessels_10_ged_trees_bile.study.json \
  --voxel-um 1000 --dt 0.25 --dt 0.5
```

At 1000 um (hu-gpu, 32 threads; the arterial and portal trees' terminals are their outlets, the
venous and biliary trees' their inlets; the ring slots \(\lfloor \tau_{\max}/\Delta t \rfloor + 2\)
summed over a tree's inlets):

| Set, tree | Terminals | \(\tau\) least, median, largest (s) | Pieces per route, median (most) | Ring slots at 0.25 s | at 0.5 s | Lagged at 0.25 s, 0.5 s |
| --- | --- | --- | --- | --- | --- | --- |
| 10, A | 11 | 0.614, 3.537, 5.302 | 111 (159) | 23 | 12 | 0, 0 |
| 10, P | 11 | 0.641, 2.394, 4.264 | 99 (177) | 19 | 10 | 0, 0 |
| 10, V | 11 | 0.214, 2.569, 3.158 | 103 (129) | 105 | 61 | 0, 0 |
| 10, B | 11 | 4.204, 19.941, 28.740 | 124 (182) | 739 | 377 | 0, 0 |
| 1000, A | 1001 | 0.438, 5.589, 10.830 | 127 (213) | 45 | 23 | 0, 0 |
| 1000, P | 1001 | 0.570, 3.945, 10.468 | 147 (250) | 43 | 22 | 0, 0 |
| 1000, V | 1001 | 0.405, 3.482, 6.826 | 136 (211) | 15 213 | 8350 | 0, 0 |
| 1000, B | 1001 | 2.309, 32.592, 157.832 | 145 (235) | 148 336 | 74 915 | 0, 0 |
| 10000, A | 10 001 | 0.603, 6.718, 13.301 | 162 (262) | 55 | 28 | 0, 0 |
| 10000, P | 10 001 | 0.557, 4.683, 9.480 | 182 (286) | 39 | 20 | 0, 0 |
| 10000, V | 10 001 | 0.274, 4.196, 9.250 | 166 (301) | 182 610 | 98 827 | 0, 0 |
| 10000, B | 10 001 | 0.483, 40.323, 709.479 | 167 (283) | 2 243 541 | 1 129 296 | 0, 1 |

At 100 um (the same command with `--voxel-um 100`; 2e8 voxels, a perfusion solve of 34 s on set
10 and 150 s on set 10000 per phase, 43 GB at the peak; the routes of set 10000's blood built in
7.6 s):

| Set, tree | Pieces of the phase | \(\tau\) least, median, largest (s) | Pieces per route, median (most) | Ring slots at 0.25 s | at 0.5 s | Lagged at 0.25 s, 0.5 s |
| --- | --- | --- | --- | --- | --- | --- |
| 10, A | 11 067 | 0.614, 3.537, 5.303 | 1077 (1576) | 23 | 12 | 0, 0 |
| 10, P | 11 067 | 0.642, 2.396, 4.271 | 1089 (1852) | 19 | 10 | 0, 0 |
| 10, V | 11 067 | 0.215, 2.564, 3.154 | 981 (1324) | 105 | 61 | 0, 0 |
| 10, B | 3762 | 4.204, 19.941, 28.738 | 1185 (1750) | 739 | 377 | 0, 0 |
| 1000, A | 179 449 | 0.438, 5.589, 10.830 | 1172 (1881) | 45 | 23 | 0, 0 |
| 1000, P | 179 449 | 0.570, 3.945, 10.468 | 1216 (2126) | 43 | 22 | 0, 0 |
| 1000, V | 179 449 | 0.405, 3.482, 6.826 | 1171 (1847) | 15 212 | 8350 | 0, 0 |
| 1000, B | 60 576 | 2.310, 32.572, 157.480 | 1272 (2044) | 148 208 | 74 857 | 0, 0 |
| 10000, A | 841 515 | 0.603, 6.718, 13.301 | 1186 (1905) | 55 | 28 | 0, 0 |
| 10000, P | 841 515 | 0.557, 4.683, 9.479 | 1324 (2142) | 39 | 20 | 0, 0 |
| 10000, V | 841 515 | 0.274, 4.196, 9.249 | 1205 (2096) | 182 603 | 98 825 | 0, 0 |
| 10000, B | 279 492 | 0.114, 40.166, 731.692 | 1217 (2118) | 2 243 158 | 1 129 094 | 26, 281 |

The delays are a property of the trees and their flows, not of the grid: from 1000 to 100 um they
agree within 0.3 % on every tree but set 10000's biliary one. No terminal of an arterial or
portal tree drains the tissue and no venous terminal feeds it, on any set and at either size.
Set 10000's biliary tree has terminals whose balls are partly fed by their own piece, 1723 at
1000 um and 1697 at 100 um: each takes a route from its ball back to its ball through its own
piece, the shortest 0.483 s at 1000 um (lagged from a step of 0.5 s) and 0.114 s at 100 um
(26 lagged at 0.25 s). Those routes set the tree's least and median delay; over its routes to
the root alone, at 1000 um, the delays are 2.508, 46.109 and 709.479 s.

## The sub-step rule

A route's delay is rarely a whole number of steps. The delays interpolate linearly in time, as
two taps with an exact integer split. Against rounding the delay to whole steps, linear
interpolation is never measurably worse and clearly better with few terminals; it keeps the mean
delay of every route exact (rounding biases each terminal by up to half a step); its own spread is
at most \(\Delta t/2\) (variance \(f(1-f)\,\Delta t^2\)), against the sweep's
\(\sqrt{\Delta t\,\tau}\); and its balance is as exact as rounding's.

- **Values.** The value an outlet's links carry in step \(s\) is the inlet's value at
  \(t_{s+1} - \tau_r\), linear between the packets' end values:
  \(c = c_{s-d} + f\,(c_{s-d-1} - c_{s-d})\) for equal steps, in the precision's type, without
  fused multiply-adds. This increment form keeps a constant inflow's value to the bit.
- **Amounts.** Packet \(j\)'s part \(X_r\) leaves by a cumulative fraction of time: by the time
  \(T\), \(\lfloor X_r\,\varphi_j(T) \rfloor\) of it has left, with
  \(\varphi_j(T) = \text{clamp}((T - \tau_r - t_j)/h_j, 0, 1)\) in 32-bit fixed point (computed
  in double, rounded down, exactly 1 once \(T - \tau_r \ge t_{j+1}\)). A step delivers the
  difference of two such floors per packet it overlaps, so every packet leaves exactly once,
  whole. For equal steps this is \(X_r - \lfloor X_r F \rfloor\) of packet \(s - d\) and
  \(\lfloor X_r F \rfloor\) of packet \(s - d - 1\), \(F = f\, 2^{32}\).
- **Unequal steps.** A run shortens the step before an output or a curve time that \(\Delta t\)
  does not divide. Each inlet's ring keeps its packets' end times, the value is the same linear
  interpolation in time and the amounts the same cumulative fractions, which then may cover more
  than two packets; with equal steps it is the two taps. Each inlet's ring starts with
  \(\lfloor \tau_{\max}/\Delta t \rfloor + 2\) slots plus the steps a restored pass may go back
  (the driven coupling's window), and grows by a slot at the start of a step that would
  otherwise overwrite a packet a route still reads, as a step shortened before an output can.
- **Dispersion later.** An n-tap kernel with integer weights summing to \(2^{32}\) is the same
  split with more cut points. Not built.

Measured with the plug-flow prototype of the design (a 1 mM bolus for 20 s at the arterial and
portal roots, 1000 um, 60 s, the trees study on set 10 and on set 1000 with the calibrated
perfusion, 4 threads per run on hu-gpu). The error is the largest difference of the tissue amount
from a plug-flow run at 1/32 of the step in % of its peak, then the L1 of the cells' difference
over the same peak; "linear" interpolates between two step samples, "rounded" rounds the delay to
whole steps (its fine reference rounded too):

| Case | \(\Delta t\) (s) | Today's sweep: amount, L1 | Plug, linear: amount, L1 | Plug, rounded: amount, L1 |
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
2.23). On the shipped infusions (0.5 mM, 1000 um, 300 s) plug flow differs from today's sweep by
1.0 to 1.3 % of the plateau at 2 to 5 s, 0.4 % at 15 s, and under 0.06 % from 30 s.

## Memory

The planned device layout: the transport on the delays is not built yet, and the CPU's
`Delays` keeps its own arrays. All arrays are structures of arrays, a batch's fields interleaved
last (`[i][K]`) as the transport lays out its cells.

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
| Content counter (i128) | lane | 16 | no |

The rings per field in single at 0.25 s, from the measured delays at 1000 um (400 000 terminals
per tree extrapolated from set 10000 by 40; delays grow with the depth of a tree, so a lower
bound), and the static tables:

| | Set 10 | Set 1000 | Set 10000 | 400 000 terminals |
| --- | --- | --- | --- | --- |
| A and P root rings | 42 slots, 0.5 kB | 88, 1 kB | 94, 1.1 kB | about 100, 1.2 kB |
| V terminal rings | 105, 0.8 kB | 15 213, 122 kB | 182 610, 1.5 MB | 7.3e6, 58 MB |
| B terminal rings (bile field) | 739, 5.9 kB | 148 336, 1.2 MB | 2 243 541, 18 MB | 9.0e7, 0.72 GB |
| The driven coupling's window (\(m - 1 = 19\) more slots per draining terminal, \(m = 20\) steps in a split step of 5 s) | 3.3 kB | 0.30 MB | 3.0 MB | 122 MB |
| Routes (static, all trees) | 1.8 kB | 160 kB | 1.7 MB | 64 MB |
| Pieces at 100 um (static, the blood's) | 0.35 MB (11 067) | 5.7 MB (179 449) | 27 MB (841 515) | scales with the pieces |

At 0.5 s the rings halve. Under the driven coupling a pass restored to the start of a split step
rewrites the slots of its \(m\) steps while the routes still read back to \(d + 1\) steps before
it, so a draining terminal's ring takes \(m - 1\) more slots; a root's ring needs none, its
packets a function of the inflow table rewritten with the same bits. Against today's sweep every
piece stops being a cell (its value, next value, amount, storage, row and links), and the trees'
wavefronts leave the step. On set 10000 at 100 um the blood's trees take under 0.2 bytes per
voxel. The biliary rings at 400 000 terminals are the largest item, 0.72 GB per bile field;
should they bind, a draining tree's history can live in host memory, copied up per step, since
only the root's outflow and the pieces' amounts read it.

The rings will count in the transport's memory rule (\(40 + 16\,F + s_m F_D\) bytes per voxel
in single for one advective phase). The draining trees' rings are per field, so they count in
its per-field term: the early check, once the transport runs on the delays, is to add each
batch's ring bytes (the slots of every draining inlet times 8 bytes times its lanes, and the
outlets' 20 bytes a lane) to the need it tests, and the measured peak of every gate is to include
them. On the shipped sets they stay far below a byte per voxel (set 1000 at 100 um with 8 fields,
about 1 MB against 1.8e8 voxels); a study whose rings would break the rule is to be refused by
the early check, naming the fields and the ring bytes.
