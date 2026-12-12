# Transport

!!! success "Implemented"

    The implicit transport sweep runs on the CPU and on an NVIDIA GPU (`voxel::transport`, the
    CPU's sweep in `sweep.rs`, the device's in `gpu.rs` and `crates/voxel/kernels/sweep.cu`), and
    `voxstrata run` transports the fields of a voxel study and writes them over time to
    `result/5` ([In a run](#in-a-run)). The GPU runs the arithmetic of the CPU's sweep: in double
    precision it gives the same bits. The design's speed targets are not met yet ([On the
    GPU](#on-the-gpu)): 40 s for the plan and the steps of set 10 with beads at 100 um (106 s),
    78 s for that run end to end (116 s), 20 s for set 10 with trees at 200 um end to end (35 s),
    and half of the card's memory bandwidth for the sweep (36 % at best).

One field is carried by the blood: a contrast agent such as gadoxetate, with a concentration per
tissue voxel (in its sinusoidal blood) and per vessel node (in its lumen). The hepatocytes do not
flow; what they hold belongs to the [cell models](cells.md). The flow is the steady
[perfusion](perfusion.md). The finite element counterpart is the implicit, algebraically
flux-corrected scheme on the page [Transport](../transport.md); the voxel engine takes another route
(below), built for speed and for the scale of whole vessel sets: its results are measured against
its own references, and the finite elements are not part of its validation.

A field of the bile phase (`phase` `bile`, [The gadoxetate model](gadoxetate.md#the-bile-phase))
is carried by the bile in the same way: its storage the bile's share of the tissue, \(\beta\,
\theta\, V\) of a voxel, in place of the blood's \(\phi\, \theta\, V\), its flows the bile's
solve's, its vessel nodes the pieces of the biliary tree B and its one boundary `B_root`, through
which it leaves as the excreted amount. Each field is planned on the problem and the flows of its
own phase; a field planned on the other phase's is refused, naming both phases.

## The equation

The field \(u\) (mM) is advected by the blood and diffuses in the tissue's blood:

\[
\phi\, \theta\, \partial_t u + \nabla \cdot (\mathbf{w}\, u) = \nabla \cdot (\phi\, \theta\, d\, \nabla u)
\]

in the tissue, with the Darcy flux \(\mathbf{w}\) of the perfusion (divergence free away from the
terminals), the porosity \(\phi\), the tissue fraction \(\theta\) and the diffusion coefficient
\(d\) of the field (um^2/s, 300 in the gadoxetate studies), and by advection alone along the trees.
There is no dispersion along the vessels (Taylor dispersion is out of scope).

## Finite volumes

The cells of the transport are the free tissue voxels, with the storage \(S_i = \phi\, \theta_i\,
h^3\) (their blood volume), and the vessel nodes, with \(S_n = \pi r_n^2 L_n\) (their lumen). The
faces are the tissue faces, the edges of the graph, the well links (from a terminal node to each
voxel of its ball) and the held links (from a held voxel, a bead's or a lobule vein's, to a free
neighbour). Every face \(f\) between cells \(a\) and \(b\) carries the volumetric flux \(Q_f\) of
the perfusion, positive from \(a\) to \(b\), and a tissue face also a diffusive conductance \(D_f =
d\, \phi\, h\, \operatorname{hmean}(\theta_a, \theta_b)\), the face conductance of the perfusion
with \(d\, \phi\) in place of \(\sigma\). The semi-discrete scheme is in flux form:

\[
S_c\, \frac{d u_c}{dt} = -\sum_{f \ni c} \pm F_f, \qquad
F_f = Q_f\, u_f^{\text{up}} + D_f\, (u_a - u_b),
\]

with the sign \(+\) where \(c\) is the face's \(a\) and \(u_f^{\text{up}}\) the value of the face's
upwind cell: the first-order upwind scheme. Each flux is added to one cell and taken from the other,
so the amount \(\sum_c S_c u_c\) changes only through the boundary: exact mass balance, to rounding,
by construction. Bead voxels are boundary cells: an A or P bead holds the inflow concentration, a V
bead absorbs what reaches it. In the trees mode the blood enters at the A and P roots with the
inflow concentration and leaves at the V root. The inflow is a table of time and concentration per
root or bead tag, linear between its points and constant before the first and after the last (a
constant infusion as in the finite element study, or a bolus); a tag without a table takes the
field's `dirichlet` value on it, else 0.

**Boundaries.** A boundary face (a held link or a root) is classified by the sign of its flow, not
by its tag: blood that enters carries the inflow concentration of its tag, blood that leaves the
concentration of its cell. A venous root or bead into which blood flows back carries 0, as no study
gives a venous tag a concentration. The held links of A and P beads also diffuse towards the inflow
concentration, with the conductance \(D_f\) of a tissue face (a Dirichlet boundary, as the finite
elements' beads); those of V beads do not (an outflow, the natural condition of the finite
elements), nor do the roots. A lobule's veins are held voxels alike, its portal veins an inflow and
its central veins an outflow; a held link across a wall diffuses with \(D\, \phi\, h\, \theta_c /
\vartheta\), from its cell's centre to the wall ([Lobules](geometry.md#lobules)). Each boundary
face's amount of a step counts as inflow where it is positive and as outflow where it is
negative, so a field that diffuses back into an arterial bead leaves through it.

**Continuity compensation.** The flows \(Q_f\) of the perfusion conserve volume per cell only to its
residual: the net outflow of a cell, its continuity residual \(d_c = \sum_{f \ni c} \pm Q_f\), is
small but not 0. The perfusion's convergence measures the residual over the whole system, whose
right-hand side the roots dominate, and on set 10 at 1000 um and rtol 1e-10 a tissue voxel of the
trees mode still has \(|d_c| / S_c = 1.1 \times 10^{-5}\) per second (the perfusion stops at an
imbalance of 1.8e-9, within the rounding floor of its tolerance; one more iteration, to 8e-11, gives
1.3e-6). In the flux form above a constant field would drift by \(u\, d_c / S_c\). As finite volume
codes do with a flux field that is not exactly continuous (OpenFOAM's `- Sp(div(phi), T)`), the
scheme compensates it:

\[
S_c\, \frac{d u_c}{dt} = -\sum_{f \ni c} \pm F_f + u_c\, d_c,
\]

the term evaluated with the new concentration of the step ([Conservation](#conservation)). A
constant field then stays constant to rounding, and the amount changes through the boundary and by
the integral of \(\sum_c u_c d_c\), the continuity amount.

## The upwind graph and its order

Every flow of the model is \(g\,(p_a - p_b)\) with \(g > 0\) of one pressure field \(p\): a tissue
face (the face conductance of the perfusion), a vessel edge (Poiseuille), a well link (the series
terminal conductance of the node and the ball's voxel). Beads and roots are boundaries, not cells.
The upwind graph has the cells for nodes and an edge from the upwind cell of each flow to its
downwind cell, the one of the lower pressure. Along an edge the pressure falls strictly, so the
graph has no cycle: a cell is downwind only of cells of a higher pressure. A ball voxel whose
pressure lies above its arterial node's flows into the node and the node on into the other voxels of
its ball, all downhill, and no flow is left out of the graph to shorten it.

The graph therefore has a topological order, which the transport computes from the same stored
double pressures the flows came from, on the CPU and on the GPU alike:

1. the cells are sorted by pressure, the highest first, and by their index among equal pressures
   (a total order, so the same on any number of threads);
2. in that order each cell takes the depth \(1 + \max\) of the depths of its upwind cells, 0 where
   it has none (the length of the longest upwind path ending in it). The upwind cells of a cell are
   those across its tissue faces and edges whose flow runs into it and across its well links with
   the flow into it (from the node into a voxel, from a voxel into the node); boundary faces add no
   edge;
3. the cells of one depth form a wavefront: its tissue cells in the Morton order of their voxels
   (the bits of \(i\), \(j\) and \(k\) interleaved, bit \(b\) of \(i\) at \(3b\), of \(j\) at
   \(3b + 1\), of \(k\) at \(3b + 2\)), then its nodes ascending by their index.

The cells of a wavefront have no flow between them, and all their upwind cells lie in earlier
wavefronts. A flow against its pressures (or a pressure that is not a number) would be a cycle: it
is an error naming the two cells, their positions and their pressures. The order is a topological
order, not a particular one: any other would give the same new values, and the depth order is the
reference because its wavefronts are what a device runs at once. Within a wavefront the order
changes no value either; the Morton order is for the device, whose warps take 32 consecutive cells
of a wavefront: cells close in the grid share their neighbours' cache lines, their bins of the
wells' balls and their nodes (see [The wavefront chain](#the-wavefront-chain)).

The number \(N_w\) of wavefronts is the length of the chain of dependent steps of a sweep, which
bounds how fast a device can run it. It is not the sum \(n_x + n_y + n_z\) of the grid, which the
downhill paths exceed as they wind around the lumen and the saddles of the pressure:

| Case | Grid | Cells | \(N_w\) | Largest wavefront | Median wavefront |
| --- | --- | --- | --- | --- | --- |
| set 10 beads, 100 um | 1000 x 1000 x 200 | 199 438 824 | 12 690 | 128 982 | 7617 |
| set 10 trees, 200 um | 500 x 500 x 100 | 23 616 514 + 5533 nodes | 7818 | 15 458 | 2262 |
| set 1000 trees, 100 um | 1000 x 1000 x 200 | 181 762 538 + 179 449 nodes | 7346 | 93 370 | 10 859 |

The depth of set 10 with beads at 100 um is 5.8 times \(n_x + n_y + n_z\). In the trees mode the
longest path of set 10 at 200 um runs through 6109 tissue cells and 1709 nodes, and set 1000's
through 4912 tissue cells and 2434 nodes in 17 runs: an inflow tree descent, long runs through the
tissue, hops through the ball voxels above a terminal's pressure, and the venous ascent. The values
are those of the CPU's order (measured on 32 threads of a machine with 256 cores); the CUDA
perfusion gives the same \(N_w\) for set 10 at 100 um, as the order follows from the stored
pressures. On the CPU the depth pass is sequential and the sort parallel: the order takes 158 s for
set 10 with beads at 100 um (3 s of them the sort), 9 s for set 10 trees at 200 um and 307 s for set
1000 at 100 um.

**On the GPU.** A run on a CUDA device builds the order and the flows the fields' sweeps share on
the device, **the build of the flows**, from the perfusion's pressures and conductances, which are
copied to the device after the solve and freed as the build goes (`transport/device_plan.rs`,
`kernels/plan.cu`, the scans in `kernels/scan.cuh`):

1. each cell gets a 64-bit key that sorts ascending as its pressure descends in the total order of
   doubles (the CPU's `f64::total_cmp`), with its id beside it: a tissue cell's id is its voxel's
   index, a node's the voxels' count plus its index, so the ids ascend as the CPU's cells do. A
   least significant digit radix sort of 8 passes of 8 bits sorts them: per tile of 4096 keys the
   digits are counted, the counts scanned digit by digit and tile by tile, and each tile's keys
   written to their places in their order, so the sort is stable and equal pressures keep the order
   of the ids;
2. the depth pass takes a thread per cell in the sorted order. Its blocks take an integer ticket as
   they start and their cells by it, so a block's cells come after those of every block already
   running. A cell reads the flag of each upwind cell (its depth plus one, one 32-bit word, 0 until
   written), takes one more than the deepest and writes its own flag; an upwind cell has the higher
   pressure, so it sorts earlier and its block runs, and a chain of waits ends at a cell whose
   upwind cells are all done. No lane of a warp ever blocks: a cell whose upwind cells are not all
   done tries again in the warp's next round. A ball's node, whose upwind voxels are many, takes its
   warp for them: the voxels of its wells' links into the node are listed per segment of each box's
   rows before the pass, and the warp reads 32 of them at a time and combines them by a maximum of
   their depths and an OR of their cycle flags through the warp's shuffles and votes. An upwind
   cell whose pressure is not above the cell's is a flow against the pressures: the first in the
   sorted order is kept by an integer minimum and named in the error as on the CPU;
3. the same stable radix sort orders the cells by the Morton keys of their voxels, from the order
   of their ids, every node's key \(2^{3b}\) above every voxel's for the \(b\) bits of the
   largest index along an axis (\(\lceil (3b + 1)/8 \rceil\) passes, 4 at 100 um), then by their
   depth in as many passes of 8 bits as the depth needs: a counting sort per pass, so each
   wavefront's cells follow the Morton order and the nodes ascend after them, as the CPU's do (the
   Morton passes add 0.1 s to the build of set 1000's flows at 100 um, 4.08 s against 3.97, the
   medians of four builds each on GPU 1 of hu-gpu, 2026-12-08). The cells take their slots in that
   order, a wavefront one range of slots;
4. the flows of the faces, \(g\,(p_a - p_b)\) in double rounded once to the precision's type, and
   the rows of the slots: the tissue cells' neighbours and residuals, the well links' table in
   compressed rows (**The wells** in [On the GPU](#on-the-gpu)) and the nodes' rows. A node's warp
   sums the flows of its wells' links in the order of the voxels: the lanes take 32 voxels of a box
   row and every lane adds their flows one after the other, read through the shuffles, which is the
   CPU's sum in its order.

The order equals the CPU's, and in double every flow and residual too, bit for bit (in single the
flows are the CPU's rounded once): the keys and the stable sorts give the CPU's ties, the depth is a
maximum and the cycle an OR over the upwind cells, the same in whatever order the threads find them,
no flow or sum uses a float atomic operation, and the kernels are compiled without fused
multiply-adds, so each flow and each sum rounds as on the CPU. The tests compare the depth, every
wavefront and every flow and residual with the CPU's plan in double for set 10 at 1000 and 400 um,
with trees and with beads. On one RTX 4090 (measured on 2026-12-06) the build of the flows takes 1.9
s for set 10 with beads at 100 um and 3.9 s for set 1000 in the trees mode, against the CPU's 158 s
and 307 s for the order alone, at a peak of 69 and 90 bytes per voxel, below the sweep's.

## The implicit step

A step is split in two (Lie splitting): the **sweep** takes the advection, first-order upwind
backward Euler, then the **implicit diffusion** takes the diffusion, backward Euler too, from the
sweep's values to the step's end ([Time step and the implicit
diffusion](#time-step-and-the-implicit-diffusion)). With \(u_c\) the value at \(t\), \(u_c'\) after
the sweep and \(v_f\) the value an in-flow \(Q_f > 0\) of the cell \(c\) carries (the new value of
its upwind cell, or the inflow concentration at \(t + \Delta t\) at a boundary), the sweep solves

\[
S_c\, (u_c' - u_c) = \Delta t \sum_{f\ \text{into}\ c} Q_f\, v_f - \Delta t\, q_{\text{out}}\, u_c',
\]

with \(q_{\text{out}} = q_{\text{in}} + Q_c\) the volume the cell's out-flows carry: its in-flows
\(q_{\text{in}} = \sum_{\text{in}} Q_f\) and its volume source \(Q_c\). The source is the
agent-free water a phase gains or loses in the tissue: the bile's secretion adds it (\(Q_c > 0\)),
the blood loses the same water (\(Q_c < 0\)) and leaves its agent behind; it is 0 in a study
without bile, where the out-flows carry the in-flows. The flows balance it: a cell's out-flows
exceed its in-flows by \(Q_c\), to the perfusion's residual. With the compensation of the
continuity residual \(d_c\), the net outflow less the source, the cell's out-flows drop out: the
flux form loses \(\text{out}_c\, u_c'\) to them and gains \(d_c u_c'\) from the compensation, and
\(\text{out}_c - d_c = q_{\text{in}} + Q_c = q_{\text{out}}\), so its advective loss is
\(q_{\text{out}}\, u_c'\), the term above. The source carries no agent: the agent the cell takes in
leaves with \(q_{\text{out}}\). A cell depends on the cells of its in-flows only, which the earlier
wavefronts hold: the system is lower triangular in the order of the graph and one sweep solves it
exactly, with no iteration and no limit on \(\Delta t\). With \(\text{adv} = \sum_{\text{in}} Q_f
v_f\) the cell takes

\[
u_c' = u_c + \frac{\Delta t\, (\text{adv} - q_{\text{out}}\, u_c)}{S_c + \Delta t\, q_{\text{out}}},
\]

the increment form of

\[
u_c' = \frac{S_c\, u_c + \Delta t \sum_{\text{in}} Q_f\, v_f}{S_c + \Delta t\, q_{\text{out}}},
\]

floored at 0 (which only the rounding of a value of exactly 0 reaches). The increment form keeps a
cell that exchanges nothing at its value to the bit, which the weighted form does not (\((S u) / S
\neq u\) for about 12 % of the doubles). Without a source the step computes \(q_{\text{in}}\) where
it has \(q_{\text{out}}\), the same operations and bits as before sources existed.

**A convex combination.** The numerator's weights add up to \(S_c + \Delta t\, q_{\text{in}}\),
the denominator without a source: the new value is a weighted mean of \(u_c\) and the in-flows'
values \(v_f\), with the weights \(S_c\) and \(\Delta t Q_f\), never negative. For any step and any
flow, the sweep and the implicit diffusion after it (an M-matrix, [Time step and the implicit
diffusion](#time-step-and-the-implicit-diffusion)) each keep:

- **Positivity.** A cell is not negative if its values are not.
- **The maximum principle.** Without a source, a new value lies between the least and the greatest
  of the old values of the cell and its diffusive neighbours, the new values of its upwind cells and
  the inflow concentrations; a pulse stays below its inflow concentration.
- **Constants.** Without a source, a field at the inflow concentration stays there, the continuity
  residual included, since only the in-flows enter the denominator and the weights add up to 1.

**Dilution and concentration.** A source scales the weighted mean by \((S_c + \Delta t\,
q_{\text{in}}) / (S_c + \Delta t\, q_{\text{out}})\): below 1 where water enters (\(Q_c > 0\), the
bile dilutes its agent) and above 1 where it leaves (\(Q_c < 0\), the blood concentrates its
agent). In the steady state of a channel whose in-flow \(q_0\) at a concentration \(c\) gains
\(Q\) in each cell, the cell \(i\) (from 0) holds \(c\, q_0 / (q_0 + (i + 1) Q)\): the in-flow's
agent in the out-flow's volume, with a sink (\(Q < 0\)) as with a source. A sink bounds the step
where it exceeds the cell's in-flow (\(q_{\text{out}} < 0\): a stagnant voxel, or one of little
flow where the perfusion's residual is the larger): the step stays exact in balance and positive
while \(S_c + \Delta t\, q_{\text{out}} > 0\), and a plan refuses a step at which a tissue cell
breaks that, the error naming the cell's voxel, its in-flow and its source. Such a cell grows its
concentration by \(S_c / (S_c + \Delta t\, q_{\text{out}})\) a step without bound, booked as
continuity: the perfusion with sources keeps the sink a cell's flows do not carry (its \(d_c\))
small.

## Time step and the implicit diffusion

The advection allows any step: the Courant number of the step, \(\Delta t \max_c q_{\text{in},c} /
S_c\), is 975 for set 10 with beads at 200 um at 0.25 s, 1203 in the trees mode, 4.0e4 for set 1000
at 200 um and 8.1e4 at 100 um. The diffusion allows any step too: after the sweep a field that
diffuses takes one backward Euler step of its diffusion over the tissue cells (the nodes do not
diffuse), from the sweep's values \(u'\) to the step's end \(u''\),

\[
\frac{S_c}{\Delta t}\, u_c'' + \sum_f D_f\, (u_c'' - w_f) = \frac{S_c}{\Delta t}\, u_c',
\]

with \(w_f\) the new value of the other cell across a tissue face and the inflow concentration at
\(t + \Delta t\) across a held link of an inflow (an arterial or portal bead's, a lobule's portal
wall); one of an outflow has no term, as before. The system is symmetric and positive definite, and
with its two-point fluxes an M-matrix: its solution is not negative where \(u'\) and the inflows are
not, and lies within their range, at any step. It is solved by the conjugate gradient
(`transport/diffusion.rs`) to a relative residual of 1e-12 in double (checked on the true residual,
restarting where the recurrence's drifted) and 1e-6 in single, preconditioned by Jacobi or by one
V-cycle of the tissue multigrid by the diffusion number \(\kappa = \Delta t \max_c \sum_f D_f /
S_c\) ([The tissue multigrid](solver.md#the-tissue-multigrid)). The solution is applied in flux
form: each cell's amount \(S_c u_c'\) less its faces' and held links' fluxes
\(\Delta t\, D_f (u_c'' - w_f)\), its value that amount over its storage; a held link's flux is
booked into its boundary's totals, so the balance closes ([Conservation](#conservation)). A value
below 0 that the solve's tolerance leaves (at most \(2 \Delta t \|r\| / S_{\min}\) below) is set to
0 and counted. A field of diffusion 0 skips the solve and keeps the sweep's bits.

In a full voxel \(\sum_f D_f / S_c = 6\, d / h^2\), and in the partial voxels at a vessel's wall
the harmonic means of the tissue fractions let it reach twice that. The shipped vessel studies at
0.25 s run at small diffusion numbers (0.088 for set 1000 at 100 um, 0.022 for set 10 at 200 um,
0.0008 at 1000 um) and converge by Jacobi in one to three iterations a step; the lobule at 5 um and
the SPT's 700 um^2/s at its 10 s step runs at about 1700 (by the V-cycle, 4 to 10 iterations). The
explicit diffusion this replaces bounded the step at \(0.45\, \min_c S_c / \sum_f D_f\), 1.25 s at
100 um and 2.7 ms at 5 um in the worst cell, which made the lobule scale unreachable; that bound
and its check are gone, and a run takes any `time.dt`.

**The splitting error.** Splitting the diffusion from the advection is first order in the step,
as the upwind backward Euler itself, and its error is part of the time error measured below
([Accuracy and the default step](#accuracy-and-the-default-step)). At the default step it does not
show: the diffusion number of a full voxel at 0.25 s is 4.5e-4 at 1000 um and 2.8e-3 at 400 um, and
the time error and the agreement with the frozen extracts change by at most 1e-4 percentage points
from the explicit diffusion's (measured on 2026-12-11, main c24c1fc2 against the implicit
diffusion, at the default step against a 16th of it to 60 s):

| Set 10 at the default step | Explicit diffusion | Implicit diffusion |
| --- | --- | --- |
| trees, bolus, 1000 um | 1.6715 % | 1.6715 % |
| trees, infusion, 1000 um | 1.6076 % | 1.6076 % |
| beads, bolus, 1000 um | 1.8055 % | 1.8056 % |
| beads, infusion, 1000 um | 0.6801 % | 0.6801 % |
| trees, bolus, 400 um | 2.2573 % | 2.2573 % |
| trees, infusion, 400 um | 1.9470 % | 1.9469 % |

At 400 um the table of the default step below is the same with either diffusion to its last digit
on all four cases at 0.1, 0.25 and 0.5 s, the agreement with the frozen extracts included (the
trees' bolus 2.5387 % of amounts and 1.2903 % of peak with either); at 1 s the boluses' time error
is 0.001 points higher (6.534 % against 6.533 % on the trees, 5.981 % against 5.980 % on the
beads).

A short piece of a vessel (a sliver) no longer shortens the step: its limit was the volume over the
flow, which the implicit advection does not have. The merging of pieces shorter than a quarter voxel
([Grid and geometry](geometry.md#slivers)) stays, since such a piece would be a cell of the upwind
graph that holds almost nothing and carries the flow of its vessel.

## Conservation

The amounts of a step are booked at the new values. The boundary faces take each its own
([Boundaries](#finite-volumes)): blood entering takes \(\Delta t\, Q\, c_{\text{in}}(t + \Delta
t)\), blood leaving \(\Delta t\, |Q|\, u_c'\) and the implicit diffusion of a held link of an
inflow \(\Delta t\, D\, (c_{\text{in}}(t + \Delta t) - u_c'')\) in or out by its sign, summed per
face over the steps in a compensated sum. The continuity amount is the sum of \(\Delta t\, d_c
u_c'\) over the cells and the steps, with \(d_c\) the residual net of the source (the net outflow
less \(Q_c\)). The source itself books no amount: its water carries no agent. Every sum over the
cells has a shape that does not depend on how the grid is cut between cards: the tissue cells are
summed per fixed brick of \(16^3\) voxels of the grid (a brick's voxels dealt to 32 lanes, lane
\(j\) adding every 32nd from \(j\), the lanes merged in order), the nodes per chunk of 4096 in the
same lanes, and the bricks' and chunks' compensated sums are combined in a fixed tree (aligned
pairs, level by level). The continuity amount is such a sum per brick and chunk over the steps; a
boundary's totals add its faces in the order of their keys (a held link's cell's voxel, then the
direction to the held voxel; the roots after the held links). Summing the step's equation over all
cells, the fluxes between cells cancel (a cell's in-flow \(Q_f v_f\) is its upwind cell's out-flow
\(Q_f u'\)), the loss \(q_{\text{out}} u_c'\) is the out-flows' loss less \(d_c u_c'\), and what
remains is the boundaries' amounts and the continuity amount:

\[
\sum_c S_c u_c(t) - \sum_c S_c u_c(0) = \text{inflow} - \text{outflow} + \text{continuity},
\]

for any step, with or without sources. Booking the continuity term at \(u_c\) of the step's start,
as an explicit scheme does, would leave the balance open by \(\Delta t \sum_c d_c (u_c' - u_c)\),
which grows with the step, which is why it is booked at \(u_c'\). The continuity amount is at most
\(t \max_c |d_c| / S_c\) of the amount and is small; it is reported in the totals so that the
balance \(\bigl(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow} -
\text{continuity}\bigr) / \bigl(\text{amount}(0) + \text{inflow}\bigr)\) closes to rounding: 1e-12
in double in the tests, 1e-16 as measured. In single precision on the GPU every term is an integer
sum of fixed-point amounts and the balance is exactly 0 ([Precision, balance and
determinism](#precision-balance-and-determinism)).

## Accuracy and the default step

The scheme is first order in time (backward Euler) and in space at a front (upwind): a front is
smeared over some cells, and the error of a step falls in proportion to the step.

**Order.** On set 10 with trees at 1000 um with a bolus of 1 mM for 20 s at the roots, the
difference to a run at a 64th of a second over 60 s halves with the step from 1 s to 0.5 s and 0.25
s, at the orders 0.93 and 0.97 (the test pins the order to 1.0 +- 0.15).

**The default step.** A run steps with `time.dt` and the default is 0.25 s, chosen from the
measurements below. At 400 um, on the four cases of set 10 (trees and beads, a bolus and an
infusion), the worst cases of each step are, as the time error (the amounts' difference at 0, 5, 15,
30 and 60 s to a run at a 16th of the step, in % of the region's peak), the agreement (the amounts'
difference at the output times to 300 s to the results of the explicit second-order scheme that the
sweep replaced, which are kept as frozen extracts, in % of the peak), the arrival (the time to half
the plateau of an infusion, s of difference) and the bolus peak:

| Step | Time error | Amounts | Arrival | Bolus peak |
| --- | --- | --- | --- | --- |
| 0.1 s | 0.90 % | 2.31 % | 0.69 s | 1.90 % |
| **0.25 s** | **2.26 %** | **2.54 %** | **0.71 s** | **3.04 %** |
| 0.5 s | 4.03 % | 4.49 % | 0.75 s | 4.85 % |
| 1 s | 6.53 % | 7.55 % | 0.78 s | 8.23 % |

The time error is first order and nearly independent of the grid, about 9 % per second of the step
(at 1000 um 0.86 %, 2.14 %, 3.83 % and 6.37 % on the trees' bolus). The gates are 3 % for the time
error and for the amounts, 2 s for the arrival and 5 % for the bolus peak; 0.25 s is the largest of
the candidates 0.1, 0.25, 0.5 and 1 s (each divides the cell models' half split step of
2.5 s) that meets them on all four cases, with margin. 0.5 s, the finite element study's step,
misses the time error on the trees and the amounts on the trees and on the beads' bolus.

The amounts' difference of the beads' bolus at 0.1 s, 2.31 % at 400 um and 3.86 % at 1000 um, is
spatial: the first-order upwind smearing against the second-order scheme's, which a smaller step
does not reduce. At 1000 um the amounts' agreement at 0.25 s is 3.08 % and 3.07 % (trees), 4.88 %
(beads' bolus, its peak 5.38 %) and 2.16 % (beads' infusion), above the gates of 400 um, as
first-order upwind is on the coarser grid; they are measured, not gated (the ignored test
`the_agreement_with_the_frozen_extracts_at_1000_um` prints them).

**At the production resolution.** Set 10 with beads at 100 um, a bolus, on a GPU in single
precision: at 0.25 s the time error against a run at 0.015625 s over 60 s is 1.34 %, and the amounts
against the frozen explicit extract of that case 1.64 % at the output times to 300 s and the peak
2.29 % (measured on 2026-12-06 on one RTX 4090: 1.336 %, 1.635 % and 2.287 %); its extract was made
with the earlier scheme on the device in single precision, and the infusion case does not fit the
device in the earlier scheme and was not made.

**What stays a test.** The balance, positivity and range, the order, the equality of the bits on any
number of threads, and the GPU's double equal to the CPU's to the bit, and the 1000 um results
pinned in `testdata/voxels/sweep/` to 1e-12 relative, with the time error of the trees' and the
beads' bolus at the default step held to its measured value plus 10 % (1.84 % and 1.99 %, measured
1.67 % and 1.81 % on the shipped studies). The 400 um gates, the design's limits above and each
case's time error at the default step held to its measured value plus 10 % (2.48 %, 2.14 %, 1.59 %
and 0.82 % for the trees' bolus and infusion and the beads'), are a heavy test that is run by hand.
The earlier scheme's results at 1000 um and 400 um stay as reference data only. The finite elements
are not part of the validation.

**Why no second-order correction.** A second sweep with limited second-order fluxes was designed and
rejected on a model of the scheme in one tube. A limiter that keeps the correction within the
explicit part is attenuated by \(1 / (1 + \nu)\) in the implicit solve at a local Courant number
\(\nu\) above about 1, to 0.015 at \(\nu = 11\), which is tissue at 100 um and 0.5 s; and one
correction through the first-order implicit operator is not second order in time (it is \(O(\Delta
t\, h) + O(\Delta t^2)\), orders 1.26 to 1.35 unlimited). An explicit corrector cannot be stable at
these Courant numbers, an iterated implicit one costs a sweep per iteration, and an extrapolated
Euler (three sweeps) gives second order in time but not in space. The scheme stays first-order
upwind backward Euler, one sweep per step.

## On the GPU

The sweep runs on the device in the order of the CPU's, so that the arithmetic is the same. The
cells sit in **slots in the order of the wavefronts** (the plan's order), a wavefront one range of
slots, and every array of the sweep has one entry per slot. A cell's upwind cells then lie in the
ranges of earlier wavefronts, just written and still in the device's cache, where a layout in the
order of the voxels scatters them over the grid. For the wavefront kernels of a step of set 10 with
beads at 100 um on an RTX 4090 (single, no booking):

| Layout | Step | Held per cell |
| --- | --- | --- |
| voxels in grid order | 280 ms | 48 B |
| voxels in bricks of 4 x 4 x 4 | 117 ms | 48 B |
| slots in wavefront order, a face at both its cells | 80 ms | 92 B |
| slots in wavefront order, a face once at its lower cell | 80 ms | 68 B |

A face is kept once, at its lower cell (its flow signed from the lower to the upper cell), and a
cell reads those of its faces towards \(-x\), \(-y\) and \(-z\) at its neighbours'. A slot holds a
word (its tissue fraction, or the node's index), its voxel, the flow of its three faces towards
\(+x\), \(+y\), \(+z\) and its value, its new value and, in single, its amount in fixed point (an
`i64`). The sweep carries no diffusion: the implicit diffusion follows it ([The implicit
diffusion](#the-implicit-diffusion-on-the-device) below). A cell's neighbours are the slots of its
voxel's neighbours in the run's map of the voxels' slots, 8 bytes per cell in place of the 24 of six
slots stored. Gathered through the map, they cost a round of dependent loads per cell (a step 11 %
longer with beads and 5 % with trees, set 10 at 200 um), which the launch of each wavefront takes
back: beside its own cells it **stages the next wavefront's neighbours**, a thread per cell of the
next wavefront of at most 131 072 cells writing its six neighbours' slots and its held links'
directions and first to a scratch of two halves (32 bytes a cell, 8 MiB at most: two of the largest
wavefront, 2 MiB on set 10 at 200 um), which the next wavefront reads side by side with its words,
off the chain of the values. A tissue cell's word marks the cells with held links (bit 30, always 0
in a fraction of at most 1), so only those load their record. Medians of five alternating runs of
40 steps on an RTX 4090 in single:

| Set 10 at 200 um | Six slots stored | Through the map | Staged | Staged, held bit |
| --- | --- | --- | --- | --- |
| beads | 19.44 ms | 21.67 ms | 20.37 ms | 19.09 ms |
| trees | 27.51 ms | 29.00 ms | 28.30 ms | 26.75 ms |

The held links are numbered by their cell's voxel and direction, and a record of 32 bytes per 28
voxels (the first held link of the 28, then per voxel a byte of the directions of its held links)
gives a cell its own from its voxel in one load; the face of a held link is the boundary face's.
When the sweep still carried an explicit diffusion, recomputing its conductances from the tissue
fractions instead of storing them took 43 % more time.

**The kernel.** One thread takes a cell, in blocks of one warp, one launch per wavefront; a tissue
cell issues the loads of all its faces first, whether they exist or not, which took 24.6 ms of a
step at 200 um where loading behind the branches took 39 ms. The sums, the products and the update
run in the order of the cell's row, the CPU's (a tissue cell's well links first, then its tissue
faces towards \(-z, -y, -x, +x, +y, +z\) and its boundary faces; a node's edges, its balls' links,
its roots: [The trees and the chain](#the-trees-and-the-chain)), and the kernels are compiled
without fused multiply-adds: in
double every operation rounds as on the CPU; in single they are in `float` and each cell's amount in
fixed point ([Precision, balance and determinism](#precision-balance-and-determinism)), and the
wavefront kernel has no instruction in double (a test reads its PTX). The edges and the boundary faces keep their
lists, as the nodes with their rows. A step is one CUDA graph: the launches of the wavefronts, then
the booking of the boundary faces (one thread per face) and, in double, of the continuity (one warp
per brick of the grid and per chunk of the nodes, through the slot of each voxel, in the CPU's
shape; in single each cell books its own in the wavefront). The flows hold the continuity residuals
in double in the order of the bricks (each brick's tissue cells by their
position in it, then the nodes), so that a warp reads them side by side and gathers only the values
at the step's end through the slots (on set 10 with beads at 200 um this, with each lane reading 16
values at once, took the step's extra time over the booking per block of slots it replaced from
0.54 ms to 0.2 ms of 18.9 ms). The step's
length, the parity of the value buffers and the inflows at its start and end are read from a device
buffer, so one graph serves every step.

**The wells.** The sweep finds the well links of the trees mode at each use, one of two ways with
the same bits: from their **compact table** by slot (a 64-bit start per slot, and per link a
32-bit entry, its well above 8 bits and its voxel's samples inside the ball below: 8 bytes per
slot and 4 per link, [The compact table](#the-wavefront-chain)), or **walking the bins** of the
wells' balls (a record of 32 bytes per entry of the bins). Either way the voxels' pressures are
kept (in single a pair of floats, 8 bytes per voxel; in double a double and the voxel's samples
in the lumen, 9 bytes) and each flow \(g\,(p_n - p_v)\) is found again from the ball and the
pressures, the host plan's bits. A run takes the table where the table holds the wells (fewer
than \(2^{24}\)) and the run with it leaves a tenth of the card free (the rule every card keeps)
or takes no more than walking the bins, else it walks the bins: on set 1000 trees at 100 um (the
calibrated perfusion, the trees apart) a run with the table holds 83.0 bytes per voxel at its peak
and takes a step of 93.0 ms on one RTX 4090, walking the bins 61.6 bytes per voxel and 103.7 ms. A
run chooses in its early check, before the perfusion, which counts the need of both (the build of
the flows and the arrays held after it, with every field, the cells and the observation) and the
card's size; the build takes its choice, and the run's summary names it (`well_links`, `table` or
`bins`, [Usage](../../usage.md)). The limit of 64
bytes per voxel bounds the walk of the bins, which a run takes on a card without room for the
table. The perfusion's solve chooses alike for its own table by voxel
([Linear solver](solver.md#on-the-gpu)). In double the flow is in double, rounded
once. In single it is in `float`: the ball's \(G / W\) rounded to `float` once (4 bytes a well),
the voxel's weight, and the difference of the two pressures each held as a pair of floats (`hi`
the pressure rounded to `float`, `lo` the rest rounded, 8 bytes a voxel, the double's),
\((\text{hi}_n - \text{hi}_v) + (\text{lo}_n - \text{lo}_v)\), which has the sign of the exact
difference or is 0 and its rounding, a few `float` ulps of the flow. The sign never turns: rounding
to nearest is monotone, so \(\text{hi}_n > \text{hi}_v\) gives \(p_n > p_v\); where the two `hi`
are equal, \(\text{lo}_n - \text{lo}_v\) is the rounding of \(p_n - p_v\), of its sign or 0; where
they differ, each `lo` is at most half the rounding interval of its `hi`, so \(|\text{lo}_n -
\text{lo}_v|\) does not pass the gap \(|\text{hi}_n - \text{hi}_v|\) (both would have to sit on
rounding ties to adjacent floats, which ties to even excludes), and the float sum of the two
rounded differences keeps the sign of the gap or gives 0. So every link of single precision runs
with the double pressures, and with the faces' flows it forms no cycle: the order built from the
pressures holds. A link of pressures that agree to about \(2^{-48}\) of themselves rounds to 0 in
single (82 of 20 736 pairs of adjacent and nearly adjacent pressures in the host's test); the
residuals in single are summed from the same flows, so the continuity books it. Each way has a
kernel of its own in single (`wavefront_table`, `wavefront_walked`), so the one's code and
registers do not slow the other's step. With the trees apart (the calibrated perfusions) no wavefront
takes a link: the passes before and after the tissue's wavefronts do, a kernel per way each (The
trees apart on the card, [The trees and the chain](#the-trees-and-the-chain)). How the walk was brought from 330 ms a step on set 1000 at
100 um towards 112 ms, and the table built, is in [The wavefront chain](#the-wavefront-chain) (The
walk at the table's speed, The compact table). A node's in-flows from a ball, its continuity
residual and its rate in the Courant number are sums over the ball in the shape of every ball sum
([Perfusion](perfusion.md#trees-mode-terminals-as-wells)): per segment of a row (its voxels
between two of the grid's multiples of 16 along \(x\)) its links left to right, per row its
segments' sums, the rows' sums in a fixed tree, so that the cards holding parts of a ball sum
their segments and the node's sum does not depend on where the ball is cut. In double a node that
some ball's links flow into takes the sum over them in **tasks**: a task is a warp over 32 rows of
the ball's box, a lane per row, which walks its row's links from the ball and sums them in the
fixed tree, and the last task of the node to finish (an integer counter, no float atomics)
combines the tasks' sums in the same tree and finishes the node, as the CPU's sum does, so that
these sums have the same bits too. In single the node sums no link in `float` and has no tasks:
the sum of its in-flows is the build's (summed in double in the shape of every ball sum, rounded
once, 4 bytes a node), and its links' amounts are integers the tissue cells add to the node's as
they find their links (see [Precision, balance and
determinism](#precision-balance-and-determinism)).

**Indices.** Every index that grows with the well links, the balls' rows, their segments, the bins'
entries or the nodes' tasks is 64-bit: the compact table's starts, the starts of the links into the
balls' nodes (counted per row of the boxes, 8 bytes a row, as the build orders the cells), the bins'
offsets (8 bytes a bin) and a task's node's first task (a task of 32 bytes). The indices inside a
card's slab stay 32-bit and are checked from the plan's sizes alone (`check_sizes`, in the run's
early check before its memory and the perfusion): the slots and the voxels with the nodes' ids below
the slots' "none", the nodes below a slot word's ball bit, the voxels' Morton keys, the boundary
faces, and the threads of a wavefront's launch (its cells, a warp per task, the next wavefront's
staged cells); a ball's own rows, segments and samples and a node's own tasks are counted from the
ball or the node. Set 10000 trees at 100 um (6.7e9 well links of the blood, 2.2e9 of the bile) runs
on one card: the bile study over 1800 s on an A100 80 GB of hu-hpc (commit 59358bed, tag
`measured/set10000-a100`) read the compact table in both solves and both sweeps, its steps' peak
69.4 GB (346.9 bytes per voxel, 18 % of the card free), in 2 h 53 min on a node whose CPUs other
jobs oversubscribed, so its times do not compare with other runs (set 1000's transport took 3732 s
on such a node that day against 2077 s on 2026-12-08); on an L40S of 48 GB (commit 2ff17baf, tag
`measured/set10000-l40s`) the blood's solve and both sweeps walked the bins and the bile's solve
read its table, its steps' peak 31.1 GB (155.5 bytes per voxel), in 7 h 7 min with the same results
to the bit, the bins' sweeps 1.6 (the blood's) and 3.1 times (the bile's) as long as the table's
([The hepatobiliary runs](gadoxetate.md#the-hepatobiliary-runs)).

**Volume sources.** Where the perfusion has a volume source ([The implicit
step](#the-implicit-step)), the build of the flows computes each tissue cell's source in the phase
of its rows, as the CPU's plan does: the source's rate times the voxel's tissue fraction and volume
where the voxel's bit is set (every voxel where the source has no bits), rounded to `REAL`, and the
cell's continuity residual net of it. The flows keep the voxels' bits (a byte per 8 voxels, all
set where the source has none) and the rate, not a value per cell (4 bytes a cell in single), and
the sweep finds each cell's source from its voxel's bit and its tissue fraction with the build's
operations, so the same bits. The sweep takes \(q_{\text{out}} = q_{\text{in}} + Q_c\) where the
flows hold a source and \(q_{\text{in}}\) where they hold none, the CPU's operations either way; a
field that is not advected reads no source. A transport on the device refuses a step at which a
tissue cell's sink exceeds what its in-flow carries, \(S_c + \Delta t\, q_{\text{out}} \le 0\),
with the CPU's error naming the first such cell's voxel (in single precision on the sweep's own
denominator in `float`, so exactly where its update would divide by a value not above 0): the flows
are checked once per field's
storage and step longer than the last one carried, the first voxel found by an integer minimum
over the voxels. In double the GPU equals the CPU to the bit with sources too (tests on channels
whose flows carry a secretion or a sink, a channel with the source on half its voxels, and set 10
with trees at 1000 um with a sink its flows do not carry), and in single the balance closes to
1.8e-16.

**Precision.** In single precision the step computes in `float` alone and keeps each cell's amount
in **fixed point**, an `i64` of the unit \(2^{-e}\) mM um^3 ([Precision, balance and
determinism](#precision-balance-and-determinism)), in the 8 bytes a cell the remainder register of
the sums in double took before. The continuity residual of a cell is held in `float` (4 bytes a
cell less), and so is its volume source (in the sweep `float` of the rate and volume times the
tissue fraction). In double the GPU equals the CPU to the bit, and two runs give the same bits in
either precision.

**Measured.** Runs of the release build of the command line tool on 2026-12-06 on one RTX 4090
(single, 32 host threads, 300 s in 1200 steps of 0.25 s with seven output times; the steps' time
from the run's summary, D the depth of the sweep). The studies are set 10, 100 and 1000 in the box
of 100 x 100 x 20 mm, beads of 1200 um or balls of 4000 um, with the perfusion and the field of the
shipped studies of `testdata/studies/voxels`; set 100 (`Rectangle_quad_100`) does not ship with the
repository:

| Case | Cells | D | Step | 1200 steps (300 s) | Run |
| --- | --- | --- | --- | --- | --- |
| set 10 beads, 200 um | 24.9 M | 4700 | 19.4 ms | 23.3 s | 25.5 s |
| set 10 trees, 200 um | 23.6 M | 7818 | 27.4 ms | 32.9 s | 35.0 s |
| set 10 beads, 100 um | 199.4 M | 12 690 | 86.1 ms | **103 s** | 116 s |
| set 100 trees, 100 um | 185.0 M | 11 411 | 90.0 ms | 108 s | 121 s |
| set 1000 trees, 100 um | 181.9 M | 7346 | 133 ms | **159 s** | 183 s |

With the 64-bit indices and the well links from their compact table (commit 59358bed, tag
`measured/set10000-a100`, 2026-12-10, GPU 1 of hu-gpu, 32 host threads) set 1000 trees at 100 um
took 182.3 s end to end, its 1200 steps 159.7 s (133 ms each) at a sweep depth of 14 218; the
scaling design's 120 s is a target of the mid-size fronts' work.

The design's targets are **not met**: 40 s for the plan and the steps of set 10 with beads at 100 um
(106 s, of which the plan phase of the summary 2.6 s: the build of the flows 1.9 s and the field's
arrays and the graph of its step about 0.7 s), 78 s for that run end to end (116 s) and 20 s for set
10 with trees at 200 um end to end (35 s). The steps are 89 % and 94 % of these two runs, so no part
of the run outside them can close the gap. Set 100 and set 1000 at 100 um run in two and three
minutes, within the design's aim of minutes. Before the layout the step of set 10 with beads at 100
um was 296 ms (355 s). The time is not bandwidth: the step moves some 156 bytes a cell (plus 8 for
the start of its links and 12 per well link in the trees mode), 31 GB for set 10 with beads at 100
um, which is 36 % of the card's 1008 GB/s at best, below the design's 50 %; by the bytes the sweep
holds, the least a step reads, it is 17 %. The card's performance counters are open to its
administrators only, so the share of the memory's bandwidth is counted from these bytes and the
times measured:

| Case | Bytes moved | Of 1008 GB/s | Bytes held | Of 1008 GB/s |
| --- | --- | --- | --- | --- |
| set 10 beads, 200 um | 3.9 GB | 20 % | 1.8 GB | 9 % |
| set 10 trees, 200 um | 3.7 GB | 13 % | 1.8 GB | 7 % |
| set 10 beads, 100 um | 31.1 GB | 36 % | 14.5 GB | 17 % |
| set 1000 trees, 100 um | 37.9 GB | 28 % | 19.4 GB | 15 % |

A trace of the steps of set 10 with beads at 100 um (Nsight Systems) shows where the time goes. The
wavefront kernels take 80 ms of the step and the gaps between them 0.6 ms. The 4428 fronts of fewer
than 4096 cells hold 3.5 % of the cells and take 15 ms, some 3.2 us each; the 7047 fronts of 4096
to 32 768 cells hold 59 % of them and take 46 ms (6.7 us each at the median), too few cells each to
fill the card; the 1215 larger fronts hold 38 % and take 19 ms, and there the kernels move 612
GB/s, 61 % of the card's bandwidth (by the bytes they issue, some of them served from the cache).
Three things bound it:

- **The chain of fronts.** A wavefront costs some 3 us at least (a launch within a graph and a
  dependent round trip to memory), whatever its size: for 12 690 fronts about 40 of the 86 ms. A
  persistent kernel that runs the fronts in one launch, with the front's counter or a flag per
  cell, was measured and not adopted: 13 % faster at 200 um but at most 2.2 % at 100 um, as the
  waiting warps take the issue slots of those at work.
- **Double precision.** The card runs `double` at 1/64 of its rate: about 80 operations a cell,
  20 % to 25 % of the step (sums in `float` would save that and the exact balance with it).
  A card with the full rate (A100, H100) would remove most of it.
- **The links of set 1000.** Its 3.35 well links per voxel are read gathered through the table of
  6.5 GB (5.4 GB of links at 8 bytes, 0.7 GB of link starts, 4 bytes for each of the 1.8e8 cells
  and one more, and 0.4 GB of the starts of the 1.0e8 segments of the boxes' rows and the
  padding), which halves the rate of
  its large fronts.

Meeting 40 s asks for a shallower order, fewer and larger fronts (which changes the scheme), or a
card of a higher double rate and a larger cache. Before the limit of 64 bytes per voxel ([In a
run](#in-a-run)), in single precision the buffers of a run held during the steps (the run's log
line of the steps' peak; the CUDA context and the graph of a step aside) took 80.9 bytes per voxel
for set 10 trees at 200 um, 80.7 for set 10 with beads at 200 um and at 100 um, and 107.1 for set 1000 with trees at 100 um (21.4 GB, of which the table of the links
6.5 GB: 5.4 GB of links at 8 bytes, 0.7 GB of link starts, 4 bytes for each of the 1.8e8 cells
and one more, and 0.4 GB of the starts of the 1.0e8 segments of the boxes' rows and the
padding). The output's levels and the
slot of each voxel take 8.9 of these ([Result store](store.md#writing-while-the-transport-steps);
the flows hold the slot once per run for the fields' images and the cells, and the budget counts
it with the output), so the sweep takes 72.0, 71.8, 71.8 and 98.2, and the estimate from the sizes
of its buffers on the budget's basis, the graph of a step included, 75.7, 72.5 (at 100 um) and
98.7. Each was at most 100, as the design then allowed; a transport that is dropped gives its
memory back to the driver. These studies have no volume source: with one the flows then held 4 more
bytes a cell in single (8 in double), now the voxels' bits of the source, a byte per 8 voxels, and
the build the voxels' bits of the source while it computes the cells' sources. The build's own
check counts them, and so does a run's check before the perfusion's solve, from its problem's
source (the secretion of the bile phase). The least free memory of set 1000's run, the minimum of
samples of `nvidia-smi` every 100 ms (the CUDA context of 0.4 GB and the graph included), was
about 3.3 GB of the card's 25.3 GB, 13 %.

### The implicit diffusion on the device

After the graph of a step, a field that diffuses solves its backward Euler diffusion on the device
(`transport/diffusion_gpu.rs`, `kernels/diffusion.cu`), the CPU's solve operation for operation: the
conjugate gradient with its scalars in double on the host, the same preconditioner by the same
diffusion number (Jacobi up to `KAPPA_VCYCLE`, else one V-cycle of the tissue multigrid), the same
stop rules. Every pass of the solve runs in the order of the voxels, a warp per brick of 16^3 voxels
or a thread per voxel, so that a thread reads its voxel's and its neighbours' values side by side;
the passes that read or write the slots' values run in the order of the slots. Its vectors are a
value per voxel of the grid, read only at the tissue cells: the iterate, the residual and the search
direction, and under the V-cycle the preconditioned residual (under Jacobi \(z = r / \text{diag}\)
is recomputed where it is read). The iterate lives in the buffer of the values at the step's start,
which the sweep is done with: where a field diffuses its two buffers of values hold a value per
voxel rather than per cell (0.7 bytes per voxel more on set 1000 at 100 um, whose 1.8e8 cells fill
91 % of its voxels), and the solve holds no copy of the field. The step's first pass takes each
tissue cell's value after the sweep from its slot to its voxel, a thread per slot, the first
iterate. The solution is applied in two passes: a thread per voxel sums its cell's fluxes into a
scratch of 8 bytes per voxel (the buffer of the residual and the search direction, done with), then
a thread per slot reads its cell's sum at its voxel and updates the slot's amount and value. The
slots of a wavefront lie in Morton order, but the grid's neighbours lie in different wavefronts, so
that the voxel of a slot and the slot of a voxel are each scattered over the other's array, and a
pass that crosses between the two pays for it. On set 1000 at 100 um the first iterate's pass over
the slots writes the voxels in 4.6 ms; the application's pass over the slots reads them in 25.6 ms a
slot at a time and in 12.2 ms with 64 slots a thread whose loads are in flight together (20.5 ms by
4, 15.2 by 16), and its pass over the voxels takes 3.5 ms; writing each voxel's sum to its slot
instead took 25.2 ms, and one pass over the voxels that read and wrote each slot 74 ms (in single).
A thread holds its slots' words and sums in registers, so the batch is the most that takes no local
memory, which the driver would reserve for every thread of the card outside the early check's count
(a test reads it for every kernel of the diffusion): 64 slots in single (222 registers), 48 in
double, where 64 took all 255 registers and spilled 56 bytes a thread; in double the pass takes
9.85 ms with 48 against 9.82 with 64 (Nsight Systems, 20 steps of set 1000 trees at 100 um,
2026-12-11). The right-hand side and the product \(A p\) are recomputed where they are read.

**The fine level stores no coefficient.** A byte per voxel holds its samples in the lumen (of 64, or
none for a voxel without a tissue cell) and a bit for a cell with held links. A face's conductance
comes from a table per pair of samples, \(\text{open}\, \text{hmean}(t, t')\) in double rounded to
`REAL` once, the CPU's; a cell's storage over the step from a table per samples, rebuilt when the
step changes; its held links' conductances from their boundary faces, as the sweep reads them. A
cell's diagonal is their sum in `REAL` in the CPU's order: the faces to the tissue cells beside it
towards \(-x, +x, -y, +y, -z, +z\), then its held links in the order of its row, then its storage
over the step. The CPU builds the same coefficients in single precision the same way, in `float`, so
the two hold the same bits. The V-cycle's coarse levels hold their coefficients, built on the device
from the finest level when the step changes (in double sums rounded to `REAL` once, as the CPU's),
and its kernels are the perfusion's multigrid's (`kernels/multigrid.cu`), generic over the level
they read.

**The sums.** Every dot product is a plain sum in double of the products of two `REAL` values (exact
for `float`), in the brick shape of `reduce::grid_sums`: a warp per brick of 16^3 voxels, lane \(j\)
over the voxels \(j, j + 32, \ldots\) in ascending order, the lanes merged in order, the bricks
combined in the fixed tree. The kernels fuse each vector update with the sums that follow it (the
residual's norm and, under Jacobi, \(r \cdot z\) of the new residual in the pass that updates it).
Under Jacobi the step's first pass gives the true residual, the search direction \(p = r /
\text{diag}\) and all four sums of the first iteration, \(b \cdot b\), \(r \cdot r\), \(r \cdot z\)
and \(p \cdot A p\), the last with each neighbour's \(p\) recomputed from its own row (a stencil of
two rings, read from the cache): a step that converges in one iteration, as the vessel sets' do, is
five passes (the first iterate, the first pass, the update and the application's two) and two reads
of the sums by the host; each further iteration adds the direction's and \(p \cdot A p\)'s passes
and a read. Every value is the one the CPU's separate passes compute, the same operations in the
same order, so fusing changes no bit. In double the device's values, amounts, boundary totals and
iteration counts equal the CPU's to the bit (set 10 in both modes at 1000 and 400 um at the default
step; a pulse in a block of 32^3 voxels of 5 um, the same one voxel thick and a box between bead
faces at 700 um^2/s, at 10 s under the V-cycle and at 0.25 ms under Jacobi, several iterations a
step).

**Its cost.** Set 1000 trees at 100 um (1000 x 1000 x 200 voxels, 1.8e8 cells, links stored) in
single for 300 s in 1200 steps of 0.25 s on one RTX 4090 of hu-gpu, the release CLI on 32
threads, three runs alternating with main c24c1fc2 (the explicit diffusion in the sweep), medians
of `summary.json`'s phases, measured on 2026-12-11 at f9f75858: the steps take 176.7 s against
138.1 s (+28 %), the transport phase 180.4 s against 141.9 s and the run 203.3 s against 161.8 s
(+26 %), at a diffusion number of 0.088 by Jacobi in 1.06 iterations a step. This misses the
design's bound of 5 % end to end: a step of the diffusion that converges in one iteration makes
five passes over the grid or its slots (Nsight Systems, the first 20 steps): the first iterate
4.6 ms, the first pass 9.4 ms, the update 9.1 ms, the application 3.5 ms and 12.2 ms, about 39 ms
against the sweep's 97.6 ms; a further iteration adds the direction's 3.4 ms, \(p \cdot A p\)'s
1.8 ms and the update's. The explicit diffusion cost no pass of its own, its fluxes read by the
sweep beside the advection's.

Rebased onto main fd157b96 (the well links read from their compact table, #84), the same case and
harness, three runs alternating with main fd157b96, measured on 2026-12-11 at 53ade68c (both
runs read the well links from the table):

| Run | setup | perfusion | transport (plan / steps / output) | output | total |
| --- | --- | --- | --- | --- | --- |
| main fd157b96, median | 12.09 | 3.25 | 163.09 (3.93 / 159.33 / 0.99) | 6.01 | 186.76 |
| branch 53ade68c, median | 10.07 | 3.02 | 189.35 (3.49 / 185.83 / 0.99) | 5.72 | 211.47 |

The steps take 185.8 s against 159.3 s (+16.6 %, 22 ms a step), the transport phase +16.1 % and
the run +13.2 %, at the same diffusion number of 0.088 by Jacobi in 1.06 iterations a step; each
side's three runs lie within 0.3 s of their median in the steps. Against f9f75858 two things
narrow the ratio: main's own steps take longer with the table than with the stored rows (159.3 s
against 138.1 s), and the time the branch adds per step fell from 32 to 22 ms (not profiled
here). It still misses the design's 5 %.

**The balance in single.** The solution is applied in flux form: in double each cell's amount
\(S u'\) less its faces' and its held links' fluxes \(\Delta t\, D\, (x_c - x_n)\), its value
that amount over its storage; in single each face's flux is rounded once to the field's fixed
point, \(\text{rint}(k\, D\, (x_c - x_n))\) in `float`, the same integer for the two cells it
moves between, taken from each cell's amount, and a held link's units are booked into its boundary
face's totals, so the balance closes exactly as the sweep's does. A cell's value moves by the units
it gave and took over its storage, \(u' + m\, 2^{-e} / S\) in `float`, rather than becoming its
amount over its storage: the sweep carries a cell's remainder, its amount less its storage times
its value, from one step to the next, up to 1e-5 of the value at a front, and a value set from
the amount lost that lag (set 10 trees at 400 um then drifted 1.7e-5 from double's over 20 s,
8.3e-7 with the value moved). A value below 0, which only the solve's tolerance leaves, is set to
0, in single the amount kept. The step's kernels in single,
the V-cycle's smoothing, restriction, prolongation and coarsest solve among them, have no
instruction in double but the dot products' and the coarse levels' build (a test reads the PTX).

**Memory.** Under Jacobi the diffusion takes 9 bytes per voxel in single (two vectors in `float`,
one buffer, and the byte of samples) and its field's values per voxel rather than per cell, and the
sweep no longer keeps a field's diffusive conductances of three
faces per cell (12 bytes a cell). Where a step takes the V-cycle, the preconditioned residual and
the coarse levels add about 7.4 bytes per voxel in single, allocated at the first step that takes
it. A run counts the V-cycle in its early check where twice a full voxel's diffusion number (a
partial voxel's is up to twice it) is above `KAPPA_VCYCLE`. Measured on an RTX 4090 in single
(2026-12-11, at 53ade68c, rebased onto the compact table of main fd157b96), set 10 trees at 200 um
holds 61.9 bytes per voxel at the sweep's peak with the graph walking the bins (69.6 with the
table), and set 1000 trees at 100 um 60.3 walking the bins (80.9 with the table; its perfusion's
solve 61.8 and 83.3), the bins within the 64 of `BYTES_PER_VOXEL_MAX`.

### The wavefront chain

A step of the sweep is one kernel per wavefront in a CUDA graph, each after the one before. A trace
of three steps of set 1000 with trees (Nsight Systems with the graph's kernels traced one by one,
RTX 4090 GPU 1 of hu-gpu, single, measured on 2026-12-08 before the cells of a wavefront were put
in memory order) gives, per wavefront \(d\) of \(c_d\) cells, its kernel's time \(t_d\) and the
gap before it; a least squares fit \(t_d = a + b\, c_d\) splits the chain into a term per wavefront
\(a\) (the launch within the graph, the ramp of the kernel and a cell's chain of dependent loads)
and a term per cell \(b\). The 50 um row is one card's share of the goal's block: a slab of 400 x
2000 x 400 voxels (3.2e8, x from 40 to 60 mm, the terminals there, 804 of 4004, their total
conductance scaled to them), the well links walked as they must be there:

| Case | \(N_w\) | Cells per front: mean, median, largest | Chain | Gaps | \(a\) | \(b\) | \(R^2\) | Floor \(N_w \times 3\) us | Bytes held | Held per time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| set 1000, 100 um, links stored | 7346 | 24 767, 10 859, 93 370 | 221 ms | 0.3 ms | (12.2 us) | (0.72 ns) | 0.30 | 22 ms, 10 % | 16.8 GB | 76 GB/s, 7.6 % |
| set 1000, 100 um, links walked | 7346 | 24 767, 10 859, 93 370 | 372 ms | 0.3 ms | 10.2 us | 1.63 ns | 0.97 | 22 ms, 6 % | 12.4 GB | 33 GB/s, 3.3 % |
| slab of set 1000, 50 um, walked | 13 323 | 21 523, 13 990, 103 555 | 474 ms | 0.6 ms | 5.7 us | 1.39 ns | 0.96 | 40 ms, 8 % | 19.3 GB | 41 GB/s, 4.0 % |

The fit of the stored step is poor (\(R^2\) 0.30: its fronts' times depend on more than their
cells, the tasks of the wells' balls among them), so its \(a\) and \(b\) are no estimate of a fixed and a
per-cell cost; the walked fits are (\(R^2\) 0.96 and 0.97). The floor is the time of a front
of fewer than 256 cells, measured directly (2.7 to 3.5 us), times the fronts: the most that
fewer or persistent launches can save. The bytes held are the sweep's buffers, each counted once;
held per time is a lower bound of the step's traffic, of the card's 1008 GB/s, not the traffic
itself: the 32-byte sector a scattered 4-byte load fetches, the walk of the balls' bins and the
atomics are not counted (the counters of the card are open to its administrators only, and
Nsight Systems samples none of them on hu-gpu). By the size of their fronts:

| Cells per front | 100 um stored: fronts, ms | 100 um walked: ms | 50 um slab walked: fronts, ms |
| --- | --- | --- | --- |
| below 256 | 1011, 2.8 | 3.5 | 3607, 11.5 |
| 256 to 1023 | 757, 3.3 | 9.3 | 406, 5.7 |
| 1024 to 4095 | 895, 7.0 | 15.9 | 761, 11.3 |
| 4096 to 16 383 | 1410, 42.3 | 42.5 | 2425, 64.6 |
| 16 384 to 65 535 | 2188, 96.3 | 147.0 | 5047, 237.9 |
| 65 536 and more | 1085, 68.8 | 153.4 | 1077, 142.2 |

What this says for the design of the chain (fewer or persistent launches; each launch of the
chain is a front's barrier):

- **The launches are not the cost.** Within the graph a kernel starts 0.04 us after the one before
  ends, 0.3 ms of a step. The floor of the fronts, about 3 us each, is 6 to 10 % of a step: a
  persistent sweep or fused small fronts could save at most that, and not all of it, as the
  persistent kernel measured before shows (below 2.2 % at 100 um, [On the GPU](#on-the-gpu)), and
  a barrier across the grid costs about as much as a launch within the graph.
- **The time grows with the cells, within one wave.** A front's kernel runs blocks of one warp
  (32 threads); an RTX 4090 keeps 24 blocks resident on each of its 128 multiprocessors, some 98
  000 cells, so a front of 4096 to 65 535 cells runs in a single wave. Its time grows linearly
  with its cells, at 1.4 to 2.5 ns a cell in the 50 um slab (the walked fit's \(R^2\) 0.96), and
  these fronts take 63 % of its step. The card's counters (below) show that this growth is no
  throughput bound: no unit of the memory runs near its peak, and the time a warp waits for a load
  grows with the loads in flight.
- **What bounds it** is the latency of a cell's chain of scattered loads at the warps a front
  holds, measured with the card's counters on the kernel of today in
  [The bound of the mid-size fronts](#the-bound-of-the-mid-size-fronts).

#### The bound of the mid-size fronts

Nsight Compute (hu-gpu, RTX 4090 GPU 0, 2026-12-11) profiled main at commit 44fa2c35 (the trees
apart, the well links summed in the passes before and after the tissue's fronts, the tissue's
kernel `wavefront` free of the links, 80 registers) on the calibrated set 1000 trees at 100 um
(the shipped `vessels_10_ged_trees` study with set 1000's vessels), single, the links read from
their compact table: every kernel of one step with the caches and clocks as the steps before leave
them (application replay), and windows of three fronts with all sections (kernel replay, caches
flushed, base clocks). The same commit's step is 89.2 ms (the median of 20 steps; 89.08, 89.23 and
89.20 ms in three rounds); a trace of it (Nsight Systems, the graph's kernels one by one) gives
the tissue's 11 607 fronts 57.1 ms, the passes before its 16 parts 13.4 ms, the pass after it 12.0
ms and the trees' 17 launches (a block each) 6.7 ms. The fronts of 4096 to 65 535 cells hold
178.9 M of the tissue's 181.9 M cells and take 53.0 ms of the step: 2.1 us a front (21.0 ms of
10 056 fronts) and 0.18 ns a cell (32.0 ms), \(R^2\) 0.79; no front has 65 536 cells or more.
The step's counters of these fronts (their times under the profiler 19 % longer than in the
trace):

| Cells per front | Fronts | DRAM per cell | DRAM | L2 hits | Warps active | Multiprocessors active | Issue slots used | Waiting for a load (cycles an issue) | Load queue full (cycles an issue) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 to 16 383 | 5333 | 90 B | 210 GB/s, 21 % | 80 % | 9.9 % | 66 % | 7.3 % | 13.3 | 0.5 |
| 16 384 to 65 535 | 4723 | 96 B | 312 GB/s, 31 % | 78 % | 19.7 % | 74 % | 8.1 % | 23.2 | 3.5 |
| 4096 to 65 535 | 10 056 | 94 B | 266 GB/s, 26 % | 79 % | 15.3 % | 70 % | 7.7 % | 18.8 | 2.2 |

The windows, the middle front of three (each unit's throughput as a share of its peak; a request is
a warp's load, which 4 sectors of 32 bytes hold where its 32 lanes read side by side):

| Cells | Time | DRAM | L2 | L1 | Sectors a request | Warps active | Issue slots used | Eligible warps a cycle | Waiting for a load | Load queue full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4992 | 6.8 us | 24 % | 13 % | 4.5 % | 9.7 | 3.8 % | 4.1 % | 0.04 | 16.7 | 0.0 |
| 9952 | 10.2 us | 31 % | 18 % | 5.7 % | 9.6 | 7.6 % | 3.0 % | 0.03 | 30.9 | 0.0 |
| 14 976 | 13.2 us | 36 % | 20 % | 6.5 % | 9.6 | 11.4 % | 3.0 % | 0.03 | 42.1 | 1.3 |
| 19 904 | 16.5 us | 38 % | 22 % | 6.9 % | 9.6 | 15.5 % | 2.9 % | 0.03 | 52.3 | 7.4 |
| 29 920 | 25.6 us | 38 % | 23 % | 7.0 % | 9.7 | 24.6 % | 2.6 % | 0.03 | 72.7 | 35.2 |
| 54 400 | 38.5 us | 42 % | 26 % | 8.2 % | 9.8 | 41.6 % | 3.1 % | 0.04 | 97.4 | 55.0 |

What bounds them, unit by unit:

- **Not the memory's bandwidth.** The mid-size fronts move 94 bytes a cell from the memory, at 26
  % of its 1008 GB/s over the step (21 to 42 % in the windows, their caches flushed); the passes
  of the same step on the same card read 714 and 727 GB/s (71 and 72 %), so the card's memory
  gives three times what the fronts take. The L2 cache (13 to 26 %) and the L1 (4.5 to 8 %) are
  further from their peaks.
- **Not the atomics, not the walk.** The integer atomics of the cells, warp-combined, are 0.015
  sectors a cell; no cell of the tissue walks a link, and the tissue's counters are the same with
  the links read from the table and walked in the bins.
- **The latency of a cell's loads at the warps a front holds.** The warps wait for their loads
  (13 to 97 cycles an issued instruction), 3 to 8 % of the issue slots are used, and 0.03 to 0.04
  warps a cycle are ready. A front of \(c\) cells runs \(c\) threads and as many staged for the
  next front, a warp a block: a front of 15 000 cells holds some 7 warps a multiprocessor (11 % of
  48), and only the 115 fronts above some 49 000 cells reach the 24 blocks of one warp a
  multiprocessor keeps (50 %), where the load queue fills (55 cycles an issue at 54 400 cells).
  A warp's load touches 9.6 sectors where 4 would hold it: the 32 lanes read the words of
  scattered cells. A multiprocessor is busy 70 % of a front's cycles; the rest is the ramp and the
  tail of the front's chain of dependent loads, the term of 2.1 us a front (21 ms of the step, 24
  % of it).

The passes (25.4 ms, 28 % of the step) are bound by the memory's bandwidth (9.8 and 8.6 GB at 72
and 71 %); the trees' launches (6.7 ms, 8 %) by a block's barriers between their fronts (one
multiprocessor of the 128 busy, the barrier 20 to 109 cycles an issue).

What this bound points to (the next levers, each kept only where faster at equal bits): a front's
cells side by side in memory, so that a warp's loads touch fewer sectors and each waits less; fewer
dependent loads a cell, which shortens the term per front; and more independent values a cell (the
same chain of loads serving several fields) to hide the same latency. Blocks of 64 or 128 threads
add no warps to a front below some 49 000 cells, which hold 97 % of the cells; fewer bytes a cell
pay only as fewer loads. The goal for these levers: the step of set 1000 at 100 um (single, table,
one RTX 4090) at most **80 ms**: the term per cell of the mid-size fronts (32.0 ms) brought to
their memory traffic (94 bytes a cell, 16.8 GB) at the 72 % of 1008 GB/s the passes reach on the
same card (23.1 ms), every other part of the step as measured (89.2 - 32.0 + 23.1 = 80.3 ms).

**The cells of a wavefront in memory order.** Before, a wavefront's cells were in the order of
their voxels: consecutive in a front are cells of a surface across many rows, so a warp's 32 lanes
read 32 rows' neighbours and walk up to 32 bins of the wells' balls, each its own trip count. In the
Morton order of their voxels ([The upwind graph and its order](#the-upwind-graph-and-its-order))
a warp's cells lie in a small box of the grid. The values and the amounts are the same bits (no
value depends on the order within a front; the integer amounts commute), so no pin moved. The
traced chain fell from 221 to 158 ms stored and from 372 to 315 ms walked, the term per cell from
0.72 to 0.46 ns stored (a poor fit, as above) and from 1.63 to 1.33 ns walked, the walked term
per front not at all (10.2 to 9.8 us): what more cells sharing their sectors does. The steps,
alternating three rounds against the order of the voxels on GPU 1 (median of 20 steps each, the
build of the flows included in neither):

| Case | Order of the voxels (3 rounds) | Morton order (3 rounds) | Median |
| --- | --- | --- | --- |
| set 1000 trees, 100 um, links stored | 230.9, 231.1, 231.1 ms | 164.8, 165.0, 164.8 ms | -28.7 % |
| set 1000 trees, 100 um, links walked | 389.8, 390.6, 389.7 ms | 329.8, 330.4, 329.8 ms | -15.4 % |
| set 10 beads, 100 um | 76.9, 76.8, 76.8 ms | 62.5, 62.4, 62.5 ms | -18.7 % |
| set 10 trees, 200 um | 22.3, 22.3, 22.3 ms | 21.8, 21.8, 21.8 ms | -2.5 % |

The slab of set 1000 at 50 um, links walked, takes 520.7 ms a step in the order of the voxels and
446.1 ms in the Morton order (two alternating rounds each, -14.3 %): 625 and 535 s for 1200 steps of
one pass on one card, before the passes across the cuts, the perfusion and the output.

Warp-aggregated node atomics (`__match_any_sync` on the node's slot, the group's units summed in
three 21-bit parts with `__reduce_add_sync`, one atomic per group) were tried on the walked step
in Morton order and not kept: 345 ms without, 387 ms with (two rounds each), as the warp's
collectives on every link cost more than the atomics they save.

**The walk at the table's speed.** The walked step was to reach the stored one (scaling design,
goal 1: a step of set 1000 trees at 100 um no slower than 112 ms, its chain no slower than
221 ms), so that the table could go. Measured first on main (RTX 4090, GPU 1 of hu-gpu, single,
a step the mean of 20 after a warm one, a chain the wavefronts' kernels of one step in an Nsight
Systems trace with the graph's kernels traced one by one): stored 112.3 ms, chain 100.6 ms;
walked 330.2 ms, chain 315.0 ms; the walked kernel with its walk stubbed out (no link at all)
69.4 ms. A walk passed 9.8 balls of its bin for 4.0 links (1.4 into the cell, 2.6 out of it), and
one tissue cell in ten had more than the 4 links out it kept and walked again. A profile with the
card's counters (Nsight Compute, set 1000 at 100 um, the build before the levers) puts the walked
kernel's time in the stalls on its loads (long scoreboard), with 6.4 times the load requests of
the stored kernel and 3.2 times its instructions on a front of 170 000 cells. The levers, each
measured alone against the one before, each with the same bits (the CPU's in double, the stored
links' in single, `SWEEP_TREES_400_FLOAT_BITS` unchanged), the bytes those of the bins' records:

| Lever | Step | Chain | Bins' records |
| --- | --- | --- | --- |
| main, walked | 330.2 ms | 315.0 ms | none |
| 1. each entry of the bins holds what the walk needs of its ball (48 bytes: box, well, node, its slot, `G / W`, the node's pressure pair, the box's first row): one load per ball in place of five | 294.9 ms | 281.6 ms | 1 482 825 entries of 48 bytes, 0.36 bytes per voxel |
| 2. a bin lists the balls that reach it, not those whose box alone meets it: 6.3 balls a walk | 248.9 ms | 237.9 ms | 934 182 of 48 bytes, 0.22 |
| 3. a voxel within the radius less the reach of its samples (and 1/64 voxel) is wholly in, one beyond the radius and that reach wholly out, from the distance to the ball's centre in float: the row read only between | 209.7 ms | 200.3 ms | 934 182 of 48 bytes, 0.22 |
| 4. 16 links out kept (almost no cell walks again) and 16 balls taken at a time (nearly every bin in one round of loads) | 160.6 ms | 153.8 ms | 934 182 of 48 bytes, 0.22 |
| 5. the record in one sector of 32 bytes (the centre from the bin's corner; the node from the ball as a link out is kept) | 159.8 ms | 152.9 ms | 934 182 of 32 bytes, 0.15 |

Tried and not kept, each against the lever before it: bins of a sixteenth of the widest box
(211.6 ms at lever 3, more balls listed and no fewer rounds); the loads through the read-only
cache (207.2 ms at lever 3, 160.3 at lever 4); 8, 12 or 32 balls at a time (170.6, 165.6 and
290.2 ms, the last spilling its registers); the samples of a voxel near a ball's surface counted
in float, the row read only where a sample lies within 1/4096 voxel of the radius (162.5 against
160.3 ms at 16 at a time); blocks of 64 threads held to 64 registers (300.7 ms); the record read
in two halves, the second only for the balls that hold the voxel (164.2 ms). The pre-walk window,
the walk of a window of fronts ahead of the chain into a buffer on a stream of its
own (+1 to 2 bytes per voxel), was built as a prototype and measured: the walk of the whole grid alone takes 31.5 ms (45 ms writing
the links), but the chain reading the links from the window takes 145 ms alone and the step
190 to 233 ms with the windows walked beside it, so it is no lever here. With the integer atomics
of the links on the nodes left out (wrong amounts, a bound) the step of lever 4 takes 147.5 ms.

Measured last, three rounds alternating main and the branch on GPU 1: stored on main 112.33,
112.30 and 112.34 ms (chains 100.71, 100.59 and 100.60 ms), walked on the branch 159.90, 159.80
and 159.89 ms (chains 153.17, 152.85 and 152.97 ms); the medians 112.33 and 159.89 ms, chains
100.60 and 152.97 ms. Against the stored chain measured here (100.6 ms; the design's 221 ms is
the figure before the Morton order of the fronts) the walked chain is 52.4 ms (52 %) longer; the
step misses its 112 ms by 47.9 ms (43 %), and 1.25 times it (140 ms) as well, so the walk alone
does not let the table go. The
bins' records take 0.15 bytes per voxel: a run of set 1000 at 100 um with its links walked holds
62.22 bytes per voxel at its peak (62.08 before), within the 64. What is left of the step: the
kernel's work beside the walk (69.4 ms with no walk, more at the walk's registers), the walk of 6.3
balls a cell, and the integer atomics of the links out (some 13 ms). The walk now holds 226
registers a thread (8 warps of a multiprocessor's 48, 24 before), and its time is the latency of
its rounds of loads.

**The compact table.** The walk missing 140 ms, the fallback of the scaling design was built: the
well links in a compact table, 64-bit starts and a 32-bit entry per link (its well above 8 bits,
its voxel's samples inside the ball below, so wells up to 2^24), each link's flow found again from
the ball's `G / W`, the node's and the voxel's pressures at each use, with the bits of the stored
links (`SWEEP_TREES_400_FLOAT_BITS` and the double pins unchanged; the table, the walk of the bins
and the stored links give the same flows, residuals, states and sums on set 10 trees at 400 um in
single and in double). The perfusion's solve keeps a table by voxel where it keeps its links; the
sweep's is by slot, so the cells of a front read their rows side by side. A run reads the table
where it holds the wells and walks the bins otherwise, with the same bits. The configurations,
each a single run of the step (ms) on set 1000 trees at 100 um, each named by what differs:

| Configuration | Links at a time: step |
| --- | --- |
| rows by voxel (read through each slot's voxel), the samples inside from the ball's centre and row, 16 links out kept | 4: 247.7 |
| rows by slot, the samples inside packed in the entry, 16 kept | 2: 145.6, 4: 138.2, 6: 135.6, 8: 130.5, 10: 134.4, 12: 121.7, 14: 121.9, 16: 123.4 |
| the same, 4, 8, 12 or 24 kept | at 4: 143.4 (4 kept), 140.8 (8); at 8: 132.7 (8), 130.3 (24); at 12: 121.6 (12) |
| none kept, the links out read again from the table | 4: 128.8, 8: 122.7, 12: 117.1, 16: 122.0 |
| none kept, the nodes' values and amounts fetched into the L1 cache as a link out is met, one block a multiprocessor stated | 8: 121.5, 10: 116.1, 12: 114.6, 14: 113.5, 16: 115.2 |
| the same, the nodes' values alone fetched | 12: 114.3, 14: 113.4 |
| none kept, values and amounts fetched, the row's start loaded with the faces' | 12: 114.7, 14: 112.8, 16: 114.4 |
| as built: none kept, the values alone fetched, the start loaded with the faces', one block stated | 14: 112.5 to 112.7 (114.6 without the block stated, 168 registers in place of 176) |

Not kept: the voxel's pressure loaded with the faces' too (121.8 against 118.6 at 8, none kept,
nothing fetched); a ball's record of 16 bytes, its node read from its slot's word (115.2 against
114.6 as built but without the block stated); fewer registers forced (127.0 at 96 and 141.5 at
80, against 118.6 at 8, none kept, nothing fetched). Variants that should compile alike moved the step by up to 8
ms; repeated runs of one build agree to 0.1 ms.

Three rounds alternating on GPU 1: stored on main 112.38, 112.30 and 112.54 ms (chains 100.59,
100.61 and 100.57 ms), the walk of the bins (commit cb44cf6c, tag `measured/walk-bins-step`) 159.87,
159.81 and 159.86 ms (chains 152.91, 152.86 and 152.97), the compact table as built 112.71, 112.64
and 112.67 ms (chains 107.73, 107.75 and 107.77); the medians 112.38, 159.86 and 112.67 ms, chains
100.59, 152.91 and 107.75 ms. The table misses the 112 ms by 0.67 ms (0.6 %), its chain is 7.2 ms
(7 %) longer than the stored one, and it is 47 ms faster than the walk. Its bytes: 8 per slot and 4
per link, 20.7 bytes per voxel on set 1000 trees at 100 um (1.82e8 slots, 6.73e8 links), so a run of
it holds 82.8 bytes per voxel at its peak (62.2 walking the bins), above the 64; set 10000 trees at
100 um (6.7e9 links) takes about 28.4 GB for its table. By the user's ruling of 2026-12-10 both ways
stay, a run taking the table where it fits on its card and the walk of the bins otherwise ([The
wells](#on-the-gpu)), and the stored links (8 bytes per link and 32-bit starts, 99.4 bytes per voxel
at the peak on set 1000 trees at 100 um) went: the table is as fast and smaller. In single the walk
keeps no voxel's samples in the lumen (a node's rate in the Courant number is the build's sum of its
in-flows, the sweep's own, so no node walks its rows there), 1 byte per voxel less: set 1000 at
100 um holds 81.8 bytes per voxel with the table and 61.2 walking the bins, set 10 trees at 200 um
71.5 and 63.8. Without the stored links' code the compiler schedules the two kernels otherwise:
three rounds alternating on GPU 2, the table 116.75, 116.87 and 116.85 ms against 112.46, 112.67 and
112.65 ms before (commit 34ad93cf, tag `measured/table-step`), the bins 163.32, 163.28 and 163.28 ms
against 160.25, 160.23 and 160.26 ms, the same bits. The stored links' loop put back, dead (its
pointers null), gives the table 112.12 ms; neither a compiler barrier in its place (116.67 ms), the
old kernel argument's size (116.90), 10, 12 or 16 links at a time (119.66, 119.61, 120.92), the
launch bound without its one block (116.98) nor the table's start loaded first (121.11) does.

### The trees and the chain

Before the trees were taken apart (main 3f314650), the vessel nodes shared the chain with the
tissue: a node's depth counted the tissue upwind of it and the tissue's counted the nodes, so the
trees lengthened the chain beyond the tissue's own fronts (14 218 fronts on set 1000 trees at 100 um
against the tissue's own 11 607). Two ways to take them off it were measured, by a model of the
chain's time, before either was built, so that a way that would not gain was never written into the
engine (the model's error is caught by the step timed on the card, below); the code of both
measurements is kept at the tag `measured/scale-t5` (commit 21785d66), not in the engine.

**The trees apart (branch S).** In each pass the A and P nodes are swept first, each tree in its
own pressure order (`SweepOrder::of_tree`), then the tissue in its own (`SweepOrder::of_tissue`,
depths from upwind tissue alone), then the V nodes (`Partition::trees_apart`; the slabs and blocks
are unchanged, `Partition::whole(dims).trees_apart()` is the split on one card). A link against
that order reads last pass's value: a ball voxel draining into an A or P node, and a V node feeding
tissue (a venous ball with a voxel below its node's pressure). The passes follow the crossing rule
(`FlowOrder::crossings`, `PartedSweep`):

```text
A or P node n: x_n = max over upwind: x_m (edge from node m), x_v + 1 (ball link from voxel v), 0 (root)
tissue v in part Q: x_v = max over upwind: x_u + [part(u) != Q] (tissue u), x_n (A or P node n),
                    x_n + 1 (V node n: a venous ball feeding tissue, which puts the V tree in the passes)
V node n: x_n = max over upwind: x_m (edge), x_v (ball link from voxel v)
passes = 1 + max over tissue v of x_v
```

The V tree is swept once after the last pass where no V node feeds tissue, else in every pass. On
the CPU emulation (`partition::emulate`) the repeated passes settle to the one chain's bits in
single and in double (`tests/tree_split.rs`: set 10 trees at 400 um whole and in three slabs, a
venous ball feeding tissue).

**Runs of nodes (branch R).** A node whose only upwind node is \(m\) continues \(m\)'s run in
\(m\)'s front, swept after \(m\) by the same thread:
\(\text{depth}(n) = \max(\text{depth}(m), \max_{\text{other upwind } u} \text{depth}(u) + 1)\)
(`SweepOrder::with_node_runs` at the tag `measured/scale-t5`). A run so holds a whole subtree below
a node no voxel drains into: on set 1000 at 100 um its longest is the A tree whole (59 964 nodes, in
the first front). The node chains (`SweepOrder::with_node_chains` there) stop a run at a branching
(a node continues its upwind node's run only where it is that node's only downwind node), so a run
is the pieces of one vessel segment between two branchings (241 nodes at most there). A front
holding a run of \(L\) nodes takes \(a + \max(b\,c, s\,(L - 1))\), \(s\) the time of one node on the
run's thread (its chain of dependent loads), which no trace gives yet; the table gives the \(s\) at
which the runs take today's time.

**The model.** \(t = \sum_d (a + b\, c_d)\) over the fronts of every pass (`transport::chain_model`
at the tag `measured/scale-t5`), with the fit of the walked chain after the walk's levers: a trace
of set 1000 trees at 100 um on the calibrated perfusion (below; Nsight Systems, the graph's kernels
traced one by one, RTX 4090 GPU 4 of hu-gpu, single, 2026-12-11, step 2 of 3) gives \(a\) = 8.13 us
and \(b\) = 0.419 ns walking the bins (chain 191.8 ms, \(R^2\) 0.72), \(a\) = 5.76 us and \(b\) =
0.261 ns reading the table (chain 129.3 ms, \(R^2\) 0.78). The fits are poorer than before the
calibration (0.96): the balls' links, about half of a step, make a front's time depend on more than
its cells. The fronts of fewer than 256 cells, which all the trees' fronts are, take 3.3 us walking
(3.15 us with the table), well below \(a\): the model overstates what the trees' own fronts cost.
The split's chain with whole-part repeats is the mean passes on data times the A and P trees' and
the tissue's fronts, plus the V tree's once; the partial one starts each repeat at the first front
of each part that a cell computed in this pass or the one before (an upper bound of what reads a
changed value).

**Measured** with the example `tree_split` at commit 21785d66 (tag `measured/scale-t5`, where the
example is kept; 32 threads of hu-gpu, the perfusion and the states before the measured steps on one
RTX 4090 in single) on the calibrated perfusion, the shipped study
`testdata/studies/voxels/vessels_10_ged_trees.study.json` (its terminal conductances per tree,
\(k_{across}\) 2000), its vessels swapped for sets 1000 and 10000
(`scripts/slurm/derive_study.py --vessels`), at 100 um; the passes on data at every step of the
first 5 s and at 30 and 120 s (\(\Delta t\) 0.25 s). The chains modelled with the walked fit (the
share against today's in brackets), and the serial cost per node at which the runs take today's
time. Set 10000's row was measured by the same commit in hu-hpc's job 1701251 (32 CPUs and an A100
80 GB of `gpu_a100`, the passes on data at 0, 5 and 30 s): its fronts and passes are those of the
order, which no card changes, and its chains are modelled with the same fits as the other rows.

| | Set 10 | Set 1000 | Set 10000 |
| --- | --- | --- | --- |
| Tissue cells, nodes | 188 371 854, 11 067 | 181 760 302, 179 449 | 180 450 856, 841 515 |
| Fronts today, tissue alone | 16 865, 15 025 | 14 218, 11 607 | 15 119, 12 447 |
| Fronts of the A and P trees together, of V | 1852, 1324 | 2126, 1847 | 2142, 2096 |
| Fronts with node runs, with node chains | 15 030, 15 035 | 11 635, 11 716 | 12 529, 12 688 |
| Longest run: runs, chains (nodes) | 3928, 607 | 59 964, 241 | 280 748, 125 |
| Run cells beyond the first of each front's longest: runs, chains | 7798, 7643 | 112 569, 60 980 | 446 838, 176 012 |
| Ball voxels draining into A and P nodes, V nodes feeding tissue | 0, 0 (of 6 158 655 links) | 0, 0 (of 672 763 228) | 0, 0 (of 6 708 172 672) |
| Passes: structural; on data max, mean | 1; 1, 1.000 (22 steps) | 1; 1, 1.000 (22 steps) | 1; 1, 1.000 (3 steps) |
| Today (ms) | 216.0 | 191.8 | 198.9 |
| Split, whole-part repeats = from the first front read | 227.0 (+5.1 %) | 202.9 (+5.8 %) | 211.6 (+6.4 %) |
| Node runs; break-even \(s\) | 201.1 (-6.9 %); 1.9 us | 170.8 (-11.0 %); 254 ns | 177.8 (-10.6 %); 75 ns |
| Node chains; break-even \(s\) | 201.2 (-6.9 %); 1.95 us | 171.5 (-10.6 %); 478 ns | 179.1 (-9.9 %); 355 ns |
| The same with the table's fit: today, split, runs, chains | 146.2, 153.9, 135.7, 135.7 | 129.3, 137.2, 114.5, 114.9 | 134.4, 143.4, 119.5, 120.4 |

Today's chain on set 1000 is the traced one (191.8 and 129.3 ms): a least-squares fit with an
intercept reproduces the traced sum by construction, so the row checks nothing. Set 10000's is
modelled, not traced: the table's fit, which the job did not print, is \(a\) times the fronts plus
\(b\) times the cells of each order (the walked fit so gives the job's figures).

The study the earlier measurements of this page took for set 1000 trees at 100 um
(`trees1000_100.study.json`: \(k_{across}\) 107.4 and the arterial terminal conductance alone, the
perfusion before its calibration) sends some 58 times the liver's flow through the block and runs
the portal tree backwards: 205 088 100 of its 672 763 228 well links (30.5 %) drain ball voxels
into 1000 A and P nodes, the split takes 23 passes by structure and 4 to 5 on data (mean 4.3 over
the first 5 s at \(\Delta t\) 0.5 s), and its chain is 7348 fronts (tissue alone 4267, node runs
5087, node chains 5144). With its own walked fit (\(a\) 5.94 us, \(b\) 0.621 ns, \(R^2\) 0.96,
chain 156.7 ms) the split models 659.9 ms against today's 156.6, node runs 143.2 and node chains
143.5 ms: the same ranking.

**The decision.** The model ranks the node runs (branch R, -11 % on set
1000) above the split (branch S, +5.8 %), but both keep the well links on the chain, and the links
are about half of every step: a spike (round 3, outside the repository, 2026-12-11) took them off
it. It sweeps the trees apart in this section's order, the A and P nodes first, the tissue, the V
nodes last, and sums the well links in passes before and after the sweep, so that the chain runs a
tissue kernel without links (74 registers against 174). The step reading the table, the median of
three alternating rounds of 20 timed steps on one RTX 4090 of hu-gpu, single, on the calibrated
perfusion at 100 um:

| Step (ms) | Set 1000 | Set 10 |
| --- | --- | --- |
| Today | 128.6 | 109.3 |
| Trees apart, links in passes, an atomic per link | 115.1 | 68.9 |
| The same, the atomics combined within a warp | 90.0 (-30 %) | 67.5 (-38 %) |
| The same without the nodes' atomics (the floor) | 90.0 | 67.7 |
| The passes after step \(n\) and before \(n + 1\) fused (timing only) | 83.6 | 67.6 |

Its values equal a sweep that sums each cell's link in-flows before its faces bit for bit, and
today's to 4.9e-7 mM on a 0.5 mM field, the fixed-point balance exact. The CPU and the card build
this order with the warp-combined passes, as the spike measured it faster than either branch alone
(set 1000 128.6 to 90.0 ms a step, set 10 109.3 to 67.5, against branch R's modelled -11 %); the
runs of nodes were measured on top of it for the trees' own fronts on the card and dropped (below).
The goal's gate is set from the spike's row within 10 %, the spike's measured step with a margin for
what the engine adds to it: on the calibrated perfusion at 100 um, single, one RTX 4090, table
links, a step of set 1000 trees at most 99 ms (90.0 measured) and of set 10 at most 74 ms (67.5
measured), with an end-to-end time measured with the device's sweep (below, The trees apart on the
card).

**The trees apart on the CPU.** The CPU's sweep takes this order as its own
(`TransportPlan::trees_apart`, `TreesApart`): one order holds the A and P nodes' wavefronts (each
node's depth from the upwind nodes of its tree, the two trees side by side), then the tissue's (each
cell's depth from its upwind tissue cells), then the V nodes' (and the B tree's in the bile phase),
built from the plan's own order without the pressures. A step sweeps:

1. the A and P nodes, in their wavefronts (no tissue drains into them, so their in-flows come from
   upwind nodes and roots alone);
2. the pass before the tissue: each tissue cell's in-flows from the nodes of its well links and their
   advected amounts, \(\sum q\) and \(\sum q\, u'_n\), summed from 0 in the order of the wells
   (`sweep::links_before`; in single precision also the units they carry, each a fixed-point
   integer);
3. the tissue, in its wavefronts, each cell starting from its pre-summed in-flows and then summing
   its faces and its boundary faces, no well link on the chain;
4. the pass after the tissue: each V terminal's in-flows from the voxels its ball drains, in the
   shape of every ball sum (`sweep::balls_after`: per segment of the ball's rows, the rows combined
   in the fixed tree; in single precision integer units, in any order);
5. the V nodes, in their wavefronts, each adding its balls' pre-summed in-flows after its edges;
6. the booking, as before.

**Links first.** For the trees apart to equal the one chain bit for bit, the chain's tissue cell
sums its well links' in-flows before its faces, as the pass before the tissue does: the reference
itself moved to this order (`sweep::sums_in`, and the single precision emulation's
`Fixed::links_in`, which a device's pass before the tissue mirrors). A node keeps its order (its
edges, its balls, its roots). The CPU in double, the single precision emulation and the device all
take this order. The values moved by the rounding of the sums alone, the balance exact: on set 10
trees at 400 um after 80 steps of 0.25 s by at most 5.6e-16 mM in double and 3.0e-7 mM in single
(the emulation of a device, 6.0e-7 of the 0.5 mM field), at 1000 um after 40 steps by 3.3e-16 and
2.4e-7 mM; the sweep's extracts at 1000 um (`testdata/voxels/sweep`) hold to their 1e-12, and only
the hash of the trees' state at 1000 um was pinned again.

**Draining terminals: the chain, chosen before the run.** The order holds only where every flow
runs from an earlier phase or the same one. Where a tissue voxel drains into an A or P terminal (the
perfusion before the calibration drains 30.5 % of set 1000's links so, and set 10's frozen explicit
references some) or a V terminal's ball feeds tissue (a venous ball with a voxel below its node's
pressure), the plan finds it while it builds the order apart and keeps the trees in the one chain
with the links on it (`TransportPlan::trees_apart` is `None`): the run's results are right and the
same bits, its step slower. Refusing such a study would refuse perfusions that are physical (a
terminal whose ball reaches tissue at a higher pressure) and the frozen references the accuracy
tests compare with; the chain is the reference the trees apart are tested against anyway, so the
fallback costs no second sum. The summary names the order of each field's sweep
(`transport[].order`, `trees_apart` or `chain`), on the CPU and on a CUDA device alike.

**The trees apart on the card.** The device builds the same order from its own flows
(`device_plan.rs`, `plan.cu`): the build's count of the well links per row of the balls' boxes
flags each well whose links flow into its node and each whose links flow out of it; with the
nodes' edges (an edge from a later phase's node) these decide, as on the CPU, whether the trees go
apart or stay on the one chain. Apart, `depths_apart` gives each cell its depth within its phase (A
and P nodes, tissue, V and B nodes) from its upwind cells of the same phase alone, without links
and ball voxels, and `apart_levels` moves each phase's wavefronts behind the earlier phases'
(\(F_0\), \(F_0 + F_1\)): the depths and wavefronts equal the CPU's
(`the_device_depths_apart_equal_the_cpu_orders`). The pass still checks every upwind cell's
pressure as the CPU's order does before it takes the trees apart, a tissue cell's links' nodes
among them and, once per ball before the depths, the voxels whose links flow into a ball's node:
a link against the pressures is refused on both, naming the same cells
(`a_well_link_against_the_pressures_is_refused_as_the_cpu_refuses_it`). A step then launches:

1. the A and P nodes' wavefronts, up to 256 of them in one launch of one block
   (`tree_wavefronts`, the block synchronised between the wavefronts, each wavefront's nodes a
   thread each: a launch per wavefront cost a node of the step's graph, some 7 kB, and a launch's
   latency);
2. before each part of the tissue's wavefronts, the pass before it (`links_before_table` or
   `links_before_bins`, a thread per tissue cell): each cell's in-flows from its links' nodes and
   their advected amounts, summed from 0 in the order of the wells as `Fixed::links_in` and
   `sweep::links_before` sum them. In single the lanes of a warp take their links together, a link
   each at a time, and take the links' units from the nodes' amounts with integer atomics combined
   within the warp per node (the lanes of one node sum by shuffles, one atomic per node); a cell's
   sums are 16 bytes (`LinksIn`: two floats and the units, an i64), whose units the tissue's kernel
   adds to the cell's own amount (an integer sum, the same in any order). In double each thread
   sums its own links (two doubles), no atomics;
3. the tissue's wavefronts in the kernel `wavefront`, which has no link code (70 registers against
   the table chain's 192): a tissue cell starts its sums from its pass's (a tissue cell launched
   with wells but without its part's sums traps, rather than sweep on without its links);
4. the pass after the tissue: in single each tissue cell's links out (`links_after_table` or
   `links_after_bins`), their units at the cell's new value added to the nodes' amounts and even
   amounts (integer atomics combined within the warp) and taken from the cell's; in double the
   balls' in-flows into their nodes (`balls_after`, a warp per task over 32 rows of a ball's box,
   the rows summed in the fixed tree of every ball sum, two doubles per well);
5. the V and B nodes' wavefronts, as the A and P nodes' up to 256 in one launch, a node adding its
   balls' sums after its edges in the order of its wells (`node_balls`, double; in single the
   node's amount holds them already).

The parts of the tissue's wavefronts are whole wavefronts of at most \(\max(\lceil T / P \rceil,
\text{largest front})\) cells together (\(T\) the tissue cells), so the sums of one part are held at
a time, 16 bytes a cell (two floats and the units in single, two doubles in double), where sums for
every cell would take 16 bytes a cell and break the limit of 64 bytes per voxel the bins keep.
Reading the table \(P = 16\), a byte per tissue cell; walking the bins, the limit's way, \(P =
256\), a 16th of a byte: a launch of a pass ends with its slowest warps, so parts cost time (256 in
place of 128 took 2.3 ms a step more on set 1000 at 100 um walking the bins, 64 in place of 16
reading the table 2.5 ms). The table's 16 parts were not timed against sums for every tissue cell at
once (one part), which would hold 16 bytes for every tissue cell, 2.9 GB on set 1000 at 100 um
against a 16th of it, and may move a run off the table by the tenth of the card it keeps free.
Before its first step the transport flags the links of each group of 32 slots, two bits a group from
the passes' own flows (`link_flags_table` or `link_flags_bins`): a link in, a link out. The passes
skip the groups without, and a tissue cell of a group without a link in reads no sum; the cells of a
group, side by side in their wavefront's Morton order, mostly lie in the same balls or in none. On
set 10 at 100 um, where 4.3 million of 188 million tissue cells have a link in, the flags took the
step from 87.6 to 66.5 ms, on set 1000 (163 million of 182 million) from 93.4 to 91.5 ms (flags per
cell, which took a quarter of a byte a cell; per group set 10 takes 0.6 ms less, set 1000 0.9 ms
more). Each launch of a step is a node of its graph of some 7 kB, each wavefront and each pass of
the order apart one of its own at first: at e616af98 (tag `measured/scale-t7`) the graph of set 10
at 200 um took 52.4 MB against the chain's 46.3, and the flows and the sweep 63.46 bytes per voxel
at their peak walking the bins, 63.97 with a volume source and the output's buffers, a margin of
0.03 bytes per voxel. The trees' wavefronts launched up to 256 at once leave 5950 launches for the
7240 wavefronts and the graph at 41.9 MB, and the staged neighbours' scratch is two of the largest
wavefront at most (2 MiB on set 10 at 200 um, 8 MiB before). Measured at 46fd1adc (tag
`measured/scale-pr2-trees`) on an RTX 4090 of hu-gpu, walking the bins on set 10 trees at 200 um,
the flows and the sweep hold 63.04 bytes per voxel at their peak, 63.17 with a volume source
(`the_sweep_takes_at_most_64_bytes_per_voxel_in_single`), 63.43 and 63.55 with the output's buffers
(`the_output_stays_within_64_bytes_per_voxel_with_the_sweep`), and every phase of a run 63.43
(`the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel`); the free memory, by which these
are measured, moves in steps of 2 MiB, 0.084 bytes per voxel here, and both tests keep three steps
below the limit. A study whose terminals drain keeps the one chain's kernels with the links on it
(`wavefront_table` and `wavefront_walked` in single, `wavefront_chain` in double). In double the
device equals the CPU to the bit either way, in single the emulation of the device
(`partition::emulate`) with the fixed point's balance exact at every step, and two runs give the
same bits: no float atomics, the integer atomics' sums do not depend on their order
(`the_device_links_off_the_chain_equal_the_cpu_bit_for_bit`, set 10 trees at 400 um in double and at
200 um in single, 40 steps each).

The step on the calibrated perfusion at 100 um, single, one RTX 4090 of hu-gpu (idle), the median of
20 timed steps after one, three rounds alternating the builds (the range of their medians;
`gpu_sweep_timings_on_set_10`); main is 3f314650 (its voxel crate fd157b96's, the branch's base:
each tissue cell on the chain reads the table or walks the bins), c24c1fc2 the commit before #84
(the links stored per cell, or walked), the trees apart e616af98 (tag `measured/scale-t7`, GPU 2,
the three builds alternating), and the trees' wavefronts launched up to 256 at once 46fd1adc (tag
`measured/scale-pr2-trees`, GPU 1, alternating with a62f4dce, whose step is e616af98's: 93.0 ms on
set 1000 with the table, 103.7 walking the bins, 65.6 and 65.8 on set 10):

| Step (ms) | Set 1000, table | Set 1000, bins | Set 10, table | Set 10, bins |
| --- | --- | --- | --- | --- |
| main | 128.6 | 191.8 to 192.2 | 109.3 to 109.4 | 108.4 to 108.7 |
| c24c1fc2 (stored, walked) | 111.0 | 361.0 to 361.9 | 66.4 | 100.2 to 100.5 |
| The trees apart on the card | 92.9 to 93.1 (-27.7 %) | 103.7 to 103.8 (-46.0 %) | 65.6 to 65.7 (-39.9 %) | 65.8 to 65.9 (-39.3 %) |
| Their wavefronts 256 a launch | 89.2 (-30.6 %) | 100.0 (-47.9 %) | 62.0 (-43.3 %) | 62.1 (-42.8 %) |

The goal's gate (the spike's step within 10 %, above) holds: set 1000 at most 99 ms (89.2), set 10
at most 74 ms (62.0); against c24c1fc2's stored links set 1000 takes 20 % less and set 10 7 % less.
The percentages are against main. Walking the bins costs 10.8 ms a step on set 1000 over the table,
against 64 on main: only the passes walk them, in 256 parts. A trace at e616af98 (Nsight Systems,
the graph's kernels one by one, set 1000, the table) splits the step's 94.3 ms into the A and P
nodes' 2126 wavefronts 6.5 ms, the tissue's 11 607 wavefronts 56.5 ms, the V nodes' 1847 wavefronts
4.7 ms, the passes before 13.4 ms and the pass after 12.5 ms; walking the bins (105.5 ms) the passes
take 19.8 and 13.6 ms and the tissue's wavefronts 60.0 ms (the walks between them take the cache
from the wavefronts). At 46fd1adc the trees' 3973 wavefronts take 17 launches, 6.7 ms together
against the 11.2 of a launch each, and the rest is as before (the tissue's wavefronts 57.3 ms, the
passes 13.4 and 12.2 ms). The passes are a quarter of the step: run beside the tissue's wavefronts
(in a branch of the step's graph, the next part's pass beside a part's wavefronts, the pass after a
part beside the next parts' wavefronts) they would leave its chain alone: a lever not measured here.

**Node chains on the trees' wavefronts, measured and dropped.** The runs of nodes along the chains
of the trees above (a node continues its only upwind node's run
where it is that node's only downwind node) would put a run of nodes on one thread within the trees'
own wavefronts. A timing-only prototype on the card (set 1000, table, the A and P nodes' 2126
wavefronts become 94 of 4002 runs, the longest 241 nodes and the longest of each wavefront 8625
nodes together; the V nodes' 1847 become 73 of 2001 runs, the longest 144, together 3240) took the
step from 90.9 to 95.0 ms: a node on a run's thread costs about 1.2 us of dependent loads, against
the 2.5 to 3 us of a wavefront of its own, and the runs' longest nodes per wavefront together are
3.0 times the wavefronts they replace. The order keeps a wavefront per depth.

End to end at e616af98, the release CLI on set 1000 trees at 100 um (the calibrated perfusion,
single, 300 s of 1200 steps, 32 threads, the same RTX 4090, two rounds alternating): main 183.2 to
183.4 s wall (the transport 163.0 to 163.2 s), the trees apart on the card 139.2 to 140.0 s (the
transport 119.5 to 119.6 s: 24 % less wall time, 27 % less transport), the setup 8.4 to 8.8 s, the
perfusion 2.9 s and the output 5.3 to 6.0 s alike; the steps' peak 82.4 bytes per voxel with the
table.

The partitioned CPU sweep (`Transport::on_parts`) takes the trees apart where the partition and the
plan do: each pass sweeps the A and P nodes, its own tissue cells' pass before the tissue and its
tissue, and the step's end the V nodes from the gathered ball segments, the bits of the one chain on
one part and on 3 cards of 2 blocks (`tests/parts.rs`). The emulation of a partition
(`partition::emulate`) sweeps its passes in the same phases with the passes before and after the
tissue, in double and in single, and still settles where links cross the phases (a draining
terminal reads the previous pass's value, as the crossing rule above counts).

## Precision, balance and determinism

On the CPU the transport runs in double precision, and its tests hold: the balance closes to 1e-12
of the total, with the continuity amount among the terms; no concentration is ever negative; a
constant field stays constant to rounding; a field stays within the range of its initial and inflow
values, at steps of 1, 10 and 100 times the limit of the explicit diffusion that the implicit one
replaced; a front along a single vessel
arrives at its volume over its flow within a step; and a run gives the same bits on any number of
threads: every sum has a fixed order (the cell's row, the bricks of the grid and the chunks of the
nodes in 32 lanes combined in a tree, a ball's segments along its rows and the rows in a tree), no
sum is a float atomic one and
the wavefront's cells write each their own.

On the GPU the concentrations are `float` by default (`double` on request). In double the
concentrations, the amounts, the boundaries' inflows and outflows and the continuity amount equal
the CPU's to the bit (tests on set 10 with trees and with beads at 1000 and 400 um).

**Single precision in fixed point.** In single the step computes in `float` alone, and each cell
keeps its amount \(A_c\) as an `i64` of the unit \(2^{-e}\) mM um^3. The exponent \(e\) is fixed per
field: the largest with \(\sum_c S_c\, c_{\max}\, 2^e \le 2^{61}\) and \(2\, \Delta t\,
Q\, c_{\max}\, 2^e \le 2^{61}\), with \(c_{\max}\) the largest of the initial and the inflow
concentrations and \(Q\) the flows into the cells across the boundaries and from the volume
sources, of which every face's flow is a part (the upwind graph has no cycle). Each cell's amount,
their sum and what one step moves keep two bits of room below \(2^{63}\); a transport whose bounds
are not finite or whose \(e\) would leave \([-60, 100]\) (the floats \(2^e\) and \(\Delta t\, 2^e\)
of the kernels) is refused, naming them. The totals over a run grow with its steps and are `i128`:
a boundary face's, and the continuity's and the cells' exchange's, whose `i64` slots take one step's
amounts and are folded into their totals at the step's end, so no run is long enough to wrap them
(a test puts a long run's continuity into the slots first). A state set from outside above
\(c_{\max}\) lowers \(e\), the totals so far shifted with it.

The bound \(c \le c_{\max}\) holds for a field alone by the maximum principle, but not for a
field the cells feed: the bile, initial 0 and without an inflow, takes what the cells concentrate
from the blood. Its \(c_{\max}\) is therefore 128 times the blood's (`BILE_ENRICHMENT`, the
cells' setup): the shipped gadoxetate study (0.5 mM for 1800 s) holds 27.2 mM in the bile at its
end, 54 times the blood's, still rising by about 0.011 mM/s, so the bound covers the same
infusion for about twice as long, at the cost of 6 bits of the bile's resolution against the 1
mM default. The bound is checked, not assumed: a kernel sets an overflow word where an integer of
the fixed point reaches \(2^{62}\) in magnitude, twice the scale's bound (a step's
\(\text{rint}(k\, x)\), whose `__float2ll_rn` would saturate to the same wrong integer on both
cells of the amount, the balance closing on wrong values; a cell's amount as a step reads and
writes it, after the integer atomics of the others; the amounts the cells write back; a part's
sum of the amounts wrapping its `i64`), and a run reads it at every stop, its output times and
its end among them, failing with an error that names the field, the times between which it
happened and the remedy, double precision. A cell or a part holds a small share of the field's
storage, so the word trips only far past \(c_{\max}\). A thread keeps its checks in registers and
sets the word once, at its kernel's end: a store at each check had cost a third of the step on
set 1000 trees at 100 um (149.6 ms against 111.6). On the wavefronts' chain the products of many
terms are checked by one sum of their magnitudes (a sum in float of terms at least 0 is at least
each, and a rounding is monotonic, so the sum's product with \(k\) is at least theirs): a tissue
cell's in-flows over its faces and its diffusion over the faces below it (the cell above a face
takes the same product with its sign flipped and checks it). The sum may trip earlier than its
terms would, never later: it is at most nine times the largest (six in-flows, three
diffusions), which within \(c_{\max}\) move a small share of the range. A cell's out-flows are
not checked where they leave it: each is the in-flow of the cell downwind, which checks it. A
node checks each product of its in-flows, the sums' additions on its chain of loads costing
more than the checks. A sweep cut into parts over several cards will hold a word on each card:
it must read every card's, and clear (or not count) the words its passes set on the values they
guessed across a cut, which the last pass replaces. Every amount a
step moves is the integer
\(\text{rint}(k\, x)\) of its float term \(x\) and \(k = \Delta t\, 2^e\), and the two cells it
moves between compute it from the same float operands:

- an in-flow \(Q_f v_f\): the cell downwind adds it, the float product its \(\text{adv}\) sums;
  the cell upwind gives the same integer, a tissue cell for its tissue faces and its links into
  the balls' nodes itself at its new value (it adds the links' amounts to the nodes' by an
  integer atomic, as it finds its links from their compact table or walking the bins), the
  others (a node's edges and its links into the tissue cells)
  by the cell downwind's integer atomic on its amount, once the cell upwind has written its own in
  an earlier launch (the integers' sum has no order);
- a boundary face: its cell adds the blood entering, the booking of the face adds the same integers
  to the face's totals (an `i128` each) and takes the blood leaving from the cell;
- the continuity \(d_c u_c'\): the cell adds it, and the warp's sum joins one of 1024 slots of the
  continuity amount (an integer atomic).

The cell's new value is the CPU's increment form in `float`, the remainder of its amount over its
storage times its value, \(r_c = (A_c - \text{rint}(2^e S_c u_c))\, 2^{-e}\), added to the
increment: a value follows its amount, so no rounding of a value is lost, and a field at a constant
of the binary fractions keeps every bit (at 0.5 the increment is 0 and \(r_c\) some units, far below
a `float`'s rounding). A node's increment is wholly in integers: its amount \(N\) with every
in-flow's, less \(\text{rint}(2^e S_n u_n)\) and the units \(E = \sum_f \text{rint}(k\, Q_f\, u_n)\)
each in-flow would carry at the node's own value, \(u_n' = u_n + (N - \text{rint}(2^e S_n u_n) -
E)\, 2^{-e} / (S_n + \Delta t\, q_n)\) with the build's sum \(q_n\) of its in-flows: each in-flow
adds its share of \(\Delta t\, Q_f (v_f - u_n)\) to the unit, so a node whose in-flows bring its
own value keeps every bit at any value, and no node sums its links in `float`, which only a walk
of its balls would give. The tissue cells add a link's \(\text{rint}(k\, Q_f\,
u_n)\) to the node's \(E\) (8 bytes a node, 0 between steps) with its amount. The amounts of a
step are exact, so the balance in fixed point, the amount
less its start, the inflow and the continuity plus the outflow and what the cells took
([Cells](cells.md)), is **exactly 0** after every step (tests on set 10 in both modes at 1000 and
400 um over a minute, on channels with volume sources and with the cells). The cells write a
voxel's new blood amount back as \(\text{rint}(2^e A')\) and book the difference in the same
units. In mM um^3 the balance closes to the rounding of its conversion, 3e-16 as measured. The
concentrations agree with double to 8.3e-7 of the highest (3.4e-7 with the sums in double before).
A cell whose value floors at 0 may keep an amount of a few units below 0 (the rounding of its
diffusion); the cells read such an amount as 0.

The implicit diffusion after the sweep moves amounts the same way: a diffusive face's flux \(D_f\,
(u_c'' - u_{nb}'')\) is \(\text{rint}(k\, D_f (u_c'' - u_{nb}''))\) of its float terms, given by
one cell and taken by the other to the bit (a float difference and product are odd in their sign,
and the rounding to the nearest integer, ties to even, too), and a held link's units are booked
into its boundary face's totals ([The implicit diffusion on the
device](#the-implicit-diffusion-on-the-device)).

The emulation of the partitioned sweep on the CPU (`partition::emulate`) computes the single
precision sweep in `f32` and `i64` operation for operation, its values and amounts the device's bits
(a test on a CUDA device), the amounts booked once from the values the passes settle on.

## In a run

`voxstrata run` transports every field of a voxel study after the steady perfusion, on the same
device and in the same precision, all of them together from stop to stop: every field's plan and
state exist for the whole run (on a GPU the fields of a phase share its flows). With the bile
phase the bile's solve follows the blood's, on a GPU once the blood's flows are built from the
blood's solve, and the fields of each phase are planned on its problem and its flows; each phase's
problem, solution and flows are freed once its last field is planned. Every step is `time.dt`: the
summary records it with the implicit diffusion (its diffusion number, preconditioner and
iterations), the steps taken, the depth of the sweep, the Courant number and the balance residual,
and the run prints them in a line per field. Before the perfusion is solved the run checks every
field's coefficients and step (finite and positive; no bound limits the step, [Time step and the
implicit diffusion](#time-step-and-the-implicit-diffusion)), so that no field has stepped before
the study is refused; the voxel studies that ship step with 0.25 s.

The transport stops at every output time and every curve time (every `voxel.curve_dt` from 0, and
`time.end`; a curve time within \(10^{-9}\) curve steps of an output time is that time) and takes
the totals at each. It advances from stop to stop in whole steps of `time.dt`, the rest before a
stop in one step where it is at most a step and in two equal steps where it is longer, so no stop
takes a sliver of a step. At an output time the run hands the concentration in the field's phase
of each voxel, with its coarse levels, and in the trees mode the concentration in the lumen of
each vessel piece (NaN in the pieces of the other phase's trees) to the store's writer, which
writes them on threads of its own while the transport steps on ([Result
store](store.md#writing-while-the-transport-steps)); the totals are the amounts in the field's
phase (`<id>.amount.blood` or `<id>.amount.bile`), in the lumen of its phase's trees and, for the
field of the cells, in the cells, the amount that entered and left through each tag of its phase
since time 0 (the roots of a tree summed; of the bile `B_root`, whose outflow is the excreted
amount), the continuity amount and the balance
residual \(\bigl(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow} -
\text{continuity}\bigr) / \bigl(\text{amount}(0) + \text{inflow}\bigr)\), with the amount summed
over these compartments. The summary records per field also the wall times of its plan phase
(the build of the flows, for the first field, and the field's arrays and the graph of its step), the
steps and the wait for its output, and with cells their split steps, the steps of their integrator
and their wall time.

With cells, the field they take up advances in split steps of \(\tau\) (`cells.split_step`), which
keep to the multiples of \(\tau\) from time 0: from \(t\) to the next multiple, or to the next stop
where that comes first (an output time inside a split step ends it there; the curve step, a whole
multiple of \(\tau\), ends none early). Each split step advances the field to its middle, steps the
cell model of every tissue voxel over the whole of it from the blood the transport left, and
advances the field to its end ([Strang splitting](cells.md#coupling-strang-splitting)), each half in
whole steps and the rest as above; \(\tau\) is an even number of steps, so the halves of a whole
split step take whole steps alone. On a GPU the cell step waits for the transport's steps queued
before it. Every other field advances straight from stop to stop, as without cells, so the cells
change none of its numbers. At each stop the run takes, where the study observes regions, MRI or CT
(of the fields of the blood phase; a run refuses them beside a field of the bile phase), the
region curves ([Observation](observation.md#region-curves)), and at an output time it makes the
images of the cells' species, the MRI and the CT and hands them to the writer before the fields'
levels.

The sweep holds 59.7 bytes per voxel in `float` for set 10 at 200 um in the trees mode (measured
from the build of the flows through ten steps, [On the GPU](#on-the-gpu)); estimated from the sizes
of its buffers, 57.2 at 100 um for set 10 with beads and 62.0 for set 1000 with trees, its well
links walked, which with the output's 0.17 (its 9.6 MB as the pool takes them, 32 MiB) makes 62.1,
within the run's limit of 64 (66.0 while the output held its level 0, 4 bytes per voxel); stored,
105.0 with room for every link out of a tissue cell (99.4 measured), which a run takes on one RTX
4090 (the card's tenth stays free). Measured after the first
step on an RTX 4090 of hu-gpu, the engine's live bytes with the output are 61.8 per voxel for set
1000 walked at 100 um (65.8 before) and 60.4 for the slab of set 1000 at 50 um of [The wavefront
chain](#the-wavefront-chain), 3.2e8 voxels (64.3 before; 61.1 at the peak since the perfusion),
which leaves 5.3 GB of the card's 25.3 GB free. Stored, the links of that slab take some 82 bytes
per voxel (81.6 measured on its part from 45 to 60 mm), 26 GB, more than the card holds. The build
of the flows peaks at 48.9 bytes per voxel for set 10 at 200 um in the trees mode (measured), 61.6
estimated for set 1000 at 100 um. A gate measures every phase of a run against the limit, the
graph of a step included (`the_device_memory_of_each_phase_stays_within_64_bytes_per_voxel` in
`tests/memory_cuda.rs`, its table in [Usage](../../usage.md#the-voxel-engine)): set 1000 at 100 um
with its links walked takes 61.8 bytes per voxel in the perfusion and 62.1 in the build, the
steps and the output. In double
the sweep needs some 100 bytes per voxel (an estimate from the sizes of its buffers, not a
measurement). The output's levels take 9.6 MB more, whatever the grid ([Result
store](store.md#writing-while-the-transport-steps)). The perfusion's arrays are released when its
solve ends, all but the pressures and the faces' conductances (32 bytes per voxel), which the build
of the flows takes and frees, so the transport has the card to itself. The run checks its need
against the free memory right after the perfusion problem is assembled, before the solve, part by
part in their order, each with the observation's arrays (which a run observing regions, MRI or CT
makes before the perfusion): the perfusion's solve, the build of the flows, and the sweep with its
output and the cells', the graph of a step counted at nine times \(n_x + n_y + n_z\)
wavefronts, a margin over the depths measured, at most 8.3 times that (set 10 at 100 um with the
trees apart), and over the launches of a step, fewer ([The upwind graph and its
order](#the-upwind-graph-and-its-order)). With the bile phase the bile's solve and the build of
its flows come after the blood's flows are built, beside them, and the sweep holds both phases'
flows, each with its own output's levels. It refuses a grid too large with an error naming the
part of the largest need (a solve by its phase, the builds and the sweep as the transport of the
fields) and the bytes needed and free. The solves, the builds and each field's transport check
their own need again before they allocate, with the counts and the depth of the order, so a deeper
order is refused there, after the solve, before the sweep allocates. The bile phase adds to the
sweep's peak its flows (with the secretion, a value per cell) and their output's levels, its field's
transport and the blood's sink, a value per blood cell: 88.5 bytes per voxel in `float` and 122.8 in
double for set 10 with trees at 400 um, measured on an RTX 4090 with a field in each phase (169.8
and 230.8 in all, 81.2 and 108.0 without the bile), so set 10 with the bile phase at 200 um (2.5e7
voxels, some 4.3 GB in `float`) fits an RTX 4090 and at 100 um (some 34 GB) an A100 of 80 GB. The
hepatobiliary runs measured, with the cells, the regions and the MRI as well
([The hepatobiliary runs](gadoxetate.md#the-hepatobiliary-runs)):

| Run (single precision) | Voxels | Steps' peak | Bytes per voxel |
| --- | --- | --- | --- |
| set 10 at 200 um, RTX 4090 | 2.5e7 | 4.63 GB | 185.3 |
| the same without the bile phase | 2.5e7 | 2.52 GB | 100.8 |
| set 10 at 100 um, A100 80 GB | 2.0e8 | 36.96 GB | 184.8 |
| set 100 at 100 um, A100 80 GB | 2.0e8 | 37.10 GB | 185.5 |
| set 1000 at 100 um, A100 80 GB | 2.0e8 | 43.63 GB | 218.1 |

Sets 10 and 100 take some 185 bytes per voxel, the 170 of the bile phase with a field in each phase
and some 15 of the cells. Set 1000 takes 33 more: its well links, the blood's 6.7e8 (a table of 27
bytes per voxel, [Usage](../../usage.md#the-voxel-engine)) and the bile's 2.3e8, whose build of
the bile's flows peaked at 160 bytes per voxel against 126 on set 10. The early check refused no
run, and the A100 kept 36 GB free beside set 1000. Without the bile phase an RTX 4090, 25.3 GB,
takes some 2.5e8 voxels: set 10 at 100 um (2e8 voxels) and set 1000 in the trees
mode at 100 um (2e8 voxels, 6.7e8 well links) fit. The host needs at least 198 bytes per voxel on
the CPU and 47 with a GPU ([Usage](../../usage.md#the-voxel-engine)). On a GPU the build of the
flows takes 1.9 s at 100 um for set 10 with beads and 3.9 s for set 1000 in the trees mode ([The
upwind graph and its order](#the-upwind-graph-and-its-order)); larger grids are the subject of the
windows and the multi-GPU runs of a later stage.

## Across several cards

A run on several cards cuts the grid into **slabs** along one axis, one per card, each a box of
whole voxels (`crates/voxel/src/partition`). Every cut sits at a multiple of \(2^4 = 16\) voxels
(`ALIGN`, `ALIGN_LEVELS = 4`), the levels of the output (0 to 4) and of the multigrid (0 to 3) a
card makes of its own slab, so no voxel of those levels straddles two cards. A card's slab may be
cut again into \(K\) **blocks** by the same rule, which the card sweeps as chains of their own; the
\(n = \text{cards} \cdot K\) parts follow each other along the axis, part \(p\) on card
\(\lfloor p / K \rfloor\).

A voxel's position in the whole grid is 64-bit, its position inside a slab 32-bit
(`Slab::local`, `Slab::global`): a slab with its halo, a layer of each neighbouring slab, holds at
most `SLAB_VOXELS_MAX = u32::MAX` voxels, and the partition refuses a cut past it, naming the card
and its voxels. Of the 20 um grid of the block (2.5e10 voxels), five slabs are refused (5e9 voxels
each); six fit when the tissue is balanced along the axis, and the test cuts sixteen.

**The cuts.** The layers along the axis fall into \(G = \lfloor n_a / 16 \rfloor\) groups of 16,
the remainder joining the last, so every part has at least 16 layers; one part takes the whole axis
whatever its length. A partition of more parts than groups is refused before anything is allocated,
naming the axis, its voxels and the alignment (set 10 at 400 um has 50 voxels along z: at most 3
slabs). The weight of a layer is its tissue cells, the transport's cells. The cards' cut \(k\)
falls after the group whose prefix weight is closest to \(k / \text{cards}\) of the total (the lower
of two as close), among the groups that leave every slab a group per block; each slab is then cut
into its blocks by the same rule on its own layers.

**Passes.** Each part sweeps its own cells in the order of the upwind graph ([The upwind graph and
its order](#the-upwind-graph-and-its-order)); what flows into a part from another is known only
after the other's sweep. A cell whose upwind paths cross the cuts at most \(x\) times is final after
\(x + 1\) passes of all the parts. The count (`partition::passes`, without the transport's plan, so
it fits set 1000 at 50 um on the host) visits the cells in the sweep order's sort, by pressure
descending, and takes for a tissue cell \(v\) in part \(Q\) and for the copy on part \(Q\) of each
node \(n\) (a node has a copy on every part)

\[
x_v = \max_{u \to v} \begin{cases} x_u + [\,\text{part}(u) \neq Q\,] & u \text{ tissue} \\
x_{u,Q} & u \text{ a node} \end{cases}
\qquad
x_{n,Q} = \max_{u \to n} \begin{cases} x_{u,Q} & \text{an edge from node } u \\
x_u + [\,\text{part}(u) \neq Q\,] & \text{a ball link from voxel } u \end{cases}
\]

over the upwind cells \(u\) whose flow into the cell is above 0, 0 without one. The passes are
\(1 + \max_v x_v\) over the tissue cells, and pass \(p > 1\) revisits the tissue cells of
\(x_v \ge p - 1\). A node upwind of no tissue (the venous tree) adds no pass. The example
`cut_passes` prints the count of a study for every axis, number of cards and \(K\).

**Measured** on hu-gpu (2026-12-07, 32 threads; the perfusion on one RTX 4090 in single, at 50 um
on the CPU in double), the passes for \(K = 1\) unless stated, the mean of the tissue cells a
repeated pass revisits and the imbalance of the slabs' tissue cells (the largest over the mean) for
5 cards; ">256" is a cell with more crossings than the count's byte holds:

| Case | Axis | 2 cards | 3 cards | 4 cards | 5 cards | 5 cards, K = 2 | 5 cards, K = 4 | revisited (5 cards) | imbalance (5 cards) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| set 10 beads, 200 um | x | 11 | 42 | 58 | 131 | 149 | 175 | 26.80 % | 1.121 |
| set 10 beads, 200 um | y | 62 | 49 | 95 | 97 | 137 | 169 | 32.15 % | 1.120 |
| set 10 beads, 200 um | z | 179 | 218 | 222 | 231 | refused | refused | 26.87 % | 1.597 |
| set 10 trees, 200 um | x | 26 | 47 | 45 | 117 | 182 | 250 | 27.97 % | 1.120 |
| set 10 trees, 200 um | y | 42 | 32 | 66 | 68 | 107 | 180 | 14.75 % | 1.107 |
| set 10 trees, 200 um | z | 218 | 220 | >256 | >256 | refused | refused | - | 1.486 |
| set 10 beads, 100 um | x | 5 | 79 | 123 | 157 | 181 | >256 | 22.64 % | 1.040 |
| set 10 beads, 100 um | y | 200 | 105 | 240 | 197 | >256 | >256 | 28.37 % | 1.040 |
| set 10 beads, 100 um | z | >256 | >256 | >256 | >256 | >256 | refused | - | 1.200 |
| set 10 trees, 100 um | x | 59 | 102 | 129 | 228 | >256 | >256 | 30.47 % | 1.043 |
| set 10 trees, 100 um | y | 76 | 68 | 147 | 181 | >256 | >256 | 13.19 % | 1.027 |
| set 10 trees, 100 um | z | >256 | >256 | >256 | >256 | >256 | refused | - | 1.207 |
| set 1000 trees, 100 um | x | 101 | 154 | 167 | 160 | 168 | 217 | 9.21 % | 1.033 |
| set 1000 trees, 100 um | y | 95 | 99 | 104 | 145 | 162 | 182 | 11.75 % | 1.040 |
| set 1000 trees, 100 um | z | 128 | 162 | 162 | 209 | >256 | refused | 21.38 % | 1.216 |
| set 1000 trees, 50 um | x | 191 | >256 | >256 | >256 | >256 | - | - | 1.023 |
| set 1000 trees, 50 um | y | 195 | 179 | 238 | >256 | >256 | - | - | 1.007 |
| set 1000 trees, 50 um | z | 236 | >256 | >256 | >256 | >256 | - | - | 1.076 |

This structural count is an upper bound: it counts every path a cut lies on, whatever the flow
carries along it. Dropping every face flow below \(10^{-4}\) of the largest on set 10 at 400 um
(\(8 \cdot 10^{-6}\) of the face flow in the trees mode) still leaves 67 of the 77 passes of 5 slabs
along x: the downhill paths run along the cuts and cross them back and forth, through the tissue
and through the balls of the terminals.

**Passes on the data of a run.** `partition::emulate` emulates the sweep of a partition on the CPU
with the flows, inflow and step of a run. In each step the values read across a cut (the cut values)
start at the values at \(t\). Each pass sweeps every part in its own order and reads the cut values,
and the ball sums into its copy of a node, as the previous pass left them. The passes repeat until
no cut value changes in its bits; the sweep carries no diffusion, which the implicit diffusion
solves on the whole grid after the passes have settled. The upwind graph is acyclic, so the settled
values are the one-card sweep's bit for bit by induction along the order: the tests check it on set
10 at 400 um for 2 to 5 slabs in double and single, and check the one-card emulation against the CPU
sweep in double and against the device's sweep in single (a test on a CUDA device). A step's count
includes its last pass, which changes nothing, so one part takes 1. Per step the emulation records
the passes, the largest absolute and relative change of a cut value in each pass, and the pass at
which the largest relative change first drops below \(2^{-24}\) (a stop at a tolerance, counted
alike). The example `sweep_passes` measures a study. The count is an upper bound of a device's: a
device exchanges each part's sum of its segment of a ball rather than the ball's values, and so a
node's copy settles no later than in the emulation. In single precision a pass computes the values
alone: a cell's new value reads its amount at the step's start, which no pass changes, so the passes
settle as before, and the amounts are booked once from the settled values. A sweep on several cards
in single precision books so too: the integer atomics that take an amount from the cell upwind are
not to be repeated by a pass, so the cards book after the last pass (or in a pass known to be the
last), not in every pass.

**Two partitioned sweeps on the CPU.** The emulation and the pass loop below (`Transport::on_parts`)
both cut the sweep by a partition, and both stay, for different ends. The pass loop is the
reference of the cards' structure in double: ranks on host threads, the exchange, the ball
segments' sums received, the booking per part; the emulation measures the passes at scale (in
shared memory, computing in a repeated pass only where the values differ, which takes set 1000 at
100 um) and is the one CPU copy of the single precision sweep in fixed point. In double both take
the cell's sums and update from the CPU sweep's own functions, so they cannot drift apart, and each
is pinned to the whole sweep's bits by its tests; in single only the emulation computes, pinned to
the device's bits.

**Measured** on hu-gpu (2026-12-07, the CPU; the perfusion on one RTX 4090 in the run's
precision): the most passes of a step over the steps
measured, in double with the most passes of the \(2^{-24}\) stop in brackets. At 200 um every
step of the first 60 s and every 10th to 300 s (336 of 1200), set 10 at 100 um every step of the
first 5 s and 10, 30, 60 and 120 s (single) or 10 and 30 s (double), set 1000 at 100 um 0, 5, 30
and 120 s (single, and every step to 1.5 s) or 0, 5 and 30 s (double), some 40 min a step for the
partitions on 16 threads. Set 1000 at 50 um was not emulated.

| Case | Precision | x 2 | x 3 | x 4 | x 5 | y 2 | y 3 | y 4 | y 5 | x 5, K = 4 | y 5, K = 2 | y 5, K = 4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| set 10 beads, 200 um | single | 5 | 7 | 6 | 7 | 7 | 6 | 8 | 7 | 13 | 7 | 10 |
| set 10 beads, 200 um | double | 7 [5] | 10 [6] | 10 [6] | 10 [7] | 10 [6] | 10 [6] | 13 [8] | 11 [7] | 17 [13] | 11 [7] | 13 [10] |
| set 10 trees, 200 um | single | 7 | 8 | 8 | 8 | 8 | 7 | 9 | 8 | 14 | 10 | 12 |
| set 10 trees, 200 um | double | 9 [6] | 12 [8] | 11 [7] | 11 [7] | 11 [7] | 11 [7] | 14 [9] | 12 [7] | 17 [14] | 14 [10] | 16 [12] |
| set 10 beads, 100 um | single | 4 | 7 | 8 | 8 | 8 | 7 | 9 | 8 | - | 8 | 10 |
| set 10 beads, 100 um | double | 5 [4] | 12 [7] | 13 [7] | 12 [8] | 11 [7] | 11 [7] | 14 [9] | 11 [7] | - | 11 [8] | 15 [10] |
| set 10 trees, 100 um | single | 10 | 9 | 10 | 10 | 8 | 8 | 9 | 8 | - | 11 | 13 |
| set 10 trees, 100 um | double | 15 [9] | 13 [9] | 15 [9] | 15 [10] | 12 [8] | 11 [7] | 13 [9] | 12 [8] | - | 16 [10] | 16 [13] |
| set 1000 trees, 100 um | single | 10 | 9 | 10 | 10 | 9 | 10 | 10 | 11 | 11 | 11 | 11 |
| set 1000 trees, 100 um | double | 15 [8] | 14 [9] | 15 [10] | 16 [10] | 14 [9] | 15 [10] | 14 [9] | 15 [10] | - | 15 [10] | 15 [12] |

The data need a few passes where the structure allows a hundred and more. The most fall in the
first steps, while the front enters: the inflow switches on at 0, the bolus runs down the trees
within a step and across the cuts again and again (on set 1000 at 100 um a cut value changes by
0.48 mM in the first pass and by 0.12 mM still in the fourth), and the last passes of a step move
values by \(10^{-7}\) of themselves and less, on set 10 down to values of \(10^{-20}\) mM and
below, whose relative change stays 1. From 5 s on a step takes
4 to 8 passes in single with one block per card and up to 11 with 4, up to 13 in double; set 1000
at 100 um takes 5 to 7 at 5 s, 2 to 4 at 30 s and 1 at 120 s in single (its float values settled).
The stop at \(2^{-24}\) saves nothing in single, where a change of one unit in the last place is at
least \(2^{-24}\) of the value, so the largest change falls below it only at 0; in double it cuts
the most passes by about a third. The two axes differ little with one block per card, and y needs
fewer with blocks: y is the default axis (`DEFAULT_AXIS`).

**Subnormals flushed to zero: tried and removed.** Single precision was compiled with
`--ftz=true` for a while (2026-12-07), every conversion and comparison of a float flushing a
subnormal to the zero of its sign, and the emulation flushing at the same places. On set 1000 at
100 um in single (y, 2 to 5 cards, \(K\) = 1, 2 and 4; at 0, 5 and 30 s) it moved no pass of a
step and not the largest change of a pass to four digits: the passes of set 1000 are the
bolus's, in normal floats, not a tail of subnormals. It cost 1.95 % of the step time (set 10 with
beads at 200 um on one RTX 4090: 18.51 ms against 18.87 ms, the medians of 3 runs each), the
wavefront kernel's conversions taking the flushing forms. It was removed: single precision keeps
subnormals, and the emulation rounds to float alone.

**Decision** (2026-12-07): the partition stays slabs along one axis, y by default, with passes
repeated until the cut values settle, and a run on several cards equals one card bit for bit;
single precision keeps subnormals (the flush above was removed). The passes and the time
of a step of set 1000 at 50 um are measured on the GPUs, and the gate of 10 min for a run is set
from them.

**The pass loop.** `Transport::on_parts` cuts the CPU's sweep into the parts of a partition, the
reference of the sweeps on several cards: one rank per card on a host thread of its own, the ranks
exchanging what crosses a cut over the host's exchange (`partition::exchange`), a rank's blocks on
it, a block's sweep on the threads of the transport's pool. A step on a rank is the rule every
device repeats (`transport/pass_loop.rs`); a value crossing a block's cut goes by a copy, one crossing
a card's cut by the exchange:

```text
begin: each part sends the values at t of its layer next to each cut (the halo), which the
       neighbour's diffusion reads and which are the first guess of its inflows across the cut;
       the ball segment sums received start at the previous step's final ones (0 at the first)
loop pass = 1, 2, ..:
    sweep every part whose received values changed (all in pass 1)
    exchange the cut values (swap) and the in-flow balls' segment sums (all_gather)
    changed = some value received differs in its bits from the one used; all_gather(changed)
    stop when no rank changed; an error after 64 passes
finish: all_gather the segment sums of the balls of the nodes upwind of no tissue, sweep those
        nodes, book the boundary faces, the bricks and the chunks, commit the new values
```

A part's order holds its own tissue cells and every node, a cell's depth from the upwind cells of
the part alone (`SweepOrder::of_part`). What it reads of another part arrives across a cut:

- **The cut values**, in each pass: the new values of the cells next to a cut whose tissue face's
  flow runs across it into the neighbour. A part keeps them where it keeps its own cells' new
  values, so its sweep reads an upwind cell the same way whichever part holds it, with the one
  formula of the whole grid's sweep, a cell's volume source included (its \(q_{\text{out}}\) and
  its residual net of the source are the plan's, whichever part holds it). A field without
  advection sends none and takes one pass.
- **The ball segments**, in each pass: a node has a copy on every part, which sweeps it alike. Its
  in-flow from its ball is summed per segment of the ball's rows (between the grid's multiples of
  16 along x), and a segment lies in one part of any partition. That part sums the segment's
  links, the sums \([q, q u']\) of every segment flowing into a node that feeds the tissue travel to
  every part (a ball inside one part too, since every part holds its node), and each part adds a
  row's segments left to right and the rows in the fixed tree, the shape of every ball sum. A
  segment's sum added as one term gives the bits of its terms added one by one (\(-0 + s = s\)), so
  every copy of a node has the bits of the one-card sweep's.
- **The venous tree**: a node from which no flow reaches a tissue cell is read by no tissue cell
  and by no node that feeds the tissue. The parts sweep these nodes once after the last pass, from
  their balls' segment sums gathered then.

A repeated pass computes only the cells one of whose inputs changed in its bits: a value or a
segment sum received, or the new value of an upwind cell of the part. A cell whose inputs are the
same gives its bits again, so the pass ends where the whole sweep would, at a cost that follows the
values still moving rather than the part's size.

The parts book as they hold the cells: a boundary face by the part of its cell (a root by part 0),
a brick of \(16^3\) voxels by the part of its layers (the cuts sit at multiples of 16, so a brick
lies in one part), the chunks of the nodes by part 0. Gathered into the arrays of the whole grid and
combined in the fixed tree, the amounts, the boundaries' totals and the compensation have the
one-card bits. The tests (`crates/voxel/tests/parts.rs`, steps of 0.25 s of the bolus in double)
check the state, the amounts, the totals and the compensation bit for bit and every step's passes
within the structural count: in the full suite on set 10 with beads and with trees at 400 um, 20
steps, cut into 2 to 5 cards along x, 2 cards of 3 blocks along x, 3 cards of 2 blocks along y and
2 and 3 cards along z; in the fast tests on its trees, 3 steps, cut into 3 cards along x and 3
cards of 2 blocks along y. The fast tests also check a part without tissue, which takes part in
every exchange with empty buffers; the parts on a pool of one thread; a state set and blood changed
from outside, which reach the parts; a field without advection in one pass, from a state that
varies from cell to cell; and a ball across a cut along z whose links feed its node from both
sides, a node that feeds the tissue (its segment sums cross the cut in every pass), reached by the
bolus within the 3 steps.

**One-card baseline** (main at `a6ee70f`, release CLI, one RTX 4090, single, 300 s; 2026-12-07,
the shared machine at a load of 60 to 80): the phases from `summary.json`, the device's peak from
`nvidia-smi` sampled every 0.2 s (the whole card, the CUDA context included). The scale-up's
one-card path may not be slower than this.

| Case | Steps | Setup | Perfusion | Transport (plan, steps) | Output | Total | Device peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| set 10 beads, 100 um | 1200 of 0.25 s | 2.1 s | 5.3 s | 108.5 s (3.2 s, 105.4 s) | 5.8 s | 123.1 s | 17 870 MiB |
| set 10 trees, 200 um | 1200 of 0.25 s | 0.7 s | 1.2 s | 33.9 s (0.8 s, 33.1 s) | 0.6 s | 36.7 s | 2798 MiB |
| set 1000 trees, 100 um | 600 of 0.5 s | 8.7 s | 8.1 s | 86.4 s (4.7 s, 81.6 s) | 3.5 s | 107.7 s | 20 610 MiB |
