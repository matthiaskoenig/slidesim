# Transport

!!! success "Implemented"

    The multirate scheme runs on the CPU and on an NVIDIA GPU (`voxel::transport`, the levels
    in `voxel::transport::levels`, the kernels in `crates/voxel/kernels/transport.cu`), and
    `slidesim run` transports the fields of a voxel study and writes them over time to
    `result/3` ([In a run](#in-a-run)). The page describes the scheme as it runs on the CPU; the
    GPU runs the same scheme step for step.

One field is carried by the blood: a contrast agent such as gadoxetate, with a concentration per
tissue voxel (in its sinusoidal blood) and per vessel node (in its lumen). The hepatocytes do
not flow; what they hold belongs to the [cell models](cells.md). The flow is the steady
[perfusion](perfusion.md). The finite element counterpart is the implicit, algebraically
flux-corrected scheme on the page [Transport](../transport.md); the voxel engine takes the
explicit route instead (below).

## The equation

The field \(u\) (mM) is advected by the blood and diffuses in the tissue's blood:

\[
\phi\, \theta\, \partial_t u + \nabla \cdot (\mathbf{w}\, u) = \nabla \cdot (\phi\, \theta\, d\, \nabla u)
\]

in the tissue, with the Darcy flux \(\mathbf{w}\) of the perfusion (divergence free away from
the terminals), the porosity \(\phi\), the tissue fraction \(\theta\) and the diffusion
coefficient \(d\) of the field (um^2/s, 300 in the gadoxetate studies), and by advection alone
along the trees. There is no dispersion along the vessels (Taylor dispersion is out of scope).

## Finite volumes

The cells of the transport are the free tissue voxels, with the storage
\(S_i = \phi\, \theta_i\, h^3\) (their blood volume), and the vessel nodes, with
\(S_n = \pi r_n^2 L_n\) (their lumen). The faces are the tissue faces, the edges of the graph,
the well links (from a terminal node to each voxel of its ball) and the bead links (from a bead
voxel to a free neighbour). Every face \(f\) between cells \(a\) and \(b\) carries the
volumetric flux \(Q_f\) of the perfusion, positive from \(a\) to \(b\), and a tissue face also a
diffusive conductance \(D_f = d\, \phi\, h\, \operatorname{hmean}(\theta_a, \theta_b)\), the
face conductance of the perfusion with \(d\, \phi\) in place of \(\sigma\). The semi-discrete
scheme is in flux form:

\[
S_c\, \frac{d u_c}{dt} = -\sum_{f \ni c} \pm F_f, \qquad
F_f = Q_f\, u_f^{\text{up}} + D_f\, (u_a - u_b),
\]

with the sign \(+\) where \(c\) is the face's \(a\). Each flux is added to one cell and taken
from the other, so the amount \(\sum_c S_c u_c\) changes only through the boundary: exact mass
balance, to rounding, by construction. Bead voxels are boundary cells: an A or P bead holds the
inflow concentration, a V bead absorbs what reaches it. In the trees mode the blood enters at the
A and P roots with the inflow concentration and leaves at the V root. The inflow is a table of
time and concentration per root or bead tag, linear between its points and constant before the
first and after the last (a constant infusion as in the finite element study, or a bolus); a tag
without a table takes the field's `dirichlet` value on it, else 0.

**Boundaries.** A boundary face (a bead link or a root) is first-order upwind: blood that enters
carries the inflow concentration of its tag, blood that leaves the concentration of its cell. A
venous root or bead into which blood flows back carries 0, as no study gives a venous tag a
concentration. The bead links of A and P beads also diffuse towards the inflow concentration,
with the conductance \(D_f\) of a tissue face (a Dirichlet boundary, as the finite elements'
beads); those of V beads do not (an outflow, the natural condition of the finite elements), nor
do the roots. Each boundary face's amount of a step counts as inflow where it is positive and as
outflow where it is negative, so a field that diffuses back into an arterial bead leaves through
it.

**Continuity compensation.** The flows \(Q_f\) of the perfusion conserve volume per cell only to
its residual: the net outflow of a cell, its continuity residual
\(d_c = \sum_{f \ni c} \pm Q_f\), is small but not 0. The perfusion's convergence measures the
residual over the whole system, whose right-hand side the roots dominate, and on set 10 at
1000 um and rtol 1e-10 a tissue voxel of the trees mode still has
\(|d_c| / S_c = 1.1 \times 10^{-5}\) per second (the perfusion stops at an imbalance of 1.8e-9,
within the rounding floor of its tolerance; one more iteration, to 8e-11, gives 1.3e-6). In the
flux form above a constant field would drift by \(u\, d_c / S_c\). As finite volume codes do with
a flux field that is not exactly continuous (OpenFOAM's `- Sp(div(phi), T)`), the scheme
compensates it:

\[
S_c\, \frac{d u_c}{dt} = -\sum_{f \ni c} \pm F_f + u_c\, d_c,
\]

the term evaluated with the same concentrations as the fluxes of each stage. A constant field
then stays constant to rounding, and the amount changes through the boundary and by the
integral of \(\sum_c u_c d_c\), which the transport sums in double as the continuity amount: the
balance \(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow} -
\text{continuity}\) closes to rounding. The continuity amount is at most \(t \max_c |d_c| / S_c\)
of the amount (2e-10 of the inflow over 100 steps on set 10 trees).

**Upwind values.** The face value \(u_f^{\text{up}}\) is taken from the upwind cell \(U\). Along
a line of tissue voxels or a chain of graph nodes it is reconstructed to second order by MUSCL
([van Leer 1979](#references)) with the van Leer limiter ([van Leer 1974](#references)):

\[
u_f^{\text{up}} = u_U + \tfrac12\, \psi(r)\, (u_U - u_{UU}), \qquad
r = \frac{u_D - u_U}{u_U - u_{UU}},
\]

\[
\psi(r) = \frac{r + |r|}{1 + |r|},
\]

with \(UU\) the cell upwind of \(U\) and \(D\) the cell downwind. The limiter lies in the TVD
region of [Sweby (1984)](#references): it is 0 at extrema (\(r \le 0\)), where the scheme falls
back to first-order upwind, and the scheme is second order where the field is smooth. At
bifurcations, wells and beads, where a cell has no single upstream neighbour, the face value is
first-order upwind.

**Time stepping.** The step from \(t\) to \(t + \Delta t\) is Heun's method, the two-stage strong
stability preserving Runge-Kutta method SSP-RK2 ([Shu and Osher 1988](#references); [Gottlieb,
Shu and Tadmor 2001](#references)), applied face by face:

\[
\begin{aligned}
u_c^{*} &= u_c + \frac{\Delta t}{S_c} \sum_{f \ni c} \mp F_f(u), \\
u_c^{\text{new}} &= u_c + \frac{\Delta t}{S_c} \sum_{f \ni c} \mp \tfrac12 \left( F_f(u) + F_f(u^{*}) \right).
\end{aligned}
\]

It is a convex combination of forward Euler steps, so it keeps every property a forward Euler
step has under the same step limit: here positivity and the TVD property.

## Time step and CFL condition

A forward Euler step of the first-order upwind scheme keeps a cell non-negative when its new
value is a convex combination of the old values, which holds when the cell's outflow, diffusive
exchange and the net inflow the compensation takes from it over the step do not exceed its
content:

\[
\Delta t \left( \sum_{f\ \text{out of}\ c} |Q_f| + \sum_{f \ni c} D_f + \max(0, -d_c) \right)
\le \text{cfl}\; S_c,
\]

with a safety factor `cfl` (`voxel.cfl`, 0.45 by default, at most 0.5). The limited MUSCL value
of an outflow face is at most twice its upwind cell's value, so the cell's coefficient in the
step is at least \(1 - \Delta t\, (2\, \text{out}_c + D_c + \max(0, -d_c)) / S_c\), which a
Courant number up to 0.5 keeps non-negative. The limit is the cell's storage over its
throughput, and it spreads over orders of magnitude. Estimated from the steady perfusion of
set 10 at 1000 um (the CPU run of this engine, with the diffusion coefficient of the study), the
median tissue voxel allows a step of 0.26 s in the beads mode and 0.09 s in the trees mode with
the arterial terminal conductance; the median vessel node allows about 6 ms, and the shortest
pieces on the fastest vessels 0.4 ms. The trees mode's flows are still short of the design
flows of the vessel set ([Perfusion](perfusion.md#calibrating-the-terminal-conductance-on-set-10)),
so these numbers show the spread rather than the final steps. A single global step would be set
by the fastest node of the trees.

## Multirate face levels

The step therefore varies per cell, by powers of two, in the style of the local time stepping
of [Osher and Sanders (1983)](#references). Each cell \(c\) takes the level

\[
\ell_c = \max\left(0,\ \left\lceil \log_2 \frac{\Delta t\; \text{rate}_c}{\text{cfl}\; S_c} \right\rceil\right),
\qquad \text{rate}_c = \sum_{f\ \text{out of}\ c} |Q_f| + \sum_{f \ni c} D_f + \max(0, -d_c),
\]

the least level at which it is stable with the step \(\Delta t / 2^{\ell_c}\) (computed by exact
halvings of \(\Delta t\), so a cell whose limit equals the step is at level 0). The levels are
then raised until neighbouring cells differ by at most one: from the highest level \(L\) down,
every cell below \(L - 1\) beside a cell of level \(L\) rises to \(L - 1\). The result is the
least such levels, whatever the order of the cells. Each face takes the level of the finer of
its two cells, \(\ell_f = \max(\ell_a, \ell_b)\), and a boundary face its cell's; a cell of
level \(\ell\) thus has faces of the levels \(\ell\) and \(\ell + 1\). The base step
\(\Delta t\) is the stable step of the median tissue cell (its own level is 0; the smoothing
may raise it where it lies near a fast cell), and at most the time to the next output or split
step. The number of levels above 0 is capped: by `levels_max` (24 by default, at most 63), and
on a CUDA device by 16 whatever `levels_max` says, since the graph of a base step doubles with
each level (the GPU section below). The cap never stops a run: where the fastest cell would
need more levels at the base step, the run shortens the base step to that cell's stable step
times \(2^L\) for the cap \(L\), at which it needs exactly \(L\) (its level is found by exact
halvings of the step, and the smoothing raises no cell above the highest). The slow tissue then
takes more base steps than its own stability needs; the summary's `base_dt` and `stable_dt`
show it. A caller of the transport's own interface who gives a longer step is refused, the
error naming the longest step within the cap. On set 10 at 1000 um the
base step is 0.092 s in the trees mode and 0.26 s in the beads mode, levels 0 to 8 and 0 to 7,
and a few cells (the fastest vessel nodes) at the finest level. The smoothing lowers the share
of the tissue at level 0 below the median's half: 48.5 % of the tissue voxels in the trees mode
(93 561 of 192 910), where the voxels around the wells rise, and 50.0 % in the beads mode. On
one CPU thread (release build) the multirate run is 15.5 times faster than the single-rate run
at its stable step in the trees mode and 11 times in the beads mode at 1000 um, 28 and 18 times
at 500 um (on a shared machine, so the ratios vary by tens of percent between runs).

<figure class="vx-figure">
--8<-- "methods/voxel/multirate.svg"
<figcaption>Cell levels over one base step Δt. Cells take levels from their own stability limit
(tissue voxels 0, vessel nodes 2 here), smoothed so that neighbours differ by at most one; a
face takes the higher level of its two cells. A cell of level ℓ takes a Heun step over each of
its 2<sup>ℓ</sup> intervals of Δt/2<sup>ℓ</sup>: the first stage's fluxes at the interval's
start, the second stage and the new value at its end (dots). The flux of a face of a finer
level reaches the finer cell at once and the coarser cell through its register (arrows), which
the coarser cell adds at its own step; within its interval the finer level reads the coarser
cell linearly in time towards its prediction (rings, at Δt/4 and 3Δt/4 on the cell of level 1,
at Δt/2 on its neighbour of level 0).</figcaption>
</figure>

One base step runs over the \(2^{\ell_{\max}}\) substeps of the finest level. At the boundary
of each substep the levels whose interval ends there finish their step, the finest level first;
then the levels whose interval starts there begin the next, the coarsest first:

```text
for nu in 0 ..= 2^l_max:                       // the boundaries of the finest substeps
    for l in l_max down to 0:                    // an interval of level l ends at nu
        if nu > 0 and nu % 2^(l_max - l) == 0:
            Heun step of the cells of level l with dt / 2^l:
                their faces of level l, their registers and their compensation;
            the cells of level l - 1 beside them register the faces' flux integrals
    for l in 0 up to l_max:                      // an interval of level l starts at nu
        if nu < 2^l_max and nu % 2^(l_max - l) == 0:
            the fluxes of the faces of level l at the interval's start (the first stage);
            the predictions and bounds of the cells of level l
```

The Heun step of level \(\ell\) over an interval of length \(h = \Delta t / 2^{\ell}\) that starts
at \(t\) updates the cells of the level, with the faces of the level and the register \(R_c\)
of each cell: the amount its faces of level \(\ell + 1\) moved into it over the interval, the
time integral of their fluxes, which the finer level's steps applied to its own cells and
recorded here (the flux registers of block-structured adaptive mesh refinement, [Berger and
Colella 1989](#references)). With the fluxes \(F_f\) of the faces of level \(\ell\), from the
concentrations at \(t\) and from the stage \(u^*\) at \(t + h\), and the compensation of the
cell's continuity residual (at the cell's own level only),

\[
\begin{aligned}
u_c^{*} &= u_c + \frac{1}{S_c} \Big( h \Big( \sum_{f \ni c,\ \ell_f = \ell} \mp F_f(t) + d_c u_c \Big) + R_c \Big), \\
u_c^{\text{new}} &= u_c + \frac{1}{S_c} \Big( h \Big( \sum_{f \ni c,\ \ell_f = \ell} \mp \tfrac12 \big( F_f(t) + F_f(t + h) \big) + d_c\, \tfrac12 (u_c + u_c^{*}) \Big) + R_c \Big),
\end{aligned}
\]

and the register is emptied. A cell of level \(\ell - 1\) beside a face of level \(\ell\)
changes only at the end of its own, longer interval and adds
\(h \sum \mp \tfrac12 (F_f(t) + F_f(t + h))\) of its faces of level \(\ell\) to its register.
At the end of a base step every level has just stepped and every register is empty. With a
single level (a base step at or below the stable step) there is no register and the scheme is
the single-rate Heun step bit for bit.

Each stage reads every cell at the stage's time. The cells of level \(\ell\) are at \(t\) and
at their stage \(u^*\). A finer cell is at \(t\) when the first stage's fluxes are taken, at
the start of the interval, and at \(t + h\) when the second stage's are, at its end, after its
own steps. A cell of a coarser level \(k < \ell\) is within its own interval \([T, T + H]\),
\(H = \Delta t / 2^k\), and is read at the fraction \(\theta = (\tau - T) / H\) of it linearly in
time, between its value and its prediction for the interval's end:

\[
v_c(\tau) = \min\big( (1 - \theta)\, u_c + \theta P_c,\ B_c \big), \qquad
P_c = u_c + \frac{H}{S_c} \Big( \sum_{f \ni c} \mp F_f(T) + d_c u_c \Big),
\]

\(P_c\) a forward Euler step over the interval with the fluxes of all the cell's faces at \(T\)
(those of its level from its own first stage, those of level \(k + 1\) from theirs, taken at the
same boundary). A value read at the stage's time to second order keeps the Heun step second order
in time across the levels, as multirate Runge-Kutta methods do with the interpolated values of
their slow components; with the coarser cell held at \(u_c\) through its interval the coupling
is first order. The bound \(B_c\) keeps the coarser cell's own step non-negative (below).

The scheme keeps the properties of the single-rate one:

- **Conservation.** Every flux integral a face applies to one cell is applied to the other,
  at once or through its register; the amount changes only through the boundary and by the
  compensation's integral, summed at each cell's own level in a fixed order. The balance with
  the continuity amount closes to rounding, as with a single level (the inflow and outflow of
  a boundary face, which a fine level adds up over millions of steps, are compensated sums).
- **Positivity.** A face takes at most \(K_f u_c\) out of a cell \(c\): \(2 Q_f + D_f\) where
  the cell is upwind (the MUSCL value is at most twice the cell's), \(D_f\) where it is
  downwind; with \(\max(0, -d_c)\) and a boundary face's outflow the sum is at most \(2\,
  \text{rate}_c\). Split it into \(K^{\text{own}}_c\) of the cell's own level and
  \(K^{\text{fine}}_c\) of its faces of level \(k + 1\), and let \(\rho = 1 - H K^{\text{own}}_c
  / S_c\) and \(A_c = u_c + H (\sum_{\ell_f = k} \mp F_f(T) + d_c u_c) / S_c \ge \rho\, u_c\).
  The register takes out of the cell at most \(H K^{\text{fine}}_c\) times the highest value the
  finer faces read; the stage then is non-negative while that is at most \(S_c A_c\), and the
  new value, at least \(u_c / 2 + \rho\, u^*_c / 2 + R_c / (2 S_c)\), while it is at most \(S_c
  (u_c + \rho A_c) / (1 + \rho)\). The bound \(B_c = \max\big(u_c,\ \min(A_c, (u_c + \rho A_c) /
  (1 + \rho))\, S_c / (H K^{\text{fine}}_c)\big)\) keeps both, and as \(\rho \ge H
  K^{\text{fine}}_c / S_c\) (the level's Courant number of at most 0.5) it is never below
  \(u_c\): it only takes effect where the prediction rises fast above the cell's value. On the
  trees of set 10 it bounds 2 % of the reads of coarser cells in the first 0.5 s of a bolus, as
  the front arrives, at no cost in accuracy; without it a short pulse left a cell at
  \(-10^{-84}\) mM at the default Courant number. The reads lie between 0 and the bound, and the
  cells of the level step as a forward Euler mean from non-negative values, so no concentration
  goes negative when \(h\, (2\, \text{rate}_c) \le S_c\).
- **Constants and the range of values.** For a constant field the fluxes of a cell's faces of
  both levels and its compensation cancel (the register holds the fine faces' share), so the
  prediction equals the constant and the field stays constant. The reads of a coarser cell stay
  within the range of the start values of the cell and its neighbours: its prediction is a
  forward Euler step, within that range under the cell's Courant number, the linear read lies
  between it and the cell's value, and the bound \(B_c\) is never below the cell's value. The
  finer cells then step as in the single-rate scheme from values within the range. Only the
  coarser cell's own step, whose register sums the finer faces' fluxes over its interval, lacks a
  proof of the maximum principle (the bound acts on one side only). In the tests no
  concentration leaves the range: a pulse stays below its inflow concentration, and a field of
  independent values in [0, 1] on the trees of set 10 stays in [0, 1] over 20 base steps.

A face reconstructs by MUSCL wherever it has a far cell, across a change of level too, from the
values its cells and its far cell have at the stage's time; the limited face value lies between
its two cells', so the bounds above hold.

The time error of the scheme is that of Heun's method at each cell's own Courant number, where a
single-rate run at its stable step (Courant number 0.45 for its fastest cell) takes a small
fraction of it for most cells. Against that run, on the trees of set 10 at 1000 um with a bolus
of 1 mM for 20 s at the roots, the largest and the summed differences of the concentrations
(relative to the largest value and to the sum) fall as the Courant number of the multirate run
halves, the reference staying the same:

| time | cfl 0.45 | cfl 0.225 | cfl 0.1125 | order |
|---|---|---|---|---|
| 1 s (front) | 2.2 % / 0.23 % | 0.43 % / 0.051 % | 0.10 % / 0.013 % | 2.0 to 2.3 |
| 2 s (front) | 2.2 % / 0.17 % | 0.46 % / 0.041 % | 0.11 % / 0.010 % | 2.0 to 2.2 |
| 5 s (front) | 1.4 % / 0.076 % | 0.36 % / 0.019 % | 0.090 % / 0.0047 % | 2.0 |
| 30 s (washout) | 1.0 % / 0.067 % | 0.26 % / 0.016 % | 0.065 % / 0.0041 % | 2.0 |

The scheme is second order in time across the levels; at the default Courant number of 0.45 it
differs from the single-rate run by about 2 % of the peak at the fronts and by 0.1 % to 0.2 %
summed over the cells. Against a single-rate run at the step of the finest level,
\(\Delta t / 2^{\ell_{\max}}\), over 60 s at that Courant number the largest difference is 2.2 % at
1 s, 1.0 % at 30 s as the washout front passes and 0.02 % at 60 s (summed at most 0.23 %), while
the multirate run takes 654 base steps for the single-rate run's 166 477 (74 s against 355 s on
8 threads of a shared machine). With the coarser cells held at their value through their
interval the differences were four times larger at the fronts (5.7 % at 1 s, 8 % at 5 s) and
fell only in proportion to the Courant number.

!!! note "Why each cell steps once, at the end of its interval"

    A simpler multirate scheme updates every face of level \(\ell\) in its own Heun step at the
    start of each of its intervals and applies its flux to both cells at once. A cell then takes
    some of its faces at a time: a tissue voxel beside a well of a finer level takes the well's
    inflow in two steps and its own outflow in one, each a forward Euler step whose inflow and
    outflow do not balance. Its concentration overshoots the inflow concentration and does not
    return: for a constant inflow it settles at \(1 + a^2 / (1 - a)\) of it, with \(a = h_{\ell +
    1} Q / S_c\) (up to 6 % at the default Courant number), and a constant field does not stay
    constant. On set 10 the trees mode reached 1.049 mM for an inflow of 1 mM. Stepping each
    cell once, with all its faces' fluxes for the interval, removes both defects.

## Precision, balance and determinism

On the CPU the transport runs in double precision, and its tests hold: the balance
\(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow}\) closes to 1e-12 of the
total, with the continuity amount among the terms; no concentration is ever negative; a constant
field stays constant (to 1e-9 over 100 steps on set 10, and over 10 base steps of all its
levels); a front along a single vessel arrives at its volume over its flow; and a run gives the
same bits on any number of threads.

On the GPU the concentrations, the fluxes and the predictions are `float` by default (`double`
on request). Each cell sums the fluxes of its faces in double, in the order of its row, and
updates its concentration in double before it rounds it to `float` once, toward zero; the
amount the rounding leaves out stays in the cell's register for its next step and counts in the
amounts. Without that, a cell a unit of the last place below its upstream neighbour loses the
same increment at every step, and the balance of the minute below drifts to some 6e-6. Rounding
toward zero keeps the sign of the update: a concentration is negative in `float` only where its
update in double is, and the remainder the rounding leaves in the register has the update's
sign, so that remainder is never an amount the cell lacks. (The register of a cell below a finer
level also gathers that level's fluxes over its interval, `h sum(+-F)`, of either sign, as on the
CPU.) The inflow and outflow at the boundaries, the continuity
amount and the amounts are summed in double in a fixed order.

The device holds a slot per voxel of the grid and one per node, and a tissue cell finds its tissue
faces from the grid's strides instead of a list. One byte per slot holds the cell's level and
whether its voxel has a tissue face towards \(+x\), \(+y\) and \(+z\); each tissue face keeps its
signed flow and its flux at its lower voxel, an array per axis, and its upwind side is the sign of
its flow. A tissue cell's storage \(\phi\, \theta_c\, h^3\) and its faces' diffusive conductances
\(D \phi h\, \bar\theta\) are computed in the kernel from the voxels' tissue fractions (`float`), in
double and rounded once, as the CPU's plan computes them, so they are the same bits. Only the
explicit faces (the edges) and the boundary faces keep their cells in lists, and the cells with
any (the nodes, the voxels beside a bead) keep a row of them. A tissue face's flux is computed
once, by its lower voxel, a cell of the face's level or of the level below it, one thread per axis
of each; each cell then gathers the fluxes of its tissue faces, then those of its row, in the order
of the CPU's row and without atomics; a cell with more than 64 faces (the terminal nodes of the
trees) is summed by a block of threads in a fixed tree. The kernels are compiled without fused
multiply-adds, so each operation rounds as on the CPU, and the concentrations are the same bits as
with lists of every face.

The well links have no list either ([no list of links](perfusion.md#trees-mode-terminals-as-wells)):
a voxel finds the balls that reach it through its bin, a terminal node's links run over the rows
of its wells' balls' boxes, and each link's conductance, its flow \(g_{ni} (p_n - p_i)\) from the
node's pressure and the voxel's (the perfusion's, in double, 8 bytes per voxel) and its upwind flux
are computed where the flux is used. A voxel adds its links' fluxes in its row after its tissue
faces and edges, in the order of the terminals, as the CPU does; a mask per bin of the levels of
its wells' nodes lets a voxel skip a level none of its links is of. A node's links are many (some
25000 per terminal of set 10 at 200 um, 2.2e5 of set 1000 at 100 um), so the faces kernel of an
event sums them a row of a box at a time, after its faces: the rows of a ball's box fill blocks of
their own, a table giving each block its ball, and each row has the threads of the least power of
two not below the widest box along \(x\), at most 32, which each sum the row's voxels \(x\)
with \(x\) modulo their number their lane in their order and add their sums in a fixed tree (the
bits of 32 threads'). It writes two values per row (the links of the node's level and of the
level above, the latter only for a ball with a voxel of that level), and the node adds its rows'
values in the order of its wells and their rows, by a block of threads that strides over them and
adds its threads' sums in a fixed tree where it has more than 64 links: an order other than the
CPU's, so that in double the trees' concentrations agree with the CPU's to some 1e-13 (2.0e-13 on
set 10, as with the explicit links). Both cells of a link compute its flux from the same values,
its cells' values at the start and at the end of the link's interval (a cell of the link's level
keeps its value at the start in its prediction's place once its first stage has read the
prediction), so the two get the same bits and the link conserves mass without a register of its
own; a cell below the link's level gathers the link's fluxes over its interval in its register as
it does an edge's. The wells take some 3.2 bytes per link on set 10 at 200 um and 0.85 on set 1000
at 100 um in either precision (their balls, rows, surface sample counts, bins and their levels,
the two sums per row, the wells of each node and level and the blocks of their rows), and the
voxels' pressures 8 bytes per voxel (3.3 bytes per link in all on set 1000), where a list took 32
bytes per link.

The launches of a base step's finer levels are captured once into a CUDA graph of at most 9
levels, which each base step launches once per interval of the level above them (once for the
whole base step where it has at most 9 levels), the coarser levels' events launched one by one
around it, with the substep and the event the graph starts at written to the device before each
launch. A graph takes some 7 KB of device memory per kernel (6912 bytes measured on an RTX 4090,
which the memory estimate counts as 8 KiB): a single graph of the 16 levels a CUDA device takes
at most would hold 655000 kernels and 4.5 GB; one of 9 levels holds at most 5110 and 36 MB.

Measured on an RTX 4090 against the CPU on set 10 at 1000 um (trees: 194000 cells over 9
levels; beads: 8 levels), with a bolus of 1 mM for 20 s at the arterial and portal inflow, over
60 s (653 base steps in the trees mode): in double the concentrations agree to 2.0e-13 of the
highest in the trees mode (the long rows, a terminal node's well links and the continuity amount
are summed in another order)
and to the bit in the beads mode, the amounts and the boundaries' inflows and outflows to 3.4e-16;
in `float` the concentrations agree to 1.5e-6, the amounts to 1.2e-7, the continuity amount to
7.9e-6 of the amount, the balance closes to 2e-16 of the amount, and no concentration is
negative. A constant field of 1 mM with an inflow of 1 mM stays within 7.8e-16 in double and
2.4e-7 (two units of the last place of a float) in `float` over the minute. Two runs give the
same bits in either precision. Per base step, with the device memory the transport estimates
(each buffer rounded up to the driver's 2 MiB granule, so small problems are overstated):

| Set 10 trees | Cells | CPU, 32 threads | GPU, double | GPU, `float` | GPU memory estimate, `float` |
| --- | --- | --- | --- | --- | --- |
| 1000 um | 194000 | 0.16 s | 0.0183 s | 0.0141 s | 136 MB (16.5 MB held) |
| 500 um | 1.5 million | 0.35 s | 0.0202 s | 0.0147 s | 256 MB |
| 200 um | 23.6 million | 2.87 s | 0.124 s | 0.099 s | 2.14 GB (90 bytes per cell) |

At 1000 um the step is bound by its some 2500 kernels in sequence (2 (2^9 - 1) events of the
levels), not by the cells. With a list of every face instead of the faces found by the grid (157
bytes per cell at 200 um), the GPU took 0.0080 s, 0.0091 s and 0.0785 s per base step in `float`
and 0.0097 s, 0.0117 s and 0.0874 s in double on the same machine: the grid's faces cost 9 % to
33 % of the step's time, most at the finer levels, whose cells are scattered over the grid, for
half the memory. With a list of every well link (32 bytes per link) instead of the links found
from the balls, the GPU took 0.0089 s, 0.0105 s and 0.104 s per base step in `float` and 0.0104
s, 0.0143 s and 0.117 s in double: the balls cost the coarse grids most, whose events are many
and short, each summing the rows of its terminals' boxes, and nothing at 200 um, where the list's
reads cost as much.

## In a run

`slidesim run` transports each field of a voxel study after the steady perfusion, on the same device
and in the same precision, one field after the other: a field's plan and its state exist while it
runs. The base step \(\Delta t\) is the step at which the median tissue cell is stable (the lower
median of \(\text{cfl}\, S_c / \text{rate}_c\) over the tissue cells), at most the curve step
`voxel.curve_dt`, `time.end` and the stable step times \(2^L\) for the levels the run takes
(`levels_max`, on a CUDA device at most 16: set 10 needs 9 to 11, so only a smaller `levels_max`
shortens it there); the levels follow from it, so the slow tissue takes one step per base step and
the vessels and the voxels beside the beads take theirs on finer levels.

The transport stops at every output time and every curve time (every `voxel.curve_dt` from 0, and
`time.end`; a curve time within \(10^{-9}\) curve steps of an output time is that time) and takes
the totals at each. It advances from stop to stop in base steps, the rest before a stop in one step
where it is at most a base step and in two equal steps where it is longer, so no stop takes a sliver
of a step; a shorter step keeps the levels and shortens each level's step alike, which keeps every
cell stable. At an output time the run writes the concentration in the blood of each voxel and, in
the trees mode, in the lumen of each vessel piece ([Result store](store.md)); the totals are the
amounts in the blood and in the lumen, the amount that entered and left through each tag since time
0 (the roots of a tree summed), the continuity amount and the balance residual
\(\bigl(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow} -
\text{continuity}\bigr) / \bigl(\text{amount}(0) + \text{inflow}\bigr)\). The summary records per
field the base step, the stable step of a single rate scheme, the base steps taken, per level its
cells, faces, steps (\(2^\ell\) per base step) and face events (faces times steps), the largest
residual and the wall time of the plan, the steps and the output.

On a CUDA device the transport of set 10 at 200 um, 23.6 million cells of 25 million voxels in
the trees mode and 24.9 million in the beads mode, needs 90.8 and 77.6 bytes per cell in `float`
(141.8 and 125.8 in double), the graph of the finer levels' events on top (bounded by 44 MB, 36 MB
measured). The trees mode adds the voxels' pressures (8 bytes per voxel) and the wells, some 3.2
bytes per well link on set 10 at 200 um and 0.85 on set 1000 at 100 um in either precision; a link
itself keeps nothing, since it is found from its ball. The perfusion's arrays are released when its
solve ends, so the transport has the card to itself. The run checks its need against the free
memory twice. Once the perfusion problem is assembled, before the solve, it takes an upper bound
from the problem's cells and faces, which neither the field nor the flows change: of what the
levels decide, every linked cell (a node or a voxel beside a bead) counted as one beside a finer
level, the events of `voxel.levels_max` levels and the graph's most kernels, within 2 % of the need
on set 10 at 200 um (1.08 % in the trees mode and 0.22 % with beads in `float`, 0.75 % and 0.20 %
in double). Then, before the transport allocates, it checks the exact need of its levels. A 24 GB
card so takes some 2.5e8 voxels: set 10 at 100 um (2e8 voxels) fits, and so does set 1000 in the
trees mode at 100 um in `float`, whose 3003 balls of 4000 um reach 6.7e8 voxels (bounded by 17.0
GB), but not in double (26.6 GB); a grid too large is refused right after the assembly, the error
naming the transport of the field and the bytes needed and free, in GB too. Larger grids are the
subject of the windows and the multi-GPU runs of a later stage.

## References

- Berger MJ, Colella P (1989). Local adaptive mesh refinement for shock hydrodynamics. *J.
  Comput. Phys.* 82(1):64-84.
  [doi:10.1016/0021-9991(89)90035-1](https://doi.org/10.1016/0021-9991(89)90035-1)
- Gottlieb S, Shu C-W, Tadmor E (2001). Strong stability-preserving high-order time
  discretization methods. *SIAM Rev.* 43(1):89-112.
  [doi:10.1137/S003614450036757X](https://doi.org/10.1137/S003614450036757X)
- Osher S, Sanders R (1983). Numerical approximations to nonlinear conservation laws with
  locally varying time and space grids. *Math. Comp.* 41(164):321-336.
  [doi:10.1090/S0025-5718-1983-0717689-8](https://doi.org/10.1090/S0025-5718-1983-0717689-8)
- Shu C-W, Osher S (1988). Efficient implementation of essentially non-oscillatory
  shock-capturing schemes. *J. Comput. Phys.* 77(2):439-471.
  [doi:10.1016/0021-9991(88)90177-5](https://doi.org/10.1016/0021-9991(88)90177-5)
- Sweby PK (1984). High resolution schemes using flux limiters for hyperbolic conservation laws.
  *SIAM J. Numer. Anal.* 21(5):995-1011.
  [doi:10.1137/0721062](https://doi.org/10.1137/0721062)
- van Leer B (1974). Towards the ultimate conservative difference scheme. II. Monotonicity and
  conservation combined in a second-order scheme. *J. Comput. Phys.* 14(4):361-370.
  [doi:10.1016/0021-9991(74)90019-9](https://doi.org/10.1016/0021-9991(74)90019-9)
- van Leer B (1979). Towards the ultimate conservative difference scheme. V. A second-order
  sequel to Godunov's method. *J. Comput. Phys.* 32(1):101-136.
  [doi:10.1016/0021-9991(79)90145-1](https://doi.org/10.1016/0021-9991(79)90145-1)
