# Linear solver

!!! success "Implemented on the CPU and on NVIDIA GPUs"

    The conjugate gradient with the tree solve and the multigrid runs on the CPU in double
    precision, the reference (`crates/voxel/src/perfusion/{cpu,tree,multigrid}.rs`), and on a
    CUDA device with the multigrid in single or double precision
    (`src/perfusion/cuda.rs`, `src/cuda/`, `kernels/`; [On the GPU](#on-the-gpu)).

The [pressure system](perfusion.md#the-pressure-system) has two parts of very different shape: a
few million to a few billion tissue voxels on a regular grid, coupled by a 7-point stencil, and
up to about 1e7 vessel nodes on trees, coupled to the tissue only through the wells of the
terminals. The solver treats each part with the method that is exact or optimal for it and joins
them in a preconditioned conjugate gradient.

## Conjugate gradient

The matrix is symmetric and positive definite (on every part a bead or a root holds), so the
system is solved by the preconditioned conjugate gradient (PCG; [Saad 2003](#references), chapter
9) in double precision over the vector of the tissue voxels and the nodes. A voxel that is no
unknown is an identity row with a zero right-hand side.

**Two criteria.** A solution must satisfy two tolerances: the relative residual \(\|\mathbf{b} -
A\mathbf{x}\| / \|\mathbf{b}\|\) at most 1e-10, and the imbalance of the flows into and out of the
domain (over the roots and the beads) within its own tolerance. The residual of the recurrence
drifts from the true residual over many iterations, so the true residual is computed again, and
replaces the recurrence's, at the end of every window of 50 iterations and where the recurrence's
residual meets its tolerance. From the first iteration whose true residual meets the tolerance on,
every iteration computes the true residual, and the imbalance where the true residual is within
its tolerance, but the recurrence goes on and is
replaced only at the end of a window: replacing it every iteration would destroy the conjugacy of
the search directions. The solve stops at the first iterate that meets both.

**The residual does not bound the imbalance.** The residual is relative to \(\|\mathbf{b}\|\),
which in the trees mode the roots' rows dominate (their conductances times the root pressures),
and the imbalance is the residual's constant mode, spread over every unknown; the residual's
tolerance can therefore hold while the imbalance is still far above its own. On the vessel set of
10,000 terminals per tree (30,003 wells) the residual's 1e-10 holds at an imbalance of 1e-7 to
6e-6, which then falls by a factor of about 2.5 per iteration, as the residual does (on the GPU,
the arterial terminal conductance 5.45e7 um^3/(s Pa) of the study before the calibration or that
value scaled by 11 / 10,001, 5.99e4):

| Set 10000 | Residual within 1e-10 | Imbalance there | Its tolerance | Imbalance at 10 more | Met at |
| --- | --- | --- | --- | --- | --- |
| 200 um, single | iteration 13 | 1.1e-7 | 1.4e-9 | 8.7e-10 | iteration 23 (8.7e-10) |
| 200 um, scaled, single and double | iteration 11 | 2.7e-6 | 6.9e-9 | 1.2e-8 | iteration 22 (5.1e-9) |
| 100 um, single | iteration 11 | 6.0e-6 | 4.8e-9 | 5.3e-9 | iteration 22 (2.2e-9) |
| 100 um, scaled, single | iteration 10 | 4.9e-6 | 2.4e-8 | 3.3e-8 | iteration 21 (1.5e-8) |

Double precision takes the same iterations to within the last digits (the conjugate gradient's
vectors and operator are double in both): the lag is the conjugate gradient's convergence, not
rounding. Iterated on, the imbalance of set 10000 at 200 um levels off at about 1e-12 from
iteration 30 on, three orders of magnitude below its tolerance.

**The imbalance and its rounding floor.** Summed over the free voxels, the residuals of the
interior faces cancel, so the imbalance times the inflow is the sum of the true residual,
\(|\sum_i (\mathbf{b} - A\mathbf{x})_i|\): the residual's constant mode. The residual computed in
double carries a rounding error of about \(\epsilon_{\text{mach}}\, (|A|\,|\mathbf{x}| +
|\mathbf{b}|)_i\) per row, \(\epsilon_{\text{mach}} = 2^{-52} \approx 2.2 \times 10^{-16}\) the machine epsilon of double precision, and
no iteration reduces the constant mode below that noise. Set 10 in the beads mode, iterated past
convergence, shows the floor: once the residual stops falling, the imbalance stays on a plateau of
0.155 times \(\epsilon_{\text{mach}} \mathcal{M} / Q_{\text{in}}\), with

\[
\mathcal{M} = \sum_i \left( |A|\, |\mathbf{x}| + |\mathbf{b}| \right)_i
\]

over the unknowns, at 400, 200 and 100 um alike; the plateau grows with the number of voxels to
the power 0.62 (5.8e-12 at 400 um, 7.7e-11 at 100 um) and would reach 1e-10 at about 3e8 voxels in
that box. The imbalance is therefore held to

\[
\text{tol}_{\text{imbalance}} = \max\left(10^{-10},\ \frac{\epsilon_{\text{mach}}\, \mathcal{M}}{Q_{\text{in}}}\right),
\]

which stays above the floor with a margin of about 6, and the summary reports it beside the
imbalance reached. A floor \(\epsilon_{\text{mach}} \mathcal{M} / Q_{\text{in}}\) above 1e-6 fails
the solve with an error naming the cause: the inflow is tiny relative to the pressure magnitudes,
as under a large pressure offset common to all boundaries, which the flows do not see but
\(\mathcal{M}\) does. In a test box a common offset of 1e7 Pa still solves (tolerance 3.1e-8), one
of 1e10 Pa fails. \(\mathcal{M}\) is computed only where the imbalance is checked; on the GPU the
tissue's rows and the wells' couplings are summed on the device in the CPU's order and blocks, with
its bits, and only the two sums are downloaded. In the trees mode the rows of the trees, with edge
conductances of 1e11 to 1e12 um^3/(s Pa) at pressures of about 1e4 Pa, dominate \(\mathcal{M}\),
and the bound is loose: on set 10 at 1000 um the tolerance is 1.9e-9 and the imbalance reached
1.8e-9, where one more iteration takes it to 8.2e-11.

**The flows of the imbalance.** The flows out of the beads are those through the faces of a bead
voxel to a free voxel or to a voxel of another bead; the pressures of the beads are held, so the
imbalance needs the pressures of those free voxels alone: a
list built once per problem, which the GPU gathers on the device and downloads, not the grid.
The flows are summed with compensated (Neumaier) sums in blocks of a fixed order, so their
rounding does not grow with the number of bead faces and the result does not depend on the
threads.

**Failures.** After the first iteration whose residual meets its tolerance, the solve goes on while
the imbalance falls: an imbalance below 0.9 times the lowest before it starts a window of 10
iterations anew, and the solve fails where a window passes without one. The imbalance has then
reached its floor, or creeps too slowly to be worth the iterations (a factor of 0.95 per iteration
ends the solve after one window). The cap of 2000 iterations remains. On set 10 in the beads mode at
200 and 100 um no such iteration occurs: the first iterate within the residual's tolerance is also
within the imbalance's. Held to an imbalance no iterate reaches, the solve shows the plateau of the
true residual it keeps past convergence, 1.8e-14 at 200 um and 2.5e-14 at 100 um, while the
recurrence's residual falls on. The error names the best iterate (the one of lowest imbalance since
that first iteration) and its residual, imbalance and tolerance. Up to December 2026 the solve gave
the imbalance a fixed 10 iterations after the residual's convergence, which the vessel set of 10,000
terminals per tree missed by one iteration at 100 um with either terminal conductance and at 200 um
with the scaled one (the table above). Before the residual meets its tolerance, the solve also fails
when the true residual has fallen by less than a factor 0.9 over a window. At any iteration it fails
after 2000 iterations or on a breakdown: a search direction \(\mathbf{d}\) with \(\mathbf{d}^T A
\mathbf{d}\) not positive or not finite, which a symmetric positive definite matrix never gives in
exact arithmetic.

## The preconditioner

The preconditioner is one symmetric block Gauss-Seidel sweep over the two blocks, with an exact
solve of the node block and one multigrid V-cycle for the tissue block:

<figure class="vx-figure">
--8<-- "methods/voxel/preconditioner.svg"
<figcaption>One application of the preconditioner to the residual. The forward sweep solves the
nodes with the tissue held at 0 (1), then the tissue by one V-cycle (2); the backward sweep
keeps the tissue's values and solves the nodes again (3).</figcaption>
</figure>

In matrix form, order the unknowns nodes first, then tissue, and write \(\tilde A_{tt}\) for the
symmetric positive definite approximation of \(A_{tt}\) whose inverse one V-cycle from zero
applies. With the block diagonal \(P = \operatorname{diag}(A_{nn}, \tilde A_{tt})\) and the lower
block \(E\) (the couplings \(A_{tn}\), so that the upper block is \(E^T\), since \(A_{nt} =
A_{tn}^T\)), the three steps apply

\[
M^{-1} = (P + E^T)^{-1}\, P\, (P + E)^{-1},
\]

the symmetric Gauss-Seidel (block SSOR at relaxation 1) of the two blocks. \(M\) is symmetric,
because \(P\) is and the upper block is the transpose of the lower, and positive definite, because
\(P\) is; that is what the conjugate gradient needs. In the beads mode there are no nodes and the
preconditioner is the V-cycle alone.

## The exact tree solve

The node block \(A_{nn}\) is the Laplacian of a forest plus a positive diagonal (the conductances
to the roots and, through the wells, to the tissue held fixed). Gaussian elimination from the
leaves to the roots creates no fill on a tree: once the children of a node are eliminated, its
equation couples it to its parent alone. To solve \(A_{nn} \mathbf{y} = \mathbf{r}\), with
\(A_{aa}\) the diagonal entry of node \(a\), \(G_{ab}\) the conductance of the edge to its child
\(b\) and \(r_a\) its right-hand side, the elimination runs in breadth-first order reversed,

\[
\tilde A_{aa} = A_{aa} - \sum_{b} \frac{G_{ab}^2}{\tilde A_{bb}}, \qquad
\tilde r_a = r_a + \sum_{b} \frac{G_{ab}\, \tilde r_b}{\tilde A_{bb}},
\]

the sums over the children \(b\) of \(a\), and the substitution from the top of each tree back to
the leaves,

\[
y_{\text{top}} = \frac{\tilde r_{\text{top}}}{\tilde A_{\text{top},\text{top}}}, \qquad
y_b = \frac{\tilde r_b + G_{ab}\, y_a}{\tilde A_{bb}}.
\]

\(\tilde A_{aa}\) less the conductance of the edge to the parent of \(a\) is the conductance of
the subtree below \(a\) to its Dirichlet points, so every pivot is positive. Both sweeps are
\(O(n)\) and exact; it is the algorithm [Hines (1984)](#references) gave for the cable equations
of branched neurons. The order and the pivots are fixed when the solver is built, so every solve
repeats the same operations. A part of the graph that neither a root nor a well holds has no
determined pressure and is an error naming the tree. The tree solve runs on the host in double
precision, on the GPU path too: the trees of the vessel sets in view have at most about 1e7
nodes.

## The tissue multigrid

The tissue block is preconditioned by one V-cycle of a cell-centred geometric multigrid
([Trottenberg et al. 2001](#references); [Briggs et al. 2000](#references); for the cell-centred
variant [Mohr and Wienands 2004](#references)). Each coarser level halves every axis, rounding
up: a level of \(n\) cells along an axis has \(\lceil n/2 \rceil\) along it, and where \(n\) is
odd the last coarse cell has a single child along that axis. Every axis is coarsened on every
level, a short one down to a single cell, until no axis has more than 8 cells. Coarsening all
axes keeps the coarse cells cubes, so their conductances stay isotropic and the pointwise
smoother below works on every level; stopping a short axis would make the coarse levels
anisotropic, which a pointwise smoother does not smooth. This is the V-cycle of the grid padded
to a multiple of \(2^{\text{levels}}\) with cells that are no unknowns, without storing the
padding: all levels together hold about 1.14 times the cells of the grid.

<figure class="vx-figure">
--8<-- "methods/voxel/multigrid.svg"
<figcaption>Coarsening by 2 along each axis. Left: a coarse cell is the block of its fine cells,
8 inside the grid and fewer in the last cell of an odd axis. Right: the face between two coarse
cells is made of up to 4 fine faces, and its conductance is half their sum.</figcaption>
</figure>

**Transfer.** The restriction sums the residuals of the children of a coarse cell (8, or fewer
in a last cell); the prolongation adds the coarse correction to each child, the transpose of the
restriction.

**Coarse operators.** The coarse operator is discretized again rather than formed as the
Galerkin product: a coarse face's conductance is half the sum of the fine faces on it, up to 4,

\[
G^{2h} = \tfrac12 \sum_{\text{fine faces}} G^{h},
\]

which for a constant conductivity gives \(2\sigma h = \sigma (2h)^2 / (2h)\), the conductance of
the coarse cells' distance. The Galerkin product with piecewise constant transfers would sum the 4
faces and give twice that, the known flaw of the simplest cell-centred transfers. A fine face
that is closed (a vessel's lumen) contributes nothing, so the coarse faces see the closures as
reduced conductance. The diagonal terms that couple to no other free voxel are restricted by what
they are: the wells, volume terms, as the sum of the children's; the faces to bead voxels as
that sum at the first coarsening (where the bead voxels are cells of the finest level beside
the free ones) and as half the sum below it, as the faces are. Summed on every level they would
grow by 4 per level against the faces' 2, and the V-cycle would slow with the depth (residual
factors of 0.25, 0.38 and 0.49 per cycle on 32^3, 64^3 and 128^3 voxels held at two faces,
against 0.14, 0.16 and 0.17 with the rule above).

**Smoothing.** Red-black Gauss-Seidel, the cells whose axis indices have an even sum, then those
with an odd sum: 2 sweeps (red, black, red, black) before the coarse correction and 2 in the
reverse order after. The coarsest level takes 101 half sweeps of alternating colours, red first
and last. Because the sweeps after the correction reverse those before it, and the coarsest sweeps
read the same forwards and backwards, a V-cycle started from zero is a symmetric operator, as the
conjugate gradient requires. Each half sweep reads only the other colour, so it runs in parallel
without any dependence on the order of the threads.

**Convergence.** On a constant coefficient the V-cycle reduces the residual by a factor of about
0.14 per cycle on 64^3 voxels, 0.17 on 65^3 (a last cell with a single child on every level)
and 0.18 on a flat grid of 256 x 256 x 24 voxels, below the target of 0.2 the tests hold it to.
As a preconditioner its effect shows in the iterations: the conjugate gradient needs 12 to 15
iterations on set 10 in the beads mode from 1000 to 100 um (200,000 to 200 M voxels), a number
that grows only slowly with the voxel count
([Perfusion](perfusion.md#the-pressure-system), [On the GPU](#on-the-gpu)).

**One operator, two systems.** The V-cycle reads its finest level through an operator
(`multigrid::Operator`) of a value per voxel: the conductances of the faces towards \(+x, +y,
+z\), the diagonal terms of faces to held voxels, the diagonal volume terms and which voxels are
unknowns. The perfusion's pressures give it the tissue's conductances, the faces to the beads as
held and the wells as volume terms; the transport's implicit diffusion
([Transport](transport.md#time-step-and-the-implicit-diffusion)) gives it the faces' diffusive
conductances, the arterial and portal bead links as held faces and the storages over the step,
\(S_c / \Delta t\), as volume terms. Both build their coarse levels from it by the rules above, so
the two systems share one multigrid and its tests. The perfusion's pressures keep their bits in
the trees mode; in the beads mode the sum of a cell's diagonal now takes its terms in the
operator's order, which can move their last bits (no pin holds them; the device's pressures stay
within 1e-10 of the CPU's).

**A grid one voxel thick.** An axis of one voxel (the 2D lobule) stays one cell on every level,
\(\lceil 1/2 \rceil = 1\): the other axes coarsen as before, and a coarse face across the thin
axis does not exist, while a coarse face along it lies on two fine faces, whose half sum is again
the conductance of the coarse cells' distance through the same thickness. On 256 x 256 x 1 voxels
held at two edges each V-cycle shrinks the residual by a factor of 5 or more, as on a cube.

**The diffusion's preconditioner.** The diffusion's system is \(S/\Delta t\) on the diagonal plus
the diffusive Laplacian; its diffusion number \(\kappa = \Delta t \max_c \sum_f D_f / S_c\) bounds
its condition by about \(1 + 2\kappa\). At a small \(\kappa\) the diagonal dominates and Jacobi (the
diagonal) converges in a few iterations; at a large one Jacobi's iterations grow with
\(\sqrt{\kappa}\) and fail to converge at the lobule's \(\kappa\) of about 1700 within 200, where
one V-cycle per iteration keeps them at 4 to 10. The solve takes Jacobi up to `KAPPA_VCYCLE` and the
V-cycle above it, on the CPU and the GPU alike (the two must take the same operations for the same
bits). The constant is 1. On the card that runs the heavy cases (an RTX 4090 in single,
`measure_the_device_preconditioners_cost_by_kappa`) the two cost a step alike from \(\kappa = 0.35\)
to 1.4: set 10 trees at 200 um takes 27.5 ms a step by Jacobi (2.8 iterations) against 27.7 by the
V-cycle (1) at 0.35, 34.2 (6.2) against 33.7 (2) at 1.4 and 83.7 (31.4) against 45.6 (3.9) at 22.5.
On the CPU the crossover lies at 1 to 2, near 1 in double and near 2 in single. And the V-cycle's
coarse levels and preconditioned residual take about 7.4 bytes per voxel on the device, which the
early memory check counts where twice a full voxel's \(\kappa\) is above the constant: at 1, set
1000 trees at 100 um counts Jacobi alone up to a step of about 2.8 s, where the V-cycle's bytes
would take it past the 64 bytes per voxel of the card's rule (at 0.5 it would from 1.4 s). A pulse
in a block of \(64^3\) voxels of 5 um, whose field holds the grid's highest frequencies, takes the
V-cycle at about half Jacobi's time from 0.08 on in single and at a third in double (the same
measure on the device's layout in the order of the voxels); the vessel fields are smooth on the
grid's scale, and at their shipped step (0.088 at most) take Jacobi in one iteration or two.

## Determinism

Two runs of the same build give the same bits, on any number of threads. Every reduction (dot
products, norms, flows) sums blocks of 4096 entries one after the other and adds the blocks'
sums in their order; every other operation is per entry, and each red-black half sweep writes
the new values of one colour from the other's into a scratch array. No reduction uses atomics.

## On the GPU

The kernels are plain CUDA C, compiled at run time by NVRTC once per precision with
`--fmad=false` (no product and sum fused into one rounding, as on the CPU), subnormal floats kept
in single precision (a flush to zero, `--ftz=true`, was tried and removed: [the
transport](transport.md#across-several-cards)), with the floating type `REAL` as a macro (`float`
or `double`), and cached on disk by the SHA-256 of the source,
the options and NVRTC's version; the host drives them through `cudarc` and loads the CUDA driver
when a device is opened, so no CUDA toolkit is needed to build slidesim. Every NVRTC call runs on
one engine thread that lives until the process ends. NVRTC frees its per-thread state when a
thread ends, and a thread that ended while the process was exiting corrupted the heap. On the
GPU:

- the conjugate gradient reaches the double precision tolerance: over the tissue its iterate,
  its residual and the operator's product are on the device in double, its search direction and
  preconditioned residual in the study's precision (`voxel.precision`, single by default), and
  the operator's faces in double; its vectors over the nodes are on the host. The operator's
  kernels recompute a voxel's diagonal from its faces, its bead tag and its wells' links, with
  the CPU's bits. The right-hand side is 0 but at the free voxels beside the beads' faces, which
  alone hold it;
- the V-cycle runs in the study's precision with the CPU's rules: the finest level's smoother
  and residual read the operator's faces and its diagonal in either precision, the coarse levels
  their own coefficients in `REAL`. In single precision with wells the diagonal is computed once
  into a vector in `REAL` where the memory budget has room for it (4 bytes per voxel), the same
  values: walking each voxel's links at every half sweep took more of the solve than any other
  step. Its finest right-hand side and iterate (the preconditioned residual) share a vector with
  the operator's product, which no step of the conjugate gradient needs at the same time;
- the tree solve stays on the host in double precision; each application of the operator or of
  the preconditioner moves a value per well between the device and the host: the pressure of the
  well's node to the device, where each voxel gathers its links, and the sum of the well's links
  over its ball to the host, a warp per ball whose lanes take two rows of its box at a time, a
  segment of 16 voxels each, and add their terms in the shape of every ball sum
  ([Perfusion](perfusion.md#trees-mode-terminals-as-wells)), the CPU's sum bit for bit;
- the voxels' tissue fractions, which the links' conductances take, are on the device as the
  host keeps them, the samples of each voxel in the lumen, a byte per voxel
  ([Geometry](geometry.md#volume-fractions)), from which each kernel takes the fraction's `float`
  \(1 - m / 64\) as the host does, bit for bit;
- the voxels' well links are built once on the device from the balls, in their compact table: per
  voxel a 64-bit start, per link a 32-bit entry of the ball and the voxel's samples inside it,
  from which the link's conductance \(G w / W\) follows as on the CPU, so the bits do not change
  (8 bytes per voxel and 4 per link, 4.3 GB for the 6.7e8 links of set 1000 in the trees mode at
  100 um, 20.7 bytes per voxel). The solve builds it where a tenth of the card's memory stays free
  after the solve with it, from the memory free when it starts (the CUDA context and other
  processes taken), and where the table holds the wells (fewer than \(2^{24}\)), in either
  precision, by the one rule of the transport's sweep too (`well_links_way`,
  [Transport](transport.md)), whose other clause, a table that takes no more than walking the
  bins, never holds for a solve, as its table only adds to the walk's buffers; else it finds
  the links walking the bins of the balls at each use ([no list of
  links](perfusion.md#trees-mode-terminals-as-wells)), with the same bits, as the room the
  estimate does not count (the modules, the driver's reservations, other processes) is worth more
  than the links' speed. Set 1000 at 100 um takes 12.4 GB in single precision with its diagonal
  (61.80 bytes per voxel measured, 61.86 estimated) and 16.7 GB with its table too (83.25
  measured, 83.32 estimated, the estimate the solve chooses by), which a card of 24 GB holds with
  more than a tenth free; on a card of 64 bytes per voxel it walks the bins.
  With the table the perfusion phase of a run of set 1000 at 100 um in single on one RTX 4090
  takes 4.82 s (4.83, 4.82 and 4.81 s in three rounds) against 5.29 s walking the bins (main of
  2026-12-10, c06bdc31: 5.29, 5.28 and 5.29 s, the rounds alternating), the same store bit for
  bit;
- the imbalance's check runs on the device but for the nodes' rows: the pressures gathered at the
  bead faces' voxels, the wells' flows and the magnitudes \(\mathcal{M}\) of the tissue and the
  wells summed in the CPU's order; the solution's pressures (NaN outside the unknowns, the beads'
  at their voxels) and the terminals' flows are computed there too, and the pressures downloaded
  through page-locked buffers;
- every reduction has a fixed shape, so a run gives the same bits on the same build and device:
  a dot product sums each fixed brick of \(16^3\) voxels of the grid in a warp (lane \(j\)
  adding every 32nd voxel from \(j\), the lanes merged in order) and combines the bricks in a
  fixed tree, a shape that does not depend on how the grid is cut between cards;
- the memory a solve needs is computed from the grid before anything is allocated, about 56
  bytes per voxel in single precision and 71 in double, with wells their arrays (a byte per
  voxel, 4 more for the diagonal in single precision, and the balls) and their compact table on
  top where the card has room for it, the bins walked within the run's limit of 64 bytes per
  voxel per card in single precision; a problem too large for the device stops with the memory
  needed and free.

A single-precision preconditioner inside a double-precision Krylov iteration is a form of mixed
precision iterative refinement ([Göddeke et al. 2007](#references); [Carson and Higham
2018](#references)): the preconditioner only needs to approximate the inverse, so its precision
bounds the rate of convergence but not the accuracy, which the operator and the residual
computed in double set. The solve in single precision therefore reaches the same tolerance of
1e-10.

Set 10 measurements on one machine: an NVIDIA RTX 4090 and two AMD EPYC 7763, the release build of
the command line tool of #38 (the trees rows of #40), before the wells' terms and the imbalance's
check moved to the device, the CPU on 32 threads; the solve is the perfusion phase of the run's
summary, on the GPU including the setup, the uploads and the downloads; the device memory is the
peak use, sampled every 50 ms, including the CUDA context of about 0.4 GiB. The grids hold 25 M
voxels at 200 um, 200 M at 100 um and 200,000 at 1000 um, and the imbalance's tolerances are
1.4e-10, 4.9e-10 and 1.9e-9:

| Case | Solver | Iterations | Residual | Imbalance | Solve | Memory |
| --- | --- | --- | --- | --- | --- | --- |
| beads,&nbsp;200&nbsp;um | CPU | 14 | 3.9e-11 | 1.6e-11 | 6.00 s | - |
| | GPU, double | 14 | 3.9e-11 | 7.8e-12 | 0.80 s | 2.8 GiB |
| | GPU, single | 15 | 2.4e-11 | 1.9e-11 | 0.74 s | 2.5 GiB |
| beads,&nbsp;100&nbsp;um | CPU | 15 | 3.3e-11 | 1.3e-10 | 46.95 s | - |
| | GPU, double | 15 | 3.3e-11 | 2.5e-10 | 6.40 s | 19.6 GiB |
| | GPU, single | 16 | 2.1e-11 | 7.9e-11 | 5.81 s | 17.4 GiB |
| trees,&nbsp;1000&nbsp;um | CPU | 8 | 1.1e-13 | 1.8e-9 | 0.080 s | - |
| | GPU, double | 8 | 1.1e-13 | 1.8e-9 | 0.035 s | - |

On the beads grids the GPU solves 7.5 (200 um) and 7.3 times (100 um) faster than the 32 CPU
threads in double precision and 8.1 times in single; the trees grid at 1000 um is too small to
fill the GPU (2.3 times). From 200 to 100 um, 8 times the voxels, the solve in double takes 8.0
times as long, so it scales with the voxel count, and both precisions fit 200 M voxels on the
24 GiB of the card. The GPU in double takes the iterations of the CPU in every case; single takes
one more on the beads grids.

With the wells' terms and the imbalance's check on the device (measured on 2026-12-06, one RTX 4090,
32 host threads), the perfusion phase of a run in single precision at 100 um takes 4.3 s for set 10
with beads (16 iterations) and 7.9 s for set 1000 in the trees mode (10 iterations, its links found
from the balls), the setup and the pressures kept for the transport's plan included; an iteration of
set 10 with trees at 200 um takes 31.8 ms with the links stored and 31.5 ms with them found from the
balls, as its balls overlap little, while on set 1000 at 100 um stored links would save about 0.25 s
of the solve (measured with the links stored by a switch for the test).

With the search direction and the preconditioned residual in single precision, the V-cycle's
finest vectors in the memory of the operator's product and the right-hand side at the bead faces'
voxels alone (measured on 2026-12-08, one RTX 4090, 32 host threads, the solve alone, the median of
15 solves in 5 processes alternating with the build before, 6 in 3 for set 1000), a solve in single
precision takes 2.63 s for set 10 with beads at 100 um (4.30 s before, 16 iterations either way)
and 0.38 s for set 10 with trees at 200 um (0.60 s, 8 iterations). Its buffers peak at 56.4 and
59.5 bytes per voxel (91.4 and 99.6 before). With the diagonal recomputed at every sweep, set
1000 in the trees mode at 100 um took 7.2 s (7.3 s before, 10 iterations, its links found from
the balls either way), longer than in double precision, which stores its links: 6.2 s.

With the diagonal kept in single precision and the tissue fractions a byte per voxel (measured
the same way, 3 solves each), set 1000 at 100 um takes 5.5 s in single precision, 4.42 s of
it the iterations, against 6.5 s and 5.20 s in double, at 61.8 and 90.7 bytes per voxel; set
10 with trees at 200 um takes 0.39 s in single and 0.44 s in double, at 60.5 and 76.1 bytes per
voxel. The kernels of the set 1000 solve on the device (Nsight Systems, the sum over each
kernel's launches):

| Kernel | Single, diagonal recomputed | Single, diagonal kept | Double, links stored |
| --- | --- | --- | --- |
| `half_sweep_fine` (80 launches) | 1994 ms | 642 ms | 1575 ms |
| `ball_sums_real` (20) | 1052 ms | 1054 ms | 1016 ms |
| `magnitude_blocks` (5) | 590 ms | 588 ms | 285 ms |
| `ball_sums` (11) | 581 ms | 583 ms | 581 ms |
| `apply_real` (10) | 503 ms | 503 ms | 370 ms |
| `residual_restrict_fine` (10) | 499 ms | 75 ms | 375 ms |
| `load_b` (10) | 381 ms | 382 ms | 275 ms |
| `apply` (5) | 239 ms | 240 ms | 185 ms |
| `store_diagonal` (1) | - | 39 ms | - |
| All kernels | 6278 ms | 4503 ms | 5261 ms |

The wells' sums over the balls (`ball_sums`, `ball_sums_real`) now take a third of the solve's
kernels in single precision; the operator's application, the finest right-hand side and the
magnitudes still walk the links from the balls, where double reads them from their rows.

The GPU agrees with the CPU: the flows out of the beads differ by at most 4.7e-11 of the inflow
in double precision and 1.3e-10 in single, those of the trees by 2.9e-11 at the roots and 2.3e-14
at the terminals, and the pressures, stored in single precision, by at most one step of
single precision. Single precision is faster than double by its narrower vectors, the V-cycle's
and the conjugate gradient's search direction and preconditioned residual, not by more: the
V-cycle is bound by memory bandwidth, and the conjugate gradient's iterate, residual and
operator's product and the finest level's faces stay in double in both.

## References

- Briggs WL, Henson VE, McCormick SF (2000). *A Multigrid Tutorial*, 2nd ed. SIAM.
  [doi:10.1137/1.9780898719505](https://doi.org/10.1137/1.9780898719505)
- Carson E, Higham NJ (2018). Accelerating the solution of linear systems by iterative
  refinement in three precisions. *SIAM J. Sci. Comput.* 40(2):A817-A847.
  [doi:10.1137/17M1140819](https://doi.org/10.1137/17M1140819)
- Göddeke D, Strzodka R, Turek S (2007). Performance and accuracy of hardware-oriented native-,
  emulated- and mixed-precision solvers in FEM simulations. *Int. J. Parallel Emergent Distrib.
  Syst.* 22(4):221-256.
  [doi:10.1080/17445760601122076](https://doi.org/10.1080/17445760601122076)
- Hines M (1984). Efficient computation of branched nerve equations. *Int. J. Bio-Med.
  Comput.* 15(1):69-76.
  [doi:10.1016/0020-7101(84)90008-4](https://doi.org/10.1016/0020-7101(84)90008-4)
- Mohr M, Wienands R (2004). Cell-centred multigrid revisited. *Comput. Vis. Sci.*
  7(3-4):129-140. [doi:10.1007/s00791-004-0137-0](https://doi.org/10.1007/s00791-004-0137-0)
- Saad Y (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed. SIAM.
  [doi:10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)
- Trottenberg U, Oosterlee CW, Schüller A (2001). *Multigrid*. Academic Press, San Diego.
  ISBN 978-0-12-701070-0.
