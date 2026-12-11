# Perfusion

!!! success "Implemented"

    The perfusion problem of both terminal modes and its solve on the CPU and on an NVIDIA GPU
    run today (`crates/voxel/src/problem.rs`, `src/perfusion/`; the solve on the page
    [Linear solver](solver.md)).

The perfusion is steady and solved once per run, before the transport: the blood pressure in
every tissue voxel and in every vessel node, and from it the flows through every voxel face,
every edge of the trees and every exchange between the trees and the tissue. These flows are the
velocity field of the [transport](transport.md). The finite element counterpart is on the page
[Perfusion](../perfusion.md).

## The model

**Tissue.** The sinusoidal blood flows through the tissue as through a porous medium, by Darcy's
law: the flux per unit area is \(-\sigma \nabla p\), with the conductivity \(\sigma = \kappa/\mu\)
of the permeability \(\kappa\) (`perfusion.k_across`, um^2) and the viscosity \(\mu\) (Pa s). Only
the tissue share \(\theta\) of a cross-section carries it, and blood is incompressible, so in
steady state

\[
-\nabla \cdot \left( \sigma\, \theta\, \nabla p \right) = q
\]

with \(q\) the blood the trees' terminals put into the tissue (negative where the venous
terminals take it out), and no flow through the faces of the box. The tissue is isotropic: a
permeability by map, a flow direction or `k_along` is refused, where the finite elements accept
them. The sinusoids of a lobule are oriented and the lobule's permeability anisotropic
([Debbaut et al. 2014](#references)); whether this matters at the scale of a voxel of many
lobules is left to a comparison with the exact 3D lobule models.

**Trees.** Along the graph of vessel pieces
([Grid and geometry](geometry.md#nodes-edges-and-pressure-points)) the flow is Poiseuille's, and
at every node the flows balance:

\[
\sum_{n' \sim n} G_{nn'}\, (p_n - p_{n'}) + \sum_{i \in \text{ball}(n)} g_{n i}\, (p_n - p_i)
+ G_{\text{root}, n}\, (p_n - p_{\text{root}}) = 0,
\]

the first sum over the edges from node \(n\) to its neighbours \(n'\) (\(G_{nn'}\) the conductance
\(G_{ab}\) of [Grid and geometry](geometry.md#nodes-edges-and-pressure-points)), the second over
the well couplings of a terminal node (trees mode), the last for a root node. The two compartments
exchange blood only at the terminals. Coupling a graph that is not aligned with the grid to the
grid cells through extra connections is also the device of the embedded discrete fracture models
of reservoir simulation, where a fracture exchanges with the matrix cells it crosses through
non-neighbour connections ([Lee et al. 2001](#references); [Moinfar et al. 2014](#references)).

## Finite volumes in the tissue

The tissue equation is discretized by cell-centred finite volumes with the two-point flux
approximation ([Eymard et al. 2000](#references)): a pressure per voxel at its centre, and the
flow through the face between neighbours \(i\) and \(j\)

\[
Q_{ij} = G_{ij}\, (p_i - p_j), \qquad
G_{ij} = \sigma\, h \; \frac{2\, \theta_i\, \theta_j}{\theta_i + \theta_j}.
\]

<figure class="vx-figure">
--8<-- "methods/voxel/face-conductance.svg"
<figcaption>The conductance of a face. From the centre of voxel i to the face and on to the
centre of voxel j the flow crosses two half voxels in series, each of length h/2 and area
h², of conductivity σθ: G = σh² / (h/(2θi) + h/(2θj)), the harmonic mean of the tissue
fractions. A voxel inside a large vessel has no tissue and closes its faces.</figcaption>
</figure>

The harmonic mean is the series of the two half voxels, each conducting with its own tissue
fraction:

\[
\frac{1}{G_{ij}} = \frac{h/2}{\sigma\, \theta_i\, h^2} + \frac{h/2}{\sigma\, \theta_j\, h^2}.
\]

It is the standard choice for coefficients that jump between cells: it keeps the flux continuous
across the face, and a face to a voxel without tissue (\(\theta = 0\), inside a large vessel)
closes, as carving the lumen does in the finite elements. The upper faces of the box have
\(G = 0\), so the box faces carry no flux. With \(\theta = 1\) everywhere the scheme is the
7-point Laplacian scaled by \(\sigma h\), second-order accurate for a smooth pressure. A voxel
with no conductance at all (no tissue, or every face closed and no well) is no unknown.

Every face flux enters the equations of its two voxels with opposite signs, so the discrete fluxes
are conservative by construction: the flows out of each voxel sum to its residual, which the solve
drives to 1e-10 of the right-hand side. No equilibration of fluxes is needed, as it is for the P1
velocity of the finite elements ([conservative velocity](../perfusion.md#conservative-velocity)).

## The terminals

A study chooses one of two terminal modes (`mesh.terminals`).

### Beads mode: the finite element equivalent

The beads mode reproduces the physics of the finite element study `vessels_10_ged`, which is the
exact reference for it. Every terminal of the three trees is a bead of radius \(R_b =
\max(\texttt{bead\_um}, r_w)\), \(r_w\) the lumen radius of the terminal's vessel, as the finite
elements' beads are. Every voxel whose centre lies within \(R_b\) of the terminal point is a
Dirichlet voxel at the pressure of its tree's tag (`A_terminal`, `P_terminal`, `V_terminal` of
`perfusion.boundaries`); a voxel in several beads takes the one whose surface is farthest from its
centre. There are no tree nodes, the lumen is not carved (\(\theta = 1\)) and the porosity is
uniform. A bead that holds no voxel centre is an error: its pressure would hold nothing, so
`bead_um` must be raised or the voxels made smaller. The bead surface is a staircase of voxels,
resolved at the voxel size; the planned comparison with the finite elements uses beads of at least
12 voxels in radius (1200 um at 100 um voxels).

Set 10 measurements: at 400 um (3.1 M voxels, 8,847 of them in beads) the total flow is
3.2604e12 um^3/s against the finite elements' 3.330e12 (-2.1 %). A comparison within the
finite elements' own discretization error, estimated by one refinement of their mesh, is
planned for the validation stage.

### Trees mode: terminals as wells

In the trees mode the trees are simulated as graphs, and each terminal node exchanges blood with
the tissue voxels in a ball of radius \(R\) (`terminal_ball_um`) around its terminal point: A and
P terminals feed the tissue, V terminals drain it. A terminal of the synthetic trees stands for
the inflow of many lobules through vessels the tree does not resolve, so its blood enters the
tissue spread over a territory rather than at a point; the ball is that territory. The exchange
is a well model in the sense of reservoir simulation ([Peaceman 1978](#references)): a
conductance between the node and the mean pressure of the ball, derived from the analytic
pressure around the terminal, so that the result does not depend on the voxel size once the ball
spans a few voxels.

<figure class="vx-figure">
--8<-- "methods/voxel/well-ball.svg"
<figcaption>The well of a terminal. Left: the ball of radius R around the terminal point over
the voxel grid; each voxel couples to the node with a weight from its overlap with the ball
times its tissue fraction (shade), so the voxels in the vessel's own lumen weigh less. Right:
the pressure around the terminal in the two source models of the derivation. Solid: the flow
spread uniformly over the ball, whose mean over the ball (orange) is what the voxels see.
Dashed: the flow leaving a point, which equals that mean at r<sub>e</sub> = 5R/6 and gives the
pressure at the opening, at the lumen radius r<sub>w</sub>. The drop between the two is Q/G.
Below: in the trees mode the flow from the node passes the terminal conductance of the
unresolved vessels and then the well, in series.</figcaption>
</figure>

**The well conductance.** The derivation takes the tissue around the terminal as unbounded and
homogeneous, of conductivity \(\sigma\): outside the lumen the tissue fraction is close to 1, and
the pressure the other terminals and the boundaries induce adds linearly and is carried by the
voxel pressures. A terminal puts the flow \(Q\) into it. Two models of the source are used, one
for each end of the well.

*The territory: a source spread uniformly over the ball.* \(-\sigma \nabla^2 p =
Q / (\tfrac43 \pi R^3)\) inside the ball of radius \(R\), \(0\) outside, \(p \to 0\) far away.
The radially symmetric solution, continuous with a continuous derivative at \(r = R\), is

\[
p_{\text{ball}}(r) = \begin{cases}
\dfrac{Q\, (3R^2 - r^2)}{8 \pi \sigma R^3}, & r \le R, \\[2ex]
\dfrac{Q}{4 \pi \sigma r}, & r \ge R,
\end{cases}
\]

and its mean over the ball, the pressure the voxels of the ball see, is

\[
\begin{aligned}
\bar p &= \frac{3}{R^3} \int_0^R p_{\text{ball}}(r)\, r^2\, dr
= \frac{3 Q}{8 \pi \sigma R^6} \left( R^5 - \frac{R^5}{5} \right) \\
&= \frac{3 Q}{10 \pi \sigma R}
= \frac{Q}{4 \pi \sigma\, r_e}, \qquad r_e = \frac{5R}{6}.
\end{aligned}
\]

*The opening: a point source.* The blood leaves the terminal's vessel through its open end, of
radius \(r_w\), and spreads from there; near the opening the flow is that of a point source,

\[
p_{\text{point}}(r) = \frac{Q}{4 \pi \sigma r},
\]

and the pressure at the opening is \(p_w = p_{\text{point}}(r_w)\). The two models agree outside
the ball, and the ball's mean is the point-source pressure at the equivalent radius:
\(\bar p = p_{\text{point}}(r_e)\). The well conductance, the flow per pressure drop from the
opening to the ball's mean, is therefore the conductance of the spherical shell from \(r_w\) to
\(r_e\) around a point source:

\[
G = \frac{Q}{p_w - \bar p} = \frac{4 \pi \sigma}{1/r_w - 1/r_e}
= \frac{4 \pi \sigma}{1/r_w - 6/(5R)}.
\]

This combination is an assumption of the model, not a consequence of either source model alone.
Under the uniform source alone the pressure at \(r_w\) would be \(p_{\text{ball}}(r_w)\) and the
conductance \(40 \pi \sigma R / (3 - 5 r_w^2/R^2)\), which depends on the vessel only weakly (its
denominator falls from 3 to 1.75 over the allowed \(r_w \le R/2\)) and is about 6 times the
shell's on set 10: it would put almost no resistance at the opening, where the flow of a whole
terminal converges on a lumen of radius \(r_w\). The point source at the opening keeps that
resistance, and the formula has the right limits: for a large ball, \(R \to \infty\), it tends to
\(4 \pi \sigma r_w\), the conductance of a sphere of radius \(r_w\) into an unbounded medium; it
grows as the ball shrinks, and at \(R = \tfrac65 r_w\), where \(r_e = r_w\), it is infinite. The
shell from \(r_w\) to \(r_e\) stands for the resistance between the vessel's end and its
territory, which the unresolved vessels of a terminal would carry, taken as that of radial Darcy
flow.

This is Peaceman's argument in three dimensions ([Peaceman 1978](#references)): the pressure of
a grid block that holds a well, a true point or line source, is not the well's pressure but the
radial solution at an equivalent radius (about 0.2 of the block width on a square grid), which
gives the well index between the two. Here the block is replaced by a ball of a size chosen by
the model, so for the continuous ball mean the equivalent radius \(r_e = 5R/6\) is exact and
independent of the grid; on the grid the mean is approximated by the voxels (below), which is
where the voxel size enters. The distributed sources of [Koch et al. (2020)](#references) build
the same kind of coupling for 1D-3D models.

**The terminal conductance.** The node of a terminal is the end of the resolved tree, and the
opening above is where its blood enters the tissue. In the liver the vessels in between, below
the resolution of the synthetic trees, carry most of the pressure drop: the arterioles and the
portal venules before the sinusoids (arterial blood enters the tree at about 80 mmHg and the
portal blood at 10 mmHg, and both reach the sinusoids at about 6 mmHg), and the central and
sublobular veins after them, down to the hepatic veins' 4 mmHg. A study can give each tree the
total conductance of these unresolved vessels below its terminals
(`perfusion.terminal_conductance_total_um3_per_s_pa`, per tree `A`, `P` or `V`, in
um^3/(s Pa)); each of the tree's \(T\) terminals takes \(G_{\text{term}} = G_{\text{total}} / T\),
so the same totals hold for vessel sets of any density, and a total of a tree the vessel set has
no terminal of is refused, naming the tree. \(G_{\text{term}}\) lies in series with the well,
so the node and the ball's mean are joined by

\[
G_{\text{eff}} = \frac{1}{1/G + 1/G_{\text{term}}},
\]

and the node's pressure is \(p_n = p_w + Q / G_{\text{term}}\). A tree without a terminal
conductance has \(G_{\text{eff}} = G\) and \(p_n = p_w\). The beads mode has no wells and refuses
the input. The bile's tree B takes its total by the same rule
(`bile.terminal_conductance_total_um3_per_s_pa`, [Gadoxetate](gadoxetate.md#the-bile-phase)).

**On the grid.** The ball's mean is approximated by a weighted mean of the pressures of the
voxels the ball meets, and the conductance is split over them:

\[
g_{n i} = G_{\text{eff}}\, \omega_i, \qquad
\omega_i = \frac{s_i\, \theta_i}{\sum_{j \in \text{ball}} s_j\, \theta_j},
\]

\[
Q_n = \sum_i g_{n i}\, (p_n - p_i) = G_{\text{eff}} \left( p_n - \sum_i \omega_i\, p_i \right),
\]

with \(s_i\) the share of the 64 samples of voxel \(i\) within \(R\) of the terminal point (as
for the [volume fractions](geometry.md#volume-fractions)). The tissue fraction weights the voxels
by their blood volume (the porosity is uniform), so the voxels of the terminal's own lumen take
little. The part of a ball beyond the box holds no voxel, so the weights of a ball cut by the box
or by the lumen are renormalized over its tissue voxels and the conductances always sum to
\(G_{\text{eff}}\). The balls of terminals close to each other overlap and their exchanges add.

**No list of links.** A link \(g_{ni}\) is computed where it is used, from what the ball keeps:
its box of voxels, row by row along \(x\) the voxels with a sample inside and of those the run of
voxels wholly inside, the sample counts \(64\, s_i\) of the other voxels of the row (a byte each,
the voxels of the ball's surface), \(G_{\text{eff}}\) and the sum of the unnormalized weights
\(W = \sum_j s_j \theta_j\). Then \(g_{ni} = (G_{\text{eff}}\, s_i \theta_i) / W\), each operation
in double in this order, the same bits wherever it is computed. A terminal runs over the voxels of
its box in their order, a voxel over the balls that reach it in the order of the terminals: a grid
of bins, each of the size of the largest box over 8 and at least 2 voxels wide (a bin per 8
voxels at most, however small the balls), lists the balls that reach it: a row of the ball's box
reaches a bin with a voxel from the row's first voxel with a sample inside to its last, so the
corners of a box, which its ball leaves empty, list no ball. On set 1000 at
100 um the 3003 balls of 4000 um reach 6.7e8 voxels; a list of their links would hold 6.7e8
entries, the balls keep 1.7e7 rows and 5.9e7 sample counts. The GPU's solve keeps a compact table
of them by voxel where the solve with it leaves a tenth of the card free and else walks the bins
at each use, the rule of the transport's sweep too: per link only its ball and the voxel's samples
inside, 4 bytes, from which the link follows by the same operations ([Linear
solver](solver.md#on-the-gpu)). The table is the solve's own, freed with it, not the one the
transport's plan builds by slot, so that the cells of a wavefront read their rows side by side
([Transport](transport.md)): kept for the plan it would add 4.3 GB to the plan's peak on set 1000
at 100 um for at most the 0.2 s in which the build of the transport's flows makes its own.

**The sums over a ball.** Every sum over a ball's links has one shape: the flow from the
voxels into a node (\(\sum_i g_{ni} p_i\), the solve's product with \(A_{nt}\)), the magnitude of
its couplings in the imbalance's floor, a terminal's flow into the tissue, and in the transport a
node's in-flows from its ball and its continuity residual. Each row of the ball's box along
\(x\) is cut at the grid's multiples of 16 voxels into segments, the places where a cut between
two GPUs may fall ([Transport](transport.md#across-several-cards)):

```text
segment: its terms left to right, its first term first
row:     its segments' sums left to right
ball:    the rows' sums (along x, by y then z) in the fixed tree of pairs
```

The fixed tree adds the rows' sums in aligned pairs, level by level, an odd last one carried up,
as the sums per brick of the grid are combined. A card that holds part of a ball sums the
segments it holds, and the rows and the tree are combined from every card's segment sums, so the
sum does not depend on where the ball is cut: one card and several give the same bits, and the
CPU and the GPU too. A segment without a link adds nothing (it is \(-0\), the addition's
identity). The shape changed the GPU's pressures of set 10 trees at 400 um in their last bits,
within the solve's tolerance (the pin of the test `the_well_csr_matvec_keeps_the_bits`).

**Limits.** The ball must be at least twice the lumen radius, \(R \ge 2 r_w\): at
\(R = \tfrac65 r_w\) the conductance is infinite, and below \(2 r_w\) the lumen fills a large
share of the ball. A smaller ball is an error naming the terminal and the radius it needs; the
engine never enlarges a ball silently. The ball must also hold at least a voxel (\(R \ge h\)),
and it must reach some tissue. The terminals of set 10 are thick (vessel radii from 1167 to
1830 um), so its trees study takes \(R = 4000\) um, above \(2 \times 1830\) um.

## A worked example: set 10

The numbers of set 10 in the calibrated trees study (\(\kappa = 2000\) um^2, \(\mu = 0.0024\) Pa s,
so \(\sigma = 833{,}333\) um^2/(Pa s); [Calibration](#calibration)) give a sense of the sizes
involved:

- a face between two tissue voxels at \(h = 400\) um: \(G_{ij} = \sigma h = 3.33 \times 10^8\)
  um^3/(s Pa), at 1000 um \(8.33 \times 10^8\);
- a vessel piece of radius 1470 um and length 781 um near a terminal: \(\pi r^4 / (8 \mu L) = 9.8
  \times 10^{11}\) um^3/(s Pa), about 1,200 faces at 1000 um, so a flow of
  \(10^{12}\) um^3/s drops the pressure along it by only about 1 Pa;
- the well of a terminal with \(r_w = 1500\) um and \(R = 4000\) um: \(G = 4\pi\sigma / (1/1500 -
  6/20000) = 2.86 \times 10^{10}\) um^3/(s Pa), 86 times a face at 400 um. Coupled to a single
  voxel, it would pin that voxel's pressure to the node's; spread over the about 4,200 voxels of
  the ball at 400 um, a link is on average about 1/50 of a face, and the terminal's flow enters a
  territory instead of a point;
- the terminal conductances of the study, its totals over set 10's 11 terminals per tree:
  \(7.06 \times 10^6\) (A), \(4.06 \times 10^8\) (P) and \(1.16 \times 10^9\) (V) um^3/(s Pa)
  per terminal, about 4,000, 70 and 25 times below that well.

The trees conduct far better than the tissue, and the terminal conductances far worse than the
wells, so the pressure drops along the trees by little, across the terminal conductances by most
of the way from the roots to the sinusoids, and in the tissue and the wells by a few tenths of a
mmHg.

### Calibration

The shipped trees studies of set 10 (`vessels_10_ged_trees.study.json` and its cell study
`vessels_10_ged_trees_cells.study.json`) are calibrated to the blood flow of the liver, with
values that hold for every vessel set of the Rectangle_quad family alike.
`scripts/calibration/perfusion.py` derives them again when the trees change: it writes the
studies of each set, solves their perfusion alone with the example `perfusion_flows` of the voxel
crate (`cargo build --release -p voxel --example perfusion_flows`), fits and writes the shipped
studies. The vessel sets of 10, 100, 1000 and 10000 terminals per tree are VascularTrees builds of
2026-12-07 (the lab's Julia generator of vessel trees, commit `ee8d9e6`), not in the repository
(34 MB for set 10000): the script's `--help` says where to copy them from, and it checks their
files against `scripts/calibration/trees.sha256` before it solves. Its set 10 is a newer build
than the repository's `testdata/studies/vessels/Rectangle_quad_10` (other radii and pressures),
which gives the same flows to the digits shown below. Every solve is cached by the SHA-256 of the
binary, of the trees' files and of its study and scene, so a new engine or new trees solve anew.

**Targets.**

| Quantity | Target | Reference |
| --- | --- | --- |
| total perfusion | about 1 mL/min per mL of tissue | 100 to 130 mL/min per 100 g of liver ([Lautt 2009](#references)); the round lower end, see below |
| arterial share | about 25 %, the portal vein 75 % | [Lautt 2007](#references), [Lautt 2009](#references) |
| sinusoidal (tissue) pressure | between the portal root (10 mmHg) and the venous root (4.05 mmHg), a mean of about 6 mmHg | the hepatic venous pressure gradient, the sinusoidal over the free hepatic venous pressure, is 1 to 5 mmHg in the healthy liver ([Bosch et al. 2009](#references)) |
| direction | every root and every terminal with its tree | |
| independence from the set | sets 10, 100 and 1000 within about 10 % | |

The target of the perfusion is the round lower end of the cited range: the block is a coarse
model whose perfusion matters for where and when the blood arrives, not to a few tens of
percent, and the totals map onto it linearly: with the tissue at one pressure (Identifiability,
below) all three flows are proportional to their totals, so a target of 1.15 mL/min/mL, the
range's middle, takes all three totals 15 % higher and leaves the share and the tissue pressure
as they are. The perfusion is over the block's tissue volume, the sum of \(\theta h^3\) (187.8, 183.9 and
179.6 mL for sets 10, 100 and 1000: the denser trees take more lumen). The root pressures are
the trees': A 80 mmHg (10,665.8 Pa) and P 10 mmHg (1,333.2 Pa) from the vessel set, V 540.4 Pa
from the study.

**Knobs.** The tissue's permeability \(\kappa\) (`k_across`), one value for every set, and on
each tree X of A, P and V a total terminal conductance \(G_{X,\text{total}}\), the same for every
set (`terminal_conductance_total_um3_per_s_pa`), of which the engine gives each of the set's
\(T_X\) terminals of the tree \(G_{X,\text{total}} / T_X\) (\(T_X\) = 11, 101, 1001 and 10,001
in sets 10, 100, 1000 and 10000). The
totals are the vessels below the trees' terminals: the arterioles, the portal venules, and the
central and sublobular veins. A finer tree resolves more of them in more, thinner branches, and
the total, what blood meets between the roots and the sinusoids of the whole block, stays.

**Identifiability.** Where the tissue and the wells conduct far better than the terminal
conductances, the tissue is nearly at one pressure \(p_t\) and each tree is its total
conductance between its root and \(p_t\):

\[
Q_A = G_{A,\text{total}} (p_A - p_t), \quad Q_P = G_{P,\text{total}} (p_P - p_t), \quad
-Q_V = G_{V,\text{total}} (p_t - p_V), \quad Q_A + Q_P = -Q_V.
\]

Each total then sets one target: \(G_{A,\text{total}}\) the arterial flow, \(G_{P,\text{total}}\)
the portal flow (with it the total and the share), \(G_{V,\text{total}}\) the tissue pressure at
that total. With the targets \(Q = 1\) mL/min/mL over 184 mL (3.07e12 um^3/s), a share of 0.25
and \(p_t = 6\) mmHg (800 Pa), they are \(7.8 \times 10^7\), \(4.3 \times 10^9\) and
\(1.18 \times 10^{10}\) um^3/(s Pa), within 10 % of the fit. The permeability is not
identified by these targets: it sets how far the tissue is from one pressure, which is what makes
the sets differ, since the conductance of the tissue and the wells grows with the number of
terminals and the terminal conductances' totals do not. So the permeability has a lower bound,
the smallest value at which the sparse set 10 flows like the dense sets; above it the sets
still draw closer, but by little (set 10's flow from 2.3 % below set 1000's at 2000 um^2 to 0.2 %
at 5000 um^2, the totals within 2 %). The fit (Gauss-Newton in the logarithms of the totals, the three targets on the three
sets in the least-squares sense, at 400 um) at several permeabilities:

| \(\kappa\) (um^2) | \(G_{A,P,V,\text{total}}\) (um^3/(s Pa)) | Set 10 / set 1000: flow (mL/min) | Arterial share | Tissue pressure p5-p95, set 10 (mmHg) |
| --- | --- | --- | --- | --- |
| 107.4 | 6.94e7, 4.92e9, 2.05e10 | 125.1 / 206.4 | 0.322 / 0.200 | 5.59-7.28 |
| 1000 | 7.76e7, 4.52e9, 1.32e10 | 176.8 / 187.3 | 0.259 / 0.245 | 5.85-6.26 |
| 2000 | 7.77e7, 4.47e9, 1.27e10 | 180.8 / 185.0 | 0.254 / 0.248 | 5.91-6.14 |
| 5000 | 7.77e7, 4.44e9, 1.25e10 | 183.3 / 183.6 | 0.251 / 0.250 | 5.96-6.05 |

The study takes \(\kappa = 2000\) um^2: set 10's flow within 2.3 % of set 1000's, where 1000
um^2 leaves 5.6 %. The totals hardly move with it. The permeability of 107.4 um^2 of the finite
element study, where the tissue between the beads carries the whole drop from the terminal
pressures to the drain, leaves set 10 with 61 % of set 1000's flow and a third more of it
arterial, however the totals are chosen.

**Fitted values** (`scripts/calibration/perfusion.json`; the fit at 200 um repeats the one at
400 um):

| Knob | Value | Set 10 per terminal (the engine's share) |
| --- | --- | --- |
| `k_across` | 2000 um^2 | |
| \(G_{A,\text{total}}\) | 7.771e7 um^3/(s Pa) | 7.065e6 |
| \(G_{P,\text{total}}\) | 4.467e9 um^3/(s Pa) | 4.061e8 |
| \(G_{V,\text{total}}\) | 1.275e10 um^3/(s Pa) | 1.159e9 |

**Achieved** (CPU, double precision):

| Set | Voxel | A | P | V (mL/min) | Perfusion (mL/min/mL) | Arterial share | Tissue pressure mean, p5-p95 (mmHg) | Terminals against their tree | Local perfusion p10, p50, p90, p99 (mL/min/mL) | Tissue reached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 400 um | 45.9 | 134.9 | -180.8 | 0.963 | 0.254 | 6.04, 5.91-6.14 | none | 0, 0, 0, 33.5 | 3 % |
| 100 | 400 um | 45.9 | 139.3 | -185.2 | 1.007 | 0.248 | 5.98, 5.95-6.00 | none | 0, 0, 4.90, 10.7 | 23 % |
| 1000 | 400 um | 45.9 | 139.1 | -185.1 | 1.031 | 0.248 | 5.98, 5.96-5.99 | none | 0.09, 0.89, 2.09, 3.42 | 92 % |
| 10000 | 400 um | 45.9 | 138.2 | -184.1 | 1.046 | 0.249 | 5.99, 5.98-5.99 | none | 0.67, 1.02, 1.43, 1.96 | 100 % |
| 10 | 100 um | 45.9 | 134.9 | -180.8 | 0.963 | 0.254 | 6.04, 5.91-6.14 | none | 0, 0, 0, 33.6 | 2 % |
| 100 | 100 um | 45.9 | 139.3 | -185.2 | 1.007 | 0.248 | 5.98, 5.95-6.00 | none | 0, 0, 5.33, 10.9 | 20 % |
| 1000 | 100 um | 45.9 | 139.1 | -185.1 | 1.031 | 0.248 | 5.98, 5.96-5.99 | none | 0.00, 0.89, 2.11, 3.46 | 90 % |
| 10000 | 100 um | 45.9 | 138.2 | -184.1 | 1.046 | 0.249 | 5.99, 5.98-5.99 | none | 0.67, 1.02, 1.43, 1.97 | 100 % |

The flows, the shares and the tissue pressures are the same at 400, 200 and 100 um to the digits
shown (the repository's set 10 of the shipped study too); only the local perfusion's edges move,
as the balls' surfaces are resolved more finely. The runs of the cell study on an A100 in single
precision at 100 um give the same root flows to 0.1 mL/min. Set 10's 2.3 % less flow than set
1000 and its 6.6 % lower perfusion per mL (its tissue is 4.6 % larger, its lumens smaller) are
the spread between the sets; all three are within 4 % of the target. Set 10000 (10 001 terminals
per tree), not part of the fit, checks it: with the same totals it takes 1.046 mL/min/mL, 25 %
arterial, at 400, 200 and 100 um alike (a solve of 4 min on 16 CPU threads and 38 GB at 100 um).

The local perfusion is the blood the arterial and the portal wells put into each voxel per its
tissue volume, the blood the trees deliver there; what then flows on through the tissue is not
counted again, so it sums to the total perfusion over the block. Its percentiles are over the
tissue volume. It is the most set-dependent quantity: the balls of 4000 um around the 22 inflow
terminals of set 10 reach 3 % of the tissue, those of set 100 23 % and those of set 1000 92 %,
whose median of about 0.9 mL/min/mL is close to homogeneous; those of set 10000 reach all of it,
from 0.67 to 1.43 mL/min/mL between the 10th and the 90th percentile. The rest of the tissue of the sparse
sets is perfused by blood that has crossed millimetres to centimetres of tissue from a ball,
which the liver's lobules, each fed by its own portal tract, do not do.

Before the calibration (the trees study of set 10 with the arterial terminal conductance
\(5.45 \times 10^7\) alone, the sets with \(5.45 \times 10^7 \cdot 11 / T_A\), \(\kappa\) 107.4
um^2, 400 um):

| Set | A | P | V (mL/min) | Perfusion (mL/min/mL) | Arterial share | Tissue pressure mean, p5-p95 (mmHg) | Terminals against their tree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 310.1 | 76.6 | -386.7 | 2.06 | 0.80 | 8.98, 6.51-11.47 | one portal (2.5 mL/min drained) |
| 100 | 337.6 | 750.3 | -1087.9 | 5.92 | 0.31 | 7.29, 6.25-8.37 | none |
| 1000 | 343.8 | 2187.1 | -2531.0 | 14.10 | 0.14 | 6.84, 5.82-7.81 | none |

**Limits.**

- The portal split is sensitive: the portal tree carries three quarters of the flow over 4 mmHg,
  so a change of the tissue pressure by 0.5 mmHg changes the portal flow by about 12 %, and the
  portal root's pressure of the vessel set, 10 mmHg, enters as directly.
- The totals are those of the Rectangle_quad block, 100 x 100 x 20 mm with about 184 mL of
  tissue: a block of another size takes them in proportion to its tissue volume, at the same
  root pressures, to keep the perfusion per mL.
- The permeability is an effective one of the coarse model, five orders of magnitude above the
  sinusoids' of the lobule studies (`k_across` 0.0175 um^2 in [Examples](../../examples.md)): at
  this scale the tissue stands for every vessel below the terminals in parallel, and the
  calibration asks only that it not limit the flow.
- The beads mode keeps \(\kappa = 107.4\) um^2: its terminals are held at the pressures of the
  finite element study (A 7.05, P 8.36, V 4.05 mmHg) with no conductance, and with that
  permeability it already carries 0.20 L/min, 26 % arterial, like the finite elements
  ([Examples](../../examples.md)).
- The local perfusion of the sparse sets is not homogeneous (above). The calibration holds the
  totals, not their spread.
- Set 10000 is not fitted but checked (above): its 10 001 terminals per tree make each solve of
  the fit at 100 um cost minutes, and the fit of the three sparser sets already holds for it.

## Roots and boundary conditions

The root of each tree is a Dirichlet point at the root pressure, connected to the tree's first
node by the Poiseuille conductance of the part of its piece up to its pressure point
([Roots](geometry.md#nodes-edges-and-pressure-points)). The vessels between a root outside the
box and the box are nodes without a voxel ([Vessels outside the
box](geometry.md#vessels-outside-the-box)): they take part in the tree solve as any node, with no
well. The A and P roots take the root node
pressures of the vessel set unless the study gives `A_root` or `P_root`; the venous tree states
none, so the study gives `V_root`. Blood enters the domain at the A and P roots and leaves at the
V root (trees mode), or enters at the A and P beads and leaves at the V beads (beads mode). The
faces of the box are closed. A lobules scene has neither trees nor beads: the voxels of its veins
are held at the pressures of its walls, the blood enters at the portal walls and leaves at the
central walls, and the faces from the tissue to a wall reach only to the wall
([Lobules](geometry.md#lobules)).

## The pressure system

The unknowns are the pressures of the free tissue voxels, \(\mathbf{p}_t\), and of all vessel
nodes, \(\mathbf{p}_n\); bead voxels and roots are Dirichlet points and move to the right-hand
side. The equations above are

\[
\begin{pmatrix} A_{tt} & A_{tn} \\ A_{nt} & A_{nn} \end{pmatrix}
\begin{pmatrix} \mathbf{p}_t \\ \mathbf{p}_n \end{pmatrix}
=
\begin{pmatrix} \mathbf{b}_t \\ \mathbf{b}_n \end{pmatrix},
\]

with \(A_{tt}\) the face Laplacian of the tissue plus, on its diagonal, the well conductances of
each voxel and its faces to bead voxels; \(A_{nn}\) the graph Laplacian of the trees plus, on its
diagonal, the root and well conductances of each node; \(A_{tn} = A_{nt}^T\) the couplings
\(-g_{ni}\) of the wells; \(\mathbf{b}_t\) the bead faces' conductances times the bead pressures,
plus the volume source of each voxel where the problem has one ([The bile phase](#the-bile-phase)),
and \(\mathbf{b}_n\) the root conductances times the root pressures. Every conductance couples
two unknowns symmetrically, so the matrix is symmetric; its diagonal is the sum of the
conductances of each row, so it is weakly diagonally dominant with a positive diagonal, and it is
positive definite on every part of the domain that a bead or a root holds. The
[linear solver](solver.md) exploits this structure.

From the solution follow the flows: through every face, \(Q_{ij} = G_{ij}(p_i - p_j)\); along
every edge; from every well into each of its voxels; from every root into its node; and out of
the beads of each tag. The solve is converged when the relative residual is at most 1e-10 and
the imbalance of the flows into and out of the domain, \(|Q_{\text{in}} - Q_{\text{out}}| /
Q_{\text{in}}\), is within its tolerance: 1e-10, or the rounding floor of the pressures where
that is higher ([Linear solver](solver.md#conjugate-gradient)). On the GPU the magnitudes of the
tissue's rows and of the wells' couplings that set the floor are summed on the device; those of
the trees' nodes stay on the host, where the nodes' pressures are, so a check still downloads a
pair of sums alone.

Set 10 measurements (the release build of the command line tool, CPU on 8 threads of an Intel
Core i7-12700, double precision, the trees with the calibrated study; the solve is the
perfusion phase of the run's summary, the median of three runs; the GPU on the page
[Linear solver](solver.md#on-the-gpu)):

| Mode, voxel | Voxels | Nodes | Iterations | Residual | Imbalance | Its tolerance | Solve |
| --- | --- | --- | --- | --- | --- | --- | --- |
| beads, 1000 um | 200,000 | 0 | 12 | 7.0e-11 | 4.3e-12 | 1e-10 | 0.08 s |
| beads, 400 um | 3,125,000 | 0 | 13 | 6.0e-11 | 7.9e-12 | 1e-10 | 1.6 s |
| trees, 1000 um | 200,000 | 1,119 | 8 | 5.9e-14 | 6.5e-10 | 4.1e-9 | 0.05 s |

## The bile phase

A study with the bile phase (`bile`, [Gadoxetate](gadoxetate.md#the-bile-phase)) solves a second
problem of the same form beside the blood's, the bile's, on the same grid with the same tissue
fractions: the faces' conductances of the bile phase's conductivity \(\sigma_b = k / \mu_b\)
(`bile.k`, `bile.viscosity`); the graph of the biliary tree B alone, with the bile's viscosity for
its Poiseuille conductances ([Grid and geometry](geometry.md#the-vessel-trees-as-graphs-of-pieces));
a well at each of B's terminals, of the ball `bile.terminal_ball_um` (the scene's
`mesh.terminal_ball_um` where the study gives none) and the well conductance of the blood's wells
with \(\sigma_b\) ([Trees mode: terminals as wells](#trees-mode-terminals-as-wells)), in series with
B's share of `bile.terminal_conductance_total_um3_per_s_pa` where the study gives it (the total over
B's terminals, by the rule of the blood's trees); and each root of B a Dirichlet point at `B_root`
(`bile.root_pressure_pa`). A graph never mixes the phases: the blood's holds A, P and V, the bile's
B. A vessel set without B (no `graphs/B.arrow`) is refused, naming it.

**The secretion.** The hepatocytes secrete bile fluid at the rate \(s\) per volume of tissue
(`bile.secretion_per_s`). A voxel secretes where its bile can leave and its blood brings the
water: it is tissue, connected through the bile's open faces to a voxel of the ball of a terminal
of B (a link of its well) and through the blood's open faces to a voxel of the ball of a terminal
of A, P or V, both within the secreting voxels. In each problem the connected voxels are found
front by front from the balls' voxels, a bit set the same on any number of threads; the secreting
voxels are those found in both, searched again within them until they stay the same (with the
same tissue in both problems, their faces are open between the same voxels, and the second search
confirms the first). Each secreting voxel is so an unknown of both problems, through a face or a
well. Each secreting voxel \(i\) adds \(Q_i = s\, \theta_i\, V\) to \(\mathbf{b}_t\) of the
bile's problem, and the blood's problem takes \(-Q_i\) in the same voxel, the water the bile
gains. A part of the tissue that misses either kind of ball (tissue cut off by the lumen or by
the box) secretes nothing, rather than leave a block of pure Neumann conditions with a source,
which has no solution, in one of the problems: the bile's problem closes the faces of its voxels,
which so are no unknowns but at the balls of B (elsewhere their bile pressure is NaN), their
blood loses no water, and the run sums their tissue volume per brick. A study where no voxel
secretes is refused, naming B. A source on a voxel that is no unknown of its problem stops the
solve: it would be a source the flows do not carry.

**The balance.** The source is a flow into the domain: the imbalance of each solve counts the
sum of its sources over the voxels that are unknowns (per brick, the same on the CPU and the GPU)
with the roots' and the beads' flows. In the bile's problem the secretion enters and B's root
drains it; in the blood's, A and P bring what V and the secretion take, so arterial and portal
inflow equal venous and biliary outflow, `A + P = V + B`, to the two solves' tolerances:
`|A + P - V - B| / (A + P)` within the sum of the blood's and the bile's imbalance tolerances,
both relative to `A + P`: the blood's as it is, relative to its inflow, and the bile's, relative to
its own inflow, the secretion, times `secretion / (A + P)` (some 3e-4). The bound grows with the
voxels with the blood's rounding floor (4.1e-9 at 1000 um), and is no fixed 1e-9.

**The order.** The two solves are independent given \(s\) and run one after the other, the
blood's first. On the CPU each frees its solver's buffers before the next. On a CUDA device the
blood's transport flows are built from its pressures there before the bile's solve, which frees
the blood's solve's arrays, so the peak of the solves does not grow.

Set 10 in the trees mode at 1000 um (double precision, CPU, one thread), with the default
secretion and a permeability of 1e-3 um^2 (a value of the tests, not calibrated):

| Problem | Iterations | Residual | Imbalance | Its tolerance | Flow |
| --- | --- | --- | --- | --- | --- |
| bile | 9 | 5.3e-14 | 4.1e-11 | 1.0e-10 | 9.01e8 um^3/s out at `B_root` |
| blood with the sink | 8 | 5.9e-14 | 6.4e-10 | 4.1e-9 | 3.02e12 um^3/s in at A and P |

The secretion is 3.0e-4 of the blood's inflow, and `(A + P - V - B) / (A + P)` is -6.4e-10:
the blood's own imbalance. At the bile's defaults (the calibrated permeability, below, and
`B_root` at 400 Pa) the bile's solve takes 8 iterations and its highest pressure is 2001.0 Pa;
the flows are the same.

### The bile's permeability

The bile's permeability \(k\) (`bile.k`) is calibrated so that the highest bile pressure of set
10's tissue is 2 kPa, about the maximal secretory pressure of bile (21.8 cmH2O, 2.1 kPa, in rats,
[Gadoxetate](gadoxetate.md#the-bile-phase)), with the bile's other defaults: the secretion
4.8e-6 per s, the viscosity 0.001 Pa s, no terminal conductance and `B_root` at 400 Pa. The
highest bile pressure is that of the run's summary, the highest of the tissue voxels'. The
example `bile_calibration` of the voxel crate (`cargo build --release -p voxel --example
bile_calibration`) assembles a study's blood and bile problems and the secreting voxels once, then
solves the bile's problem alone for one \(k\) after the other:

```sh
bile_calibration --study testdata/studies/voxels/vessels_10_ged_trees_bile.study.json \
  --voxel-um 100 --target-pa 2000 --device cuda --precision double --k-start 1e-3
```

The drop from the highest pressure to the root is that of the tissue and the wells, whose
conductances are proportional to \(k\), and of B's edges, which do not scale with \(k\), so it is
close to \(c / k + d\): from `--k-start` (the study's `bile.k` by default) a first step takes it
as \(c / k\), then secant steps on \(\ln k\) of \(\ln(p_{\max} - p_{\text{root}}) - \ln(2000 -
p_{\text{root}})\) end it when the highest pressure is within 1 % of the target. Each solve is the
run's, to a relative tolerance of 1e-10. The example refuses a target that no \(k\) reaches, at
or below the root's pressure plus the drop along B's edges of the first solve, and a step that
gives no positive finite \(k\). It prints each solve's split of the drop (`drop`, below).

Set 10 (the repository's `Rectangle_quad_10`), from \(k = 10^{-3}\) um^2 (a highest pressure of
84 kPa), double precision; 1000 um on 4 CPU threads, the others on an RTX 4090:

| Voxel | Voxels | Solves | \(k\) (um^2) | Highest bile pressure (Pa) | Iterations of a solve | Time of a solve |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 um | 100 x 100 x 20 | 4 | 0.060934 | 2000.2 | 8 to 9 | 0.1 s |
| 400 um | 250 x 250 x 50 | 4 | 0.060941 | 2000.2 | 7 to 9 | 0.2 s |
| 200 um | 500 x 500 x 100 | 4 | 0.060937 | 2000.2 | 7 to 8 | 0.8 s |
| 100 um | 1000 x 1000 x 200 | 4 | 0.060932 | 2000.2 | 6 to 8 | 5 s |

The solves of each grid are \(k\) = 1e-3, 0.0520, 0.0599 and the last, with highest pressures of
83,553 to 83,564, 2236.2, 2022.9 and 2000.2 Pa, the last three the same on every grid to 0.1 Pa.
The 100 um calibration takes 48 s and 17.6 GB of host memory. Its value, rounded, is the
default: `bile.k` = 0.0609 um^2 (`contracts::BILE_K_UM2`), which gives 2001.0 Pa at 1000 um and
2001.2 Pa at 400 um.

**Where the drop sits.** The example splits the drop of each solve along the path from the
highest tissue voxel to the terminal of B nearest it: the tissue's part from the voxel to the mean
pressure of the terminal's ball (its links' conductance-weighted mean, what the well sees), the
well's from the ball's mean to the terminal's node, and that of B's edges from the node to the
root. At the calibrated \(k\), the same at 1000, 400, 200 and 100 um to 0.1 Pa:

| Part | Drop (Pa) | Over B's 11 terminals |
| --- | --- | --- |
| tissue, from the highest voxel (a corner of the block, 28 mm from the terminal) to the ball's mean | 33 | the balls' means 1814 to 1967 Pa |
| well, from the ball's mean to the node | 1227 | 1066 to 1387 Pa |
| B's edges, from the node to `B_root` | 340 | the nodes 465 to 776 Pa |

The tissue is close to one pressure: across a distance \(L\) of tissue the secretion builds a
drop of about \(s L^2 / (2 \sigma_b)\), 31 Pa over 28 mm at \(\sigma_b = k / \mu_b = 60.9\)
um^2/(Pa s). The drop sits across the wells: each carries its terminal's share of the secretion,
7.0e7 to 9.1e7 um^3/s, through the well conductance \(G = 4 \pi \sigma_b / (1/r_w - 6/(5R))\)
([Trees mode](#trees-mode-terminals-as-wells)), 6.6e4 um^3/(s Pa) for B's terminal vessels of
\(r_w\) = 83.9 um in balls of \(R\) = 4000 um, nearly all of it the opening's
\(1 / (4 \pi \sigma_b r_w)\). So what the calibration fits in effect is the resistance of the
openings of B's 11 terminals, the drop \(Q_t\, \mu_b / (4 \pi k\, r_w)\) at each. That resistance
is analytic, with no voxel size in it, which is why the highest pressure does not change with the
grid: a calibration at 400 um gives the same \(k\).

**One value for every set.** \(k\) stands for the permeability of the canalicular network, one
value for the tissue, but the number it takes is set by the well model at set 10's terminals. A
set with \(T_B\) terminals of radius \(r_w\) puts the secretion through \(T_B\) openings, each
taking \(1/T_B\) of it, so the drop across them scales as \(1 / (T_B\, r_w)\): a denser B gives
lower bile pressures, by its count of terminals and their radii more than by its paths through
the tissue. The bile pressures of the denser sets at this \(k\) are therefore those of the well
model's openings, not a second calibration; they are measured with the runs of those sets.

**The root's pressure.** `B_root` is 400 Pa, the 3.0 +- 2.5 mmHg measured in the common bile duct
of healthy volunteers ([Gadoxetate](gadoxetate.md#the-bile-phase)). The root's pressure shifts
every bile pressure by the same amount and changes no flow, so it sets the drop the calibration
fits: 1.6 kPa from the highest bile pressure to the root. B's edges take 340 Pa of it, by
Poiseuille's conductances at the bile's viscosity, which do not scale with \(k\), so \(k\) sets
the other 1260 Pa, nearly all across the openings. The edges' drop moves a little with \(k\), as
the flows among the terminals and the highest voxel shift (328 Pa at \(k\) = 0.108), so the
highest pressure stays above about \(p_{\text{root}}\) + 330 to 340 Pa whatever \(k\) is. With
the root at 1000 Pa, as before the measured value was taken, the same target left \(k\) 670 Pa
to set and gave \(k\) = 0.108 um^2; at that root the default \(k\) of 0.0609 would give a
highest pressure of about 2.6 kPa.

## Verification

The tests of the crate pin each part against an exact solution:

- a box held at two pressures on two opposite layers: the pressure linear to 1e-10, the flux
  uniform;
- a single straight vessel along an axis and along a diagonal, held at both ends: the flow
  equals Poiseuille's for the true length to 1e-6 (no staircase);
- an off-axis Y bifurcation at 100 and 40 um voxels: the flow into each branch exact to 1e-9;
- set 10 in the trees mode with the terminals held at their stored pressures: the shares of the
  terminal flows equal the generator's to 1e-12, with the same sign at every terminal;
- a terminal conductance in series with its tree's wells: a quarter of the well's conductance
  gives a fifth in sum, split by the same weights, and leaves the other trees' wells unchanged;
- set 10 in the trees mode with the shipped study at 1000 um: the calibration's targets, a
  perfusion within 10 % of 1 mL/min/mL, an arterial share within 0.22 to 0.28, a mean tissue
  pressure within 5 to 7 mmHg, and every terminal flowing with its tree;
- the same bits on 1 and on 4 threads, in both modes;
- the bile of set 10 at 1000 um: B's root drains the secretion of the secreting tissue to 1e-9,
  the bile pressures above the root double with the secretion to 1e-9 in every voxel and node,
  `A + P - V - B` is within the two solves' imbalance tolerances relative to `A + P`, a part of
  the tissue cut off from every ball of B in the bile's faces, or from every ball of A, P and V in
  the blood's, secretes nothing (its bile pressures NaN but at B's balls, its blood without sink)
  while the rest still balances, as does a voxel of a ball with every face closed (it secretes
  where it is a voxel of balls of both phases), and the secreting voxels are the same bits on 1
  and on 4 threads; on a CUDA device in double the bile's and the blood's solves with the
  secretion match the CPU to 1e-10;
- the calibrated permeability: the bile of set 10 at 400 um with the bile's defaults has a highest
  pressure within 10 % of 2 kPa (2001.2 Pa), and the calibration example on set 10 at 1000 um
  meets its target to 1 % in at most 6 solves, its split of the drop summing to it with the
  tissue's part below a tenth and the well's above half; it refuses a target at or below the
  root, one no \(k\) reaches (below the root and B's edges), arguments that are not finite or
  not positive, and a secant step without a positive finite \(k\);
- the field of the bile phase on set 10 at 1000 um: it leaves through `B_root` alone, its storage
  the bile's share of the tissue, with its balance residual within 1e-12 and its excreted amount
  rising; the agent-free secretion dilutes it, no concentration rising above the initial one or
  falling below 0; a blood field with the sink still balances to 1e-12; a field planned on the
  other phase's problem is refused; the sweep cut into 3 parts along x and 2 along z (at 400 um)
  is the whole's bits; on a CUDA device in double it is the CPU's bits; and a run of the bile
  phase on the CPU, and on a CUDA device to 1e-10 of it, writes `B_root`, the bile's summary and
  the fluid balance within its bound, the B pieces after the blood's in the store, each field's
  lumen NaN in the other phase's pieces, and the excreted amount rising.

## References

- Bosch J, Abraldes JG, Berzigotti A, García-Pagan JC (2009). The clinical use of HVPG
  measurements in chronic liver disease. *Nat. Rev. Gastroenterol. Hepatol.* 6(10):573-582.
  [doi:10.1038/nrgastro.2009.149](https://doi.org/10.1038/nrgastro.2009.149)
- Debbaut C, Vierendeels J, Siggers JH, Repetto R, Monbaliu D, Segers P (2014). A 3D porous
  media liver lobule model: the importance of vascular septa and anisotropic permeability for
  homogeneous perfusion. *Comput. Methods Biomech. Biomed. Eng.* 17(12):1295-1310.
  [doi:10.1080/10255842.2012.744399](https://doi.org/10.1080/10255842.2012.744399)
- Eymard R, Gallouët T, Herbin R (2000). Finite volume methods. In *Handbook of Numerical
  Analysis* VII, 713-1018. Elsevier.
  [doi:10.1016/S1570-8659(00)07005-8](https://doi.org/10.1016/S1570-8659(00)07005-8)
- Koch T, Schneider M, Helmig R, Jenny P (2020). Modeling tissue perfusion in terms of 1d-3d
  embedded mixed-dimension coupled problems with distributed sources. *J. Comput. Phys.*
  410:109370. [doi:10.1016/j.jcp.2020.109370](https://doi.org/10.1016/j.jcp.2020.109370)
- Lautt WW (2007). Regulatory processes interacting to maintain hepatic blood flow constancy:
  vascular compliance, hepatic arterial buffer response, hepatorenal reflex, liver regeneration,
  escape from vasoconstriction. *Hepatol. Res.* 37(11):891-903.
  [doi:10.1111/j.1872-034X.2007.00148.x](https://doi.org/10.1111/j.1872-034X.2007.00148.x)
- Lautt WW (2009). *Hepatic Circulation: Physiology and Pathophysiology.* Morgan & Claypool Life
  Sciences, San Rafael (CA). [NCBI Bookshelf NBK53069](https://www.ncbi.nlm.nih.gov/books/NBK53069/)
- Lee SH, Lough MF, Jensen CL (2001). Hierarchical modeling of flow in naturally fractured
  formations with multiple length scales. *Water Resour. Res.* 37(3):443-455.
  [doi:10.1029/2000WR900340](https://doi.org/10.1029/2000WR900340)
- Moinfar A, Varavei A, Sepehrnoori K, Johns RT (2014). Development of an efficient embedded
  discrete fracture model for 3D compositional reservoir simulation in fractured reservoirs.
  *SPE J.* 19(2):289-303. [doi:10.2118/154246-PA](https://doi.org/10.2118/154246-PA)
- Peaceman DW (1978). Interpretation of well-block pressures in numerical reservoir simulation.
  *Soc. Pet. Eng. J.* 18(3):183-194. [doi:10.2118/6893-PA](https://doi.org/10.2118/6893-PA)
