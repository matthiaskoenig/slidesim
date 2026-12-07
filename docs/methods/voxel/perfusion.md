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
opening above is where its blood enters the tissue. In the liver the vessels in between, the
arterioles and the inlet venules below the resolution of the synthetic trees, carry a large part
of the pressure drop: arterial blood enters the tree at about 80 mmHg and reaches the sinusoids
at a few mmHg. A study can give each tree a terminal conductance \(G_{\text{term}}\)
(`perfusion.terminal_conductance_um3_per_s_pa`, per tree `A`, `P` or `V`, in um^3/(s Pa)), the
conductance of these unresolved vessels below each of its terminals. It lies in series with the
well, so the node and the ball's mean are joined by

\[
G_{\text{eff}} = \frac{1}{1/G + 1/G_{\text{term}}},
\]

and the node's pressure is \(p_n = p_w + Q / G_{\text{term}}\). A tree without a terminal
conductance has \(G_{\text{eff}} = G\) and \(p_n = p_w\). The beads mode has no wells and refuses
the input.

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
voxels at most, however small the balls), lists the balls whose box meets it. On set 1000 at
100 um the 3003 balls of 4000 um reach 6.7e8 voxels; a list of their links would hold 6.7e8
entries, the balls keep 1.7e7 rows and 5.9e7 sample counts. The GPU's solve keeps a compact list
where the device holds it with room to spare: per link only its ball and the voxel's samples
inside, 4 bytes, from which the link follows by the same operations ([Linear
solver](solver.md#on-the-gpu)). The list is the solve's own, freed with it, not the one the
transport's plan builds from the pressures: kept for the plan it would add 3.5 GB to the plan's
peak on set 1000 at 100 um for at most the 0.2 s in which the build of the transport's flows makes
its own.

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

The numbers of set 10 (\(\kappa = 107.4\) um^2, \(\mu = 0.0024\) Pa s, so \(\sigma = 44{,}750\)
um^2/(Pa s)) give a sense of the sizes involved:

- a face between two tissue voxels at \(h = 400\) um: \(G_{ij} = \sigma h = 1.79 \times 10^7\)
  um^3/(s Pa), at 1000 um \(4.48 \times 10^7\);
- a vessel piece of radius 1470 um and length 781 um near a terminal: \(\pi r^4 / (8 \mu L) = 9.8
  \times 10^{11}\) um^3/(s Pa), about 22,000 faces at 1000 um, so a flow of
  \(10^{12}\) um^3/s drops the pressure along it by only about 1 Pa;
- the well of a terminal with \(r_w = 1500\) um and \(R = 4000\) um: \(G = 4\pi\sigma / (1/1500 -
  6/20000) = 1.53 \times 10^9\) um^3/(s Pa), 86 times a face at 400 um. Coupled to a single voxel,
  it would pin that voxel's pressure to the node's; spread over the about 4,200 voxels of the ball
  at 400 um, a link is on average about 1/50 of a face, and the terminal's flow enters a territory
  instead of a point.

The trees conduct far better than the tissue, so the pressure drops mostly in the tissue, at the
wells and, where a tree has one, across its terminal conductance: the arterial one of the shipped
study is 18 times below the well's ([below](#calibrating-the-terminal-conductance-on-set-10)), so
the arterial drop lies mostly across it.

### Calibrating the terminal conductance on set 10

Without a terminal conductance, set 10 in the trees mode drains its portal tree: the arterial
tree takes its root pressure of 80 mmHg (10,666 Pa) from the vessel set and conducts so well
that its terminals sit within a few mmHg of it; their wells push the tissue to about 25 mmHg,
above the portal root's 10 mmHg (1,333 Pa), and portal blood leaves the tissue through the
portal tree. The shipped trees study therefore gives the arterial terminals
\(G_{\text{term}} = 5.45 \times 10^7\) um^3/(s Pa). The design flow of the arterial tree,
0.35 L/min over its 11 terminals, is \(5.30 \times 10^{11}\) um^3/s per terminal; carried over
the drop from 80 mmHg to 7.05 mmHg (939.7 Pa, the arterial terminal pressure of the finite
element study), 9,726 Pa, it gives \(5.30 \times 10^{11} / 9726 = 5.45 \times 10^7\), about 18
times below an arterial well's conductance. The portal and venous trees take none: the portal
value derived the same way changes the flows by less than 10 %, and the venous root's 540.4 Pa
is already the sinusoidal level of the venous side.

| Root flow, L/min | A | P | V |
| --- | --- | --- | --- |
| without a terminal conductance | +2.71 | -0.92 | -1.79 |
| with \(G_{\text{term}}\) of A (1000 um) | +0.31 | +0.08 | -0.39 |
| design of the vessel set | +0.35 | +1.0 | -1.35 |

Set 10 measurements (CPU, double precision). With the arterial term the arterial flow comes
close to its design value and every root carries blood in the right direction, but the portal
and venous flows stay well short: the tissue's permeability of 107.4 um^2, that of the finite
element study, is too low to carry the design flows at these pressures. One portal terminal of
11 still drains the tissue, 0.0025 L/min or 3.2 % of the portal inflow, because the arterial
balls near it hold the tissue above its node's pressure. The calibration of the tissue
conductivity against the design flows is open; it belongs to the validation against the finite
elements.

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
faces of the box are closed.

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
\(-g_{ni}\) of the wells; \(\mathbf{b}_t\) the bead faces' conductances times the bead pressures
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
Core i7-12700, double precision, the trees with the arterial terminal conductance; the solve is the
perfusion phase of the run's summary, the median of three runs; the GPU on the page
[Linear solver](solver.md#on-the-gpu)):

| Mode, voxel | Voxels | Nodes | Iterations | Residual | Imbalance | Its tolerance | Solve |
| --- | --- | --- | --- | --- | --- | --- | --- |
| beads, 1000 um | 200,000 | 0 | 12 | 7.0e-11 | 4.3e-12 | 1e-10 | 0.08 s |
| beads, 400 um | 3,125,000 | 0 | 13 | 6.0e-11 | 7.9e-12 | 1e-10 | 1.6 s |
| trees, 1000 um | 200,000 | 1,119 | 8 | 1.1e-13 | 1.8e-9 | 1.9e-9 | 0.04 s |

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
- set 10 in the trees mode with the shipped study: blood enters through the arterial and portal
  roots and leaves through the venous root, and the portal terminals that drain carry at most
  5 % of the portal inflow;
- the same bits on 1 and on 4 threads, in both modes.

## References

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
- Lee SH, Lough MF, Jensen CL (2001). Hierarchical modeling of flow in naturally fractured
  formations with multiple length scales. *Water Resour. Res.* 37(3):443-455.
  [doi:10.1029/2000WR900340](https://doi.org/10.1029/2000WR900340)
- Moinfar A, Varavei A, Sepehrnoori K, Johns RT (2014). Development of an efficient embedded
  discrete fracture model for 3D compositional reservoir simulation in fractured reservoirs.
  *SPE J.* 19(2):289-303. [doi:10.2118/154246-PA](https://doi.org/10.2118/154246-PA)
- Peaceman DW (1978). Interpretation of well-block pressures in numerical reservoir simulation.
  *Soc. Pet. Eng. J.* 18(3):183-194. [doi:10.2118/6893-PA](https://doi.org/10.2118/6893-PA)
