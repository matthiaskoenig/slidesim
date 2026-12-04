# Perfusion

!!! success "Implemented"

    The perfusion problem of both terminal modes and its solve on the CPU run today
    (`crates/voxel/src/problem.rs`, `perfusion/`). The solve on an NVIDIA GPU is in progress
    ([Linear solver](solver.md#on-the-gpu)).

The perfusion is steady and solved once per run, before the transport: the blood pressure in
every tissue voxel and in every vessel node, and from it the flows through every voxel face,
every edge of the trees and every exchange between the trees and the tissue. These flows are the
velocity field of the [transport](transport.md). The finite element counterpart is on the page
[Perfusion](../perfusion.md).

## The model

**Tissue.** The sinusoidal blood flows through the tissue as through a porous medium, by Darcy's
law: the flux per unit area is \(-\sigma \nabla p\), with the conductivity \(\sigma = k/\mu\) of
the permeability \(k\) (`perfusion.k_across`, um^2) and the viscosity \(\mu\) (Pa s). Only the
tissue share \(\theta\) of a cross-section carries it, and blood is incompressible, so in steady
state

\[
-\nabla \cdot \left( \sigma\, \theta\, \nabla p \right) = q
\]

with \(q\) the blood the trees' terminals put into the tissue (negative where the venous
terminals take it out), and no flow through the faces of the box. The tissue is isotropic: a
permeability by map, a flow direction or `k_along` is refused, where the finite elements accept
them. Whether the measured anisotropy of the sinusoids matters at this scale is left to a
comparison with the exact 3D lobule models.

**Trees.** Along the graph of vessel pieces
([Grid and geometry](geometry.md#nodes-edges-and-pressure-points)) the flow is Poiseuille's, and
at every node the flows balance:

\[
\sum_{m \sim n} G_{nm}\, (p_n - p_m) + \sum_{i \in \text{ball}(n)} g_{n i}\, (p_n - p_i)
+ G_{\text{root}, n}\, (p_n - p_{\text{root}}) = 0,
\]

the first sum over the edges of node \(n\), the second over the well couplings of a terminal
node (trees mode), the last for a root node. The two compartments exchange blood only at the
terminals. Coupling a graph that is not aligned with the grid to the grid cells through extra
connections is also the device of the embedded discrete fracture models of reservoir
simulation, where a fracture exchanges with the matrix cells it crosses through non-neighbour
connections ([Lee et al. 2001](#references); [Moinfar et al. 2014](#references)).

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

The beads mode reproduces the physics of the finite element study `vessels_10_ged`, which is
the exact reference for it. Every terminal of the three trees is a bead of radius
\(R_b = \max(\texttt{bead\_um}, r_t)\), \(r_t\) the radius of the terminal's vessel, as the
finite elements' beads are. Every voxel whose centre lies within \(R_b\) of the terminal point is
a Dirichlet voxel at the pressure of its tree's tag (`A_terminal`, `P_terminal`, `V_terminal` of
`perfusion.boundaries`); a voxel in several beads takes the one whose surface is farthest from
its centre. There are no tree nodes, the lumen is not carved (\(\theta = 1\)) and the porosity is
uniform. A bead that holds no voxel centre is an error: its pressure would hold nothing, so
`bead_um` must be raised or the voxels made smaller. The bead surface is a staircase of voxels,
resolved at the voxel size; the design asks for beads of at least 12 voxels in radius in the
comparison with the finite elements (1200 um at 100 um voxels).

Set 10 measurements: at 400 um (3.1 M voxels, 8,847 of them in beads) the total flow is
3.2604e12 um^3/s against the finite elements' 3.330e12 (-2.1 %). The comparison within the
finite elements' own discretization error, estimated by one refinement of their mesh, is the
work of the last plan.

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
<figcaption>The well of a terminal. Left: the ball of radius R around the terminal point
over the voxel grid; each voxel couples to the node with a weight from its overlap with the ball
times its tissue fraction (shade), so the voxels in the vessel's own lumen weigh less. Right: the
pressure of a source spread uniformly over the ball. Its mean over the ball equals the exterior
point-source solution at r<sub>e</sub> = 5R/6; the node pressure is that solution at the lumen
radius r<sub>w</sub>, and the drop between the two is Q/G.</figcaption>
</figure>

**The well conductance.** Let a terminal put the flow \(Q\) into an unbounded homogeneous medium
of conductivity \(\sigma\), spread uniformly over a ball of radius \(R\): \(-\sigma \nabla^2 p =
Q / (\tfrac43 \pi R^3)\) inside the ball, \(0\) outside, \(p \to 0\) far away. The radially
symmetric solution, continuous with a continuous derivative at \(r = R\), is

\[
p(r) = \begin{cases}
\dfrac{Q\, (3R^2 - r^2)}{8 \pi \sigma R^3}, & r \le R, \\[2ex]
\dfrac{Q}{4 \pi \sigma r}, & r \ge R.
\end{cases}
\]

Its mean over the ball is

\[
\begin{aligned}
\bar p &= \frac{3}{R^3} \int_0^R p(r)\, r^2\, dr
= \frac{3 Q}{8 \pi \sigma R^6} \left( R^5 - \frac{R^5}{5} \right) \\
&= \frac{3 Q}{10 \pi \sigma R}
= \frac{Q}{4 \pi \sigma\, r_e}, \qquad r_e = \frac{5R}{6},
\end{aligned}
\]

the exterior point-source solution at the equivalent radius \(r_e\). The node's pressure is the
pressure where the vessel opens into the tissue, the exterior solution at the lumen radius
\(r_w\) of the terminal's vessel, \(p_n = Q / (4 \pi \sigma r_w)\). The flow per pressure drop
from the node to the ball's mean is the well conductance

\[
G = \frac{Q}{p_n - \bar p} = \frac{4 \pi \sigma}{1/r_w - 1/r_e} = \frac{4 \pi \sigma}{1/r_w - 6/(5R)}.
\]

This is Peaceman's argument in three dimensions: he showed that the pressure of a grid block that
holds a well is not the well's pressure but the radial solution at an equivalent radius (about
0.2 of the block width on a square grid), which gives the well index between the two. Here the
block is replaced by a ball of a size chosen by the model, so the equivalent radius
\(r_e = 5R/6\) is exact and independent of the grid. The problem is linear, so the derivation
holds for the part of the pressure the terminal induces itself; the pressure the other terminals
and the boundaries induce is carried by the voxel pressures. The distributed sources of [Koch et
al. (2020)](#references) build the same kind of coupling for 1D-3D models.

**On the grid.** The ball's mean is approximated by a weighted mean of the pressures of the
voxels the ball meets, and the conductance is split over them:

\[
g_{n i} = G\, w_i, \qquad
w_i = \frac{s_i\, \theta_i}{\sum_{j \in \text{ball}} s_j\, \theta_j},
\]

\[
Q_n = \sum_i g_{n i}\, (p_n - p_i) = G \left( p_n - \sum_i w_i\, p_i \right),
\]

with \(s_i\) the share of the 64 samples of voxel \(i\) within \(R\) of the terminal point (as
for the [volume fractions](geometry.md#volume-fractions)). The tissue fraction weights the voxels
by their blood volume (the porosity is uniform), so the voxels of the terminal's own lumen take
little. The part of a ball beyond the box holds no voxel, so the weights of a ball cut by the box
or by the lumen are renormalized over its tissue voxels and the conductances always sum to
\(G\). The balls of terminals close to each other overlap and their exchanges add.

**Limits.** The ball must be at least twice the lumen radius, \(R \ge 2 r_w\): at
\(R = \tfrac65 r_w\) the conductance is infinite, and below \(2 r_w\) the lumen fills a large
share of the ball. A smaller ball is an error naming the terminal and the radius it needs; the
engine never enlarges a ball silently. The ball must also hold at least a voxel (\(R \ge h\)),
and it must reach some tissue. The terminals of set 10 are thick (vessel radii from 1167 to
1830 um), so its trees study takes \(R = 4000\) um, above \(2 \times 1830\) um.

## Roots and boundary conditions

The root of each tree is a Dirichlet point at the root pressure, connected to the first node in
the box by the Poiseuille conductance of the vessels between them
([Roots](geometry.md#nodes-edges-and-pressure-points)). The A and P roots take the root node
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
the beads of each tag. The solve is converged when both the relative residual and the imbalance
of the flows into and out of the domain, \(|Q_{\text{in}} - Q_{\text{out}}| / Q_{\text{in}}\),
are at most 1e-10.

Set 10 measurements (one workstation, CPU, double precision):

| Mode, voxel | Voxels | Nodes | Iterations | Residual | Imbalance | Solve |
| --- | --- | --- | --- | --- | --- | --- |
| beads, 1000 um | 200,000 | 0 | 12 | 7.0e-11 | 4.3e-12 | 0.27 s |
| beads, 400 um | 3,125,000 | 0 | 13 | 6.0e-11 | 7.9e-12 | 3.1 s |
| trees, 1000 um | 200,000 | 1,090 | 10 | 7.1e-14 | 2.8e-11 | 0.26 s |

## Verification

The tests of the crate pin each part against an exact solution:

- a box held at two pressures on two opposite layers: the pressure linear to 1e-10, the flux
  uniform;
- a single straight vessel along an axis and along a diagonal, held at both ends: the flow
  equals Poiseuille's for the true length to 1e-6 (no staircase);
- an off-axis Y bifurcation at 100 and 40 um voxels: the flow into each branch exact to 1e-9;
- set 10 in the trees mode with the terminals held at their stored pressures: the shares of the
  terminal flows equal the generator's to 1e-12, with the same sign at every terminal;
- the same bits on 1 and on 4 threads, in both modes.

## References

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
