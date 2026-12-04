# Transport

!!! info "Being built"

    The single-rate scheme runs on the CPU (`voxel::transport`, one global step, the largest
    stable step of the fastest cell); the multirate face levels, the GPU kernels and the fields
    over time in `result/3` are still to be built. The page describes the scheme as it is
    designed; details may still change as it is built, and the page will follow.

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
\(|d_c| / S_c = 1.3 \times 10^{-6}\) per second. In the flux form above a constant field would
drift by \(u\, d_c / S_c\). As finite volume codes do with a flux field that is not exactly
continuous (OpenFOAM's `- Sp(div(phi), T)`), the scheme compensates it:

\[
S_c\, \frac{d u_c}{dt} = -\sum_{f \ni c} \pm F_f + u_c\, d_c,
\]

the term evaluated with the same concentrations as the fluxes of each stage. A constant field
then stays constant to rounding, and the amount changes through the boundary and by the
integral of \(\sum_c u_c d_c\), which the transport sums in double as the continuity amount: the
balance \(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow} -
\text{continuity}\) closes to rounding. The continuity amount is at most \(t \max_c |d_c| / S_c\)
of the amount (5e-11 of the inflow over 100 steps on set 10 trees).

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

so that it is stable with the step \(\Delta t / 2^{\ell_c}\). The levels are smoothed (raised in
a fixed sweep order) until neighbouring cells differ by at most one, and each face takes the
level of the finer of its two cells, \(\ell_f = \max(\ell_a, \ell_b)\). The base step
\(\Delta t\) is the largest step that keeps the median tissue cell at level 0, and at most the
time to the next output or split step. The number of levels is capped (`levels_max`, 24 by
default); a cell that would need more stops the run with an error naming the count.

<figure class="vx-figure">
--8<-- "methods/voxel/multirate.svg"
<figcaption>Face levels over one base step Δt. Cells take levels from their own stability limit
(tissue voxels 0, vessel nodes 2 here), smoothed so that neighbours differ by at most one; a
face takes the higher level of its two cells and is updated 2<sup>ℓ</sup> times with the step
Δt/2<sup>ℓ</sup>. Each update moves the face's flux from one cell to the other.</figcaption>
</figure>

One base step runs over the \(2^{\ell_{\max}}\) substeps of the finest level; at substep \(\nu\),
the faces of each level \(\ell\) with \(\nu\) a multiple of \(2^{\ell_{\max} - \ell}\) take one
Heun update with the step \(\Delta t / 2^{\ell}\), the finest level first, in a fixed order:

```text
for nu in 0 .. 2^l_max:
    for l in l_max down to 0:
        if nu % 2^(l_max - l) == 0:
            Heun update of every face of level l with dt / 2^l,
            each face's flux added to one of its cells and taken from the other
```

A tissue voxel at level 0 is thus updated by its slow faces once per base step and by a face to
a fast neighbour several times. Because every update applies a face's flux to both of its
cells, the amount is conserved exactly whatever the levels, the role the flux registers play in
block-structured adaptive mesh refinement ([Berger and Colella 1989](#references)). Positivity
holds because the faces of a cell at level \(\ell\) move at most its CFL share in the step
\(\Delta t / 2^{\ell}\). MUSCL is used where both cells of a face and the upwind neighbour have
the face's level; across a change of level the face is first-order upwind.

!!! question "Open: the Heun stage of a cell with faces of several levels"

    Heun's second stage evaluates the fluxes at the intermediate values \(u^*\) of the cells,
    which are values per cell, while the updates above are per face. For a cell whose faces have
    different levels, which \(u^*\) its faces of each level read (the cell's value after the
    first stage of that level's update, or a stage per cell and level) is to be settled when the
    multirate scheme is built, together with the proof that it keeps the positivity above.

## Precision, balance and determinism

On the CPU the transport runs in double precision; on the GPU the concentrations are `float` by
default, while the inflow and outflow at the boundaries and the amounts are summed in double in
a fixed order. The targets the tests will hold: in double precision the balance
\(\text{amount}(t) - \text{amount}(0) - \text{inflow} + \text{outflow}\) closes to 1e-12 of the
total, in single precision to 1e-6 over the run, with the continuity amount among the terms; no
concentration is ever negative; a constant field stays constant (to 1e-9 over 100 steps on set
10); a front along a single vessel arrives at its volume over its flow; and the same build on
the same device gives the same bits (the GPU accumulates the fluxes of a cell by gathering its
faces, without atomics).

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
