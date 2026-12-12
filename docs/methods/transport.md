# Transport

Every field \(u\) of a study (a concentration in mM) solves an advection-diffusion-reaction
equation on the finest level of the mesh:

\[
\phi\, \partial_t u + \mathbf{w} \cdot \nabla u = \nabla \cdot (\phi\, d\, \nabla u) - \phi\, k\, u + \phi\, f
\]

with the porosity \(\phi\) (the fraction of the volume the field lives in, the blood space), the
Darcy velocity \(\mathbf{w}\) (um/s) if the field has `advection` (else zero), the diffusion
coefficient \(d\) (um^2/s), the decay rate \(k\) (1/s) and the source \(f\) (mM/s). Each
coefficient is a number or a table over a map of the scene, evaluated at the quadrature points of
every mesh level. The velocity is the conservative velocity of the flow
([Perfusion](perfusion.md)), with \(\nabla \cdot \mathbf{w} = 0\) in every element and a
continuous normal component, so the advective form above equals the conservative one.

## Discretization

The default simplex quadrature integrates polynomials through degree 4 with six points per
triangle or fourteen per tetrahedron. To use degree 2 throughout the PDE solves, pass
`-- -pde_quadrature_degree 2` to `voxstrata run`. The smaller rule uses three points per
triangle or four per tetrahedron. Both rules exactly integrate constant-coefficient P1 mass
and diffusion and affine-velocity advection on affine elements. Map-dependent coefficients
and products of variable coefficients can give different results. Compare the field and flow
outputs for your study before using the smaller rule in production.

P1 elements on triangles in 2D and on tetrahedra in 3D, by one code path: the dimension selects
the QFunctions and the size of the data per quadrature point, nothing else. The Galerkin weak
form is

\[
M_\phi\, \dot u + \left(A_{\mathbf{w}} + K_{\phi d} + R_{\phi k}\right) u = \int \phi f\, v + \sum_i \int_{\Gamma_i} q_i\, v
\]

with \(M_c\) the mass matrix weighted with \(c\), \(A_{\mathbf{w}}\) the advection
\(\int (\mathbf{w} \cdot \nabla u)\, v\), \(K_c\) the stiffness matrix of \(c\), \(R_c\) the reaction,
lumped (the diagonal of \(\int c\, v_i\), the row sums of the mass matrix of \(c\)), and \(q_i\) the
inward fluxes of the `flux` conditions. It is not monotone: the Galerkin form, and the SUPG
stabilization of the milestones before, over- and undershoot at steep fronts (SUPG by 12 % of the
jump below a front entering the toy lobule at the cell Peclet number 100), and concentrations must
not become negative (the driven coupling of the cells reads them). Every field is therefore
discretized by algebraic flux correction (Kuzmin), one scheme for all transport, with advection or
without.

**Low-order operator.** On the edges \(ij\) of the mesh (the pairs of nodes of a cell), with the
Galerkin coefficients \(k_{ij}\) of \(A_{\mathbf{w}} + K_{\phi d}\) and \(m_{ij}\) of \(M_\phi\):

\[
M_L\, \dot u + \left(A_{\mathbf{w}} + K_{\phi d} + D + R_{\phi k}\right) u, \qquad d_{ij} = \max(k_{ij}, 0, k_{ji}),
\]

with the lumped mass \(M_L\) (the row sums of \(M_\phi\)) and the artificial diffusion \(D\), the
graph Laplacian of the edges with the coefficients \(d_{ij}\) (discrete upwinding). Its
off-diagonal entries \(k_{ij} - d_{ij}\) are not positive and its row sums are those of the
Galerkin operator (zero for the divergence free velocity, the backflow term and the reaction on
the diagonal), so with the shift of a time step it is an M-matrix: a step of backward Euler keeps
every value within the values around it, non-negative for non-negative data, whatever the step
and however stiff the reaction.

**Antidiffusive fluxes.** The low-order operator less the fluxes
\(f_{ij} = m_{ij} (\dot u_i - \dot u_j) + d_{ij} (u_i - u_j)\) (\(f_{ji} = -f_{ij}\)) is the
Galerkin operator. The scheme takes the limited fluxes \(f^*_{ij}\) instead: the equation of node
\(i\) is that of the low-order operator less \(\sum_j f^*_{ij}\).

**Limiter: monolithic convex limiting** (Kuzmin 2020, "Monolithic convex limiting for continuous
finite element discretizations of hyperbolic conservation laws", CMAME 361). The low-order steady
terms of node \(i\) are \(\sum_j l_{ij} (u_j - u_i)\), \(l_{ij} = d_{ij} - k_{ij} \ge 0\), written per
edge as \(\lambda_{ij} (\bar u_{ij} - u_i)\) with \(\lambda_{ij} = \max(l_{ij} + l_{ji}, 2 d_{ij})\)
and the bar state \(\bar u_{ij} = u_i + l_{ij} / \lambda_{ij}\, (u_j - u_i)\), between \(u_i\) and
\(u_j\) (for pure advection \(\lambda_{ij} = 2 d_{ij}\), the bar states of Kuzmin). A flux keeps
node \(i\) within its bounds \([u^{\min}_i, u^{\max}_i]\) if
\(\bar u_{ij} + f^*_{ij} / \lambda_{ij}\) stays within them:

\[
f^*_{ij} = \begin{cases}
\min\left(f_{ij},\ \lambda_{ij} (u^{\max}_i - \bar u_{ij}),\ \lambda_{ij} (\bar u_{ji} - u^{\min}_j)\right) & f_{ij} > 0, \\
\max\left(f_{ij},\ \lambda_{ij} (u^{\min}_i - \bar u_{ij}),\ \lambda_{ij} (\bar u_{ji} - u^{\max}_j)\right) & \text{else,}
\end{cases}
\]

each room clipped at zero, and no room at a Dirichlet node (its equation is not solved).
\(\lambda_{ij}\) is positive wherever the edge has artificial diffusion, also where diffusion
alone couples its nodes through an obtuse angle (\(l_{ij} = l_{ji} = 0\)); with
\(\lambda_{ij} = l_{ij} + l_{ji}\) the diffusion of such edges stayed upwinded, an error of order
one there (the steady manufactured solution below stopped converging, orders 1.28 and 0.46).

The bounds of a node are the smallest and largest value of it and its neighbours in the solution
at the start of the step, \(u^n\), and in its prediction \(2 u^n - u^{n-1}\) (from the start of the
step before; not after a restart), limited to the range of the values of \(u^n\); they stay fixed
over the step. With fixed bounds, a step of backward Euler makes each new value a convex
combination of its old value and limited bar states within its bounds (plus the source and less
the sink): without sources no value leaves the bounds, so no new extremum beyond the range of
\(u^n\) arises, and with non-negative sources none becomes negative. Each flux enters its two
nodes with opposite signs, so the scheme conserves exactly as the Galerkin form does, and the mass
balance below holds edge by edge. Where no flux is limited the scheme is the Galerkin form (with
the lumped reaction).

Why these bounds: with the bounds of the solution of the step itself (the implicit form of the
paper) a limited flux depends on the values of the neighbours of its nodes' neighbours, whose
derivatives the sparsity pattern of the Jacobian cannot hold; Newton's method converged linearly
(a pulse carried at the Courant number 0.5: 14 to 22 iterations a step), and in the test of the
mass balance with sources it cycled. With bounds fixed over the step the limited fluxes depend on
the values of their own edge only, the Jacobian is exact, and Newton's method with a line search
converges (6 to 11 iterations for the pulse, 7 to 14 in that test at a tolerance of 1e-12). The
bounds of \(u^n\) alone are too tight where the solution changes in time: where it decays or
grows, the new values leave them and the limiter takes the scheme back to the low-order operator
(the temporal order of BDF2 on a decaying mode fell from 2.0 to 1.57); the prediction follows the
change (orders 1.99 and 2.01). The steady state does not depend on the step.

**Zalesak's FCT** with the same bounds and bar states (the sums of the positive and of the negative
fluxes into a node scaled together to the sum of the room of its edges) keeps the bounds too.
Compared on the manufactured solutions below at refinement 2 (`fct_against_convex_limiting`), its
L2 errors are 1.00 (steady diffusion and decay), 1.03 (advection, Peclet number 0.25) and 0.95
(Peclet number 50) times those of convex limiting, all solutions non-negative. FCT is better by
5 % at most, below the 20 % for which the plan would have chosen it; its limiter has no derivative
the Jacobian can take (the sums over the edges of a node scale the fluxes together), so its steps
are a defect correction with the low-order Jacobian and take many more iterations. Convex limiting
stays.

The operators are libCEED QFunctions (`crates/pde/qfunctions/transport.h`: mass, advection and
diffusion), assembled into sparse matrices; the lumped terms, the edges of the low-order operator
(their coefficients summed over the cells of every process on a section with dofs on the edges)
and the limiter are in `crates/pde/src/operators.rs` and `crates/pde/src/afc.rs`. The limiter
runs on the threads of the process: each edge computes its flux into an array of one entry per
edge, and each node gathers the fluxes of its edges (and the sums of Zalesak's limiter and its
bounds from its neighbours) in the fixed order of its edges, in blocks of 1024 edges or nodes.
No two threads write one entry and every sum of a node is in that order, the order of the edges,
so the results are the same, bit for bit, on any number of threads, and those of the loop over
the edges before the threads. The values of the Jacobian of each Newton iteration are computed on
the threads too (each entry by one thread, as the loop over the entries computed it), and so is
the multiply of every assembled matrix PETSc multiplies with (the Jacobian, the levels of the
multigrid, the steady and mass terms of the residual; `Matrix::set_mult` on the `MATSEQAIJ`
matrix or on both blocks of `MATMPIAIJ`): each row is summed by one thread in the order of PETSc's
own kernel, so the products are PETSc's bit for bit (but for an optimized PETSc on a CPU with
AVX-512, whose kernel sums in 8 lanes, see `docs/results/2026-11-parallel.md`). The values of the
Jacobian go into its matrix on the threads as well (`Matrix::set_values_coo_on`): each nonzero is
the sum of its entries in the order of PETSc's COO preallocation, by one thread, so the matrix is
that of `MatSetValuesCOO` bit for bit. The entries of rows of other processes (under 1 % of them on
the 7 lobules) go to their owners through PETSc's star forest of the preallocation, and the coarse
solve stays on one thread. So do the operations of PETSc's vectors, but for those of the
transport's own vectors, of the vectors PETSc's solvers duplicate from them
(`pde::install_vec_ops`, set with `VecSetOperation`) and of those PETSc makes from the threaded
matrices (`pde::install_matrix_vec_ops`, `MATOP_CREATE_VECS`: the residual of the finest level of
the multigrid and the work vectors of its smoother among them): dot, mdot, norm, axpy, aypx, waxpy,
maxpy, pointwise mult, scale, set and copy run on the threads where a vector has more than 16 blocks
of 1024 entries on the process. The element-wise ones compute each entry as PETSc does, bit for bit;
the reductions sum each block of 1024 entries (`REDUCTION_BLOCK`) in 8 lanes and add the sums of the
blocks in their order, so that they depend on that constant and never on the threads; on several
processes `MPI_Allreduce` adds the sums of the processes, as PETSc's. These sums are more accurate
than PETSc's serial ones (within 4.4e-16 of the exact sums of 100,000 terms, against 8e-14), and
they changed the numbers once (see `docs/results/2026-11-parallel.md`).

**Boundary conditions.** A `dirichlet` value is an essential condition on its tag (where tags
meet, the tag listed last holds); a `flux` is an inward diffusive flux; every other boundary has
zero diffusive flux. With advection, a tag through which the flow enters needs a Dirichlet
condition, and where the flow leaves without a condition the outflow is free. On a boundary facet
(an edge in 2D, a triangle in 3D) without a Dirichlet condition where
\(\mathbf{w} \cdot \mathbf{n} < 0\), the term \(\int (\mathbf{w} \cdot \mathbf{n})^-\, u\, v\),
lumped, keeps advective flux from entering. The normal component of the conservative velocity is
constant on a facet, the flux \(F\) through it over its measure, so the term needs no quadrature
on the facet: \(\max(0, -F) / d\) on the diagonal at each of its \(d\) vertices (\(d\) the
dimension).

## Time stepping and solvers

- **BDF2** of PETSc `TS`, with fixed steps `time.dt` or adaptive steps (`time.adaptive`). With
  cells, each field steps to the end of a split step, whose last step is shortened to end there.
  BDF2, of the second order, is not positivity preserving (no linear method of order above one is,
  Bolley and Crouzeix 1978): where values fall fast it can undershoot (a pulse at the cell Peclet
  number 100: by 0.7 % of its height), and at the top of a rising front it overshoots (by 2.3 % of
  the jump on the toy lobule, 9.6 % on the small 3D lobule; backward Euler: 1 + 3.9e-10), whatever
  the spatial scheme; the design guarantees non-negativity, not a maximum principle in time.
  Backward Euler (`-ts_bdf_order 1`) keeps the bounds of the limiter.
- **Positivity, strict.** Each step is checked when it ends. A value below \(-\varepsilon\), with
  \(\varepsilon\) the relative tolerance of the solves (`solver.linear_rtol`, or `-snes_rtol`)
  times the largest absolute value of the field (its Dirichlet values included), is a real
  undershoot: the step is taken again from the same start with backward Euler, which with the
  low-order operator, the limiter and the lumped sinks keeps every value non-negative for any step
  size; BDF2 goes on after it with the history of the two solutions. A value below
  \(-\varepsilon\) after backward Euler too, or under a time integration of the options which
  cannot fall back (`-ts_type cn`), ends the run with an error naming the field, the time and the
  value. Values in \([-\varepsilon, 0)\) are the residual of the solves near zero: they are set
  to zero, and the amount this adds, \(\int \phi\) of the change, is booked in the mass balance as
  `positivity`. So no value is ever below zero. Both are threshold decisions on the global
  minimum, the same on every process; runs on different numbers of processes, whose solutions
  differ within the tolerance of the solves, can decide differently only for a minimum within
  that tolerance of \(-\varepsilon\) (or of zero for the clamp). The steps taken again are counted
  (`Problem::fallbacks`): in the backflow layer of an outflow without condition (BDF2 undershot by
  1.9 % there) and under stiff sinks (`kappa dt` 1500: every second step).
- **Element terms** (the driven coupling of the cells, `Problem::set_element_terms`): per coarse
  element \(e_i\) a sink \(-\kappa_i u\) (1/s), implicit and lumped as the reaction (the diagonal
  \(\sum_i \kappa_i w_{ij}\), \(w_{ij} = \int_{e_i} \phi v_j\)), and a release \(f_i\) (an amount
  rate), explicit, distributed over the nodes of the element in proportion to \(w_{ij}\). The sink
  is part of the operator of every multigrid level (every level resolves the coarse elements).
  The multigrid is kept while the diagonal terms of the Jacobian, \(s\, m_j + \kappa_j\) (shift
  \(s\), lumped mass \(m_j\), lumped sink), stay within a factor of 2 of those it was built with:
  the rule of the shift, which without a sink it is. A sink which changed (the coupling sets one
  per split step and pass) gets a multigrid of its own only once the diagonal moved by more than
  a factor of 1.25: a rebuild costs the assembly of every level and the setup of the smoothers and
  the coarse solver, and a preconditioner of a sink 10 % apart costs no Krylov iterations (133
  against 134 rebuilt on the unit square at `kappa dt` 5). `summary.json` counts the builds by
  these reasons (`preconditioner_builds`). What the terms carry per element, the
  integral of \(f_i - \kappa_i \int_{e_i} \phi u\) by the weights of the BDF steps over every node
  of the element, is what the coupling compares with the cells' exchange; at Dirichlet nodes the
  field neither loses nor gains it (the boundary holds them), and their share counts as
  `resupply` of their tag. The time mean of the field over each element and a split step
  (`Problem::time_means`), by the same weights of the BDF steps (the integral of the solution of
  the balance), is the blood the coupling drives the cells with. The integrals of the solution
  and of the terms start from zero at every start of the amounts carried
  (`Problem::start_carried`, the start of a split step of the coupling): the integral is affine
  in them, so every difference stays, and what an element carries over a step is no difference
  of integrals since t = 0, which lost up to 0.2 % of it where the digits of the step drowned in
  those of the hours before.
- **Checkpoints** (`Problem::checkpoint`, `Problem::restore`): the solution, its time and step,
  the integrals of the balance and of the element terms, the source and the terms, and the state of
  the multigrid (assembled and set up again if it was rebuilt since). A restore starts the time
  integration afresh from the solution (PETSc's `TSBDF` does not give out its history), so the
  repeat of a step from a checkpoint where it started afresh (as after the exchange with the
  cells) is bit for bit the step before.
- **Nonlinear solves**: the limiter makes the equations of a step nonlinear (piecewise linear in
  the solution). Newton's method (`SNESNEWTONLS`, PETSc's backtracking line search) with the exact
  derivative of the limited fluxes, which with the bounds fixed over the step depend on the values
  of their own edge only: the Galerkin Jacobian where no flux is limited, the derivative of the
  room (\(-\lambda_{ij}\) times that of the bar state) where one is. Its iterations converge once
  the limiter settles: on the toy lobule (21 steps at the Courant number about 6) 4 to 6 a step;
  for a pulse carried at the Courant number 0.5, 6 to 11; at a front entering the toy lobule at
  the Courant number 0.5, 4 to 8. The step is solved when the norm of its residual fell by
  `solver.linear_rtol` against that of the initial guess, or a Newton step is that small against
  the solution. Where a flux equals its bound (the raw flux equals a room, or both are zero) the
  derivative is that of the bound: at a state constant around an edge whose nodes have the bounds
  of that state, a field of zero ahead of a front or a plateau behind it, the raw flux and the
  rooms are zero, and so is the limited flux for every state near it. With the derivative of the
  raw flux there, the first Newton iteration of a step from such a state solved the Galerkin
  form in all of it, which the low-order multigrid cannot precondition where advection
  dominates: a front entering a channel of zero at the Courant number 5 (refinement 2) stopped at
  its first step with `KSP DIVERGED_ITS`, GMRES stagnating at 3.0 from 6.3 for 10,000
  iterations.
- **Courant number of the upwinding.** Where advection dominates and a step crosses more than
  about one cell, the equations of a step can lose the monotonicity of the low-order operator.
  On an edge \(ij\) with \(i\) upstream, \(l_{ji} = \lambda_{ij}\) and the bar state of \(j\)
  is \(u_i\); a flux limited by the room of \(j\), \(\lambda_{ij} (u_i - u^{\min}_j)\) with the
  bound fixed, grows with \(u_i\) as fast as the upwind outflow of \(i\). Where the fluxes of a
  node sit at such rooms, its equation keeps only its mass term, \(m_i / \Delta t\) against
  coefficients of the size of \(\lambda_{ij}\): the derivative is nearly singular at Courant
  numbers well above 1, the pieces of the piecewise linear residual have solutions outside their
  regions, and Newton's method stalls at their kinks (`SNES DIVERGED_LINE_SEARCH` or
  `DIVERGED_MAX_IT`, the residual stuck at 2e-4 to 0.4 of its start, also with exact linear
  solves) or the linear solve stagnates (`KSP DIVERGED_ITS`; the multigrid itself is not the
  cause: on the low-order operator, a defect correction, the solves of the same steps took at
  most 2 iterations). BDF2 makes this worse: at the Courant number 20 it overshoots the top of a
  front by 15 %, beyond the bounds of the step. With bounds fixed over the step this is the
  scheme itself (bounds of the whole range of the solution did not help), not the solver; and
  whether Newton's method finds its way through depends on its path, so on the number of
  processes (at the Courant number 5 a step stalled on 1 and 2 processes and converged on 3).
  A step whose nonlinear solve does not converge is therefore taken again (below), by default.
  With the option `-afc_courant_limit c` (`-afc_courant_limit 2` in `solver.petsc_options`,
  which adds the field's prefix itself, or `-substrate_afc_courant_limit 2` on the command line
  after `--`) the length of the steps is chosen
  before they are solved instead, the same on every process count, from the Courant number of the
  upwinding, the step times
  \(\max_i \sum_j \min(d_{ij}, |k_{ij} - k_{ji}| / 2) / m_i\) (`Problem::upwind_rate`): the
  artificial diffusion of the advective part of each edge, zero where diffusion outweighs
  advection; for an advection-dominated field it is 1.5 to 1.9 times the Courant number
  \(|w| \Delta t / (\phi h)\). A fixed step of `time.dt` whose Courant number of the upwinding
  is above `c` is taken in as many equal steps of the time integration as bring it to `c` or
  below (`Problem::steps_per_step`); adaptive steps are kept at most at `c`. With `c` 2 no step
  of the fronts was taken again: a front entering a field of zero on the unit square and on a
  channel of 1000 x 40 um (refinements 0 to 2, cell Peclet numbers 1e2, 1e4 and 1e5, 24 steps
  each, one process) converged at every step with BDF2 up to the Courant number of the upwinding
  2.8 and failed from 3.0 (backward Euler: up to 7.4, failed from 9.2), and the results of 1, 2
  and 3 processes agree within the tolerance of the solves (1e-14 at the Courant numbers 5 and
  20). It is not the default: the rate measures where the limiter could act, not where it acts,
  and overestimates the need where the solution is smooth. On the generated lobule
  (`testdata/studies/lobules/linear.study.json`, steps of 15 s, Courant number of the upwinding
  about 480) every step converges as it is, while `c` 2 took each in 240 steps: 60 s of the
  study took 70 s instead of 6 to 10 s, and the CLI tests of the lobules exceeded their limit of
  300 s. On the fronts it costs 1.9 to 6.4 times the Newton iterations and 0.5 to 5 times
  (mostly 1 to 2 times) the Krylov iterations of the steps taken again (16 steps of refinements 0
  to 2 at the Courant numbers 5, 20 and 50), and on the channel through the CLI about twice the
  wall time at steps of 5 s. A caller which sets a source per step of `time.dt` holds it over the
  shorter steps. Measured and not taken: backward Euler beyond 2, in steps of at most 5 (0.6 to
  1.7 times the Newton and 0.15 to 1.4 times the Krylov iterations of the steps taken again),
  first order in time for smooth solutions too.

  Of the 27 runs on the channel through the CLI (refinements 0 to 2, \(d\) 10, 1 and 0.005
  um^2/s, steps of 0.25, 1.25 and 5 s, Courant numbers up to 20), 13 failed before; all converge
  now, by default and with `-afc_courant_limit 2`.
- **Steps taken again.** A step whose nonlinear solve does not converge is taken again from its
  start: with backward Euler unless it was a step of backward Euler, and
  where that does not converge either, in 2, 4, ... up to 256 steps of backward Euler (each
  checked for positivity and booked in the balance as any step); then the steps go on as before
  (afresh after shorter steps, a ratio of steps above \(1 + \sqrt 2\) would make BDF2
  unstable). A Newton iteration ends as stagnating (`SNES DIVERGED_LOCAL_MIN`) once its residual
  fell by less than 10 % over 10 iterations, rather than at the 50 iterations of PETSc's limit
  (on the fronts at the Courant numbers 5 to 50: 0 to 34 % fewer Newton iterations at the same
  steps taken again), and a small Newton step (`CONVERGED_SNORM_RELATIVE`) is convergence only if
  the line search took the full step: a step the line search cut short at a residual which had
  not fallen was taken as converged before (after 1 iteration at 0.43 of the initial residual,
  at the Courant number 20). The linear solves fail after 1000 iterations (`-ksp_max_it 1000`,
  PETSc's default is 10,000).
- **Errors.** A step which does not converge also in the shortest steps ends the run with an
  error naming the field, the time of the last step which succeeded and the converged reason of
  the innermost solver which diverged, with what the attempts to take it again ended with:
  `time integration of field 'c' failed at t = 0.25 s: SNES DIVERGED_FUNCTION_NANORINF; with
  backward Euler in 256 steps: SNES DIVERGED_FUNCTION_NANORINF` (under a time integration of the
  options other than BDF: "with the time integration of the options in 256 steps"). A solver
  which does not converge is not an error inside PETSc by default (`-ts_error_if_step_fails false`):
  such an error leaves the solvers in a state from which they cannot step again (where the step
  taken again with backward Euler for a value below zero failed so, setting the order of BDF back
  reported `PETSc error 73: the TS failed in an earlier solve` instead of the cause). With
  `-ksp_error_if_not_converged`, `-snes_error_if_not_converged` or `-ts_error_if_step_fails` in
  the options the first failure is the error, with the converged reason or PETSc's message.
- **Linear solves**: GMRES (the Jacobian is not symmetric where a flux is limited, also without
  advection), each to the tolerance of Eisenstat and Walker, which follows the reduction of the
  nonlinear residual: on the toy lobule 97 Newton iterations of 210 Krylov iterations in all
  (SUPG, linear: 21 solves of 155 iterations). The default of `solver.linear_rtol`, 1e-10,
  keeps results of different process counts within about the tolerance (on the generated lobule
  the fields of 1 and 2 processes differ by 5e-11; 1e-10 everywhere, the cells included, takes the
  solves to 1e-12, see [Running a study](../usage.md)). With fixed steps the time integration has
  no error estimate to derive the tolerance from, so the study sets it: the SPT examples solve to
  1e-6. A step whose solver does not converge is taken again (see above): it is accepted only
  where its residual fell by the tolerance, or its last full Newton step was that small against
  the solution. Values near zero
  (ahead of a front) take on errors of the size of the tolerance (-3e-11 at 1e-10 on the toy
  lobule), which the steps set to zero (see Positivity above).
- **Geometric multigrid** (`PCMG`, V-cycles) over the refinement levels of the mesh. The coarser
  levels discretize the same equation again (coefficients and velocity at their own quadrature
  points), not the Galerkin product. Smoothers: 2 iterations of Chebyshev preconditioned by
  Jacobi, on \([0.1, 1.1]\, \lambda_{max}\) for symmetric operators and \([0.5, 1.2]\,
  \lambda_{max}\) with advection, whose Jacobi preconditioned spectrum is complex. Coarse level:
  on one process a direct solve (LU); on several, one application of algebraic multigrid
  (`PCGAMG`), coarsened until a level has at most 5000 equations, which it solves directly
  (PETSc's default stops at 50: on the 281 mg/kg slide on 8 processes the larger direct solve
  cut the GMRES iterations per solve from 19.6 to 15.1 and the transport phase by 20 %,
  [performance](../results/2026-11-m4-performance.md)). Every level, the finest included, works
  on the operator assembled from libCEED, several times cheaper to apply than the matrix-free
  one for P1 triangles ([performance](../results/2026-11-m3-performance.md)). The smoother of
  the finest level applies the Jacobian of the Newton iterations, with the derivative of the
  limiter (the operator of GMRES, which `PCMG` gives it; on the low-order matrix alone a front
  at high Peclet numbers went below zero). Its interval is the Gershgorin bound \(g\) of that
  Jacobian, preconditioned by the diagonal of the low-order matrix, at every Newton iteration
  (\([0.1, 1.1]\, g\) or \([0.5, 1.2]\, g\)): one pass over the matrix, where Chebyshev's
  estimate of \(\lambda_{max}\), renewed with every new Jacobian, took a fifth of the transport
  ([parallel](../results/2026-11-parallel.md)). The coarser smoothers keep their estimates,
  renewed when the multigrid is built.
- **Reuse**: the operators and the multigrid are built once per field; the multigrid is built
  again only when the shift of the step (or the sink of the element terms) moves the diagonal of
  the Jacobian by more than a factor of 2. The Jacobian is assembled at each Newton iteration
  from the Galerkin entries kept from the first assembly and the derivatives of the limited
  fluxes on the edges, one pass over the entries. It takes the linearization of the limiter from
  the residual before it, at the same state (the Newton iterations evaluate the residual at each
  iterate first), and so does the integral of the stage which ends the iterations: the limited
  fluxes are computed once per iterate.

The solvers of a field take the PETSc options prefix `<field id>_`, and accept overrides such as
`-<field id>_mg_coarse_pc_type`. The global PETSc option `-mat_type` selects the backend for
COO-assembled matrices. For example, `-mat_type aijcusparse` selects cuSPARSE with a CUDA-enabled
PETSc build. See [Running a study](../usage.md#petsc-options).

## Mass balance

`summary.json` has, per field and output interval, the balance of the amount of substance
\(\int \phi\, u\) from the discrete equations, each term its mean rate over the interval:

\[
\begin{aligned}
\text{storage rate} = {} & \text{source} + \text{exchange} + \text{positivity} - \text{advection defect} \\
& + \sum_{\text{tags}} \left(\text{advective} + \text{diffusive} + \text{resupply}\right)
\end{aligned}
\]

The diffusive inflow at a Dirichlet tag is the consistent flux, the residual of the discrete
equations there (the low-order operator and the limited fluxes of its edges); the advective part
is the flux through each boundary facet (an edge in 2D, a triangle in 3D) times the mean of the
concentration at its \(d\) vertices (exact for the constant normal velocity and the linear
concentration on the facet), so neither boundary term needs a quadrature on the facets. The
amounts are in mM um^2 in 2D and mM um^3 in 3D. Summed over
all nodes, the artificial diffusion and the limited fluxes cancel edge by edge, and the lumped
terms have the sums of the consistent ones, so the balance has the terms of the Galerkin form.
The terms are integrated by the weights of the BDF steps (the limited fluxes, which depend on the
solution nonlinearly, as computed at each stage), the changes between steps (the exchange with
the cells) and the element terms (as `exchange`, their share at Dirichlet nodes as `resupply`)
included, and add up to the change of the amount exactly, up to the residuals of the solves. The
values set to zero after a step change the history of the next BDF2 steps; their `positivity` is
integrated by the same recurrence with no term at the stages, so that it is what they add to the
amount through the steps. The `advection_defect` measures the
non-conservation of the velocity: up to 21 % of the portal inflow with the primal P1 Darcy
velocity of milestone 2 ([results](../results/2026-11-m2-real-slide.md#advection_defect)), zero to
rounding with the conservative velocity of milestone 3.

## Verification

- Manufactured solutions on the unit square and on tagged meshes, at 4 refinement levels: the
  convergence rates of P1, from a cell Peclet number below 1 to an advection-dominated case
  (Peclet about 100), and a front test without oscillations. Under algebraic flux correction
  (`crates/pde/tests/positivity.rs`, `afc_converges`), the L2 errors on refinements 1, 2 and 3 of
  the unit square:

  | case | error r1 | error r2 | error r3 | order 1-2 | order 2-3 |
  |---|---|---|---|---|---|
  | diffusion and decay, steady | 1.627e-2 | 4.134e-3 | 1.038e-3 | 1.98 | 1.99 |
  | advection, Peclet 0.5 on refinement 1 | 9.162e-3 | 2.319e-3 | 5.953e-4 | 1.98 | 1.96 |
  | advection, Peclet 100 on refinement 1 | 5.063e-3 | 7.433e-4 | 1.266e-4 | 2.77 | 2.55 |

  The orders are those of P1 (SUPG: 2.01 and 2.00, 1.98 and 2.00, 2.23 and 2.14). The errors are
  larger, by 3.1 times for the steady solution, 1.6 for the advected ones: the lumped reaction
  (the decay rate 0.5 1/s dominates the diffusion of these solutions; without decay the errors of
  the steady solution are those of SUPG, 2.57e-3 on refinement 2), and the low-order operator
  where the limiter cuts the fluxes at the extrema.
- Positivity (`positivity.rs`): a front entering the toy lobule at the cell Peclet number 100
  stays non-negative at every step (up to the tolerance of the solves), and a pulse carried at
  the cell Peclet number 100 with backward Euler stays within its initial bounds.
- Advection dominated (`high_peclet.rs`): a front entering a field of zero on refinements 0, 1
  and 2 of the unit square at the cell Peclet numbers 1e4 and 1e5 and the Courant numbers 5 and
  20, with `-afc_courant_limit 2`, converges at every step without a step taken again (each step
  of `time.dt` in 5 to 19 steps of BDF2), stays non-negative, and the balance of every step
  closes to 1e-9, and gives the same results on 1, 2 and 3 processes within 1e-10 (measured
  2e-14); by default, 5 of 8 steps at the Courant number 20 are taken again (1 in shorter steps)
  and a checkpoint after the shorter steps is exact; and a failed solve names the field, the time
  and the reason.
- Conservation: the mass balance closes to 1e-8 relative or better (3e-13 on the real slide of
  milestone 2).
- Parallel: the same results on 1, 2 and 3 processes within 1e-10 relative, with fixed steps
  (and, on the generated lobule with cells, the linear solves and the cells to 1e-12), at an
  upwinding Courant number of the steps up to about 1, or with `-afc_courant_limit` (which keeps
  it there); at a larger Courant number without it, the shorter steps a failed solve is retaken
  in may differ between the partitions, and the results agree within about 2e-4 relative.
- On tetrahedra, each a twin of a 2D test by the same helper: the order 1.92 in L2 at a cell Peclet
  number below 1 (the unit cube at h 1/8 and 1/16); the mass balance closed to 1.4e-14 and no
  advective flux through the walls without flow; the advection defect of the conservative velocity
  1.4e-10 mM um^3/s against the portal flow of 1.5e5 um^3/s at 1 mM (about 1e-15 of it) on the small
  3D lobule; a steep front non-negative at every step; backward Euler within [0, 1 + 1e-10]; the
  balance over an interval of BDF2 steps with the limiter closed to 4.9e-12; a sliver tetrahedron
  non-negative; failed steps taken again as in 2D; and the same results on 2 and 3 processes ([3D
  solvers](../results/2026-12-lobule-3d-solvers.md)). On the prism, a 3D lobule with straight
  vessels, the outlet of a tracer and its total mass agree with the 2D lobule within 0.24 and 0.07
  of their bounds (1 % of the largest 2D value) after the first output.
