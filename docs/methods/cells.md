# Cell models

A study with `cells` puts an SBML model into every element of the coarse mesh (the mesh before
its refinements) whose area tag is in `cells.areas`: one ODE system per element, a "cell". The
linked species of the model exchange with the fields of the blood, and the fields step on the
finest level, coupled to the cells by the driven coupling: the cells follow the blood of the
fields, and the transport carries what they exchange. The model is data: voxstrata knows its
species, parameters and compartments only by the ids the study maps.

## Parameters and volumes per cell

- Every parameter of `cells.parameters` is the mean of its coefficient (a number or a table over
  a map) over the element's tissue: the quadrature points of its finest children in the areas of
  the cells. With `replace`, the parameter takes the replacement value where the element mean of
  the replacement map is above its threshold. A map without a value in a cell's tissue is an
  error naming the element.
- The compartment `volumes.blood` of the model is the porosity of the element, `volumes.cells`
  one minus the porosity; the model keeps its own volume units, only their ratio matters.
- The element is a triangle in 2D and a tetrahedron in 3D: its volume is an area in um^2 or a
  volume in um^3, and the amounts the cells exchange with the fields are in mM*um^2 or mM*um^3.
  An error at an element names its id and its centroid, with two or three coordinates (um).
- Time: the model's time unit is `cells.time_unit_s` seconds.

## Two paths behind one interface

A cell solver sets up the cells of a process from their parameters, advances all of them from
\(t_0\) to \(t_1\) along given paths of the blood (driven cells, below), and reports their states,
the amounts they exchanged, their steps and rejected steps. The study chooses the path with
`cells.solver`.

### Engine path

One instance of sbmlsim-core's engine per cell (its `Stepper`): CVODE, or IDA for a model with
algebraic rules, with KLU, the events and discontinuities of an interval handled as sbmlsim-core's
`simulate` handles them. The model is translated by sbmlsim-core's C target into point functions
(initial values, rates, the analytic sparse Jacobian, roots, triggers, event assignments),
compiled with the system C compiler at the start of the run, cached by the hash of the source and
the flags, and loaded: native model code, no WebAssembly in a run. The solver memory of a cell
stays between calls and is reinitialized from the state it is given. This path takes every model
sbmlsim-core takes and is the reference of the batched path, but for one limitation of the
driven coupling: a model with events or algebraic rules is refused (below).

### Batched path

The cells of a process as one libCEED operator: one point per cell, the states, the parameters
and the step control of every cell in libCEED vectors, read and written through strided element
restrictions without a basis. Its QFunction comes from sbmlsim-core's QFunction target: the
model's point functions and the Rosenbrock integrator RODAS4 (an embedded error estimate,
L-stable, a dense LU of the small iteration matrix per point, the analytic Jacobian), which makes
step attempts per point until the point reaches the end of the advance or fails, at most
\(10^6\) per application. An advance applies the operator once: each cell steps to the end on
its own, so a process reads and writes its cells once per advance and a finished cell waits for
no other.

The threads of the process share the advance: its cells go in fixed blocks of 256, and a thread
which is done with a block takes the next, on an operator of its own (its own libCEED context,
made at its first block and kept for the run), so the stiff cells even out over the threads.

Each cell takes its own steps with the tolerances of the study (`rtol` 1e-6, `atol` 1e-9 by
default) and keeps its step size from one advance to the next. So a cell depends on no other
cell, on the number of processes or threads, on the libCEED backend or on its blocking, and
the results are the same, bit for bit, on any number of threads. The QFunction calls
nothing but the C math functions, which is what libCEED's JIT needs to compile it for CUDA and
HIP later. Models with events, delays or algebraic rules are refused with an error naming the
feature. A cell fails, and the run stops naming it on every process,
when rejected steps (an error estimate above the tolerances, values which are not finite, a
singular iteration matrix) make its next step smaller than 1e-10 time units of the model or too
small to advance the time, or after \(10^6\) step attempts in one advance.

### Kernel path

The browser build runs the batched path without native code: on the batched kernel of
sbmlsim-core (`kernel/2`), the model with the same RODAS4 integrator and step control in one
WebAssembly module, which the host compiles from the SBML of the study (`compileKernel` of
sbmlsim-core's compiler) and links to voxstrata with voxstrata's memory. One call advances every
cell of the process (one process in the browser), with the same `H_MIN`, step attempts and
failures as the QFunction, so a cell takes the steps it takes on the batched path; its math is
that of sbmlsim-core's mathlib, which agrees with the C library within the last bits (the run of
an hour of the SPT lobule agrees with the native one within about 1e-14 relatively). The outputs
of `cells.outputs` which are targets of assignment rules are evaluated by the kernel at the time
and the states of the cells whenever they are read (`sbmlsim_kernel_assign`, as `model_assign`
evaluates them natively); a kernel of another contract than `kernel/2` (sbmlsim-core before
0.44.0) is refused. One difference: the kernel
initializes the cells (a parameter of the cell fixed, every other one its SBML value and initial
assignment), so a parameter of `cells.parameters` which is a state of the model (the initial
amount of a species) is written into the state after the initialization and the initial
assignments which read that state are not evaluated again. `"solver": "engine"` is refused
there.

### Driven cells

Every path runs the cell model with its linked species driven (sbmlsim-core's driven species): each
linked species `X` leaves the states and follows the path `X__value + X__slope (t - driven__t_ref)`
of three parameters, the concentration of the blood which the caller prescribes over an advance
(`CellSolver::advance_driven`, the value at the start and the slope per s), and the accumulator
state `X__exchange` integrates the amount the cell gave to its blood (negative for what it took up).
The accumulators are set to 0 at the start of every advance, so after it they hold the amounts
exchanged over it, which the transport takes up as sinks and sources. The model is compiled with the
linked species driven on every path (`sbmlsim_c::generate_with`, `generate_qfunction_with`,
`compileKernel(sbml, { driven })`), the paths written into the parameters of each cell before every
advance (`Stepper::set_parameters` on the engine path, the parameters of each point on the batched
and kernel paths). The cells can be kept and taken back (`CellSolver::checkpoint`, `restore`: their
states, the paths in their parameters, the step each cell of a batched path continues with, the step
counts), so that a repeated advance is the first one bit for bit. The engine path refuses a model
with events or algebraic rules, whose steppers keep what those change (the triggers, the parameters
events assign), which a restore cannot take back; discontinuities alone leave nothing behind. Since
the batched and kernel paths refuse events, delays and algebraic rules anyway, **a model with events
or algebraic rules cannot run in a coupled study at all** at present; the follow-up is a snapshot
and restore of sbmlsim-core's `Stepper`, after which the engine path takes them again. The driven
coupling has not been run over 24 h on a slide: its runs in this repository are of the generated
lobules (up to 4 h) and the slide field `281mg_m1` (10 min). The batched path at 1e-8 and 1e-11
agrees with the engine at 1e-12 and 1e-14 within `4e-6 |y| + 4e-9` on the SPT model along random
paths (at most 0.26 of that bound, the accumulator of the substrate); the kernel path in wasm agrees
with the batched path natively at the tolerances of the study within about 1e-7 of that bound, with
the same steps; and the amounts of a cell change by exactly minus what it exchanged (to about 2e-15
of the amounts).

## Driven coupling

The blood exists once, in its field: the
linked species are driven species of the cells (above), which follow a path of the field over a
split step and whose accumulators say what the cells exchanged; the transport carries that
exchange during the step, and what it did not carry is corrected exactly at its end. Per split
step `[t0, t1]` of length `h` (equal steps of at most `cells.split_step`, ending on the outputs):

1. The cells and the linked fields are kept (`CellSolver::checkpoint`, `Problem::checkpoint`),
   right after the correction of the step before, where the time integration of the fields starts
   afresh, so that a repeated pass is the first one bit for bit.
2. Each linked field steps to `t1` with the exchange of the cells as element terms
   (`Problem::set_element_terms`): per element the implicit sink `-kappa_i u`, its clearance
   coefficient `kappa_i` (1/s), and the explicit source `f_i` (an amount rate), those of the pass
   before (of the split step before in the first pass, zero at the start).
3. The cells advance driven along a linear path of the blood: the path has the mean of the
   element over the step as the transport integrated it, `mbar_i` (`Problem::time_means`, the
   time mean of the element mean by the weights of the BDF steps; with a sink it is
   `(f_i h - Etilde_i) / (kappa_i V_i h)`, `Etilde_i` the amount the transport carried,
   `Problem::carried`), and ends at the mean of the element at `t1`, `m1` (from `2 mbar_i - m1`,
   or from 0 to `2 mbar_i` where that would start below zero), for a sink and a release alike.
   Their exchange `E_i` (the accumulators, model amounts times `V_i / Vb_i`) gives the
   coefficients of the next pass, with the exchange taken as linear in the blood,
   `E_i = a_i - b_i cbar_i` (`cbar_i` the mean of the path): the slope `b_i > 0` from the secant
   through two passes whose means differ by more than 1e-3 of them, kept per element from pass to
   pass and from step to step; with it and `a_i = E_i + b_i cbar_i >= 0`, both terms at once, the
   clearance `kappa_i = b_i / (h V_i)` and the release `f_i = a_i / h` (a relaxation of the blood
   towards `a_i / b_i` at the rate of the cells, which the transport takes implicitly); without
   (no slope yet, or `a_i < 0`) the chord, `kappa_i = -E_i / (h V_i cbar_i)` for an uptake,
   `f_i = E_i / h` for a release. The kept slope is what keeps an element of a small blood volume
   whose cells take up and give back several times what its blood holds per step (the product of
   SPT on the slide field `281mg_m1`) from cycling between a release and a clearance: the chord's
   release responds to the blood with a gain far above 1 there.
4. The coefficients are at their fixed point when `|E_i - P_i| <= ACCEPT_TOL max(|E_i|, G_i) + a_i`
   for every element and linked species: `P_i` the exchange the coefficients of the pass give along
   its path, `G_i` the amount the element holds at `t1`, `a_i` the absolute tolerance of the cells
   as an amount. The step is accepted at the first pass at its fixed point, or after `MAX_PASSES`
   passes without it (`unconverged` in `summary.json`), with its remainder, unless giving the
   remainder back would take more than the element holds (`Etilde_i - E_i > G_i + a_i`): then more
   passes run, up to `SAFE_PASSES` (`guarded`), until it would not. Where the passes do not
   contract, the last pass need not be the safe one: after `SAFE_PASSES` the safe pass nearest to
   the fixed point is repeated (with the coefficients it used, which give it again exactly) and
   accepted. Only a try without a safe pass goes back to `t0` and is halved, on every process alike
   (`halvings`), down to `time.dt`, where such a step ends the run with an error naming the element,
   the species and the time, on every process. A pass at its fixed point ends the passes whatever
   its remainder (more passes would repeat it): if that remainder is unsafe, the safe pass nearest
   to the fixed point is repeated, and if no pass was safe, the step is halved at once.
5. The remainder `E_i - Etilde_i` goes into the field at `t1` (`Exchange::give_back`, with its
   positivity safeguard and the resupply of the Dirichlet values): the mass balance of every
   field closes exactly over every output interval (the carried part and the remainder are both
   its `exchange`), and the remainder is the coupling error of the step. A remainder which would
   take more than the element holds by less than `a_i` (the guard lets it pass: the cells resolve
   no less) takes what the element holds, so that no value of the field falls below zero; the
   field's `exchanged` is what it got, the cells differ from it by at most their tolerance.

Driven by the transport's own time mean, the cells see the blood the transport had: for an uptake
linear in the blood their exchange at the fixed point is what the transport carried, also for
split steps long against the time in which the flow refills an element (a second or less on the
lobules). The linear path from `m0` to `m1` would not do: the cells would integrate the uptake as
`kappa_i V_i h (m0 + m1) / 2` and the transport, a single backward Euler step after the restart
of a step of `time.dt`, as `kappa_i V_i h m1`, apart by `kappa_i h V_i |m1 - m0| / 2` at the fixed
point. On the toy lobule that is 1.5 % of `G_i` at `time.dt`; on a channel of `k L / v` = 10 it
took 33 passes and 5 halvings against 5 passes and none. The drive is the mean of the field,
which the transport keeps non-negative; it and the time mean are clamped at zero as a last guard
(`clamped_drives`, 0 in every test and example run). At an output the cells show the blood of
their element as the field has it after the remainder (the drive ends there, or at twice the time
mean where that is less than half of it).

The constants are internal; a test or a benchmark sets others through a hidden setter of the
library (`simulation::set_driven_limits`), never through the environment, and they are not
settings of a study. Measured on the generated lobule over 1 h at split steps of 120 s and
`time.dt` 10 s (30 split steps; SPT with `f_metabolism` 1, 10 and 100,
[results](../results/2026-11-driven-coupling.md)), as passes per split step, split steps
accepted without the fixed point, tries which needed passes for a safe remainder, and whether
the goals of the coupling hold against the reference at 5 s:

| budget `MAX_PASSES` | `f_metabolism` 1 | `f_metabolism` 10 | `f_metabolism` 100 |
| --- | --- | --- | --- |
| 1 | 1.07, 9, 1; `S_ext` off by 8 % | 1.87, 29, 25; `S_ext` off by 6.5 % | 2.60, 16, 30 |
| 2 | 1.40, 3, 1; met | 2.03, 27, 1; met | 2.60, 16, 18 |
| 3 (default) | 1.47, 1, 0; met | 2.87, 2, 0; met | 3.00, 4, 0 |
| converged (100) | 1.50, 0, 0; met | 2.93, 0, 0; met | 3.17, 0, 0 |

(`f_metabolism` 100 misses the goals at 120 s with every budget: its error is that of the
split step, not of the passes.)

- `MAX_PASSES` = 3: as accurate as the converged passes at every split step and regime (the
  measures of the goals within a few 1e-4 of each other), with a few steps left without the fixed
  point, at 2 to 6 % fewer passes than the converged ones and 5 to 40 % more than 2; 2 passes leave
  nearly every step of the intermediate regime without its fixed point (27 of 30) and the output
  `P_ext` 25 % further from the reference, 1 pass misses the goals in the capacity-limited regime.
- `ACCEPT_TOL` = 1e-3: the tolerance of the exchange the cells resolve against their own
  tolerances (1e-6 relative), not looser; the remainder a step at its fixed point leaves scales
  with it.
- `SAFE_PASSES` = 20: a bounded safety net; with the budget of 3 it is needed in at most 1 try per
  run above (and 1 to 2 on the slide field `281mg_m1`, the first split steps, before the
  coefficients exist).
- The slope from a second advance per pass along the drive raised a little (Newton on the
  coefficients) was measured as an alternative and removed: as many passes as the secant for twice
  the time in the cells.

## Exchange with the blood

The coupling reads the means of the linked fields over each cell (the drive of the cells, the
contents of the elements) and gives the remainder of a split step back to its field. Both are
libCEED operators on the quadrature points of the fine level, so that the whole coupling can
move to a GPU.

**Means.** Cell \(i\) is the coarse element \(e_i\) with its blood volume
\(V_i = \int_{e_i} \phi\) (um^2 in 2D, um^3 in 3D). The concentration in its blood is the
porosity-weighted mean of the field, the L2 projection to the coarse elements:

\[
u_i = \frac{1}{V_i} \int_{e_i} \phi\, u
\]

**Give-back.** The remainder \(\delta_i\) of a cell (as a concentration) is given back as the amount
\(A_i = \delta_i V_i\), distributed over the nodes of the element with the weights
\(w_{ij} = \int_{e_i} \phi\, v_j\) of the P1 functions \(v_j\):

- an increase in proportion to \(w_{ij}\), the transpose of the mean;
- a decrease in proportion to the substance at each node, \(w_{ij}\, u_j^+\): the positivity
  safeguard. A remainder which takes at most \(u_i V_i\) (the coupling keeps it there) leaves
  no nonnegative nodal value negative.

The share of a node on a Dirichlet boundary is exchanged with the fixed value there, which the
boundary resupplies (or takes away), and booked as `resupply` of its tag in the mass balance. The
total amount of substance of the field changes by exactly \(\sum_i A_i\) plus the resupply, to
rounding. The amount of every single coarse element is not conserved: P1 fields share every node
with the neighbouring elements, so an exact per-element transfer has no unique answer.

After a give-back the time integration of the field starts afresh, with the start of BDF2 as at
t = 0 (and every pass of a split step restarts from its checkpoint). A restart builds no new
preconditioner (the multigrid is kept while the shift stays within a factor of 2 of the one it
was built at).

## Verification

- Engine path: the advance call of sbmlsim-core against one `simulate` over the whole time, on
  the SPT model with parameters drawn over their ranges, in split steps of several sizes.
- Batched against engine path, per cell, on the same drawn SPT instances with the blood held
  (`batched_matches_engine`: the states within `4e-6 |y| + 4e-9`, the accumulators of the
  exchange, which integrate it over an hour, within 12 times that), and the same states to
  round-off on the libCEED backends `/cpu/self/ref/serial` and `/cpu/self/opt/blocked` and on 1,
  2 and 3 processes (`same_on_backends`, `parallel_on_2_processes`, `parallel_on_3_processes`).
- Driven paths: the engine path against standalone steppers of the driven model
  (`engine_cells_match_stepper`), the batched against the engine path along random paths, the
  exchange conserved, checkpoint and restore bit for bit (the tests `driven` of the cells), the
  kernel path in wasm against the batched path natively (`kernel_driven_matches_native`).
- Coupling, manufactured: a linear cell model in a closed domain with a known coupled solution,
  the error falling with the split step at an observed order of 1.8 to 2.7
  (`driven_converges_in_the_split_step`, `testdata/studies/cells_manufactured`).
- Coupling on the generated lobule (`testdata/studies/lobules/linear.study.json`): the amount
  in the cells converges with split steps of 240, 120 and 60 s (120 and 60 s within 2.8e-6 of
  each other, where Strang splitting left 3 %; `driven_converges_on_generated_lobule`),
  conservation (`coupled_conservation_on_generated_lobule`), and 1, 2 and 3 processes within
  1e-10 (`cells_parallel_matches_one_on_generated_lobule`, with the linear solves and the cells
  to 1e-12).
- The driven coupling end to end (the tests `driven` of voxstrata): exact balances, non-negative
  fields and cells in both regimes of SPT, the parallel tube of a channel for `k L / v` from 0.1
  to 10, 1, 2 and 3 processes within 1e-10 at the test settings, a front into an empty field,
  outputs off the grid of the split steps, the errors of a failing cell and of a step which cannot
  be taken, and the best safe pass accepted where the passes do not contract
  (`best_safe_pass_is_accepted`).
- Conservation: the amount of substance in blood and cells together changes by the boundary
  flows only (`coupled_conservation`, also with adaptive steps).
- Historical, milestone 3 with the Strang splitting (removed since): 24 h on a real slide of
  41,252 cells, the two paths agreed on every cell's `necrosis` within 3.8e-6 and the mass
  balances closed within 9.2e-11
  ([performance results](../results/2026-11-m3-performance.md#coupled-baseline-on-the-batched-path)).
  The driven coupling has not been run 24 h on a slide.

## The SPT liver cell model

The first model is the SPT model of pkdb_models (`testdata/models/spt_liver_cell.xml`): a
substrate S from the blood is taken up and converted by the zonated enzyme CYP2E1 into a product
P and a toxic product T; when T stays above a threshold the cell dies (`necrosis`). Its variant
for voxstrata is plain SBML (no `comp`, no `distrib`) with a pattern 7, in which the protein is a
parameter `protein_ext` set from outside: from the slide's CYP2E1 readout, or by pattern 6, the
CYP2E1 profile of control mice by zonation position, where the measured necrosis has removed the
staining. Acetaminophen is the case behind it; comparing its necrosis with the one measured on
dosed slides is deferred to a later milestone on larger hardware
([dosed slides](../results/m3-dosed-slides.md)).
