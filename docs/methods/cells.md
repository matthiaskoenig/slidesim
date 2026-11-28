# Cell models

A study with `cells` puts an SBML model into every element of the coarse mesh (the mesh before
its refinements) whose area tag is in `cells.areas`: one ODE system per element, a "cell". The
linked species of the model exchange with the fields of the blood, and the fields step on the
finest level, coupled to the cells by the driven coupling (the default of `cells.coupling`) or
by Strang splitting (`"coupling": "split"`). The model is data: slidesim knows its species,
parameters and compartments only by the ids the study maps.

## Parameters and volumes per cell

- Every parameter of `cells.parameters` is the mean of its coefficient (a number or a table over
  a map) over the element's tissue: the quadrature points of its finest children in the areas of
  the cells. With `replace`, the parameter takes the replacement value where the element mean of
  the replacement map is above its threshold. A map without a value in a cell's tissue is an
  error naming the element.
- The compartment `volumes.blood` of the model is the porosity of the element, `volumes.cells`
  one minus the porosity; the model keeps its own volume units, only their ratio matters.
- Time: the model's time unit is `cells.time_unit_s` seconds.

## Two paths behind one interface

A cell solver sets up the cells of a process from their parameters, advances all of them from
\(t_0\) to \(t_1\) with given blood concentrations, and reports their states, steps and rejected
steps. The study chooses the path with `cells.solver`.

### Engine path

One instance of sbmlsim-core's engine per cell (its `Stepper`): CVODE, or IDA for a model with
algebraic rules, with KLU, the events and discontinuities of an interval handled as sbmlsim-core's
`simulate` handles them. The model is translated by sbmlsim-core's C target into point functions
(initial values, rates, the analytic sparse Jacobian, roots, triggers, event assignments),
compiled with the system C compiler at the start of the run, cached by the hash of the source and
the flags, and loaded: native model code, no WebAssembly in a run. The solver memory of a cell
stays between calls and is reinitialized from the state it is given. This path takes every model
sbmlsim-core takes (events, delays, algebraic rules) and is the reference of the batched path.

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

Each cell takes its own steps with the tolerances of the study (`rtol` 1e-6, `atol` 1e-9 by
default) and keeps its step size from one advance to the next. So a cell depends on no other
cell, on the number of processes, on the libCEED backend or on its blocking. The QFunction calls
nothing but the C math functions, which is what libCEED's JIT needs to compile it for CUDA and
HIP later. Models with events, delays or algebraic rules are refused with an error naming the
feature; they run on the engine path. A cell fails, and the run stops naming it on every process,
when rejected steps (an error estimate above the tolerances, values which are not finite, a
singular iteration matrix) make its next step smaller than 1e-10 time units of the model or too
small to advance the time, or after \(10^6\) step attempts in one advance.

### Kernel path

The browser build runs the batched path without native code: on the batched kernel of
sbmlsim-core (`kernel/2`), the model with the same RODAS4 integrator and step control in one
WebAssembly module, which the host compiles from the SBML of the study (`compileKernel` of
sbmlsim-core's compiler) and links to slidesim with slidesim's memory. One call advances every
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

Every path also runs the cell model with its linked species driven (sbmlsim-core's driven
species, `cells::Coupling::Driven`): each linked species `X` leaves the states and follows the
path `X__value + X__slope (t - driven__t_ref)` of three parameters, the concentration of the
blood which the caller prescribes over an advance (`CellSolver::advance_driven`, the value at the
start and the slope per s), and the accumulator state `X__exchange` integrates the amount the
cell gave to its blood (negative for what it took up). The accumulators are set to 0 at the
start of every advance, so after it they hold the amounts exchanged over it, which the transport
takes up as sinks and sources. The model is compiled with the linked species driven on every
path (`sbmlsim_c::generate_with`, `generate_qfunction_with`, `compileKernel(sbml, { driven })`),
the paths written into the parameters of each cell before every advance (`Stepper::set_parameters`
on the engine path, the parameters of each point on the batched and kernel paths). The cells can
be kept and taken back (`CellSolver::checkpoint`, `restore`: their states, the paths in their
parameters, the step each cell of a batched path continues with, the step counts), so that a
repeated advance is the first one bit for bit. The engine path refuses the driven coupling for a
model with events or algebraic rules, whose steppers keep what those change (the triggers, the
parameters events assign), which a restore cannot take back; discontinuities alone leave nothing
behind. The batched path at 1e-8 and 1e-11 agrees with the engine at 1e-12 and 1e-14 within
`4e-6 |y| + 4e-9` on the SPT model along random paths (at most 0.26 of that bound, the
accumulator of the substrate); the kernel path in wasm agrees with the batched path natively at
the tolerances of the study within about 1e-7 of that bound, with the same steps; and the amounts
of a cell change by exactly minus what it exchanged (to about 2e-15 of the amounts).

## Driven coupling

The default coupling (`cells.coupling` `driven`). The blood exists once, in its field: the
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
3. The cells advance driven along a linear path of the blood. With a sink, the path has the mean
   of the element over the step as the transport integrated it,
   `mbar_i = (f_i h - Etilde_i) / (kappa_i V_i h)` (`Etilde_i` the amount the transport carried,
   `Problem::carried`), and ends at the mean of the element at `t1`, `m1` (from `2 mbar_i - m1`, or
   from 0 to `2 mbar_i` where that would start below zero). Without (a release, or nothing) it
   runs from the mean at `t0` to the mean at `t1`; a release carries `f_i h` whatever the path.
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
   for every element and linked species: `P_i` the exchange the coefficients of the pass give
   along its path, `G_i` the amount the element holds at `t1`, `a_i` the absolute tolerance of the
   cells as an amount. The step is accepted at the first pass at its fixed point, or after
   `MAX_PASSES` passes without it (`unconverged` in `summary.json`), with its remainder, unless
   giving the remainder back would take more than the element holds (`Etilde_i - E_i > G_i + a_i`):
   then more passes run, up to `SAFE_PASSES` (`guarded`), until it would not, and if it still
   would, the fields and the cells go back to `t0` and the split step is halved on every process
   alike (`halvings`), down to `time.dt`, where such a step ends the run with an error naming the
   element, the species and the time, on every process.
5. The remainder `E_i - Etilde_i` goes into the field at `t1` (`Exchange::give_back`, with its
   positivity safeguard and the resupply of the Dirichlet values): the mass balance of every
   field closes exactly over every output interval (the carried part and the remainder are both
   its `exchange`), and the remainder is the coupling error of the step.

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
settings of a study. Measured on the toy lobule (SPT over 15 min, split steps of 60 s and
`time.dt` 15 s, 15 split steps; the linear model over 20 s, 1 s and 0.25 s, 20 split steps) and
on the slide field `281mg_m1` (SPT over 10 min, 30 s and 10 s, 20 split steps), as passes in all
(the most in one split step), split steps accepted without the fixed point, tries which needed
passes for a safe remainder:

| budget `MAX_PASSES` | SPT, `f_metabolism` 1 | SPT, `f_metabolism` 100 | linear | slide field (time in the cells) |
| --- | --- | --- | --- | --- |
| 1 | 21 (3), 16, 4 | 43 (5), 12, 16 | 20 (1), 20, 0 | |
| 2 | 35 (4), 6, 2 | 43 (5), 12, 9 | 40 (2), 2, 0 | 48 (7), 20, 3 |
| 3 (default) | 39 (4), 3, 1 | 50 (5), 10, 1 | 42 (3), 1, 0 | 65 (7), 20, 2 (11.8 s) |
| 20 | 50 (13), 0, 0 | ends at 15 s: no safe remainder within 20 passes | 43 (4), 0, 0 | 220 (20), 7, 0 (50.6 s) |

- `MAX_PASSES` = 3: about 3 passes per split step, every remainder within what its element holds
  without a halving; a budget of 1 leaves the product of SPT with positivity fallbacks of its
  field. The fixed point to `ACCEPT_TOL` in a flow-limited element (the cells taking up 50 times
  what the blood holds per step) is not reached even in 20 passes: the exchange depends on the
  shape of the drive path as well as on its mean, which the coefficients do not control. The
  budget trades the remainder (the coupling error) against the cost; the speed and accuracy at
  budgets 1, 2, 3 and converged decide it (the results of the driven coupling).
- `ACCEPT_TOL` = 1e-3: the tolerance of the exchange the cells resolve against their own
  tolerances (1e-6 relative), not looser; the remainder a step at its fixed point leaves scales
  with it.
- `SAFE_PASSES` = 20: a bounded safety net, needed in 1 or 2 tries per run above (the first
  split step, before the coefficients exist).
- `NEWTON` = off: the slope from a second advance per pass along the drive raised by 1e-3 of it
  (Newton on the coefficients) takes as many passes at the budget of 3 (39, 50 and 57 for the
  toy studies, 62 on the slide field) for twice the time in the cells (21.7 s on the slide field),
  and does not reach the fixed point there either (176 passes at a budget of 20, 3 split steps
  without it, a halving).

## Strang splitting

The time from one output time to the next is split into equal split steps of at most
`cells.split_step`, \([a_k, b_k]\) with midpoint \(m_k\). Each is

1. the cells over the first half, \([a_k, m_k]\);
2. every field over the whole step to \(b_k\), with its BDF2 steps of `time.dt` (or adaptive,
   the last step shortened to end at \(b_k\));
3. the cells over the second half, \([m_k, b_k]\).

The second half of one split step and the first half of the next, with no transport between
them, are one cell step from \(m_k\) to \(m_{k+1}\): the same scheme with half the cell steps and
half the restarts of the time integration of the fields. At an output time the half steps stay
apart, so the cells reach it before the outputs are written. The splitting is of order 2 in the
split step once the split step is short against the time in which the transport replenishes the
blood next to a cell. Over longer split steps a cell depletes its blood within a cell step with
no supply, and the error is of first order: with the perfusion of a lobule (the blood replenished
within seconds) and split steps of minutes, the amount the linear model takes up on the generated
lobule in 1 h differs by 3 % between split steps of 120 and 60 s, the differences of successive
halvings falling by a factor 1.9. With the transport 100 times slower, the same split steps show
order 2.

The SPT studies of the lobules are in this first order regime over all split steps that matter
([split-step results](../results/2026-11-m4-split-step.md)): against a reference at 5 s, the
substrate uptake of the generated lobule in 1 h is off by 4.6, 1.7, 0.6, 0.2 and 0.1 % at split
steps of 120, 60, 30, 15 and 10 s (observed order 1.3 to 1.7), and on a coarser mesh of the
lobule over 4 h the necrosis front lags (necrotic share 0.015 and 0.005 below the reference at
120 and 60 s, Dice down to 0.946 and 0.984, within 0.002 and above 0.997 from 30 s on). The cost
of the cells grows almost in proportion to the number of split steps, each of which starts the
cells with a transient of their blood. The largest split step which keeps the substrate (S)
uptake within 1 % and the necrotic share and Dice within 0.01 is 30 s, at about 1.7 times the
cost of 60 s (the 24 h cost an estimate); the lobule and slide field example studies use 30 s
since 2ee0cb5. It is a choice for the substrate and the necrosis, not for every quantity: at
30 s the product P given back is off by up to 4.2 %, the S uptake of the 7 lobules in their
first 15 min by up to 13 %, and the necrosis was measured on a coarser mesh over 4 h, whose
larger cells refill more slowly, not on the production mesh over 24 h. At an output time a cell
has just made a half step without transport, so a species the cells give to a quickly washed
out blood (the product P of the SPT model) piles up in the blood: the states P_ext and P at the
output times measure the splitting at every practical split step. A coupling in which the cell
step sees the supply and washout of its blood would remove both errors; it is a separate design
task after milestone 4.

## Exchange with the blood

A cell step from \(t_0\) to \(t_1\) reads the means of the linked fields over each cell, the
concentrations in its blood at \(t_0\), advances the cells with them, and gives the change of
each concentration back to its field. Both are libCEED operators on the quadrature points of the
fine level, so that the whole coupling can move to a GPU.

**Means.** Cell \(i\) is the coarse element \(e_i\) with its blood volume
\(V_i = \int_{e_i} \phi\). The concentration in its blood is the porosity-weighted mean of the
field, the L2 projection to the coarse elements:

\[
u_i = \frac{1}{V_i} \int_{e_i} \phi\, u
\]

**Give-back.** The change \(\delta_i\) a cell made is given back as the amount
\(A_i = \delta_i V_i\), distributed over the nodes of the element with the weights
\(w_{ij} = \int_{e_i} \phi\, v_j\) of the P1 functions \(v_j\):

- an increase in proportion to \(w_{ij}\), the transpose of the mean;
- a decrease in proportion to the substance at each node, \(w_{ij}\, u_j^+\): the positivity
  safeguard. A cell whose blood concentration stays nonnegative takes at most \(u_i V_i\), and
  no nonnegative nodal value becomes negative, however steep the uptake.

The share of a node on a Dirichlet boundary is exchanged with the fixed value there, which the
boundary resupplies (or takes away), and booked as `resupply` of its tag in the mass balance. The
total amount of substance of the field changes by exactly \(\sum_i A_i\) plus the resupply, to
rounding. The amount of every single coarse element is not conserved: P1 fields share every node
with the neighbouring elements, so an exact per-element transfer has no unique answer.

After a give-back the time integration of the field starts afresh, with the start of BDF2 as at
t = 0. A restart builds no new preconditioner (the multigrid is kept while the shift stays within
a factor of 2 of the one it was built at); its cost is the extra solve of the half step, 17 % more
solves than steps in the 24 h run on a real slide
([performance results](../results/2026-11-m3-performance.md#coupled-runs-faster-restarts-the-interval-balance-the-batched-cells)).

## Verification

- Engine path: the advance call of sbmlsim-core against one `simulate` over the whole time, on
  the SPT model with parameters drawn over their ranges, in split steps of several sizes.
- Batched against engine path, per cell, on the same drawn SPT instances
  (`batched_matches_engine`), and the same states to round-off on the libCEED backends
  `/cpu/self/ref/serial` and `/cpu/self/opt/blocked` and on 1, 2 and 3 processes
  (`same_on_backends`, `parallel_on_2_processes`, `parallel_on_3_processes`).
- Coupling, manufactured: a linear cell model in a closed domain with a known coupled solution,
  order 2 of the Strang splitting in the split step (`strang_order_two`,
  `testdata/studies/cells_manufactured`).
- Coupling on the generated lobule (`testdata/studies/lobules/linear.study.json`): order 2 of
  the splitting with split steps of 240, 120 and 60 s and the transport slowed
  (`strang_order_two_on_generated_lobule`), conservation
  (`coupled_conservation_on_generated_lobule`), and 1, 2 and 3 processes within 1e-10
  (`cells_parallel_matches_one_on_generated_lobule`, with the linear solves and the cells to
  1e-12: with the linear solves to 1e-10 the fields of other partitions differ by 5e-11, which
  the cells carry to 1.4e-10, and a cell whose step control decides otherwise differs by its
  integration error).
- Conservation: the amount of substance in blood and cells together changes by the boundary
  flows only (`coupled_conservation`, also with adaptive steps).
- End to end on a real slide, 24 h on 41,252 cells: the two paths agree on every cell's
  `necrosis` within 3.8e-6, and the mass balances close within 9.2e-11
  ([performance results](../results/2026-11-m3-performance.md#coupled-baseline-on-the-batched-path)).

## The SPT liver cell model

The first model is the SPT model of pkdb_models (`testdata/models/spt_liver_cell.xml`): a
substrate S from the blood is taken up and converted by the zonated enzyme CYP2E1 into a product
P and a toxic product T; when T stays above a threshold the cell dies (`necrosis`). Its variant
for slidesim is plain SBML (no `comp`, no `distrib`) with a pattern 7, in which the protein is a
parameter `protein_ext` set from outside: from the slide's CYP2E1 readout, or by pattern 6, the
CYP2E1 profile of control mice by zonation position, where the measured necrosis has removed the
staining. Acetaminophen is the case behind it; comparing its necrosis with the one measured on
dosed slides is deferred to a later milestone on larger hardware
([dosed slides](../results/m3-dosed-slides.md)).
