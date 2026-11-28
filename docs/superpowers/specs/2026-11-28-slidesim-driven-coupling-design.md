# slidesim: driven coupling of the cells to their blood

Status: design, 2026-11-28. Follows milestone 4 (PR #4). Two repositories: sbmlsim-core (the
driven species, kernel/2, a release) and slidesim (the coupling scheme).

## Intent

Today a cell step runs with no flow: the blood concentration of a linked species (`S_ext`,
`P_ext` of the SPT model) is a state of the cell ODE, so over a half split step a cell depletes
(or fills) its blood with no supply or washout. Two errors follow
([split-step results](../../results/2026-11-m4-split-step.md), [cells](../../methods/cells.md)):

- the coupling error is of first order with a large constant: 30 s is the largest split step
  that keeps the S uptake within 1 % and the necrosis within 0.01, at 1.7 times the cost of 60 s;
- at every output time a cell has just made a half step without transport, so an exported
  species piles up in its blood: `P_ext` at the outputs is off by 1.9 times the reference's
  largest value at 30 s, and the reference itself carries the pile-up.

The user wants both: **larger split steps for speed while the cell and blood states at the
outputs stay meaningful.**

## Goals

1. At a split step of **120 s**, against a reference of the new scheme at 5 s, on the setups of
   the M4 split-step study (generated lobule over 1 h; coarse lobule over 4 h for the necrosis):
   S uptake within 1 %, P given back within 1 %, necrotic share within 0.01, Dice >= 0.99, and the
   output states `S_ext`, `P_ext`, `P` within 5 % of the reference's largest value of each, on
   average over the cells. That makes a run about 2.3 times faster than 30 s today. 60 s is the
   fallback target if 120 s cannot meet the bounds; the result is reported either way.
   The same bounds hold in the **capacity-limited and the flow-limited regime** (see Regimes):
   the SPT study with `f_metabolism` 1 (the model as published), 10 and 100.
2. **No negative concentrations**, in the fields and in the cells, in every regime (the user's
   requirement).
3. One blood: the concentration of a linked species exists once, in its field. The cells read
   it; they do not keep a copy.
4. The same scheme on all three cell paths (engine, batched, browser kernel), for every SBML cell
   model linked through `study/1`, without changes to the SBML.
5. sbmlsim-core gains **driven species** as a documented public feature, usable outside slidesim
   (for example a cell in a bioreactor whose medium another solver computes).

## Regimes: capacity-limited and flow-limited uptake

Hepatic clearance is classically split by the extraction ratio `E = (C_in - C_out) / C_in` of
the organ (Wilkinson and Shand 1975; Rowland, Benet and Graham 1973):

- **Capacity-limited** (low extraction, `E` < 0.3): the cells take up slowly against the supply,
  the blood concentration falls little along a sinusoid, and the clearance is about
  `f_u * CL_int`, set by the enzymes (and their saturation) and sensitive to them.
- **Flow-limited** (high extraction, `E` > 0.7): the cells take up faster than the blood brings
  the substance; it is cleared within the first part of the sinusoid, the clearance is about the
  blood flow `Q`, insensitive to `CL_int`, and the concentration has a steep front zone near the
  portal veins.

The organ models relate `E` to `CL_int / Q`: well-stirred `E = CL_int / (Q + CL_int)`,
parallel-tube `E = 1 - exp(-CL_int / Q)`, and the dispersion model between them (Pang and Rowland
1977; Roberts and Rowland 1986); they agree for low and intermediate extraction and differ for
high extraction. slidesim resolves the sinusoidal path in space, so the extraction of a lobule
emerges from the flow and the cells (close to parallel-tube, with the dispersion of the mesh and
the diffusion).

What matters for the numerics are two dimensionless numbers:

- per coarse element, the Damkoehler number `Da_e = k / rho` (first-order uptake rate `k` of the
  blood by the cells against the refill rate `rho` of the element by the flow, `rho` about 1 to
  10 per s on the lobules): `Da_e` << 1 lets the blood of an element stay near its supply;
  `Da_e` >= 1 means the element's blood is depleted along the element;
- per lobule, `k * tau` (`tau` the transit time, 3 to 15 s): extraction about `1 - exp(-k tau)`.

SPT as published (`f_metabolism` 1): `k` about 1e-3 to 1e-2 per s in its quasi-steady state
(`Da_e` about 1e-3, `k tau` about 0.1: capacity-limited), up to about 1 per s while the cells fill.
`f_metabolism` scales all four reactions of the model (`SIM`, `PEX`, `S2PT`, `TDETOX`), so
`f_metabolism` 10 gives an intermediate and 100 a flow-limited substance (`k tau` about 9,
`E` near 1; `Da_e` up to about 100 while filling; penetration length `v / k` about 40 um
against a lobule radius of about 250 um). These three are the example studies of the regimes:
`testdata/studies/lobules/spt_capacity.study.json` (1), `spt_intermediate` (10) and
`spt_flow` (100), with `docs/methods/regimes.md` (new) explaining the regimes, the numbers of
each example and what the coupling does in each.

Consequences for the design (below): the coupling iterates on a per-element clearance
coefficient, not on amounts, so that it converges in the flow-limited regime; the field must stay
non-negative where the sink is stiff (`k * time.dt` up to about 1500 at `f_metabolism` 100); the
mesh must resolve the penetration length, which the results page checks.

## Non-goals

- Calibration against measured necrosis, new cell models, 3D, GPU.
- Multi-core in the browser and viewer v1: the next two designs, in that order.

## Anti-goals

- Accuracy lost silently: mass balances stay exact, concentrations stay non-negative, 1, 2 and 3
  processes agree within 1e-10 at the test settings, the browser build agrees with native as in
  M4.
- A modelling parameter the user has to choose (a refill rate, a mixing assumption).
- Backwards compatibility layers (the user's rule for now): kernel/1 is replaced by kernel/2 and
  every consumer moves; the old coupling goes once the new one has met the goals.

## Constraints

- The cell ODE right-hand side is generated by sbmlsim-core from its IR (`sbmlsim_ir::Model`) for
  all three targets (engine model.wasm via `Stepper`, the C QFunction via `crates/c`, the kernel
  via `crates/codegen/src/kernel.rs`). slidesim cannot add a term from outside; the change starts
  in sbmlsim-core.
- The transport (`pde::Problem`) solves `phi u_t + w.grad u = div(phi d grad u) - phi k u + phi f`
  with BDF2. The source `f` is mutable (`source_mut`, explicit); the reaction `k` is a fixed
  coefficient today (`PointData.reaction`, built once with the Jacobian).
- The user's CPU cap (10 CPUs, short runs) holds for all measurements; the 24 h runs stay on
  bigger hardware.

## Approaches

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. The field owns the blood (driven species)** | Linked species follow the field's path over a cell step; an accumulator counts the exchange exactly; the transport carries the exchange as a sink or source over its step. One blood, no parameter, mass exact. Most work: sbmlsim-core IR transform, a per-point input on all three targets, kernel/2, a mutable reaction coefficient in the transport. | **Chosen by the user.** |
| B. A local blood copy refilled by the flow | The cell keeps its blood with an added `k_i (C_field - C_ext)`, `k_i` from the coarse element's outflow over its blood volume. Simpler positivity, closer to today. Two copies of the blood that disagree; `k_i` is a well-mixed assumption; the output `P_ext` is the copy. | Not chosen. |
| C. Shorter cell steps, or a relaxation after the cell step | No model change. Either the speed is lost or the error stays of first order. | Dropped. |

## Decided design

### sbmlsim-core: driven species (public feature)

- **What it is.** A model compiled with a set of driven species `D` (by SBML id). For each
  `X in D`:
  - `X` leaves the state vector. Wherever the math reads `X`, it reads the prescribed path
    `X(t) = value + slope * (t - t_ref)` (a concentration in `X`'s compartment, or an amount for a
    species with `hasOnlySubstanceUnits`; the description says which), with `value`, `slope` per
    point (per instance on the engine) and `t_ref` per call.
  - An accumulator state `X__exchange` (an amount) gets the rate `X` would have had from its
    reactions (stoichiometry times rate times conversion factor, as `state_rate` builds it). Over
    an advance its change is exactly the amount the model gave to (positive) or took from
    (negative) `X`.
- **Refusals** (at compile time, with the reason): `X` is a boundary or constant species, a target
  of a rule (rate, assignment, algebraic) or of an event assignment, or lives in a compartment
  whose size changes (rule or event target).
- **Where.** A post-pass on `Model` in `crates/ir` (after `build`, before `optimize`/`derive`), so
  the engine, the C target and the kernel share it. The analytic Jacobian follows: no column for
  a driven species, accumulator rows depend on the states, no column for an accumulator (it never
  feeds back). The accumulators take part in the error control like any state (their accuracy is
  the accuracy of the exchange).
- **Inputs per target.**
  - Engine: `Stepper::new` takes the driven set; `advance` takes the drive (value and slope per
    driven species) and `t_ref`.
  - C target / QFunction: a per-point input field `drive` (`2 |D|` values) and `t_ref` in the
    context.
  - **kernel/2** (breaking, replaces kernel/1): arrays `state`, `parameters`, `drive`, `control`,
    `counts`, `context`, `scratch`; `drive` is `[point][2 |D|]`; the context gains `t_ref`.
    `KernelDescription` gains `driven_ids` and `exchange_ids` (the accumulators, in the state
    layout); version `kernel/2`. `init` and `assign` read `drive` where the math reads a driven
    species.
  - The compile options of the compiler (`compile_kernel`, `compileKernel` in JS, `compile
    --kernel --driven ID...` in the CLI) and of the engine model take the driven set.
- **Tests.** A synthetic model whose exchange is known in closed form (a linear uptake from a
  driven species with a linear path): accumulator exact to the tolerance, on all three targets,
  the targets agree with each other; the refusals; the JS kernel tests on kernel/2.
- **Docs.** `docs/semantics.md` (what a driven species means), `docs/javascript.md` (kernel/2),
  `docs/rust.md`, the `crates/abi` contract docs, release notes.
- **Release.** A minor release (0.44.0) through the repository's release process
  (`docs/development.md`, release branch, PR, tag, `publish.yml`), done by Claude (user's
  decision 2026-11-28), followed by the demo assets step it lists.

### slidesim: the driven coupling

Numbers that shape the scheme (see Regimes): the flow refills a coarse element at `rho` about 1
to 10 per s. In the capacity-limited regime the cells take up far slower (`k / rho` about 1e-3);
in the flow-limited regime, and while cells fill in any regime, `k / rho` reaches 10 to 100.

Per split step `[t0, t1]` (equal steps of at most `cells.split_step`, ending on the outputs):

1. **Checkpoint** the cell states at `t0` (all three paths), so that the step can be repeated.
2. **Transport with the predicted exchange.** Each linked field steps from `t0` to `t1` with a
   per-element term constant over the element and the step: a net uptake as an implicit
   first-order sink `-kappa_i u` with the element's **clearance coefficient** `kappa_i` (1/s); a
   net release as an explicit source `f_i` (an amount rate). In the first pass `kappa_i` and
   `f_i` are those of the previous split step (zero in the first split step).
3. **Cells driven by the field's path.** The means of each linked field over each coarse element
   at `t0` and `t1` (`Exchange::means`; non-negative, see Non-negativity), `m0` and `m1`, and,
   where the pass has a sink (`kappa_i > 0`), the time mean of the element mean as the transport
   integrated it, `mbar_i = (f_i h - Etilde_i) / (kappa_i V_i h)` (`h = t1 - t0`; `Problem::carried`
   integrates the element as `Exchange::means` averages it), give the linear path (`value`,
   `slope`, `t_ref = t0`): with a sink, the path of mean `mbar_i` ending at `m1` (from
   `2 mbar_i - m1`, or from 0 to `2 mbar_i` where that start would be negative); without (a
   release, or nothing), from `m0` to `m1` (a release carries `f_i h` whatever the path). The
   cells advance from `t0` to `t1` with it; the accumulators give the exchange `E_i` (model
   amounts, scaled to the field by `V_i / Vb_i` as today). From it the coefficients of the next
   pass follow, with the exchange taken as linear in the blood, `E_i = a_i - b_i cbar_i`
   (`cbar_i` the mean of the drive path): the slope `b_i > 0` from the secant through two passes
   whose means differ by more than 1e-3 of them, kept per element from pass to pass and from
   step to step; with it and `a_i = E_i + b_i cbar_i >= 0` both terms at once, the clearance
   `kappa_i = b_i / (h V_i)` and the release `f_i = a_i / h`, a relaxation of the blood towards
   `a_i / b_i` at the rate of the cells which the transport takes implicitly; without (no slope
   known yet, or `a_i < 0`) the chord: for a net uptake `kappa_i = -E_i / (h V_i cbar_i)` (zero
   where `cbar_i` is zero), for a net release `f_i = E_i / h`. A slope kept from step to step is
   what keeps the passes of an element with a small blood volume and cells of a large capacity
   (they exchange several times what the blood holds per step) from cycling between a release
   and a clearance: the chord's release `E_i / h` there responds to the blood with a gain far
   above 1. The slope from a second advance per pass along the drive raised a little (Newton on
   the coefficients) is the alternative, measured at the same passes for twice the cost of the
   cells.

   Why the transport's time mean and not the linear path from `m0` to `m1` (the first version):
   the cells would integrate the uptake along the linear interpolant,
   `-kappa_i V_i h (m0 + m1) / 2`, the transport along its BDF steps, after the restart of each
   split step a single backward Euler step at `time.dt`, `-kappa_i V_i h m1`. At the fixed point
   they differ by the quadrature gap `kappa_i h V_i |m1 - m0| / 2`, which the passes do not
   reduce. Relative to the content `G_i = V_i m1` of an element that depletes it is
   `kappa_i h (m0 / m1 - 1) / 2`, unbounded as `m1` goes to 0 (the outlet of a flow-limited
   channel, every flow-limited depletion). Measured: 1.5 % of `G_i` at `time.dt` on the toy
   lobule; 33 passes and 5 halvings on a channel of `k L / v` = 10 against 5 passes and none with
   the time mean. Driven by the transport's time mean, the cells see the blood the transport had,
   and for an uptake linear in the blood their exchange at the fixed point is what the transport
   carried.
4. **Accept or iterate.** The amount the transport carried for element `i`, `Etilde_i`, is the
   BDF-weighted integral of the sink or source over the element and the step (at Dirichlet nodes
   the sink is not applied; that share is booked as `resupply` of their tag, as `give_back` does
   today). The coefficients are at their fixed point when `|E_i - P_i| <= tol * max(|E_i|, G_i)`
   for every element and linked species, `P_i = (f_i - kappa_i V_i cbar_i) h` the exchange the
   coefficients of the pass give along its drive path and `G_i` the amount the element holds at
   `t1` (relative to the larger of the exchange and the content: the relative change of the
   coefficient, also where a released species washes out and `E_i` is many times `G_i`). After
   the first pass that reaches the fixed point, or after `N` passes, the step is accepted with
   its remainder, unless giving it back would take more than the element holds
   (`Etilde_i - E_i > G_i`, the positivity guard of `give_back`): then the passes go on, up to
   `N_safe`, until it would not, and if it still would, the fields are reset to `t0`, the cells
   restored, and the split step is halved (collectively, on every process); at a split step of
   `time.dt` such a step ends the run with an error naming the element, the species and the time.
   Otherwise the fields are reset to `t0`, the cells restored from the checkpoint, and steps 2
   and 3 repeat with the new coefficients. Iterating on the coefficient, not on the amount, is
   what makes the flow-limited regime converge: for an uptake linear in the blood concentration,
   the coefficient does not depend on the concentration, so the second pass reaches the fixed
   point whatever `k / rho` (an iteration on amounts would contract only by `k / (k + rho)`, near
   1 when flow-limited). Saturable uptake, filling cells and a species both released and taken up
   change the coefficient with the concentration; the passes then converge with that change (an
   exported species which the blood pushes back oscillates by a factor of about -0.5 per pass,
   which the slope damps). `tol`, `N` and `N_safe` are internal constants, not study settings
   (a test or a benchmark sets others through a hidden setter of the library, never through the
   environment): `N` = 3 by default, fixed from the speed and
   accuracy at budgets 1, 2, 3 and converged (Task 11).
5. **Exact correction.** The remainder `E_i - Etilde_i` goes into the field at `t1` through
   `Exchange::give_back` (its positivity safeguard and the resupply at Dirichlet walls as today).
   It is the coupling error of the step (what the passes left of the fixed point), measured
   against the reference of 5 s; the guard keeps what it takes within `G_i`, so the safeguard
   does not bind.
6. Outputs at `t1` see consistent cells and fields: no half step, no pile-up; the blood
   concentrations of the cells at the outputs are the field values.

**Exactness.** The mass balance of each field over each output interval stays exact as a domain
total: the carried part `sum_i Etilde_i` and the remainder are both booked as `exchange` (a new
term of the transport's interval balance for the sink and source, distinct from `decay`), the
Dirichlet share as `resupply`. Per element the exchange attributed to element `i` is exactly
`E_i`; with P1 and shared nodes there is no per-element amount of the field to conserve, as
today.

**Non-negativity (strict, in every regime).** Two parts of today's transport can produce negative
values, and the flow-limited regime will hit both: SUPG is not monotone (undershoots at the steep
front zone near the portal veins), and BDF2 is not positivity preserving (for `u' = -k u` it
oscillates in sign once `k * dt` > 1/2; `k * time.dt` reaches about 1500 at `f_metabolism` 100).
No linear time integrator of order above one preserves positivity for every step size (Bolley and
Crouzeix 1978). The design therefore makes the transport of the linked fields positivity
preserving:

- **Space: algebraic flux correction** (Kuzmin) replaces SUPG for the transport: a low-order
  operator by discrete upwinding (an M-matrix: no negative values for non-negative data) plus
  antidiffusive fluxes limited so that local bounds hold (monolithic convex limiting or
  Zalesak's FCT, the builder's choice from a comparison on the manufactured cases); the sink with
  a lumped mass.
- **Time: BDF2 with a positivity fallback.** A step that would leave a negative value is redone
  with BDF1 (backward Euler, which with the low-order operator and the lumped sink keeps every
  value non-negative for any step size); the fallbacks are counted in `summary.json`.
- **Coupling:** the drive is the field's mean, non-negative by the above (and clamped at zero as
  a last guard that would have to fire never; a test asserts it does not); the correction stays
  within the element's content by the acceptance test; `give_back` keeps its safeguard.
- The flow (Darcy pressure) and fields without cells keep their discretisation unless the
  comparison shows the change pays for them too (then all transport moves, one scheme).
- Tests: the minimum of every field and cell state is non-negative in every test and example
  run, in all three regimes, on 1, 2 and 3 processes; the results page reports the minima.

Further decisions:

- **Mutable reaction coefficient.** `pde::Problem` gains a per-element reaction that changes per
  split step (the `M_(phi k)` part of the operator and Jacobian reassembled; the multigrid kept
  under the existing reuse rule, rebuilt when the operator moves by more than its factor).
- **Contract.** `study/1` `cells` gains no switch in the end state: the driven coupling is the
  coupling. During the work, `cells.coupling: "split" | "driven"` exists so that the M4 runs can
  be compared; `split` is removed once `driven` meets the goals (no compatibility kept).
- **Order of accuracy.** The scheme is exact in mass; the coupling error comes from the linear
  drive path and the sink constant over a step, small where `k / rho` is small. The order is
  measured, not promised. The iteration of step 4 converges the coefficient, and the budget of
  passes `N` trades the remainder against the cost; the results page reports the passes, the
  steps accepted without the fixed point, and the accuracy per budget.
- **Cell checkpoints.** Each path saves and restores the cell states at `t0` (engine: the state
  vectors, the integrator restarted from them, as between advances today; batched and kernel:
  copies of the state, control and counts arrays). Rejected passes are counted in `summary.json`
  (passes per split step, halvings).
- **Tests.** Mass balance exact over every output interval; non-negative fields and states; 1, 2
  and 3 processes within 1e-10 at the test settings; the browser build against native as in M4
  (`lobule_matches_native`, the Node and browser tests) on kernel/2. Manufactured cases with
  closed forms in both regimes: a linear uptake model on a straight channel of uniform flow, whose
  outlet concentration is `c_in * exp(-k L / v)` in the steady state (parallel tube, no
  diffusion), for `k L / v` from 0.1 (capacity-limited) to 10 (flow-limited), with the
  convergence in the split step and in the mesh measured; the transport's existing manufactured
  solutions and convergence rates rechecked under algebraic flux correction (rates may change
  near steep features; the changes are reported, not hidden). The M4 split-step study repeated
  with the new scheme and the three regime examples (a results page
  `docs/results/<date>-driven-coupling.md` with the goal table per regime, the passes, the
  fallbacks, the field minima, the lobule extraction ratio against the parallel-tube and
  well-stirred values, and the penetration length against the mesh size).
- **Docs.** `docs/methods/regimes.md` (new: capacity- and flow-limited uptake, the extraction
  models, the dimensionless numbers, the examples), `docs/methods/transport.md` (algebraic flux
  correction, the positivity fallback), `docs/methods/cells.md` (the split step and the exchange
  rewritten),
  `docs/contracts.md`, `docs/examples.md`, the example studies' `split_step` set to what the
  results support.

## References

- Wilkinson GR, Shand DG (1975). A physiological approach to hepatic drug clearance. Clin
  Pharmacol Ther 18(4):377-390.
- Rowland M, Benet LZ, Graham GG (1973). Clearance concepts in pharmacokinetics. J Pharmacokinet
  Biopharm 1(2):123-136.
- Pang KS, Rowland M (1977). Hepatic clearance of drugs. I. Theoretical considerations of a
  "well-stirred" model and a "parallel tube" model. J Pharmacokinet Biopharm 5(6):625-653.
- Roberts MS, Rowland M (1986). A dispersion model of hepatic elimination. J Pharmacokinet
  Biopharm 14(3):227-260.
- Bolley C, Crouzeix M (1978). Conservation de la positivite lors de la discretisation des
  problemes d'evolution paraboliques. RAIRO Anal Numer 12(3):237-245.
- Kuzmin D, Hajduk H (2023). Property-Preserving Numerical Schemes for Conservation Laws. World
  Scientific (algebraic flux correction, monolithic convex limiting).

## Order of work

1. sbmlsim-core: the driven species in the IR, the three targets, kernel/2, tests, docs; PR to
   `develop`, merged; release 0.44.0.
2. slidesim: pin 0.44.0 (native and browser), kernel/2 in `KernelCells` and the JS glue.
3. slidesim: positivity-preserving transport (algebraic flux correction, BDF2 with the BDF1
   fallback, lumped sink), the mutable per-element reaction coefficient, the transport's tests
   rechecked. Independent of 1 and 2; can run in parallel with them.
4. slidesim: the driven coupling behind `cells.coupling`, its tests, the manufactured channel
   cases.
5. slidesim: the regime examples (`f_metabolism` 1, 10, 100), the split-step study with the new
   scheme, the results page, `docs/methods/regimes.md`, the example studies' split step, `split`
   removed.

## Left to the builder

- The exact names and layouts (accumulator naming, the order of `drive` values, error messages).
- `tol` and `N` from measurements (the goals hold, the passes per split step reported).
- Whether the accumulators are reset at the start of each advance; their tolerances.
- `rateOf` and `hasOnlySubstanceUnits` on a driven species; the time derivative of the drive in
  RODAS4 (the kernel already emits `dfdt` for time-dependent rates).
- The reuse rule of the multigrid under the changing reaction, from measurements.
- Monolithic convex limiting or Zalesak's FCT, from the comparison on the manufactured cases.
- Whether the C target and the kernel share the drive code in `crates/codegen` or `crates/c`.
