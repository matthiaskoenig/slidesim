# What the gadoxetate run costs, and where the cost is

Status: 2026-12-02, slidesim branch `feat/vessels-ged`. The study
`testdata/studies/vessels/vessels_10_ged.study.json`: the set of 10 vessel trees in a block of
100 x 100 x 20 mm, 553,482 tetrahedra, the transport of gadoxetate coupled to the liver model
`gdeobdtpa_liver.xml` in every element. Measured on one workstation of 20 cores and 62 GB, with
Open MPI, from a release build.

Verdict:

- **The cost is a fixed start plus a flat rate, and the two are nothing alike.** The transport of
  the 120 s run costs 377.6 s and of the 300 s run 676.6 s, so every simulated second after the
  start costs 1.66 s of wall and the start costs 178 s on top. The start is the first 5 simulated
  seconds, which is 36 s of wall per simulated second, 21 times the rate that follows.
- **The start is a transient, and the counters say so.** All 11 steps whose nonlinear solve did
  not converge, and all 17 attempts at a halved step after them, fall before t = 5 s: the counters
  stand at 11 and 17 at the first output and are still 11 and 17 at t = 300 s. The same holds for
  the 20 preconditioner builds, because what moves the multigrid shift is a step being shortened.
  Nothing recovers after the field has spread from the inflow terminals.
- **The transport is the run.** Of the 811 s of phases in the 300 s run, the transport is 83 %
  and nothing else is worth touching: the setup (the mesh and the discretization) 90.0 s once, the
  Darcy pressure 9.6 s once, the 553,482 cell models 11.4 s in all, the exchange 8.6 s and the VTU
  output 15.1 s.
- **One pair of terminals sets the Courant number, and no setting fixes it.** An arterial
  terminal of 1166.9 um at (64026, 75176, 17469) um and a venous one of 1830.1 um stand 2484 um
  apart, so the two vessels themselves overlap by 513 um and their beads by 547 um. The mesh
  carves them as one cavity which carries an arterial terminal face and a venous one with no
  tissue between them, and the 399 Pa between the two trees acts across the thin wedge of tissue
  at the waist of that cavity. 126,910 um/s runs there, 7 times the 17,426 um/s which is the
  fastest flow more than 2 mm away from the pair and 144 times the median of 881 um/s. Taken as
  the pore velocity over the element size, the Courant rate of that element is 3,739 /s against a
  median of 8 /s, and all 19 elements of the mesh above 1,000 /s are within 2 mm of the pair.
  This is a fault of the generated tree set, not of a setting, and the mesher now names it.
- **Three settings together took the start from 424 to 181 s**: 16 processes instead of 4,
  `linear_rtol` 1e-4 instead of 1e-6, and a step of 0.5 s instead of 0.1 s. The cost of all three
  together is 0.08 % in the mass of the field at t = 5 s.
- **Every run here is BDF2, and the study keeps it that way because BDF2 is better.** Two
  slidesim defects, both fixed in this branch and described below, had hidden the question for
  weeks: `solver.petsc_options` takes options without the field's prefix, so the
  `-ged_ts_bdf_order 1` this study carried reached PETSc as `-ged_ged_ts_bdf_order 1` and did
  nothing, and written correctly it made any study with cells die at the second split step. With
  both fixed, backward Euler was measured on this study for the first time, twice, bit
  reproducible: 503 linear solves against 430, 29,527 applications of the preconditioner against
  28,647, 1.51e11 flop against 1.37e11, 23 shortened attempts against 17 and 32 preconditioner
  builds against 20. BDF2 wins on every count, so the study carries no integration option.
- **The rest of the cost is the coarse grid of the preconditioner, and 85 % of that is one
  triangular solve.** `gamg` stops coarsening at 5,000 equations by default and hands the result
  to an LU per block, which is 1.61e11 of the 1.89e11 flop the preconditioner spends in a 120 s
  run. Letting it coarsen to 1,000 instead cuts the preconditioner's arithmetic by a factor of
  9.6. It is not in the study, because it buys that with 33 % more applications of the
  preconditioner, 30 % more linear solves and 2.3 times the messages, and the wall clock on this
  machine cannot tell whether the trade is worth it: the 120 s runs say it wins, the 5 s runs say
  it loses, and both differences are inside the factor of 1.6 that two identical runs here
  differ by. Every other solver setting tried was neutral or a loss.
- **The size of the elements is not a lever, and a single timing on this machine is worth little.**
  Six values of `interior_um` move the work by a factor of 2.9 with no trend, over an element
  count that moves 6 %: that is which mesh the generator happened to produce, not how fine it is.
  Two identical runs differed by a factor of 1.6 in wall clock while agreeing to the last digit on
  every PETSc counter, so configurations here are ranked by counters.

## What a whole run costs

Both rows are the study as it stands, on 16 processes, with outputs at 0, 5, 15, 30, 60 and 120 s
and, for the second, 300 s. Seconds of wall, from `phases` of `summary.json`.

| `time.end` | setup | pressure | transport | cells | exchange | output |
| --- | --- | --- | --- | --- | --- | --- |
| 120 s | 100.7 | 12.3 | 377.6 | 4.3 | 3.6 | 13.1 |
| 300 s | 90.0 | 9.6 | 676.6 | 11.4 | 8.6 | 15.1 |

Only the transport grows with the simulated time, and it grows as a straight line: 299.0 s for
the 180 simulated seconds between the two runs, which is 1.661 s per simulated second, and
178.3 s left over at the origin by both rows. A run of an hour of simulated time would therefore
cost about 100 minutes of transport, of which the start is 3 %.

The setup falls between the two rows because it is the mesher and the discretization and neither
depends on `time.end`; the 10 s between them is the spread of two runs of the same work. The
cells, the exchange and the output do grow, and they are small: the 553,482 batched cell models
took 76,341,716 steps over the 300 s run for 11.4 s of wall, 16,320 of their steps were rejected
and none failed to converge.

## The start is a transient

The field starts at the concentration its inflow holds it at, so there is no bolus and no front
at t = 0. What there is instead is the sink: the cells begin taking gadoxetate up everywhere at
once, the field falls away from its inflow value, and the flux limiter has to resolve that
against the Courant number of the waist described above, which at dt 0.5 is 1,870 for that one
element while the median element is at 4. That is the whole of the difficulty, and it is over
once the field near the terminals has settled into the shape the flow holds it in.

The mass of the field says the same thing in physical terms, in 1e12 mM*um^3:

| t (s) | 0 | 5 | 15 | 30 | 60 | 120 | 300 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mass | 14.950 | 12.703 | 10.559 | 9.632 | 9.555 | 9.856 | 10.521 |

The field loses 15 % of its mass in the first 5 s and 36 % by 30 s, turns at about 60 s as the
inflow catches up with the uptake, and is climbing again by 300 s. The cells had taken
106.94e12 mM*um^3 out of the field by then. The steps that fail are the ones on the steep part of
that curve.

This matters for every number below it, because **a benchmark run to 5 simulated seconds measures
the start and nothing else**. The table in the next section ranks configurations by what they
cost in the transient, which is the right thing to rank them by only because the transient is
where every failed step is. For the rate that follows, the configurations are much closer
together than the table suggests.

## The measurements

Every row is the same scene and the same study but for the columns, run to `time.end` 5.0 s with
outputs at 0 and 5 s, `split_step` 5.0, on 16 processes unless the column says otherwise. Every
row is BDF2, for the reason the next section gives. `transport` is `phases.transport` of
`summary.json` in seconds, `recovered` the steps whose nonlinear solve did not converge and were
taken again, `shortened` the attempts at a halved step after that, `builds` the multigrid
preconditioner builds, and `mass` the total mass of the field at t = 5 s in 1e12 mM*um^3 (it
starts at 14.9498).

| dt | `linear_rtol` | ranks | transport | recovered | shortened | builds | mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 1e-6 | 4 | 424 s | 49 | 16 | 25 | 12.6925 |
| 0.1 | 1e-6 | 16 | 316 s | 63 | 7 | 12 | 12.6932 |
| 0.25 | 1e-6 | 16 | 439 s | 28 | 50 | 50 | 12.6967 |
| 0.5 | 1e-6 | 16 | 364 s | 21 | 71 | 55 | 12.6962 |
| 1.0 | 1e-6 | 16 | 400 s | 11 | 52 | 47 | 12.6920 |
| 2.0 | 1e-6 | 16 | did not converge | | | | |
| 0.1 | 1e-4 | 16 | 353 s | 31 | 4 | 8 | 12.6910 |
| **0.5** | **1e-4** | **16** | **181, 180, 250, 289 s** | 11 | 17 | 20 | 12.7030 |
| 0.25 | 1e-4 | 16 | 515 s * | 22 | 14 | 18 | 12.6979 |
| 1.0 | 1e-4 | 16 | 283 s * | 3 | 17 | 22 | 12.6929 |
| 2.0 | 1e-4 | 16 | 271 s * | 5 | 22 | 23 | 12.7119 |

The study takes the row in bold, and that row carries **four measurements of one configuration**,
taken on four occasions: 180, 181, 250 and 289 s of transport, a factor of 1.60 between the
fastest and the slowest, while the counters beside them were 11, 17 and 20 every single time and
the mass agreed to every digit printed. That is the clearest statement in this document of what a
timing on this machine is worth, and it is why nothing here is ranked by one. Its 181 s is also
the 178 s the two long runs put at the origin, which is the check that the 5 s benchmark and the
long runs measure the same thing.

The three rows marked `*` additionally ran while a compile shared the machine, so read them as
upper bounds even against the slack above.

**Two settings earn their place and one does not.** Going from the first row to the bold one is
16 processes instead of 4, `linear_rtol` 1e-4 instead of 1e-6, and a step of 0.5 s instead of
0.1 s, and the counters show why: 49 recovered steps and 16 shortened attempts become 11 and 17.
The looser linear tolerance is the one that matters most, because `linear_rtol` sets the
nonlinear tolerances and the positivity clamp window as well as the linear solve. The step size
has an optimum rather than a trend: 0.1 s pays for more steps, 0.25 s and below recover more
often than 0.5 s does, and 1.0 s and 2.0 s are not reliably better.

## Two defects this study found, both fixed here

**`solver.petsc_options` took options without the field's prefix, and a wrong one was accepted in
silence.** `Problem::new` passes the string to `OptionsScope::new(&prefix, ...)`, which prepends
`<field id>_` itself, so a study writes `-ts_bdf_order 1` and not `-ged_ts_bdf_order 1`. This
study carried the prefixed form, which reached PETSc as `-ged_ged_ts_bdf_order 1`. Nothing
reported it. The run was bit identical to one with no options at all: `MatSolve` 28,647 calls,
`KSPSolve` 430, `PCApply` 28,647, 1.37e11 flop, 11 recovered, 17 shortened, 20 builds and the
same mass, in both.

The fix is not a check on the shape of the name, which would catch this one mistake and refuse
the options of a field whose own id is `ts` or `pc`. PETSc marks an option used where a solver
reads it, so the run now asks, at the first output after the start time where its fields have
taken their first steps, which options of `solver.petsc_options` nothing read, and ends naming
them (`OptionsScope::unused_of`). It cannot ask earlier: the levels of a multigrid
preconditioner read their options where it builds them, at the first solve. That
catches a name which carries the prefix already, a misspelt name, a name of another field, and an
option of a solver these options did not build, such as `-mg_coarse_pc_gamg_coarse_eq_limit`
under `-pc_type jacobi`. The one options string is given to every field, so an option is dead
only where no field read it. A sweep for the
original mistake found a third instance, the Courant limit of the high Peclet channel test in
`crates/slidesim/tests/driven.rs`, which had been dead for as long; the two places which
documented the prefixed form, `docs/methods/transport.md` and `docs/examples.md`, were wrong
with it.

**A study with cells could not change its time integration, and under one the integral cannot
follow it failed late and obscurely.** Written correctly, `-ts_bdf_order 1` does reach the
solver, and the run then died partway through the second split step on every process:

```
error: unsupported: the mass balance over an interval does not follow the time steps:
a stage at t = 1.5 s with the shift 2, where the history points give 3
```

`Integral` reconstructed the start of a step from the stage with the two point BDF2 coefficients
whenever two history points existed, compared the `a0` it derived against the shift the time
stepper reported, and marked itself broken when they disagreed, which under BDF of order 1 they
always do: the stepper keeps the same two history points and takes `a_2 = 0`. The order is the
stepper's, not the history's. `Integral::stage` now picks the weights whose `a_0` is the shift the
step reports, and with `a_2 = 0` every two point recurrence in it collapses exactly onto the one
point form, so the reconstruction is right for both orders and the check passes. Guarding the
check instead would have been wrong: `Problem::time_means` is what the cells are driven with, so
it has to return usable numbers, not a `null` the way `Problem::interval_balance` may.

The integral now follows order 1 as exactly as order 2, so the mass balance is reported for both:
`coupled_conservation` runs under `-ts_bdf_order 1` as well, and every term of the balance closes
to the same tolerances. That is what says the one point weights are right, where a run which
merely reaches its end does not. A time integration the integral cannot follow (`-ts_type cn`,
`-ts_bdf_order 3`) still gives no mass balance, and a study with cells under one of them now
fails at its first output with a message which says so, instead of a stage whose shift does not
match.

The consequence for this document is that **every measurement in it is BDF2**, including every
row once labelled backward Euler. Two rows of the old table differed only in that label and
produced the same counters and the same mass to every digit at 289 s against 181 s; they were the
same run twice, and that pair is now the first two of the four repeats above.

**The time integration is not what fails first.** At dt 2.0 the nonlinear residual of the
limiter falls from 5.78e7 to 1.43e7 and then repeats that value: the defect correction of the
flux limiter stalls at about a quarter of the initial residual, the Eisenstat and Walker rule
then asks the linear solve for a tolerance it cannot reach, and what the run reports is
`KSP DIVERGED_ITS` after 1000 iterations. The linear solver is the messenger. Without the cells
the same step converges in 1 to 6 iterations, which says nothing about the transport: with the
field uniform at its inflow value and no sink, nothing changes over the step and the limiter has
no work to do.

The sink of the cells is not what makes it hard either. At a blood concentration of 0.5 mM the
model takes up about 0.2 mM/min, so the sink rate is about 0.04 /s, and at dt 2.0 that is 0.08:
nowhere near stiff. What the cells do is make the solution change, which is when a Courant number
of 1,870 matters.

## How much a single timing is worth

Not much, on this machine. The same study, the same mesh, the same 16 processes, twice in the
same batch: 257.2 s of transport, and 421.6 s. The workstation has 20 cores and carried 30 other
users, a load average between 19 and 37, and a six way test suite for part of the time. Every
figure in seconds in this document therefore has a factor of 1.6 of slack in it, and no two of
them were taken against the same background.

What does not move is what PETSc counts. The base configuration run twice returned 234,406
`MatMult` calls, 2,137 `KSPSolve` calls, 41,398 `PCApply` calls and 1.89e11 flop inside the
preconditioner, identical to the last digit, while the wall clock between the two differed by
10 %. The solver takes the same path through the same arithmetic every time. So everything below
ranks configurations by the `-log_view` counters and quotes seconds only as a check.

Collecting them needs a note of its own. `-log_view` has to go on the command line after `--`:

```bash
mpiexec -n 16 ./target/release/slidesim run <study> --out <dir> -- -log_view :<file>
```

PETSc consumes that option at `PetscInitialize`, and `solver.petsc_options` of the study is only
inserted afterwards, so asking for `-log_view` there writes no file and reports no error.

## Strategies, by what they are worth

### The size of the elements is not a lever

`interior_um` sets the target edge away from the vessels. Six values, the same scene otherwise,
the same study to 120 s on 16 processes:

| `interior_um` | tetrahedra | `KSPSolve` | `PCApply` | per solve | recovered + shortened | transport | mass at 120 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4000 | 563,474 | 2,336 | 46,574 | 19.9 | 28 | 606.8 s | 9.8651 |
| 6000 | 553,482 | 2,137 | 41,398 | 19.4 | 28 | 279.7 s | 9.8556 |
| 8000 | 572,191 | 2,478 | 72,141 | 29.1 | 50 | 793.8 s | 9.8493 |
| 10000 | 544,259 | 1,994 | 25,279 | 12.7 | 9 | 200.5 s | 9.8529 |
| 14000 | 550,940 | 2,294 | 46,826 | 20.4 | 32 | 813.8 s | 9.8349 |
| 20000 | 528,895 | 2,238 | 44,710 | 20.0 | 31 | 1045.2 s | 9.7935 |

The element count moves by 6 % across the whole range, because the refinement around the vessels
sets it and the interior barely contributes. The work moves by a factor of 2.9, and not in any
direction: 8000 is the worst of the six and sits between the two best. What differs between these
runs is the particular mesh the generator produced, not its resolution, and some meshes are
simply easier to precondition than others. **Coarsening the interior does not make a run cheaper.
It re-rolls the dice.** The 2.3x that `interior_um` 10000 shows here is that one roll and will not
survive a change anywhere else in the scene.

It is not free either. The mass of the field at 120 s drifts from 9.8651 to 9.7935 over the
range, so the coarsest interior is also answering a question 0.7 % different from the finest.

### The cost is in the coarse grid of the preconditioner

The same table says where to look instead. `KSPSolve` counts vary by 24 % across every
configuration tried, so the run is not taking more steps. The iterations per linear solve vary
from 12.7 to 29.1, so it is paying for how well the preconditioner converges.

With `refinements: 0` the field solver `ged_` is a one level `mg` whose coarse solver is the
whole of `gamg`, and `gamg` stops coarsening at its default of 5,000 equations and hands the
result to block Jacobi with an LU per block. Breaking the base run's preconditioner down by event
shows what that costs:

| event | calls | time | flop |
| --- | --- | --- | --- |
| `PCApply` | 41,398 | 183.9 s | 1.89e11 |
| of which `MatSolve` | 41,398 | 79.1 s | 1.61e11 |

**85 % of all the arithmetic in the preconditioner is the triangular solve on the coarse grid**,
3.9e6 flop of it per application, 41,398 times. The fine grid operator is matrix free through
libCEED and logs no flops at all, which is why `MatMult` barely registers in this run.

So the lever is to let `gamg` coarsen further. Five settings, all on the base mesh, all to 120 s
on 16 processes:

| setting | `KSPSolve` | `PCApply` | per solve | flop in `PCApply` | `PCApply` time | transport |
| --- | --- | --- | --- | --- | --- | --- |
| base | 2,137 | 41,398 | 19.4 | 1.89e11 | 183.9 s | 279.7 s |
| `coarse_eq_limit 1000` | 2,246 | 54,331 | 24.2 | 1.97e10 | 115.6 s | 210.2 s |
| `ksp_type bcgs` | 2,312 | 42,304 | 18.3 | 1.94e11 | 281.7 s | 409.7 s |
| `gamg_threshold 0.05` | 2,271 | 47,133 | 20.8 | 1.16e11 | 433.4 s | 600.0 s |
| `gamg_threshold 0.01` | 2,146 | 52,680 | 24.5 | 6.37e10 | 399.3 s | 559.1 s |
| `mg_levels_ksp_max_it 3` | killed at 3,600 s | | | | | |

All six agree on the answer: the mass at 120 s lands between 9.8552 and 9.8563, a spread of
0.01 %.

**The coarse limit is the one setting that changes the work rather than moving it.** Coarsening
to 1,000 equations instead of 5,000 adds levels, and the coarse solve collapses: `MatSolve` falls
from 1.61e11 flop to 5.55e9 and from 79.1 s to 3.1 s, and the preconditioner's arithmetic falls
by a factor of 9.6. It buys that with communication, 735,139 `VecScatterEnd` calls against
317,188, and with 24 % more iterations. Whether the trade pays is the one thing these
measurements cannot settle: `PCApply` took 115.6 s against 183.9 s in the 120 s runs, but the
same option measured over the first 5 seconds costs more steps and more solves and came back
slower on the clock. See the last section.

The two threshold settings are the instructive failure. Both cut the preconditioner's flop count,
0.01 by a factor of 3, and both run much slower. A lower strength threshold keeps more edges, so
the coarse operators are denser and the message count roughly doubles, and the arithmetic saved
on the coarse solve is spent twice over on `MatMult` and on the network. **Flops alone do not
rank preconditioners; they rank them only at a fixed communication pattern.**

BiCGStab changes nothing because it does not change the preconditioner. It applies it twice per
iteration, so its 18.3 applications per solve are 9.1 iterations against GMRES's 19.4, a genuine
halving of the iteration count that leaves the actual work where it was.

### What is already known to lose

`adaptive: true` rebuilds the preconditioner 140 times against 20, 137 of them because the
multigrid shift went out of range, and spends 366.8 s of transport where the fixed schedule
spends 257.2 s. Both batches reproduced it.

More smoothing is worse than it looks. `mg_coarse_mg_levels_ksp_max_it 3`, passed as
`-ged_mg_coarse_mg_levels_ksp_max_it 3` on the command line after `--` (where options carry the
field's prefix), had to be killed at 3,600 s against a baseline of 335 s of wall, a factor of at
least 10. On a hierarchy this
shallow there is nothing for the extra smoothing to do.

The number of processes is a memory decision, not a speed one. Peak resident memory is 1.21 GB on
16 ranks, 2.25 GB on 8 and 4.47 GB on 4, and the counters barely move: the first batch's apparent
win for 8 ranks did not reproduce, 318.9 s then 349.3 s on identical work.

### What to do

1. **Measure `-mg_coarse_pc_gamg_coarse_eq_limit 1000` on a machine where a timing means
   something, then decide.** In `solver.petsc_options` it is written without the field's prefix,
   as above, and it does take effect there: at 5 s it takes `MatSolve` from 1.12e11 to 3.80e9
   flop and the whole preconditioner from 1.37e11 to 1.33e10, a factor of 10.3. It is the only
   setting measured here that reduces the work rather than moving it, and unlike the mesh it is a
   property of the solver and would carry to other scenes. What stops it going into the study is
   that it also takes the applications from 28,647 to 38,196, the linear solves from 430 to 561
   and the recovered steps from 11 to 15, and the two kinds of run disagree about the sum: 210.2 s
   against 253.7 and 279.7 at 120 s, and 249.3 s against 216.6 at 5 s. Every one of those
   differences is smaller than the spread between two identical runs on this workstation.
2. **Run on a machine that is not shared.** A factor of 1.6 between two identical runs is larger
   than most of the effects worth measuring, and it is the reason this document ranks by counters
   at all.
3. **Do not chase the Courant number, the time step or the mesh size** for speed. The peak Courant
   belongs to one pair of overlapping terminals and no setting touches it; the time step is
   already at the point where halving it costs more than it saves; and the size field re-rolls the
   mesh rather than reducing the work.
