# The transport and the cells in parallel

Status: 2026-11-30, slidesim branch `feat/parallel` (from main 92c2ae7). This page grows with the
phases of the parallel design (`docs/superpowers/specs/2026-11-29-slidesim-parallel-design.md`): the
measurement of the solver waste (phase 1, part 1) and its removal, the first switch of the numbers
([below](#the-estimate-removed-phase-1-switch-1)), and the flux correction on the threads, the
second switch ([below](#the-flux-correction-on-threads-phase-2-switch-2)), which changes no number,
the limited reassembly and the mat-vec on the threads
([below](#the-limited-reassembly-and-the-mat-vec-on-threads-phase-2)), which change none either, and
the vector ops on the threads, the third switch
([below](#the-vector-ops-on-threads-phase-5-switch-3)), whose reductions in fixed blocks change the
numbers in their last digits, and the MPI imbalance ([below](#the-mpi-imbalance-phase-4)): the
partition in `summary.json`, the insertion of the Jacobian on the threads, which change no number,
and Goal 5, missed on this machine; runs alike on 3 and more processes, which now give the same bits
([below](#runs-alike-on-several-processes)); and the stand-in acceptance, measured with
`scripts/bench/scaling.sh` ([below](#the-stand-in-acceptance)): the cells 4.7 times faster on 5
threads, the transport 1.75 and the stepping time 2.18 times (Goal 2 missed there), bit for bit on
every thread count; the large machine's study is the user's ([below](#the-large-machine)).

## Where the transport's 22 % comes from

Verdict: the fifth of the transport in `KSPSetUp` is **one Chebyshev eigenvalue estimate per
Newton iteration**, not the rebuilds of the multigrid. In every run of this section with the
default options (all but the preview `noamat` below) the estimates of both fields together equal
their Newton iterations exactly (1,689 of 1,689 on the lobule in the capacity-limited regime,
11,490 of 11,490 with `f_metabolism` 100), while the multigrid is built 4 to 36 times per field
and run. The cause is PETSc's `PCMG`. `multigrid.rs` sets the operators
of the finest smoother to the low-order matrix of the finest level, which is also the
preconditioner matrix of the Krylov solver. `PCSetUp_MG` treats a finest smoother whose
preconditioner matrix is the solver's as one whose operators were not set, and sets them to the
solver's own (`pc->mat`, `pc->pmat`, since `PCMG` uses the Amat by default; `-info` says "Using
outer operators to define finest grid operator"). So the finest Chebyshev smoother applies the
Newton Jacobian with the limiter's derivative, which is assembled again in every Newton
iteration, and Chebyshev estimates its eigenvalues again (10 iterations of GMRES) whenever the
state of its operator changed: at the setup of the smoother in every linear solve. The rebuilds
by the shift and sink rule, the restarts of the passes and the new sinks of the coupling account
for 0.4 to 3.9 % of the estimates.

That part of `KSPSetUp` is removable: estimates at the builds and the restores of the multigrid
alone (what the rule asks for) leave 17.8 to 21.1 % of the transport to remove, in every regime,
on the lobule and the 7 lobules. With the smoothers on the low-order matrix (`-<field>_pc_use_amat
false`, a preview only, which changes the numbers) the estimates fall to the builds and restores,
`KSPSetUp` to nothing, and the transport by 15 to 30 %, at -0.9 to +7.2 % Krylov iterations.

**Ruling (phase 1 goal):** phase 1 removes at least half of the removable part, per run of the
table [below](#kspsetup-and-the-removable-part): `KSPSetUp` at most `KSPSetUp - removable / 2`
(the column "goal"), that is **at least 10.4 % of the transport phase removed on the lobule and
8.9 % on ring1** (removable 20.8 to 21.1 % and 17.8 to 19.6 %), at 1 process. The noise-free
check beside it: the eigenvalue estimates of a run at most `(estimates + needed) / 2`, about half
of its Newton iterations (today all of them). Accuracy as the spec's phase 1 requires. Cost if
wrong: a smaller gain, as the spec says.

### Setup

- Machine: Intel Core i7-12700 (20 threads), Open MPI 4.1.6, PETSc 3.26.1
  (`deps/install/native-opt`), release build of `feat/parallel` at 9c053ec. Every run on CPUs 0-7
  at nice 10, one at a time. The machine was shared with another session building and testing
  (load average 2 to 14 over the runs, beside each timing below); the counts are free of that
  noise, the timings are the least of 2 runs.
- Studies: the three regime examples of the driven coupling
  ([driven coupling](2026-11-driven-coupling.md)), `spt_capacity`, `spt_intermediate` and
  `spt_flow` (`f_metabolism` 1, 10 and 100, split steps 120, 120 and 15 s, `time.dt` 10 s):
  - **lobule**: the generated lobule (5,902 coarse triangles, one refinement: 11,950 fine and
    3,021 coarse DOFs, 2 levels), **1 h**, as the profile of the spec;
  - **ring1**: the same studies on the 7 lobules of `ring1.scene.json` (82,508 fine and 20,692
    coarse DOFs) with the split step of `ring1_spt_batched` (60 s; 15 s for `f_metabolism` 100),
    **10 min**, as the profile of the spec.
- Counts: the builds by reason from `summary.json` (`fields.<id>.preconditioner_builds`), the
  estimates from one line of `-<field>_mg_levels_1_esteig_ksp_converged_reason` each, the
  restores of the multigrid, the restarts of BDF2, the steps and the Newton and Krylov
  iterations from `driven_run --pass-counters`, and the events and times of `-log_view`. The
  removable part: the time of `KSPSetUp` (the largest of a process) times the share of the
  estimates which the builds and restores do not need, `1 - needed / estimates`, `needed` the
  builds and restores of the multigrid.
- The preview `noamat`: the same runs with `-S_pc_use_amat false -P_pc_use_amat false`, the
  finest smoothers on the low-order matrix of their level.

### The estimates against the builds

Per regime, both fields (S and P) together, one process:

| run | Newton iterations | estimates | builds | restores | needed / estimates |
| --- | --- | --- | --- | --- | --- |
| lobule, `f_metabolism` 1 | 1,689 | 1,689 | 10 | 3 | 0.8 % |
| lobule, `f_metabolism` 10 | 4,062 | 4,062 | 51 | 8 | 1.5 % |
| lobule, `f_metabolism` 100 | 11,490 | 11,490 | 34 | 9 | 0.4 % |
| ring1, `f_metabolism` 1 | 787 | 787 | 11 | 3 | 1.8 % |
| ring1, `f_metabolism` 10 | 725 | 725 | 21 | 7 | 3.9 % |
| ring1, `f_metabolism` 100 | 2,469 | 2,469 | 17 | 9 | 1.1 % |

The builds by reason, per field (`initial`, `out_of_range`, `repeated_shift`, `sink`):

| run | S | P |
| --- | --- | --- |
| lobule, `f_metabolism` 1 | 1, 2, 3, 0 | 1, 1, 2, 0 |
| lobule, `f_metabolism` 10 | 1, 2, 3, 9 | 1, 11, 12, 12 |
| lobule, `f_metabolism` 100 | 1, 8, 0, 0 | 1, 24, 0, 0 |
| ring1, `f_metabolism` 1 | 1, 2, 3, 1 | 1, 1, 2, 0 |
| ring1, `f_metabolism` 10 | 1, 2, 3, 0 | 1, 6, 7, 1 |
| ring1, `f_metabolism` 100 | 1, 8, 0, 0 | 1, 7, 0, 0 |

The builds are few: 0.04 to 1.5 per field and split step. The sink of the cells, new at every
split step and pass, rebuilds the multigrid mostly in the intermediate regime on the lobule (21
of its 51 builds), and at most once per run elsewhere. With `f_metabolism` 100 (split steps of 15
s) no build is `repeated_shift`: every one is `out_of_range`, the diagonal (shift and sink
together) beyond the factor 2 of the built one.

### Per pass and per split step

Per pass number, over the split steps (both fields): the passes of that number, the builds, the
restores of the multigrid, the restarts of BDF2, and the Newton iterations; the lobule:

| regime | pass | passes | builds S / P | restores S / P | restarts per field | Newton S / P |
| --- | --- | --- | --- | --- | --- | --- |
| `f_metabolism` 1 | 1 | 30 | 2 / 0 | 0 / 0 | 0 | 482 / 477 |
| | 2 | 11 | 2 / 2 | 1 / 0 | 11 | 266 / 264 |
| | 3 | 3 | 2 / 2 | 1 / 1 | 3 | 99 / 101 |
| `f_metabolism` 10 | 1 | 30 | 2 / 5 | 0 / 0 | 0 | 490 / 581 |
| | 2 | 30 | 3 / 7 | 1 / 3 | 30 | 646 / 933 |
| | 3 | 26 | 10 / 24 | 2 / 2 | 26 | 571 / 841 |
| `f_metabolism` 100 | 1 | 240 | 2 / 1 | 0 / 0 | 0 | 1,174 / 2,142 |
| | 2 | 240 | 2 / 2 | 2 / 1 | 240 | 1,302 / 2,827 |
| | 3 | 228 | 4 / 21 | 2 / 2 | 228 | 1,320 / 2,700 |
| | 4 | 1 | 1 / 1 | 1 / 1 | 1 | 12 / 13 |

ring1:

| regime | pass | passes | builds S / P | restores S / P | restarts per field | Newton S / P |
| --- | --- | --- | --- | --- | --- | --- |
| `f_metabolism` 1 | 1 | 10 | 2 / 0 | 0 / 0 | 0 | 137 / 133 |
| | 2 | 10 | 3 / 2 | 1 / 0 | 10 | 189 / 185 |
| | 3 | 3 | 2 / 2 | 1 / 1 | 3 | 69 / 74 |
| `f_metabolism` 10 | 1 | 10 | 2 / 4 | 0 / 0 | 0 | 119 / 136 |
| | 2 | 8 | 2 / 6 | 1 / 2 | 8 | 142 / 146 |
| | 3 | 4 | 2 / 5 | 1 / 3 | 4 | 89 / 93 |
| `f_metabolism` 100 | 1 | 40 | 2 / 1 | 0 / 0 | 0 | 298 / 393 |
| | 2 | 40 | 2 / 2 | 2 / 1 | 40 | 404 / 472 |
| | 3 | 40 | 4 / 4 | 2 / 2 | 40 | 407 / 470 |
| | 4 | 1 | 1 / 1 | 1 / 1 | 1 | 12 / 13 |

Every pass after the first restarts BDF2 (the restore of the fields); the first pass of a split
step starts after the remainder of the step before was given back, which restarts it too (outside
the passes), so a field restarts 1.5 (capacity), 2.9 (intermediate) and 3.0 (flow) times per
split step on the lobule. The restarts build no multigrid by themselves: the shift of the first
step of backward Euler, `1 / dt`, is within the factor 2 of BDF2's `1.5 / dt`. Per split step on
the lobule a field takes 17.6, 34.4 and 5.9 steps, and the multigrid is built 0.2 / 0.13 (S / P,
capacity), 0.5 / 1.2 (intermediate) and 0.04 / 0.1 (flow) times; the restores are 0.02 to 0.17.

### KSPSetUp and the removable part

One process, the least of 2 runs (load average of that run):

| run | transport (s) | `KSPSetUp` (s) | share | removable (s) | share | goal: `KSPSetUp` at most (s) | load |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lobule, `f_metabolism` 1 | 8.20 | 1.72 | 21.0 % | 1.71 | 20.9 % | 0.87 | 7.0 |
| lobule, `f_metabolism` 10 | 19.30 | 4.13 | 21.4 % | 4.07 | 21.1 % | 2.09 | 4.2 |
| lobule, `f_metabolism` 100 | 62.52 | 13.04 | 20.9 % | 12.99 | 20.8 % | 6.54 | 4.2 |
| ring1, `f_metabolism` 1 | 33.30 | 6.50 | 19.5 % | 6.38 | 19.2 % | 3.31 | 4.0 |
| ring1, `f_metabolism` 10 | 32.88 | 6.09 | 18.5 % | 5.86 | 17.8 % | 3.16 | 3.2 |
| ring1, `f_metabolism` 100 | 108.30 | 21.50 | 19.9 % | 21.28 | 19.6 % | 10.86 | 4.3 |

The share is that of the profile of the spec (22 % on the lobule with `f_metabolism` 10 at 1 h,
21 % on ring1), and the same in every regime: the estimate costs about 1 ms on the lobule and 8
ms on ring1 per Newton iteration (10 iterations of GMRES with the orthogonalisation, `VecMDot`
3.8 s of the 13 s with `f_metabolism` 100), against solves of 1.2 to 1.7 Krylov iterations.

The preview with the smoothers on the low-order matrix:

| run | transport (s) | change | `KSPSetUp` (s) | estimates | Newton | Krylov | load |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lobule, `f_metabolism` 1 | 6.84 | -16.6 % | 0.000 | 13 | 1,700 (+0.7 %) | 2,113 (+2.4 %) | 6.2 |
| lobule, `f_metabolism` 10 | 15.58 | -19.3 % | 0.000 | 59 | 4,117 (+1.4 %) | 5,729 (+7.2 %) | 2.9 |
| lobule, `f_metabolism` 100 | 43.55 | -30.3 % | 0.001 | 43 | 11,549 (+0.5 %) | 17,545 (+0.3 %) | 2.7 |
| ring1, `f_metabolism` 1 | 28.02 | -15.9 % | 0.002 | 14 | 803 (+2.0 %) | 1,227 (+1.6 %) | 3.2 |
| ring1, `f_metabolism` 10 | 25.76 | -21.7 % | 0.002 | 28 | 733 (+1.1 %) | 1,119 (+1.2 %) | 2.0 |
| ring1, `f_metabolism` 100 | 91.86 | -15.2 % | 0.002 | 26 | 2,484 (+0.6 %) | 4,192 (-0.9 %) | 6.9 |

The estimates fall to the builds and restores exactly, and the time of the solves by about the
time of `KSPSetUp` (`KSPSolve` 28.6 to 14.3 s with `f_metabolism` 100 on the lobule); the
changes of the transport beyond that are not the estimates: the assembly of the Jacobian and
`MatSetValuesCOO`, which the preview does not change, are 26 and 31 % faster in that pair of runs
too, the noise of the shared machine (load average 4.2 against 2.7) or effects of the cache which
these runs do not separate. The numbers change, so this is a switch of phase 1 (Task 2) with its
accuracy checks, not a measurement of its gain.

### On several processes

ring1 with `f_metabolism` 10 on 2 and 4 processes (one run each, load average 9.2 and 7.9; the
coarse solver algebraic multigrid, whose own smoothers are estimated at its setups only and are
not counted here):

| processes | transport (s) | `KSPSetUp` (s) | share | estimates | Newton | builds S / P | removable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32.88 | 6.09 | 18.5 % | 725 | 725 | 6 / 15 | 17.8 % |
| 2 | 20.42 | 3.73 | 18.3 % | 877 | 877 | 6 / 15 | 17.7 % |
| 4 | 13.13 | 2.19 | 16.7 % | 872 | 872 | 6 / 15 | 16.2 % |

The builds and their reasons are those of one process (the rule decides on every process alike),
the estimates are the Newton iterations again, and they rise with the iterations of the coarse
algebraic multigrid in place of LU (725 to 877).

### What it means for phase 1

- The candidates of the spec aimed at the rebuilds (a tuned sink and shift rule, the restarts no
  longer counted as stages) can remove at most the needed part, 0.4 to 3.9 % of the estimates:
  nothing of the goal.
- The removable part is the estimate of the finest smoother at every Newton iteration. The ways
  to it: the smoothers on the low-order matrix of their level, as `multigrid.rs` intends (the
  operators set so that `PCMG` keeps them, or `-pc_use_amat false`); or the Chebyshev bounds kept
  across the Newton iterations of a build (`KSPChebyshevSetEigenvalues` from the estimate at the
  build); or a Jacobi-scaled Gershgorin bound of the level matrix. Each changes the numbers (the
  smoother or its interval), so each is measured against the reference metrics.
- `multigrid.rs` says the smoothers work on the assembled operator of each level, the finest
  included; on the finest level they do not today (see above). Phase 1 keeps the Jacobian there
  and documents it ([below](#the-estimate-removed-phase-1-switch-1)): on the low-order matrix a
  front at high Peclet numbers went below zero.

### Reproduce

```bash
# One run: the lobule in the intermediate regime for 1 h on 1 process.
PROC_CPUS=0-7 STUDY=testdata/studies/lobules/spt_intermediate.study.json END=3600 NPS=1 \
    OUT=target/bench/parallel scripts/bench/transport.sh
# The preview: the smoothers on the low-order matrix.
PROC_CPUS=0-7 STUDY=testdata/studies/lobules/spt_intermediate.study.json END=3600 NPS=1 \
    NAME=intermediate_noamat PETSC_ARGS="-S_pc_use_amat false -P_pc_use_amat false" \
    OUT=target/bench/parallel scripts/bench/transport.sh
```

ring1: the study `ring1_spt_batched.study.json` with the parameter `f_metabolism` 1, 10 or 100
and the split step 60 s (15 s for 100), 10 min, the 3 variants written by jq:

```bash
mkdir -p target/bench/parallel
for f in 1 10 100; do
    jq --arg dir "$PWD/testdata/studies/lobules" --argjson f "$f" \
        --argjson split "$([[ $f == 100 ]] && echo 15 || echo 60)" '
        .scene = "\($dir)/\(.scene)" | .cells.model = "\($dir)/\(.cells.model)"
        | .cells.parameters += [{id: "f_metabolism", value: $f}] | .cells.split_step = $split' \
        testdata/studies/lobules/ring1_spt_batched.study.json \
        >target/bench/parallel/ring1_f$f.study.json
    PROC_CPUS=0-7 STUDY=target/bench/parallel/ring1_f$f.study.json END=600 NPS=1 \
        OUT=target/bench/parallel scripts/bench/transport.sh
done
```

## The estimate removed (phase 1, switch 1)

Verdict: the smoother of the finest level keeps the Jacobian of the Newton iterations as its
operator and takes the interval of its Chebyshev polynomial from the **Gershgorin bound** of that
Jacobian at every Newton iteration, in place of the estimate. The estimates fall from one per
Newton iteration to none, `KSPSetUp` from 21 % of the transport to 0.1 to 0.3 %, and **the
transport takes 17 to 20 % less time** in every regime on the lobule and the 7 lobules, at -0.1
to +3.7 % Krylov iterations; the goals of the driven coupling move by at most 2e-9, 4e-6 of a tenth
of their margins. The goal of phase 1 is met in every run.

The bound: for the Jacobian `J` and the diagonal `d` of the low-order matrix of the finest level
(the Jacobi preconditioner of the smoother, from the preconditioner matrix of the solver), every
eigenvalue of `diag(d)^-1 J` has a real part of at most `g = max_i sum_j |J_ij| / |d_i|`
(Gershgorin's discs); the interval is `[0.5 g, 1.2 g]` with advection and `[0.1 g, 1.1 g]`
without, the factors the estimate had. It costs one pass over the matrix (`MatGetRowSumAbs`) and
one reduction per Newton iteration, where the estimate took 10 iterations of GMRES. The coarser
smoothers (with two or more refinements) keep their estimates, which run only when the multigrid
is built or put back. On the lobule (the intermediate regime, its first 4 min) the bound is 2.00
to 2.23, against an estimated largest eigenvalue of about 1.81 (the intervals `[1.0, 2.4]` to
`[1.12, 2.68]` against `[0.906, 2.175]` estimated).

### The candidates

The lobule in the intermediate regime (`f_metabolism` 10, 1 h), one process. The first rows were
run at a load average of 2 to 13 (the least of 1 to 3 runs; the number of runs in brackets), the
last at 1.2 to 3 with the default run beside it again:

| candidate | tried as | transport (s) | change | estimates | Newton | Krylov | tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default: an estimate per Newton iteration | | 21.52 (3) | | 4,062 | 4,062 | 5,343 | |
| the rebuild rule tuned | the counts | at least 21.45 | at most -0.3 % | at least 4,003 | | | not run: the builds and restores are 1.5 % of the estimates |
| SNES lagging, `-snes_lag_jacobian 2` | options | 26.69 (1) | +24 % | 2,759 | 4,120 | 5,353 | the count gate missed (2,759 against at most 2,060) |
| GMRES with Jacobi, no multigrid | `-pc_type jacobi` | 39.16 (1) | +82 % | 0 | 5,298 | 174,989 | |
| GMRES with ILU(0), no multigrid | `-pc_type ilu` | 33.96 (1) | +58 % | 0 | 5,499 | 61,851 | |
| the smoother on the low-order matrix | `-pc_use_amat false`, then code | 15.50 (3) | -28.0 % | 59 | 4,117 | 5,729 | 5 tests fail (below) |
| the interval of the estimate kept | `-mg_levels_ksp_chebyshev_eigenvalues 0.906,2.175` | 14.94 (3) | -30.6 % | 0 | 4,064 | 5,345 | a constant, not a rule |
| a Gershgorin bound, constant | the same, `1.0,2.4` | 15.20 (3) | -29.4 % | 0 | 4,082 | 5,446 | a constant, not a rule |
| default, again | | 19.31 (2) | | 4,062 | 4,062 | 5,343 | |
| **the Gershgorin bound at every Newton iteration** | code | 15.76 (2) | **-18.4 %** | 0 | 4,099 | 5,542 | all pass |

The three ways without an estimate take the same time within the noise of the machine
(14.9 to 15.8 s), and every way without multigrid is slower. What decided between them is the
tests:

- **The smoother on the low-order matrix** (`PCSetUseAmat` false, so that `PCMG` gives the finest
  smoother the preconditioner matrix of the solver, as `multigrid.rs` documented; the simplest
  change, one line) loses the antidiffusion and the consistent mass of the limited fluxes in the
  smoother and in the residual of the finest level. Its numbers in the production runs were
  fine (the preview above, +0.3 to +7.2 % Krylov iterations), but the tests failed:
  `orders_high_peclet` (the front at the cell Peclet number 1e4 went below zero by 4.5e-4, a
  step taken again with backward Euler and still negative), `sink_matches_closed_form` (a
  uniform field within 3.1e-13, beyond its 2.0e-13), `adaptive_problem_matches_jacobi` on 3
  processes (800 Krylov iterations against Jacobi's 1,572, where multigrid needs fewer than half;
  600 before), and the scenarios of `failed_steps_are_taken_again` and
  `checkpoint_after_shorter_steps_is_exact`, whose steps in shorter steps no longer happened.
- **The interval kept from an estimate at the build**, the closest to the old numbers (the
  constant interval of the estimate above: the Krylov iterations of the default to 2), needs
  either PETSc's internal estimate (it has no getter: the estimator would be solved again by us,
  or the extreme singular values read from it after Chebyshev's own solve) or an operator whose
  state PETSc does not see change (a shell around the Jacobian, with a second preconditioner
  matrix so that `PCMG` does not replace it). Its interval would also age over the steps between
  builds (up to 34 per split step), where the Jacobian changes with the limiter.
- **The Gershgorin bound** is a rule (a bound, computed for each Jacobian, never stale), costs
  less than the estimate it replaces, needs no state of PETSc's, keeps the smoother on the
  Jacobian, and passes every test: with it the adaptive steps of
  `adaptive_problem_matches_jacobi` take 578 Krylov iterations (600 with the estimate, 765 on
  the low-order matrix), and the steps of `problem_matches_jacobi_after_step_changes` 119 (132).

### The runs of phase 1

One process, the least of 2 runs (of 4 for ring1 with `f_metabolism` 1, whose first pair ran at
a load average of 5 to 7 against 2 for the default), load average 1.2 to 7.7, the default and
the bound alternating:

| run | transport (s), default | with the bound | change | `KSPSetUp` (s) | goal: at most (s) | estimates | Newton | Krylov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lobule, `f_metabolism` 1 | 8.22 | 6.61 | -19.6 % | 0.020 | 0.87 | 1,689 to 0 | 1,689 to 1,697 | 2,064 to 2,090 |
| lobule, `f_metabolism` 10 | 19.31 | 15.76 | -18.4 % | 0.051 | 2.09 | 4,062 to 0 | 4,062 to 4,099 | 5,343 to 5,542 |
| lobule, `f_metabolism` 100 | 55.16 | 44.18 | -19.9 % | 0.144 | 6.54 | 11,490 to 0 | 11,490 to 11,483 | 17,496 to 17,482 |
| ring1, `f_metabolism` 1 | 32.89 | 27.21 | -17.3 % | 0.094 | 3.31 | 787 to 0 | 787 to 787 | 1,208 to 1,227 |
| ring1, `f_metabolism` 10 | 30.97 | 25.58 | -17.4 % | 0.081 | 3.16 | 725 to 0 | 725 to 725 | 1,106 to 1,133 |
| ring1, `f_metabolism` 100 | 101.25 | 83.77 | -17.3 % | 0.287 | 10.86 | 2,469 to 0 | 2,469 to 2,483 | 4,228 to 4,283 |

**Goal 1** (the ruling above: at least 10.4 % of the transport on the lobule and 8.9 % on ring1,
`KSPSetUp` at most the goal of its run, at most `(estimates + needed) / 2` estimates): met in
every run, 18.4 to 19.9 % on the lobule and 17.3 to 17.4 % on ring1, `KSPSetUp` at most 0.29 s,
no estimate. The builds of the multigrid and their reasons are those of the default in every
run (the rule decides on the shifts and sinks, which the smoother does not change).

### Accuracy

The goals of the driven coupling ([driven coupling](2026-11-driven-coupling.md)) at the budget
of 3 passes and the split steps of the examples (120 s; 15 s with `f_metabolism` 100; 60 s on the
7 lobules), against the references of that page (`scripts/bench/split_step.sh` with `REF_RUN=0`),
the default and the bound built from the same commit:

| setup | `f_metabolism` | the largest change of a goal's measure | the narrowest margin, a tenth of it | goals |
| --- | --- | --- | --- | --- |
| lobule, 1 h | 1 | 2.8e-10 (`P_ext`) | 7.3e-04 (P given back) | met |
| lobule, 1 h | 10 | 3.1e-10 (`P_ext`) | 1.2e-05 (P given back, 9.884e-03 against 1e-2) | met |
| lobule, 1 h | 100 | 6.9e-10 (`S_ext`) | 9.5e-04 (P given back) | met |
| coarse, 4 h | 1, 10, 100 | 0 (one level: no smoother, bitwise the default) | | met |
| 7 lobules, 20 min | 1 | 2.0e-09 (`P_ext`) | 2.7e-04 (P given back) | met |

The largest change against a tenth of its margin is 3.7e-6 of it (the P given back of the
intermediate regime, -4.3e-11 of its 1.2e-5). The channel of first-order uptake, the regimes'
check of the numerics against the parallel tube (`channel_parallel_tube` and
`channel_parallel_tube_high_peclet`, `k L / v` 0.1 to 10 at refinements 2 and 3): the relative
errors of the outlet, 4.4e-7 to 5.2e-3 against the bound of 1e-2, move by at most 1.8e-10.

The extraction of the regimes (the runs `_extract`: the reference's settings, split steps of 5 s,
converged passes, outputs every 30 s over 10 min): `E` of the first 30 s (0.47, 0.81, 0.91) and
every quasi-steady `E`, `1 - exp(-CL/Q)` and `CL / (Q + CL)` of the table of the regimes are
unchanged at their digits. What moved is the clearance at the end of the first 30 s with
`f_metabolism` 100, while the cells fill: `CL` 3,946 to 4,263 um^2/s, the 10th percentile of
`v / k` 252 to 221 um (the value of the regimes page now; the mesh is 4.2 um). Those
split steps end unconverged at the cap of 100 passes in both runs (5 split steps of the run
with the default and with the bound; with `f_metabolism` 10, 4 and 3), so their state at 30 s
follows any change of the solves:
the default with the linear tolerance 0.9e-6 in place of 1e-6 gives 3,591 and 247 um. The
penetration length stays 50 times the mesh. The passes, the guarded and unconverged split
steps, the fallbacks and the minima of the fields and the cells (all 0) are those of the default
in every run. The tests of the regimes, the manufactured solutions, the high Peclet numbers and
the non-negativity of the driven coupling (`driven_non_negative` with `f_metabolism` 1, 10 and
100, on 1 and 2 processes) pass (`scripts/check.sh`).

### On several processes

ring1 with `f_metabolism` 10 on 2 and 4 processes, one run each (load average 7.4 and 7.9; the
default from the table [above](#on-several-processes), at 9.2 and 7.9):

| processes | transport (s), default | with the bound | `KSPSetUp` (s) | estimates | Newton | builds S / P |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 20.42 | 17.98 | 3.73 to 0.078 | 877 to 0 | 877 to 889 | 6 / 15 |
| 4 | 13.13 | 12.17 | 2.19 to 0.046 | 872 to 0 | 872 to 884 | 6 / 15 |

No estimate of a finest smoother is left (the coarse solver, algebraic multigrid, estimates the
eigenvalues of its own smoothers at its setups, as before), and the builds and their reasons are
those of one process. The bound costs one reduction per Newton iteration on several processes.

### Reproduce

The runs of this section: `scripts/bench/transport.sh` as [above](#reproduce), with the default
of this commit and of its parent; the candidates through `PETSC_ARGS`, for example
`PETSC_ARGS="-S_snes_lag_jacobian 2 -P_snes_lag_jacobian 2"`; the accuracy with

```bash
# The references of the driven coupling in OUT (or REF_RUN=1, about 1 h more).
STUDIES="lobule coarse" REGIMES="capacity intermediate" SPLITS=120 BUDGETS=3 REF_RUN=0 \
    EXTRACT_END=0 OUT=target/bench/phase1 scripts/bench/split_step.sh
STUDIES="lobule coarse" REGIMES=flow SPLITS=15 BUDGETS=3 REF_RUN=0 EXTRACT_END=0 \
    OUT=target/bench/phase1 scripts/bench/split_step.sh
STUDIES=lobules7 REGIMES=capacity SPLITS=60 BUDGETS=3 REF_RUN=0 EXTRACT_END=0 \
    OUT=target/bench/phase1 scripts/bench/split_step.sh
```

## The flux correction on threads (phase 2, switch 2)

Verdict: the algebraic flux correction runs on the threads of the process, node-centric, and
**changes no number**. Each edge computes its limited flux (and, for Zalesak's limiter, its raw
flux and the room of its nodes) into an array of one entry per edge, in blocks of `AFC_BLOCK`
(1024) edges, and each node gathers what its edges give it (the limited fluxes, the sums `P+`,
`P-`, `Q+`, `Q-` of Zalesak's limiter, the bounds from its neighbours) in the order of a
node-to-edge CSR made once per mesh (`NodeEdges`), in blocks of 1024 nodes. No two threads write
one entry and every sum of a node is in that fixed order, so the results do not depend on the
threads nor on the blocks. The CSR lists the edges of a node in the order of the edges, which is
the order in which the loop over the edges before it added into the node: the sums are those of
that loop bit for bit: the switch the plan expected (a new order of the sums, measured against
the reference metrics) changes nothing, and the results of the transport are those of switch 1.

### Accuracy

`scripts/bench/bitwise_vs.sh` against the parent commit (c649963), one process and one thread,
`result.zarr` byte for byte and `summary.json` without the wall times:

| study | simulated | `result.zarr` | `summary.json` |
| --- | --- | --- | --- |
| lobule, `f_metabolism` 1 (`spt_capacity`) | 1 h | identical (95 files) | identical |
| lobule, `f_metabolism` 10 (`spt_intermediate`) | 1 h | identical (95 files) | identical |
| lobule, `f_metabolism` 100 (`spt_flow`) | 1 h and 20 min | identical (95 files each) | identical |
| 7 lobules, batched cells (`ring1_spt_batched`) | 20 min | identical (91 files) | identical |
| 7 lobules, engine cells (`ring1_spt`) | 1 h | identical (91 files) | identical |

These are the setups of the goals of the driven coupling (the split steps and the budget of the
examples), so every measure of the accuracy table of switch 1
([above](#accuracy)) is unchanged to the bit, and with it the extraction of the regimes, the
passes, the fallbacks and the minima. The tests of the accuracy gates of Task 2
(`driven_non_negative` with `f_metabolism` 1, 10 and 100 on 2 processes, the regimes' parallel
tube, the manufactured-solution orders of `verification.rs`, `high_peclet`, `positivity` and
`advection`) pass with their bounds unchanged (`scripts/check.sh`). The unit test
`afc_gather_equals_scatter` compares the gathers (the fluxes of both limiters and Zalesak's sums)
with a loop over the edges which adds into both ends: equal bit for bit, which keeps the "no
change" of this switch in the suite.

### On the threads

The lobule (`spt_intermediate`, 10 min, outputs at 0, 5 and 10 min) on 1, 2, 3 and 4 threads per
process, and the 7 lobules (`ring1_spt_batched`, 10 min) on 1 and 4: `result.zarr` (95 and 91
files) and `summary.json` are identical across the threads, on one process and on two (each
process count against its own 1 thread). The tests:
`afc_bitwise_across_threads` (a grid of 6,400 nodes and 18,881 edges, 1 to 4 threads, the
bounds, the limited fluxes and their linearizations, the gathers, Zalesak's sums and the fluxes
of Zalesak's limiter as bytes)
and `afc_independent_of_block_size` (blocks of 7 against 1024), and the end-to-end
`driven_bitwise_across_threads` (the SPT lobule on 1 and 4 threads, 1 and 2 processes).

### Time

On one thread the gathers are a second pass over the nodes, which the loop over the edges did in
the same pass: on the lobule (`spt_capacity`, 4 min, one process, callgrind) the flux
correction takes 5.02e9 instructions against 4.11e9 (the edges 1.78e9 against 1.70e9 of the loop,
the limiter's rooms 1.70e9 as before, the gathers of the fluxes 0.72e9 and of the bounds 0.82e9
against 0.71e9), 2.1 % more of the whole run. On the threads the work of the edges and of the
nodes divides; the rest of the transport (PETSc's mat-vecs, vector ops and coarse solve, the
limited reassembly) stays on one thread until the next phases.

The lobule, `f_metabolism` 10, 1 h, one process, the parent and this commit alternating, the
least of 3 runs, on CPUs 0-4 at nice 10 while another job ran on CPUs 5-9 (noisy: single runs
differ by up to 20 %, and one 2-thread run took 40 s against 15 s; the scaling over 10 CPUs comes
later in the plan). The load average was 2.8 to 8.8 during the runs of the table and up to 22
during the other runs:

| binary | threads | transport (s) | change | cells (s) |
| --- | --- | --- | --- | --- |
| parent | 1 | 16.22 | | 6.45 |
| this commit | 1 | 17.58 | +8.4 % | 6.48 |
| this commit | 2 | 14.59 | -10.0 % | 3.33 |
| this commit | 4 | 13.75 | -15.2 % | 1.99 |

### Reproduce

```bash
# The accuracy: this tree against its parent, one study pair per call.
LOBULE=testdata/studies/lobules/spt_capacity.study.json \
    RING1=testdata/studies/lobules/spt_intermediate.study.json END=3600 \
    scripts/bench/bitwise_vs.sh HEAD~1
LOBULE=testdata/studies/lobules/spt_flow.study.json \
    RING1=testdata/studies/lobules/ring1_spt_batched.study.json END=1200 \
    scripts/bench/bitwise_vs.sh HEAD~1
LOBULE=testdata/studies/lobules/spt_flow.study.json \
    RING1=testdata/studies/lobules/ring1_spt.study.json END=3600 scripts/bench/bitwise_vs.sh HEAD~1
# On the threads: the same study on 1 to 4 threads, compared with diff -r.
for t in 1 2 3 4; do
    target/release/slidesim run study.json --out out_t$t --threads $t
    mpiexec -n 2 target/release/slidesim run study.json --out out_np2_t$t --threads $t
done
```

## The limited reassembly and the mat-vec on threads (phase 2)

Verdict: the values of the Jacobian of each Newton iteration and the multiply of every assembled
matrix PETSc multiplies with run on the threads of the process, and **change no number**: PETSc's
kernel sums each row in the order of its entries on these matrices, which is the order of the
threaded multiply, so no switch was needed.

- **The values of the Jacobian** (`Transport::limited_values`): the entries of the element
  matrices (`steady + shift mass`) in blocks of 9 x 1024 entries and the four entries of each edge
  in blocks of 1024 edges, each entry computed by one thread as the loop over the entries computed
  it, into a buffer the operator keeps (no allocation per Newton iteration). PETSc's insertion
  (`MatSetValuesCOO`) stays serial.
- **The multiply** (`Matrix::set_mult`): `MATOP_MULT` and `MATOP_MULT_ADD` of the `MATSEQAIJ`
  matrix, or of both `MATSEQAIJ` blocks of `MATMPIAIJ`, set with `MatSetOperation`, on the Krylov
  Jacobian, the assembled levels of the multigrid and the steady and mass terms of the residual.
  Each row is summed by one thread in blocks of 1024 rows, from zero (from `y` for `MatMultAdd`),
  the products added one by one in the order of the columns. The halo scatter of `MATMPIAIJ`, the
  coarse solve (LU, or PCGAMG's own levels), the interpolation and the restriction stay PETSc's.

### PETSc's kernel

The plan made the bitwise claim depend on the order of PETSc's SeqAIJ kernels, inode variant
included. Read in PETSc 3.26.1 and checked on the matrices:

- `MatMult_SeqAIJ` and `MatMultAdd_SeqAIJ` sum a row with `PetscSparseDensePlusDot`. Its plain
  form is a loop `sum += a[k] * x[j[k]]` from 0 (from `y[i]` for the add). The variants are the
  unrolled ones (`PETSC_KERNEL_USE_UNROLL_4`/`_2`, not configured here) and an AVX-512 one
  (`PETSC_USE_AVX512_KERNELS` is configured, but it is compiled only where the compiler targets
  AVX-512F: the optimized build's `-march=native` on this i7-12700 does not, the test build has no
  `-march` and the wasm build turns it off). With `-ffp-contract=off` neither side fuses the
  products. Compressed rows (the off-diagonal block) give the same order.
- The inode kernels (`MatMult_SeqAIJ_Inode`) sum a row in pairs, `sum += a0 x0 + a1 x1`: another
  order. PETSc takes them only where at most 80 % as many nodes as rows remain after merging rows
  of the same pattern. `-info` on the lobule and the 7 lobules, 20 s on 1 and 2 processes: every
  level matrix, the Jacobian and the terms say `Found N nodes out of N rows. Not using Inode
  routines` (P1 rows next to each other almost never share a pattern). On 2 processes the lines
  `Using Inode routines` are of two kinds. Most are of the off-diagonal blocks of our own
  `MATMPIAIJ` matrices in global columns (`41371 X 82508`, 544 entries, `Found 8586 nodes of
  41371` on the finest level of the 7 lobules; `10282 X 20692` on its coarse level, `6017 X
  11950` on the lobule): `MatSetPreallocationCOO_MPIAIJ` makes that block with
  `MatCreateSeqAIJWithArrays` (mpiaij.c:6704), and `MatSetUpMultiply_MPIAIJ` compacts its columns
  to those of the other processes (`41371 X 284`) before any product; `MatAssemblyEnd_MPIAIJ`
  then switches inodes off on it (mpiaij.c:811), and the test below finds 0 inodes in both blocks.
  The others are PCGAMG's matrices of the coarse solve (`2020 X 2020` and `2020 X 10153` on the
  7 lobules, `297 X 297` and `297 X 1470` on the lobule), which multiply through PETSc's kernels.
- `MatMult_MPIAIJ` and `MatMultAdd_MPIAIJ` call the operations of their blocks
  (`PetscUseTypeMethod(a->A, mult, ...)`, `(a->B, multadd, ...)`), so `MatSetOperation` on the
  blocks is honoured and no own scatter was needed. `MatSetValuesCOO` fills the blocks' arrays and
  keeps the blocks; `MatDuplicate` makes a matrix with PETSc's operations again.

`threaded_mat_mult_equals_petsc` pins it: on the two levels of the 7 lobules (advection,
diffusion, reaction), on 1 and 3 threads of 1 process and on 1 and 2 threads of each of 2
processes, `MatMult` and `MatMultAdd` of the threaded matrices equal PETSc's kernel on the same
matrices assembled again, with inodes as PETSc takes them and with `MAT_USE_INODES` off, bit for
bit; each block reports 0 inodes, and each product is answered by the threaded multiply once per
block. On a machine with AVX-512 and the optimized build, PETSc's own kernel sums in 8 lanes: there
the threaded multiply keeps the order of every other machine instead.

### Accuracy

`scripts/bench/bitwise_vs.sh 38a6854` (the parent of Task 6, before its review minors), one
process and one thread, `result.zarr` byte for byte and `summary.json` without the wall times:

| study | simulated | `result.zarr` | `summary.json` |
| --- | --- | --- | --- |
| lobule, `f_metabolism` 1 (`spt_capacity`) | 1 h | identical (95 files) | identical |
| lobule, `f_metabolism` 10 (`spt_intermediate`) | 1 h | identical (95 files) | identical |
| lobule, `f_metabolism` 100 (`spt_flow`) | 20 min and 1 h | identical (95 files each) | identical |
| 7 lobules, batched cells (`ring1_spt_batched`) | 20 min | identical (91 files) | identical |
| 7 lobules, engine cells (`ring1_spt`) | 1 h | identical (91 files) | identical |

So every number of the accuracy table of switch 1 is unchanged. The tests:
`threaded_mat_mult_equals_petsc` (above); `threaded_mult_equals_petsc_across_threads` (a matrix of
5,000 rows with empty rows and repeated COO entries, `MatMult`, `MatMultAdd` and `MatMultAdd` in
place, 1 and 3 threads, against PETSc's kernel); `coo_values_bitwise_unchanged` (the values of the
Jacobian and of the steady terms with a random linearization, 1 and 3 threads, against the serial
loop, as bytes); `threaded_step_keeps_petsc_on_owner` (debug builds: a step of a problem on 3
threads, the pool's threads run blocks of the multiply and the wrappers' owner check sees no
PETSc call off the owner); `transport_bitwise_across_threads` (the transport alone on the
generated lobule, 10 min, 1 to 4 threads of 1 process and 1 and 2 threads of each of 2 processes,
`result.zarr` and `summary.json`).

### On the threads

The release `slidesim` of this commit, `SLIDESIM_THREADS` 1 to 4: the lobule (`spt_intermediate`,
10 min, outputs at 0, 5 and 10 min) on 1, 2, 3 and 4 threads per process and the 7 lobules
(`ring1_spt_batched`, 10 min) on 1 and 4, on one process and on two: `result.zarr` (95 and 91
files) and `summary.json` identical to 1 thread of the same process count, every run.

### Time

On one thread the threaded code does what the serial code did (callgrind, the lobule,
`f_metabolism` 1, 4 min, one process, against 38a6854): 43.98e9 instructions against 43.91e9
(+0.14 %). The multiply 4.78e9 against PETSc's kernel 4.71e9 (+1.4 %: its rows are read through
the same arrays, without bounds checks inside a row); the values of the Jacobian with PETSc's
insertion 2.38e9 against 2.57e9 (the buffer the operator keeps saves the allocation of every
iteration); the flux correction of switch 2 after its review minors 5.33e9 against 5.24e9 (the
bounds 0.65e9 against 0.82e9 and the gather of the fluxes 0.63e9 against 0.72e9 with the other end
of each edge in the CSR, the edge pass 0.34e9 more through the one block loop of all loops). A
first version zeroed a new array of values per Newton iteration (1.1e9 of `memset`) and checked
the bounds of every entry of the multiply (2.0e9 more than PETSc): both are gone.

The lobule, `f_metabolism` 10, 1 h, one process (`mpiexec --bind-to none`: Open MPI binds a
process to one core of 2 hardware threads otherwise, which hid the 4-thread runs at first), the
parent and this commit alternating, the least of 3 runs, the events of `-log_view` of that run.
On CPUs 0-4 at nice 10 while another job ran on CPUs 5-9: 2.5 cores of the i7-12700 (CPUs 0 and 1,
2 and 3 are the hardware threads of one core each, 4 shares a core with 5), at a load average of
1.4 to 2.3; noisy (single runs differ by up to 8 %; this commit on one thread is within that of
the parent, as the instructions say):

| binary | threads | transport (s) | change | `MatMult` (s) | `MatSetValuesCOO` (s) | its share | cells (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 1 | 16.59 | | 2.98 | 1.46 | 8.8 % | 6.25 |
| this commit | 1 | 15.89 | -4.2 % | 2.97 | 1.60 | 10.1 % | 6.39 |
| this commit | 2 | 12.30 | -25.9 % | 2.07 | 1.64 | 13.4 % | 3.23 |
| this commit | 4 | 10.62 | -36.0 % | 1.61 | 1.60 | 15.1 % | 1.87 |

The 7 lobules (`ring1_spt_batched`), 10 min, one run each (the parent twice), load average 3.1 to
5.2: the transport 28.64 and 34.03 s for the parent, 30.37 s on 1 thread and 20.01 s on 4 (-30 %
against the faster parent run); `MatMult` 5.57, 6.15 and 2.93 s; `MatSetValuesCOO` 3.73, 4.81 and
4.21 s, 13 %, 16 % and 21 % of the transport; the cells 10.80, 10.96 and 2.98 s.

`MatMult` counts every matrix, the libCEED shell operators of the flow too, which stay on one
thread. **The insertion's share**: `MatSetValuesCOO`, serial, stays at 1.5 to 1.8 s on the lobule
and 3.7 to 4.8 s on the 7 lobules while the rest of the transport divides, 10 to 15 % of the
transport on the lobule and 16 to 21 % on the 7 lobules on 1 to 4 threads: above the 10 % of the
design, so phase 4 writes the owned interior rows into the AIJ arrays directly (Task 8).

### Reproduce

```bash
# The accuracy: this tree against the parent of the task, the same three calls as for switch 2.
LOBULE=testdata/studies/lobules/spt_capacity.study.json \
    RING1=testdata/studies/lobules/spt_intermediate.study.json END=3600 \
    scripts/bench/bitwise_vs.sh 38a6854
# PETSc's choice of kernel: -info of the matrices of a short run.
PETSC_OPTIONS="-info :mat" target/release/slidesim run study.json --out out | grep Inode
# The times and the insertion's share: -log_view, its events MatSetValuesCOO and MatMult, and
# summary.json's transport (mpiexec of Open MPI binds a process to a core unless told not to).
SLIDESIM_THREADS=4 PETSC_OPTIONS="-log_view :log.txt" \
    mpiexec -n 1 --bind-to none target/release/slidesim run study.json --out out
```

## The vector ops on threads (phase 5, switch 3)

Verdict: the operations of the transport's vectors run on the threads of the process, and the
third switch of the numbers is measured: the reductions are now summed in fixed blocks, more
accurately than PETSc's serial sums, and every goal of the driven coupling moves by at most
6.9e-13, 1.9e-10 of a tenth of its margin. The results are bitwise the same on 1 to 4 threads.

- **What runs on the threads** (`pde::install_vec_ops`, `Vector::set_operations` of petsc):
  dot, mdot, norm (and their local parts of `VecDotBegin`, `VecMDotBegin` and `VecNormBegin`),
  axpy, aypx, waxpy, maxpy, pointwise mult, scale, set and copy, set with `VecSetOperation` on the
  solution of the problem and the other global vectors of its equation. `VecDuplicate` and
  `VecDuplicateVecs` copy the operations and the objects composed with a vector (the kernels
  among them), so the vectors PETSc's TS, SNES, KSP and the multigrid duplicate from the solution
  have them too: `vec_duplicate_keeps_ops` counts the calls on duplicates and
  `vec_ops_tick_in_ksp_solve` during a `KSPSolve`; no own Vec type was needed.
- **The vectors PETSc makes from the matrices** (`pde::install_matrix_vec_ops`,
  `Matrix::set_vector_operations`): `MATOP_CREATE_VECS` on every matrix whose multiply runs on
  the threads (the Jacobian, the assembled levels, the steady and mass terms) makes standard
  vectors with the same kernels. These are the vectors a solver without a DM makes from its
  operator before it has a solution: `PCMG`'s residual of the finest level (made once at its
  first setup, mg.c:1194-1197, through `KSPCreateVecs` of the finest smoother, which has no DM
  and falls through to `MatCreateVecs`, iterativ.c:1768-1781) and the work vectors of that
  smoother (Chebyshev's, cheby.c:766, set up from mg.c:1227). The first version left them to
  PETSc: `MatResidual`'s `VecAYPX(r, -1, b)` at the finest size in every V-cycle ran on PETSc's
  kernel. `matrix_vecs_keep_ops` counts the calls of `MatCreateVecs`'s vectors and of the work
  vectors of a Chebyshev solver set up before it has a solution.
- **Coverage** (callgrind, the lobule, `f_metabolism` 1, 4 min, one thread): of the operations
  above, PETSc's own kernels keep 66e6 instructions (`VecAXPY_Seq` with `daxpy` 52e6,
  `VecSet_Seq` 4.9e6, `ddot` 3.4e6, `VecAYPX_Seq` 3.2e6, `VecPointwiseMult_Seq` 2.1e6), against
  about 680e6 in the parent
  (`VecAXPY_Seq` 271e6, `VecAYPX_Seq` 113e6, `ddot` 106e6, `VecPointwiseMult_Seq` 75e6,
  `dscal` 46e6, ...): what stays is on the vectors the coarse levels' smoothers take from their
  DMs, and `VecAXPY` on the local vectors of the limiter and the integral (`daxpy` 52e6 in 805
  calls, not installed). Without the matrices' vectors `VecAYPX_Seq` kept 22e6. (`VecAXPBYPCZ`,
  `VecMax` and `VecMin` are not among the operations.) The whole run is 43.50e9 instructions
  against 43.98e9.
- **The element-wise operations** compute each entry as PETSc does (`VecMAXPY` in PETSc's groups
  of up to 4 vectors, the special cases of `VecAYPX`, `VecWAXPY` and `VecScale` as theirs): their
  results are PETSc's bit for bit (`element_wise_ops_equal_petsc`).
- **The reductions** sum each block of `REDUCTION_BLOCK` (1024) entries in 8 lanes (entry `i` into
  lane `i mod 8`, the lanes added in a fixed tree) and add the sums of the blocks in their order; on
  several processes `MPI_Allreduce` adds the sums of the processes as PETSc's does (in `VecNorm` our
  2-norm sums the squares of the processes, where PETSc squares the root of each process; in the
  split `VecNormBegin`/`End` PETSc squares the root ours gives of each process, so two 2-norms of
  one vector may differ in the last digit by the path). The results depend on that constant only,
  never on the threads. Against sums correct to rounding (compensated) on vectors of 5 to 100,000
  entries over 8 decades, ours are within 0.7e-16 to 4.4e-16 of the sum of the absolute terms,
  PETSc's within 7.8e-14 at 100,000 entries (2.0e-14 at 20,037, the serial sum's error growing with
  the length); up to 5,000 entries both agree within 1e-14 (`reduction_matches_petsc_to_rounding`).
- **On the threads only where it pays**: an operation of more than 16 blocks (16,384 entries)
  hands its blocks to the pool, a smaller one runs on the calling thread (the owner, a thread of
  the pool), with the same blocks, so the same results. The lobule's vectors (12,000 entries a
  field) stay on the owner: there the operations took the same time on 1 to 4 threads.

### Accuracy

The goals of the driven coupling as for switch 1 ([above](#accuracy)): the examples' split steps
at the budget of 3 passes against the references of the driven-coupling page
(`scripts/bench/split_step.sh` with `REF_RUN=0`), the parent (ad5d9c5) and this commit:

| setup | `f_metabolism` | the largest change of a goal's measure | the narrowest margin, a tenth of it | goals |
| --- | --- | --- | --- | --- |
| lobule, 1 h | 1 | 1.6e-16 (`P_ext`) | 7.3e-04 (P given back) | met |
| lobule, 1 h | 10 | 4.3e-14 (P) | 1.2e-05 (P given back, 9.884e-03 against 1e-2, unchanged) | met |
| lobule, 1 h | 100 | 1.9e-14 (P given back) | 9.5e-04 (P given back) | met |
| coarse, 4 h | 1 | 1.9e-14 (`P_ext`) | 9.1e-04 (P given back) | met |
| coarse, 4 h | 10 | 1.2e-14 (P given back) | 7.4e-04 (Dice) | met |
| coarse, 4 h | 100 | 6.9e-13 (`P_ext`) | 9.45e-04 (P given back) | met |
| 7 lobules, 20 min | 1 | 1.1e-15 (`P_ext`) | 2.7e-04 (P given back) | met |

The largest change against a tenth of its margin is 1.9e-10 of it (`P_ext` of the coarse lobule
with `f_metabolism` 100). The vectors of the matrices (above) were measured again the same way:
every run of the table is bitwise that without them (their operations on one process are
element-wise only, which equal PETSc's). On two processes they reach one reduction more: the
coarse solve is PCGAMG there, whose eigenvalue estimate makes its vectors from the coarsest
assembled level (`MatCreateVecs`, agg.c:2110-2111), so its sums are ours. The lobule and the 7
lobules on 2 processes, 10 min, move in their last digits: the largest relative change of
`summary.json` 1.6e-12 (a storage rate of P; the advection defects, rounding residuals of
3e-11 to 8e-11, by up to 2e-11), the builds unchanged. The passes, the guarded and unconverged split
steps, the fallbacks and the minima of the fields and the cells (all 0) are those of the parent in
every run; so are the Newton iterations and the builds of the multigrid of the lobule
(`f_metabolism` 10, 1 h: 4,103 linear solves in 2,236 nonlinear ones) and of the 7 lobules (791 in
322), whose norms of S and P move in the 15th digit. The coarse lobule has one level (no smoother):
switch 1 left it bitwise, this one changes it too. The tests of the accuracy gates of Task 2
(`driven_non_negative` with `f_metabolism` 1, 10 and 100 on 2 processes, the regimes' parallel tube,
the manufactured-solution orders of `verification.rs`, `high_peclet`) pass with their bounds
unchanged (`scripts/check.sh`).

### On the threads

The release `slidesim` of this commit, `SLIDESIM_THREADS` 1 to 4: the lobule (`spt_intermediate`,
10 min, outputs at 0, 5 and 10 min) on 1, 2, 3 and 4 threads per process and the 7 lobules
(`ring1_spt_batched`, 10 min) on 1 and 4, on one process and on two: `result.zarr` (95 and 91
files) and `summary.json` identical to 1 thread of the same process count, every run. The test
`vec_ops_bitwise_across_threads` runs every operation (and their special cases) on 20,037
entries per process as bytes, on 1 to 4 threads of 1 process and 1 and 2 threads of each of 2
processes; `driven_bitwise_across_threads` and `transport_bitwise_across_threads` pass.

### Time

Callgrind (the lobule, `f_metabolism` 1, 4 min, one thread, against ad5d9c5): 43.50e9
instructions against 43.98e9 (-1.1 %). The vector kernels of Rust take more instructions than
PETSc's (the workspace builds for the x86-64 baseline, 2 lanes; PETSc's optimized build has
`-march=native`, 4) and less time: they are bound by the memory.

The lobule, `f_metabolism` 10, 1 h, and the 7 lobules (`ring1_spt_batched`), 10 min, one
process unless said (`mpiexec --bind-to none`), the parent (ad5d9c5) and this commit
alternating, the least of 3 runs (lobule) and of 2 to 4 (7 lobules), the vector events the sum
of `VecDot`, `VecMDot`, `VecNorm`, `VecAXPY`, `VecAYPX`, `VecWAXPY`, `VecMAXPY`,
`VecPointwiseMult`, `VecScale`, `VecSet` and `VecCopy` of `-log_view`. On CPUs 0-5 (3 cores)
at nice 10, on a shared machine: the load average was 2.9 to 4.4 for the lobule and 3.5 to 8 for
the 7 lobules, with bursts to 37 and 68 from other jobs whose runs are discarded; single runs
differ by up to 10 %:

| run | threads | transport (s), parent | this commit | vector events (s), parent | this commit |
| --- | --- | --- | --- | --- | --- |
| lobule | 1 | 16.75 | 16.29 | 1.28 to 1.34 | 1.13 to 1.20 |
| lobule | 2 | | 12.71 | | 1.17 to 1.23 |
| lobule | 4 | 10.90 | 10.83 | 1.39 to 1.40 | 1.24 to 1.34 |
| 7 lobules | 1 | 27.70 | 27.13 | 2.42 to 2.51 | 2.21 to 2.29 |
| 7 lobules | 4 | 19.92 | 18.86 | 2.48 to 2.75 | 1.51 to 1.76 |
| 7 lobules, 2 processes | 1 | 23.68 | 21.26 | 2.23 | 1.95 |
| 7 lobules, 2 processes | 2 | 18.97 | 19.08 | 2.09 | 1.84 |

The vector operations are 7 to 11 % of the transport here, less than the 15 to 20 % of the
design, which was measured before phases 1 and 2. On the lobule they stay on the owner (12,000
entries a field), so the threads change nothing there and the switch is one of the numbers only;
one thread is a little faster than PETSc's kernels. On the 7 lobules on one process 4 threads
take about 0.9 s off the vector events, 5 % of the transport.

### Reproduce

```bash
# The accuracy: the driven-coupling goals, once with the parent's driven_run and once with this
# commit's (DRIVEN_RUN, built with `cargo build --release -p slidesim --example driven_run`),
# each into an OUT of its own holding copies of the references (REF_RUN=0), as for switch 1.
export DRIVEN_RUN=path/to/driven_run OUT=target/bench/phase5-rev BUDGETS=3 REF_RUN=0 EXTRACT_END=0
STUDIES="lobule coarse" REGIMES="capacity intermediate" SPLITS=120 scripts/bench/split_step.sh
STUDIES="lobule coarse" REGIMES=flow SPLITS=15 scripts/bench/split_step.sh
STUDIES=lobules7 REGIMES=capacity SPLITS=60 scripts/bench/split_step.sh
# The tests of the operations: every operation as bytes across threads and processes, against
# PETSc's element-wise operations and reductions.
cargo nextest run -p pde -E 'test(/vecops::/)'
cargo nextest run -p petsc -E 'binary(threads)'
# The times: -log_view, its Vec events, and summary.json's transport.
SLIDESIM_THREADS=4 PETSC_OPTIONS="-log_view :log.txt" \
    mpiexec -n 1 --bind-to none target/release/slidesim run study.json --out out
```

## The MPI imbalance (phase 4)

Phase 4 measures where the 7 lobules lose time on several processes, and fixes what it can
without changing the numbers. `summary.json` now reports the partition of the mesh (`partition`:
the partitioner and the imbalance of the owned rows and of the halo, see `docs/contracts.md`),
and the values of the Jacobian go into its matrix on the threads (`Matrix::set_values_coo_on`),
bit for bit as `MatSetValuesCOO` writes them. No weighted partition: the work is already balanced,
and what the time shows comes from the machine. Goal 5 is missed on this machine (below).

### Setup

The 7 lobules (`ring1_spt_batched`, one refinement, 10 min, outputs at 0 and 10 min), one thread per
process (`SLIDESIM_THREADS=1`), `mpiexec --bind-to none` with each process bound by `taskset` to one
CPU: 1 process on CPU 0, 2 on CPUs 0 and 2, 4 on CPUs 0, 2, 4 and 1. CPUs 0-5 are 3 physical cores
(CPUs 2i and 2i+1 share a core), so on 4 processes processes 0 and 3 share core 0 and the others
have a core each. Nice 10, beside other jobs on the other CPUs. The least of 3 runs per
configuration, the load average of each run recorded (1.3 to 5.3, the single runs of the other
bindings at 12 to 15; none above 20, so none discarded); single runs differ by up to 20 % (the
insertion and the Jacobian are bound by the memory, which the other jobs share), so instruction
counts (callgrind, 1 min of the same study) and the counters of `-log_view` (`ascii_csv`, per
process) are the evidence, the times second.

### Where the imbalance of the scatter comes from

The scatter imbalance of the design (9.3) is the ratio of the largest to the smallest time of a
process in `VecScatterEnd` (`-log_view`). On the parent (bee5fd5):

| processes, CPUs | `VecScatterEnd` max/min | max (s) |
| --- | --- | --- |
| 2, CPUs 0 and 2 | 1.0 to 1.3 | 0.16 to 0.21 |
| 4, CPUs 0, 2, 4, 1 | 9.3 to 12.3 | 2.19 to 2.44 |
| 4, CPUs 0, 1, 2, 3 (2 cores, 2 processes each) | 1.2 | 0.41 |
| 3, CPUs 0, 2, 4 (a core each) | 1.4 | 0.39 |

(The last two single runs at a load of 12 to 15.) Per process on CPUs 0, 2, 4, 1: 0.38, 3.09,
3.25 and 0.28 s in `VecScatterEnd`. The two processes which share core 0 run slower and wait
least; the two with a core of their own wait for them. Bound symmetrically, the imbalance is 1.2
and 1.4. So the 9.3 is the machine: 4 processes on 3 cores, not the partition.

The partition is balanced. PT-Scotch distributes the mesh (`partition.partitioner` is `ptscotch`;
`ptscotch_is_used_when_built` checks it where PETSc has PT-Scotch, as `scripts/deps` builds it):

| processes | owned rows max/min | halo max/min | nonzeros of the Jacobian per process | COO entries per process | of them sent to another process |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 (none) | 572,480 | 2,554,126 | 0 |
| 2 | 1.006 | 1.0 | 285,289 and 287,191 | 1,277,016 and 1,277,393 | 3,961 and 0 (0.3 %) |
| 4 | 1.005 | 1.29 | 142,679 to 143,601 | 635,876 to 642,104 | 0 to 3,889 (up to 0.6 %) |

The multiply does the same work on every process (the flops of `MatMult` on 4 processes: 4.98,
5.00, 4.97 and 5.02e7, within 1 %), and so does the insertion (callgrind on 2 processes:
2.258e9 and 2.274e9 instructions in `MatSetValuesCOO_MPIAIJ`, 0.7 % apart). What is not balanced
is the coarse solve of PCGAMG, whose coarsest level is on process 0 alone: 0.67 s of `MatSolve`
(9.9e8 flops) on process 0 and none on the others, on 4 processes. A weighted partition would
move rows, not that solve, and cannot fix a slower core; it is not made.

### The insertion and the Jacobian on several processes

On the parent, the least of 3 runs (s; `SNESJacobianEval` includes the insertion of its values):

| processes | wall | transport | `MatSetValuesCOO` | `SNESJacobianEval` | Jacobians |
| --- | --- | --- | --- | --- | --- |
| 1 | 50.10 | 27.53 | 4.20 | 6.33 | 787 |
| 2 | 32.66 | 19.56 | 3.01 | 5.38 | 979 |
| 4 | 26.53 | 16.51 | 3.51 | 4.99 | 972 |

Two things keep them from dividing by the processes:
- **More Jacobians**: 979 and 972 against 787 on one process (+24 %), more Newton iterations with
  PCGAMG as the coarse solver in place of LU (the design's 787 to 953).
- **The memory**: the insertion is a gather of 2.5 million values in the order of the
  preallocation, 1.8 % of the instructions of the run and 15 % of the transport's time; on 2
  processes each does 61.5 % of the instructions of one (half the work per call times the 24 %
  more calls), while the time per call falls from 4.23 to 2.54 ms (2 processes) and 2.98 ms
  (4): the processes share the memory bandwidth of the machine with each other and with the other
  jobs. The entries sent to other processes are at most 0.6 % of them; the star forest which
  sends them takes 0.1 to 0.2 s of the 3 to 4 s (`SFReduceEnd`, per process, on 3 processes).

### The insertion on the threads

The insertion was 10 to 21 % of the transport on threads (phase 2, above the 10 % of the design).
`Matrix::set_values_coo_on` does what `MatSetValuesCOO` does, with the sums of the nonzeros of the
process on the threads: each nonzero (of the matrix, or of each block of `MATMPIAIJ`) is `0.0`
plus the sum of its COO entries from the left in the order of PETSc's preallocation, by one
thread in blocks of 4096 nonzeros, so the matrix is PETSc's bit for bit on any number of threads;
the entries of rows of other processes go to them through the preallocation's star forest and are
added after, as PETSc adds them, and the assembly after it is PETSc's. The order is read from
PETSc's COO structures, which PETSc does not install: the shim mirrors those of PETSc 3.26.1 and
refuses another version until they are checked again (`crates/petsc-sys/shim.c`). The limited
reassembly of the Jacobian, once per Newton iteration, uses it; the other insertions (the steady
and mass terms, the levels at a build of the multigrid) stay PETSc's.

`direct_rows_bitwise_equal_coo` compares it with `MatSetValuesCOO` as bits: 30,000 rows a
process with up to 9 entries per nonzero in a random order, rows of the other process among
them, values of either sign with zeros and -0.0, on 1, 2 and 4 threads of 1 and 2 processes (a
sum in the reverse order fails it). The 7 lobules and the lobule (`bitwise_vs.sh` against
e9678e8, 1 process): `result.zarr` and `summary.json` identical; the 7 lobules for 10 min on 1
process on 1 and 3 threads, and on 2 processes, against the parent: identical.

Callgrind (the 7 lobules, 1 min, 1 process, 1 thread): 2.76e9 instructions in the insertion of
the limited Jacobians against about 2.99e9 in PETSc's (3.77e9 of all its insertions less the
0.78e9 of the others), the run 209.39e9 against 209.61e9. A first version, its sums indexed with
bounds checks, took 4.15e9 and was 10 % slower; the sums now read the arrays unchecked, as
PETSc's loop does, under PETSc's invariants of the preallocation (checked in debug builds).

The 7 lobules, 10 min, 1 process, the parent and this commit alternating, the least of 3 runs, at
a load average of 2.4 to 3.2 (s):

| threads (CPUs) | `MatSetValuesCOO`, parent | this commit | `SNESJacobianEval`, parent | this commit | transport, parent | this commit |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (CPU 0) | 4.09 | 3.75 | 6.24 | 5.91 | 27.19 | 26.93 |
| 3 (CPUs 0, 2, 4) | 4.39 | 2.32 | 6.08 | 4.00 | 19.46 | 17.08 |

On 3 threads the insertion takes 47 % less time and the transport 12 % less; it is now 14 % of
the transport there, against 23 % before. It does not divide by the threads: the gather is bound
by the memory. On 1 thread the insertion is 8 % faster than PETSc's.

### Goal 5

On 4 processes against 1, at 1 thread each, with this commit (the least of 3 runs; 1 process at
a load of 2.4 to 3.2, 4 processes at 2.4 to 4.1):
- `MatSetValuesCOO` plus `SNESJacobianEval`: 3.46 + 4.89 = 8.35 s against 3.75 + 5.91 = 9.66 s,
  **86 %** (the parent: 8.49 against 10.53 s, 81 %), against the goal of at most 40 %. Missed: the
  24 % more Jacobians alone take the share at a perfect division by 4 to 31 %, on 3 cores whose
  memory the processes share; and the insertion on 1 process is now faster.
- The scatter imbalance: **10.2 to 12.5** on CPUs 0, 2, 4, 1 (the parent 9.3 to 12.3), against
  the goal of below 2. Missed on that binding, met on the symmetric ones (1.2 on 2 cores with 2
  processes each, 1.4 on 3 processes with a core each): the imbalance is that of the cores, not of
  the work.

On 2 processes (CPUs 0 and 2): transport 19.44 s, `MatSetValuesCOO` 2.89 s, `SNESJacobianEval`
5.27 s, `VecScatterEnd` max/min 1.1 to 1.2. Both parts of the goal are stand-ins for the large
machine (Goal 6), where each process has a core of its own and its share of the memory bandwidth.

### Runs on 3 and 4 processes differ from run to run

Two runs of one binary (the parent) on 3 or 4 processes give different `result.zarr`, in the last
digits (the norms of S and P in `summary.json` by 1e-16 to 1e-15 relative; the passes the same);
on 1 and 2 processes they are identical, every time. It is older than this phase, and not the
coarse solve of PCGAMG: with a redundant LU there (`-S_mg_coarse_pc_type redundant`) two runs on
3 processes still differ. A sum whose order depends on which process's message arrives first
fits (one receiver of two or more senders, which 2 processes never have). The source, PCGAMG's
triple products, and the fix are [below](#runs-alike-on-several-processes).

### Reproduce

```bash
# The tests: the partition, PT-Scotch, the schema, the direct write against MatSetValuesCOO.
cargo nextest run -p mesh -E \
    'test(partition_reports_partitioner_and_imbalance) | test(ptscotch_is_used_when_built)'
cargo nextest run -p contracts -E 'test(summary_schema_covers_partition)'
cargo nextest run -p petsc -E 'test(direct_rows_bitwise_equal_coo)'
# Bitwise against the parent on one process.
scripts/bench/bitwise_vs.sh e9678e8
# The times: each process bound to its CPU (rank r of Open MPI to the r-th CPU of the list),
# -log_view with its per-process CSV, summary.json's transport and partition.
mpiexec -n 4 --bind-to none -x SLIDESIM_THREADS=1 bash -c \
    'exec taskset -c $(cut -d, -f$((OMPI_COMM_WORLD_RANK + 1)) <<<0,2,4,1) "$@"' bind \
    target/release/examples/driven_run ring1.study.json --out out -- \
    -log_view :out/log_view.txt,:out/log_view.csv:ascii_csv
```

## Runs alike on several processes

Verdict: on 3 and more processes two runs of the same binary and study now give the same
`result.zarr` and `summary.json`, byte for byte. The sums which depended on the order in which
messages arrive were those of PETSc's triple products `P^T A P` in PCGAMG, the coarse solver of the
multigrid on several processes; PETSc's algorithm `allatonce` of `MatPtAP` sums them in a fixed
order. The switch changes no number on 1 and 2 processes, and on 3 and more it gives one of the
results the parent gave.

### The cause

- **Where the runs part**: ring1 (`ring1_spt`, the transport alone too), 1 thread, 3 processes:
  the solves dumped with `-<prefix>ksp_view_mat`, `_rhs` and `_solution`. The perfusion's
  operators and right-hand sides are the same in every run, its solutions now and then not; the
  transport's first right-hand side and Jacobian the same, its first solution not. So it is
  inside a linear solve, not in what goes into it.
- **Which part of the solve**: with the coarse solves of the perfusion and of every field on
  Jacobi (`-perfusion_mg_coarse_pc_type jacobi -S_mg_coarse_pc_type jacobi -P_mg_coarse_pc_type
  jacobi`) 6 runs of 6 are the same; with any of them left on PCGAMG they are not (Task 8's
  redundant LU of the S field alone left the perfusion's PCGAMG, hence its runs still differed).
  The coarsest operator PCGAMG makes from the same assembled level 0
  (`-perfusion_mg_coarse_mg_coarse_ksp_view_mat`): 4 of its 22,340 entries differ, in the last
  bit, between runs, all in its last rows.
- **Why**: PCGAMG makes each coarser operator with `MatPtAP`, whose default for `MATMPIAIJ`
  (`nonscalable`, or `scalable` for large products; mpiptap.c) adds the rows of `P^T A P` owned
  by other processes with `MatSetValues(..., ADD_VALUES)`, and their owner adds them up in
  `MatAssemblyEnd` frame by frame as `MPI_Waitsome` hands them over
  (`MatStashScatterGetMesg_BTS`, matstash.c). An entry with contributions from two or more
  other processes is summed in the order of their arrival; on 2 processes each owner has one
  sender, so the order is fixed. `allatonce` sends the remote parts through a `PetscSF` into
  places of their own (`MPI_REPLACE`) and adds them in the order of the matrix, then assembles
  with no remote entries.
- **Ruled out**: MPI's reductions (the MPI here is Open MPI 4.1.6: with `MPI_Allreduce` forced to
  its linear algorithm, `--mca coll_tuned_allreduce_algorithm 1`, runs still differ, and with
  PCGAMG off they agree with the default algorithms); the assembly of our matrices (the COO
  entries through `PetscSF` with `MPI_REPLACE`, summed in the order of the preallocation: the
  dumped operators are the same in every run); the assemblies which insert (`INSERT_VALUES`: the
  interpolation of the levels, the prolongators of PCGAMG), the flow's equilibrated fluxes and
  the cells (every run alike once the products are, below). The toggle: the fix with
  `-matptap_via nonscalable` on the command line (PETSc's default again) differs from run to run
  on 3 processes, 4 runs of 4, and without it 4 of 4 are the same. PETSc's own
  `-matstash_legacy -matstash_reproduce` is no fix: it waits for the messages in the order of
  their senders as `PetscGatherMessageLengths` received them, from `MPI_ANY_SOURCE`, so in the
  order of their arrival again.

### The fix and its measure

`petsc::set_global_reproducible_ptap` sets `-matptap_via allatonce` in the global options of a
process of several, unless the option is set already; `configure_multigrid` calls it where it
makes the coarse solver PCGAMG. The option is global (the products of PCGAMG have no options prefix) and
holds for every `MatPtAP` of a `MATMPIAIJ` matrix of the process; `MatPtAP` of a `MATSEQAIJ`
matrix knows no `allatonce` and would fail with it, so it is not set on one process.

- **The numbers**: on 1 process unchanged (the coarse solve is LU there; `bitwise_vs.sh` against
  the parent: identical). On 2 processes unchanged too: the lobule (`spt_intermediate`) and the 7
  lobules (`ring1_spt_batched`), 10 min, `result.zarr` and every number of `summary.json` the
  same as the parent's. On 3 processes the 7 lobules (`ring1_spt`, 1 min) give the bytes of one
  of the parent's runs (`result.zarr` and `summary.json` identical to it); the parent's runs
  differed from each other by up to 1.8e-12 relative in `summary.json` (a storage rate of P;
  advection defects, rounding residuals near 1e-13, by more), with the same passes and steps. So
  no goal of the driven coupling can move by more than the parent's own spread from run to run.
- **Runs alike**: the fix, 5 runs each, 1 thread: the 7 lobules (`ring1_spt`, 1 min) and the
  lobule (`spt_flow`, 2 min) on 3 and on 4 processes, every run identical to the first; the 7
  lobules on 3 processes of 2 threads identical to those of 1 thread. The tests
  `runs_on_three_processes_are_reproducible` and `runs_on_four_processes_are_reproducible` (the
  SPT model on the toy lobule, 30 s, 4 runs) failed before the fix, in `cells/P`, and pass.
- **Time**: the 7 lobules (`ring1_spt_batched`), 10 min, 4 processes on CPUs 0-5 (3 cores) at
  nice 10, the parent and the fix alternating, the least of 3 (the load 3.6 to 24.6, other jobs):
  `MatPtAPSymbolic` and `MatPtAPNumeric` (4 and 13 calls) 0.025 s against 0.068 s,
  PCSetUp (16 calls) 0.085 s against 0.131 s, the transport 15.0 s against 12.9 s (noise of the
  load). `allatonce` takes 2.8 times as long in the products, about 0.05 s a run here, 0.3 % of
  the transport.

### Reproduce

```bash
# Runs alike: the tests, 4 runs each on 3 and 4 processes.
cargo nextest run -p slidesim --test driven -E 'test(/^runs_on_[a-z]+_processes_are_reproducible$/)'
# Where the runs part: the solves and PCGAMG's coarsest operator of each run, to compare.
mpiexec -n 3 --bind-to none -x SLIDESIM_THREADS=1 target/release/slidesim run ring1.study.json \
    --out out -- -perfusion_ksp_view_solution binary:out/psol.bin \
    -perfusion_mg_coarse_mg_coarse_ksp_view_mat binary:out/pac.bin \
    -S_ksp_view_mat binary:out/smat.bin -S_ksp_view_rhs binary:out/srhs.bin
# The parent's behaviour with the fix in place: PETSc's default algorithm again.
mpiexec -n 3 ... -- -matptap_via nonscalable
```

## The stand-in acceptance

Verdict: on one process of ring1 at 5 threads against 1 (5 cores, 2 min), **the cells are 4.7
times faster (Goal 2: at least 4, met), the transport 1.75 times and the stepping time 2.18 times
(Goal 2: at least 2.5 each, missed)**: about half of the transport is PETSc's part of the solves,
on the thread of the process alone, which bounds it near 2 times on one process. The lobule is
never slower on more threads (met); whether threads or processes are faster at the same 2 to 3
cores is not established here (the order changes with the run and the load), and the results are
the same bits on every thread count. The measurements are short and
partly on 3 cores (below); Goal 2's 5-core runs, 2 x 2 against 4 x 1 and Goal 5 are left to the
larger machine (Goal 6).

### Setup

- Machine: Intel Core i7-12700 (8 two-thread P-cores, CPUs 2i and 2i+1 on core i, and 4 E-cores),
  Open MPI 4.1.6, PETSc 3.26.1 (`deps/install/native-opt`), release build of `feat/parallel` at
  c9d3107 (the code of this page's commits; the later ones change scripts and pages).
- `scripts/bench/scaling.sh`, every process bound by its rank to CPUs of its own (`taskset -cp`
  under `mpiexec --bind-to none`), one hardware thread per physical core while ranks x threads fits
  the cores, then the second hardware threads; the threads of a process share its CPUs, one per
  thread. Nice 10, each run in a scope of 8 GB without swap (`systemd-run --user --scope`).
- The machine was shared: the CPUs 6-9 the plan reserved for the 5-core runs stayed busy with
  another job (a 3D meshing study, and on 6-9 its test suite) for more than 4 h of waiting, and
  other jobs drove the load average to 270 at times. So the full study ran on the base CPUs 0-5, 3
  physical cores (`--cpus 0-5 --max-cores 6`: 1, 2 and 3 threads with a core each, 6 on the
  hyperthreads), each series started only with CPUs 0-5 idle (at least 80 %, over 2 s) and the
  machine's load average below 16. The least stepping time of 3 runs per configuration; runs whose
  1-minute load average at their end (their own processes included) was above 20 discarded and run
  again (4, all in a first series of the lobule, which was run again whole); the loads of the kept
  runs 5.3 to 16.0. Single runs differ by up to 30 % on the shared memory bus, so the counters back
  the times: the steps, linear solves, products with a matrix and flops of `-log_view` and the split
  steps, passes and cell steps of `summary.json` are the same on every thread count (ring1: 276 time
  steps, 791 linear solves, 12,425 products, 3.350e10 flops, 23 passes over 10 split steps,
  12,770,763 cell steps).
- Studies: **ring1** (`ring1_spt_batched`, the 7 lobules, 10 min) and the **lobule**
  (`spt_intermediate`, 1 h), on one process; the pre-thread build (15585d9, phase 1 done, before
  any thread) for comparison, 3 runs each on CPU 0.
- Then, cut to about an hour by ruling (the 3D work came first): ring1 for **2 min** of simulated
  time, the least of 2 runs, only the configurations of the gates. The 2 runs of Goal 2's 1 and 5
  threads agreed within 0.5 % (17.17 and 17.25 s, 7.88 and 7.89 s of stepping time); the others
  spread widely: 10 threads 7.42 and 13.26 s, 1 x 1 of the processes series 17.95 and 20.79 s, 1 x 2
  11.97 and 27.30 s, 2 x 1 10.58 and 12.44 s, 2 x 2 8.87 and 9.59 s, 3 x 1 with `allatonce` 10.52
  and 17.56 s, with `nonscalable` 9.40 and 11.29 s. Goal 2 ran on CPUs 0-9 (5 cores) in a window in
  which all of them were idle (load 3.2 to 7.0); after it CPUs 6-9 went to the 3D work, so the rest
  ran on CPUs 0-5. A 2 x 2 against 4 x 1 on 4 cores was started and stopped there after one run each
  (below).

### Goal 2 on 5 cores

Ring1, 2 min, 1 process, CPUs 0-9 (1 thread on CPU 0; 5 on CPUs 0, 2, 4, 6, 8; 10 on all), the
least of 2 runs (s); the counters the same on every thread count (72 time steps, 269 linear
solves, 4,615 products with a matrix, 1.420e10 flops):

| threads | stepping | speedup | whole run | setup | pressure | transport | speedup | exchange | cells | speedup | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 17.17 | 1.00 | 29.20 | 6.30 | 2.73 | 11.27 | 1.00 | 0.24 | 5.66 | 1.00 | 2.68 |
| 5 | 7.88 | 2.18 | 20.10 | 6.36 | 2.88 | 6.46 | 1.75 | 0.22 | 1.20 | 4.72 | 2.69 |
| 10 (hyperthreads) | 7.42 | 2.31 | 19.39 | 6.17 | 2.84 | 6.47 | 1.74 | 0.23 | 0.72 | 7.84 | 2.69 |

The serial parts of the solves, measured by `-log_view` and the same on 1, 5 and 10 threads: the
coarse LU solve (`MatSolve`, 1.11 s: 10 % of the transport on 1 thread, 17 % on 5) and the set-up
of the multigrid (`PCSetUp`, 0.92 s, larger in a 2 min run, where the first builds weigh more);
the insertion of the Jacobian (`MatSetValuesCOO`) gains 1.75 times on 5 threads. The fit to the
10 min runs below predicts 1.73 times for the transport at 5 threads; it gave 1.75.

### Ring1 and the lobule on the threads

Ring1, 1 process (s; stepping = transport + exchange + cells, whole run = wall time):

| threads (CPUs) | stepping | speedup | whole run | setup | pressure | transport | exchange | cells | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pre-thread build, 1 (0) | 46.61 | 0.87 | | 7.28 | 3.21 | 34.12 | 0.87 | 11.62 | 3.29 |
| 1 (0) | 40.77 | 1.00 | 53.48 | 6.56 | 2.58 | 29.14 | 0.71 | 10.92 | 3.07 |
| 2 (0, 2) | 27.46 | 1.48 | 45.83 | 8.44 | 6.94 | 21.16 | 0.70 | 5.61 | 2.67 |
| 3 (0, 2, 4) | 23.85 | 1.71 | 35.64 | 6.27 | 2.67 | 18.87 | 0.69 | 4.30 | 2.61 |
| 6 (0-5, hyperthreads) | 21.91 | 1.86 | 33.33 | 5.98 | 2.60 | 18.59 | 0.73 | 2.59 | 2.61 |

The lobule, 1 process:

| threads (CPUs) | stepping | speedup | whole run | setup | pressure | transport | exchange | cells | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pre-thread build, 1 (0) | 26.97 | 1.05 | | 1.07 | 0.37 | 19.94 | 0.40 | 6.63 | 0.44 |
| 1 (0) | 28.41 | 1.00 | 30.39 | 1.06 | 0.37 | 21.15 | 0.44 | 6.83 | 0.44 |
| 2 (0, 2) | 20.06 | 1.42 | 22.11 | 1.07 | 0.44 | 15.89 | 0.45 | 3.71 | 0.44 |
| 3 (0, 2, 4) | 16.44 | 1.73 | 18.43 | 1.07 | 0.38 | 13.54 | 0.41 | 2.49 | 0.43 |
| 6 (0-5, hyperthreads) | 14.03 | 2.03 | 15.99 | 1.05 | 0.37 | 12.04 | 0.41 | 1.58 | 0.43 |

- **The cells** divide by the threads: 2.5 times on 3 cores for ring1 (2.7 for the lobule), 4.2
  times on the 6 hardware threads.
- **The transport** gains 1.54 times on 3 cores and little more on the hyperthreads. Fitted to
  `T(n) = serial + parallel / n` from 1 and 3 threads, 13.7 s of ring1's 29.1 s (47 %) do not
  divide: PETSc's part of the solves, which runs on the thread of the process alone. Of it,
  measured by `-log_view` (ring1, 3 threads): the coarse LU solve (`MatSolve`, 2.6 s, the same on
  any thread count: 9 % of the transport on 1 thread, 14 % on 3), the set-up of the multigrid
  (`PCSetUp`, 1.0 s), and the steps of Krylov, Chebyshev and Newton between our kernels; the
  insertion of the Jacobian (`MatSetValuesCOO`, 2.6 s, 14 %) is on the threads but bound by the
  memory, so it gains 1.6 times. That fit gives 1.73 times at 5 threads and at most 2.1 at any
  number: **the 2.5 times of Goal 2 are out of reach of this design on one process** (below).
- **The vector operations Task 7 left to PETSc**: `VecAXPBYPCZ` (Chebyshev's update, logged as
  `VecAXPBYCZ`) takes 0.20 s on 1 thread and 0.16 to 0.19 s on 3 and 6, 0.7 to 1.0 % of the
  transport; `VecMax` and `VecMin` 0.025 s each, 0.1 %. Threading them would gain at most 1 %.
- **One thread against the build before the threads** (Task 5's 8 % of the gather pass): on ring1
  the stepping time of one thread is 13 % below the pre-thread build's (the direct insertion of
  Task 8 and the multiply of Task 6 more than make up for the gather), on the lobule 5 % above
  it (transport +6 %). So the speedups against the pre-thread build are 1.95 times (ring1, 3
  threads) and 1.64 times (the lobule).
- **The lobule on 1 to 3 (and 6) threads is never slower than on 1** (Goal 2's last clause: met);
  the benchmark row, 1 against 3 threads (4 was not possible with a core each): ring1 1.71 times,
  the lobule 1.73 times in stepping time; no slowdown.

### The serial parts

Setup (with the meshing of the lobules), the pressure solve and the output run on one thread. On
ring1 (10 min) they take 12.2 s on 1 thread and 11.2 s on 6: 23 % of the whole run on one thread,
34 % on 6; on the lobule (1 h) 1.9 s, 6 % and 12 %. They grow with the mesh, not with the simulated
time, so on these short runs they cap the whole run's speedup on 6 threads at 1.60 (ring1) and
1.90 (the lobule) against the stepping time's 1.86 and 2.03; the stepping time stays the measure
of the goals, as the spec rules.

### Processes and threads

Ring1 (10 min) on 2 and 3 processes of 1 thread each (CPUs 0, 2 and 0, 2, 4), against 2 and 3
threads of 1 process on the same cores:

| configuration | stepping (s) | transport | cells | linear solves | products with a matrix | flops |
| --- | --- | --- | --- | --- | --- | --- |
| 1 x 2 | 27.46 | 21.16 | 5.61 | 791 | 12,425 | 3.35e10 |
| 2 x 1 | 42.10 | 34.15 | 7.18 | 983 | 28,824 | 3.93e10 |
| 1 x 3 | 23.85 | 18.87 | 4.30 | 791 | 12,425 | 3.35e10 |
| 3 x 1 | 30.71 | 25.40 | 4.71 | 972 | 28,149 | 3.83e10 |

Several processes do 24 % more Newton iterations and more than twice the products (PCGAMG in
place of LU as the coarse solver, phase 4), and on these 10 min runs, at loads of 9.8 to 16, 2
processes were no faster than 1 (Task 8 measured 19.6 against 27.5 s of transport at loads of 1.3
to 5.3: the processes share the memory bus with the other jobs).

The short runs (ring1, 2 min, CPUs 0-5, the least of 2, loads 5.3 to 11.9) give the other order
at 2 cores: 2 x 1 10.58 s of stepping time against 1 x 2 11.97 s and 1 x 1 17.95 s; 2 x 2 (each
process on both hardware threads of a core of its own) 8.87 s. So which of the two is ahead at 2
and 3 cores depends on the run and the load here; neither gains much over the other.

**2 x 2 against 4 x 1** (Goal 2) needs 4 cores. On CPUs 0-7 it ran once each before those CPUs
went to the 3D work: 2 x 2 (CPUs 0, 2 and 4, 6) 8.53 s of stepping time, 4 x 1 (CPUs 0, 2, 4, 6)
9.55 s, at loads of 4.8 to 8.4. One run each cannot settle it on a machine where two runs of one
configuration differed by up to 2.3 times (1 x 2 above): **open, not established here**, the
numbers an indication only. It is for the larger machine, 3 runs each (`--ranks 2,4 --threads
1,2`).

### The bits

Ring1 (2 min, outputs at 0, 1 and 2 min) once on 1, 2, 3 and 4 threads of 1 process and of 2
processes (a script run, not in CI; on CPUs 0-5, oversubscribed where the threads are more than
the CPUs, which changes the times, not the bits): `result.zarr` (91 files) and `summary.json`
(without the times, the threads and the partition) identical to 1 thread of the same process count,
all 6 comparisons. The same held in every timed run of this section: `scaling.md`'s comparison
with the fewest threads of the process count is "same" for ring1 at 2, 3, 5, 6 and 10 threads,
the lobule at 2, 3 and 6, and 2 x 2 against 2 x 1.

### Goal 5 and the products of `allatonce`

Goal 5 needs 4 processes with a core each; with CPUs 6-9 given to the 3D work, 4 cores were never
free for the time 3 runs need, so it was not measured again. It stays as Task 8 measured and
ruled it (missed on this machine, re-measured on the larger one, Goal 6).

**The products of `allatonce`** (Task 8a's switch) on ring1, 3 processes of 1 thread (CPUs 0, 2,
4), 2 min, the least of 2 runs each at loads of 10.9 to 12.0: `MatPtAPSymbolic` and
`MatPtAPNumeric` (4 and 12 calls) take 0.099 s with `allatonce` against 0.030 s with PETSc's
`nonscalable` (`-matptap_via nonscalable`), 3.3 times as long, 0.07 s or 1.0 % of the transport
(7.75 against 6.95 s, within the noise of these runs); over 10 min (the runs of 3 x 1 above) the
products take 0.094 s of 25.4 s of transport, 0.4 %. As Task 8a found on the 7 lobules: slower
products, a negligible share.

A first try at the products on the larger mesh, rings 2 (the 19 lobules, 111,034 triangles), on 3
processes in a scope of 8 GB was ended by the kernel's out-of-memory killer as it began its
transport: rings 2 with cells takes more than 8 GB on 3 processes. The study of the large machine
needs that memory (`scaling.sh` sets no limit of its own).

### The goals

| goal | stand-in | measured here | verdict |
| --- | --- | --- | --- |
| 2, the cells | 5 threads against 1, at least 4 times | 4.72 times (ring1, 2 min, 5 cores) | met |
| 2, the transport | at least 2.5 times | 1.75 times | **missed** |
| 2, the stepping time | at least 2.5 times | 2.18 times | **missed** |
| 2, 10 threads | reported | 2.31 times (cells 7.84, transport 1.74) | reported |
| 2, 2 x 2 against 4 x 1 | 2 x 2 no slower | 8.53 against 9.55 s, one run each | **open**, not established here (one run each); for the larger machine |
| 2, the lobule on 1 to 5 threads | never slower than 1 | 1.42 to 2.03 times faster on 2, 3 and 6 threads | met (5 threads not run) |
| 3, the browser | Tasks 10 to 12 | not part of this task | open |
| 4, the bits | identical on 1 to N threads | identical on 1 to 4 (and 5, 6, 10) threads, 1 and 2 processes | met |
| 5, the insertion and the Jacobian | 4 processes at most 40 % of 1 | Task 8: 86 %; not run again (4 cores were not free) | **missed**, as Task 8 ruled |
| 5, the scatter imbalance | below 2 | Task 8: 10.2 to 12.5 on 4 processes on 3 cores, 1.2 to 1.4 bound symmetrically | **missed** on that binding |
| 6, the large machine | the user's study | the command is ready | open |

**Proposed ruling on Goal 2 (transport and stepping time):** record them as missed with these
numbers, and do not chase them on one process. About half of the transport (47 % on ring1 at
1 thread, fitted; the coarse LU solve, the set-up of the multigrid and the Krylov, Chebyshev and
Newton steps between our kernels) is PETSc's and runs on the thread of the process, so on one
process the transport cannot pass about 2.1 times, whatever the threads do. What would move it,
each a design decision of its own: processes x threads on the larger machine, where the serial
part divides by the processes (Goal 6 measures it); a threaded coarse solve (PETSc's
`MatSolve` is serial; a coarse level of more processes, or the coarse solve on threads of its
own); fewer Krylov and Chebyshev steps. The vector operations Task 7 left to PETSc
(`VecAXPBYPCZ`, `VecMax`, `VecMin`) are about 1 % and are not the bound. The cells meet their
goal, and the stepping time's 2.18 times on 5 cores is the measure the user sees.

**Proposed ruling on Task 5's 1-thread cost:** keep the gather; on ring1 one thread is now 13 %
faster than the build before the threads (Tasks 6 and 8 more than repay the gather), on the lobule
5 % slower in stepping time.

### Reproduce

```bash
L=testdata/studies/lobules
# Goal 2: ring1, 2 min, 1 process on 1, 5 and 10 threads of CPUs 0-9 (5 cores).
scripts/bench/scaling.sh --study $L/ring1_spt_batched.study.json --end 120 --ranks 1 \
    --threads 1,5,10 --max-cores 10 --cpus 0-9 --repeats 2 --max-load 20 --out scaling/goal2
# Ring1 (10 min) and the lobule (1 h) on 1, 2, 3 and 6 threads of CPUs 0-5 (3 cores).
scripts/bench/scaling.sh --study $L/ring1_spt_batched.study.json --end 600 --ranks 1 \
    --threads 1,2,3,6 --max-cores 6 --cpus 0-5 --max-load 20 --out scaling/ring1
scripts/bench/scaling.sh --study $L/spt_intermediate.study.json --end 3600 --ranks 1 \
    --threads 1,2,3,6 --max-cores 6 --cpus 0-5 --max-load 20 --out scaling/lobule
# Processes against threads; 2 x 2 against 4 x 1 needs 4 cores.
scripts/bench/scaling.sh --study $L/ring1_spt_batched.study.json --end 120 --ranks 1,2 \
    --threads 1,2 --max-cores 6 --cpus 0-5 --repeats 2 --out scaling/procs
scripts/bench/scaling.sh --study $L/ring1_spt_batched.study.json --end 120 --ranks 2,4 \
    --threads 1,2 --max-cores 4 --cpus 0-7 --repeats 3 --out scaling/2x2
# The products of PCGAMG: allatonce against PETSc's default, 3 processes.
scripts/bench/scaling.sh --study $L/ring1_spt_batched.study.json --end 120 --ranks 3 \
    --threads 1 --max-cores 6 --cpus 0-5 --repeats 2 --out scaling/ptap -- -matptap_via nonscalable
```

The bits across the threads: `slidesim run` of ring1 (2 min) with `--threads 1` to `4` under
`mpiexec -n 1` and `-n 2`, each `result.zarr` compared with `diff -r` and each `summary.json`
without `phases`, `threads`, `partition` and `cells.seconds` (as `bitwise_vs.sh` does).

## The large machine

Goal 6 is a target for a machine of 32 cores or more, which the user runs with the command of
[development](../development.md#the-scaling-study-on-a-large-machine): the lobule, ring1 and
rings 2 (the 19 lobules of two rings) for 10 min each, on 1 to 32 processes x 1 to 32 threads
within 32 cores, 3 runs each, every process bound to cores of its own. The targets: ring1 and
rings 2 reach a parallel efficiency of at least 50 % in stepping time at 32 cores, and processes x
threads is no slower than processes alone at the same cores. Their `scaling.md` tables go here,
with the re-measurement of Goal 5 (the insertion and the Jacobian on 4 and more processes, the
scatter imbalance with a core per process) and of the products of `allatonce` on the larger
meshes.

Not yet run.
