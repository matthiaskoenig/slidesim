# The transport and the cells in parallel

Status: 2026-11-29, slidesim branch `feat/parallel` (from main 92c2ae7). This page grows with the
phases of the [parallel design](../superpowers/specs/2026-11-29-slidesim-parallel-design.md); its
first section is the measurement of the solver waste, phase 1, part 1.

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
these runs do not separate. The numbers change, so this is a switch of phase 1 (Task 2) with its accuracy
checks, not a measurement of its gain.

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
  included; on the finest level they do not today (see above).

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
