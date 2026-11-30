# Driven coupling: regimes and split steps

Status: 2026-11-29, slidesim branch `feat/driven-coupling` (Task 11 of the driven-coupling plan);
the driven runs regenerated on 2026-11-30 on `feat/lobule-3d` (65ac2c2).

Note (2026-11-30): every driven run of this page was run again on the code of `feat/lobule-3d`,
whose generated lobule takes the zonation as a P1 field (its flow through the portal walls 5931.4
instead of 5932.2 um^2/s, the inputs of the cells moved by 1e-5 to 1e-4), and sbmlsim-core 0.47.0.
Every goal keeps its verdict, and the passes, steps and fallbacks of the lobule's runs are the
same but for single counts. What moved beyond the second digit in the headline rows (budget
3, the references; the tables of [all runs](#all-runs) have every row): on the coarse lobule with
`f_metabolism` 100 the S uptake and the P given back (at 30 s 9.8e-05 and 4.3e-04 became 2.5e-05
and 2.5e-04, at 60 s 5.2e-04 and 1.9e-04 became 6.4e-04 and 3.7e-04), its passes per split step
(1.81 to 1.93 at 60 s, 2.02 to 1.95 at 120 s) and fallbacks (111 to 118 at 120 s), its halvings
(5 at 120 s and 1 in the reference became 4 at 120 s and 8 at 60 s) and its reference against
2.5 s (S uptake 4.6e-05 to 1.3e-04, P given back 6.4e-05 to 2.0e-04); the necrotic share of the
intermediate regime (0.0028 to 0.0025 on the lobule at 60 s, 0.0025 to 0.0016 on the coarse
lobule) and a necrotic share of 0.0002 (was 0) on the lobule with `f_metabolism` 100. In the
other rows more moved, mostly on the coarse lobule with `f_metabolism` 100 (its S uptake at 30 s
and budget 2 1.2e-04 to 5.9e-06, its passes per split step at 120 s and budget 1 and 2 1.85 and
1.89 to 1.78 and 1.82, its unconverged steps at 60 s and budget 1 68 to 76), and with
`f_metabolism` 10 at 30 s and budget 1 (necrotic share 0 to 0.0008, Dice 1.000 to
0.999). The wall times are of
this machine on another day (speed below). The rows of the Strang splitting are those of the
earlier runs: its binary is gone.

Verdict: the driven coupling meets every goal of the spec at a split step of **120 s in the
capacity-limited and the intermediate regime** (`f_metabolism` 1 and 10), on the lobule over 1 h and
on the coarse lobule over 4 h, with a budget of 2, 3 or converged passes: S uptake within 0.3 %, P
given back within 1 % (0.99 % in the intermediate regime on the lobule, the narrowest margin),
necrotic share within 0.004 and Dice at least 0.991, the output states `S_ext`, `P_ext` and `P`
within 3.7 % of the reference's largest value. With `f_metabolism` 100 (flow-limited while its cells
fill, then dying within 10 min) 120 s misses the output states of the product (`P_ext` 41 %, `P` 17
% on the lobule), 60 s too (15 %, 6.6 %); 30 s meets them at the edge (`P_ext` 4.9 %, and 5.4 % with
the transport step of the reference, 2 s), **15 s with a margin** (`P_ext` 1.5 %, `P` 0.9 %), and
the regime example uses 15 s. That error is the split step's: with the transport step 2 s instead of
10 s it is the same at 120 and 60 s, and the passes do not change it. The Strang splitting of
milestone 4 misses at 30 s in every regime (`P_ext` off by 4 to 80 times the reference's largest
value). On the 7 lobules (capacity-limited, the first 20 min) 120 s misses the P given back by a
little (1.1 % at 4 min) and 60 s meets every goal. The reference of 5 s is itself off by 1.6 % in
`P_ext` with `f_metabolism` 100 (against 2.5 s, coarse lobule), under which 15 s still meets the
goals and the coarse lobule's 60 s no longer does. Nothing is negative in any run (fields, cells,
drives), and the balances close.

The **speed goal, 2.3 times faster than the Strang splitting at 30 s, is met in the
capacity-limited regime only**: the driven coupling at 120 s takes 3.1 times less wall time there
(14.0 s against 43.2 s on the lobule for 1 h), 1.5 times less in the intermediate regime (30.2 s
against 45.9 s) and 1.27 times less with `f_metabolism` 100 (28.4 s against 36.2 s), where 15 s,
which its goals need, is 2.3 times slower than the Strang splitting at 30 s (83.0 s; 30 s, at the
edge of the goals, 1.5 times, 53.8 s). The cost of
the driven coupling is the transport (two thirds of the wall time): every pass steps the linked
fields over the whole split step again, and the intermediate and flow regimes take 3 passes per
split step against 1.5 in the capacity-limited one. The cells cost 1.5 to 9 times less than with the
Strang splitting (their blood is a smooth path, not a jump at every split step). The budget of
passes stays 3 (`MAX_PASSES`): as accurate as converged passes everywhere, with a margin 2 passes
do not have.

Three defects of the coupling showed in the first round of these runs and are fixed in this
branch, with tests: the amounts carried by an element lost their digits in the difference of
integrals since t = 0 (8,224 clamped drives in 1 h with `f_metabolism` 100); the cells of a
release were driven by the line of the means at the ends of a split step, so that the secant of
two passes mixed blood of different kinds and the reference on the coarse lobule found no safe
pass; and a remainder within the cells' tolerance could take more than its element held (a
product at -3e-10 mM after 2 h, which the next step refused). The numbers below are of the fixed
scheme.

## Setup

- Machine: Intel Core i7-12700 (20 threads), Open MPI 4.1.6, PETSc 3.26.1
  (`deps/install/native-opt`), release builds. Every run on 1 process at nice 10. The
  regenerated accuracy runs ran one per CPU (CPUs 6 to 9, 14, 16 and 17), several at a time
  (each setup and regime an invocation of the script of its own), load average 4 to 15; the speed
  runs on CPU 6 alone, its hyperthread idle (recorded per run in `wall.txt`). The machine was
  shared with other sessions.
- Models and setups: the three regime examples
  `testdata/studies/lobules/spt_capacity.study.json`, `spt_intermediate.study.json` and
  `spt_flow.study.json` (the batched SPT study with `f_metabolism` 1, 10 and 100,
  [regimes](../methods/regimes.md)), on the setups of milestone 4's split-step study
  ([M4 split step](2026-11-m4-split-step.md)):
  - **lobule**: the generated lobule with one refinement (5,902 cells), **1 h**, outputs every
    10 min;
  - **coarse**: the same lobule meshed coarser (walls 15 um, interior 60 um, no refinement:
    1,665 cells), **4 h**, outputs every 30 min, for the necrosis of the capacity-limited regime;
  - **lobules7**: the 7 lobules of `ring1.scene.json` (41,094 cells), the capacity-limited study
    only, the first 20 min, outputs every 4 min.
- Split steps 120, 60 and 30 s, the transport step `time.dt` 10 s (milestone 4's setting), each
  with the budgets of passes 1, 2, 3 and converged (`conv`: passes until the fixed point, up to
  100). A budget `N` accepts a split step at its fixed point or after `N` passes with its exact
  remainder, and runs up to 20 passes (`SAFE_PASSES`) where the remainder would take more than an
  element holds. The limits are set by the example `driven_run` (`slidesim run` with the limits
  of the passes, never a setting of a study).
- **Reference**: the driven coupling at split step 5 s, transport step 2 s, converged passes.
  The Strang splitting of milestone 4 at 5 s and 2 s is the sanity check of the reference, and at
  30 s the baseline of the speed (the binary of cb4a3e2, before it was removed).
- The binaries: the example `driven_run` of 65ac2c2 (`feat/lobule-3d`, sbmlsim-core 0.47.0)
  for every driven run (the earlier runs: d35558c and 32b8513, sbmlsim-core 0.45.0 and 0.46.0);
  the Strang splitting from the build of cb4a3e2, before it was removed.
- Measures (`scripts/bench/split_step.py`), at the output times after 0, the goals of the
  spec (`docs/superpowers/specs/2026-11-28-slidesim-driven-coupling-design.md`):
  - S uptake and P given back: the amount the field received from the cells since t = 0
    (`cells.exchanged`), the largest relative error over the outputs; within 1 %;
  - necrotic share (the area of the cells with `necrosis` > 0.5), its largest difference over the
    outputs, within 0.01; Dice of the necrotic cells against the reference (area weighted), the
    smallest over the outputs with necrosis, at least 0.99;
  - output states `S_ext`, `P_ext`, `P`: per output the mean over the cells of the difference
    scaled by the reference's largest value at that output, the largest over the outputs; within
    5 %;
  - the passes, halvings, guarded tries, unconverged steps, clamped drives, the fallbacks of the
    fields to backward Euler, the minima of the fields and the cell states, and the cost.

## Goals at the budget of 3 passes

The largest relative error of the S uptake and of the P given back over the outputs, the largest
difference of the necrotic share, the smallest Dice ("-": no necrosis), and the output states
(the mean over the cells of the difference scaled by the reference's largest value, at least the
cells' absolute tolerance, the largest over the outputs); the goals are 1 %, 1 %, 0.01, 0.99 and
5 %:

| setup | `f_metabolism` | split (s) | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals |
|---|---|---|---|---|---|---|---|---|---|---|
| lobule, 1 h | 1 | 120 | 7.1e-04 | 2.7e-03 | 0.0000 | - | 7.7e-04 | 5.6e-04 | 6.1e-04 | met |
| lobule, 1 h | 1 | 60 | 1.4e-04 | 2.3e-03 | 0.0000 | - | 3.2e-04 | 6.3e-04 | 4.0e-04 | met |
| lobule, 1 h | 1 | 30 | 6.8e-05 | 1.8e-03 | 0.0000 | - | 1.4e-04 | 4.7e-04 | 2.9e-04 | met |
| lobule, 1 h | 10 | 120 | 2.9e-03 | 9.9e-03 | 0.0033 | 0.991 | 2.7e-04 | 3.7e-02 | 4.6e-03 | met |
| lobule, 1 h | 10 | 60 | 2.7e-03 | 8.9e-03 | 0.0025 | 0.994 | 1.3e-04 | 1.6e-02 | 2.0e-03 | met |
| lobule, 1 h | 10 | 30 | 2.1e-03 | 7.0e-03 | 0.0022 | 0.994 | 7.8e-05 | 5.3e-03 | 1.3e-03 | met |
| lobule, 1 h | 100 | 120 | 2.2e-03 | 2.3e-03 | 0.0002 | 1.000 | 2.3e-03 | 4.1e-01 | 1.7e-01 | missed |
| lobule, 1 h | 100 | 60 | 6.0e-04 | 4.3e-04 | 0.0002 | 1.000 | 8.4e-04 | 1.5e-01 | 6.6e-02 | missed |
| lobule, 1 h | 100 | 30 | 5.7e-05 | 3.7e-04 | 0.0002 | 1.000 | 2.9e-04 | 4.9e-02 | 2.7e-02 | met |
| lobule, 1 h | 100 | 15 | 2.5e-04 | 5.1e-04 | 0.0002 | 1.000 | 8.8e-05 | 1.5e-02 | 9.2e-03 | met |
| coarse, 4 h | 1 | 120 | 9.4e-05 | 8.8e-04 | 0.0000 | 1.000 | 2.3e-05 | 5.8e-03 | 2.7e-03 | met |
| coarse, 4 h | 1 | 60 | 8.0e-05 | 7.5e-04 | 0.0000 | 1.000 | 3.0e-06 | 4.8e-03 | 2.4e-03 | met |
| coarse, 4 h | 1 | 30 | 6.5e-05 | 6.1e-04 | 0.0000 | 1.000 | 6.5e-07 | 3.9e-03 | 2.0e-03 | met |
| coarse, 4 h | 10 | 120 | 3.4e-04 | 6.0e-04 | 0.0016 | 0.998 | 2.6e-04 | 3.6e-02 | 6.7e-03 | met |
| coarse, 4 h | 10 | 60 | 3.1e-04 | 5.8e-04 | 0.0016 | 0.998 | 8.3e-05 | 2.1e-02 | 5.1e-03 | met |
| coarse, 4 h | 10 | 30 | 2.5e-04 | 4.8e-04 | 0.0016 | 0.998 | 7.5e-05 | 1.5e-02 | 4.3e-03 | met |
| coarse, 4 h | 100 | 120 | 2.1e-03 | 1.7e-03 | 0.0000 | 1.000 | 3.6e-05 | 7.1e-02 | 1.0e-01 | missed |
| coarse, 4 h | 100 | 60 | 6.4e-04 | 3.7e-04 | 0.0000 | 1.000 | 2.0e-05 | 4.0e-02 | 4.6e-02 | met |
| coarse, 4 h | 100 | 30 | 2.5e-05 | 2.5e-04 | 0.0000 | 1.000 | 1.1e-05 | 2.3e-02 | 2.3e-02 | met |
| coarse, 4 h | 100 | 15 | 1.7e-04 | 3.7e-04 | 0.0000 | 1.000 | 6.3e-06 | 1.4e-02 | 1.0e-02 | met |

The intermediate regime on the lobule meets the goals at 120 s with thin margins (P given back
0.99 % at the first output, 10 min, while the cells fill; Dice 0.991 at 20 min, the first output
with necrosis); the coarse lobule, with its
larger cells, is further inside them. With `f_metabolism` 100 the output states of the product
miss at the outputs of the necrosis wave (10 and 20 min: `P_ext` 41 % and 12 % at 120 s), and the
product of the dead cells keeps the difference of the time they died (`P` 11 % at 120 s, 2.4 % at
30 s, the same at every later output). The same runs with the transport step 2 s instead of 10 s
(the reference's) give the same numbers to two digits (`P_ext` 0.41 and 0.15 at 120 and 60 s):
the error is that of the split step, of first order there (from 120 to 30 s the error of `P`
falls by 6). At 30 s the goals hold at the edge (`P_ext` 4.9 %; 5.4 % with the transport step
2 s, so that the transport step of 10 s happens to make up some of the coupling error there); at
15 s (the split step of the example `spt_flow`) they hold with a margin (the rows of 15 s above:
2.95 and 1.66 passes per split step on the lobule and the coarse lobule).

## Budget of passes

At 120 s on the lobule (30 split steps), per regime: passes per split step, steps accepted
without the fixed point, tries which needed passes for a safe remainder, and the goals:

| budget | `f_metabolism` 1 | `f_metabolism` 10 | `f_metabolism` 100 |
| --- | --- | --- | --- |
| 1 | 1.07, 9, 1; missed (`S_ext` 8.2 %) | 1.87, 29, 25; missed (`S_ext` 6.5 %) | 2.60, 16, 30; missed |
| 2 | 1.40, 3, 1; met | 2.03, 27, 1; met (`P_ext` 4.6 %) | 2.60, 16, 18; missed |
| 3 | 1.47, 1, 0; met | 2.87, 2, 0; met (`P_ext` 3.7 %) | 3.00, 4, 0; missed |
| converged | 1.50, 0, 0; met | 2.93, 0, 0; met (`P_ext` 3.7 %) | 3.17, 0, 0; missed |

`ACCEPT_TOL` (1e-3) was not tuned, though step 2 of the task allowed it for a split step which
misses: a tighter tolerance only adds passes towards the fixed point, and three passes are already
as accurate as converged passes to a few 1e-4 of the measures, while the miss of `f_metabolism` 100
at 120 and 60 s is the same with converged passes and with the transport step of the reference (2
s): it is the error of the split step, which no tolerance of the passes reaches. Three passes are as
accurate as converged passes in every run of this study (the measures of the goals agree to a few
1e-4), leave a few steps without the fixed point (their remainder given back exactly), and need the
safety net of `SAFE_PASSES` at most once per run. Two passes leave nearly every step of the
intermediate and flow regimes without the fixed point and `P_ext` 25 % further from the reference;
one pass misses the goals in the capacity-limited regime. The default `MAX_PASSES` stays 3. The
converged passes (up to 100) reach the fixed point in at most 4 to 6 passes per split step at 120 s;
the reference at 5 s needs up to 100 in single steps of the filling (a few per run).

## Speed

Wall time of the lobule for 1 h, the least of three runs of the regeneration (CPU 6, its
hyperthread idle, load average 2 to 15; the least were at 2 to 5), the phases of `summary.json`
(s), the passes, the steps of the cells (millions) and the speed-up against the Strang splitting
at 30 s, whose rows are of the earlier measurement (the least of two runs on CPUs 0-9, load
average 1.3 to 10; its binary is gone), so the speed-ups compare two sessions of the same machine:

| `f_metabolism` | coupling | wall | transport | cells | exchange | setup, flow, output | passes | cell steps (M) | speed-up |
|---|---|---|---|---|---|---|---|---|---|
| 1 | driven, 120 s | 14.0 | 9.3 | 1.9 | 0.2 | 2.5 | 44 | 2.2 | 3.09 |
| 1 | driven, 60 s | 15.1 | 10.0 | 2.2 | 0.3 | 2.5 | 80 | 2.5 | 2.87 |
| 1 | driven, 30 s | 17.2 | 11.4 | 2.7 | 0.6 | 2.5 | 152 | 2.9 | 2.51 |
| 1 | Strang, 30 s | 43.2 | 22.5 | 17.8 | 0.2 | 2.6 | - | 22.2 | 1.00 |
| 10 | driven, 120 s | 30.2 | 20.8 | 6.4 | 0.3 | 2.6 | 86 | 7.1 | 1.52 |
| 10 | driven, 60 s | 39.0 | 26.6 | 9.1 | 0.5 | 2.7 | 167 | 9.6 | 1.18 |
| 10 | driven, 30 s | 48.5 | 31.2 | 13.5 | 0.8 | 2.7 | 324 | 13.5 | 0.95 |
| 10 | Strang, 30 s | 45.9 | 24.5 | 18.6 | 0.2 | 2.5 | - | 22.8 | 1.00 |
| 100 | driven, 120 s | 28.4 | 19.7 | 5.7 | 0.3 | 2.6 | 90 | 7.0 | 1.27 |
| 100 | driven, 60 s | 38.5 | 26.9 | 8.5 | 0.5 | 2.5 | 181 | 10.2 | 0.94 |
| 100 | driven, 30 s | 53.8 | 37.0 | 13.3 | 1.0 | 2.4 | 358 | 15.3 | 0.67 |
| 100 | driven, 15 s (2 runs) | 83.0 | 57.1 | 21.3 | 1.9 | 2.5 | 708 | 23.7 | 0.44 |
| 100 | Strang, 30 s | 36.2 | 24.6 | 8.8 | 0.2 | 2.5 | - | 10.9 | 1.00 |

- **The transport is the cost of the driven coupling.** A pass steps the linked fields over the
  whole split step (12 transport steps at 120 s), and every pass after the first again; at 3
  passes per split step (intermediate, `f_metabolism` 100) the transport takes 2.9 times the
  steps of the Strang splitting at 30 s (1,032 against 360 steps of each linked field in 1 h) and
  21 of its 30 s. Per transport step it is cheaper than the Strang splitting (20.8 s for 1,032
  steps against 24.5 s for 360): no restart of BDF2 every 30 s and no backward Euler retake of the
  product (the Strang splitting took 360 of them, one per split step).
- **The cells cost 1.5 to 9 times less** (1.9 s against 17.8 s capacity-limited, 6.4 s against
  18.6 s intermediate): their blood is the smooth path of the field, not a jump at every split
  step that starts each advance with a transient (2.2 against 22 million cell steps in the
  capacity-limited regime).
- The 2.3 times of the goal (from milestone 4's measurement of the Strang splitting at 120 s
  against 30 s) needs passes per split step near 1, as in the capacity-limited regime (1.5). Ways
  to fewer transport steps per pass, not measured here: a second and third pass over only the
  elements away from their fixed point, or the transport of a pass after the first from the
  solution of the pass before (a Newton step on the coefficients).

## Regimes of the examples

The extraction of the lobule and the penetration length ([regimes](../methods/regimes.md) for
the definitions), from the reference's settings with outputs every 30 s over the first 10 min
(the runs `_extract`) and every 10 min over the hour:

| `f_metabolism` | \(E\), 0 to 30 s | \(E\), quasi-steady | \(1 - e^{-CL/Q}\) | \(CL / (Q + CL)\) | \(v / k\) 10th percentile | cells with \(v / k\) below the mesh |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.47 | 0.0024 (from 20 min) | 0.0024 | 0.0024 | 7,400 um | none |
| 10 | 0.81 | 0.024 (from 3 min) | 0.024 | 0.024 | 7,400 um | none |
| 100 | 0.91 | 0.25 (1.5 to 2 min; the cells die after) | 0.24 | 0.21 | 650 um (229 um in the first 30 s) | none |

The 10th percentile of the first 30 s with `f_metabolism` 100 follows any change of the solves
(the split steps of the filling end unconverged at the cap of passes): 230 um on `feat/lobule-3d`
(the P1 zonation), 221 um with the solver settings of [the parallel plan](2026-11-parallel.md) on
the zonation before it, 229 um with both (the merge of the two, 2026-11-30; `E` 0.913, `CL` 4,220
um^2/s at 30 s).

The SPT model saturates (its import is reversible, `SIM_Km_S` 0.5 mM against 5 mM in the blood):
once the cells are filled, the clearance is that of the conversion, and the extraction is low
(1 and 10) or intermediate (100) and proportional to `f_metabolism`. The extraction is high only
while the cells fill (the first 30 s to a minute); at `f_metabolism` 100 the cells are 73 %
necrotic at 5 min and 99 % at 1 h. So the spec's flow-limited regime (`k tau` about 9, `E` near
1) is not reached as a steady state by these examples; its numerics are covered by the channel
of first-order uptake (`channel_parallel_tube_high_peclet`: the outlet within 1 % of the parallel
tube for `k L / v` 0.1 to 10 at split steps of 120 s). Where both organ models apply (low and
intermediate extraction) the lobule follows them; at 25 % it is the parallel tube's 0.24, not the
well-stirred 0.21. The penetration length is far above the size of the mesh (4.2 um for the
fields, 8.4 um for the cells) in every cell and regime.

## Non-negativity and balances

In every run of this study (74 runs, 6 references, 3 runs of the extraction): the smallest value
of the fields `S` and `P` and of every cell state at every output is 0 (not below), and the drive
was never clamped (`clamped_drives` 0). The positivity of the fields added nothing but 2.4e-19
mM*um^2 of the product in the four runs at 120 s on the coarse lobule with `f_metabolism` 100
(rounding, against 1.8e6 mM*um^2 given back). Steps of the transport taken again with backward
Euler (a value of BDF2 below zero): none on the lobule at budgets of 2 or more passes (1 of the
product at a budget of 1, at 120 and at 60 s), 1 of the product on the coarse lobule at a budget
of 1 (at 120 and at 60 s, capacity-limited), and 118 of the product in 4 h on the coarse lobule
with `f_metabolism` 100 at 120 s (130 at a budget of 1; none at 60 and 30 s); the Strang
splitting at 30 s took 360 per hour on the lobule. Halvings: none on the lobule; on the coarse
lobule with `f_metabolism` 100, 4 at 120 s and 8 at 60 s, where a remainder would have taken
more than its element held, none in the reference.

## The reference, checked

The Strang splitting at 5 s and 2 s against the driven reference (the same split and transport
steps): S uptake within 0.16 % (`f_metabolism` 1), 0.52 % (10) and 0.21 % (100) on the lobule,
0.04 to 0.16 % on the coarse lobule; necrotic share within 0.003, Dice at least 0.997. The P given
back and the output states of the product differ by 0.2 to 3.4 % and 50 % to 13 times: the
pile-up of the Strang splitting's half step without transport, which milestone 4 described
([M4 split step](2026-11-m4-split-step.md), item 2 of its recommendation), also at 5 s. The
necrotic share of the coarse reference with `f_metabolism` 1 is 0.156 at 3 h and 0.338 at 4 h, as
milestone 4's reference. These comparisons were made against the reference of the driven
coupling before its regeneration (the Strang splitting's binary is gone); the regenerated
reference differs from it by the moves listed in the note at the top.

The reference itself, against the driven coupling at 2.5 s (transport step 2 s, converged
passes), on the coarse lobule over 4 h:

| `f_metabolism` | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.2e-06 | 8.3e-05 | 0.0000 | 1.000 | 4.4e-08 | 9.2e-04 | 5.0e-04 |
| 100 | 1.3e-04 | 2.0e-04 | 0.0000 | 1.000 | 5.1e-06 | 1.6e-02 | 5.8e-03 |

With `f_metabolism` 1 the reference is exact to 1e-4 of the goals' measures or better. With
`f_metabolism` 100 it carries an error of its own in the output state of the product, `P_ext`
1.6 % (a third of the goal of 5 %), so the margins of that regime against the reference of 5 s
are wider than against the exact solution: against the reference of 2.5 s the coarse lobule's
60 s misses (`P_ext` 5.6 %, `P` 5.2 %, where against 5 s it meets with 4.0 % and 4.6 %), 30 s meets
(3.9 %, 2.9 %) and 15 s, the split step of `spt_flow`, meets with a margin (3.0 %, 1.6 %); at
120 s with `f_metabolism` 1 nothing moves (`P_ext` 0.66 %). The lobule (1 h) was not checked
against a reference of 2.5 s.

## Known limits

- **Models with events or algebraic rules cannot run coupled.** The coupling repeats the cells'
  advances from checkpoints; the engine path cannot take back what events change (their triggers,
  the parameters they assign) or the memory of algebraic rules, and refuses such models
  (`CellsError::Unrestorable`); the batched and kernel paths refuse them anyway. With the Strang
  splitting removed, no path runs them. The follow-up is a snapshot and restore of the state of
  sbmlsim-core's `Stepper` (a release of sbmlsim-core), after which the engine path takes them
  again.
- The regimes of the examples are those of the SPT model (saturable), not a sustained
  flow-limited one (above).
- The evaluation is at outputs every 10 min (1 h) and 30 min (4 h). The production runs (24 h on
  the production mesh and on slides) were not run here.

## Seven lobules

The 7 lobules of `ring1.scene.json` (one refinement, 41,094 cells), the capacity-limited study
(`f_metabolism` 1, the regime of `ring1_spt*.study.json`), over the first 20 min (milestone 4's
worst case of the coupling there: the substrate front entering), outputs every 4 min, budget 3,
against the driven reference at 5 s and 2 s (the setup `lobules7` of the script):

| split (s) | S uptake | P given back | S_ext | P_ext | P | goals | passes / step | wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 120 | 8.9e-03 | 1.1e-02 | 1.2e-02 | 2.1e-02 | 1.3e-02 | missed (P given back) | 2.30 | 128 |
| 60 | 2.6e-03 | 7.4e-03 | 4.4e-03 | 1.9e-03 | 3.4e-03 | met | 2.00 | 127 |
| 30 | 3.1e-04 | 5.4e-03 | 1.4e-03 | 1.5e-03 | 9.0e-04 | met | 1.80 | 144 |
| 5 (reference) | | | | | | | 1.41 | 595 |

No cell is necrotic within the 20 min. The largest errors are those of the first output (4 min): at
120 s the S uptake is off by 0.89 % and the P given back by 1.1 % there, 0.16 % and 0.35 % at 8 min;
at 60 s 0.26 % and 0.74 % at 4 min. Milestone 4's Strang splitting at 30 s was off in the S uptake
by 13 % at 5 min and 1.7 % at 15 min against its 10 s run. So the 7 lobules need 60 s where the
single lobule takes 120 s; the wall times are of a loaded machine (load average 6 to 13) and not a
speed measure.

## Recommendation

1. The regime examples use what their results support: `spt_capacity` and `spt_intermediate`
   `split_step` 120 s, `spt_flow` 15 s (30 s meets the goals only at their edge), all with
   `time.dt` 10 s as measured.
2. The other SPT examples of the generated lobule (`spt`, `spt_batched`, `spt_quick`, `f_metabolism`
   1) move from 30 s to 120 s with `time.dt` 10 s (the capacity-limited results on the same lobule);
   those of the 7 lobules (`ring1_spt`, `ring1_spt_batched`) to 60 s with `time.dt` 10 s (their own
   run, below: 120 s misses the P given back while the substrate front enters; measured over the
   first 20 min only, while the studies run 24 h, so the hours of the necrosis on the 7 lobules are
   not covered). The browser-agreement fixture `spt_1h` keeps 30 s and `time.dt` 15 s, the slide
   fields 30 s (not measured here).
3. `MAX_PASSES` stays 3, `ACCEPT_TOL` 1e-3, `SAFE_PASSES` 20.
4. The speed of the intermediate and flow regimes is a matter of the passes over the transport;
   whether to accept it or to work on fewer transport steps per pass is a decision for later.

## All runs

The budget `conv` is up to 100 passes; "Strang" the Strang splitting of milestone 4 (5 s with the
transport step 2 s), its rows from the earlier runs, against the reference before the
regeneration. Wall times of these runs are of the accuracy study (one process per CPU, several
runs at a time on a shared machine, load average 4 to 15), not the speed measurement.

### Lobule, 1 h, `f_metabolism` 1

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 5.7e-03 | 1.9e-03 | 0.0000 | - | 8.2e-02 | 3.8e-02 | 4.6e-04 | missed | 1.07 | 9 | 1 | 17 |
| 120 | 2 | 7.5e-04 | 2.7e-03 | 0.0000 | - | 7.8e-04 | 5.7e-04 | 6.1e-04 | met | 1.40 | 3 | 1 | 20 |
| 120 | 3 | 7.1e-04 | 2.7e-03 | 0.0000 | - | 7.7e-04 | 5.6e-04 | 6.1e-04 | met | 1.47 | 1 | 0 | 20 |
| 120 | conv | 7.0e-04 | 2.7e-03 | 0.0000 | - | 7.7e-04 | 5.6e-04 | 6.1e-04 | met | 1.50 | 0 | 0 | 21 |
| 60 | 1 | 1.0e-03 | 1.8e-03 | 0.0000 | - | 1.4e-02 | 8.0e-03 | 4.6e-04 | met | 1.03 | 16 | 1 | 19 |
| 60 | 2 | 1.5e-04 | 2.3e-03 | 0.0000 | - | 3.2e-04 | 6.3e-04 | 4.0e-04 | met | 1.30 | 3 | 1 | 24 |
| 60 | 3 | 1.4e-04 | 2.3e-03 | 0.0000 | - | 3.2e-04 | 6.3e-04 | 4.0e-04 | met | 1.33 | 1 | 0 | 30 |
| 60 | conv | 1.4e-04 | 2.3e-03 | 0.0000 | - | 3.2e-04 | 6.3e-04 | 4.0e-04 | met | 1.35 | 0 | 0 | 30 |
| 30 | 1 | 2.2e-04 | 1.5e-03 | 0.0000 | - | 2.6e-03 | 1.6e-03 | 3.2e-04 | met | 1.02 | 26 | 1 | 29 |
| 30 | 2 | 6.8e-05 | 1.8e-03 | 0.0000 | - | 1.4e-04 | 4.7e-04 | 2.9e-04 | met | 1.23 | 4 | 1 | 29 |
| 30 | 3 | 6.8e-05 | 1.8e-03 | 0.0000 | - | 1.4e-04 | 4.7e-04 | 2.9e-04 | met | 1.27 | 1 | 0 | 26 |
| 30 | conv | 6.8e-05 | 1.8e-03 | 0.0000 | - | 1.4e-04 | 4.7e-04 | 2.9e-04 | met | 1.30 | 0 | 0 | 29 |
| 30 | Strang | 5.1e-02 | 2.8e-01 | 0.0000 | - | 3.4e-02 | 4.3e+00 | 2.9e+00 | missed | 0.00 | 0 | 0 | 45 |
| 5 | Strang | 1.6e-03 | 2.8e-02 | 0.0000 | - | 9.5e-04 | 5.2e-01 | 3.0e-01 | missed | 0.00 | 0 | 0 | 244 |

### Lobule, 1 h, `f_metabolism` 10

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 5.3e-03 | 9.0e-03 | 0.0025 | 0.994 | 6.5e-02 | 4.6e-02 | 4.7e-03 | missed | 1.87 | 29 | 25 | 35 |
| 120 | 2 | 2.9e-03 | 9.9e-03 | 0.0033 | 0.991 | 7.7e-04 | 4.6e-02 | 4.6e-03 | met | 2.03 | 27 | 1 | 36 |
| 120 | 3 | 2.9e-03 | 9.9e-03 | 0.0033 | 0.991 | 2.7e-04 | 3.7e-02 | 4.6e-03 | met | 2.87 | 2 | 0 | 48 |
| 120 | conv | 2.9e-03 | 9.9e-03 | 0.0033 | 0.991 | 2.7e-04 | 3.7e-02 | 4.6e-03 | met | 2.93 | 0 | 0 | 62 |
| 60 | 1 | 1.9e-03 | 7.6e-03 | 0.0022 | 0.994 | 5.4e-03 | 1.6e-02 | 2.1e-03 | met | 1.83 | 58 | 49 | 56 |
| 60 | 2 | 2.7e-03 | 8.9e-03 | 0.0025 | 0.994 | 5.2e-04 | 1.6e-02 | 2.0e-03 | met | 1.95 | 50 | 1 | 47 |
| 60 | 3 | 2.7e-03 | 8.9e-03 | 0.0025 | 0.994 | 1.3e-04 | 1.6e-02 | 2.0e-03 | met | 2.78 | 2 | 0 | 63 |
| 60 | conv | 2.7e-03 | 8.9e-03 | 0.0025 | 0.994 | 1.3e-04 | 1.6e-02 | 2.0e-03 | met | 2.83 | 0 | 0 | 65 |
| 30 | 1 | 1.5e-03 | 5.0e-03 | 0.0019 | 0.995 | 6.5e-04 | 5.4e-03 | 1.2e-03 | met | 1.81 | 107 | 96 | 62 |
| 30 | 2 | 2.1e-03 | 7.0e-03 | 0.0022 | 0.994 | 5.2e-04 | 5.1e-03 | 1.3e-03 | met | 1.90 | 97 | 1 | 61 |
| 30 | 3 | 2.1e-03 | 7.0e-03 | 0.0022 | 0.994 | 7.8e-05 | 5.3e-03 | 1.3e-03 | met | 2.70 | 3 | 0 | 81 |
| 30 | conv | 2.1e-03 | 7.0e-03 | 0.0022 | 0.994 | 7.8e-05 | 5.3e-03 | 1.3e-03 | met | 2.77 | 0 | 0 | 81 |
| 30 | Strang | 1.1e-01 | 3.0e-01 | 0.0281 | 0.920 | 1.2e-01 | 1.0e+01 | 3.7e+00 | missed | 0.00 | 0 | 0 | 50 |
| 5 | Strang | 5.2e-03 | 3.4e-02 | 0.0012 | 0.999 | 8.3e-03 | 1.5e+00 | 5.2e-01 | missed | 0.00 | 0 | 0 | 210 |

### Lobule, 1 h, `f_metabolism` 100

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 2.1e-03 | 2.3e-03 | 0.0002 | 1.000 | 2.3e-03 | 4.1e-01 | 1.7e-01 | missed | 2.60 | 16 | 30 | 31 |
| 120 | 2 | 2.1e-03 | 2.3e-03 | 0.0002 | 1.000 | 2.3e-03 | 4.1e-01 | 1.7e-01 | missed | 2.60 | 16 | 18 | 31 |
| 120 | 3 | 2.2e-03 | 2.3e-03 | 0.0002 | 1.000 | 2.3e-03 | 4.1e-01 | 1.7e-01 | missed | 3.00 | 4 | 0 | 34 |
| 120 | conv | 2.1e-03 | 2.2e-03 | 0.0002 | 1.000 | 2.3e-03 | 4.1e-01 | 1.7e-01 | missed | 3.17 | 0 | 0 | 60 |
| 60 | 1 | 6.4e-04 | 1.5e-03 | 0.0002 | 1.000 | 1.0e-03 | 3.1e-01 | 6.5e-02 | missed | 2.03 | 59 | 59 | 58 |
| 60 | 2 | 6.0e-04 | 4.2e-04 | 0.0002 | 1.000 | 1.0e-03 | 3.1e-01 | 6.9e-02 | missed | 2.05 | 59 | 2 | 47 |
| 60 | 3 | 6.0e-04 | 4.3e-04 | 0.0002 | 1.000 | 8.4e-04 | 1.5e-01 | 6.6e-02 | missed | 3.02 | 4 | 1 | 61 |
| 60 | conv | 6.0e-04 | 4.3e-04 | 0.0002 | 1.000 | 8.4e-04 | 1.5e-01 | 6.6e-02 | missed | 3.10 | 0 | 0 | 58 |
| 30 | 1 | 9.4e-04 | 1.6e-03 | 0.0000 | 1.000 | 2.2e-04 | 3.3e-02 | 2.1e-02 | met | 2.00 | 117 | 118 | 48 |
| 30 | 2 | 7.7e-05 | 3.9e-04 | 0.0002 | 1.000 | 2.2e-04 | 3.4e-02 | 2.7e-02 | met | 2.02 | 116 | 2 | 50 |
| 30 | 3 | 5.7e-05 | 3.7e-04 | 0.0002 | 1.000 | 2.9e-04 | 4.9e-02 | 2.7e-02 | met | 2.98 | 16 | 1 | 73 |
| 30 | conv | 5.8e-05 | 3.7e-04 | 0.0002 | 1.000 | 2.9e-04 | 4.9e-02 | 2.7e-02 | met | 3.23 | 0 | 0 | 79 |
| 30 | Strang | 9.7e-02 | 1.4e-01 | 0.0375 | 0.979 | 2.1e-01 | 8.0e+01 | 1.9e+01 | missed | 0.00 | 0 | 0 | 55 |
| 5 | Strang | 2.1e-03 | 4.1e-03 | 0.0028 | 0.998 | 1.5e-02 | 1.1e+01 | 1.1e+00 | missed | 0.00 | 0 | 0 | 209 |

### Coarse lobule, 4 h, `f_metabolism` 1

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 8.0e-05 | 7.3e-04 | 0.0000 | 1.000 | 1.1e-05 | 5.7e-03 | 2.7e-03 | met | 1.51 | 65 | 60 | 4 |
| 120 | 2 | 9.4e-05 | 8.8e-04 | 0.0000 | 1.000 | 2.3e-05 | 5.7e-03 | 2.7e-03 | met | 1.59 | 59 | 1 | 4 |
| 120 | 3 | 9.4e-05 | 8.8e-04 | 0.0000 | 1.000 | 2.3e-05 | 5.8e-03 | 2.7e-03 | met | 2.08 | 1 | 0 | 5 |
| 120 | conv | 9.4e-05 | 8.8e-04 | 0.0000 | 1.000 | 2.3e-05 | 5.8e-03 | 2.7e-03 | met | 2.08 | 0 | 0 | 5 |
| 60 | 1 | 6.6e-05 | 6.3e-04 | 0.0000 | 1.000 | 3.1e-06 | 4.8e-03 | 2.4e-03 | met | 1.50 | 129 | 118 | 5 |
| 60 | 2 | 8.0e-05 | 7.5e-04 | 0.0000 | 1.000 | 3.5e-06 | 4.8e-03 | 2.4e-03 | met | 1.57 | 115 | 1 | 5 |
| 60 | 3 | 8.0e-05 | 7.5e-04 | 0.0000 | 1.000 | 3.0e-06 | 4.8e-03 | 2.4e-03 | met | 2.05 | 1 | 0 | 6 |
| 60 | conv | 8.0e-05 | 7.5e-04 | 0.0000 | 1.000 | 3.0e-06 | 4.8e-03 | 2.4e-03 | met | 2.05 | 0 | 0 | 6 |
| 30 | 1 | 5.4e-05 | 5.1e-04 | 0.0000 | 1.000 | 1.4e-05 | 1.2e-02 | 1.9e-03 | met | 1.45 | 243 | 214 | 6 |
| 30 | 2 | 6.5e-05 | 6.1e-04 | 0.0000 | 1.000 | 8.4e-07 | 3.9e-03 | 2.0e-03 | met | 1.55 | 213 | 1 | 6 |
| 30 | 3 | 6.5e-05 | 6.1e-04 | 0.0000 | 1.000 | 6.5e-07 | 3.9e-03 | 2.0e-03 | met | 1.99 | 1 | 0 | 7 |
| 30 | conv | 6.4e-05 | 6.1e-04 | 0.0000 | 1.000 | 6.5e-07 | 3.9e-03 | 2.0e-03 | met | 2.00 | 0 | 0 | 8 |
| 30 | Strang | 7.4e-03 | 9.6e-02 | 0.0027 | 0.979 | 6.5e-03 | 4.2e+00 | 2.9e+00 | missed | 0.00 | 0 | 0 | 23 |
| 5 | Strang | 3.9e-04 | 8.8e-03 | 0.0000 | 1.000 | 3.9e-04 | 5.1e-01 | 2.9e-01 | missed | 0.00 | 0 | 0 | 91 |

### Coarse lobule, 4 h, `f_metabolism` 10

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 3.1e-04 | 5.5e-04 | 0.0016 | 0.998 | 2.9e-04 | 3.1e-02 | 6.8e-03 | met | 1.97 | 118 | 115 | 6 |
| 120 | 2 | 3.3e-04 | 6.0e-04 | 0.0016 | 0.998 | 2.9e-04 | 3.1e-02 | 6.8e-03 | met | 2.01 | 116 | 1 | 8 |
| 120 | 3 | 3.4e-04 | 6.0e-04 | 0.0016 | 0.998 | 2.6e-04 | 3.6e-02 | 6.7e-03 | met | 2.96 | 2 | 0 | 11 |
| 120 | conv | 3.4e-04 | 6.0e-04 | 0.0016 | 0.998 | 2.6e-04 | 3.6e-02 | 6.7e-03 | met | 2.98 | 0 | 0 | 11 |
| 60 | 1 | 2.6e-04 | 5.0e-04 | 0.0016 | 0.998 | 5.9e-04 | 2.1e-02 | 5.2e-03 | met | 1.96 | 224 | 229 | 11 |
| 60 | 2 | 3.1e-04 | 5.8e-04 | 0.0016 | 0.998 | 5.7e-04 | 2.1e-02 | 5.2e-03 | met | 1.99 | 216 | 1 | 11 |
| 60 | 3 | 3.1e-04 | 5.8e-04 | 0.0016 | 0.998 | 8.3e-05 | 2.1e-02 | 5.1e-03 | met | 2.89 | 2 | 0 | 15 |
| 60 | conv | 3.1e-04 | 5.8e-04 | 0.0016 | 0.998 | 8.3e-05 | 2.1e-02 | 5.1e-03 | met | 2.90 | 0 | 0 | 16 |
| 30 | 1 | 1.8e-04 | 3.6e-04 | 0.0008 | 0.999 | 4.5e-04 | 1.5e-02 | 4.3e-03 | met | 1.95 | 382 | 455 | 17 |
| 30 | 2 | 2.4e-04 | 4.7e-04 | 0.0016 | 0.998 | 3.8e-04 | 1.5e-02 | 4.3e-03 | met | 1.97 | 373 | 1 | 15 |
| 30 | 3 | 2.5e-04 | 4.8e-04 | 0.0016 | 0.998 | 7.5e-05 | 1.5e-02 | 4.3e-03 | met | 2.75 | 3 | 0 | 21 |
| 30 | conv | 2.5e-04 | 4.7e-04 | 0.0016 | 0.998 | 7.5e-05 | 1.5e-02 | 4.3e-03 | met | 2.78 | 0 | 0 | 23 |
| 30 | Strang | 3.7e-02 | 6.8e-02 | 0.0211 | 0.977 | 4.8e-02 | 2.0e+01 | 2.7e+00 | missed | 0.00 | 0 | 0 | 27 |
| 5 | Strang | 1.1e-03 | 4.6e-03 | 0.0024 | 0.997 | 4.4e-03 | 3.4e+00 | 3.4e-01 | missed | 0.00 | 0 | 0 | 105 |

### Coarse lobule, 4 h, `f_metabolism` 100

| split (s) | budget | S uptake | P given back | necrotic share | Dice | S_ext | P_ext | P | goals | passes / step | unconverged | guarded | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | 1 | 2.0e-03 | 1.7e-03 | 0.0000 | 1.000 | 5.3e-05 | 6.9e-02 | 1.0e-01 | missed | 1.78 | 24 | 60 | 8 |
| 120 | 2 | 2.0e-03 | 1.7e-03 | 0.0000 | 1.000 | 5.3e-05 | 6.9e-02 | 1.0e-01 | missed | 1.82 | 20 | 26 | 8 |
| 120 | 3 | 2.1e-03 | 1.7e-03 | 0.0000 | 1.000 | 3.6e-05 | 7.1e-02 | 1.0e-01 | missed | 1.95 | 4 | 0 | 8 |
| 120 | conv | 2.1e-03 | 1.6e-03 | 0.0000 | 1.000 | 3.6e-05 | 7.1e-02 | 1.0e-01 | missed | 1.99 | 0 | 0 | 9 |
| 60 | 1 | 5.6e-04 | 1.4e-03 | 0.0000 | 1.000 | 3.6e-05 | 3.9e-02 | 4.1e-02 | met | 1.61 | 76 | 117 | 9 |
| 60 | 2 | 6.5e-04 | 3.5e-04 | 0.0000 | 1.000 | 3.6e-05 | 3.9e-02 | 4.6e-02 | met | 1.65 | 68 | 12 | 9 |
| 60 | 3 | 6.4e-04 | 3.7e-04 | 0.0000 | 1.000 | 2.0e-05 | 4.0e-02 | 4.6e-02 | met | 1.93 | 4 | 1 | 11 |
| 60 | conv | 6.4e-04 | 3.7e-04 | 0.0000 | 1.000 | 2.0e-05 | 4.0e-02 | 4.6e-02 | met | 1.95 | 0 | 0 | 11 |
| 30 | 1 | 8.3e-04 | 1.5e-03 | 0.0000 | 1.000 | 2.0e-05 | 2.3e-02 | 1.6e-02 | met | 1.45 | 133 | 212 | 12 |
| 30 | 2 | 5.9e-06 | 2.7e-04 | 0.0000 | 1.000 | 2.0e-05 | 2.3e-02 | 2.2e-02 | met | 1.45 | 132 | 2 | 13 |
| 30 | 3 | 2.5e-05 | 2.5e-04 | 0.0000 | 1.000 | 1.1e-05 | 2.3e-02 | 2.3e-02 | met | 1.73 | 10 | 1 | 14 |
| 30 | conv | 2.5e-05 | 2.5e-04 | 0.0000 | 1.000 | 1.1e-05 | 2.3e-02 | 2.3e-02 | met | 1.78 | 0 | 0 | 16 |
| 30 | Strang | 4.6e-02 | 3.7e-02 | 0.0025 | 0.999 | 1.3e-02 | 7.9e+05 | 7.5e+00 | missed | 0.00 | 0 | 0 | 8 |
| 5 | Strang | 1.6e-03 | 2.3e-03 | 0.0010 | 1.000 | 1.9e-03 | 1.3e+01 | 2.4e-01 | missed | 0.00 | 0 | 0 | 33 |

## Reproduce

```bash
scripts/bench/split_step.sh                       # every setup and regime, about 2 h
STUDIES=lobule SPLITS="120 60 30" BUDGETS=3 REF_RUN=0 EXTRACT_END=0 \
    OUT=target/bench/speed scripts/bench/split_step.sh      # the speed runs
STUDIES=lobule REGIMES=flow SPLITS="120 60 30" BUDGETS=3 DT_MAX=2 REF_RUN=0 EXTRACT_END=0 \
    OUT=target/bench/dt2 scripts/bench/split_step.sh        # the transport step 2 s
STUDIES=lobules7 REGIMES=capacity SPLITS="120 60 30" BUDGETS=3 EXTRACT_END=0 \
    OUT=target/bench/lobules7 scripts/bench/split_step.sh   # the 7 lobules
STUDIES=coarse REGIMES="flow capacity" SPLITS=" " BUDGETS=" " REF_SPLIT=2.5 EXTRACT_END=0 \
    OUT=target/bench/ref2.5 scripts/bench/split_step.sh     # the reference of 2.5 s
STUDIES="lobule coarse" REGIMES=flow SPLITS=15 BUDGETS=3 REF_RUN=0 EXTRACT_END=0 \
    OUT=target/bench/s15 scripts/bench/split_step.sh        # the split step 15 s
python3 scripts/bench/split_step.py <reference> <runs...>   # the tables of any runs
```

The variants with `REF_RUN=0` compare against the references of the first command (linked into
their `OUT`, or by `split_step.py` with the reference's path). The regeneration ran the first
command as one invocation per setup and regime (`STUDIES` and `REGIMES` of one each, an `OUT` of
its own, `PROC_CPUS` one CPU), several at a time, and the speed runs three times.

The runs of the Strang splitting were made with `scripts/bench/split_step.sh` of 3d766f3
(`STRANG="30 5"`) and the example `driven_run` built at cb4a3e2, before the Strang splitting was
removed.
