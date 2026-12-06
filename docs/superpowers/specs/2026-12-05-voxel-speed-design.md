# Voxel speed: an implicit transport sweep and a device-side pipeline

Status: approved by the user (2026-12-05, "go ahead with the speed plan"); builder check folded in. Amends the voxel core design
`2026-12-04-voxel-core-design.md` (project 1): its transport decision B (explicit conservative
finite volumes with multirate local time stepping) is replaced. The measurements behind this
design are in the analysis of the merged engine (plan 1, PRs #38-#40).

## Intent

The voxel simulator exists to be fast. The user's direction (2026-12-05): "main focus is having
very fast simulations on the new voxel based simulator"; "Everything should run fast." Plan 1
delivered a correct engine that is slow:

| Case (RTX 4090, 300 s simulated) | Today |
| --- | --- |
| set 10 beads, 100 um (2e8 voxels) | 4969 s (13800 base steps of 22 ms, 0.354 s each) |
| set 1000 trees, 100 um | about 1160 h (40.4 s per base step of 2.9 ms) |
| set 10 trees, 200 um | about 26 min of steps |

The spec's gate is set 10 beads at 100 um at least 10 times faster than the FEM (13 min), so at
most 78 s end to end. No explicit scheme reaches it: the step is bound by tissue advection of the
median cell (22 ms), and even a perfect fused explicit kernel at 80 % of the card's bandwidth
needs about 340 s for the steps alone. The number of steps has to fall by two orders of
magnitude.

## Goals

1. **Implicit transport sweep.** Every flow in the voxel model is `g (p_a - p_b)` of one
   pressure field (tissue faces, vessel edges, well links), so the upwind graph of the whole
   domain is acyclic and ordered by pressure. First-order upwind backward Euler is then a lower
   triangular system, solved exactly by one sweep in pressure order, with no iteration and no
   CFL limit on advection. Diffusion stays explicit (stable up to about 2.5 s at 100 um). The
   update is a convex combination: positive, maximum principle, constants kept, for any step.
2. **Time step from accuracy, not stability:** a study key for the transport step (default from
   the gates below, expected 0.25-0.5 s; the FEM uses 0.5 s and the cell coupling a 5 s split).
3. **GPU sweep:** cells ordered by their depth in the upwind graph, one wavefront at a time, in a
   CUDA graph (or a persistent kernel if launch gaps show), deterministic and bit-identical to
   the CPU reference in double.
4. **Device-side pipeline:** the transport plan built on the device from the perfusion's
   pressures (no host face list, nothing large to upload), output downloaded and written while
   the device steps, the perfusion's imbalance check on the device.
5. **Remove the explicit multirate transport** (no compatibility path): levels, registers between
   levels, predictions, ceilings, the `cfl` and `levels_max` study keys and the level histogram in
   the summary. Its results at 1000 and 400 um are kept as frozen reference data for the
   agreement tests.

## Targets (gates)

- Set 10 beads at 100 um, 300 s, single precision, one RTX 4090: at most **78 s end to end**,
  and the transport phases at most 40 s so the cell models of the next plan fit the same 78 s
  (expected 25-40 s end to end), with wall time per phase reported.
- Set 10 trees at 200 um: under 20 s. Set 100 and set 1000 trees at 100 um: complete in minutes
  (expected under 4 min), times per phase reported. Set 1000's calibration is not a goal.
- The sweep kernel reaches at least 50 % of the card's memory bandwidth (measured with Nsight
  Compute).

## Non-goals

- Reproducing the FEM on large trees. FEM comparisons stay on sets 10 and 100 (their own plan).
- Cells, MRI and CT (the next plans), multi-GPU, the viewer.
- Calibrating set 1000's terminal conductance.
- A browser (WebGPU) port. The scheme is portable (per-cell local formulas, no CUDA-only
  libraries), so one stays possible.

## Anti-goals

- A faster scheme that loses mass, goes negative, or gives different bits on two runs.
- Accuracy silently traded for speed: the step's error is measured against references and the
  default step is chosen from that measurement, stated in the docs.
- Two transport schemes to maintain.

## Approaches

- **A) Implicit upwind sweep** (picked by the user, 2026-12-05): backward Euler first-order
  upwind, solved by one sweep in pressure order, diffusion explicit. 200-400 times fewer steps;
  first order in time and space at fronts (more smearing at sharp bolus fronts than the explicit
  second-order scheme, of the order of the FEM's own); a second-order correction (defect
  correction with limited MUSCL fluxes, 2-3 sweeps) is added only if the bolus gate fails.
- **B) Implicit default, explicit multirate kept** for sharp fronts: two schemes on CPU and
  CUDA to maintain. Not picked.
- **C) Keep explicit multirate and tune kernels** (fusion, fewer launches, layout, float-float
  sums): 2-3 times at most, the gate stays out of reach, set 1000 stays days long. Not picked.

## How it is built (decided)

### Scheme

For cell c with storage `S_c` (porosity times volume, lumen volume for vessel pieces), in-flows
`Q_f > 0` from upwind cells, the compensated continuity of R19, and diffusive conductances `D_f`:

    u_c^{n+1} = (S_c u_c^n + dt sum_in Q_f u_up^{n+1} + dt sum_f D_f (u_nb^n - u_c^n))
                / (S_c + dt sum_in Q_f)

- Every boundary and link is classified by the sign of its flow, not by its tag (as the
  explicit code does today): a flow into the domain at a root or bead carries the study's inflow
  concentration at `t^{n+1}` (a backflow at a V root or bead carries its own rule, 0 unless the
  study gives a value); a flow out takes `u_c^{n+1}`. A well link carries the upwind side's
  value whichever way it flows (a ball voxel above its arterial node's pressure flows into the
  node). A venous terminal node gathers its ball's in-flows in the fixed ball-row order.
- Acyclicity holds because every flow (faces, edges, roots, wells with the series terminal
  conductance) is `g (p_a - p_b)` with `g > 0` of one pressure vector, and beads and root points
  are boundaries, not cells. The order and the flows are computed from the same stored pressures
  (f64), on the CPU and the GPU alike.
- The sweep order is any topological order of the upwind graph; the reference is the depth
  order (depth = longest upwind path), and within a depth the cell index. A flow whose sign
  disagrees with its pressures (a cycle) is an error naming the cells.
- Conservation: the fluxes `Q u_up^{n+1}` telescope because R19's continuity term is booked: the
  denominator uses the in-flows only, so each cell drops `dt d_c u_c^{n+1}`, and the cumulative
  continuity amount accumulates it at `u^{n+1}` (not at `u^n` as the explicit form does), or the
  balance does not close at large steps. Amounts and balances are summed in f64 in a fixed order, and in single precision the rounding remainder is carried in the per-cell register
  of R26. Mass balance: 1e-12 relative in double, 1e-6 in single.
- Explicit diffusion bounds the step: `dt <= 0.45 S_c / sum_f D_f` over every cell. In partial
  tissue voxels the harmonic means let `sum D / S` reach `12 d / h^2`, so the worst cell gives
  about 1.25 s at 100 um and 0.05 s at 20 um. A study step above the bound is an error naming the
  worst cell's bound; the docs quote the worst-cell figure (sub-cycling or implicit diffusion is
  left to a later plan if a 20 um window needs it). The property tests stay within the bound.

### Rulings this design changes

- Spec transport decision B and Goal 6: replaced by A.
- R20 (`cfl` in (0, 0.5]): replaced by the step key and the diffusion bound.
- R21-R25, R28 and R32 (multirate, flux registers, second-order coupling, levels): retired with
  the levels. R24's order gate (>= 1.8) becomes order 1.0 +- 0.15 in time at fronts. Backward
  Euler stays first order in time with or without the correction; the correction raises the
  order in space only.
- R19 (compensated continuity), R26 (float states, f64 sums, remainder register), R27 (boundary
  totals per face, fixed host order) and R29 stay. No float atomics, fixed-order reductions,
  `--fmad=false` stay.

### GPU

- Cells are processed in depth order, one wavefront at a time, in a CUDA graph; whether the
  cells are permuted by depth or stay in grid order with per-wavefront index lists is the
  builder's call within the memory budget below. The depth D is measured first (nx + ny + nz,
  about 2200 for beads at 100 um, is only an estimate: downhill paths can reverse axes around
  saddles and lumen). If launch gaps dominate, a persistent kernel with integer ready flags
  replaces the graph; the per-cell formula is the same, so the bits are too.
- No flow is dropped from the upwind graph to shorten D (that changes the model). If the
  measured D makes the targets unreachable with both schedules, the builder reports the
  measurement for a ruling.
- Memory: the transport's device memory stays at most 100 B per voxel in single precision (the
  plan 1 budget), with the perfusion's buffers freed before the transport. Set 1000 trees at
  100 um fits the 24 GB card with at least 10 % free.
- Well links stored per voxel as a CSR of (well, flow) if memory allows (8 B per link, 5.4 GB on
  set 1000 at 100 um, paid for by the multirate arrays that go away), else recomputed from the
  balls as today.
- Per-face coefficients precomputed once in REAL; no FP64 per face in the sweep; f64 only for
  sums.

### Pipeline

- Plan on the device: flows per axis, coefficients, depth order (a sort by pressure, then depth
  in one pass) from the perfusion's device state. Host memory falls from about 200 B per voxel.
- Output: each output time downloaded into pinned buffers on a second stream; pyramid levels
  downsampled on the device; compression and writing on a host thread pool while the device
  steps.
- Perfusion imbalance reduced on the device; the matvec uses the same per-voxel well CSR.

### Validation and gates

- Exactness: the order is topological; a planted cycle is refused; GPU double equals CPU bit for
  bit on set 10 trees and beads at 1000 and 400 um; two GPU runs give the same bits; single
  within 1e-5 of double.
- Properties for any step (1, 10, 100 times the old explicit limit): a constant field stays
  constant to rounding; values stay within the range of initial and inflow values; no negative
  value; balance closes (1e-12 double, 1e-6 single).
- Time convergence: against an implicit run at dt/16 on set 10 trees at 1000 um with a 20 s
  bolus, the front error halves with dt (order 1.0 +- 0.15), pinned in a test; a single
  vessel's front arrives at volume / flow within one step.
- Accuracy targets (absolute; Amendment 1 below raises the first two to 3 % and fixes the step at 0.25 s):
  - time error: amounts per region at the output times within 1 % of the dt/16 implicit run;
  - model agreement against the frozen explicit (second-order MUSCL) results of set 10 trees and
    beads at 400 um, bolus and constant infusion: amounts per region at the output times within
    2 %, front arrival per region (time to half the plateau) within 2 s, bolus peak within 5 %.
- The default step is the largest of 0.1, 0.25, 0.5 and 1 s (each divides the cell model's
  2.5 s half split step) that meets both targets. If the model agreement fails at every step,
  the first-order spatial error is the cause and the second-order spatial correction (defect
  correction with limited MUSCL fluxes) is built; if even then the largest passing step misses
  the performance targets, the builder reports for a ruling.
- Performance (hu-gpu, release, single): the targets above, per-phase times in the PR.

## Settled by the designer (open to the user's correction)

- Default transport step and the trigger of the second-order correction: as in the accuracy
  targets above.
- The 78 s gate is shared with the cell models of the next plan: the transport gets 40 s of it.
- Old study keys `cfl` and `levels_max` are removed and the shipped studies move to the step key
  (no compatibility); `voxel-summary/1` loses the level histogram and gains the depth D and the
  sweep's timings (unreleased, changed in place).
- Frozen reference data: small result/3 extracts (amounts and region curves at output times),
  committed under testdata, not whole fields.

## Left to the builder

- Key names, the depth sort's algorithm, kernel block sizes, graph versus persistent kernel
  (from measurement), the pinned-buffer count, the thread pool size.
- Whether the well CSR or recomputation is used, by memory.

## Amendment 1 (2026-12-06): first order at 0.25 s, gates of 3 %

Decided by the user on 2026-12-06 ("First order, 0.25 s, 3 % gates"), after Task 4 measured the
first-order sweep.

### What was measured

Task 4 measured the sweep at 400 um, against a run at dt/16 and against the frozen explicit
(second-order MUSCL) extracts.

| Step | Time error, worst case | Amounts | Arrival | Bolus peak |
| --- | --- | --- | --- | --- |
| 0.1 s | 0.90 % | 2.31 % | 0.69 s | 1.90 % |
| 0.25 s | 2.26 % | 2.54 % | 0.71 s | 3.04 % |
| 0.5 s | 4.03 % | 4.49 % | 0.75 s | 4.85 % |
| 1 s | 6.53 % | 7.55 % | 0.78 s | 8.23 % |

The time error is first order and nearly independent of the grid: about 9 % per second of step.
The amounts' disagreement at 0.1 s is spatial; it is the beads bolus, at 2.31 % at 400 um and
3.86 % at 1000 um.

### Rejected: a second-order corrector

The user first chose a limited second-order predictor-corrector: a second sweep with
Zalesak-limited MUSCL and trapezoidal antidiffusive fluxes. A builder check rejected it, using a
1D tube model of the scheme.

- **The limiter cancels the correction at a local Courant number `nu` above about 1.** Bounding
  the correction against the explicit part is attenuated by `1 / (1 + nu)` in the implicit
  solve. The factor is `alpha ~ 2 / (nu (1 + nu))`, 0.015 at `nu = 11`, which is tissue at
  100 um and 0.5 s.
- **One correction through the first-order implicit operator is not second order in time.** It
  is `O(dt h) + O(dt^2)`, so first order in `dt` on a fixed grid (orders 1.26-1.35 unlimited).

An explicit corrector cannot be stable at high Courant numbers. An iterated or nonlinear
implicit one costs a sweep per iteration, against a budget that a sweep's 12690 wavefronts
already dominate. An extrapolated implicit Euler (three sweeps per step) gives second order in
time, but not in space, and is no faster for the same budget.

### Decided

- **The scheme stays first-order upwind backward Euler**, one sweep per step, as built in Task 3.
- **The default transport step is 0.25 s.**
- **Accuracy gates at the default step:**
  - time error within **3 %** of the dt/16 run (was 1 %);
  - agreement with the frozen explicit results within **3 %** in the amounts (was 2 %);
  - front arrival within 2 s and bolus peak within 5 % (unchanged).

  All four hold at 400 um with margin (2.26 %, 2.54 %, 0.71 s, 3.04 %). The docs state the
  default's accuracy as measured. The FEM steps at 0.5 s.
- **Validated where it is used:** set 10 beads at 100 um, the production resolution, also meets
  these gates.
  - The reference is new frozen explicit extracts of set 10 beads at 100 um, bolus and infusion,
    on CUDA in single precision. Double does not fit the card at 100 um, and single is within
    1e-5 of double. They are generated before Task 6 deletes the explicit scheme.
  - The comparison runs with the CUDA sweep, once it exists: the time error against dt/16 and
    the agreement against these extracts.
- **The time-order gate stays 1.0 +- 0.15.**
- **The candidate steps** 0.1, 0.25, 0.5 and 1 s stay in the table, for the record and for later
  plans.
- **Performance at 0.25 s, estimated:** 1200 steps of 12690 wavefronts on set 10 beads at 100 um
  is about 15 s of synchronisation plus about 8 s of memory traffic. That is within the 40 s
  transport budget. Task 5b's persistent kernel remains the fallback if launch gaps dominate.
- **No second-order correction** is built in this plan. Task 4b and rulings P9 and P10 are void.

## Amendment 2 (2026-12-06): comparisons are measurements, not gates

Decided by the user on 2026-12-06: the goal is speed and scale-up to large trees at high
resolution, not agreement with the earlier simulators. The FEM comparison is dropped from the
roadmap, sets 10 and 100 included.

- The 100 um check of Amendment 1 is measured once and recorded in the PR; it does not stop the
  plan. Its reference is the bolus extract of set 10 beads at 100 um only: the infusion case was
  refused on device memory and is not regenerated.
- What stays as tests: balance, positivity and range, the time order, determinism across threads,
  GPU equal to CPU bit for bit in double, and the pinned 1000 um extracts in CI.
- A transport's device memory must be freed when it is dropped (Task 5, Step 6c).

## Amendment 3 (2026-12-06): the sweep's memory layout

Task 5 built the GPU sweep, correct and bit for bit equal to the CPU in double, and measured it on
set 10 beads at 100 um: 296 ms a step, 355 s for 1200 steps of 0.25 s, against the 40 s budget.
At 200 um it meets the budget (25.7 ms a step for beads, 33.4 ms for trees).

- **Why it is slow.** The launch gaps are 0.19 % of the step, so the earlier estimate of the
  synchronisation was right in kind but the memory traffic was not. The big wavefronts (1213 of
  them above 32k cells) take 56 % of the step at 0.4 cells/ns: a front's cells and their upwind
  neighbours are scattered over the grid in voxel order, and at 100 um their sectors do not stay
  in the 72 MB L2. Each front also pays a floor of about 3 us, about 40 ms a step.
- **Decided (controller ruling P23).** Task 5b changes from "a persistent kernel if launch gaps
  show" to two measured changes:
  1. A wavefront-local memory layout: device slots in wavefront order, or voxels in bricks,
     whichever is faster within the memory gates (at most 100 B per voxel in single; set 1000
     trees at 100 um with at least 10 % of the card free).
  2. The persistent schedule with integer ready flags, which removes the per-front floor.
- **The arithmetic does not change.** GPU double still equals the CPU bit for bit.
- **The budget stays 40 s.** If both changes together still miss it, the numbers go in the PR,
  and the scale-up plan revisits it. It is no stop.
