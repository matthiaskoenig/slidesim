# Proposal: faster voxel runs and a leaner viewer stream

Date: 2026-12-11. Status: **proposal, awaiting the user's decisions** (section 6). Nothing here is built yet.

The user asked (2026-12-11, night): how expensive is the vascular transport, could 1D equations along the vessels mapped onto the vascular voxels solve it more efficiently, and, out of the box, how to make the viewer as efficient as possible (a pyramid with continuous zoom) and the simulator faster (compiling, drivers, GPU features, libraries from climate or astronomy, streaming, hardware acceleration).

Three throwaway studies answered with measurements. Their full reports:

- vascular transport and 1D trees: `/datam2/workspaces/slidesim-vascular-spike/report.md` (prototype on local branch `spike/vascular-1d`);
- simulator: `/datam2/workspaces/slidesim-sim-research/report.md`;
- viewer: `/datam2/workspaces/slidesim-viewer-research/report.md`.

## 1. What the measurements say

### The step (set 1000 trees at 100 um, single, one RTX 4090)

- **The benchmark study was the wrong one.** `trees1000_100.study.json`, used by the scale track, still carries the perfusion from before the calibration: 58 times the liver's flow, the portal tree running backwards, every portal terminal draining tissue. With the shipped calibrated perfusion the chain has 14 218 fronts (not 7348) and a step takes 135 ms (not 112 to 117 ms). The scale gates were set on the old study.
- **The well links cost about half of every step.** Skipping the tissue cells' link code (an ablation, values wrong) takes the step from 135 to 73 ms. The link code makes the wavefront kernel heavy: 174 registers against 64, so about 11 resident warps per multiprocessor instead of 24, and every cell pays, linked or not.
- **The trees themselves are cheap:** 0.1 % of the cells; the fronts they add are 18 % of the chain and cost 8 to 12 % of it.
- **Taking the trees off the chain alone gains nothing** (about 137 ms): the links stay on the chain.
- **The step is bound by scattered memory sectors at low occupancy, not by launches:** a front costs about 1 us to launch inside a CUDA graph, 7.6 ms of the step.

### What does not help (measured)

| Idea | Result |
| --- | --- |
| NVRTC and ptxas flags, offline cubins, a newer driver or toolkit | 0 % (116.6 to 116.8 ms in every variant) |
| Persistent kernels, cooperative grid barriers, sync-free flags per cell | 2 to 9 times slower than the CUDA graph, on 4090, L40S, A100 and H100 |
| Several time steps skewed in one chain (the neutron-transport KBA sweep) | at most 6 % (16 % with node accumulators) |
| The diffusion taken off the chain | -2 to -5 % for 8 to 12 more bytes per cell |
| A100 or H100 instead of the 4090 | slower: 218 and 148 ms against 117 (L40S 118 ms) |
| FP16 storage, tensor cores, nvCOMP, GPUDirect Storage, AmgX, hypre, cuGraph, parallel-in-time | no fit: the bound is sectors, not bytes; no dense work; the solve and the output are small |

### The vessels as 1D plug flow

Today each vessel piece is swept like a mixing tank, which smears a bolus along a path with a spread of about `sqrt(dt * transit time)`: median 1.1 s on a median transit of 4.6 s (set 1000). This smear is a discretization error of the time step and the voxel size, not physics: the model says advection only. In 1D plug flow each point of an A or P tree carries its root's inflow delayed by its transit time `sum S/Q` along its path; the V tree drains the tissue the same way. The balance closes by construction (1e-15 in the double prototype), the results are mapped onto the vessel voxels exactly as today, and nothing is added per voxel.

| 1 mM bolus, 1000 um, error in % of the peak tissue amount | dt 0.25 s | dt 0.5 s | dt 1 s |
| --- | --- | --- | --- |
| set 1000, today | 1.91 | 3.23 | 5.55 |
| set 1000, plug flow | 0.52 | 1.11 | 2.27 |
| set 10, today | 1.63 | 2.80 | 4.39 |
| set 10, plug flow | 0.41 | 0.86 | 1.76 |

For the shipped 0.5 mM infusions the two differ by 1.0 to 1.3 % of the plateau at 2 to 5 s, and by less than 0.06 % from 30 s on.

### The viewer

The pyramid with continuous zoom the user described exists end to end: amount-keeping levels 0 to 4 in 64^3 bricks, a GPU brick atlas with page tables, coarser levels standing in until finer ones arrive, refinement to one voxel per pixel, worker decoding, playback prefetch. What limits it:

- **Requests:** three HTTP requests per brick (a HEAD and a shard-index read per worker, then the chunk); a new time at 100 um is about 365 requests for 164 bricks. One worker per shard (a 10-line stand-in) halved a new time (1.1 s to 0.5 to 0.75 s); with HTTP/2, 0.41 s. Opening reads 150 to 210 metadata documents.
- **Bytes:** float32 compresses poorly (zstd keeps 55 %); a lossless byte shuffle saves 30 to 37 %; a float16 display copy is 10 to 25 % of today's bytes at 5e-4 relative error. A slice reads whole 64-deep bricks: 149 MiB for a 4 MiB picture at full resolution.
- **GPU:** the float32 atlas holds 256 bricks in 256 MiB, so a 100 um volume stops at level 1; a volume at rest takes 140 to 360 ms per frame on the integrated GPU; 25 % of the set 10 000 tubes are under one pixel wide.

## 2. Approaches for the transport

| | What | Step (set 1000, 100 um, calibrated) | Results | dt |
| --- | --- | --- | --- | --- |
| **T1** | Today's scheme; the well links leave the chain: a pass before the sweep sums each voxel's in-flow from its A and P terminals, a pass after it sums the V terminals' in-flows; the chain runs a link-free kernel | 90.0 ms measured (-30 %), set 10 67.5 ms (-38 %) | bit for bit with the links first in the CPU's row order; within float rounding (5e-7) of today's | 0.25 s |
| **T2 (pick)** | T1, and the A, P and V trees as 1D plug flow | about 79 ms (-39 %), projected from T1 | change by the removed smear (section 1) | 0.5 to 1 s at today's accuracy |
| T3 | Plug-flow trees only, links stay on the chain | about 114 ms (-15 %) | change | 0.5 to 1 s |

T2 is the pick: about 3.4 times less step time per simulated second at dt 0.5 s (a 300 s run at 100 um from about 210 s to about 100 s end to end), the trees' transport becomes the model's exact solution, and several cards get simpler (each card evaluates the trees by formula; only the V terminals' sums cross between cards). It replaces the scale plan's Tasks 6 and 7 (the trees apart in the chain) and changes Tasks 8 and 9 (re-profile after the link-free kernel). T1 is the fallback if the user keeps the physics as it is; it is measured and bit-exact against a links-first reference, so it can go ahead in the scale plan regardless.

**Measured since (real kernels, RTX 4090, 3 alternating rounds, `/datam2/workspaces/slidesim-links-spike/round3/`):** T1 equals a links-first kernel bit for bit and today's kernel within float rounding (largest 4.9e-7 mM on a 0.5 mM field), `fixed_balance` 0.

| Case | today | T1, per-link atomics | **T1, warp-combined atomics** | T1, passes fused across steps (timing only) |
| --- | --- | --- | --- | --- |
| set 10, 100 um | 109.3 ms | 68.9 ms | **67.5 ms (-38 %)** | 67.6 ms |
| set 1000 calibrated, 100 um | 128.6 ms | 115.1 ms | **90.0 ms (-30 %)** | 83.6 ms (-35 %) |

On set 1000, 96 % of the tissue cells carry links (overlapping 4000 um balls), so the passes before and after the sweep are full-grid passes; warp-combined atomics bring them from 49 to 24 ms, the same as a pass with no atomics at all (23.8 ms): reading the link table is now the cost. Fusing step n's pass after the sweep with step n+1's pass before it reads the table once per step (-7 % more), legal while nothing drains into the A and P trees. T2's step (T1 less the A/P and V fronts, 11 ms on set 1000) is about 79 ms on set 1000 and about 60 ms on set 10.

The T2 step times above are projections; the plug-flow kernels are not built. The fixed-point balance in single needs one 128-bit content counter per tree and integer rings for the V terminals: sketched, not built. The dt gain was measured at 1000 um only.

## 3. Other simulator levers

1. **Several fields or ensemble members in one sweep**, values interleaved per cell so one memory sector serves several fields and the static loads are shared: measured bit for bit per field: 1.7 to 1.9 times the throughput per field at two fields, 2.3 to 3.2 times at four (four fields at 100 um need a 48 GB card such as the L40S: set 1000 2.28x, set 10 2.97x); no constraint lifted. Build it on T1's link-free kernel (with the links inline the registers climb to 196 at four fields). This is the lever for the lobule track's TPM and SPT models (several species per phase) and for parameter scans. 
2. **Adaptive time step for long infusions** (the field is steady to 1e-6 after about 120 s): estimated 5 to 10 times fewer steps over 1800 s. Needs the implicit diffusion (lobule PR 2). Not measured.
3. **The phases outside the steps** (17 to 29 % of hu-hpc runs): observation 9 to 20 s (region curves reduced in double, which runs at 1/64 rate on Ada cards), setup 14 to 22 s, output 6 to 9 s. Up to about 10 % end to end.
4. **The lower faces stored at the cell's own slot:** -8 % for 12 to 24 more bytes per cell; needs the 64 B per voxel rule lifted. Low priority.
5. **Scale out on Ada cards:** one L40S beats one A100 1.84 times on this kernel; the several-machine gates of the scale plan should use `gpu_l40` (18 nodes), A100 and H100 only where one card needs more than 48 GB.

## 4. Approaches for the viewer

| | What | Gain | Size |
| --- | --- | --- | --- |
| **V1** | Plumbing: one request per brick (shard indexes read once and shared), HTTP/2 or keep-alive for the local server, consolidated metadata, the lossless byte shuffle in the store, a float16 atlas, blending between levels with a fade-in (the continuous zoom), GPU timestamp queries | a new time and opening about 2 times faster, twice the bricks resident, zoom without pops, stores 30 % smaller | about two weeks |
| **V2 (pick)** | V1, then a store version `result/4`: a float16 display copy per level (float32 kept for probes, courses and analysis), coarse levels in shards that span many times, thinner inner chunks for slices | 4 to 6 times fewer bytes per brick, slices 2 to 4 times fewer bytes again, playback from a handful of requests, remote viewing practical | a month or more, mostly the Rust writer |
| V3 | GPU-native compressed bricks (BC4 or an own codec) | 8 to 10 times the bricks resident | errors at vessel walls (6.5 % of the range) or a codec of our own: not now |

In parallel with either: tube culling and screen-size level of detail into indirect draws (the path to 400 000 terminals), and a cheaper volume ray march (brick-by-brick traversal, hardware filtering, the at-rest picture spread over frames).

Order and conflicts: the one-viewer track is reworking the store opener and the render engine (its PR 1), so the viewer changes land after it; its ruling 12 (tag bitmask as float in the atlas) needs a separate `r16uint` table once the atlas is float16. `result/4` should land before the one-viewer track's Task 21 remakes the reference runs, so they are made once.

## 5. Proposed order

1. Re-base the scale track's benchmarks and gates on the calibrated perfusion (done as a ruling at its Task 5 checkpoint).
2. Transport T2 (or T1), as a new plan replacing scale Tasks 6 and 7, after the user's decision.
3. The multi-field sweep prototype, then its plan with the lobule track's TPM models.
4. Viewer V1 after the one-viewer PR 1; the `result/4` design for approval before its Task 21.
5. Tubes and the ray march in parallel; the phases outside the steps when the step is no longer dominant.

## 6. Decisions for the user

1. **The trees as 1D plug flow (T2)?** It changes results during the arrival (at most 1 to 1.3 % of the plateau in the first seconds of the shipped infusions, less than 0.06 % after 30 s), moves the pins, the frozen extracts and the default step, and lifts the scale design's non-goal "changing the physics". The alternative T1 keeps the bits and gains about 37 %.
2. **A lossy float16 display copy in the store (V2)?** Error about 5e-4 of the value, display only; probes, courses and analysis keep float32.
3. **The 64 B per voxel rule for the own-slot faces (-8 %)?** Proposed: keep the rule, skip the lever for now.
