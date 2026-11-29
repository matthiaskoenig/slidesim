# The browser on all cores

Status: 2026-11-29, slidesim branch `feat/browser-multicore`, on the driven coupling
(`feat/driven-coupling`).

Note (2026-11-29): the numbers of this page were measured on the raster zonation, before the P1
zonation of the generated lobules; they are not regenerated.

Verdict: the kernel pool makes the cells of the browser build about **3 times faster with 4
kernel workers** (2.5 to 3.1 times in Node, 2.9 times in Chromium), and the results are bitwise
those of one thread. The whole run gains **1.25 to 1.4 times**, because the transport stays on one
thread and takes 44 to 60 % of the time without a pool. That is close to the bound which that share
sets (Amdahl), and the bound falls as the lobule grows, since the transport grows faster than the
cells. A larger gain needs a parallel transport, which this work leaves to a later design.

## Setup

- The SPT study on the generated lobule (the batched kernel, split step 30 s, the driven coupling
  of `feat/driven-coupling`) for 1800 s, in Node 22 by `wasm/js/bench/pool.mjs`, with the default
  lobule (`rings 0`, about 3500 triangles) and 1 and 2 rings of neighbours (7 and 19 lobules). The
  first row of each lobule is the run without a pool. Each pool starts before its run, as a page
  keeps its pool across runs, so the start is not in the wall time.
- `workers` are the kernel workers. The simulation's thread computes chunks too, so 4 workers
  are 5 threads.
- The machine: `taskset -c 5-9 nice -n 10`, the CPU cap of this shared machine. CPUs 5 to 9 are **5
  hyperthreads on 3 physical cores**, and the core of CPU 5 is shared with CPU 4, which another
  job used during these runs. 5 threads on about 2.5 free cores slow each other down, so a
  machine with free physical cores should get the cells closer to 5 times faster than these
  numbers show.
- Times in s. The shares are of the wall time without a pool (setup included), and `speedup` is
  the wall time without a pool over the row's. Every call of the kernel went to the pool (92 of
  92).

## Node

| lobule | workers | wall | speedup | cells | transport | exchange | cells faster |
|---|---|---|---|---|---|---|---|
| rings 0 | none | 5.10 | 1.00 | 2.00 | 2.26 | 0.16 | 1.0 |
| rings 0 | 1 | 3.97 | 1.28 | 1.08 | 2.20 | 0.15 | 1.9 |
| rings 0 | 2 | 3.77 | 1.35 | 0.92 | 2.20 | 0.14 | 2.2 |
| rings 0 | 4 | 3.79 | 1.35 | 0.80 | 2.31 | 0.15 | 2.5 |
| rings 1 | none | 41.09 | 1.00 | 13.89 | 22.22 | 1.13 | 1.0 |
| rings 1 | 1 | 34.48 | 1.19 | 7.72 | 22.34 | 1.03 | 1.8 |
| rings 1 | 2 | 33.80 | 1.22 | 6.10 | 23.28 | 1.09 | 2.3 |
| rings 1 | 4 | 30.64 | 1.34 | 4.43 | 21.71 | 1.02 | 3.1 |
| rings 2 | none | 127.06 | 1.00 | 37.48 | 76.37 | 2.98 | 1.0 |
| rings 2 | 1 | 113.48 | 1.12 | 24.41 | 75.22 | 2.88 | 1.5 |
| rings 2 | 2 | 105.88 | 1.20 | 17.88 | 75.09 | 3.38 | 2.1 |
| rings 2 | 4 | 101.73 | 1.25 | 12.88 | 75.82 | 2.90 | 2.9 |

The transport does not change with the pool (within the noise of a shared machine), as it should:
it is serial. The machine is shared, so the times vary from run to run: a second run of the
default lobule gave 4.96 s without a pool and 3.44 s with 4 workers (cells 1.97 and 0.65 s, a
speedup of 1.44).

## The bound

With a share `c` of the wall time in the cells and `p` threads on them, Amdahl's bound on the
speedup of the run is `1 / ((1 - c) + c / p)`:

| lobule | cells share `c` | bound, 5 threads | measured, 4 workers | bound, any number |
|---|---|---|---|---|
| rings 0 | 39.2 % | 1.46 | 1.35 | 1.64 |
| rings 1 | 33.8 % | 1.37 | 1.34 | 1.51 |
| rings 2 | 29.5 % | 1.31 | 1.25 | 1.42 |

The measured speedup is 92 to 98 % of the bound for 5 threads. The rest is mostly the hyperthreads
(above); the copies of the pool cost little (an instrumented run of the default lobule with 4
workers spent 20 ms copying and 78 ms waiting for the last chunks over its 92 calls). The share of the
cells falls from 39 to 30 % between 1 and 19 lobules, because the linear solves of the transport
grow faster than the number of cells. Larger lobules (rings 3 and 4, 37 and 61 lobules, not
measured here) should gain less still, as that share keeps falling.

## Chromium

The lobule demo in headless Chromium (Playwright 1.65.1) on the same CPUs, isolated by its service
worker, the default lobule for 30 min as the page runs it (an output every minute,
`linear_rtol` 1e-6), the median of 3 runs in one page (the pool kept across them). `total` is the
worker's wall time of a run (setup, mesh and posting the frames included), and "cells faster" is
relative to the isolated page on one core (`?workers=0`):

| page | mode | total | cells | transport | cells faster |
|---|---|---|---|---|---|
| `?coi=0` | 1 core: page not cross-origin isolated | 2.75 | 1.11 | 0.83 | 1.0 |
| `?workers=0` | 1 core | 2.57 | 1.08 | 0.79 | 1.0 |
| `?workers=1` | 2 cores | 2.10 | 0.60 | 0.79 | 1.8 |
| `?workers=2` | 3 cores | 2.02 | 0.47 | 0.81 | 2.3 |
| `?workers=4` | 5 cores | 1.84 | 0.37 | 0.78 | 2.9 |

The page runs 1.4 times faster on 5 cores than on 1. Its study is not the benchmark's (the page
writes an output every minute and solves to a looser tolerance), so its times are not those of
the Node table. The page without isolation runs as the isolated page on one core.

## What it means

- On the default lobule a run of the demo takes about a quarter less time on 5 cores than on 1
  (here: 1.84 s against 2.57 s); the
  page says "N cores" and shows the cells, the transport and the total under the status.
- The cells are no longer the larger part of a run in the browser. The transport is the serial
  part, and on 19 lobules it is three quarters of the time with the pool. A parallel transport
  (PETSc beyond MPIUNI, or a domain split over workers) is the next step for larger lobules and
  needs a design of its own.

## Reproduce

```bash
scripts/wasm/build.sh --browser
for r in 0 1 2; do
  taskset -c 5-9 nice -n 10 node wasm/js/bench/pool.mjs --workers 1,2,4 --rings $r
done
```

The Chromium numbers come from the demo's bundle (`scripts/wasm/bundle.sh`) served as the browser
tests serve it, with `?workers=N` and `?coi=0`, and the times of the page's timing line.
