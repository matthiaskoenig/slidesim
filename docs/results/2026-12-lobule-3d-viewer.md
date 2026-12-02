# The 3D viewer and the browser slab

Status: 2026-12-02, slidesim branch `feat/lobule-3d-c` (part C of the 3D lobules, spec
`docs/superpowers/specs/2026-11-29-slidesim-lobule-3d-design.md`: the viewer and the slab in the
live demo). The measurements of the viewer's slice of a 3D result in its page, and of the 3D
lobule meshed and run by the browser build: its agreement with the native build, its memory and
its first frame. The renderer was chosen before, in [the 3D renderer
benchmark](2026-12-viewer-3d-benchmark.md); the sizes of the meshes are those of [the meshes of
3D lobules](2026-11-lobule-3d-meshing.md).

Verdict:

- **A slider move on 10^6 tetrahedra stays under 100 ms in Chromium.** In the viewer's page, from
  the input to the frame of the new plane, the median is 16.6 to 24.4 ms in every run on an
  integrated GPU (Intel UHD 770), against the spec's 100 ms. On SwiftShader, the software
  renderer of CI, it is 300 ms, which is recorded and not gated.
- **The browser build meshes and runs a 3D lobule as the native build does.** The small lobule
  (18,402 tetrahedra) is meshed in wasm bit for bit as natively, quality included, and its tracer
  run gives the native fields bitwise. The two slabs of the demo have the native counts of
  tetrahedra (32,035 and 63,974).
- **The first frame of the demo's slab comes within 60 s.** From Run to the slice at output time
  0 on the 75 um slab: 10.2 to 11.1 s on the integrated GPU, 10.7 to 12.4 s on SwiftShader.
- **The memory is the solver's, about 24 kB per tetrahedron and field.** The demo's study (S and
  P with the SPT cells) peaks at 1804 MiB on the 75 um slab and at 3658 MiB on the 150 um slab,
  in wasmtime, Node, Chromium and Firefox alike. The 75 um slab fits in 2 GiB, so it is the
  default of the demo; the 150 um slab needs the 4 GiB of wasm32, which the browser build may use
  since part C. A run of 30 minutes takes about a minute on the 75 um slab and 86 to 115 s on
  the 150 um slab.

## The slice in the page

`viewer/e2e/slice.perf.ts` opens the viewer's page on the Kuhn box of 998,250 tetrahedra (the
fixture `fixtureBox3d`, `n` 55) and moves the slider 21 times from 1 % to 99 % of the extent,
between the layers of vertices. Each move is timed from the input event to the frame that shows
the new plane: Vue, the slice in the compute shader, the read-back of its size, the gathering of
the colours, the draw and the status. Gate: a median under 100 ms on the machine's GPU.

| Run | Median | p90 |
| --- | --- | --- |
| slice shipped (task 5), load 4.9 | 16.7 ms | 20.3 ms |
| slice shipped (task 5), load 3.6 | 16.6 ms | 18.7 ms |
| edges faded by the size of their cuts (task 8), first run | 24.4 ms | 31.9 ms |
| A/B, before the fade, mean of 3 rounds back to back, load 0.65 to 0.83 | 20.1 ms | 31.6 ms |
| A/B, with the fade, mean of 3 rounds back to back | 21.6 ms | 31.8 ms |

The GPU is an Intel UHD 770 (WebGPU adapter `intel gen-12lp`), in Playwright's Chromium on Vulkan.
The fade of the edges costs about 1.5 ms (7 %), within the noise of one run; the runs of task 5 and
the first run of task 8 were at other times and loads (4.9 and 3.6 for task 5). On SwiftShader the
median is 300 ms (p90 344 ms): without the pass of the edges 66 ms, so the cost is rasterizing about
10^5 antialiased edge quads on the CPU. The timing gate is local; CI runs the slice tests on
SwiftShader without a time limit.

The 3D example on this site ([Viewer](../viewer.md#the-3d-example), one lobule of 300 um height,
130,505 tetrahedra) loads 2.36 MB in 55 requests for its first view (the mesh, the elements of the
cells and S at time 0) and draws its first frame after 762 ms on SwiftShader.

## The slab in the browser

`wasm/host/tests/lobule3d.rs` runs the browser build in wasmtime, as a page runs it.
`lobule_3d_runs_in_the_browser_build` runs the tracer of the small 3D lobule
(`lobules3d/small.study.json`, 18,402 tetrahedra) natively and in wasm: on the native mesh the
fields agree bitwise (the test allows 1e-5 of the maximum), and meshed in wasm (Mmg's
`mmg3d` and its level-set mode) the mesh is the native mesh bit for bit, `quality.json` equal, and
the fields again bitwise.

The peak of the wasm memory (`memory.data_size` at the end of the run, wasmtime, to the second
output time at 60 s unless noted), on the slab of 150 um (`slab.scene.json`, 63,974 tetrahedra)
and on lower slabs of the same lobule:

| Slab | Study | Peak |
| --- | --- | --- |
| 150 um | one field, diffusion only, no flow | 1615 MiB (1618 MiB on the native mesh) |
| 150 um | the tracer with flow (`perfusion_one`), after the setup | 1891 MiB |
| 150 um | S and P with flow, no cells | 3395 MiB |
| 150 um | the demo's study, S and P with flow and the SPT cells | 3637 MiB after the setup, 3658 MiB at 60 s |
| 150 um | three of the runs above on libCEED's `/cpu/self/ref/serial` backend (tried, not kept) | 1580, 1629 and 3380 MiB: no material saving |
| 75 um (32,035 tetrahedra) | the demo's study | 1804 MiB |
| 60 um (22,907 tetrahedra) | the demo's study | 1316 MiB |

The memory grows with the fields, not with Mmg: one field without flow takes the same on the
native mesh as on the mesh made in wasm. Each field takes about 24 kB per tetrahedron, in the
element vectors and the quadrature data of libCEED's operators, natively too ([the native 3D
examples](2026-12-lobule-3d-examples.md#memory)); libCEED's reference backend saves nothing
material. So the 75 um slab, which fits in 2 GiB, is the demo's default ([Lobule
demo](../demo.md)), and the 150 um slab is its second 3D scene.

The 150 um slab with the demo's study on every host:

| Host | Run | Peak | Wall time |
| --- | --- | --- | --- |
| wasmtime (host test) | to 60 s | 3,836,084,224 B (3658 MiB) | setup 23.6 s on a quiet machine, 71.1 s on a busy one |
| Node 24 | to 60 s | 3,835,494,400 B (3657.8 MiB) | 41 s |
| Chromium 158 (WebGPU on the UHD 770) | 30 min, 3 cores | 3,835,494,400 B (3657.8 MiB) | 115 s from Run (cells 12.6 s, transport 61.9 s) |
| Firefox 159 (headless, no WebGPU on Linux) | 30 min, 3 cores | 3,835,494,400 B (3657.8 MiB) | 86 s from Run |

The totals of the panel are the same in Chromium and Firefox. Firefox on Linux has no WebGPU, so
the viewer shows its note in place of the slice. The 75 um slab ran its 30 minutes in Chromium
(hardware WebGPU, 3 cores) in 61.9 s and 65.4 s, in two runs on a shared machine; the second
ended with a memory of 1,899,823,104 bytes (1811.8 MiB), 8 MiB above the peak at 60 s, 236 MiB below
2 GiB. The memories of the kernel workers are separate and not counted.

Before part C, Mmg capped its own allocations in wasm at half of the address space
(`slidesim_mmg_memory_limit` of `slidesim-probe.wasm` read 2,147,483,647). Its patch now gives it
the whole address space (4,294,967,295), so that the host's cap is the limit which holds. The
150 um slab ran within 4 GiB with the old cap too: Mmg's own allocations stay below about 0.5 GiB
on these meshes. A run past the cap fails with an error that names it and what failed; under a cap
of 3 GiB: "needs more memory than its maximum of 49152 wasm pages (3072 MiB): a memory was to grow
to 3111 MiB; what failed: memory allocation of 71650880 bytes failed".

## The first frame

`viewer/e2e/live-slab.perf.ts` (the project `perf`) opens the demo on `?scene=slab3d` and times
Run to the first frame on the slice at mid-height (the mesher, the setup and output time 0). Gate:
60 s on the machine's GPU.

| Renderer | First frame |
| --- | --- |
| Chromium, WebGPU on the UHD 770 (three runs) | 10.2 s, 10.7 s, 11.1 s |
| Chromium, SwiftShader (five runs, not gated) | 10.7 s to 12.4 s |

## Reproduce

Every command from the root of the repository. The browser build and its host (the wasm
dependencies of `scripts/deps/build-wasi.sh`, then `scripts/wasm/build.sh`):

```bash
CARGO_TARGET_DIR=target/wasm/host cargo test --manifest-path wasm/host/Cargo.toml \
    --test lobule3d -- --nocapture          # the agreement, the slabs and their peaks
npm test --prefix wasm/js                   # slab_meshes_in_node: the 150 um slab in Node
```

The timing gates of the viewer (`npm ci --prefix viewer` first; the hardware GPU if Chromium finds
one, SwiftShader otherwise; `SLIDESIM_PERF_BACKEND=swiftshader` forces it):

```bash
npm run e2e:perf --prefix viewer            # the slice on 10^6 tetrahedra, the slab's first frame
SLIDESIM_PERF_TALL_MINUTES=30 npm run e2e:perf --prefix viewer   # the 150 um slab for 30 min
```

The runs of this page were confined to the least busy CPUs with `taskset -c` and `nice -n 10`
(and `systemd-run --user --scope -p MemoryMax=...`), which the commands above leave out.
