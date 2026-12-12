# The 3D renderer benchmark

Which renderer shows a slice of a large 3D result fastest: the viewer's own WebGPU passes, with
the slice computed on the CPU or on the GPU, or vtk.js. The results and the decision are in
`docs/results/2026-12-viewer-3d-benchmark.md`.

The candidates, each fed the same result/4 store of the Kuhn box (`scripts/fixture-result.ts`
`fixtureBox3d`, `6 n^3` tetrahedra, S and P linear, one cell value per tetrahedron, the facet
tags `portal_wall` and `central_wall`):

- **A**: `src/slice/slice.ts` `sliceTets` on the CPU in a Web Worker (`worker.ts`), the slice
  drawn by the viewer's mesh and line passes (`frame.ts`);
- **B**: the slice in a WebGPU compute shader (`src/slice/slice.wgsl`, `gpu-slice.ts`), drawn by
  the same passes from its buffers with indirect draws, nothing read back;
- **C**: vtk.js drawing A's slice as `vtkPolyData` in its WebGL2 view (`vtk.ts`); **C-webgpu**
  the same in its WebGPU view. vtk.js has no tetrahedra (no unstructured grid), so it cannot cut
  the mesh itself: its `vtkCutter` cuts poly data into lines, its `vtkCutterMapper` draws the
  contour of surfaces.

Each time is from the call to the frame done on the GPU (`onSubmittedWorkDone`; a one-pixel read
for WebGL), in ms: the store opened and the candidate set up (`load`), the slice at mid-height
drawn (`first`), each of the slider's positions from bottom to top (`move`), a new field or new
cell values on the same plane (`time step`, `cell step`), a pan. The JS heap is the page's after
a collection; the GPU bytes are the buffers alive, counted where they are made.

## Run

Local only: the numbers depend on the machine (CI runs none of it). From `viewer/`, once the
machine has room (a 1-minute load below 16, better below 10, and 12 GB free), on its idle CPUs
(`IDLE`, a `taskset` list such as `0-7,11,13-19`), in a scope whose memory is capped:

```bash
confined() {
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -- \
      taskset -c "$IDLE" nice -n 10 "$@"
}
confined node bench/run.ts                          # all: hardware and SwiftShader, n = 70 and 55
confined node bench/run.ts --backends hardware --n 70 --candidates A,B --loads 5
```

The runner type-checks with `bench/tsconfig.json` (`npm run typecheck`): it runs under Node's type
stripping, which takes its imports with their `.ts` extensions.

It writes the stores once into `--cache` (default `$TMPDIR/voxstrata-bench-box3d`, about 250 MB for
n = 70 and 55), serves them and the page (`bench/slice.html`, Vite's dev server on port 5187, not
part of the build), runs each candidate in a fresh headless Chromium per adapter, prints the
medians as a table and writes every sample to `--out` (default `bench-results.json`).
`--backends hardware` takes the machine's GPU (Vulkan), `swiftshader` the CPU implementation
the end-to-end tests use.
