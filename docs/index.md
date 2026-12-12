# voxstrata

[![ci](https://github.com/matthiaskoenig/voxstrata/actions/workflows/ci.yml/badge.svg)](https://github.com/matthiaskoenig/voxstrata/actions/workflows/ci.yml)
[![docs](https://github.com/matthiaskoenig/voxstrata/actions/workflows/docs.yml/badge.svg)](https://matthiaskoenig.github.io/voxstrata/)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](licenses.md)

voxstrata simulates spatial PDE-ODE systems on real tissue geometry. The geometry and the local
parameters come from whole-slide scans and spatial transcriptomics, preprocessed by
[slideviz](https://github.com/matthiaskoenig/slideviz). On this geometry, PDEs describe transport
(diffusion, perfusion along the sinusoids, advection), and every mesh element carries an SBML ODE
network which supplies local sources and sinks. voxstrata is written in Rust on
[PETSc](https://petsc.org) and [libCEED](https://libceed.org), solves on triangles in 2D and on
tetrahedra in 3D, runs on one process or many with MPI, and writes its results for ParaView and
for its [viewer](viewer.md) in the browser.

![Darcy flow over the H&E of a 1500 um field of a mouse liver](results/2026-11-m2-real-slide/velocity.png)

The Darcy flow through a 1500 um field of a mouse liver slide, from the portal walls to the
central walls, over the H&E of the field ([milestone 2 results](results/2026-11-m2-real-slide.md)).

## The pipeline

A slide passes three programs, joined by two contracts which voxstrata defines
([Contracts](contracts.md)):

<svg class="sim-diagram" viewBox="0 12 684 300" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="slideviz turns whole-slide images into a scene/1: the mesh and the maps. sbmlsim-core translates an SBML model into C code for the cells. voxstrata reads the scene, the study/1 and the model code, solves the Darcy perfusion, the transport of the fields and the cell models on the elements, coupled to each other, and writes VTU files, the result/4 store for the viewer and summary.json.">
  <defs>
    <marker id="sd-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/>
    </marker>
    <marker id="sd-arrow-accent" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--sd-accent)"/>
    </marker>
  </defs>
  <!-- the programs before voxstrata -->
  <g>
    <rect x="8" y="36" width="150" height="48" rx="6"/>
    <text x="83" y="57">slideviz</text>
    <text class="sd-sub" x="83" y="73">slides to mesh and maps</text>
    <rect x="8" y="236" width="150" height="48" rx="6"/>
    <text x="83" y="257">sbmlsim-core</text>
    <text class="sd-sub" x="83" y="273">SBML model to C code</text>
  </g>
  <line x1="164" y1="60" x2="188" y2="60" marker-end="url(#sd-arrow)"/>
  <line x1="164" y1="260" x2="188" y2="260" marker-end="url(#sd-arrow)"/>
  <!-- the inputs of a run -->
  <g class="sd-artifact">
    <rect x="194" y="36" width="130" height="48" rx="4"/>
    <rect x="194" y="136" width="130" height="48" rx="4"/>
    <rect x="194" y="236" width="130" height="48" rx="4"/>
  </g>
  <text class="sd-contract" x="259" y="57">scene/1</text>
  <text class="sd-sub" x="259" y="73">mesh, maps</text>
  <text class="sd-contract" x="259" y="157">study/1</text>
  <text class="sd-sub" x="259" y="173">fields, flow, cells</text>
  <text x="259" y="257">model code</text>
  <text class="sd-sub" x="259" y="273">C, QFunction</text>
  <line x1="330" y1="60" x2="354" y2="60" marker-end="url(#sd-arrow)"/>
  <line x1="330" y1="160" x2="354" y2="160" marker-end="url(#sd-arrow)"/>
  <line x1="330" y1="260" x2="354" y2="260" marker-end="url(#sd-arrow)"/>
  <!-- voxstrata -->
  <g class="sd-instance">
    <rect x="360" y="20" width="176" height="284" rx="10"/>
  </g>
  <text class="sd-title" x="448" y="40">voxstrata run</text>
  <g class="sd-module">
    <rect x="374" y="52" width="148" height="50" rx="6"/>
    <rect x="374" y="136" width="148" height="50" rx="6"/>
    <rect x="374" y="230" width="148" height="50" rx="6"/>
  </g>
  <text x="448" y="74">perfusion</text>
  <text class="sd-sub" x="448" y="90">Darcy, conservative flux</text>
  <text x="448" y="158">transport</text>
  <text class="sd-sub" x="448" y="174">flux limiting, BDF2, multigrid</text>
  <text x="448" y="252">cells</text>
  <text class="sd-sub" x="448" y="268">one model per element</text>
  <line class="sd-call" x1="448" y1="106" x2="448" y2="130" marker-end="url(#sd-arrow-accent)"/>
  <text class="sd-label" x="456" y="122">velocity</text>
  <line class="sd-call" x1="448" y1="192" x2="448" y2="224" marker-start="url(#sd-arrow-accent)" marker-end="url(#sd-arrow-accent)"/>
  <text class="sd-label" x="456" y="212">exchange</text>
  <!-- outputs -->
  <line x1="542" y1="96" x2="566" y2="96" marker-end="url(#sd-arrow)"/>
  <line x1="542" y1="166" x2="566" y2="166" marker-end="url(#sd-arrow)"/>
  <line x1="542" y1="236" x2="566" y2="236" marker-end="url(#sd-arrow)"/>
  <g class="sd-artifact">
    <rect x="572" y="72" width="104" height="48" rx="4"/>
    <rect x="572" y="142" width="104" height="48" rx="4"/>
    <rect x="572" y="212" width="104" height="48" rx="4"/>
  </g>
  <text x="624" y="93">VTU files</text>
  <text class="sd-sub" x="624" y="109">for ParaView</text>
  <text class="sd-contract" x="624" y="163">result/4</text>
  <text class="sd-sub" x="624" y="179">for the viewer</text>
  <text x="624" y="233">summary.json</text>
  <text class="sd-sub" x="624" y="249">balances, phases</text>
</svg>

- **slideviz** reads the slides, does the image analysis (tissue, lumina, zonation, necrosis),
  builds a 2D gmsh triangle mesh of a field with tagged walls (`portal_wall`, `central_wall`,
  `vessel_wall`, ...) and writes the `scene/1`: the mesh and raster **maps** over the tissue
  (`zonation`, `cyp2e1`, `necrosis`) as Zarr v3.
- **sbmlsim-core** translates the SBML model of one cell into C: point functions for its
  engine (CVODE, IDA), and a libCEED QFunction with a Rosenbrock integrator for the batched path.
- **voxstrata** reads the scene and the `study/1`, which names the fields, their coefficients
  (numbers or tables over maps), the perfusion, the cell model and the times. It reads the gmsh mesh
  of the scene, or meshes tagged polygons, ideal lobules or vascular trees itself, the lobules in 2D
  or as tetrahedra in 3D, the block around the vascular trees as tetrahedra
  ([Meshing](methods/meshing.md)).
  It solves the steady Darcy flow, then steps the fields and the cells, coupled by the driven
  coupling, and writes the fields, the pressure, the velocity and the cell states as VTU, the fields
  and the cell states with the mesh (2D or 3D) as the Zarr store `result/4` for viewers, and a
  `summary.json` with the flows, the mass balance and the time per phase.

Nothing in voxstrata is specific to an organ or a model: maps, tags, fields and models are data
of the contracts. "Portal", "central" and "zonation" appear only as names in the scenes and
studies of the liver.

## Milestones

| Milestone | What it brought | Results |
| --- | --- | --- |
| 0 | Spike: PETSc and libCEED driven from Rust in `wasm32-wasip1`, a 2D Poisson problem in wasmtime and Node, within 3.3e-16 of the native run | |
| 1 | Diffusion-reaction on slideviz meshes, P1 on DMPlex, libCEED operators, BDF2, geometric multigrid, MPI | |
| 2 | Maps in the scene, coefficients as tables over maps, anisotropic Darcy perfusion, advection with SUPG, mass balance | [Perfusion on a real slide](results/2026-11-m2-real-slide.md) |
| 3 | Conservative Darcy velocity, SBML cell models on every element (engine and batched libCEED paths), Strang coupling, performance | [Wall classes](results/2026-11-m3-wall-classes.md), [performance](results/2026-11-m3-performance.md) |
| 4 | Meshing in Rust (tagged polygons and parametric lobules), faster transport solves, the `result/1` output, the browser build in WebAssembly | [Meshing real slides](results/2026-11-m4-meshing.md), [transport solves](results/2026-11-m4-performance.md), [split step](results/2026-11-m4-split-step.md) |
| Driven coupling | The cells driven by their blood, positivity-preserving transport, the regimes of uptake | [Regimes and split steps](results/2026-11-driven-coupling.md) |
| Browser on all cores | The cells of the browser build on a pool of kernel workers, bitwise as one thread | [The browser on all cores](results/2026-11-browser-multicore.md) |
| Viewer v1 | The web viewer (WebGPU): the fields and cell values of a `result/1` store (`result/4` since the 3D lobules) or a live run on the mesh over time, the slide under it; on this site with an example result and as the lobule demo | [Viewer](viewer.md), [lobule demo](demo.md) |
| Native threads | The transport and the cells on the threads of a process beside MPI, bit for bit on every thread count | [The transport and the cells in parallel](results/2026-11-parallel.md) |
| Lobules in 3D | Tetrahedral meshes whose vessel walls Mmg's level-set mode cuts, the solvers of 2D on tetrahedra, the `result/4` store of 2D and 3D, the viewer's slice of a 3D result, native 3D examples, the 3D example on this site and 3D slabs in the lobule demo | [Meshes](results/2026-11-lobule-3d-meshing.md), [solvers](results/2026-12-lobule-3d-solvers.md), [examples](results/2026-12-lobule-3d-examples.md), [renderer](results/2026-12-viewer-3d-benchmark.md), [viewer and browser](results/2026-12-lobule-3d-viewer.md) |
| Vessel trees | The liver block meshed in tetrahedra around four vascular trees pruned at a radius, the terminals as carved beads or as points, the unmeshed lumina as a porosity field, the trees and their terminals written beside the mesh | [Meshing vessel trees](methods/meshing.md#vessel-trees) |

Later milestones bring GPUs (libCEED's CUDA and HIP backends) and 3D meshes from stacks of serial
sections, by the route of the 3D lobules; the cell models on the dosed slides, calibrated to their
necrosis, wait for larger hardware ([deferred](results/m3-dosed-slides.md)).

## Where to go next

- [Installation](installation.md): the native dependencies and the build.
- [Running a study](usage.md): the command line, the outputs and `summary.json`.
- [Viewer](viewer.md): the results in the browser, with an example, and the
  [lobule demo](demo.md), voxstrata run live in the browser.
- [Methods](methods/index.md): the numerics of transport, perfusion and the cell models.
- [Results](results/index.md): the milestone runs on real slides, with their numbers and figures.
