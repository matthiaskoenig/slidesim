# Vessels, pressure lines and flow arrows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show the vessel trees, the pressure lines and the flow arrows of a run's perfusion in the 3D view, with per-object opacity and per-tree filters.

**Architecture:** `slidesim run` writes two new groups into `result/2` (`flow`: steady pressure per point, Darcy velocity per cell; `vessels`: tree segments). The viewer reads them; draws tubes as instanced tapered cylinders, pressure contours as lines on the cut face and the boundary, and arrows as instanced 3D glyphs, all in `viewer/src/gpu3d/` beside the existing passes.

**Tech Stack:** Rust (crates/simulation, crates/slidesim, crates/contracts), TypeScript/Vue 3, WebGPU/WGSL, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-03-slidesim-viewer-flow-design.md`

Branch `feat/viewer-flow` stacks on `feat/viewer-3d-volume` (iso and volume land first); their later fixes are merged in.

## Global Constraints

- Units um, s, mM, Pa; velocity um/s.
- `result/2` groups `flow` and `vessels` documented in docs/contracts.md and the schema; absent means none; no compatibility paths.
- Tree colours: A arterial red, P portal violet, V venous blue, B biliary green (the walls' `TAG_COLOURS`).
- Turning the seven lobules stays < 16 ms per frame with tubes, pressure lines and arrows on (local perf gate).
- Arrows and contours recompute only when the clip, the field or the levels change; never per frame; no long main-thread block.
- The 2D view, cutaway, iso and volume pictures unchanged when the new features are off.
- Repo rules: conventional commits, no em dash, no agent attribution, flakes fixed at the root, heavy runs through the machine wrapper; heavy simulations on hu-gpu.

## Review Focus

1. A store without `flow` or `vessels` (older examples, 2D results): no controls appear, nothing breaks.
2. Arrows where the velocity is zero or tiny (stagnant tissue): no NaN, no giant arrows; the legend states the scale.
3. Trees reaching far beyond the block: clipped to the box by default; the fit of the default view unchanged.
4. Pressure constant over a region (Dirichlet walls): no degenerate contour spam.
5. Many segments (vessel sets 1000/10000: thousands of segments): tubes stay within the turning gate.

---

### Task F1: `flow` in result/2 (Rust)

**Files:** crates/simulation/src/result.rs (writer), the run path in crates/slidesim/src/run.rs, docs/contracts.md, the result schema (as the repo keeps it, `write-schemas`), crates/contracts tests.
**Produces:** `flow/pressure` (f64 per point, Pa, attrs units) and `flow/velocity` (f64 [cells, d], um/s, the cell mean of the conservative velocity), written once at setup when the study has perfusion; 2D and 3D.
- [ ] Failing contract test: a perfusion study's store has `flow/pressure` (point count) and `flow/velocity` ([cells, dim]); a study without perfusion has no `flow`; the values equal pressure.vtu's pressure and the cell mean of the velocity to 1e-12 relative.
- [ ] Implement; MPI: gathered as the fields are; bitwise the same on 1 and N ranks where the fields are.
- [ ] Docs, schema; `scripts/check.sh --fast` green; commit `feat(simulation): the steady perfusion in result/2`.

### Task F2: `vessels` in result/2 (Rust)

**Files:** crates/simulation result writer, crates/slidesim run path for vessels scenes, docs/contracts.md, schema, contract tests.
**Produces:** `vessels/start` (f64 [n,3] um), `vessels/end` (f64 [n,3] um), `vessels/radius` (f64 [n] um), `vessels/tree` (u8/u16 [n] index), attr `trees` (names, e.g. A, P, V, B) for a vessels scene; none otherwise.
- [ ] Failing test on the vessels_10 scene (a small run or the mesh path that a run uses): segment count and trees equal the mesher's `SegmentRow`s / `vessels.vtp`.
- [ ] Implement, docs, schema, check.sh --fast; commit `feat(simulation): the vessel trees in result/2`.

### Task F3: Viewer reads flow and vessels; pressure as a variable; probe

**Files:** viewer/src/source/{types,zarr,live}.ts, the variable list (vars.ts), ProbeReadout, ResultViewer, tests.
- [ ] Source types `flow?: { pressure: Float64Array; velocity: Float64Array }`, `vessels?: { start, end, radius, tree, trees }`; zarr reader; live source passes them if the live run writes them (else none).
- [ ] "pressure" (Pa) selectable as a nodal variable in every view (2D slice and 3D), time-independent.
- [ ] Probe shows pressure and the velocity vector (um/s, magnitude and components) at a pinned point when `flow` exists.
- [ ] Tests (unit + e2e on a fixture store with flow and vessels); commit.

### Task F4: Vessel tubes

**Files:** viewer/src/gpu3d/tubes.ts, shaders/tube.wgsl, renderer3d.ts (a pass), MeshView3d/ToolBar (tree checkboxes, Vessels opacity), view3d.ts (URL `trees=`, `vop=`), tests, perf.
- [ ] Instanced tapered cylinders (tessellation fixed, e.g. 12 sides), lit like the surface, tree colour, clip plane, box clip; opacity slider (opaque by default, blended correctly with the tissue at its opacity); picking a tube reports tree and radius in the probe.
- [ ] Tests: a fixture of known segments draws at known pixels; tree filter hides a tree; clip cuts a tube; perf with 10^4 segments; commit.

### Task F5: Pressure lines

**Files:** viewer/src/gpu3d/contours.ts (+ shader or worker), renderer3d.ts, controls, URL `plines=1`, tests.
- [ ] Contours of the nodal pressure at N evenly spaced levels (default 10) on the cut face (from the slicer's cut) and on the boundary surface, drawn as lines (the line pass), recomputed on clip/field change only; a CPU reference (marching triangles) as the oracle.
- [ ] Tests: a linear pressure gives straight equally spaced lines at the exact positions; commit.

### Task F6: Flow arrows

**Files:** viewer/src/gpu3d/arrows.ts, shaders/arrow.wgsl, renderer3d.ts, controls (Arrows opacity, Flow arrows checkbox), legend (speed scale), URL, tests, perf.
- [ ] On the cut face: a grid of arrow feet (stated spacing), each locating its tet (TetLocator in a worker or a GPU pass), the in-plane velocity, length = a·log(1 + |v|/v0) with a and v0 stated in the legend, colour by speed; zero speed draws nothing.
- [ ] Volume mode: sparse 3D arrows on a coarse grid with the full velocity.
- [ ] Tests: a uniform velocity gives parallel equal arrows along it; a known shear gives the expected lengths; perf; commit.

### Task F7: Tissue opacity, examples, docs, release

**Files:** the opacity label ("Tissue"), docs/viewer.md, docs/examples.md, docs/viewer/vessels/index.html defaults (trees on, flow arrows on), .github/workflows/docs.yml (new release pin), scripts/examples/vessels_ged.sh.
- [ ] Rerun the GED study on hu-gpu (16 ranks, Open MPI) with the new groups; check bitwise equal fields to 174a949's store; publish data release `example-vessels-ged-<sha>` (controller), update the pin.
- [ ] Perf: turning the seven lobules with tubes (none there), lines and arrows on < 16 ms; GED block with everything on reported.
- [ ] Screenshots 1280/390 light/dark of the vessel page and the 3D lobule with pressure lines and arrows; commit.
