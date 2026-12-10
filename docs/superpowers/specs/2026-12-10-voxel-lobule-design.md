# The voxel lobule and the TPM models: design

Date: 2026-12-10. The user chose this direction on 2026-12-10: the voxel engine runs the same
idealized lobules as the PDE engine (the 2D hexagon and the 3D slab, voxelized, not a 1D
sinusoid), inside the same test app, so that results and run times can be compared side by side;
and the other TPM models are coupled in simple test cases with matched volumes. The user confirmed
the playback of this design ("go ahead, correct"). Items marked **(call)** are Claude's calls, made
for the user and open to correction.

## Intent

The voxel engine is meant to replace the PDE engine where speed matters. Before it can, it has to
give the same answer on a case where both engines run. The idealized lobule is that case: small,
well understood, and already in a browser app that anyone can run. Seeing both engines on the same
lobule, with the same study, shows whether they agree and how much faster the voxel engine is. The
other TPM models (`pkdb_models/tpm`) test that the coupling of cell models to transport is general,
not built around gadoxetate.

## Goals

1. **Several substances per compartment in the voxel engine.** A cell model may link any number of
   its species to fields, in the blood, the cells and the bile. Today the voxel engine links at most
   one species per phase (`crates/contracts/src/voxel.rs` around 1236-1246,
   `crates/voxel/src/cells/model.rs:593`), which refuses the SPT model (S_ext and P_ext) of the
   lobule demo.
2. **The voxelized lobule.** The voxel engine accepts the lobule scene of scene/1 (`format:
   "lobules"`: radius, rings, jitter, seed, the central and portal vein radii and tags, the
   zonation map) and builds a voxel grid from it:
   - 2D: a grid one voxel thick, no flux through its top and bottom faces. Results are reported per
     unit thickness so they compare with the PDE's 2D amounts (mM um^2).
   - 3D: the slab scenes of `testdata/studies/lobules3d` (`slab*.scene.json`), voxelized the same
     way.
   - Each voxel carries the fraction of it that is tissue (the vein discs cut out), as the engine's
     fractions do for vessels today. The portal and central walls are the boundaries the study's
     tags name: pressure and concentration conditions on the faces of the voxels that touch them,
     no flux through the outer cut (`field_cut`), as in the PDE.
   - Each voxel carries its zonation position (0 at the portal side, 1 at the central side) from
     the same zonation map the PDE samples, so the study's zonation maps of parameters apply per
     voxel (cell parameters per voxel are new in the voxel engine; see below).
   - No vessel trees in the lobule scene.
3. **One study, two engines.** A lobule study/1 (for example `testdata/studies/lobules/spt_batched.study.json`)
   runs on both engines. **(call)** One function in `contracts` maps a lobule study/1 to the voxel
   engine's study, refusing with a reason anything that has no voxel counterpart; the app and the
   tests call it, so there is one source of truth and no second study file to keep in step.
4. **Matched physics and volumes.**
   - Blood volume = porosity x tissue volume, cells = (1 - porosity) x tissue volume, per voxel, as
     the PDE sets `volumes.blood` and `volumes.cells` per element. A test checks that a lobule's
     total blood and cell volumes on the two engines agree within 1 % at the default voxel size
     **(call: 1 %, with the voxel size chosen to meet it)**.
   - The same diffusion, porosity, Dirichlet values on the portal wall, pressures on the walls,
     viscosity, cell model, parameters and time stepping where the engines allow.
   - **Anisotropy (call).** The PDE's lobule perfusion is anisotropic along the zonation gradient
     (`k_along` 0.0156, `k_across` 0.0175 um^2, an 11 % difference). The voxel engine's perfusion
     is isotropic, and a full permeability tensor on a voxel grid needs a wider stencil whose face
     flows no longer follow one pressure order, which the upwind sweep relies on. The comparison
     therefore runs an isotropic variant (`k_along` = `k_across`) on both engines; the app says so
     when it runs both, and the FEM-only mode keeps the anisotropic study.
5. **Implicit diffusion in the voxel transport.** At lobule scale the explicit diffusion bound
   makes the voxel engine unusable: 0.075 h^2/d is 2.7 ms at 5 um for the SPT diffusion of
   700 um^2/s (half that in partial voxels), against the study's 10 s step. The voxel transport
   gets implicit diffusion **(call: the advection sweep and an implicit diffusion step, split per
   step, the diffusion solved by the engine's geometric multigrid; its splitting error measured
   against a reference with a small step and stated in the docs)**. The same change removes the
   bound that `docs/methods/voxel/transport.md` names for 20 um windows ("sub-cycling or implicit
   diffusion, left to a later stage"), so it serves the speed track too.
6. **The app.** The lobule demo (`docs/demo/lobule/`) gets an engine choice: FEM, Voxel or Both.
   - The voxel engine runs in the browser too: its CPU path compiled to wasm, in the same worker
     pool and threads as the PDE build (`crates/slidesim-wasm`, `scripts/wasm/build.sh`,
     wasm32 with 4 GiB of memory). The voxel crate has no PETSc, so this is a new build target, not
     a port. The cell model runs on the path the PDE's wasm build already uses in the browser
     (sbmlsim-core's compiler), since the voxel engine's host C path (`sbmlsim-c`) needs a C
     compiler the browser does not have.
   - With Both, the two runs sit side by side with one time bar: the FEM panel in the existing live
     viewer, the voxel panel in the voxel viewer's slice view (2D) or volume (3D slab). Under them,
     the totals of each field over time from both engines on one plot, with their difference. Each
     panel names its size (triangles or tetrahedra; voxels and voxel edge) and its run time.
   - Every difference in setup between the two runs (anisotropy, voxel size, anything the mapping
     changed) is listed in the app beside the results, never silent.
7. **The TPM models in simple test cases.**
   - SBML from the `pkdb_models/tpm` factories, made the way `testdata/models/spt_liver_cell.xml`
     was made from `spt_liver` (no comp ports, no distrib draws, external protein as a parameter):
     spt, icg, iri, acetaminophen (`apap_liver_minimal`), fat (the droplet models) and tumor growth.
   - Each model gets a small study: one lobule (rings 0), 2D, short time, every external species in
     the blood linked to a field. It runs on both engines; a test compares the totals and the
     outflow at the central wall between the engines, with tolerances set from the measured
     convergence of the two engines on the SPT case.
   - A model the fast cell paths refuse (events, delays, algebraic rules on the batched and wasm
     paths; rates not homogeneous of degree 1 in the voxel engine's load check) is listed in the
     docs with the refusal it gets, not forced in.

## Settled after the builder check

- **The reference (call).** Neither engine is the truth by decree. Both are refined (voxel edge;
  mesh sizes) until their own results stop moving; the comparison is between the two converged
  results. A gap that does not close with refinement is a finding: its cause is found, a defect is
  fixed in the engine that has it, and a difference in the model (such as the anisotropy) is named
  in the docs and the app with its size. The FEM is the engine with the longer track record, so a
  gap is first looked for in the voxel engine.
- **The physics are the same kind.** The PDE lobule solves Darcy flow in a porous medium of
  porosity phi, and advection and diffusion of each field in the blood phase, with the cell models
  per element exchanging with it; the cells do not diffuse. The voxel engine solves the same: Darcy
  in the tissue (isotropic, finite volumes, `docs/methods/voxel/perfusion.md`), advection and
  diffusion in the blood, cell models per voxel. What it lacks is listed in the goals: pressure and
  concentration conditions on wall faces (today its pressure boundaries are the trees' roots and
  beads, its box faces closed), several species per phase, per-voxel parameters, implicit diffusion.
- **The headline study maps whole.** `spt_batched.study.json` maps without a refusal except the
  anisotropy: its zonation maps of `position` and `protein_ext`, the constant `pattern`, the
  `split_step`, the cell outputs and the fixed step. The voxel study's cell parameters, numbers
  only today (`crates/contracts/src/voxel.rs` around 1276), take zonation maps per voxel; the
  contract moves, the voxel cell paths (CPU, CUDA, wasm) take a value per voxel.
- **2D.** The grid is one voxel thick; the cell models keep their per-volume rates; amounts are
  divided by the voxel edge to compare with the PDE's per-area amounts. The multigrid coarsens only
  along axes with more than one voxel. The CUDA path runs 2D too.
- **Implicit diffusion replaces the explicit one**, no switch, no compatibility path. It keeps the
  engine's guarantees: two-point fluxes give an M-matrix, so backward Euler diffusion keeps
  concentrations non-negative; the balance stays closed; CPU = CUDA in double. Results move from
  today's within the splitting error, which is measured and stated; the stored regression extracts
  are regenerated once, with the reason in the commit.
- **The wasm target (call).** The 2D lobule with 0 to 2 rings and the 3D 75 um slab at their
  default voxel edges, within 4 GiB; the 150 um slab if it fits, else the app says why not.
- **The TPM models (call).** Every model is meant to run on both engines. Where a fast path refuses
  a model for a limit of ours (several species, a parameter map), the path is extended. Where a
  model needs what the fast paths do not support by design (events, delays, algebraic rules), it
  runs on the PDE's engine path and is listed for the voxel engine with its refusal.

## Non-goals

- A 1D sinusoid model.
- Vessel trees or bile in the lobule (the lobule has portal and central veins as boundaries only).
- The voxel engine on WebGPU compute in the browser.
- An anisotropic permeability tensor in the voxel engine.
- Changing the PDE engine's results or making it slower.

## Anti-goals

- A comparison whose setups differ without the app saying so.
- A second, hand-kept voxel copy of each lobule study.
- Compatibility paths: contracts move, every consumer moves (the one-species-per-phase restriction
  goes, it is not kept beside the new form).

## Approaches

For the app:
- **Voxel engine in the browser, CPU wasm, in the same demo (chosen).** Both engines run live on the
  same machine with the same controls, which is what "the same test app" asks for, and the run
  times compare like for like.
- Native voxel runs, stored, loaded in the demo. Cheaper, but the voxel side would not run live,
  and the run times would come from another machine.
- The voxel engine as WebGPU compute in the browser. Fastest in the browser, but a second
  implementation of the engine's kernels in WGSL to keep equal to CUDA and the CPU. Dropped.

For the study:
- **One lobule study/1 mapped to the voxel study by one function (chosen).**
- Two study files per case. Dropped: they drift.

## Constraints

- No backwards compatibility; schemas only via `cargo run -p contracts --example write-schemas`;
  never edit CHANGELOG.md or generated files by hand.
- Docs, comments, commits and PRs in plain English, never the em dash, never any agent attribution.
- Every wasm32 build has 4 GiB of memory.
- The voxel engine's existing guarantees stay: the closed balance, positivity, CPU = CUDA in double,
  determinism.
- Heavy runs on hu-gpu or hu-hpc, under their rules; the workstation's CPU budget holds.

## Left to the builder

- The default voxel edge for the 2D and 3D lobules (chosen to meet the 1 % volume match and the
  comparison tolerances).
- How the lobule's walls become voxel-face conditions in detail (partial voxels, the face
  conductances at a wall).
- The tolerances of the engine comparison, from measured convergence.
- The order of the work and the PR boundaries, with each PR useful on its own. A sensible order:
  several substances per compartment; implicit diffusion; the lobule scene and the study mapping
  with a native comparison test; the wasm build and the app; the TPM models.
