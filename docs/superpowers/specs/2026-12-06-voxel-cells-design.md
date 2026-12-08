# Voxel scale-up B: cell models and MRI on the voxel grid

Status: implemented (PRs #46, #48, #49 and #52), 2026-12-07; drafted 2026-12-06. A short design. It builds the voxel core
design's steps 3 and 4 (`2026-12-04-voxel-core-design.md`, sections "Cell models and coupling",
"Observation" and "Result store"), which stay the authority except where this document changes
them. It is built in parallel with scale-up A (`2026-12-06-voxel-multi-gpu-design.md`).

## Intent

The voxel engine moves gadoxetate through blood but has no cells yet, so it has no uptake, no
hepatocyte signal and no MRI. The user wants the gadoxetate cell model in every voxel at 100 um
on one card, as the first model on the way to many species and larger models.

## Goals

1. The gadoxetate liver model (`testdata/models/gdeobdtpa_liver.xml`, five states) in every
   tissue voxel, integrated on the GPU by the `cuda` target of sbmlsim-core (Rodas3, one thread
   per voxel), coupled to the transport.
2. MRI (spoiled gradient echo, fast water exchange, signal averaged over the fine voxels) and
   generic linear CT, as volumes at the MRI resolution and as region curves, as the core design
   describes.
3. Set 10 beads and set 10 trees at 100 um, 300 s, on one RTX 4090, with the cells, MRI and
   region curves, at least 10 % of the card free. The cells, their coupling and the MRI add
   at most 38 s to set 10 beads, the share the speed design left them (78 s for the whole run,
   40 s of it for the transport phases). With scale-up A's carried targets the whole run then
   meets 78 s.

## Non-goals

- Several species or models at once, models of 200-300 states, warp-per-voxel kernels: later.
- Several cards: scale-up A. The cell step is local to a voxel, so it partitions with no
  exchange; B only keeps its reductions in A's partition-independent shape.
- Comparison with the FEM (dropped 2026-12-06).

## Changes against the core design

- **Transport.** The transport is now the implicit upwind sweep (#43), not multirate. Strang
  splitting stays: half a split step of sweep steps, the cell models over the whole split step,
  half a split step of sweep steps. The split step is the study's `split_step` (required, 5 s in
  the shipped studies); it must be an even multiple of `time.dt`, the step of every field (0.25 s
  in the shipped studies), else the run refuses with a named reason. A `time.dt` above a field's
  diffusion bound is refused, not lowered. An output time inside a split step ends that split
  step early, as the transport already shortens its step to hit such times. Curve times do not:
  with cells the curve step (`voxel.curve_dt`) must be a whole multiple of the split step and
  defaults to it, so the curves are taken at the ends of split steps and the cells run every
  split step, not every second (the adaptive Rodas3 step, not the split, sets most of their
  cost). Fields the cells do not take up step straight to the next stop, as in a run without
  cells.
- **Balance.** The exchange per voxel is the change of the blood amount over the cell step, so
  the balance closes by construction, as the core design states; the run's bookkeeping gains
  the cell amounts per compartment.
- **Precision.** Float runs at rtol 1e-4 with the projection onto the model's conservation laws
  after each split step; double runs at rtol 1e-6 for the checks.
- **Where cells live.** Every tissue voxel holds a cell model; bead voxels are boundaries, not
  cells, and hold none, so the beads stay pure inflow conditions.
- **The lumen in MRI and CT.** The lumen's volume fraction is the voxel's sampled `f_lumen`; its
  concentration is the storage-weighted mean of the vessel pieces of the voxel's own (the pieces
  whose midpoint lies in it), or else of the group of pieces of the voxel nearest it through
  voxels with lumen (breadth first over the 26 neighbours; of the voxels reached in the same step
  the nearest by the distance of their centres, of equals the lowest), 0 where no such voxel is
  reached. The map from voxels to groups is made on the host from the clipping's pieces.
- **MRI resolution.** The MRI voxel is `2^m` fine voxels on a side. The signal is computed per
  fine voxel and stored as a field whose pyramid averages the signal, so level `m` is the MRI
  volume and coarser levels are coarser MRI; this also aligns with scale-up A's cuts at
  multiples of `2^L`.
- **Memory.** The cell states live per tissue voxel in the study's precision (20 bytes per
  voxel for five states in single); B adds at most 30 bytes per voxel to the run's peak.
- **Determinism.** Region curves and amounts are reduced per fixed chunk of the global voxel
  order and combined in a fixed tree, the rule of scale-up A, so they stay bit for bit the same
  when A splits the grid.
- **Dependencies.** slidesim uses the latest sbmlsim-core release; a fix the `cuda` target
  needs is made and released there first.

## Validation and gates

- The `cuda` target against the sbmlsim-core engine per voxel: double at rtol 1e-6 to 1e-5
  relative; float at rtol 1e-4 to 1e-3.
- The coupled run: GPU in double equals the CPU reference to 1e-10 relative; balance (blood,
  lumen, each cell species, inflow and outflow) closes to 1e-12 relative in double; no negative
  concentration; conserved pools drift less than 1e-6 per hour in float with the projection.
- MRI: a uniform field gives the closed-form signal; the signal of an MRI voxel is the mean of
  its fine voxels' signals; CT is linear in the concentrations.
- Performance and memory gates of goal 3, measured on hu-gpu.

## Settled by the designer (open to the user's correction)

- B is the core design's steps 3 and 4 together: cells and MRI/CT in one plan, since MRI needs
  the hepatocyte concentrations to mean anything.
- The 38 s budget for the cells, from the speed design's split of the 78 s target.
- The lumen's concentration from the clipped pieces, and MRI factors restricted to powers of
  two.
- Parallel with A: both touch the run loop, the summary contract and the store's fields;
  whichever merges second rebases onto the other.

## Left to the builder

- Kernel launch shape and register budget of the coupled cell step.
- Task order and PR split.
