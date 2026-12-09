# Voxel runs that explain themselves: provenance, tubes, playback, reference runs

Status: approved 2026-12-09 (the user chose "metadata inside the store" and asked to perform the
updates).

## Intent

A voxel run's result must say how it came about, so that whoever opens it, in the voxel viewer or
with any Zarr reader, can answer: which simulation is this, on which voxels and with which tissue
composition, with which settings, how long did it take and on which machine, and for each variable
shown: where does it come from. The user's example: selecting `mri` must make clear how the MRI
signal is computed in the simulation, from which fields and compartments and with which
parameters, with their sources. The information is the simulation's (and its models'), so the
engine writes it while it runs; the viewer only shows it.

Beside that, the voxel viewer gets the vessel trees as tubes of their real diameters, playback
with speeds and a loop that plays smoothly, and new reference runs of the current engine (with
velocities and the metadata) to look at.

## Goals

1. **The run record** in every `result/3` store, at its root:
   - **simulation**: the study, the scene, the vessel set and the cell model (each its file name
     and SHA-256), and the run's command line;
   - **engine**: the slidesim version and the git commit it was built from (and whether the tree
     was clean), the build profile, the rustc version, the CUDA feature;
   - **voxels and composition**: the grid (origin, voxel size, dims, levels), the tissue voxels
     and their volume, the blood volume (porosity times tissue), the bile volume, the lumen volume
     per tree, the vessel graph (pieces, terminals and roots per tree, beads), the secreting voxels;
   - **settings**: the study as the run resolved it (every default filled in), so that nothing
     the run used is implicit: time and steps, precision, perfusion, bile, each field's transport,
     the cells (model, species links, split step, tolerances), the regions, MRI and CT protocols
     and the images' levels and times;
   - **runtimes**: the wall time of every phase and of every field's plan, steps and output, the
     start and end (UTC), the host's peak memory and each device's peak memory;
   - **infrastructure**: host name, operating system and kernel, CPU model, cores and threads
     used, host memory; per device its name, compute capability, memory, driver version, CUDA
     runtime version and the NVRTC version the engine compiled its kernels with; MPI ranks where
     the run had several.
2. **The inputs inside the store**: the study, the scene and the cell model (SBML) as files under
   `inputs/`, and the resolved study as `inputs/study.resolved.json`, so that a store copied
   alone still holds them. The vessel set is referenced (name, SHA-256, size), not copied (it is
   large and shared).
3. **A description per image** (field, cell state, observation, property), in the image group's
   attributes: its name for people, units, one paragraph of what it is, and its derivation: the
   method, the inputs (other images or the run's fields, with their compartments), the parameters
   (value, units, source with DOI where there is one) and the level it is computed at. Written
   by the engine next to the code that computes the image, so the description cannot drift from
   the computation:
   - fields: the transported concentration in its phase (blood or bile), the transport scheme;
   - cell states: the SBML species (id, name, compartment, units), the model's id, name and its
     annotated references (from the model's own MIRIAM/SBO annotations where it has them), the
     coupling (which field it exchanges with, the split step);
   - MRI: the spoiled gradient echo signal, R1 and R2* of each voxel from the tissue's
     relaxation and each agent's concentration per compartment (blood, cells, bile, lumen of each
     tree) times its r1 and r2* with the compartment's share of the voxel; TR, TE, flip, M0, T1,
     T2*, the field strength, the r1 per agent and compartment with its source (Ziemian 2021, the
     study's own value), and the level;
   - CT: the attenuation in HU from the concentrations and the agent's attenuation per mM;
   - properties: pressure (the Darcy solve: permeability, viscosity, the roots' pressures), the
     velocities (their definition), the fractions (how the capsules are rasterized), the bead tags.
4. **The viewer shows it**: an "About this run" panel (the run record in sections, the inputs
   downloadable), and per panel an information button on its variable (the description, the
   derivation with its parameters and sources). The legend's units come from the metadata. A
   store without the metadata (written before) says so instead.
5. **Vessel tubes**: the voxel viewer's volume and iso views draw the vessel pieces as tubes of
   their radii (the 3D viewer's tubes, `viewer/src/gpu3d/tubes.ts`), coloured by the lumen
   concentration of the panel's field or by tree, depth tested with the iso-surfaces and ending
   the volume's rays where a tube hides what lies behind it; the cutaway cuts them.
6. **Playback**: speeds (output times per second: 0.5, 1, 2, 5, 10), a loop toggle, and smooth
   playing: the next output times are loaded ahead of the playhead at the level the speed allows
   (the finest at which a time's bricks arrive within the step's interval), and the clock steps
   only when the next time has something to draw, so no frame goes blank or jumps back to coarse.
7. **Reference runs** of the current engine with all of the above, on hu-gpu: set 10 trees with
   the bile phase over 1800 s at 200 um and at 100 um, the same without the bile phase at 200 um,
   and the docs page's example (1000 um); kept in `/datam2/workspaces/slidesim-reference/` and
   listed in the docs with how to open them.

## Non-goals

- A standard provenance package (RO-Crate, W3C PROV): exportable from the run record later.
- Interpolating between output times during playback: the frames show the stored times.
- Copying the vessel set into each store.
- Provenance of the scene's own making (the vessel set's generation): the scene and vessel set are
  referenced by name and digest; their own documentation stays where it is.

## Anti-goals

- Metadata written by hand or kept apart from the code that computes the image: it would drift.
- A store that loses its explanation when copied (the reason for approach 1).
- Playback that stutters or blanks on this machine's integrated GPU.

## Approaches (decided)

1. **Inside the store (chosen by the user)**: the run record as root attributes, the inputs as
   files under `inputs/`, a description per image group. Self-contained; the viewer reads it
   where it reads the data.
2. Only in `summary.json` beside the store: little to build, lost when the store is copied, no
   per-variable descriptions.
3. A standard provenance package (RO-Crate/PROV): best for archives, heavy for the viewer; can be
   exported from 1 later.

## Constraints

- `result/3` grows by attributes and files only; readers that ignore them are unaffected. The
  contract and its docs (`docs/contracts.md`, `docs/methods/voxel/store.md`) describe every key.
- The store stays byte for byte the same on any number of threads except the run record's
  times, host and runtimes (documented; the tests that compare stores leave those out).
- No secrets in the metadata: no environment variables, no tokens; paths as file names (the
  absolute paths of the inputs are not written, their names and digests are).
- The infrastructure is read without root rights and without new system dependencies (procfs,
  `uname`, the CUDA driver API the engine already loads, NVRTC's own version call).

## Left to the builder

The attributes' exact key names and nesting (one `provenance` object under `slidesim`, sections
as above), how the per-image texts are composed in Rust, the viewer panel's layout, the playback
level rule's measurement, the tube colours' defaults.

## Settled for the builder (from the builder check)

- **When it is written**: the run record's fixed parts (simulation, engine, voxels, composition,
  settings, infrastructure) with the store's creation; the runtimes, the end and the peak memory
  when the run finishes (the root attributes written again by `Store::finish`). A run that fails
  leaves no store, as today.
- **Byte-identical stores**: the comparisons across thread counts leave out the record's
  `runtimes`, `infrastructure` and `run` (start, end, command line, threads) sections; everything
  else stays identical.
- **The commit**: taken at build time (a `build.rs` reading `git rev-parse HEAD` and whether the
  tree is dirty); a build without `.git` records the package version and `commit: null`.
- **The resolved study**: the contracts' structs serialized after loading (their serde defaults
  filled in), not the file as written; the file as written is the copy under `inputs/`.
- **Sources without a DOI**: given by their citation alone.
- **Model annotations**: the SBML model's id, name, and the MIRIAM references and SBO terms it
  carries (read with the SBML library the cells already use); a model without them says nothing
  more.
- **Where the texts go**: the run record under the root's `slidesim.provenance`; each image's
  description in its own group's `slidesim` attribute (small: a few KB); the inputs as plain
  files under `inputs/` (a Zarr reader ignores them; the viewer fetches them by URL).
- **Tubes**: the voxel viewer imports `viewer/src/gpu3d/tubes.ts` (one app, two pages: shared
  sources, as the voxel viewer already imports the colormaps and the device); the volume pass
  gets a depth input, as the 3D viewer's renderer does with `encodeSolids`.
- **Playback acceptance**: the perf gate on this machine's integrated GPU, the 200 um and 100 um
  reference runs, four panels: playing at 2 output times per second for 20 steps, no frame drawn
  without the current time's bricks at the playback level, and the steps' interval within 10 %
  of the speed's.
- **Reference runs**: started after the code merges, not part of the PR; the 100 um bile run took
  about an hour on one card before, so all four are run.
- **MPI**: rank 0 writes the record, with every rank's device in the infrastructure.
- **Contract**: stays `result/3` (the additions are attributes and files); the viewer says
  "not recorded" for a store without them.

## Calls made without the user (correct them while reading)

- The host name is recorded (the user asked for the infrastructure); paths are not.
- The cell model is copied into the store (small: about 100 KB); the vessel set is not.
- Playback speeds as output times per second; the default 1, loop off.
- Reference runs in single precision on one RTX 4090, as the earlier bile runs.
