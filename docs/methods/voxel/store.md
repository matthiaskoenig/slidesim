# Result store: result/5

!!! success "Implemented"

    `result/5` is written with the properties of a run (pressure, lumen and tissue fractions,
    the held voxels' tags, for a lobule its zonation, the tissue's Darcy velocities, with the bile
    phase the bile's pressure and velocities), each field's concentration in the blood at every
    output time, with cells the concentration of each species state the cells store, with MRI
    and CT their images, the vessel pieces with their flows and the fields' lumen concentrations
    (none for a lobule), and the totals at every curve time, the regions' among them
    (`crates/voxel/src/store/`). The voxel viewer reads the pyramids, a flat store of a 2D lobule
    in its slice view ([Viewer](../../viewer.md#the-voxel-viewer)). The contract itself, key by
    key, is on the page [Contracts](../../contracts.md#result5).

A voxel run writes `<out>/result.zarr` and `<out>/summary.json`. One field at one time is large
(about 6 GB in single precision for a liver at 20 um), so a reader never holds a field in memory:
the store is a set of multi-resolution pyramids in chunks, as the viewer already reads whole-slide
images in 2D.

## Format

The store is a Zarr v3 hierarchy ([Zarr v3 core specification](#references)) whose images
follow OME-Zarr 0.5, the next-generation file format of the Open Microscopy Environment
([Moore et al. 2021](#references); [Moore et al. 2023](#references); [OME-NGFF 0.5](#references)):

- the root attributes `voxstrata` hold the contract (`result/5`), the grid (`min_um`, `voxel_um`,
  `dims`), the output times, the names of the fields and properties, `mri_level`, the level
  of the image `mri` that is the MRI volume (`null` without MRI), and `provenance`, the record
  of the run ([The record of a run](#the-record-of-a-run)); a store written before the rename (the
  contract of the old number, or a root with the old key and no `voxstrata`) is refused with the
  message of `contracts::PRE_VOXSTRATA_REFUSED` (`Store::read_meta`);
- `inputs/` holds the run's input files as plain files, which a Zarr reader ignores and a viewer
  fetches by their URL: the study and its scene with their paths cut to their file names, with
  cells the cell model as written, and `study.resolved.json`, the study as the run loaded it;
- `fields/<name>` (axes `t, z, y, x`) and `properties/<name>` (axes `z, y, x`) are OME-Zarr
  multiscale images: level \(\ell\) is the array named by its number (`0`, `1`, ...), of `float32`
  with fill value NaN, and its coordinate transformations are the scale \(2^\ell h\) and the
  translation \(\mathbf{x}_{\min} + 2^{\ell} h / 2\) per space axis (the centre of its first
  voxel); the time axis is in seconds (unit `second`) with the output times' step where the times
  are uniform, and otherwise, as with the shipped studies' 0, 5, 15, 30, 60, 120 and 300 s, the
  index of the output time (scale 1, translation 0) and has no `unit`, so that a viewer does not
  show the indices as seconds; the times are those of the root attributes `voxstrata.times`;
  each image group's attribute `voxstrata` is its description
  ([The description of an image](#the-description-of-an-image));
- the fields are the study's by their ids, then with cells `cells.<state>` per species state the
  cells store, then with `voxel.mri` the image `mri` and with `voxel.ct` the image `ct`
  ([Observation](observation.md));
- the properties are `pressure`, `lumen_fraction` and `tissue_fraction`; with beads and for a
  lobule `held_tag`, the tag of the held voxels, 0 none and \(k\) the \(k\)-th name of its group's
  attribute `tags` (`A_terminal`, `P_terminal`, `V_terminal` of the beads; `portal_wall`,
  `central_wall` of a lobule's veins); for a lobule `zonation`, its position from 0 at the portal
  field to 1 at the central vein (NaN without tissue), the map of the cells' tables
  ([Geometry](geometry.md#lobules)); then the velocities and, with the bile, its pressure and
  velocities;
- a 2D lobule is one voxel thick, and so is every level of its images (their `z` extent 1);
- `vessels/` holds the pieces of the trees' graph (end points, radius, tree, flow) for a viewer's
  tubes and, per field, `vessels/<field>`: the concentration in each piece's lumen at every
  output time (`[T, n]`, NaN in the beads mode, which does not transport the trees); a lobule,
  which has no trees, has no `vessels/`;
- `totals/` holds the time courses at the curve times `totals/time` (every `voxel.curve_dt`
  and `time.end`): per field the amounts in the blood and in the lumen, the amount that entered
  and left through each tag, the continuity amount and the balance residual
  ([Transport](transport.md#in-a-run)); with cells the field's amount in the cells, in its
  balance, and each stored species' amount in them (`cells.<state>.amount`,
  [Cell models](cells.md)); with regions, MRI or CT per region (`all`, the whole grid, first)
  the amounts and the mean concentrations in each compartment, the mean MRI signal and the mean
  attenuation (`region.<r>.*`, [Observation](observation.md#region-curves)).

## The record of a run

A store says what made it, so that a copy of it explains itself without the machine it was
written on (`crates/voxel/src/provenance/`). The record is written with the store: its fixed parts
as the store is created, once the perfusion is solved, and its runtimes and its end as the run
finishes, when the root attributes are written again. A run that fails removes its store, the
record with it.

- **The inputs** (`simulation`): the study, its scene and the cell model by their own file
  names, whatever they are, each with the SHA-256 and the size of the bytes of its file as the
  run read it (the study and the scene those the run loaded) and the path of its copy under
  `inputs/`; the vessel set, which can be large, by its directory's name, the size of the files
  the run reads of it (`graphs/A.arrow`, `P`, `V`, `B` where the set has it, bile phase or not,
  and `T`) and the SHA-256 of their listing as `sha256sum` prints it in the set's directory (that
  of `sha256sum graphs/*.arrow` for a set of exactly these files), not stored. A copy has a plain
  name of its own: the file's name with each character but ASCII letters, digits, `.`, `_` and
  `-` and a leading `.` made `_`, and `-2`, `-3`, ... before its first `.` where two copies
  would share it (`my plain.study.json` is stored as `my_plain.study.json`). The copies of the
  study and the scene have each of their paths (the study's `scene` and `cells.model`, the parts
  of its PETSc options with a `/`, the scene's mesh and maps) cut to its file name, the study's
  scene and cell model named by their copies, the rest as written: they name no directory of the
  machine, and the stored study loads with the stored scene and model beside it. Their digests
  are of the original files, not of the copies. The cell model is copied as written. The
  record's `settings` are the study as the run loaded it, written back by its contract (which
  leaves out what it writes no default of: a field's `porosity` 1, a missing `voxel` section, an
  MRI agent's absent `r1`), its paths cut as in the copies, the content of
  `inputs/study.resolved.json`: it loads again from the store, its scene the copy beside it.
  What the run resolved beyond the study is in `run` (the device and the precision asked for and
  used) and in the images' descriptions, each value with its source.
- **The engine** (`engine`): its version, the git commit and whether the source had changes
  beyond it, read when it was built, its build profile and the Rust compiler.
- **The grid and its composition** (`voxels`, `composition`): the grid and the dims of each level;
  the voxels with tissue (a tissue fraction above 0, outside the beads) and the tissue's volume,
  \(\sum_i \theta_i h^3\) over them in a fixed order, the same on any number of threads; the
  blood's volume, the tissue's times the porosity of the study's first field of the blood phase,
  and the bile's, the tissue's times the bile's fraction; per tree the run simulates (none with
  beads) the lumen volume of its pieces whose midpoint lies in the grid, its pieces, terminals and
  roots; the held voxels (in the beads or in a lobule's veins), and with the bile those that
  secrete.
- **The run** (`run`, `runtimes`): its start and end (UTC), the command line, each argument with a
  `/` cut to what follows its last `/`, the threads and the processes, the device asked for and
  the one used, and the precision the study asks for and the one the run computed in (double on
  the CPU); the wall time of each phase
  of the summary as the store finishes (the summary's `output` and `total` also hold the last
  write of the record) and of each field's plan, steps and output, the most memory the process
  held in the host's RAM, and on a CUDA device the most bytes the run's buffers held there at
  once.
- **The machine** (`infrastructure`): the host's name, operating system, kernel, CPU, all its
  logical CPUs and its memory, and each CUDA device of the run with the versions of its driver,
  its CUDA runtime and NVRTC. A device's index is its ordinal in the run's process, among the
  devices `CUDA_VISIBLE_DEVICES` shows (card 1 of the host is device 0 with
  `CUDA_VISIBLE_DEVICES=1`); its PCI bus id and UUID name the physical card.

The record and the copies of the inputs name no path of the machine: the inputs are named by their
files, the copies' paths and the command line's arguments are cut as above. The record's `run`,
`runtimes` and `infrastructure` differ from run to run; the rest of the store is the same byte for
byte on any number of threads.

## The description of an image

Each image says what it is, in its group's attribute `voxstrata` (`ImageInfo`, schema
`schemas/image-info.schema.json`; `crates/voxel/src/provenance/images.rs`): the name to show
(`long_name`), its `units`, its `kind` (a field, a cell state, an observation or a property), a
paragraph of what it shows (`description`), and its `derivation`: the method, the inputs (the
fields, images and properties it is made from, each in its compartment and with its role), the
parameters (each with its value, units and source: a citation with its DOI where it has one) and
the level it is made at. The run makes each from the values it computes the image with, as it
makes the image, so the description cannot drift from the computation:

- a field: its concentration in its phase (the blood or the bile) and in the lumen of the vessel
  pieces of its phase's trees the run has (none with beads), the transport scheme, the flows
  of its phase's Darcy solve and its inflows, the cells' exchange with it, its diffusion
  coefficient, its phase's share of the tissue, its start and the step;
- a cell state (`cells.<state>`): the SBML species (its id, its name, its compartment and where
  that lies in a voxel, the units of its concentration, which the image holds also of a species
  the model holds as an amount), the model's id and name and the MIRIAM references and the SBO
  term of its own annotation where it has them (not its creators), the coupling (the fields its
  linked species exchange with) and its split step, tolerances and the study's parameters;
- `mri` and `ct`: the signal and how it is made, each agent's concentration per compartment it
  reads (the blood, the lumen of each tree the run has, the cells, the bile) and its coefficients
  with their sources ([Observation](observation.md#mri-spoiled-gradient-echo)), the MRI at its
  level;
- a property: the pressures from their Darcy solves (the viscosity, the permeability, the
  boundaries' pressures; the bile's secretion and B's root; the relative residual the run solved
  them to), the velocities from the pressures,
  the fractions from the 64 samples of a voxel against the vessels' capsules (a lobule's against
  its veins and its boundary), the held voxels' tags, a lobule's zonation from its geometry.

A value the study's file gives cites `the study`; a value it leaves out cites `the default of
voxstrata's study contract` and what that default is (the gadoxetate model's protocol for TR, TE,
the flip angle and M0, the liver tissue's for T1 and T2*, the bile's from its measurements and
calibration). The run tells them apart by the keys of the study's file as it read it; the
record's `settings` and `inputs/study.resolved.json` hold every value, defaults filled in. The
writer gives each image its description as it makes its group, and the store refuses to finish
with an image group without one, so a store a run finished describes every image.

## The pyramids

<figure class="vx-figure">
--8<-- "methods/voxel/pyramid.svg"
<figcaption>The levels of one image, drawn in voxels. Level 0 is the voxel grid; each next
level halves every axis (rounding up), so its voxel is a block of up to 8 voxels of the level
before, of twice the edge; the last level is the first that fits one chunk. Each array is cut
into chunks of 64³ voxels (one time each), grouped into shards of up to 4 chunks per axis, one
file each.</figcaption>
</figure>

Level 0 is the voxel grid; level \(\ell + 1\) halves each axis of level \(\ell\), rounding up,
until a level fits one chunk. A coarse voxel holds the weighted mean of the values \(u_i\) of the
voxels \(i\) of level 0 in its block \(B\),

\[
\bar u_B = \frac{\sum_{i \in B} V_i\, u_i}{\sum_{i \in B} V_i},
\]

NaN where the weights sum to 0, the voxels whose value is NaN left out. Each level is made from the
one before with the summed weights, which gives the same mean as summing over level 0 directly, in
double precision and in a fixed order. The weight \(V_i\) is the volume of the quantity's
compartment in voxel \(i\): for the concentration of the blood the blood volume \(\phi\, \theta_i\,
h^3\), so a coarse value is the concentration of the blood in that block and the amount is preserved
across levels; for a field of the bile phase its bile volume \(\beta\, \theta_i\, h^3\). A species
of the cells takes the volume of its compartment in the voxel: the hepatocytes' \((1 - \phi -
\beta)\, \theta_i\, h^3\) for a state in the cells (\(\beta\) the bile's share, 0 without the
study's `bile`), the blood volume for one in the blood, the bile volume for one in the voxel's bile
(`cells.volumes.bile`), and the plain mean for a compartment of a fixed size (the bile and the
intestinal lumen of the plain gadoxetate model). The properties (pressure, fractions; the velocities weighted by the tissue fraction), the MRI
signal and the HU take the plain mean of their finite values, so that a coarser MRI level is the MRI
at a coarser resolution: level `mri_level` is the MRI volume, each voxel the mean signal of its
\(2^m\) voxels on a side ([Observation](observation.md#mri-spoiled-gradient-echo)).

An image at one output time is a whole pyramid, of which level 0 holds some 7/8 of the voxels
and level 1 most of the rest. A study chooses per output time which images are written and from
which level, `voxel.images`: a list of entries `{"images", "times", "level"}`, an entry without
`images` holding every image, without `times` every output time, `level` 0 by default. Image
\(i\) at output time \(t\) is written from the least `level` of the entries holding both, down
to the coarsest level, the coarse levels made from the same level 0 all the same; no entry
holds them, it is not written at \(t\): no chunk, NaN where read, its range `null` at every
level. Without entries every image is written at every output time from level 0. The planned
viewer (below) draws an image at a time from the finest level that time holds, and at a time
that holds no level of the image it draws nothing of it and says that the image is not written
then, rather than show another time's values. A long run with outputs every 10 s writes, for example,
the fields, the hepatocytes' agent and the MRI from level 1 every 10 s (a video at twice the
voxel) and every image from level 0 at a few chosen times. The images `mri` and `ct` are written
from at most level `mri_level` wherever they are, so the MRI volume is there whenever `mri` is.
The run refuses an entry naming an image it does not make (a field it does not have, `mri`
without `voxel.mri`, `ct` without `voxel.ct`, `cells.<state>` of a state the cells do not
store), an output time not in `time.outputs`, times not strictly increasing or a level above
the coarsest, before it reads the vessel set.

## Chunks and shards

Each level is stored in chunks of \(64^3\) voxels at one time, the unit a reader fetches (one
brick of the 3D viewer). A chunk is encoded by the `bytes` codec in little endian and
compressed with zstd at level 3. Millions of chunk files would overwhelm a file
system, so the chunks are grouped into shards with the sharding codec of Zarr v3 ([Zarr v3
sharding codec](#references)): one file per shard, with the chunks in C order and an index of
their offsets at its end, protected by a crc32c checksum. A shard holds up to 4 chunks along
each space axis, 256 voxels, or the whole chunks its level needs where it is smaller,
\(\min(256, \lceil n / 64 \rceil \cdot 64)\) voxels along an axis of \(n\) voxels, so the
shards of a small coarse level do not reach far past its extent. Chunks of NaN alone are not
stored. Each level carries its range (`[min, max]` per output time for a field), which gives a
viewer the colour range of all times without reading the data. The writer writes a level shard by
shard, in parallel: each shard's values are copied out of the level into a buffer of their own (up
to 64 MiB, 256^3 `float` values, NaN beyond the level) and encoded and written on their own, up to
min(threads, shards) shards at once, so these buffers take some 1 GiB at level 0 of 100 um (16
shards) and less at the coarse levels; the threads left over encode the chunks of a shard. The
order in which shards and chunks are encoded and written depends on the threads, the bytes do not:
the chunks of a shard are placed in C order, and the store is the same byte for byte on any number
of threads, and the same as a write of each level whole (the test
`a_level_written_shard_by_shard_is_the_bytes_of_a_write_of_the_whole_level`).

## Writing while the transport steps

A run hands its store to a writer on a thread of its own, which writes what the run gives it in the
order given (the properties, the vessels, at each output time the images of the observation, the
cells' species, the MRI and the CT, and each field's levels and lumen concentrations), the chunks
compressed on a pool of as many threads as the run's on a GPU and a quarter of them on the CPU,
whose steps take every CPU. The run goes on meanwhile: it waits where two output times' levels are
unwritten, where the other jobs unwritten (the properties while the plan is built) would hold more
than 16 bytes per voxel of host memory (four properties), and at the end for the last. The
first error of a write (a full disk, a directory that cannot be written), or a panic of the writer,
ends the run with it at its next call to the writer; a run that fails otherwise writes none of the
jobs still waiting, as it removes the store. On the CPU the transport makes a field's coarse levels
from its level 0 on its own threads. On a GPU levels 0 to 4 (`ALIGN_LEVELS`, the alignment of the
cuts between cards) are made on the device, in the order and the double precision sums of the
host's, from the concentration of each voxel's cell and its blood volume fraction
\(\phi\, \theta_i\), so they are the host's bits (a NaN concentration of a run that diverged too),
in kernels on the sweep's stream after the step of the output time, **a chunk of 256 blocks at
a time**, no image's level 0 held whole on the device: a block is \(16^3\) voxels of level 0, one
voxel of level 4. Per chunk its level 0 is gathered from the values of the transport's current
buffer, which the next step reads and does not write (or written by the image's own kernel: a cell
state's, the MRI's, the CT's), into a half of a staging buffer of two chunks, its blocks one after
the other; levels 1 to 4, and level 4's means and weights in double, are made from it a block per
voxel of level 4 into the block's record in the same half; and both are copied into one of two
page-locked host buffers on a stream of their own, while the next chunk is made into the other
half. The kernels of an image run in the order of the engine's stream, before the step after the
output time, so they read the values and states as everything queued before them left them: the
order of the one stream, not a wait, is what has the transport's values read before a later step
writes them. A chunk waits for the copies of the chunk two before it, which read the half of the
staging buffer it writes, so the steps after the output time start once the last chunk is made,
the copies of the last two chunks running beside them: they wait for some one copy of level 0
more per output time than when level 0 was held whole, whatever the number of images, as each
image already waited for the copy of the image before (its level 0 read from the one buffer). On
GPU 1 of hu-gpu (2026-12-08, `gpu_output_timings_on_set_10`, medians of ten rounds, two runs) an
output costs the steps 39.8 ms with set 10 beads at 100 um, where level 0 held whole cost them
11.4 (its 0.8 GB left the device while the next steps ran), and with trees at 200 um 5.1 ms
(1.4). A run of seven output times pays some 0.2 s for the 4 bytes per voxel; one of 181 output
times at 100 um some 6 s, 9 s in a slab of 3.2e8 voxels at 50 um. The levels are read 285 ms
after the call with beads at 100 um (176 before), 49 ms with trees at 200 um (36): the host now
places level 0 from its blocks, an index per value, where it copied it before, off the steps'
path on the writer's threads. Levels 1 to 4 written by the
kernel straight into the host buffer, mapped into the device's addresses, cost the steps 18 ms
per output time with set 10 trees at 200 um and 170 ms with beads at 100 um on an RTX 4090 of
hu-gpu, where the staging costs them 1.3 and 11.3 ms (all the levels on the device cost 1.4 and
11.9 ms). The levels to be written are those
from the level `voxel.images` gives the field at the time. The writer reads them from the buffer
on its threads as it starts their output time, placing level 0 from its blocks and levels 1 to 4
from the records, which frees the buffer for the next, and makes the levels past 4 from level 4's
means and weights (`multiscale::levels_past`, the bits of the host's pyramid). The levels take
9.6 MB of device memory whatever the grid (the staging buffer of two chunks; the slot of each
voxel is the transport's flows', held once per run), 0.05 bytes per voxel at 100 um where level 0
in `float` took 4, which keeps a run within 64 bytes per voxel with the sweep (set 10 trees at
200 um in single precision, the flows, a transport and an output's levels: 59.8 at the peak with
the graph of a step, 59.9 with a volume source, measured on 2026-12-08), and the two host buffers
some 10 bytes per voxel of host memory (level 0 in whole blocks, 5.7 % more than its voxels at 100
um), kept to the run's end. For set
10 with beads at 100 um on an RTX 4090 (2e8 voxels, about 0.9 GB of levels at an output time, the
1200 steps of 300 s and seven output times, 32 host threads; measured on 2026-12-07), the run waits
2.6 s in all for its store: 0.6 s at the output times, 0.3 s for the writer at the end and the rest
making the properties and the vessel pieces, where the run of #43 wrote each part before going on
(3.7 s on 2026-12-06, 1.7 of them for the writer, before it copied and wrote a level on all its
threads); the steps take 87 ms each. With the cells and the MRI (four images more at an output
time: the cells' three species and the MRI) the run waits 18.0 s, 15.9 of them at the end for the
writer, which compresses the last output time's five images after the steps.

Set 10 measurements: the beads run at 1000 um (100 x 100 x 20 voxels) writes a store of 1.1 MB,
at 400 um (250 x 250 x 50 voxels) 12 MB.

### Dense outputs at 100 um

A run of set 10 with trees and the cells at 100 um (1000 x 1000 x 200 voxels, levels 0 to 4,
the gadoxetate model, the MRI at level 2) to 300 s with an output every 10 s (31 output times),
on one RTX 4090 of hu-gpu in single precision (measured on 2026-12-08), with

```json
"images": [
  {"images": ["ged", "cells.ged", "mri"], "level": 1},
  {"times": [0, 300]}
]
```

writes a store of 10.57 GB (`du -sb result.zarr`): 9.89 GB of images, 0.68 GB of properties,
1.1 MB of vessels. The run takes 147 s and waits 9.7 s for the writer in all. The bytes of an image
per output time, the mean over the output times after 0 (the store compresses a level of the
blood's concentration to some 73 % of its 100 MB of `float` at level 1), and those of one output
time at full resolution, at 300 s:

| Image | level 1 | level 2 | level 3 | level 4 | levels 1 to 4 | level 0 at 300 s | all levels at 300 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ged` | 73.5 MB | 9.5 MB | 1.2 MB | 0.17 MB | 84.4 MB | 563 MB | 647 MB |
| `cells.ged` | 74.7 MB | 9.7 MB | 1.3 MB | 0.17 MB | 85.8 MB | 552 MB | 635 MB |
| `mri` | 72.2 MB | 9.6 MB | 1.3 MB | 0.17 MB | 83.1 MB | 521 MB | 602 MB |
| `cells.ged_lumen` | | | | | | 563 MB | 647 MB |
| `cells.ged_bi` | | | | | | 1.0 MB | 1.4 MB |

Projected to 181 output times (1800 s every 10 s) with a bile field added, written as the blood's
field (from level 1 at every output time, about 84 MB each, and from level 0 at 0 and 1800 s):
181 x (84.4 + 85.8 + 83.1 + 84.4) MB = 61.1 GB at the dense times, 2.9 GB more for level 0 of every
image at the end and 0.7 GB of properties, about 65 GB per run: twice the 30 GB the long runs
aim for. Level 2 at every output time costs some 11 MB per image (four images over 181 times:
7.9 GB), level 1 some 84 MB, so a selection within 30 GB writes level 1 at fewer times, for example
level 2 every 10 s with level 1 every 60 s (31 times) and level 0 at the end: about 6.5 + 10.5 +
2.9 + 0.7 = 21 GB.

The hepatobiliary runs at 100 um take that selection, `scripts/slurm/bile_100um.study.json`: the
shipped bile study with `ged`, `ged_bile`, `cells.ged` and `mri` from level 2 every 10 s and from
level 1 every 60 s, and every image from level 0 at 0 and 1800 s. Their stores, on sets 10, 100
and 1000, are 19.73, 20.00 and 20.04 GB ([The hepatobiliary
runs](gadoxetate.md#the-hepatobiliary-runs)). The shipped study, a scene of 400 um, keeps its dense
selection, level 1 at every output time and level 0 at 0, 600, 1200 and 1800 s: 8.98 GB at 200 um.

## Reading the pyramids

The voxel viewer ([Viewer](../../viewer.md#the-voxel-viewer), `viewer/voxel/`) reads a store this
way. It opens a store as it opens an OME-Zarr slide and reads chunks as bricks. Per frame it
picks for each visible region the level whose voxel projects to about one screen pixel, requests
the missing bricks nearest first and draws with the best bricks already loaded (the coarsest
level the time holds is loaded first, so a frame never waits): zooming into a region of the
liver loads finer bricks of that region, as zooming into a slide loads finer tiles. A level the
time does not hold (`voxel.images` writes the image there from a coarser level) is never
requested, and at a time that holds no level of an image the image is not drawn: the viewer
says it is not written at that time. The viewer of `result/4` refuses a `result/5` store and names
the voxel viewer's page for it.

## References

- Moore J, Allan C, Besson S, Burel J-M, Diel E, Gault D, Kozlowski K, Lindner D, Linkert M,
  Manz T, Moore W, Pape C, Tischer C, Swedlow JR (2021). OME-NGFF: a next-generation file format
  for expanding bioimaging data-access strategies. *Nat. Methods* 18(12):1496-1498.
  [doi:10.1038/s41592-021-01326-w](https://doi.org/10.1038/s41592-021-01326-w)
- Moore J, Basurto-Lozada D, Besson S, Bogovic J, et al. (2023). OME-Zarr: a cloud-optimized
  bioimaging file format with international community support. *Histochem. Cell Biol.*
  160(3):223-251. [doi:10.1007/s00418-023-02209-1](https://doi.org/10.1007/s00418-023-02209-1)
- OME-NGFF specification, version 0.5.
  [ngff.openmicroscopy.org/0.5](https://ngff.openmicroscopy.org/0.5/)
- Zarr storage specification, version 3: core specification.
  [zarr-specs.readthedocs.io/en/latest/v3/core](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html)
- Zarr storage specification, version 3: sharding codec.
  [zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html)
