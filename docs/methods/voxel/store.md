# Result store: result/3

!!! success "Implemented"

    `result/3` is written with the properties of a run (pressure, lumen and tissue fractions,
    bead tags), each field's concentration in the blood at every output time, with cells the
    concentration of each species state the cells store, with MRI and CT their images, the
    vessel pieces with their flows and the fields' lumen concentrations, and the totals at every
    curve time, the regions' among them (`crates/voxel/src/store/`). A 3D viewer that reads the
    pyramids is planned. The contract itself, key by key, is on the page
    [Contracts](../../contracts.md#result3).

A voxel run writes `<out>/result.zarr` and `<out>/summary.json`. One field at one time is large
(about 6 GB in single precision for a liver at 20 um), so a reader never holds a field in memory:
the store is a set of multi-resolution pyramids in chunks, as the viewer already reads whole-slide
images in 2D.

## Format

The store is a Zarr v3 hierarchy ([Zarr v3 core specification](#references)) whose images
follow OME-Zarr 0.5, the next-generation file format of the Open Microscopy Environment
([Moore et al. 2021](#references); [Moore et al. 2023](#references); [OME-NGFF 0.5](#references)):

- the root attributes `slidesim` hold the contract (`result/3`), the grid (`min_um`, `voxel_um`,
  `dims`), the output times, the names of the fields and properties, and `mri_level`, the level
  of the image `mri` that is the MRI volume (`null` without MRI);
- `fields/<name>` (axes `t, z, y, x`) and `properties/<name>` (axes `z, y, x`) are OME-Zarr
  multiscale images: level \(\ell\) is the array named by its number (`0`, `1`, ...), of `float32`
  with fill value NaN, and its coordinate transformations are the scale \(2^\ell h\) and the
  translation \(\mathbf{x}_{\min} + 2^{\ell} h / 2\) per space axis (the centre of its first
  voxel); the time axis is in seconds (unit `second`) with the output times' step where the times
  are uniform, and otherwise, as with the shipped studies' 0, 5, 15, 30, 60, 120 and 300 s, the
  index of the output time (scale 1, translation 0) and has no `unit`, so that a viewer does not
  show the indices as seconds; the times are those of the root attributes `slidesim.times`;
- the fields are the study's by their ids, then with cells `cells.<state>` per species state the
  cells store, then with `voxel.mri` the image `mri` and with `voxel.ct` the image `ct`
  ([Observation](observation.md));
- `vessels/` holds the pieces of the trees' graph (end points, radius, tree, flow) for a viewer's
  tubes and, per field, `vessels/<field>`: the concentration in each piece's lumen at every
  output time (`[T, n]`, NaN in the beads mode, which does not transport the trees);
- `totals/` holds the time courses at the curve times `totals/time` (every `voxel.curve_dt`
  and `time.end`): per field the amounts in the blood and in the lumen, the amount that entered
  and left through each tag, the continuity amount and the balance residual
  ([Transport](transport.md#in-a-run)); with cells the field's amount in the cells, in its
  balance, and each stored species' amount in them (`cells.<state>.amount`,
  [Cell models](cells.md)); with regions, MRI or CT per region (`all`, the whole grid, first)
  the amounts and the mean concentrations in each compartment, the mean MRI signal and the mean
  attenuation (`region.<r>.*`, [Observation](observation.md#region-curves)).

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

NaN where the weights sum to 0, the voxels whose value is NaN left out. Each level is made from
the one before with the summed weights, which gives the same mean as summing over level 0
directly, in double precision and in a fixed order. The weight \(V_i\) is the volume of the
quantity's compartment in voxel \(i\): for the concentration of the blood the blood volume
\(\phi\, \theta_i\, h^3\), so a coarse value is the concentration of the blood in that block and
the amount is preserved across levels. A species of the cells takes the volume of its compartment
in the voxel: the hepatocytes' \((1 - \phi)\, \theta_i\, h^3\) for a state in the cells, the blood
volume for one in the blood, and the plain mean for a compartment of a fixed size (the bile and
the intestinal lumen of the gadoxetate model). The properties (pressure, fractions), the MRI
signal and the HU take the plain mean of their finite values, so that a coarser MRI level is the
MRI at a coarser resolution: level `mri_level` is the MRI volume, each voxel the mean signal of
its \(2^m\) voxels on a side ([Observation](observation.md#mri-spoiled-gradient-echo)).

A field at one output time is a whole pyramid, of which level 0 holds some 7/8 of the voxels and
level 1 most of the rest. Where a study needs the full resolution at a few times only (the end
of an infusion, a peak), `voxel.full_resolution_times` lists them: at the other output times
the run writes the levels from 2 on, made from the same level 0 all the same, and the coarsest
level always, so every time has some level, and a viewer falls back to the finest level a time
has. The images `mri` and `ct` are written from level `mri_level` on at every output time, so the
MRI volume has every output time.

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
than 16 bytes per voxel of host memory, the four properties' size, and at the end for the last. The
first error of a write (a full disk, a directory that cannot be written), or a panic of the writer,
ends the run with it at its next call to the writer; a run that fails otherwise writes none of the
jobs still waiting, as it removes the store. On the CPU the transport makes a field's coarse levels
from its level 0 on its own threads. On a GPU they are made on the device, in the order and the
double precision sums of the host's, from the concentration of each voxel's cell and its blood
volume fraction \(\phi\, \theta_i\), so they are the host's bits (a NaN concentration of a run that
diverged too), in a kernel on the sweep's stream after the step of the output time; the levels to be
written (from level 0, or from level 2 at a time `voxel.full_resolution_times` does not list) are
copied to the host on a stream of their own into one of two page-locked host buffers, while the
sweep steps on. The writer copies them from the buffer on its threads as it starts their output
time, which frees the buffer for the next. The levels take some 9 bytes per voxel of device memory (the slot of each
voxel, which the transport's flows hold once per run, the levels in `float`, the coarse levels' sums
in double) and the two buffers some 9 bytes per voxel of host memory, kept to the run's end. For set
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

## Reading the pyramids

!!! info "Planned"

    A 3D viewer of `result/3` is planned.

A viewer opens a store as it opens an OME-Zarr slide and reads chunks as bricks. Per frame it
picks for each visible region the level whose voxel projects to about one screen pixel, requests
the missing bricks nearest first and draws with the best bricks already loaded (the coarsest
level is always loaded, so a frame never waits): zooming into a region of the liver loads finer
bricks of that region, as zooming into a slide loads finer tiles.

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
