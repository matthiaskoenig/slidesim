# Result store: result/3

!!! success "Implemented for the static fields"

    `result/3` is written today with the properties of a run (pressure, lumen and tissue
    fractions, bead tags), the vessel pieces with their flows and the totals
    (`crates/voxel/src/store/`). Fields over time follow with the transport (plan 1, Task 12),
    the MRI and CT volumes with the observation (plan 3), and the 3D viewer that reads the
    pyramids is plan 4. The contract itself, key by key, is on the page
    [Contracts](../../contracts.md#result3).

A voxel run writes `<out>/result.zarr` and `<out>/summary.json`. One field at one time is large
(about 6 GB in single precision for a liver at 20 um), so neither the writer nor a reader holds a
field in memory: the store is a set of multi-resolution pyramids in chunks, as the viewer already
reads whole-slide images in 2D.

## Format

The store is a Zarr v3 hierarchy ([Zarr v3 core specification](#references)) whose images
follow OME-Zarr 0.5, the next-generation file format of the Open Microscopy Environment
([Moore et al. 2021](#references); [Moore et al. 2023](#references); [OME-NGFF 0.5](#references)):

- the root attributes `slidesim` hold the contract (`result/3`), the grid (`min_um`, `voxel_um`,
  `dims`), the output times and the names of the fields and properties;
- `fields/<name>` (axes `t, z, y, x`) and `properties/<name>` (axes `z, y, x`) are OME-Zarr
  multiscale images: level \(k\) is the array `<k>` of `float32` with fill value NaN, and its
  coordinate transformations are the scale \(2^k h\) and the translation
  \(\mathbf{x}_{\min} + 2^{k} h / 2\) per space axis (the centre of its first voxel), with time in
  seconds where the output times are uniform;
- `vessels/` holds the pieces of the trees' graph (end points, radius, tree, flow) for a viewer's
  tubes, `totals/` the time courses (amounts, flows, balance residual).

## The pyramids

<figure class="vx-figure">
--8<-- "methods/voxel/pyramid.svg"
<figcaption>The levels of one image, drawn in voxels. Level 0 is the voxel grid; each next
level halves every axis (rounding up), so its voxel is a block of up to 8 voxels of the level
before, of twice the edge; the last level is the first that fits one chunk. Each array is cut
into chunks of 64³ voxels (one time each), grouped into shards of up to 4 chunks per axis, one
file each.</figcaption>
</figure>

Level 0 is the voxel grid; level \(k + 1\) halves each axis of level \(k\), rounding up, until a
level fits one chunk. A coarse voxel holds the weighted mean of the values of level 0 in its
block,

\[
\bar u_B = \frac{\sum_{i \in B} w_i\, u_i}{\sum_{i \in B} w_i},
\]

NaN where the weights sum to 0, the voxels whose value is NaN left out. Each level is made from
the one before with the summed weights, which gives the same mean as summing over level 0
directly, in double precision and in a fixed order. The weight is the compartment volume of the
quantity: for the concentration of the blood the blood volume \(\phi\, \theta\, h^3\), so a
coarse value is the concentration of the blood in that block and the amount is preserved across
levels; the properties (pressure, fractions) take the plain mean. The MRI signal and the HU will
take the plain mean as well, so that a coarser MRI level is the MRI at a coarser resolution.

## Chunks and shards

Each level is stored in chunks of \(64^3\) voxels at one time, compressed with zstd, the unit a
reader fetches (one brick of the 3D viewer). Millions of chunk files would overwhelm a file
system, so the chunks are grouped into shards with the sharding codec of Zarr v3 ([Zarr v3
sharding codec](#references)): one file per shard, with an index of its chunks. A shard holds
up to 4 chunks along each space axis, 256 voxels, or the whole chunks its level needs where it
is smaller, \(\min(256, \lceil n / 64 \rceil \cdot 64)\) voxels along an axis of \(n\) voxels;
the coarse levels so do not pad their shards far past their extent. Chunks of NaN alone are not
stored. Each level carries its range (`[min, max]` per output time for a field), which gives a
viewer the colour range of all times without reading the data. The writer holds at most the
level it writes and the one before it, encodes the chunks in parallel and writes them in a fixed
order, so the store is the same byte for byte on any number of threads.

Set 10 measurements: the beads run at 1000 um (100 x 100 x 20 voxels) writes a store of 1.1 MB,
at 400 um (250 x 250 x 50 voxels) 12 MB.

## Reading the pyramids

!!! info "Planned"

    The 3D viewer of `result/3` is plan 4 of the first project.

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
