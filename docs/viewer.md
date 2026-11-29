# Viewer

The viewer (`viewer/`) shows the results of slidesim in the browser: the fields and cell values of
a `result/1` store ([Contracts](contracts.md#result1)) on the mesh over time, and, for a scene made
from a slide, the slide under the mesh. The same viewer shows a run in the browser as it is
computed: the [lobule demo](demo.md) is the viewer in live mode.

## Slides

A result whose scene lies in a slide's frame carries the slide in its root attributes, `slide:
{ name, um_per_px }` ([Slide frame](contracts.md#slide-frame)). The slides themselves are private
data, so their location is never in a store: the viewer is given one with `?slide=<url>` (the
attribute `slide` of `<slidesim-viewer>`), beside `?result=<url>`.

**Formats.** The viewer reads an OME-Zarr image in either of two layouts:

- OME-Zarr 0.4 on Zarr v2 in the bioformats2raw layout, as the slide data is written: the root
  says `bioformats2raw.layout`, series `0` is the image, and the other series (the label and macro
  images) are not read. Chunks are compressed with blosc (or another numcodecs compressor).
- OME-Zarr 0.5 on Zarr v3, the image at the root, zstd.

The image is RGB (uint8, three channels on a channel axis or interleaved) or one grey channel
(uint8 or uint16, in its `omero` window). Axes of size 1 (t, z) are dropped. Each level has a
`scale`; a `translation` is applied where there is one. Other layouts are refused with a message.

**Alignment.** The micrometres of a slide scene are the level-0 pixels of its slide times
`um_per_px`, at the pixel centres. The viewer places level 0 so, and a coarser level of factor
f (its pixels f times as large) by the pyramid's geometry: its pixel j covers the level-0 pixels
j f to j f + f - 1, so it is centred (f - 1) / 2 level-0 pixels further than its scale alone says.
The slide's level-0 pixel size must be the scene's `slide.um_per_px` (to 1e-6): another slide, or
a slide under a result without `slide`, is refused with a message, and the result is shown
without it.

**Loading.** The viewer draws the level whose pixel is the coarsest not coarser than a screen
pixel, and loads only its tiles (its chunks) which the view shows, nearest the centre first, six
at a time; a load the view no longer needs is cancelled. A tile not loaded yet is stood in for by
a coarser tile already there. Loaded tiles stay on the GPU within 256 MiB, the least recently
used leaving first. The source looks for `zarr.json` first, so a slide on Zarr v2 logs one 404 in
the browser's console, for that probe: this is expected.

**Display.** Magnified, the slide's pixels are drawn sharp, with an edge of one screen pixel;
smaller than the screen's pixels, they are filtered linearly. Each tile holds its neighbours'
edge pixels, so that there are no seams. The toolbar shows the slide or not and sets its
brightness, contrast and opacity; the mesh is drawn at 60 % opacity over a slide at first.

## A real slide, locally

The slides are not on the site. To look at one under its result, serve the slide's store and the
run's directory over HTTP with CORS (`scripts/serve.ts`, on 127.0.0.1), and open the viewer's dev
server on both. For the 281 mg slide and a run of its study:

```bash
cd viewer
slidesim run ../testdata/studies/slide_fields/281mg_m1/spt_batched.study.json --out /tmp/run281
trap 'kill 0' EXIT                              # the servers stop with this shell
node scripts/serve.ts "$SLIDEVIZ_DATA" 8001 &   # the slide data: mouse_apap_281mg_m1_he.zarr
node scripts/serve.ts /tmp/run281 8002 &        # the run: result.zarr
npx vite --port 5173                            # Ctrl-C stops it, and with it the servers
```

Then open
`http://localhost:5173/?result=http://127.0.0.1:8002/result.zarr&slide=http://127.0.0.1:8001/mouse_apap_281mg_m1_he.zarr`.
A study cut to a few minutes of simulated time (`time.end`, `time.outputs`) is enough to look at
the alignment. Check by eye that the portal and central veins of the mesh (the tag outlines) lie
on the vessels of the slide, at the fitted view and zoomed in on a few vessels near the borders
of the tissue, and that no tile borders show while zooming through the levels. Screenshots of a
real slide stay local: the slide data is private.
