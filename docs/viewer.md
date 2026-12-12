# Viewer

[Open the viewer](viewer/app/index.html){ .md-button .md-button--primary }
[Open the 3D example](viewer/app3d/index.html){ .md-button }
[Open the vessel tree example](viewer/vessels/index.html){ .md-button }
[Open the voxel viewer](viewer/voxel/index.html){ .md-button }
{ .button-row }

The viewer (`viewer/`) shows the results of voxstrata in the browser: the fields and cell values of
a `result/4` store ([Contracts](contracts.md#result4)) on the mesh over time, and, for a scene made
from a slide, the slide under the mesh. A 3D result it shows in 3D, cut by an axis-aligned plane
([The 3D view](#the-3d-view)), or on a slice by that plane ([3D results](#3d-results)). The same
viewer shows a run in the browser as it is
computed: the [lobule demo](demo.md) is the viewer in live mode. It draws with WebGPU, and it
loads only what it shows: one output time of one field is one chunk of the store.

## The example

The viewer's page opens an example: the SPT study on the default lobule
(`testdata/studies/lobules/viewer_example.study.json`, that of `spt_1h.study.json` for 30 min with
an output every minute, [Example studies](examples.md)), the fields S and P and the cell values of
the SPT model in each of the 5,902 elements at 31 output times. It opens on S and P at 16 min,
when S has filled the lobule from the portal veins and P, made by the cells, rises towards the
central vein. The site's build in CI runs it with the native voxstrata and publishes its store
beside the page, `viewer/app/example/result.zarr` (about 15 MB, of which the first view loads 190
kB: the mesh, S and P at the time shown, and their range over all times from the extents);
nothing of it is in the repository.

The page's element names that view, and a link to the page with [URL
parameters](#url-parameters) shows another one of the example:

```html
<voxstrata-viewer
  result="example/result.zarr"
  vars="S,P"
  time="960"
  plines="1"
  arrows="1"
>
</voxstrata-viewer>
```

The example's perfusion is drawn over it: its pressure lines and flow arrows
([Pressure lines and flow arrows](#pressure-lines-and-flow-arrows)).

- [`viewer/app/?time=60&vars=S`](viewer/app/index.html?time=60&vars=S): S after one minute, still
  coming in from the portal veins;
- [`viewer/app/?time=1800&vars=P,protein`](viewer/app/index.html?time=1800&vars=P,protein): P
  and the zonated CYP2E1 of the cells at the end.

## The 3D example

[The viewer's page of the 3D example](viewer/app3d/index.html) (`viewer/app3d/`) opens the same
study on a 3D lobule (`testdata/studies/lobules3d/viewer_example.study.json`, one lobule 300 um
high in 130,505 tetrahedra, [Example studies](examples.md#3d-lobules)), 30 min with an output
every 2 min: the fields S and P and the cell values of the SPT model at 16 output times, shown in
the 3D view ([The 3D view](#the-3d-view)), the lobule cut across z at mid-height, z = 150 um, on S
and P at 16 min as the 2D example; the 2D slice of that plane ([3D results](#3d-results)) is one
click away. The site's build in CI runs it with the native voxstrata on 2 processes of 2
threads against the debug-checked PETSc of CI (3.7 min on 4 CPUs of a workstation, 2.2 min with
the optimized dependencies of [The native 3D examples](results/2026-12-lobule-3d-examples.md); at
most 20 min on the runner) and publishes its store beside the page,
`viewer/app3d/example/result.zarr` (about 157 MB, at most 200 MB, most of it the cell values; the
first view loads 2.7 MB: the mesh, S and P at the time shown, and their range over all times from
the extents). Its element is that of the 2D page with `view="3d"`, and its links take the slice,
the view and its camera as well:

- [`viewer/app3d/?slice=x:0&side=above&time=960&vars=P&cam=...`][app3d-cut]: P in the half of
  the lobule at x > 0, seen onto its cut at x = 0 through the central vein, from the portal walls
  to the central wall over the whole height;
- [`viewer/app3d/?view=2d&slice=x:0&time=960&vars=P`][app3d-slice]: the same plane as the 2D
  slice;
- [`viewer/app3d/?view=2d&slice=y:0&time=1800&vars=protein`][app3d-protein]: the zonated CYP2E1
  of the cells on the slice y = 0, from 0.1 at the border of the lobule to 1 at the central vein.

[app3d-cut]: viewer/app3d/index.html?slice=x:0&side=above&time=960&vars=P&cam=100,0,150,-150,30,1300
[app3d-slice]: viewer/app3d/index.html?view=2d&slice=x:0&time=960&vars=P
[app3d-protein]: viewer/app3d/index.html?view=2d&slice=y:0&time=1800&vars=protein

## The vessel tree example

[The viewer's page of the vessel tree example](viewer/vessels/index.html) (`viewer/vessels/`) opens
the gadoxetate study of the vessel trees (`testdata/studies/vessels/vessels_10_ged.study.json`,
[Example studies](examples.md#gadoxetate-through-the-tissue)): a block of liver tissue of 100 x 100
x 20 mm in 553,482 tetrahedra, fed by the 33 terminals of an arterial, a portal and a draining
vessel tree, each a bead of radius 1.2 to 1.8 mm whose surface carries the terminal tag of its tree
(`A_terminal`, `P_terminal`, `V_terminal`; the faces of the block are `block`). It shows the field
ged (the gadoxetate of the blood space, mM) and the cell values of the liver model at 7 output times
over 300 s. The page opens in the 3D view on the MRI signal SI of the cells at 300 s, the block cut
across z at 10,500 um, a plane through 12 of the beads: they are cavities in the tissue, their walls
tinted in the colour of their tree (arterial red, portal violet, venous blue; the block's faces
green), and the signal is highest around the arterial and portal beads, where the hepatocytes have
taken up the most, and lower towards the draining ones.

The run is about 5 min on 16 processes of a large machine and would be about an hour on a runner
of CI, so the site does not run it: `scripts/examples/vessels_ged.sh` makes the store once and a
maintainer publishes it as the asset of a prerelease of voxstrata
(`example-vessels-ged-<short sha>`, data only, its notes naming the study, the commit, the command
and the sha256). The site's build downloads that asset, checks it against the sha256 pinned in
`.github/workflows/docs.yml` (a mismatch fails the build) and publishes the store beside the page,
`viewer/vessels/example/result.zarr` (154.8 MB of files, the tar 155.0 MB; at most 200 MB).
The viewer loads the mesh, SI at the time shown and its range over all times from the extents,
with flow data for the enabled pressure lines. A new store is a new release and a new pin.

The current vessel dataset is generated with voxstrata 0.1.0 at commit `308f3c983990` and
sbmlsim-core 0.80.0. Its [data release](https://github.com/matthiaskoenig/voxstrata/releases/tag/example-vessels-ged-308f3c9)
records the full 300 s run, validation and checksum. Its values are bit-identical to those of
the dataset written before the rename (`5cc006e87da3`), and those to the dataset of
sbmlsim-core 0.74.0: the changes of 0.75.0 to 0.80.0 (sensitivities, fits, MCMC sampling and the
draws of distrib, which this model has none of) leave the mathematics of a model without draws as
it was. The store's `run` group also records the simulator commit,
model-engine version and solver settings. Its element:

```html
<voxstrata-viewer
  result="example/result.zarr"
  vars="SI"
  time="300"
  view="3d"
  slice="z:10500"
>
</voxstrata-viewer>
```

It takes the [URL parameters](#url-parameters) of the other pages:

- [`viewer/vessels/?cam=14000,16000,10500,-45,50,60000`][vessels-close]: closer, on the beads
  near a corner of the block, cavities in the cut whose walls are tinted by their tree;
- [`viewer/vessels/?time=60&vars=ged,SI`][vessels-60]: the field ged beside SI at 60 s, the blood
  drawn down between the terminals, where the hepatocytes have taken it up, while the signal
  still rises;
- [`viewer/vessels/?view=2d&slice=y:50000&vars=SI`][vessels-slice]: SI on the slice y = 50 mm, the
  plane of the figures of [Example studies](examples.md#gadoxetate-through-the-tissue).

[vessels-close]: viewer/vessels/index.html?cam=14000,16000,10500,-45,50,60000
[vessels-60]: viewer/vessels/index.html?time=60&vars=ged,SI
[vessels-slice]: viewer/vessels/index.html?view=2d&slice=y:50000&vars=SI

## The voxel viewer

The viewer's pages open a `result/5` store by `?result=` (or **Open folder**) in the same shell
as a result on a mesh: the store's images as its variables (the fields, the cells', the imaging,
the perfusion's and the other properties, as the chips group them), its output times, a slice or
the 3D view of the volume or the iso-surfaces, the colour ranges the store records and the
playback below, on the voxel engine's atlas of `?budget=` MiB. A store a run still writes grows as
it is refreshed, until the record of the run says it ended; an image the study writes at some
output times only does not hold the others back. A panel the atlas holds only in part, drawn
coarser, says so among the notes over the panels. The side panel is the one of a result on a
mesh ([What it shows](#what-it-shows)): per variable its colour bar with the range modes (**Auto,
this time**, **Auto, all times**, **Fixed**; a property, the same at every time: **Auto** and
**Fixed**) and **log**, the `i` beside each name opening the image's description (below; the
legend's units are the description's), the **Totals over time** of the store's `totals/` over
their own times (the engine's are finer than the output times: the time shown marks the last of
them at or before it; the engine's names in words, `ged in the blood`, `ged out through B root`,
the totals of its regions in a group **Regions** of their own, `ged in the blood (periportal)`),
and **About this run**, which opens the record of the run (below) in a dialog: too wide for the
column. The **Probe** on the 2D slice reads the voxel under the cursor (or where a touch taps) at
the time shown, at the finest level the store has written at that time, which it names (`level
0`): that may be finer than the level drawn. It reads the stored bricks in the page, each once
(64 MiB of them are kept, read by two workers of their own beside the picture's). A value is
always of the time shown: a new time empties the row until its own value arrives, while a move of
the cursor keeps the last value until the next. The point is said wherever it lies within the
grid's box, "no value" where the store holds none there (a vessel's lumen), "Off the grid" beside
the grid. In the 3D view the probe reads the point the pointer picks ([The 3D view](#the-3d-view),
Points); in the iso mode only a surface (an iso-surface, a tube) gives one, and the probe asks to
"Point at a surface". Unlike the mesh's, the other panels do not mark the probed point yet. The pins and their time courses, the cutaway, the Lines bar, edges and tags of a voxel
store come to that shell in turn; until then the voxel page below has them.

[The voxel viewer](viewer/voxel/index.html) (`viewer/voxel/`, its page `viewer/voxel.html`, the
element `<voxstrata-voxel-viewer>`) shows the `result/5` stores of the voxel engine
([Result store](methods/voxel/store.md)): the fields over time and the fixed properties of a grid
of any size. Its page on the site offers the [runs on the site](#the-runs-on-the-site) of the
hepatobiliary trees study (`testdata/studies/voxels/vessels_10_ged_trees_bile.study.json`): it
opens set 1000 at 500 um, the links of its header open the others (`?store=<name>/result.zarr`),
and the tables below the viewer give each run's voxels, store, wall time and phases, GPU and
commit.

A store opens from a URL (`?store=`, several comma separated; the server must answer byte ranges,
as the chunks of a sharded store are read as ranges of its shards) or from a local folder
(**Open folder**, Chrome and Edge), so that a store of many gigabytes opens without a server.
`node scripts/serve.ts <directory> <port>` (in `viewer/`) serves a directory with ranges. A host
may gzip its files, as GitHub Pages does: the viewer reads a shard's index by a suffix range
(`bytes=-n`), never by the length a `HEAD` reports, which is the gzipped one there. A suffix range
is no simple header of CORS, so a server of another origin than the viewer's page must answer the
browser's preflight (`OPTIONS`) allowing `Range`, as `scripts/serve.ts` does.

Panels show one image each, a field or a property, as a **volume** (ray marched, the camera turned
by a drag and zoomed by the wheel), as **iso-surfaces** (up to four values, typed in the panel's
field; by default three inside its range) or as a **slice** (one plane along x, y or z, panned by a
drag and zoomed by the wheel). The panels share the time, the camera and the slice positions (um);
a panel of a store on another grid says so. A slice view's pan and zoom are kept per axis. A store
one voxel thick (a 2D lobule's, `voxstrata run --engine voxel`) opens in a slice across its flat
axis, the one plane it has; a volume or iso-surfaces of it draw nothing and say that they need
more than one layer.

The time slider steps through the output times. **Play** plays them at a speed of 0.5, 1, 2, 5 or
10 output times a second (the menu beside it; 1 by default), and the loop toggle (off by default)
starts again at the first time after the last; without it playback stops at the last time, and
**Play** there starts at the first. Both are kept in the URL. Playing loads the next times ahead
(a second's worth, up to eight) at the level the speed allows: the finest at which a time's bricks
arrive within a step at the rate the store has delivered so far, at most two levels coarser than
at rest, and coarser still where the GPU's atlas (`?budget=`) has no room for the next time
beside the time shown and the properties drawn (the flow's, the pressure lines'); the panels draw
that level, with half the volume's samples, while playing and refine when paused. The clock steps
only once every brick of the next time has arrived at that level (and the vessels' lumen values),
so no frame goes blank or falls back to a coarser level; where the store cannot keep the speed
even so, playback slows to what it delivers and says so in a note over the panels' corner (the
rate of its last steps), and where the atlas holds the next times only in part it steps with what
fits and says so too. It holds while the time slider is dragged and while the page is hidden, and
goes on from there on its beat. The bricks are fetched and decoded on the CPU, which is what
limits the speed; the GPU only draws, and the integrated one of the timing gates below plays both
reference runs at every speed. A view whose URL names no time, and the first store opened into an
empty viewer, open at the time the first panel's image shows the most (its largest value, from
the ranges the store records): a dose's first time shows nothing but the vessels.
A panel's header groups its controls: the view (the image and its `i`, the view, the axis and the
plane), the colour (the colormap, **log**, an iso view's values) and the layers (the pressure
lines, **flow** and **arrows**, the cutaway, the vessels); a narrow panel wraps them a group at a
time, and the panels of a row line up their pictures. The volume's opacity is per um of path, a
ray across the grid's mean edge at the top of the range letting 5 % through: a grid of 200 um
looks as the same box at 1000 um, the vessels' tubes showing through.
Each panel's legend states its colour range and scale: by default over all output times, from the
value ranges the store records per level, linear; on a log scale where a sample of the image's
values (its coarsest level, a brick or a few, at the first time it is shown: the first picture's
own bricks, which every view wants first) spans more than three decades in its bulk (5th to 95th
percentile of its positive values). The stored ranges alone do not decide it: their lows are each
time's single least voxel (1e-44 mM somewhere in set 100), far below the bulk. A panel waits for
its image's sample (at most 0.7 s from the store's opening) before its first picture, which so
opens in the range it keeps. An iso view's default values are the sample's quartiles. The
**log** box switches it: on a range from 0, from the sample's 1st percentile of its positive values
(a log scale from 0 draws every voxel at its top).
A pointer over a slice reads the value under it at the finest level the store has written at the
time shown, which it names (finer than the level drawn where that is coarser); a read in flight
gives way to the newest point the pointer rests on. A volume or iso
panel draws the vessel trees as tubes of their radii (or as lines, or not: the panel's menu),
coloured by the lumen concentration of its field or by tree. Below the panels a plot shows the
time courses of `totals/` (the excreted amount at the biliary root first where the store has it),
its range an amount in mol with an SI prefix (the engine's mM um^3 is amol: `0 to 20.3 µmol`).

A store says how it came about
([The record of a run](methods/voxel/store.md#the-record-of-a-run)). **About this run** opens its
record in sections: the inputs (the study, the scene, the vessel set and the cell model, each with
its size and SHA-256; each one the store keeps under `inputs/` downloads), the voxels and their
levels, the composition (the tissue's, the blood's and the bile's volumes, each vessel tree's
pieces, terminals, roots and lumen), the run (when, how long, the command line, threads,
processes, the device and the precision asked for and used), its runtimes (the wall time of each
phase and field, the memory at its peak), the engine (version, commit, build), the machine (each
GPU by its index in the run's process and the physical card's PCI bus id and UUID) and the
settings, the study as the run loaded it (`study.resolved.json`, also downloadable); with several
stores, a menu picks one. The `i` beside a panel's image opens the image's description
([The description of an image](methods/voxel/store.md#the-description-of-an-image)): its name,
units and kind, what it shows, and its derivation: the method, the level it is made at, its inputs
and its parameters with their values, units and sources, each source once, numbered, a DOI a link.
The legend's units are the description's. A store written before the engine recorded its runs
says "Not recorded" in both places; a record which could not be read says why instead; a section of
the record not of its contract's shape (a damaged store) says so alone, and a download that fails
says why beside its link.

The layers over a panel, from the panel's menu and boxes:

- **Pressure lines** on a slice: the iso-lines of `pressure` (or `pressure_bile`) at twelve values
  inside its range, drawn over the slice, a pixel and a half wide at any zoom.
- **Flow**: the flow lines of the tissue's Darcy velocity (the store's `velocity_x`, `velocity_y`
  and `velocity_z`), traced on the GPU by RK4 through the bricks both ways from 16 x 16 seeds on the
  slice plane (the panel's axis and its plane, set in every view), until they leave the tissue;
  coloured by the speed (log, `magma`). On a slice, **arrows** show the velocity's part in the
  plane on a grid of 28 px, their length by the speed. A store written before the velocities were
  stored turns the flow off and says so.
- **Cut** in a volume or iso view: what lies before the panel's plane along its axis is cut away,
  so the inside shows; the panel's slider moves the plane.

An iso view builds its surfaces by marching cubes on the GPU over every brick of one level (the
finest of at most 160 bricks, a coarser one standing in until it has arrived, one level so that
the surfaces have no seams), again when the time, the level or the values change; the flow is
traced at a level of at most 64 bricks the same way.

The viewer streams the pyramids as a slide viewer streams tiles: each frame asks for the bricks
(64^3 voxels of one level and time) its panels show, the coarsest level first so that every panel
draws at once, then finer levels down to about one voxel per screen pixel, nearest first; workers
decode them; a fixed GPU atlas (`?budget=` MiB, default 256) holds them, and the shaders draw each
pixel from the finest brick resident, a coarser one standing in until it arrives. The atlas takes
at most the device's largest buffer (clearing it takes a buffer of its size): the viewer asks the
adapter for its largest buffers (4 GiB on the integrated Intel GPU, where the default 256 MiB lost
the GPU at `?budget=512`), and a larger `?budget=` is cut to it with a note saying so; the 3D
iso-surfaces' buffers keep their own bound of 128 MiB. Where the atlas cannot hold everything
wanted, a panel's flow and pressure lines come before its own image's bricks of each level (not
before another panel's), so its image's finest bricks give way first, and the panel says when
the flow or the lines are held only in part. A frame never
waits for data, and neither the frame's cost nor the memory held grows with the store. While the
camera moves, the volume draws two levels coarser, over the tubes resolved into the canvas, a ray a
pixel: a pixel's ray ends at the nearest of its samples, so a tube's outline may show a halo one
pixel wide while the view moves (at rest a ray over each sample of a tube's outline, so that an
outline has no halo, as the picture the view comes to rest at shows); at rest
a volume draws again for what arrived only once the GPU has done the frames before, so a view that
starts to move never waits behind a queue of refinements. The vessels' tubes join the first
picture a frame after it (or, where no brick shows, once nothing more is loading), their pipelines
compiled while the stores open. A new time colours them anew without making them again: the
pieces' colours through a table of the colormap, written to the GPU alone (118 000 tubes of set
10 000 at 200 um, 576 000 pieces). The view state is kept in the URL.

Its timing gates (`viewer/e2e/voxel.perf.ts`, the local `perf` project) open the one viewer's page
on the hepatobiliary runs of set 10 at 200 um, 25 million voxels, and at 100 um, 200 million
voxels, on this machine's integrated Intel GPU (gen-12lp, Alder Lake), with four panels (the agent
in blood, cells and bile, and the MRI: `vars=ged,cells.ged,ged_bile,mri`) in two scenes, as every
panel follows the slice bar: the 2D scene, four z slices at mid-height (`view=2d&slice=z:<mid>`:
the first picture, a new time, a slice move, playback at 2/s and 10/s), and the 3D scene, four
volumes clipped by the plane at mid-height (`view=3d&mode=volume`: the first picture, turning, and
turning again with the clip off, a new time, playback at 2/s); the iso-surfaces in a scene of two iso panels
(`view=3d&mode=iso&vars=ged,cells.ged`). Each bound holds in each scene it is measured in. The
first picture counts from the store's opening (the page's `voxstrata:open` mark) to the first frame
with a brick drawn done on the GPU (`voxel:first-picture`). A new time is gated on the best of
three new times: the bricks are fetched and decoded on the CPU, which other processes share; the
gate logs each panel's bricks the atlas left out at each time measured (at the times `bile-200um`
writes at level 0, 120 and 60, the four panels want more than 256 MiB holds and two of them are
drawn in part, so the best of three is the time with none left out). The
gates move the view through the viewer element's attributes and read the engine through the
shell's test hook `window.voxelEngine`. The table gives the median of three runs of the gates
(2026-12-11, each run started at a load below 16, its GPU shared with the desktop) on
the [reference runs](#the-reference-runs) of set 10: `bile-200um` at 200 um and `bile-100um` at
100 um:

| Gate                                | Budget | 200 um, 2D | 200 um, 3D | 100 um, 2D | 100 um, 3D |
| ----------------------------------- | ------ | ---------- | ---------- | ---------- | ---------- |
| First picture                       | 1 s    | 0.37 s     | 0.43 s     | 0.36 s     | 0.39 s     |
| Frame while turning, four volumes   | 16 ms  |            | 10.0 ms    |            | 9.7 ms     |
| The same, the clip off              | 16 ms  |            | 10.4 ms    |            | 10.2 ms    |
| Turning's warm-up, 90th percentile  | 60 ms  |            | 15 ms      |            | 10 ms      |
| New time, coarse                    | 100 ms | 32 ms      | 33 ms      | 30 ms      | 34 ms      |
| New time, every brick wanted        | 1 s    | 0.17 s     | 0.18 s     | 0.34 s     | 0.30 s     |
| Slice move, first frame             | 50 ms  | 13 ms      |            | 13 ms      |            |
| Slice move, every brick wanted      | 0.5 s  | 29 ms      |            | 28 ms      |            |
| Playback at 2/s, worst step         | 50 ms  | 0.2 ms     | 0.3 ms     | 0.3 ms     | 0.3 ms     |
| Playback at 10/s, longest frame     | 50 ms  | 26 ms      |            | 26 ms      |            |

The iso values changed (best of 3, 200 ms) take 80 ms at 200 um and 79 ms at 100 um, two iso
panels clipped at mid-height: the clip leaves few enough bricks for the finest level at 200 um.
The gate logs the range requests of each new time (a brick each, and a shard's index the first
time it is read): the 2D scene's new time 120 s reads some 350 of either run.

The decoding workers take the store's metadata from the page (without the run's record and the
images' descriptions) instead of each reading it again
(a store with the velocities' images had twice the requests before its first picture, 0.58 s
against 0.43 s), and give each brick's buffer back to a worker once it is uploaded, so the page
makes no garbage of 1 MiB a brick (which ran its collector every few frames while playing). A
volume as transparent per um at 100 um as at 1000 um takes every sample of its rays: at rest it
draws again for arriving bricks at most every 100 ms, at once when the last has arrived (the
other panels draw for what arrives, not with it).

Playback is gated over 20 steps at 2 output times a second after a warm-up (until a step finds
the times ahead loaded): each step's interval within 10 % of 500 ms, off by the worst step's
difference above, and no step drawn before every brick of its time has arrived at the playback's
level, in both scenes. Both runs play at 2/s at the level at rest or one to two levels coarser
(four volumes at 100 um two), and keep 10/s in the 2D scene at two levels coarser (the brick rate
130 to 400 a second). Where the four slices of a time written at the finest level fill the atlas
at rest (`bile-200um` at 600 s), playback draws the time shown at its own level from the start,
so the next time loads whole before the first step. At 10/s the frame of a step comes about 21 ms
after the one before it on this GPU, the others at 16.7 ms: the gate allows one frame
over 25 ms a step, none over 50 ms, the steps' frames 30 ms at the median and two late frames
between steps in the 3 s watched (0 to 1 measured; 0 to 3 before the bricks' buffers went back
to the workers, when a major collection of the page's heap came every few frames).

Two gates of this machine's GPU only (not CI, whose GPU is SwiftShader): playback at 2/s of set
10 000 at 200 um (`bile-set10000-200um`, 118 000 tubes of 576 000 pieces, one volume panel:
`vars=ged&view=3d&mode=volume`), its longest frame within 80 ms (23 to 26 ms, 25 ms at the median
of the three runs, the old voxel page 35 to 55 ms: the tubes and the volume drawn again; 80 to 330
ms before the pieces' colours were written alone). The colours of each time ahead are worked out
once its lumen values have arrived and the page is idle, so a step's frame only writes them (they
took 6 to 12 ms of it, and 100 ms and more on a loaded CPU); and two idle iso panels of default values (`view=3d&mode=iso`) at the
display's rate (their frames' 90th percentile within 20 ms: 16.8 ms).

Flow lines from 256 seeds of 256 steps take 23 ms on the same GPU (the harness's channel, best of
three; the first trace of a page also compiles its shader, 0.6 s).

### The runs on the site

The voxel viewer's page offers two runs of the bile study made on one RTX 4090 of hu-gpu, beside
the run the site's build makes on the CI runner's CPU (set 10 at 1000 um over its first 600 s,
on 2 threads, its timing in its **About this run**). Each is the release build of `308f3c98`,
after the rename to voxstrata (`voxstrata run <study> --out <name> --device cuda --threads 32`,
the one card by `CUDA_VISIBLE_DEVICES`), on the study `scripts/slurm/derive_study.py` makes of
the bile study at 500 um (`--voxel-um 500`; set 1000 with `--vessels <the set's directory>`), its
output times and images trimmed so that the store fits the 200 MB a store of the site may take: an
output every 60 s to 1800 s (31 times), the four images from level 1 at each and from level 0 at 0
and 1800 s:

```json
"images": [
  {"images": ["ged", "ged_bile", "cells.ged", "mri"], "level": 1},
  {"times": [0, 1800]}
]
```

| Name | What | Voxels | Store | Wall time | Setup | Perfusion, bile | Transport | Cells | Observation | Output | GPU | Precision | Date | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bile-500um` | Set 10 at 500 um, 31 output times | 1 600 000 (200 x 200 x 40) | 158 MB | 1 min 17 s | 1.0 s | 0.2 s | 1 min 13 s (10.1 ms a step) | 0.2 s | 1.4 s | 1.1 s | RTX 4090 | single | 2026-12-12 | `308f3c98` |
| `bile-set1000-500um` | Set 1000 at 500 um, 31 output times | 1 600 000 (200 x 200 x 40) | 162 MB | 1 min 27 s | 0.9 s | 0.4 s | 1 min 22 s (11.4 ms a step) | 0.2 s | 1.6 s | 1.2 s | RTX 4090 | single | 2026-12-12 | `308f3c98` |

The wall time, the phases (`summary.json`), the GPU and the precision are those of the store's
record ([About this run](#the-voxel-viewer)); the store is `du -sb result.zarr`. A step of the
transport is one of both fields (7200 of 0.25 s each). At 400 um no selection worth showing fits:
the shipped selection writes 1.24 GB there (set 10, 206 s), of which the properties (the pressures
and the velocities, written once) take 95 MB alone, and the four images 5.7 MB an output time from
level 1 and 39 MB more from level 0, so that 200 MB holds some 18 output times from level 1 and
none from level 0. With these two runs the site takes about 776 MB of the 1 GB GitHub Pages
publishes (455 MB without them, the job docs of `3f314650`).

Each store is the asset of a prerelease of voxstrata, `example-voxel-<name>-<short sha>`, a tar of
its `result.zarr` packed as `scripts/examples/vessels_ged.sh` packs its own (the same bytes for the
same store), whose URL and sha256 the step "Fetch the voxel viewer's runs" of
`.github/workflows/docs.yml` pins; `scripts/viewer/bundle.sh` puts each beside the page as
`<name>/result.zarr`. A new run is a new release, a new pin there, a link in the page's header
(`docs/viewer/voxel/index.html`, which `viewer/e2e/site.spec.ts` opens one by one) and a row of
its table. Their local copies are on the workstation in
`/datam2/workspaces/slidesim-reference/<name>/`, beside the reference runs.

### The reference runs

Seven runs of the voxel engine keep what a store holds today: the run's record, its inputs, the
description of every image and the velocities. Each is the bile study
(`testdata/studies/voxels/vessels_10_ged_trees_bile.study.json`) or a variant of it, run on one
card. They live on the workstation in `/datam2/workspaces/slidesim-reference/<name>/`, each with
its `result.zarr`, `summary.json` and `run.log` (the run's progress and `/usr/bin/time -v`). They
are too large for the repository and the site. The wall time, the GPU and the precision are those
of the store's record ([About this run](#the-voxel-viewer)); the size is that of the store's files.

Three were made on 2026-12-09 from main at `b3d0c88c` on hu-gpu (`--device cuda --threads 32`),
`bile-200um` again on 2026-12-12 at `308f3c98`, after the rename to voxstrata:

| Name          | What                                                                                                                                                                                                                       | Voxels                        | Store   | Wall time   | GPU      | Precision |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ------- | ----------- | -------- | --------- |
| `bile-200um`  | Set 10 with trees and the bile phase (the bile study at 200 um): `ged`, `ged_bile`, the cells and the MRI over 1800 s, 181 output times, every image from level 1 at each time and from level 0 at 0, 600, 1200 and 1800 s | 25 000 000 (500 x 500 x 100)  | 9.6 GB  | 6 min 12 s  | RTX 4090 | single    |
| `trees-200um` | The same without the bile phase: no `bile`, no `ged_bile`, the cell model `gdeobdtpa_liver.xml` (that of `vessels_10_ged_trees_cells.study.json`)                                                                       | 25 000 000 (500 x 500 x 100)  | 7.3 GB  | 2 min 56 s  | RTX 4090 | single    |
| `docs-1000um` | The example of the site's voxel viewer as `.github/workflows/docs.yml` makes it: the bile study at 1000 um over its first 600 s, 61 output times, the MRI and the images at level 1 (CI runs it on the CPU)                 | 200 000 (100 x 100 x 20)      | 35 MB   | 12.3 s      | RTX 4090 | single    |

Four were made on 2026-12-09 and 10 from main at `b3f2aef8` on hu-hpc, the cluster of
[On a Slurm cluster](slurm.md) (`scripts/slurm/submit.sh run` with 16 CPUs, `--threads 16`): the
bile study as `bile-200um` has it, its images and times alike, on the vessel sets of 10, 100,
1000 and 10 000 terminals per tree (`VESSELS`); `bile-100um` again on 2026-12-12 at `308f3c98`,
after the rename to voxstrata, on an L40S of 48 GB:

| Name                  | What                     | Voxels                          | Store   | Wall time     | GPU                   | Precision |
| --------------------- | ------------------------ | ------------------------------- | ------- | ------------- | --------------------- | --------- |
| `bile-100um`          | Set 10 at 100 um         | 200 000 000 (1000 x 1000 x 200) | 74.1 GB | 32 min 42 s   | L40S 48 GB            | single    |
| `bile-set100-100um`   | Set 100 at 100 um        | 200 000 000 (1000 x 1000 x 200) | 75.1 GB | 34 min 18 s   | A100 80 GB PCIe       | single    |
| `bile-set1000-100um`  | Set 1000 at 100 um       | 200 000 000 (1000 x 1000 x 200) | 75.3 GB | 44 min 9 s    | A100 80 GB PCIe       | single    |
| `bile-set10000-200um` | Set 10 000 at 200 um     | 25 000 000 (500 x 500 x 100)    | 9.8 GB  | 35 min 35 s   | A100 80 GB PCIe       | single    |

At 100 um the runs need 24.3 to 34.3 GiB of device memory at their peak (set 10 to set 1000), more
than the 24.8 GB an RTX 4090 has free (its early check refuses set 10 at 26.6 GB). Set 10 000 at
200 um takes as long as set 10 at 100 um with an eighth of the voxels: its transport runs 2038 s
of 2135 s. Set 10 000 does not run at 100 um today: its 6.7e9 well links exceed the 32-bit index
of a card's slab, which the approved plan of the scale-up (`docs/superpowers/specs/2026-12-10-voxel-scale-design.md`, #77) removes.

To open one, serve the directory and the viewer's page, in `viewer/`:

```bash
(
  trap 'kill 0' EXIT
  node scripts/serve.ts /datam2/workspaces/slidesim-reference 8010 &
  npx vite --port 5173
)
```

and open `http://localhost:5173/voxel.html?store=http://127.0.0.1:8010/bile-200um/result.zarr`
(or another run's name; several stores comma separated). **Open folder** opens a
store's `result.zarr` without a server.

## What it shows

- **Variables**: one or more, each in a view panel of its own. A variable is a field, its P1
  values at the vertices interpolated linearly over each triangle, or a value of the cells, one
  per element, flat over its triangles (the states of the model, its parameters, and the outputs
  of the study's `cells.outputs`). The toolbar shows them as chips: a chip's list switches its
  panel to another variable in place (one variable alone: as a single choice of what is shown),
  the button of a chip removes it (the last one has none), and the **Add** menu adds a panel.
  The first variable is shown at first. A result with a perfusion (its `flow`,
  [Contracts](contracts.md#result4)) offers its pressure too, in the group **Perfusion**: P1 at
  the vertices like a field, in Pa, and steady, the same at every time, so that the time bar does
  not change it; its range is its own, auto (its smallest and largest value) or fixed. It has no
  time course. A result without a perfusion has no such variable.
- **Panels**: one fills the view; two sit side by side, stacked where the panels' area (the
  viewer's width less the legend column beside it, or its whole width when narrow) is narrower
  than 700 px; three and four form a 2 x 2 grid; more a grid of ceil(sqrt(n)) columns. The
  panels are synchronized: one camera, one time, one probe and the same pinned points, one slide,
  and the same lines and opacity. With more than one, each names its variable in its corner.
- **Colormap and range**, per panel, in its legend beside the mesh: viridis (the default),
  cividis, magma, a diverging map (for changes) and grey; the range auto over all written times
  (the default), auto over the time shown, or fixed between two values (entering one fixes it).
  The range over all times is the union of the store's smallest and largest value of each
  written time (its `extents`, [Contracts](contracts.md#result4)), one read per variable, no
  frame loaded. **Tissue**, the opacity of the mesh's colours (over a slide too).
- **Log**, the switch beside a legend's colormap, colours by the logarithm of the values: a value
  v of the range [lo, hi] at the place ln(v / lo) / ln(hi / lo) of the colormap, so that each
  decade takes the same share of it, taken per pixel of the values the mesh interpolates (exact
  P1, as in linear), on the 2D slice and the 3D view's cut face, surface, iso-surfaces and volume
  alike. The legend's ticks are then its ends and the decades between them, and its note says
  `log`. A range that starts at 0 or below (a field of 0 at the first time, say) starts above 0
  instead: for the range of this time at the least value above 0 of that time, for the range of
  all times and a fixed one six decades below its high end, the same whatever times were shown
  before; the values at or below the low end take the first colour, and the note says which rule
  set it (`log from the least value above 0`, `log over 6 decades`). No log range spans more than
  30 decades (a value of 1e-40 does not stretch it), nor is one nearer flat than 1.001 drawn in
  log (its note says `linear: the range is too narrow for log`, in the FEM and the voxel views
  alike). A range with no value above 0 stays linear, and says so. The default iso levels lie at 25,
  50 and 75 % of the decades. A voxel store's image opens in log where a sample of its values
  spans more than three decades in its bulk (as [the voxel viewer](#the-voxel-viewer) decides
  it), and a log range from 0 there starts at the bulk's low end (the sample's 1st percentile
  above 0, at most six decades below the high end) in every range mode, else three decades below
  the high end (`log over 3 decades`). The sample is the image's coarsest level at the last time
  written, so the same whatever time the session opened at; a store being written takes it again
  at its newest time.
- **The session**: looping, the edges and each variable's colormap, range mode and scale (log or
  linear, once switched) stay as they were set when another store opens or another live run
  starts (a fixed range starts again from the new store's first frame: its values were those of
  the other store's).
- **Lines**: the edges of the mesh (on at first) and the outlines of the edge tags (the portal
  and central veins of a lobule), each a toggle; with a perfusion, the **Pressure lines** and the
  **Flow arrows**, and the **Arrows opacity** beside them
  ([Pressure lines and flow arrows](#pressure-lines-and-flow-arrows)).
- **Pan and zoom**: drag, wheel or pinch, from the whole scene down to single triangles; a double
  click fits the scene again. In any panel: the others follow.
- **Time**: the slider (its keys too: arrows, Home, End), play and pause, the loop (on at first:
  after the last written time, the first again; off, playback stops at the last, and **Play**
  there shows the first at once), the speed of 0.5, 1, 2, 5 or 10 output times per second (2 at
  first; the loop and the speed stay for the next store), and the time shown with its unit.
  Playback steps on its beat once the panels are ready: a voxel store's once the next time's
  bricks have arrived, a mesh's once the frame of the time shown is drawn. Where the store (or a
  live run) cannot keep the speed, it slows to what it delivers and says so in a note over the
  panels' corner; frames slower than the speed (a loaded machine) slow the steps too, but the
  store is not blamed for them. It holds while the slider is dragged and while the page is
  hidden. Moving the time, or pausing, puts it into the URL (`?time=`), so that the view can be
  linked. A voxel store opens, where the URL names no time, at the time its first variable shows
  the most.
- **Probe**: the value of each panel's variable under the cursor, in whichever panel it is (the
  other panels mark the point). A result with a perfusion adds the perfusion there, under
  **Perfusion**: the pressure (Pa, interpolated in the cell), the speed and the velocity's
  components x, y (and z in 3D) in µm/s, those of the cell (the mean over it of the run's
  conservative velocity), whatever the variables shown (the pressure as a variable has no row of
  its own: it is there). With the cursor away from the mesh, it
  shows the perfusion at the pinned point highlighted (an entry of the points' legend hovered),
  marked "at point n".
- **Pinned points**: a click on the mesh pins a point, further clicks further points, up to 8 (a 9th
  click says so instead). Each point has a number, which it keeps while it is pinned, also when
  another store opens or another live run starts (a new one takes the lowest free; a reload or a
  link numbers them in their order), and a colour of its own, and is marked with its number in every
  panel. Their time courses over the written times are plotted below the probe, a lane per variable
  and in it a line per point in the point's colour with its number at its end; each line grows as
  its times arrive, whatever the others load, and only the values at the points are kept, not the
  frames. The legend under the plot lists the points by number with where they are; hovering a line
  or an entry, or focusing its remove button by the keyboard, highlights the point's marker, its
  lines and its entry (a marker hovered on the mesh too). A point is removed by a click on its
  marker (by touch: a tap highlights the marker, a second tap removes it) or by its remove button
  (the focus then goes to the next one), **Clear** removes all. A click off the mesh pins nothing
  and says so; to pin a point next to another, zoom in.
- **Properties, totals and the run** (where the result has them: its `properties`, `totals` and
  `run`, [Contracts](contracts.md#result4); a live run's come with its mesh, its frames and its
  end). The fixed properties (the element sizes, the zonation, the coefficients over a map, the
  permeabilities) are variables of the group **Properties**, named in words (`element volume`,
  `S diffusion`; in the address by their id, `?vars=mesh.volume`), each with its units, and its
  description and id under its name in the legend: steady like the pressure, per vertex (P1, like
  a field) or per cell of the mesh (flat over it), in 2D and 3D, read once with the mesh. Below
  the time course, the **Totals over time** plot shows the run's totals in the same style, a
  lane per units with the units by its name and the time shown marked; amounts of substance in
  mol with an SI prefix per lane (per µm of the lobule's thickness in 2D; their rates per s), as
  the live page's totals. At first it shows the amounts of the fields; **Choose** lists all in
  their groups (Amounts, Flows through each boundary tag, Uptake into the cells, Balance), at most
  8 at once, each with a letter and a colour of its own (apart from the pinned points' numbers
  and colours) which it keeps while it is shown. The legend under it gives each total's value at
  the time shown; an entry hovered or focused (Tab) highlights its line, and a line under the
  legend (and under the choice) says what the total is. **About this run**, a disclosure at the
  end of the column, lists the study and the scene, the builds of voxstrata (with its commit) and
  sbmlsim-core, the processes and threads, the partition, the solver's settings and PETSc
  options, when it started and finished, the wall time of each phase, and the study as run and
  its scene as JSON. A slide drawn under the mesh is named there too, with the whole of what a
  registered one is (see [Slides](#slides)); that row is the viewer's, not the run's, so it comes
  after the run's own, and a store without the run information has no About panel to carry it.
  A read of the totals or the run information which fails is told over the view until one
  succeeds. A result without these groups shows none of them.

A store which is still being written (`written` below the number of times, see
[Contracts](contracts.md#result4)) opens too: its time bar ends at the last time written, and the
viewer looks for more every few seconds, or at once with **Refresh**, until the run ends.

## Pressure lines and flow arrows

A result with a perfusion (its steady `flow`: the pressure at the mesh's points, the velocity of
each cell) draws it over the 2D view, a 2D result or the 2D slice of a 3D one, in every panel:

- **Pressure lines**: the contours of the pressure at round levels of its range over the whole
  mesh, about ten, a step of 1, 2, 2.5 or 5 times a power of ten apart (a level on a bound of the
  range left out), as the 3D view draws them, white over a soft dark halo, thinner than the
  outlines of the tags. They are those of the P1 pressure exactly (marching triangles: a value
  within a millionth of the span of a level counts as on it, a level through a vertex passes
  through it exactly, a level along an edge is drawn along it once, a region of one value on a
  level has no line inside it); on a slice, of the pressure on its plane, at the same levels on
  every plane. The legend says the step ("Pressure lines every 50 Pa").
- **Flow arrows**: an arrow of the velocity of the cell at each point of a square grid in µm, 10 µm
  apart (doubled for a scene so large that its box would hold more than 2^18 of them), anchored at
  the origin, so that the arrows stay where they are as the view moves. Zoomed out, the grid is
  thinned by powers of two: every second point in each direction, every fourth, and so on, the
  finest which keeps the arrows at least 24 CSS px apart on the screen; zooming in brings the arrows
  between them back. An arrow is centred on its point. Its length is a·ln(1 + |v|/v₀) µm of its
  speed |v|: v₀ a hundredth of the reference speed vmax, the 99th percentile of the speeds of the
  mesh's cells (not the fastest: a few vessel cells far faster than the tissue would leave every
  other arrow short and dark), a such that an arrow of vmax is 0.8 of the spacing of the arrows
  shown, both in the legend with the colours of the speeds, from 0 to vmax on the same log scale,
  ln(1 + |v|/v₀) / ln(1 + vmax/v₀) (magma's red to its light yellow; the legend's ticks at 0, a
  tenth of vmax and "≥ vmax"), each arrow in a dark halo. A cell faster than vmax has the length
  and the colour of vmax. An arrow
  stays inside the mesh: it is at most twice as long as the distance from its point to the mesh's
  border along it, forwards or backwards, whichever is nearer, so that a point on the border has
  none, nor has one whose arrow would run along the border (the outline, a hole's wall), as on the
  3D cut. A point of speed 0, or off the mesh, has none. On a slice, an arrow is the velocity's
  projection on the plane, its direction and its length those of the components in the plane, while
  its colour is that of the cell's whole speed (the legend says so, in the words of the 3D cut's): a
  flow across the plane draws a short arrow in the colour of its speed, and a flow straight across
  it none. **Arrows**, among the opacities of the toolbar, is theirs.

The legend of the lines and arrows is the 3D view's: the step of the lines, the bar of the speeds,
a and v₀ and the spacing of the arrows shown, and where they stand. Where the panels' arrows
differ (another zoom), each panel has its own, named.

Their geometry is made off the page's thread once per result (the perfusion does not change with
time), on a slice once per plane; a draw resolves once they are on the screen. While the slice is
moved, a frame draws the lines and arrows of the plane it shows, never those of the plane it is
moving to, as long as their geometry is kept (the last four planes). Off, nothing of them is drawn.
They are in the URL (`?plines=1`, `?arrows=1`, `?aop=`).

## 3D results

A result of a 3D mesh (tetrahedra, `dimension: 3`) is shown on a slice: the cut of the mesh by a
plane across one axis, x, y or z, at a position on it. It opens on z at mid-height. The **slice
bar** above the time bar chooses the axis (each axis keeps the position it was left at; one not
chosen yet opens at its middle) and moves the plane: its slider over the mesh's extent on the axis
(an arrow key moves it by a hundredth of the extent, with Shift by 0.1 um, Page Up and Down by a
tenth, Home and End to the bounds) and a field for the exact position, um to 0.1 um. The picture's
axes are the other two in increasing order (y and z on a slice across x): on a slice across z, x
to the right and y downwards as on a 2D result; across x or y, z points upwards, so that a slab
stands as it lies.

Everything of 2D is there on the slice: the fields exact (P1 on each cut tetrahedron), a cell
value flat over the cut of its tetrahedron, the edges of the cut (where the plane crosses the
faces of the tetrahedra, each once; faded where the cuts on their sides are small on the screen,
as where the plane passes near a vertex of the mesh, and a thin cut's two sides drawn as one
line), the outlines of the tags of the facets (the walls: where a
wall crosses the plane a line, a wall lying in the plane outlined at its border), the panels on
the same plane, the probe and the pinned points. The probe reads the point of the plane under the
cursor (its x, y and z beside the values); a click pins that 3D point, whose time course is that
of the point whatever slice is shown later. A pinned point is marked where it lies along the
slice's axis, faded while it is off the plane. The tags of the cells (the tissue) have no outline
on a slice.

A position beyond the mesh is taken as its bound. The slice at the lowest bound shows the mesh's
boundary there (its faces in the plane), as the slice at the highest bound does. A vertex within a
millionth of the mesh's extent of the plane counts as on it, so that the faces of a mesher's slab,
whose coordinates differ in the last digits, show as faces. A plane which cuts nothing of the mesh
(at the corner of a hexagon, or between two parts) shows no picture and says so.

The slice is computed on the GPU (`viewer/src/slice/gpu-slice.ts`): the mesh stays on the device,
once for all panels, and a new plane is a few dispatches, drawn by the same passes as a 2D mesh
without a read-back but for the count of the cut tetrahedra (a slice which does not fit its
buffers grows them and is made again before it is shown). A time step gathers the new values at
the points of the slice without slicing again. A slider move on 10^6 tetrahedra is drawn in about
20 ms on an integrated GPU ([The 3D viewer and the browser
slab](results/2026-12-lobule-3d-viewer.md#the-slice-in-the-page)), the renderer chosen in [The 3D
renderer benchmark](results/2026-12-viewer-3d-benchmark.md).
The CPU slice of `viewer/src/slice/slice.ts` is the exact reference of the GPU's in the tests.

## The 3D view

The **View** switch at the start of the slice bar of a 3D result chooses between the **2D** slice
and the **3D** view, in which every panel shows the mesh in 3D: its boundary surface coloured by
the panel's variable, cut by the slice's plane. The plane is the slice's, moved by the same
controls (the axis, the slider and the field), so that a switch between the views keeps it; the
3D view adds beside them the **mode** (Cutaway, Iso-surfaces or Volume), **Clip**, which turns the
cut off to show the whole surface, and the **flip** button, which keeps the part above the plane
instead of the part below. A 2D result has no switch.

- **The camera.** Drag turns the mesh about the centre of the part shown (z up), a right drag or
  Shift and drag pans, the wheel or a pinch zooms, a double click or a double tap resets the view;
  on the focused canvas the arrows turn, Shift and the arrows pan, + and - zoom, and Home or 0
  reset. The panels share one camera: turning one turns all. The default view, from above and the
  side, fits the part the clip keeps to the panel, a thin slab too; **Fit view** of the toolbar
  resets it.
- **The cut face** shows the field inside exactly as the 2D slice does (the P1 values of a field
  interpolated on the plane, a cell value flat over the cut of its tetrahedron), unlit, so that its
  colours are those of the legend. The boundary surface is lit by a light at the camera, so that
  its shape reads. **Tissue** is the opacity of the surface and the cut face.
- **The lines.** The wall checkboxes tint the faces of their walls in the legend's colour over the
  field, and outline their cut on the cut face; **Edges** draws the edges of the triangles of the
  surface and of the cut, faded where they get small on the screen as on the slice, and those of
  a wall inside the mesh while its checkbox draws the wall.
- **Pressure lines.** Of a result with a perfusion, the checkbox **Pressure lines** of the Lines
  group draws the contour lines of its steady pressure (the P1 pressure per point, in Pa) on the
  boundary surface and on the cut face, in every mode: a thin white line in a dark casing (over the
  volume's cloud one faint line in the colour of the page's text), about ten of them at round levels
  evenly spaced over the pressure's range (multiples of 1, 2, 2.5 or 5 times a power of ten,
  strictly inside the range, so that a wall at the lowest or the highest pressure has none along
  it), whose spacing the legend says ("Pressure lines every 200 Pa"). A line lies at its level
  exactly: the pressure is linear in each tetrahedron, and the lines are its levels on the faces and
  the cut (marching triangles). A region of a constant pressure draws none inside it, and an edge
  lying on a level (a ridge, a valley, a region's border) is drawn once. The lines are found on the
  graphics device: those of the surface once, those of the cut again whenever the clip moves, never
  while the view turns.
- **Points.** The probe reads the point of the surface or the cut face under the resting cursor; a
  click pins that point (also at opacity 0), whose time course is that of the 3D point as on the
  slice, and whose marker is drawn where it lies: hidden while the surface is in front of it, and
  faded while the point lies in the part the clip removes, as a point off the slice is on the
  slice. A click on a marker removes its point; on a phone a tap beside it highlights it, and a
  second tap removes it.
  Of a voxel store the probe reads the point the cursor picks as it moves (or where a touch taps):
  the nearest iso-surface or vessel tube under it, the tube's tree and radius beside the values;
  in the volume mode, with no tube there, the point where the ray enters the grid (the box the
  clip keeps of it), which the probe says ("where the ray enters the grid"); the iso mode picks
  nothing between its surfaces. The values are those of the point at the finest level written at
  the time shown, as on the slice. A pick draws that one pixel again, of its depth and of what it
  shows there, and reads it back: on pointer moves only, never per frame, one at a time for all
  panels (the last position wins), so that a turn does not wait for it. It picks again where the
  view changes under a resting cursor or the last tap (another time; a turn, once it ends) and
  where what it picks is drawn anew (the tubes arrive, the iso-surfaces of a new time or level);
  the last tap of all panels is the probe, so a tap in another panel moves it there. A point
  picked at another time is not shown under the time shown; a new time drops only a point on an
  iso-surface (where the ray enters the grid and the tubes are the same at every time). A pick
  which fails reads no point, and says why on the console.
- **Time** works as on the slice: playing, the time bar and `?time=`; a run which grows (a store
  being written, or a run in the browser) shows each new time in the view the user left.

**Iso-surfaces**, the second mode, draws in each panel the surfaces on which its variable has a
value, its levels, inside the boundary surface, which is drawn see-through: **Tissue** is that of
the boundary over them, both its sides, so that the part the clip opens is a box seen into (of
each side the face nearest the eye, the far side under the near one: opaque, it is the cutaway's
surface). The clip cuts the iso-surfaces as it cuts the boundary; there is no cut face.

- **The levels.** Each panel has three, in its legend beside **Iso**, in its variable's units. By
  default they lie at 25, 50 and 75 % of the panel's colour range (in the soft colour of the
  range's own fields) and follow it: under the default range, of all times, they stay put while
  the time moves or plays; under **Auto, this time** they move with the time. A value entered
  stays at that value in units whatever the range or the time; a field emptied turns its level
  off. When the mode opens again, the default levels are set anew, but those entered or emptied
  stay, in the view or in the link it opened from. A colour range of no width (a variable uniform
  at every time, or at the time shown under the range of this time) gives no default levels, and
  the note over the panels says so: "S is uniform at all times (0.500 mM): it has no default iso
  levels." (while a store is still written, or a run computed: "S is uniform at the 2 times
  written so far (0.500 mM): it has no default iso levels yet."). While the range moves, a level
  field being edited (focused, or with text not entered yet) keeps its text, and shows the level
  once left. Each level is marked on the colour bar; marks which would touch (levels close
  together in a wide range, of colours alike) are labelled over the bar by the number of their
  field. A level outside the field's values at the time shown draws nothing; when no level of a
  panel draws anything, the note over the panels (and the canvas's description) says why: "No
  iso-surface of S at 16 min: its values lie between 4.990 mM and 4.997 mM." (for cell values:
  "its values averaged to the vertices lie between ..."; for a uniform field: "its values are
  uniform there (0.500 mM)"). This is the case of S in the docs example at 16 min, whose values
  then lie near the top of the range of all times: **Auto, this time** puts its levels within
  them. Another store forgets the levels, as it forgets the camera.
- **The colours.** An iso-surface has the colour of its level in the colormap, flat, lit by the
  light at the camera on either side (so its shape reads): the legend's colour of its level, times
  the light.
- **Cell values** have no surface of a level within a tetrahedron: they are averaged to the
  vertices first (each vertex the mean of the tetrahedra around it, weighted by their volumes), and
  the legend says so ("Averaged to the vertices for the iso-surfaces"). The cutaway keeps them flat.
- **Points.** A click pins the point of what the pixel shows: an iso-surface seen through the
  boundary, else the boundary.
- An iso-surface with more triangles than the graphics device holds (about 2.8 million at its
  default limits) is drawn as far as it fits, and a note over the panels says that it is
  incomplete. Iso-surfaces which cannot be drawn at all (the graphics device or the worker of the
  average failed) are left out, the boundary drawn as before, and the note says why ("The
  iso-surfaces could not be drawn (why).").

**Volume**, the third mode, draws each panel's variable as a see-through cloud through the whole
mesh, outlined by faint lines: the boundary's feature edges (where its faces meet at more than
30 degrees, as a box's or a prism's edges, and its borders) with **Edges**, and the walls' cuts by
the plane of the clip with their checkboxes, both hidden behind the boundary and the cut face. The
boundary itself and the cut face are not drawn: the cloud is the picture, and a surface over it
would tint every pixel of it, so that its colours would no longer be the legend's.

- **The cloud.** A point of the cloud has the colour of its value in the colormap (unlit), and a
  density which grows with its place t in the colour range, none at the range's low end and below
  it, t^2 times **Tissue** above it, absorbed along the line of sight from the front: the low
  values are clear, the high ones dense. The density is relative to the mesh's box, per its mean
  chord (4 V / S, its volume over its surface: the mean length of a line through it): at 100 %,
  light crossing a mean chord through the highest values keeps e^-3, through values half way up
  the range e^-0.75, so that the cloud reads through its whole depth whatever the mesh's size,
  shape or grid, as dense through a cube as through a thin slab (a vertical line through the half
  the clip keeps, at the range's top: 89 % in a cube, 61 % in the 75 um slab). It is of the whole
  box, so that the clip does not change it. At the mesh's border the cloud fades out over a
  voxel. When a panel's values all lie at or below the low end of its range, no cloud is drawn
  and the note over the panels says why: "No cloud of S at 0 s: its values lie at or below
  0.00 mM, the low end of the colour range." The note looks at the values of the whole mesh: a
  clip which keeps only a part of it at or below the low end shows an empty panel without it.
- **The clip** cuts the cloud: only the part it keeps is drawn, and moving the plane moves the cut;
  the walls' cuts on the plane and the feature edges which end at it show where it lies.
- **Cell values** are averaged to the vertices first, as for the iso-surfaces, and the legend says
  so ("Averaged to the vertices for the volume").
- **Points.** A click pins the point where the cloud under the pixel reaches half its opacity
  (where its colour mostly comes from); through a cloud thinner than that, the point where the
  line of sight enters the mesh: the boundary, or the plane of the clip.
- **The grid.** The values are resampled into a regular grid of voxels over the mesh's box, which
  follows the box's aspect (a thin slab is a thin grid). It has 64 voxels per tetrahedron of the
  mesh, at least 8.4 million (203^3 for a cube, voxels of 1.4 um for the 75 um slab of the live
  page), and at most as many as the GPU memory of the volume allows: 256 MiB in all, about 25
  million voxels for one panel (293^3 for a cube, 2.5 um for the seven lobules, which take all of
  it, as do the vessels' block and larger meshes), shared by the panels, each of which adds a value
  per voxel (16.8 million voxels for two panels). So a small mesh takes a third of that memory and
  is drawn sooner. When the GPU cannot hold the grid, the note says so and the panels are drawn
  without the cloud.
- **Turning.** The cloud is drawn by marching the line of sight of each pixel through the grid in
  steps of half a voxel (at most 512 a line). While the view moves (turned, zoomed, the opacity or
  the clip's plane dragged, its side flipped) it is drawn at half the resolution with steps of 2
  voxels, and in full once it rests for 150 ms: a frame of a turn of 10^6 or 2e6 tetrahedra takes
  about 11 ms on an integrated GPU (Intel UHD 770; the gate is 33 ms), the seven lobules about 9
  ms.

**Flow arrows**, a checkbox of the Lines group of a result with a perfusion, show its velocity
(per cell, of `flow/velocity`) as 3D arrows (a shaft and a head) turning with the view, by the
convention of the 2D view's arrows, so that the 2D slice and the 3D cut show the same ones;
**Arrows**, among the opacities of the toolbar, is theirs. Their legend, under the panels' (the
2D view's, one per panel where the panels' arrows differ), states their scale:

- **Where.** On a grid of 10 µm anchored at the origin (coarser by powers of two in a box too
  large for 2^18 of its points), thinned by powers of two as the view zooms out so that the
  arrows drawn are at least 24 px apart on the screen; zooming draws more or fewer of the same
  arrows, which stay where they are. In the cutaway with the clip on, on the cut face (the grid
  in its plane), drawn where the cut face shows; in the volume and the iso mode, on the 3D grid,
  cut by the clip as the picture is: over the volume's cloud, inside the iso mode's see-through
  boundary, hidden by an opaque vessel in front of them. In a deep box the grid's layers one
  behind the other would crowd the picture, so there the grid is thinned further: at most one
  arrow per 24 px square of the box's mean picture (a turn keeps them). The cutaway without its
  clip has none (they would lie under its opaque surface), and the note over the panels says so.
  Each arrow is centred on its grid point and takes the velocity of the tetrahedron the point
  lies in; off the mesh a grid point has none.
- **Which way, how long.** On the cut face an arrow is the projection of the velocity on the
  plane: its direction and its length those of the velocity in the plane (a flow nearly across
  the plane draws a short arrow, one straight across none); in the volume and the iso mode the
  whole velocity gives both. The length is a·ln(1 + |v|/v₀): v₀ is a hundredth of the reference
  speed vmax, the 99th percentile of the speeds of the mesh's cells, and a makes an arrow of vmax
  0.8 of the spacing of the arrows shown, so that a speed 100 times slower than vmax still shows
  and none reaches the next arrow; a faster cell has the length of vmax. An arrow
  is kept inside the mesh: no longer than twice the distance from its middle to the mesh's
  border along it (the outline, a hole, a lumen), forwards or backwards, whichever is nearer.
  The legend states a, v₀ and the spacing of the arrows shown; a tissue without flow has none,
  and its legend says so. Nothing is claimed of arrows not drawn (the cut face seen from the
  kept side, opacity 0).
- **Colour.** As in the 2D view: the cell's whole speed from 0 to vmax on the length's log
  scale, ln(1 + |v|/v₀) / ln(1 + vmax/v₀), so that the bulk of the cells, far slower than vmax, is
  not all at the bottom, in magma's share from 0.4 (red) to 1 (light yellow), a faster cell light
  yellow; the legend's bar has its ticks at 0, a tenth of vmax and "≥ vmax". The arrows are lit
  by the light at the camera, so that their shape
  reads.
- **When.** The reference speed and the arrows of a plane or of the volume are found on a worker,
  which walks through the tetrahedra from each grid point to the next and along each arrow to the
  border; once per plane of the clip and layout: moving the clip finds those of its plane,
  turning or zooming the view finds none. While a newer plane is sliced, the plane drawn keeps its
  arrows. On 10^6 tetrahedra the first arrows of a mesh take 0.4 to 0.9 s (the worker's copy of
  the mesh and its neighbours); turning with them on keeps its frame time (about 10 ms on an
  integrated GPU, Intel UHD 770, as without them; the gate is 16 ms), and a move of the clip with
  them is drawn in 37 to 48 ms (the gate is 100 ms; `e2e/arrows.perf.ts`).

**Vessels.** A result with vessel trees (the vessel tree example: its `vessels`,
[Contracts](contracts.md#result4)) draws them in the 3D view, in every mode: a lit tube along each
segment with its radius, its ends rounded so that the segments of a tree join, narrowing along a
segment to the widest segment of its tree which continues from its end (tapered where the radii of
joined segments differ), in the colour of its tree's walls: arterial (A) red, portal (P) violet,
venous (V) blue, biliary (B) green (the faces of the block are grey). Where a segment narrows,
its tube is narrower than the lumen the mesher cut for it (a capsule of the segment's radius), so
the hole in the cut face may show a thin rim around the tube's cap. The trees reach beyond the
block: the tubes are cut by the mesh's box, unless **Whole trees** is checked, and by the clip,
the cross-section of a tube on the cut (its cap) drawn over the cut face and its lines; the
default view fits the mesh either way. The **Vessel trees** group of the toolbar has a checkbox
per tree with its swatch, which shows or hides it, and **Whole trees**; **Vessels**, among the
opacities of the toolbar after **Tissue** (that of the mesh), is the vessels' opacity. The tubes
are opaque at 100 %: under a see-through tissue they show through it, and they hide what
lies behind them (in the volume mode the cloud is drawn in front of them only). Below 100 % the
nearest tube under a pixel is blended over what lies behind it, the tissue over it in turn. The
probe on a tube reads its tree and radius beside the values of the point; a click pins its point.
A tube is shaded once per pixel, its outline from a ray per sample where it crosses the pixel, so
that it is as smooth as multisampled. Turning a box of 384,000 tetrahedra with 10^4 segments draws
a frame in about 12 ms on an integrated GPU, also from near the trees, see-through (Intel UHD 770;
10 ms without the trees, the gate is 16 ms, `e2e/vessels.perf.ts`).

The boundary surface is found once per mesh, on a worker, whichever panel asks first: every panel
draws it from one copy on the GPU with the tags of its faces, and a return to the 3D view finds it
again at once; the GPU's copy goes with the last panel of the 3D view. The cut face is the GPU's
slice of the plane, shared with the 2D view. Turning the view draws a frame of the seven lobules
(451,779 tetrahedra) in about 11 ms on an integrated GPU (Intel UHD 770; the gate is 16 ms), and a
move of the clip on 10^6 tetrahedra is drawn in about 30 ms (the gate is 100 ms). The iso-surfaces
are found on the GPU (marching tetrahedra, all levels in one pass): a change of a level, or a new
time, on 10^6 tetrahedra is drawn in about 33 ms (the gate is 200 ms). The average of cell values
needs a table of the tetrahedra at each vertex, made once per mesh on a worker; while it is made
the view is drawn (and turns) without the iso-surfaces. In the volume mode a new time on 10^6
tetrahedra is resampled and drawn in about 65 ms (the gate is 500 ms). These are the gates of
`e2e/view3d.perf.ts` ([Development](development.md#the-viewer)).

## URL parameters

The viewer's pages (`viewer/app/`, `viewer/app3d/` and `viewer/vessels/`) take:

- `?result=<url>`: the store to open instead of the page's example, its `result.zarr`, absolute or
  relative to the page, which opens without the view of the example (its variables and its time),
  at its first time on its first variable unless the other parameters say otherwise. A store of
  another origin needs a server which allows it (CORS), as `scripts/serve.ts` does (see [A real
  slide, locally](#a-real-slide-locally)). The viewer tells the kind of store by its root
  `zarr.json`: a `result/4` store and a `result/5` store of the voxel engine open here (the latter
  as [The voxel viewer](#the-voxel-viewer) says), and any other version is refused naming it. A
  store written before the rename is refused with `written by slidesim: rerun it with voxstrata`. <!-- voxstrata-rename: keep -->
  Without a store, the viewer's form opens one by its URL or, in Chrome and Edge, from a local
  folder (**Open folder**).
- `?budget=512`: the GPU's atlas of a voxel store's bricks, in MiB (256 without it); a value
  which is no number above 0 is said in a note and the default used. Another budget makes the
  atlas again at the view shown. A result on a mesh ignores it.
- `?slide=<url>`: the slide under a result of a slide scene (see [Slides](#slides)).
- `?vars=<names>`: the variables shown, a panel each, by name and comma-separated
  (`?vars=S,P,protein`, `?vars=S,pressure`); a field before a cell value of the same name, which
  is then named by its key (`cells:S`), and both before the pressure of a perfusion
  (`flow:pressure` where a field or cell value is named `pressure`), and all before a fixed
  property (`property:S`, `?vars=S,zonation`). Names the store does not have are left out;
  without a known one, the first variable is shown. Choosing variables in the toolbar updates it,
  so that the view can be linked.
- `?pins=x1,y1;x2,y2`: the pinned points, in um of the mesh (of the slide frame for a slide
  scene), rounded to 0.1 um, numbered in their order (`?pins=30120.5,20200;30400,20300.2`); on a
  3D result points of three coordinates (`?pins=120,250.5,300`). Points of the other dimension
  are dropped, named in a message, then points off the mesh, then the first 8 are taken, each with
  a message. Pinning and removing points updates it, so that a view with its time courses can be
  linked.
- `?slice=z:150`: the slice of a 3D result, its axis and its position in um, rounded to 0.1 um;
  without it z at mid-height. A position beyond the mesh is taken as its bound. Moving the slice
  updates it; a 2D result ignores it.
- `?view=3d`: the 3D view of a 3D result ([The 3D view](#the-3d-view)); `?view=2d`, the 2D slice
  (without the parameter the page's default: the slice, but on the pages of the 3D example and of
  the vessel tree example and on the live page's slabs, which open in the 3D view). Choosing the
  view updates it.
- `?mode=cutaway`, `?mode=iso` or `?mode=volume`: the mode of the 3D view; a mode it does not know
  is shown as the cutaway, with a note. A voxel store offers the iso-surfaces and the volume, and
  shows the volume, with a note, for the cutaway and for a mode it does not know.
- `?iso=1.5,2.7,off;101,off,102.1`: the levels of the iso-surfaces, the panels' in their order
  (`;` between them), three each (`,` between them): a value in the variable's units, `off`, or
  nothing for the default, of the colour range; nothing at all while every level is the default.
  A link shows the same iso-surfaces through its time (`?time=`) and the range's mode, which is
  of all times when the page opens. Setting a level updates it. What is not a level is shown as
  the default, with a note.
- `?cam=tx,ty,tz,yaw,pitch,distance`: the camera of the 3D view, the point it turns about (um),
  its angles in degrees (the yaw, a turn about z, within (-180, 180]; the pitch, above the horizon,
  within ±89.4) and its distance from that point (um, from a thousandth of the radius of the
  sphere around the mesh to 50 of them, as far as zooming goes), each to one decimal; without it
  the default view. Turning, panning or zooming updates it a few times a second, a reset removes
  it; so does another store, whose mesh is another. A link with it opens the same picture.
- `?clip=on` or `?clip=off`: the cut by the slice's plane in the 3D view (on without it), and
  `?side=below` or `?side=above`, the part of the mesh it keeps (below without it). The plane is
  that of `?slice=`.
- `?trees=A,V`: the vessel trees shown in the 3D view of a result with vessel trees, by their
  letters (`none`: none of them); without it all of them. `?vop=0.5`: their opacity, from 0 to 1;
  without it 1. `?wtrees=1`: the whole trees, not cut by the mesh's box. Choosing them updates
  these; a tree the result has not, or an opacity outside 0 to 1, is left out with a note (all the
  trees shown when it names none the result has). A result without vessel trees ignores them.
- `?plines=1` and `?arrows=1`: the pressure lines and the flow arrows of a perfusion on, in the
  2D and the 3D view ([Pressure lines and flow arrows](#pressure-lines-and-flow-arrows)), `0` or
  none off; switching them updates it (`0` once switched off, so that a page whose viewer has them
  on keeps them off). `?aop=0.5`: the opacity of the arrows, 0 to 1 (1 without it). A result
  without a perfusion ignores them.
- `?time=960`: the time shown, in s of the result: the output time nearest it (the earlier of two
  as near), a time before the first or after the last the run's first or last; without it, or
  with one which is no number, the first. A store still written shows its last written time until
  that one is written. Moving the time, or pausing, updates it.
- `?theme=light` or `?theme=dark`: the colour scheme by name. Without it the page takes the one
  chosen with the toggle of this documentation, else the system's.

A value of `?view=`, `?mode=`, `?cam=`, `?clip=`, `?side=`, `?iso=`, `?trees=`, `?vop=`,
`?wtrees=`, `?plines=`, `?arrows=` or `?aop=` which the viewer does not know is said in a note
over the panels and shown as the default; the URL then says what is shown.

A store which cannot be opened is reported with the reason, beside a field for another URL; one
opened from that field opens as one of `?result=` (without the view of the page's example) and goes
into the URL, so that a reload or a link shows it again. The live page takes `?vars=`, `?pins=`,
`?slice=`, `?plines=`, `?arrows=` and `?aop=` as well (its viewer has the pressure lines and the
flow arrows on), and on a slab those of the 3D view, not `?time=` (each run starts with the
variables chosen, the points pinned, the slice and the view, the time courses growing as the
frames are computed), and has parameters of its own,
`?scene=slab3d` or `?scene=slab3d150` (the 3D slab of 75 um or of 150 um, [Lobule demo](demo.md)),
`?workers=N` and `?coi=0` ([Lobule demo](demo.md#on-all-cores)). In live mode the loop plays the
times computed so far.

## The custom element

The viewer is the custom element `<voxstrata-viewer>`, defined by the module
`voxstrata-viewer.js` of the viewer's build (`npm run build --prefix viewer`, in `viewer/dist`; its
chunks load beside it). A page embeds it as the viewer's page does:

```html
<script type="module" src="viewer/voxstrata-viewer.js"></script>
<voxstrata-viewer
  result="example/result.zarr"
  vars="S,P"
  time="960"
  style="height: 600px"
></voxstrata-viewer>
```

Its attributes (and properties of the same names) are `result` and `slide`, URLs relative to the
page, `budget`, the atlas of a voxel store in MiB (as `?budget=` takes it), `vars`, the
variables shown (as `?vars=` takes them), `pins`, the pinned points (as `?pins=` takes them),
`slice`, the slice of a 3D result (as `?slice=` takes it), `time`, the time shown (as `?time=`
takes it), `view`, `mode`, `cam`, `clip`, `side` and `iso`, the 3D view, `plines`,
`arrows` and `aop`, the perfusion drawn (as the parameters of the same names take them), and
`theme`; `live="<url>"`, the folder of the lobule demo's bundle, puts it in live mode, with
`workers`, the kernel workers at first. It fires `open`, with the URL in `detail[0]`, when a store
is opened from its own form, `vars`, with the variables in `detail[0]`, when the user changes them
(and once at first when `vars` names variables the store does not have), `pins`, with the points
in `detail[0]` as `pins` takes them (empty: none), when the user pins or removes one (and once at
first when points of `pins` are dropped), `slice`, with the slice in `detail[0]`, when the user
moves it (and once at first when `slice` was beyond the mesh or no slice), and `time`, with the
time in `detail[0]` as `time` takes it, when the user moves the time or pauses (and once at first
when `time` was no output time: the one shown, or empty for none), and `view`, `mode`, `cam`,
`clip`, `side`, `iso`, `plines`, `arrows` and `aop`, each with its value in `detail[0]` as its
attribute takes it, when the user chooses the view, the mode, the clip or its side, moves the
camera (`cam` empty: the default view), sets an iso level (`iso` also when the mode opening again
sets levels to the default), switches the pressure lines or the flow arrows or sets the arrows'
opacity; `cam` and `iso` empty also when another store opens (unless the page gives them with
it); and once at first for a value it does not know (the one shown). Points, slices, times and
views the page sets are shown without one.
The element holds the viewer in an open shadow root: the page's styles do not reach it and its
styles do not leave it, but for the colours, which it reads from the public tokens of sbmlsim-web
(`--sbmlsim-bg`, `--sbmlsim-fg`, `--sbmlsim-accent` and the others of `viewer/src/theme.css`), so
that a page which themes those themes the viewer too. It follows the page's `color-scheme`. It fills
the height its page gives it; narrower than 720 px (its own width) it stacks the toolbar, the mesh,
the slice bar of a 3D result, the time bar and the legend with the probe, and needs the height they
take, so that a page leaves its height free there, as the viewer's page does. All panels of a viewer
draw with one WebGPU device, which the viewers of a page share.

## Slides

A result whose scene lies in a slide's frame carries the slide in its root attributes, `slide:
{ name, um_per_px }` ([Slide frame](contracts.md#slide-frame)). The slides themselves are private
data, so their location is never in a store: the viewer is given one with `?slide=<url>` (the
attribute `slide` of `<voxstrata-viewer>`), beside `?result=<url>`.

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
The slide's level-0 pixel size must be the scene's `slide.um_per_px` (to 1e-6), and its name the
scene's `slide.name`. The slide's names are its multiscale's `name` and the last part of its URL
without `.ome.zarr` or `.zarr`, and either may match: the stores of the slide data are named by
their slide (`mouse_apap_281mg_m1_he.zarr`), while their series carry the scanner's name (`Scene
1`). Slides of one scanner share a pixel size, so the name is what tells them apart. A slide of
another pixel size or name, or a slide under a result without `slide`, is refused with a message
which names both, and the result is shown without it.

**A registered sibling.** A second stain of the same block is a serial section in its own frame,
and placing it under the mesh needs it resampled onto the scene's slide first. A pyramid written
that way says so in its root attribute `voxstrata`
([Registered slides](contracts.md#registered-slides)): `registered_to` is the `slide.name` of
the frame its pixels now lie on, with the median and the 95th percentile of the non-rigid
residual where the writer recorded them. The viewer accepts such a slide under a result of that
frame, although its own name is another, and the pixel size of its level 0 must still be the
scene's. It keeps its own name on the toolbar, whatever its store is called, with `registered,
median <n> µm` beside it and the whole of it (`registered to <frame>, median <n> µm, p95 <n> µm`)
in the title of that text, and in the About panel where the store has the run information that
panel is drawn from. So nobody reads a figure as the stain the result was meshed from. A pyramid
registered to some other frame is refused like any other mismatch, and a residual which is not a
finite distance is left out rather than shown.

**Loading.** The viewer draws the level whose pixel is the coarsest not coarser than a screen
pixel, and loads only its tiles (its chunks) which the view shows, nearest the centre first, six
at a time; a load the view no longer needs is cancelled. A tile which several panels show loads
once. A tile not loaded yet is stood in for by a coarser tile already there. Loaded tiles stay on
the GPU within 256 MiB, shared by the panels, the least recently used leaving first. Each panel
keeps its own textures of the tiles it shows, within its share of that; one cache of tile
textures on the shared device, which every panel binds, is a follow-up. The source looks for
`zarr.json` first, so a slide on Zarr v2 logs one 404 in the browser's console, for that probe:
this is expected.

**Display.** Magnified, the slide's pixels are drawn sharp, with an edge of one screen pixel;
smaller than the screen's pixels, they are filtered linearly. Each tile holds its neighbours'
edge pixels, so that there are no seams. The toolbar names the slide, shows it or not and sets
its brightness, contrast and opacity; the mesh is drawn at 60 % opacity over a slide at first.
A registered sibling is named there with what it is, as above.

## A real slide, locally

The slides are not on the site. To look at one under its result, serve the slide's store and the
run's directory over HTTP with CORS (`scripts/serve.ts`, on 127.0.0.1, which needs Node 22.18 or
later to run TypeScript as it is), and open the viewer's dev server on both. For the 281 mg slide,
first a run of its study cut to 5 min of simulated time, an output every minute, which is enough to
look at the alignment (a minute or two on two cores; the study itself runs 24 h):

```bash
cd viewer
S=$PWD/../testdata/studies/slide_fields/281mg_m1
mkdir -p /tmp/run281
jq --arg s "$S" '.scene = "\($s)/scene.json"
  | .cells.model = "\($s)/../../../models/spt_liver_cell.xml"
  | .time.end = 300 | .time.outputs = [0, 60, 120, 180, 240, 300]' \
  "$S/spt_batched.study.json" > /tmp/run281/short.study.json
taskset -c 0-9 nice -n 10 \
    voxstrata run /tmp/run281/short.study.json --out /tmp/run281/out
```

Then the three servers, in a subshell, so that Ctrl-C stops them all (a subshell has no job
control: its background jobs get the signal with it, and the trap ends what is left):

```bash
(
  trap 'kill 0' EXIT
  # the slide data (mouse_apap_281mg_m1_he.zarr) and the run (result.zarr)
  node scripts/serve.ts "$SLIDEVIZ_DATA" 8001 &
  node scripts/serve.ts /tmp/run281/out 8002 &
  npx vite --port 5173
)
```

and open `http://localhost:5173/` with `?result=http://127.0.0.1:8002/result.zarr` and
`&slide=http://127.0.0.1:8001/mouse_apap_281mg_m1_he.zarr`. The toolbar names the slide; another
slide of the data (`mouse_apap_000mg_m1_he.zarr`) is refused with a message. Check by eye that the
portal and central veins of the mesh (the tag outlines) lie on the vessels of the slide, at the
fitted view and zoomed in on a few vessels near the borders of the tissue, and that no tile borders
show while zooming through the levels. Screenshots of a real slide stay local: the slide data is
private.

## Browser support

The viewer needs WebGPU: a recent Chrome or Edge, Safari 26 or later, or Firefox on Windows or
macOS. A browser without it gets a message which names these, and no fallback: a second renderer
in WebGL would double the code for a shrinking set of browsers. The layout holds from 390 px wide
up, in light and dark.

## Building it locally

The site's build in CI puts the viewer's build and the example's store beside the page
(`scripts/viewer/bundle.sh`). Locally, with a store of your own:

```bash
cargo build --release -p voxstrata
target/release/voxstrata run \
    testdata/studies/lobules/viewer_example.study.json --out /tmp/example
npm ci --prefix viewer
scripts/viewer/bundle.sh target/viewer app /tmp/example/result.zarr
python3 -m http.server --directory target/viewer 8000
# open http://localhost:8000/app/
```

The page of the 3D example the same way, its store from 2 processes of 2 threads (`mpiexec`,
[Example studies](examples.md#3d-lobules)):

```bash
mpiexec -n 2 --bind-to none target/release/voxstrata run --threads 2 \
    testdata/studies/lobules3d/viewer_example.study.json --out /tmp/example3d
scripts/viewer/bundle.sh target/viewer app3d /tmp/example3d/result.zarr
# open http://localhost:8000/app3d/
```

The page of the vessel tree example with the store of its release, checked against the sha256
pinned in `.github/workflows/docs.yml` (or one of your own from `scripts/examples/vessels_ged.sh`):

```bash
release=https://github.com/matthiaskoenig/voxstrata/releases/download/example-vessels-ged-308f3c9
curl -fLO "$release/vessels-ged-308f3c9.result.zarr.tar"
sha256sum vessels-ged-308f3c9.result.zarr.tar  # as VESSELS_SHA256 of the workflow
mkdir -p /tmp/vessels && tar -xf vessels-ged-308f3c9.result.zarr.tar -C /tmp/vessels
scripts/viewer/bundle.sh target/viewer vessels /tmp/vessels/result.zarr
# open http://localhost:8000/vessels/
```

The voxel viewer's page with the runs of its releases ([The runs on the site](#the-runs-on-the-site),
pinned in the workflow's step "Fetch the voxel viewer's runs"), the first of them also as the
page's own example (the site's build makes that one); its shards are read by ranges, which
`viewer/scripts/serve.ts` answers and `python3 -m http.server` does not:

```bash
release=https://github.com/matthiaskoenig/voxstrata/releases/download
runs=()
for name in bile-500um bile-set1000-500um; do
  curl -fLO "$release/example-voxel-$name-308f3c9/voxel-$name-308f3c9.result.zarr.tar"
  mkdir -p "/tmp/$name" && tar -xf "voxel-$name-308f3c9.result.zarr.tar" -C "/tmp/$name"
  runs+=("$name=/tmp/$name/result.zarr")
done
scripts/viewer/bundle.sh target/viewer voxel /tmp/bile-500um/result.zarr "${runs[@]}"
node viewer/scripts/serve.ts target/viewer 8000
# open http://localhost:8000/voxel/
```

For work on the viewer itself, its dev server (`npx vite` in `viewer/`) serves the app's page,
`viewer/index.html`, which takes the same parameters and asks for a store without `?result=`. A
copy of the site built without the bundle (`zensical serve`) has the page but not the viewer: it
says so.
