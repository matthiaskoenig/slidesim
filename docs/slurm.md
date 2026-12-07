# On a Slurm cluster

`scripts/slurm` runs [voxel studies](usage.md#the-voxel-engine) on the GPUs of a Slurm cluster:
a one-time setup on the login node, a build job, and one job per run or a job array of runs, each
on one GPU. The results are fetched to a workstation and opened there.

| Script | Where | What |
| --- | --- | --- |
| `setup.sh` | login node, once | installs rustup and wasi-sdk, fetches the sources, submits the build |
| `build.sbatch` | a CPU node | builds the native dependencies and the release `slidesim` |
| `run.sbatch` | a GPU node | one voxel run on one GPU |
| `array.sbatch` | GPU nodes | a job array of runs from a list, one GPU per task |
| `submit.sh` | login node | submits the three jobs with the site's partitions and limits |
| `fetch.sh` | workstation | copies a finished run from the cluster |

## The site settings

Everything that differs between clusters (partitions, GRES names, modules, paths) lives in one
file, `scripts/slurm/site.env`, which git ignores. Copy `scripts/slurm/site.env.example` there
and fill in its placeholders; its comments explain each setting. The important ones:

- `SLIDESIM_PREFIX`: the directory of everything slidesim puts on the cluster (rustup and cargo,
  wasi-sdk, the build targets, the caches, the logs, the runs). Put it on the large parallel file
  system (Lustre, GPFS), not in the home directory: the toolchain, the build and the stores take
  tens of GB, and every node of the jobs must see it.
- `MODULES`: a compiler, the MPI built with it, CMake, Python 3.9 or later and the CUDA toolkit.
  `module avail` lists them. The CUDA toolkit provides `libnvrtc`, which compiles the GPU kernels
  when a run starts; its major version must not be newer than the "CUDA Version" that
  `nvidia-smi` prints on a GPU node (the driver loads the kernels it compiles).
- `BUILD_PARTITION` and `DEPS_MARCH`: the build runs on a CPU node. The native dependencies are
  compiled for `DEPS_MARCH`, which must run on every node that runs slidesim:
  `lscpu` in a short job on each kind of GPU node tells their CPUs.
- `GPU_<name>_PARTITION` and `GPU_<name>_GRES` for each kind of card, for example
  `GPU_a100_GRES=gpu:a100:1`, and `GPU`, the default card. `sinfo -o "%P %G"` lists the GRES of
  the partitions.

Any setting can be overridden for one call from the environment, for example
`GPU=h100 RUN_TIME=02:00:00 scripts/slurm/submit.sh run ...`.

## Setup and build

Clone the repository into the prefix, write the site settings, then run the setup on the login
node:

```bash
git clone https://github.com/matthiaskoenig/slidesim.git "$PREFIX/src"
cd "$PREFIX/src"
cp scripts/slurm/site.env.example scripts/slurm/site.env   # then fill it in
scripts/slurm/setup.sh
```

`setup.sh` only downloads: rustup (into `$PREFIX/rustup` and `$PREFIX/cargo`, without touching
the shell's profile) with the toolchain of `rust-toolchain.toml`, wasi-sdk (whose libclang
bindgen uses, see [Installation](installation.md#requirements)), the pinned sources of the native
dependencies (`scripts/deps/fetch.sh`) and the crates (`cargo fetch`). Then it submits the build
job, `build.sbatch`, which needs no network:

1. `scripts/deps/build-native.sh opt` with `MARCH=$DEPS_MARCH`: PETSc, PT-Scotch, Mmg and libCEED
   into `deps/install/native-opt`, with the compilers and MPI of the modules.
2. `cargo build --release -p slidesim` into `$PREFIX/target/release/slidesim`.
3. A check that the binary resolves all its libraries, and the removal of the dependencies' build
   trees (`deps/build`).

The binary needs no CUDA toolkit to build: it loads `libcuda` (the driver's) and `libnvrtc` (the
module's) when a run starts, so one build serves every kind of GPU and the CPU. A build on 32
CPUs took 23 min on Lustre: 22 min the dependencies, most of it PETSc, and 71 s the CLI. After a `git pull`, `scripts/slurm/submit.sh build`
rebuilds the CLI (14 s for a change to one crate); the dependencies are built again only where their versions,
their build scripts, `DEPS_MARCH` or `MODULES` changed (a stamp in `deps/install/native-opt`).

## One run

```bash
scripts/slurm/submit.sh run STUDY OUT [PRECISION [VOXEL_UM]]
```

```bash
# Set 10 with beads at 1000 um on the default card: a smoke test of a few seconds.
scripts/slurm/submit.sh run testdata/studies/voxels/vessels_10_ged_beads.study.json \
  smoke/beads-1000um single 1000
# A study of one's own at 100 um, single precision, on an H100.
GPU=h100 scripts/slurm/submit.sh run studies/trees_cells_100.study.json cells-100um single
```

`submit.sh` prints the job ID; `squeue --me` shows the job, and its log is
`$LOG_DIR/slidesim-run-<job ID>.out`. `STUDY` is a study of a voxels scene; `OUT` the output
directory, a relative one under `RUNS_DIR`. `PRECISION` (`single` or `double`) and `VOXEL_UM`
change the study's `voxel.precision` and the scene's `voxel_um` without editing them; `-` keeps
the study's. `run.sbatch` can also be submitted with `sbatch` and options of one's own, its
arguments then also as the environment variables `STUDY`, `OUT`, `PRECISION` and `VOXEL_UM`.

The job runs `slidesim run --device cuda --threads $SLURM_CPUS_PER_TASK`. The output directory
holds:

- `result.zarr` and `summary.json`: the store and the summary of the run
  ([Outputs](usage.md#outputs));
- `input/`: the study and the scene that ran, their paths made absolute;
- `nvidia-smi.txt`: the card and its driver at the start;
- `gpu.csv`: the card's memory used and its load every second;
- `run.log`: the job's log, copied at its end: the run's progress, its lines on the device's
  peak, `/usr/bin/time -v` (the host's peak, `Maximum resident set size`), and a digest of the
  phases from `summary.json`.

### What to request

| Option | Value |
| --- | --- |
| `--gres` | one GPU, `gpu:<card>:1`: a run uses device 0 only |
| `--cpus-per-task` | 16: the host threads assemble the problem and write the store; more barely help |
| `--mem` | the host memory below, with room: 24G holds set 10 at 100 um with cells (12.8 GB measured) |
| `--time` | a few times the run's time: set 10 at 100 um with cells takes under 3 min |

`submit.sh` takes them from `RUN_CPUS`, `RUN_MEM`, `RUN_TIME` and the card's GRES. Where CPU jobs
share the GPU nodes, the nodes' memory often runs out before their GPUs do: a job asking for less
memory and time starts sooner (`squeue --me --start` tells when Slurm expects it to start). The memory a
run needs grows with its voxels ([The voxel engine](usage.md#the-voxel-engine)): on the GPU in
single precision about 81 bytes per voxel for the transport and 101 with the cells of the
gadoxetate model, plus the CUDA context (0.4 GB); on the host about 47 bytes per voxel. For the
box of vessel set 10 (100 x 100 x 20 mm):

| Voxel | Voxels | GPU, transport | GPU, with cells | Host |
| --- | --- | --- | --- | --- |
| 1000 um | 2.0e5 | 16 MB | 20 MB | 10 MB |
| 400 um | 3.1e6 | 0.25 GB | 0.32 GB | 0.15 GB |
| 200 um | 2.5e7 | 2.0 GB | 2.5 GB | 1.2 GB |
| 100 um | 2.0e8 | 16.1 GB | 20.1 GB (measured 19.9 GB) | 9.4 GB (measured 12.8 GB) |
| 50 um | 1.6e9 | 129 GB | 161 GB | 75 GB |

A 48 GB card (L40S) thus holds about 4.5e8 voxels with cells, an 80 GB card (A100, H100) about
7.5e8; a grid larger than the card is refused before the solve, naming the bytes needed and free.
Double precision needs about twice the device memory.

### Measured

Set 10 in the trees mode at 100 um (1000 x 1000 x 200 voxels) with the gadoxetate cell model in
every tissue voxel, single precision, 300 s in 1200 steps, 16 host threads, the store written to
Lustre (measured on 2026-12-07; the reference ran an earlier main, without the observation, on 32
threads to a local disk):

| Card | Total | Setup | Perfusion | Transport | Cells | Observation | Output | Device peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S 48 GB | 161.2 s | 3.3 s | 5.6 s | 64.8 s | 5.3 s | 3.6 s | 16.9 s | 19.9 GB |
| A100 80 GB PCIe | 162.9 s | 2.6 s | 5.3 s | 67.2 s | 4.4 s | 2.9 s | 17.8 s | 19.9 GB |
| RTX 4090 (reference) | 132.1 s | 1.7 s | 4.4 s | 59.9 s | 4.6 s | | 4.1 s | 19.9 GB |

The device peak is the run's `the steps' peak on the device` (99.6 bytes per voxel); `nvidia-smi`
saw at most 19.6 GiB used on both cards. The balance residual was 2.9e-16 on both. The A100 is no
faster than the L40S: the sweep's 19867 wavefronts in a row are likely bound by the latency of
each, not by the card's bandwidth. The output phase writes a store three times the reference's
(13 GB with the observation's images, against 4.4 GB) to Lustre.

## A job array

```bash
scripts/slurm/submit.sh array scripts/slurm/smoke.list
```

A list holds one run per line, `STUDY OUT [PRECISION [VOXEL_UM]]`, its relative studies
relative to the list's directory; `#` starts a comment. `submit.sh` sizes the array to the list
and runs at most `ARRAY_PARALLEL` tasks at once, each on one GPU with the options of a run. Task
`i` runs the line `i` (from 0); its log is `$LOG_DIR/slidesim-array-<job ID>_<i>.out`.
`scripts/slurm/smoke.list` runs set 10 with beads at 1000 um in single and in double precision.
A sweep over resolutions is a list of the same study with different `VOXEL_UM`:

```text
studies/trees_cells.study.json cells-400um single 400
studies/trees_cells.study.json cells-200um single 200
studies/trees_cells.study.json cells-100um single 100
```

## Fetching and viewing a run

On the workstation, with an ssh alias `cluster` for the login node:

```bash
scripts/slurm/fetch.sh cluster:$PREFIX/runs/cells-100um ~/runs
scripts/slurm/fetch.sh cluster:$PREFIX/runs/cells-100um ~/runs --no-store   # the logs only
```

`fetch.sh` runs `rsync`, which resumes an interrupted copy. The store is OME-Zarr 0.5 on Zarr v3
([result.zarr](usage.md#resultzarr)); set 10 at 100 um with cells writes 13 GB.

**Neuroglancer** reads the store over HTTP, from a server that answers CORS and range requests,
suffix ranges too (the shard index at the end of each shard); `scripts/serve_zarr.py` is one, on
127.0.0.1 only:

```bash
python3 scripts/serve_zarr.py ~/runs 8765
```

Then open `https://neuroglancer-demo.appspot.com` in Chrome and add the layer
`zarr3://http://127.0.0.1:8765/cells-100um/result.zarr/fields/ged/` (the source box of a new
layer). Chrome may ask to let the page reach the local network: allow it, the data stays on the
machine. The `t` axis is the index of the output time, not seconds.

**napari** with the plugin `napari-ome-zarr`, from a throwaway environment of uv:

```bash
QT_QPA_PLATFORM=xcb uvx --python 3.12 --from 'napari[all]' --with napari-ome-zarr \
  napari --plugin napari-ome-zarr \
  ~/runs/cells-100um/result.zarr/fields/ged ~/runs/cells-100um/result.zarr/properties/pressure
```

`QT_QPA_PLATFORM=xcb` draws through X, without which napari on a Wayland desktop can fail to get
an OpenGL context. The first slider is the time index, then z and y; set the contrast limits of
`ged` to the inflow's range (0 to 0.5 mM in the shipped studies).
