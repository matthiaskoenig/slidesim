# On a Slurm cluster

`scripts/slurm` runs [voxel studies](usage.md#the-voxel-engine) on the GPUs of a Slurm cluster:
a setup on the login node, a build job, and one job per run or a job array of runs, each on one
GPU. The results are fetched to a workstation and opened there. The scripts support x86_64 Linux
only (the downloads of the setup are x86_64 builds).

| Script | Where | What |
| --- | --- | --- |
| `setup.sh` | login node, after every `git pull` | installs rustup and wasi-sdk, fetches the sources, submits the build |
| `build.sbatch` | a CPU node | builds the native dependencies and the release `voxstrata` |
| `run.sbatch` | a GPU node | one voxel run on one GPU |
| `array.sbatch` | GPU nodes | a job array of runs from a list, one GPU per task |
| `submit.sh` | login node | submits the three jobs with the site's partitions and limits |
| `fetch.sh` | workstation | copies a finished run from the cluster |

## The site settings

Everything that differs between clusters (partitions, GRES names, modules, paths) lives in one
file, `scripts/slurm/site.env`, which git ignores. Copy `scripts/slurm/site.env.example` there
and fill in its placeholders; its comments explain each setting. The important ones:

- `VOXSTRATA_PREFIX`: the directory of everything voxstrata puts on the cluster (rustup and cargo,
  wasi-sdk, the build targets, the caches, the logs, the runs). Put it on the large parallel file
  system (Lustre, GPFS), not in the home directory, which often has a quota of a few tens of GB:
  the toolchain and the build take 4 GB and a store of 2e8 voxels 13 GB, and every node of the
  jobs must see it. Such scratch file systems often have no backup and may be purged when full:
  keep the results you need on the workstation ([Fetching](#fetching-and-viewing-a-run)).
- `MODULES`: a compiler, the MPI built with it, CMake, GNU m4 (a compute node may lack the login
  node's), Python 3.9 or later and the CUDA toolkit.
  `module avail` lists them. The CUDA toolkit provides `libnvrtc`, which compiles the GPU kernels
  when a run starts; its major version must not be newer than the "CUDA Version" that
  `nvidia-smi` prints on a GPU node (the driver loads the kernels it compiles).
- `BUILD_PARTITION` and `DEPS_MARCH`: the build runs on a CPU node. The native dependencies are
  compiled for `DEPS_MARCH`, which must run on every node that runs voxstrata:
  `lscpu` in a short job on each kind of GPU node tells their CPUs.
- `GPU_<name>_PARTITION` and `GPU_<name>_GRES` for each kind of card, for example
  `GPU_a100_GRES=gpu:a100:1`, and `GPU`, the default card. `sinfo -o "%P %G"` lists the GRES of
  the partitions. `GPU` may also list several cards, `GPU=l40s,a100`, or be `GPU=any`, every card
  of the settings: the job then names all their partitions (`--partition=a,b`), asks for one GPU
  of any type (`--gres=gpu:1`) and runs on whichever frees first.
- `MAX_MEM_PER_CPU`: the `MaxMemPerCPU` of the GPU partitions (`scontrol show partition`), in MB.
  Slurm refuses a job whose `--mem` exceeds its CPUs times this, or gives it more CPUs;
  `submit.sh` refuses it first.

Any setting can be overridden for one call from the environment, for example
`GPU=h100 RUN_TIME=02:00:00 scripts/slurm/submit.sh run ...`.

## Setup and build

Clone the repository into the prefix, write the site settings, then run the setup on the login
node:

```bash
PREFIX=/path/to/prefix   # VOXSTRATA_PREFIX of the settings
git clone https://github.com/matthiaskoenig/voxstrata.git "$PREFIX/src"
cd "$PREFIX/src"
cp scripts/slurm/site.env.example scripts/slurm/site.env   # then fill it in
scripts/slurm/setup.sh
```

`setup.sh` only downloads: rustup (into `rustup` and `cargo` of the prefix, without touching the
shell's profile) with the toolchain of `rust-toolchain.toml`, wasi-sdk (whose libclang
bindgen uses, see [Installation](installation.md#requirements)), the pinned sources of the native
dependencies (`scripts/deps/fetch.sh`) and the crates (`cargo fetch`). It skips what is there:
wasi-sdk is replaced only when `deps/versions.env` names another. Then it submits the build job,
`build.sbatch`, one at a time (`--dependency=singleton`), which needs no network: compute nodes may
have none. It checks for the tools of the build, then runs:

1. `scripts/deps/build-native.sh opt` with `DEPS_MARCH`: PETSc, PT-Scotch, Mmg and libCEED into
   `deps/install/native-opt`, with the compilers and MPI of the modules.
2. `cargo build --release --offline -p voxstrata` into `target/release/voxstrata` of the prefix.
3. A check that the binary resolves all its libraries, and the removal of the dependencies' build
   trees (`deps/build`).

The binary needs no CUDA toolkit to build: it loads `libcuda` (the driver's) and `libnvrtc` (the
module's) when a run starts, so one build serves every kind of GPU and the CPU. A build on 32
CPUs took 23 min on Lustre: 22 min the dependencies, most of it PETSc, and 71 s the CLI.

After a `git pull`, run `scripts/slurm/setup.sh` again: it fetches what the pull changed and
submits the build, which rebuilds the CLI (14 s for a change to one crate). The dependencies are
built again only where their versions, the scripts and patches of their build, `DEPS_MARCH` or the
compiler, MPI and CMake the modules resolve to changed (a stamp in `deps/install/native-opt`). A
binary built on one generation of the cluster's operating system may need a rebuild on the next:
after such a migration, remove `deps/install/native-opt` and run the setup again.

## One run

```bash
scripts/slurm/submit.sh run STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]
```

```bash
# Set 10 with beads at 1000 um on the default card: a smoke test of a few seconds.
scripts/slurm/submit.sh run testdata/studies/voxels/vessels_10_ged_beads.study.json \
  smoke/beads-1000um single 1000
# A study of one's own at 100 um, single precision, on an H100.
GPU=h100 scripts/slurm/submit.sh run studies/trees_cells_100.study.json cells-100um single
# The same on whichever card frees first.
GPU=any scripts/slurm/submit.sh run studies/trees_cells_100.study.json cells-100um single
```

`submit.sh` prints the job ID; `squeue --me` shows the job, and its log is
`$LOG_DIR/voxstrata-run-<job ID>.out`. `STUDY` is a study of a voxels scene; `OUT` the output
directory, a relative one under `RUNS_DIR`. `PRECISION` (`single` or `double`), `VOXEL_UM` and
`VESSELS` change the study's `voxel.precision`, the scene's `voxel_um` and the scene's vessel set
(its `mesh.path`, a relative one under the site's `VESSELS_DIR`, by default
`$VOXSTRATA_PREFIX/vessels`) without editing them, so a study of set 10 runs on set 1000 alike; `-`
keeps the study's. `submit.sh` checks them before it submits: the study exists, the precision is
`single`, `double` or `-`, the voxel size a number, the vessel set a directory. `run.sbatch` can
also be submitted with `sbatch` and options of one's own, its arguments then also as the
environment variables `VOXSTRATA_STUDY`, `VOXSTRATA_OUT`, `VOXSTRATA_PRECISION`, `VOXSTRATA_VOXEL_UM`
and `VOXSTRATA_VESSELS`.

The job runs `voxstrata run --device cuda --threads $SLURM_CPUS_PER_TASK`. The output directory
holds:

- `result.zarr` and `summary.json`: the store and the summary of the run
  ([Outputs](usage.md#outputs));
- `input/`: the study and the scene that ran, their paths made absolute;
- `nvidia-smi.txt`: the card and its driver at the start;
- `gpu.csv`: the card's memory used and its load every second;
- `run.log`: the job's log, copied at its end: the CPUs granted, the run's progress, its lines on
  the device's peak, `/usr/bin/time -v` where the node has it (the host's peak, `Maximum resident
  set size`, in KiB), and a digest of the phases from `summary.json`.

A run into the directory of an earlier one first removes that run's `summary.json`, logs and
`input/`, so that nothing of it is taken for this run's. Its `result.zarr` stays until voxstrata
replaces it, once the study has passed its checks: a run which fails before leaves the earlier
store without a summary beside it. A directory which holds files but none of a run (no
`result.zarr`, `summary.json`, `run.log` or `input/`) is refused, so a mistyped `OUT` never loses
anything of one's own.

The run writes its store straight to the output directory. Writing it to the node's local disk
first and copying it after was measured slower in all (set 10 at 100 um with cells on an L40S:
157 s for the run, its output phase 14.5 s against 16.9 s, and 20 s for the copy of the 13 GB
store to Lustre, against 161 s written straight), and a job killed at its time limit would lose
the store.

### What to request

| Option | Value |
| --- | --- |
| `--gres` | one GPU, `gpu:<card>:1`: a run uses device 0 only |
| `--cpus-per-task` | 16: the host threads assemble the problem and write the store; more barely help |
| `--mem` | twice the run's host peak: 24G for set 10 at 100 um with cells (peak 12.2 GiB) |
| `--time` | a few times the run's time, and no more: set 10 at 100 um with cells takes under 3 min, `RUN_TIME=00:20:00` |

`submit.sh` takes them from `RUN_CPUS`, `RUN_MEM`, `RUN_TIME` and the card's GRES, and always
passes `--time`: a cluster's default limit is often hours, and a short limit lets Slurm start the
job in a gap between others (backfill). Where CPU jobs share the GPU nodes, the nodes' memory
often runs out before their GPUs do: a job asking for less memory starts sooner (`squeue --me
--start` tells when Slurm expects it to start). `--mem` must stay within `--cpus-per-task` times
the partition's `MaxMemPerCPU` (`MAX_MEM_PER_CPU`). On some Slurm installations `--cpus-per-task`
is not enforced, and a job may get more or fewer CPUs than it asked for: `run.log` prints both.

The memory a run needs grows with its voxels ([The voxel engine](usage.md#the-voxel-engine)): on
the GPU in single precision at most 64 bytes per voxel for the transport (measured 59.9 to 62.1)
and some 84 with the cells of the gadoxetate model (20.3 more measured), plus the CUDA context (0.4 GB); on the host at least 47 bytes per voxel
(a lower bound), measured 66 with cells. For the box of vessel set 10 (100 x 100 x 20 mm), in GB
of 1e9 bytes:

| Voxel | Voxels | GPU, transport | GPU, with cells | Host, at least | Host with cells, as measured |
| --- | --- | --- | --- | --- | --- |
| 1000 um | 2.0e5 | 13 MB | 17 MB | 9.4 MB | 13 MB (0.2 GB measured: the process itself) |
| 400 um | 3.1e6 | 0.20 GB | 0.26 GB | 0.15 GB | 0.21 GB |
| 200 um | 2.5e7 | 1.6 GB | 2.1 GB | 1.2 GB | 1.6 GB |
| 100 um | 2.0e8 | 12.8 GB | 16.8 GB | 9.4 GB | 13.1 GB (measured) |
| 50 um | 1.6e9 | 102 GB | 134 GB | 75 GB | 105 GB |

A 48 GB card (L40S) thus holds about 5e8 voxels with cells and a tenth of it free, an 80 GB card
(A100, H100) about 8.5e8; a grid larger than the card is refused before the solve, naming the
bytes needed and free.
Double precision needs some 100 bytes per voxel for the transport.

### Measured

Set 10 in the trees mode at 100 um (1000 x 1000 x 200 voxels) with the gadoxetate cell model in
every tissue voxel, single precision, 300 s in 1200 steps, 16 host threads, the store written to
Lustre (measured on 2026-12-07; the reference ran an earlier main, without the observation, on 32
threads to a local disk):

| Card | Total | Setup | Perfusion | Transport | Cells | Observation | Output | Other | Device peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S 48 GB | 161.2 s | 3.3 s | 5.6 s | 64.8 s | 5.3 s | 3.6 s | 16.9 s | 61.8 s | 19.9 GB |
| A100 80 GB PCIe | 162.9 s | 2.6 s | 5.3 s | 67.2 s | 4.4 s | 2.9 s | 17.8 s | 62.6 s | 19.9 GB |
| RTX 4090 (reference) | 132.1 s | 1.7 s | 4.4 s | 59.9 s | 4.6 s | | 4.1 s | 57.3 s | 19.9 GB |

"Other" is the total less the listed phases: about a minute on every card, the reference
included, which no phase of `summary.json` accounts for; where it goes is under investigation.
The device peak is the run's `the steps' peak on the device`, 19911663168 bytes (19.9 GB, 18.5
GiB, 99.6 bytes per voxel); `nvidia-smi` saw at most 19615 MiB (20.6 GB, the CUDA context
included) on both cards. The balance residual was 2.9e-16 on both. The A100 is no faster than the
L40S: the sweep's 19867 wavefronts in a row are likely bound by the latency of each, not by the
card's bandwidth. The output phase writes a store three times the reference's (13 GB with the
observation's images, against 4.4 GB) to Lustre.

## A job array

```bash
scripts/slurm/submit.sh array scripts/slurm/smoke.list
```

A list holds one run per line, `STUDY OUT [PRECISION [VOXEL_UM [VESSELS]]]`, split at blanks (so no
blanks in the paths), its relative studies relative to the list's directory; `#` starts a
comment, and carriage returns (a list written on Windows) are dropped. `submit.sh` checks every
line before it submits, sizes the array to the list
and runs at most `ARRAY_PARALLEL` tasks at once, each on one GPU with the options of a run. Task
`i` runs the line `i` (from 0); its log is `$LOG_DIR/voxstrata-array-<job ID>_<i>.out`.
`scripts/slurm/smoke.list` runs set 10 with beads at 1000 um in single and in double precision.
A sweep over resolutions is a list of the same study with different `VOXEL_UM`:

```text
studies/trees_cells.study.json cells-400um single 400
studies/trees_cells.study.json cells-200um single 200
studies/trees_cells.study.json cells-100um single 100
```

A sweep over vessel sets is a list of the same study with different `VESSELS`, each a directory
of `VESSELS_DIR` holding a set's `graphs/`. `scripts/slurm/bile.list` runs the hepatobiliary study
on sets 10, 100, 1000 and 10000 at 100 um ([The hepatobiliary runs](#the-hepatobiliary-runs)):

```text
bile_100um.study.json bile/10-100um single 100
bile_100um.study.json bile/100-100um single 100 Rectangle_quad_100
bile_100um.study.json bile/1000-100um single 100 Rectangle_quad_1000
bile_100um.study.json bile/10000-100um single 100 Rectangle_quad_10000
```

## The hepatobiliary runs

The shipped bile study ([Gadoxetate](methods/voxel/gadoxetate.md)) on vessel sets 10, 100, 1000
and 10000 at 100 um, one A100 80 GB each. The run's early check, before the perfusion, counts the
transport of the two fields with the cells and the observation as the largest need: 37.3 GB for
set 10, 37.5 GB for set 100 and 44.0 GB for set 1000 (186.6, 187.4 and 220.1 bytes per voxel; set
1000's well links take the rest), measured from its refusals on an RTX 4090 with 24.8 GB free. The
runs' peaks stayed below (36.96, 37.10 and 43.63 GB), so each set also fits an L40S of 48 GB, but
none an RTX 4090. Set 10000 (6.7e9 well links of the blood, 2.2e9 of the bile) fits both cards:
each phase reads its well links from their compact table where the run, or the solve, with it
leaves a tenth of the card free, else walks the bins of the wells' balls, with the same bits ([The
voxel engine](usage.md#the-voxel-engine)). On an A100 80 GB every phase read the table and the
steps held 69.4 GB (346.9 bytes per voxel); on an L40S of 48 GB the blood's solve and both sweeps
walked the bins, the bile's solve read its table, and the steps held 31.1 GB (155.5 bytes per
voxel), the transport 2.6 times as long (below). Sets 100, 1000 and 10000 come from the vessel
trees' repository, their `graphs/` copied under `VESSELS_DIR`:

```bash
# On the workstation, from the directory of the trees' sets, for sets 100, 1000 and 10000:
rsync -a --mkpath Rectangle_quad_1000/graphs 'cluster:/path/to/prefix/vessels/Rectangle_quad_1000/'
# On the login node:
GPU=a100 RUN_MEM=64G RUN_TIME=04:00:00 scripts/slurm/submit.sh array scripts/slurm/bile.list
# Or on L40S cards, where set 10000 walks the bins in about seven hours:
GPU=l40s RUN_MEM=64G RUN_TIME=09:00:00 scripts/slurm/submit.sh array scripts/slurm/bile.list
```

`scripts/slurm/bile_100um.study.json` is the shipped study but for its images: at 100 um every
image from level 1 at each of the 181 output times would write some 65 GB
([Store](methods/voxel/store.md#the-pyramids)), so it writes the fields, the hepatocytes' agent
and the MRI from level 2 every 10 s, from level 1 every 60 s and every image from level 0 at 0
and 1800 s.

Measured on 2026-12-08 (array 1699232, 16 CPUs per task; the host peak is `Maximum resident set
size` of `run.log`, in GB of 1e9 bytes):

| Set | Job | Run's total | Device peak | `nvidia-smi` at most | Host peak | Store |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 34 min | 2033 s | 36.96 GB | 36043 MiB | 18.3 GB | 19.73 GB |
| 100 | 38 min | 2267 s | 37.10 GB | 36099 MiB | 18.9 GB | 20.00 GB |
| 1000 | 45 min | 2699 s | 43.63 GB | 42331 MiB | 19.5 GB | 20.04 GB |

The transport takes three quarters of each run (1518 to 2077 s for 7200 steps of two fields), the
output most of the rest (405 to 528 s); the phases and the results are in [The hepatobiliary
runs](methods/voxel/gadoxetate.md#the-hepatobiliary-runs).

Set 10000 ran on 2026-12-10 with the shipped study's own images (level 1 every 10 s, level 0 at 0,
600, 1200 and 1800 s), once on an A100 80 GB (job 1700621, commit 59358bed, tag
`measured/set10000-a100`), on a node whose CPUs other jobs oversubscribed (set 1000's transport took
3732 s on such a node that day, against 2077 s on 2026-12-08), and once on an L40S of 48 GB (job
1700774, commit 2ff17baf, tag `measured/set10000-l40s`, `GPU=l40s RUN_MEM=120G`), on a node no other
job used. Its setup took 221 and 217 s against set 1000's 30 s, so set 10000's trees take it, not
the node's load:

| Set | Card | Way to the well links | Job | Run's total | Device peak | `nvidia-smi` at most | Host peak | Store |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10000 | A100 80 GB | the table | 2 h 53 min | 10358 s | 69.38 GB | 67001 MiB | 21.3 GB | 74.15 GB |
| 10000 | L40S 48 GB | the bins, the bile's solve the table | 7 h 7 min | 25614 s | 31.09 GB | 33493 MiB | 21.0 GB | 74.15 GB |

On the A100 the transport took 9823 s for the two fields' 7200 steps (3444 s the blood's, 6337 s the
bile's) and the output 203 s; the run waited 184 s for the store's writer. On the L40S the transport
took 25106 s (5516 s the blood's, 19552 s the bile's) and the output 131 s; the run waited 116 s for
the store's writer. The two runs' stores hold the same chunks to the bit (`rsync --checksum`), their
run records and `summary.json` differing in the provenance, the times and the ways alone (the
balance residuals 7.07e-15 both).

## Fetching and viewing a run

On the workstation, with an ssh alias `cluster` for the login node and the run directory's path
on the cluster (single-quoted, so that the workstation's shell expands nothing in it):

```bash
scripts/slurm/fetch.sh 'cluster:/path/to/prefix/runs/cells-100um' ~/runs
scripts/slurm/fetch.sh 'cluster:/path/to/prefix/runs/cells-100um' ~/runs --no-store   # logs only
scripts/slurm/fetch.sh 'cluster:/path/to/prefix/runs/cells-100um' ~/runs --delete     # a mirror
```

`fetch.sh` runs `rsync`, which resumes an interrupted copy. A fetch again updates the local copy
but keeps files the cluster no longer has, such as chunks of an earlier run into the same
directory; `--delete` removes them. The parallel file system of a cluster is usually scratch,
without backup: keep what you need here. The store is OME-Zarr 0.5 on Zarr v3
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
machine. The `t` axis is the index of the output time, not seconds. The cells' species are
fields of their own, `fields/cells.<species>/` (`cells.ged` of the gadoxetate model), and the
properties are under `properties/` (`pressure`, `lumen_fraction`, `tissue_fraction`, the
velocities `velocity_x`, `velocity_y`, `velocity_z`, and with the bile `pressure_bile` and the
bile's velocities).

**napari** with the plugin `napari-ome-zarr`, from a throwaway environment of uv:

```bash
QT_QPA_PLATFORM=xcb uvx --python 3.12 --from 'napari[all]' --with napari-ome-zarr \
  napari --plugin napari-ome-zarr \
  ~/runs/cells-100um/result.zarr/fields/ged ~/runs/cells-100um/result.zarr/properties/pressure
```

`QT_QPA_PLATFORM=xcb` draws through X, without which napari on a Wayland desktop can fail to get
an OpenGL context. The first slider is the time index, then z and y; set the contrast limits of
`ged` to the inflow's range (0 to 0.5 mM in the shipped studies).
