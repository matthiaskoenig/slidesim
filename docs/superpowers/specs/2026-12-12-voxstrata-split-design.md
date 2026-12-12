# slidesim becomes Voxstrata, in two repositories: design

Date: 2026-12-12. The user decided (2026-12-12) to rename the project to **Voxstrata** (voxels plus
strata, the abstraction layers: the simulator is for organs in general and for layers of
abstraction, so the name is not liver specific) and to split it into two repositories, the
simulator and the viewer, with a versioned contract between them (option 1 below). Items marked
**(call)** are Claude's calls, made for the user and open to correction. This document is the
design only: no code is written, no repository is created and nothing is pushed by it.

The map of the seams this design rests on is `/datam2/workspaces/slidesim-liver-scale/split-seams.md`
(taken at main aa99423a); the counts below come from it unless said otherwise.

## Intent

The simulator and the viewer have grown into two products in one repository. They share no source
(the viewer imports nothing from outside `viewer/`), but they are coupled through paths: the
viewer's tests run the native binary, its live runs bundle `target/wasm/slidesim.wasm`, its pages
live in `docs/viewer/`, and the store formats the viewer reads are checked only end to end, by
stores the binary writes during the viewer's tests. The coupling makes every viewer change pay for
a Rust toolchain, the native dependencies and wasi-sdk, and makes every simulator change carry a
Node toolchain and a browser. The split replaces the path coupling with one explicit, versioned
contract published by the simulator and pinned by the viewer, and the rename gives the project a
name that fits what it has become.

## Goals

1. **The name.** The simulator is `voxstrata`: its CLI `voxstrata`, its crates `voxstrata-*`, its
   repository `matthiaskoenig/voxstrata` (this repository, renamed, history and paths kept). The
   viewer is `voxstrata-viewer`: npm `@voxstrata/viewer`, the element `<voxstrata-viewer>`, its
   repository `matthiaskoenig/voxstrata-viewer` with its history extracted from this one.
2. **One contract, published by every simulator release:**
   - the store schemas as TypeScript types, generated from `crates/contracts`;
   - small golden stores of every format the viewer reads, written by the native binary;
   - the wasm simulator and its JS glue as an npm package, for the live runs in the browser.
3. **The viewer pins a simulator version.** Its tests check its hand-written readers against the
   golden stores, so drift fails the viewer's CI. Its end-to-end tests no longer need the native
   binary.
4. **The docs follow the code.** Methods and usage stay with the simulator. The viewer's docs and
   the showcase (the demo pages that embed the viewer, with their stores) go with the viewer; the
   showcase takes its runs from simulator releases.
5. **No backwards compatibility** (the standing rule): the store keys, the format versions, the env
   vars, the element and the packages are renamed at once, every consumer moves in the same change,
   and nothing reads or accepts the old names.
6. **Nothing breaks unseen.** Every test, gate and page that passes before passes after, on both
   sides, proven by the verification below; every open branch survives the move.

## Non-goals

- Changing the simulator's physics, the viewer's interface or any store's content beyond the keys
  and the version strings.
- Prefixing the workspace's internal crates (`voxel`, `pde`, `mesh`, ...) with `voxstrata-` **(call,
  see the inventory; open question 1)**.
- Publishing the crates to crates.io.
- Renaming machine-local working directories (`/datam2/worktrees/slidesim-*`,
  `hu-gpu:~/slidesim-work`, `/lustre/biologie/<user>/...`) **(call: they are not part of the product
  and running jobs and worktrees depend on them; new ones take the new name)**.
- Rewriting history: the design documents and plans in `docs/superpowers/` and the recorded paths
  in measured results keep the old name, as records of what was.

## Anti-goals

- No alias, shim or fallback: no reader of `slidesim` keys, no `SLIDESIM_*` read as a fallback, no
  `<slidesim-viewer>` registered beside the new element, no `@slidesim/*` package.
- No third repository for the contract, and no submodule or subtree linking the two repositories.
- No viewer test that needs the simulator's toolchain, and no simulator test that needs a browser.
- No cross-repository merge gate: the simulator never waits on the viewer's main to merge.

## Approaches

**Option 1, two repositories with a published contract (picked by the user).** The simulator keeps
this repository and its history; the viewer moves to a new repository with its history extracted.
Each simulator release publishes the contract (types, golden stores, wasm); the viewer pins one.
Each side builds, tests and releases with its own toolchain only; drift shows up as a failing
viewer test at the pin bump, where it is cheap to read.

**Option 2, one repository, two projects (rejected).** Keep one repository with two top-level
projects and a path contract. It keeps cross-cutting changes atomic, but it is today's coupling
with better folder names: a contributor to either side still clones and caches both toolchains,
CI still decides by paths which half to run, the viewer's e2e still runs the binary, and nothing
forces the formats into an explicit, versioned artifact, so drift stays invisible until an e2e
happens to touch it. The entanglement the seams map measured (10 of the last 100 commits touch
both sides, all through docs) is low enough that atomicity is not worth that cost.

**Option 3, three repositories (simulator, contract, viewer) (rejected).** A contract repository
would hold schemas and fixtures apart from the code that writes them. But the schemas are generated
from the Rust types and the golden stores must be written by the binary of the same commit, so the
contract repository would be a mirror filled by the simulator's CI: a second place to release, a
second version line, and a window in which the mirror and the binary disagree. Publishing the
contract as an artifact of each simulator release gives the same separation without that window.

## The rename inventory

Counts are from the seams map (`git grep`, tracked files, main aa99423a): **348 files and 2906
hits** in all, of which `docs/superpowers` holds 50 files and 522 hits (counted here, not renamed).
By top directory: crates 92 files, docs 105, scripts 40, viewer 72, wasm 18, schemas 6, testdata 5,
spike 2, workflows 2, plus README and zensical.toml. The token is replaced as a word with its case
variants (`slidesim`, `Slidesim`, `SLIDESIM`); `slide`, `slides`, `whole-slide` and the like are
not touched.

| Category | Count | Decision |
|---|---|---|
| Crates named after the project | 3: `slidesim` (CLI), `slidesim-wasm`, `slidesim-host` (`wasm/host`) | `voxstrata`, `voxstrata-wasm`, `voxstrata-host`; directories `crates/voxstrata`, `crates/voxstrata-wasm` (`wasm/host` keeps its path). |
| Internal crates | 17, unprefixed; prefixing would touch about 2170 lines in 241 files (`use voxel::...`) | Unchanged **(call: not published, not user-facing, and prefixing them would conflict with every open branch for no visible gain; open question 1)**. |
| CLI and its usage | `slidesim run/mesh/...` in clap, docs, scripts (`target/release/slidesim` 50 hits, `./slidesim` 11) | `voxstrata run/mesh/...`; binary `target/release/voxstrata`. |
| Env vars | 97 files, 328 hits, about 75 names (THREADS 49, REQUIRE_CUDA 45, PREFIX 20, STUDY 16, VIEWER_PORT 12, ...) | `VOXSTRATA_*`, all at once, no fallback. The viewer's (`SLIDESIM_VIEWER_*`, `SLIDESIM_PERF_*`, `SLIDESIM_SITE`, `SLIDESIM_WASM`) move with it as `VOXSTRATA_VIEWER_*` etc.; `SLIDESIM_BIN` goes (the viewer no longer runs the binary). |
| Store keys (contract) | result/3 root attribute `slidesim` (with `provenance` under it), each image group's `slidesim`, the run record's field `slidesim` (`BuildInfo`, result/2 `run.json`), the registered slide pyramid's root `slidesim` | All `voxstrata`. Format versions bumped (next section). |
| Wasm ABI and glue | `slidesim.wasm` 105 hits, `slidesim.mjs` 40, exports `slidesim_alloc`, `slidesim_create`, `slidesim_kernel`, ... ; `wasm/js` package `slidesim` | `voxstrata.wasm`, `voxstrata.mjs`, `voxstrata.d.ts`, exports `voxstrata_*`; the package `@voxstrata/wasm`. |
| C symbols of the shims | e.g. `slidesim_mmg_memory_limit`, `slidesim_parallel` | `voxstrata_*`. |
| Viewer element and package | `slidesim-viewer` 50 files, 148 hits (`<slidesim-viewer>` 13); `@slidesim/viewer` 3 files, 4 hits | `<voxstrata-viewer>`, CSS ids and classes `voxstrata-*`, `@voxstrata/viewer`. (`<slidesim-voxel-viewer>` is already gone with viewer PR 2.) |
| GitHub and site URLs | `matthiaskoenig/slidesim` 8 files, 18 hits; `matthiaskoenig.github.io/slidesim` 5 files; zensical `site_name` | `matthiaskoenig/voxstrata`, `matthiaskoenig.github.io/voxstrata/`; viewer pages to `matthiaskoenig.github.io/voxstrata-viewer/`. |
| Release assets | `slidesim-lobule-<tag>.tar.gz`; `example-*` prereleases | The lobule bundle moves to the viewer's releases as `voxstrata-lobule-<tag>.tar.gz`; example stores are made again (format bump) and released under new `example-*` tags. Existing releases stay as they are. |
| Caches and temporary names | `~/.cache/slidesim/nvrtc`, `slidesim-viewer-info-*` temp dirs, log names | `voxstrata`. The old NVRTC cache is left to rot (it is a cache). |
| Generated files | `schemas/*.json` (6 files), `Cargo.lock`, `package-lock.json` files | Regenerated by their generators, never edited by hand. |
| Published prose | docs pages, README, `testdata` (5 files), `spike` (2 files), workflows (2 files) | Renamed. |
| Records | `docs/superpowers/**` (50 files, 522 hits); recorded paths in measured results (`/data/slidesim/...`, 306 hits, mostly `docs/results/2026-12-performance*/**/*.json`); old commit hashes and release tags | Unchanged **(call: they record what was run and where; rewriting them would falsify the record)**. |

**The rename is done by one idempotent script** **(call)**, kept in the repository until every
open branch has crossed it and deleted afterwards: it maps the tokens above, skips the records and
the generated files, regenerates the generated ones, and is what resolves the rebases of open
branches (below). A check (`git grep -iw slidesim` outside the record list returns nothing) runs in
`scripts/check.sh` and CI for as long as the script exists.

### The format versions

The store keys are part of versioned formats, so every format whose bytes carry a key changes its
version:

- `result/2` (FEM results; its `run.json` holds the `slidesim` build field) becomes **`result/4`**,
  with `result-4.schema.json` and `result-4-run.schema.json`;
- `result/3` (voxel results; the root and image attributes) becomes **`result/5`**, with
  `result-5.schema.json`.

**(call)** The two kinds of result share one version line today (`result/2` is FEM, `result/3` is
voxel, and the one viewer tells them apart by it), so a bump of `result/2` to `result/3` would
collide. Both move to the next free numbers, FEM to 4 and voxel to 5, keeping one monotonic line
in which a version names exactly one kind. Splitting the line into two named families
(`fem-result/1`, `voxel-result/1`) was considered and rejected: it renames formats rather than
versioning them, and it changes every reader's dispatch for no gain.

`scene/1`, `study/1`, `polygons/1`, `summary`, `voxel-summary/2` and the image description schema
carry the name only in descriptions (`slidesim run --threads`), not in keys or values: their
schemas are regenerated with the new text and their versions stay. Readers refuse `result/2` and
`result/3` as they refuse `result/1` today, with "written by slidesim: rerun it with voxstrata".

The registered slide pyramid's root attribute is written by slideviz, not by this repository (the
viewer reads it in `viewer/src/source/slide.ts`; no writer exists in the local slideviz checkout).
It moves to `voxstrata` with the rest, and slideviz moves in step (outward step O7).

## The contract packages

**Two npm packages per simulator release** **(call: they have different consumers, sizes and
lifetimes: the contract is a dev dependency of the viewer's tests, the wasm is a runtime asset of
its live runs and of other projects; one package would ship test fixtures to every page)**:

### `@voxstrata/contract`

- `schemas/*.schema.json`: the JSON schemas `crates/contracts` generates
  (`examples/write-schemas.rs`), as committed in `schemas/`.
- `types/*.d.ts`: TypeScript types generated from those schemas, one module per format plus an
  index, and `index.js` exporting the format strings as constants (`RESULT_FEM = 'result/4'`,
  `RESULT_VOXEL = 'result/5'`, `SCENE = 'scene/1'`, ...). **(call)** Generated from the JSON
  schemas with `json-schema-to-typescript` (pinned, its lock committed) rather than derived from
  the Rust types with a second derive (ts-rs, specta): the schemas are already the one generated
  artifact of the contract, checked by `crates/contracts/tests/contracts.rs`, and a second
  generator from the same types could disagree with them.
- `golden/<case>/`: small stores written by the native `voxstrata` of the release, each a run
  directory (`result.zarr`, `run.json`, `summary.json`). The cases **(call)** cover every format
  and every branch the viewer's readers take:

  | Case | Format | Covers |
  |---|---|---|
  | `fem-2d-lobule` | result/4 | the default lobule with the SPT model, 3 outputs (as `zarr-source.test.ts` runs today) |
  | `fem-3d-lobule` | result/4 | the tiny 3D lobule (`lobules3d/spt.study.json`, 3 outputs), one process |
  | `fem-vessels` | result/4 | a vessel-set mesh with flow, the smallest in `testdata/studies/vessels` |
  | `voxel-lobule` | result/5 | the voxelized lobule: walls and outer cut as the tags image, two levels |
  | `voxel-vessels` | result/5 | a vessel-set run: trees A, P, V, B, flow, MRI and CT images, run record |

  The registered slide pyramid is not a simulator output; the viewer keeps its synthetic fixture
  (`viewer/scripts/fixture-slide.ts`) for it.
- `manifest.json`: the simulator version and commit, the sbmlsim-core version, the format versions
  the package holds, and per case its study, its formats and the sha256 of every file.

Budget: at most 20 MB packed **(call)**, checked when packing. The golden studies live in
`testdata/golden/*.study.json`; they run on the CPU with a fixed thread count, so they are the
same on every runner.

### `@voxstrata/wasm`

The package `wasm/js` already is (today `slidesim`, private): `voxstrata.mjs`, `voxstrata.d.ts`,
`pool.mjs`, `kernel-worker.mjs`, the built `voxstrata.wasm`, sbmlsim-core's `compile.mjs`,
`kernel.mjs`, `compiler.wasm` and `mathlib.wasm`, the build record (today `artifacts.env`, as
`artifacts.json`), and **the inputs of the live runs** (`live/`: the slab scenes, their study and
`spt_liver_cell.xml`) **(call: they must match the wasm build that reads them, so they travel with
it; the viewer then imports them instead of keeping a TypeScript copy, which removes the
`live-study.test.ts` seam)**.

### Versioning

**The packages take the simulator's version** **(call)**, in lockstep: release `v0.2.0` publishes
`@voxstrata/contract@0.2.0` and `@voxstrata/wasm@0.2.0`. The format versions are data inside them
(`manifest.json` and the exported constants). Reasons: the golden stores and the wasm are outputs
of one binary at one commit, and "which simulator wrote this" must have one answer; formats can
stay the same while the writer changes (new optional attributes, new images), which a format-based
package version could not express; and one version line is one thing to bump.

The semver rule: a format version change is breaking, so it bumps the minor while the simulator is
0.x and the major from 1.0; additions within a format bump the patch or minor as usual. The
workspace gets one version (`[workspace.package] version`, inherited by every crate) and the
release workflow refuses a tag that differs from it **(call: today the crates say 0.1.0 while the
last release is v0.1.1)**. The first release after the rename is **v0.2.0**.

### Generation in CI

A `contract` job in the simulator's `ci.yml` (and the matching step in `scripts/check.sh`):

1. builds the release `voxstrata` (with the `check` job's native-deps cache);
2. checks `schemas/` is current (runs `write-schemas`, fails on a diff);
3. runs the golden studies into `target/contract/golden/`;
4. validates every golden store's JSON (root and group attributes, `run.json`, `summary.json`)
   against the schemas, in a Rust test of `crates/contracts` pointed at the directory
   (`VOXSTRATA_GOLDEN_DIR`);
5. generates the types and compiles a type test (`tsc --noEmit`) that imports every type and
   constant;
6. packs both packages (`npm pack` into `target/packages/`), checks the size budget, and smoke-tests
   the packed `@voxstrata/wasm` in Node (installs the tarball into a scratch project, compiles the
   cell model and steps a live input);
7. uploads the tarballs as the job's artifacts.

The package sources live in `crates/contracts/npm/` (package.json, the type generator's lock, the
type test) and `wasm/js/` **(call: the contract package next to its generator)**. Nothing generated
is committed besides `schemas/`, as today.

### How the viewer consumes them

- `@voxstrata/contract` as an exact devDependency (`"0.2.0"`, no range), integrity in the lockfile.
- `@voxstrata/wasm` as an exact dependency; the build copies its files into the bundle the live
  runs load.
- The readers stay hand-written **(call: they are tolerant where they must be, fast, and already
  tested; generated readers would add a validator to every page)**. The checks:
  - every golden case is opened by the readers it is for, in unit tests (the role
    `zarr-source.test.ts` and `zarr-info.test.ts` play today with the binary);
  - a type test asserts the readers' TypeScript types and the generated ones agree in both
    directions (vitest `expectTypeOf`);
  - the viewer states the formats it reads, and a test asserts they equal the formats of the
    pinned `manifest.json`, so a bump that changes a format fails until the viewer moves.
- The e2e global setup copies the golden stores instead of running `slidesim run`.
- Dependabot opens the bump PRs for `@voxstrata/*` **(call)**.
- Co-development (a viewer change that needs an unreleased simulator change) goes through a
  simulator prerelease (`v0.3.0-rc.1`), never through a path or git dependency **(call)**.

**A canary in the simulator (call).** A non-required job in the simulator's CI installs the PR's
packed tarballs into the viewer's main and runs its unit tests. It warns early of accidental drift
without making the simulator's merges depend on the viewer's state; the gate stays where the user
put it, in the viewer's CI at the pin bump.

## The history extraction for the viewer

With `git filter-repo` (run by `uvx git-filter-repo`; it is not installed) on a fresh clone of the
renamed main (after phase 2, below), in `/datam2/workspaces/voxstrata-viewer`, never on a working
checkout:

- **paths kept:** `viewer/` (renamed to the root: `--path viewer/ --path-rename viewer/:`, the
  package at the top as npm repositories have it **(call)**), `docs/viewer.md`, `docs/viewer/`,
  `docs/demo.md`, `docs/demo/`, `docs/results/2026-12-lobule-3d-viewer.md`,
  `docs/results/2026-12-viewer-3d-benchmark.md`, `scripts/viewer/`, and the viewer's design
  documents and plans in `docs/superpowers/` (`*viewer*`), which also stay in the simulator as
  records;
- **refs:** `main` and every viewer branch still open at the freeze, rebased onto the renamed main
  first, so they arrive with rewritten history;
- **messages:** `(#NN)` becomes `(matthiaskoenig/voxstrata#NN)` (`--replace-message`), so the
  squashed PRs' links still lead to their discussions;
- no blob is large (the largest is `package-lock.json`, 138 kB); no filtering by size is needed.

The viewer's files never lived anywhere else (no rename into `viewer/` in the history), so nothing
of their history is cut. At aa99423a, 28 of the 258 commits on main touch `viewer/`; they come
over holding only their viewer parts, with the commits that touch only the other kept paths.

After the extraction, ordinary commits (not rewritten history) lay out the new repository: the
site under `docs/`, its own `zensical.toml`, README, LICENSE (MIT, as both are today), the
workflows, `package.json` named `@voxstrata/viewer` with the pinned packages, and the switch of the
tests from the binary to the golden stores.

## CI

### voxstrata (simulator)

- `ci.yml`: the `check` matrix as today (renamed). The `wasm` job keeps the wasi build, the host
  tests and `wasm/js`'s Node tests, and loses the lobule demo's Playwright e2e (it moves to the
  viewer). The `viewer` job goes. New: the `contract` job and the non-required canary.
- `docs.yml`: builds and deploys the simulator's site only; the `bundle`, `release` and `example`
  jobs go (the lobule bundle and the showcase move to the viewer).
- `release.yml` (new, on tags `v*`) **(call: release apart from docs; today `docs.yml` mixes them)**:
  checks the tag against the workspace version, builds the packages as the `contract` job does,
  runs the cheap example studies (today's `example` job: the 2D and 3D lobule examples, the voxel
  examples) into `voxstrata-showcase-<version>.tar` with a manifest and sha256, attaches the two
  package tarballs and the showcase archive with their sha256 to the release, and publishes both
  packages to npm with provenance (trusted publishing, no token in secrets).
- `scripts/check.sh`: step 6 (the viewer's lint, type check, tests, e2e) goes; the contract steps
  come in. The full check stays the gate before a PR, run on hu-gpu.

### voxstrata-viewer

- `ci.yml`: `npm ci`, lint, type check, unit tests (readers against the golden stores, the format
  test, the type test), e2e on SwiftShader with the golden stores, the **live** e2e with
  `@voxstrata/wasm` (skipped in today's viewer job: it needed the wasm build) and the **site** e2e
  on the showcase pages pointed at the golden stores. No Rust, no native binary.
- `docs.yml`: builds the site (zensical plus `scripts/bundle.sh`), downloads the showcase stores
  from the pinned simulator releases (URL and sha256 in `showcase.lock.json` **(call)**), runs the
  site e2e on them, deploys to Pages from main.
- `release.yml` (tags `v*`): publishes `@voxstrata/viewer` and attaches
  `voxstrata-lobule-<tag>.tar.gz` with its sha256 (the viewer and the pinned `@voxstrata/wasm`,
  unpacking into `voxstrata/`, with a `versions.json` naming both versions).
- The timing gates (`npm run e2e:perf`, the R14 gates) stay on hu-gpu, as today.

## The docs sites

- **Simulator**, `matthiaskoenig.github.io/voxstrata/`: index, installation, usage, Slurm,
  contracts (now also how to consume the packages), examples, methods (voxel included),
  parameters, results (without the two viewer reports), development, licenses. The nav's Viewer
  and Lobule demo become links to the viewer's site; the pages that link into viewer pages
  (`examples.md`, `methods/voxel/store.md`, `development.md`) link to the showcase instead of
  embedding **(call: no build of one site needs the other)**.
- **Viewer**, `matthiaskoenig.github.io/voxstrata-viewer/` (zensical too, the same tool and theme
  **(call)**): the viewer's docs (`viewer.md`), the showcase pages (2D app, 3D app, vessels,
  voxel, the live lobule demo), the two viewer reports, development.
- **The old site**: GitHub Pages does not redirect a renamed repository's site. After the rename no
  repository named `slidesim` publishes Pages, so `matthiaskoenig.github.io/slidesim/...` falls to
  the user site `matthiaskoenig/matthiaskoenig.github.io` (it exists). There, one static page per
  old URL redirects (meta refresh, canonical link, the hash kept) to its new home, from a table
  built from the old site's page list **(call)**. This only holds while no repository named
  `slidesim` exists: none may be created (it would also end GitHub's redirect of the git URLs).
- A custom domain is open question 2.

## Releases

- **Simulator** (`matthiaskoenig/voxstrata`): tags `vX.Y.Z` equal to the workspace version; assets
  `voxstrata-contract-X.Y.Z.tgz`, `voxstrata-wasm-X.Y.Z.tgz`, `voxstrata-showcase-X.Y.Z.tar`, each
  with its sha256; the two packages on npm. The expensive example stores stay prereleases
  (`example-<name>-<short sha>`, made on hu-gpu or hu-hpc and uploaded by hand), pinned by URL and
  sha256 in the viewer's `showcase.lock.json`.
- **Viewer** (`matthiaskoenig/voxstrata-viewer`): its own version line from `v0.1.0` **(call: it
  releases on its own schedule; its pin says which simulator it reads)**; assets the lobule bundle
  and its sha256; `@voxstrata/viewer` on npm.
- **Old releases** (`v0.1.0`, `v0.1.1`, the `example-*` prereleases) stay on the renamed repository
  as they are; GitHub redirects their download URLs. They are not maintained, and the stores in
  them are refused by the new readers.

### The lobule bundle and other projects

`tui-lobule` takes `slidesim-lobule-v0.1.1.tar.gz` (the release v0.1.1) from
`matthiaskoenig/slidesim` (`scripts/assets.mjs`, the pin `"slidesim": "v0.1.1"` in `package.json`,
the folder `assets/slidesim/`, `<slidesim-viewer>` in `packages/lobule-table/src/viewer.ts`). It
keeps working unchanged through the rename (GitHub redirects the release URLs of a renamed
repository). It moves in one PR of its own, after the viewer's first release: the repository
`matthiaskoenig/voxstrata-viewer`, the pin `"voxstrata-viewer": "v0.1.0"`, the archive
`voxstrata-lobule-v0.1.0.tar.gz`, the folder `voxstrata/`, the element `<voxstrata-viewer>`, its
docs, and its asset test against the new archive (outward step O6). A search of the local
checkouts found no other consumer of the bundle; slideviz writes `scene/1` files ("a slidesim
scene", `scripts/write_scene.py`), whose version does not change, and moves its wording with O7.

## The order of steps

Outward steps (O1 to O8) each need the user's explicit confirmation when they are reached; the
rest is local and reversible. Tests run on hu-gpu (the viewer's environment exists there,
`hu-gpu:~/slidesim-work/agent.T28CWCvZ`, see `/datam2/workspaces/slidesim-remote/README-viewer.md`);
long runs and benchmarks go to hu-hpc.

**Phase 0, preconditions.**
1. Viewer PR 2 (`feat/viewer-one-panel`) is merged.
2. The branches close to merging land first (`feat/voxel-mid-fronts`, scale PR 3, and
   `feat/voxel-lobule-two-engines`, if green); the lobule worktree's untracked files
   (`crates/slidesim/examples/lobule_convergence.rs`, `crates/slidesim/tests/common/engines.rs`,
   `crates/slidesim/tests/lobule_engines.rs`) are committed on their branch first, or they will
   not follow the directory move.
3. The baseline on hu-gpu at the freeze commit F: the full `scripts/check.sh` (test counts from
   `cargo nextest list`, the viewer's unit and e2e counts), the R14 gates' medians
   (`run-perf.sh`), screenshots of every site page, and the old site's page list.
4. A freeze on main from the rename PR's opening to its merge.

**Phase 1, the rename in this repository (PR 1, before the split)** **(call: renaming before
splitting lets one PR move every consumer of the keys and formats at once, verified by the full
check whose viewer e2e still runs the binary against the readers; after the split no change can be
atomic across both)**:
- commit 1a: pure moves only (`git mv` of `crates/slidesim`, `crates/slidesim-wasm`,
  `wasm/js/slidesim.*` and every file named after the project), no content change;
- commit 1b: the rename script's content changes, the generated files regenerated;
- commit 1c: the store keys and the format bumps (`result/4`, `result/5`), schemas regenerated, the
  readers and their tests moved, the one workspace version;
- the stores the format bump invalidates: the cheap examples are made by CI; the expensive example
  stores (vessels gadoxetate, bile set 10 and set 1000 at 500 um) are run again on hu-gpu or
  hu-hpc; the voxel reference runs that the gates read (`bile-200um`, 9 GB, and `bile-100um`,
  70 GB) are migrated once by a script outside the product that rewrites their `zarr.json` keys and
  contract and records the migration in their provenance **(call: the change is a key and a
  version string, exactly reproducible; rerunning 79 GB on hu-hpc proves nothing more; rerun them
  instead if the user prefers)**;
- O1, **rename the GitHub repository** `slidesim` to `voxstrata`, right before the merge, so the
  new URLs in the PR resolve the moment it lands;
- O5a, **upload the remade example stores** as new `example-*` prereleases and pin them in the PR;
- O3a, **the redirect pages** for the old site in `matthiaskoenig.github.io`, right after the merge
  (the simulator's site moves to `/voxstrata/` on the next deploy);
- verification V1, merge, then the open branches rebase (below).

**Phase 2, the contract packages (PR 2 on voxstrata):** `testdata/golden/`, `crates/contracts/npm/`,
`wasm/js` as `@voxstrata/wasm`, the `contract` job, `release.yml`, the canary (inactive until the
viewer repository exists), the contract step of `check.sh`. Verification V2, merge.

**Phase 3, the viewer repository (local until O2).**
1. The extraction (above) from the renamed main into `/datam2/workspaces/voxstrata-viewer`.
2. The layout commits and the switch: global setup and unit tests on the golden stores, the live
   inputs from `@voxstrata/wasm`, `scripts/bundle.sh`, `showcase.lock.json`, the three workflows,
   Dependabot.
3. The pre-publish dry run on hu-gpu: a second copy beside the existing one (`repo-viewer/`), its
   `package.json` pointed at the packed tarballs of phase 2 in that scratch copy only (never
   committed); verification V3.
4. O5b, **the simulator release v0.2.0** (tag and GitHub release with its assets), and O4, **the
   npm scope `@voxstrata`** (created, trusted publishing set for both repositories) and **the
   publication** of `@voxstrata/contract` and `@voxstrata/wasm` 0.2.0 by the release workflow.
5. The viewer pins 0.2.0; O2, **create `matthiaskoenig/voxstrata-viewer`** (visibility: open
   question 3) and push the extracted history; its CI runs green.
6. O3b, **the viewer's Pages site** deployed; the redirect table updated for the viewer and demo
   pages.

**Phase 4, the viewer leaves the simulator (PR 3 on voxstrata),** merged only once the viewer
repository is pushed and green: `viewer/`, `docs/viewer*`, `docs/demo*`, the two viewer reports,
`scripts/viewer/`, the viewer parts of the workflows, `check.sh` and the nav go; README and
`contracts.md` point to the packages and the viewer's repository; the canary is switched on.
Verification V4, merge.

**Phase 5, after.**
- O5c, **the viewer's release v0.1.0** with `voxstrata-lobule-v0.1.0.tar.gz`, and
  `@voxstrata/viewer` on npm.
- O6, **the tui-lobule PR** moving it to the viewer's release.
- O7, **slideviz** writes the registered pyramid's attribute as `voxstrata` (if it writes it) and
  says voxstrata where it names the scenes it writes for the simulator.
- O8, **the remote checkouts**: hu-hpc's checkout (which tracks main) and the hu-gpu copies get the
  new remote URL; `env.sh` and the Slurm scripts export `VOXSTRATA_*`; the viewer's environment on
  hu-gpu drops the native binary link.
- The rename script and its grep check are deleted once every branch below has crossed.

### The open branches across the rename

The rename PR merges as one squashed commit S on main. Before merging, two local tags keep its
structure: `voxstrata/base` (the main it was built on, P) and `voxstrata/moves` (commit 1a, the
pure moves). Each branch B then crosses in three hops, with `backup/<B>-pre-voxstrata` made first
(the repository's backup convention):

1. `git rebase P` (B up to date with the main before the rename);
2. `git -c merge.directoryRenames=true rebase --onto voxstrata/moves P B`: only pure renames lie
   between, so git's rename detection carries every edit from `crates/slidesim/...` to
   `crates/voxstrata/...`, and the directory rename setting places files the branch added in a
   moved directory into the new one;
3. `git rebase --onto S voxstrata/moves B`: only content changes lie between, so conflicts are
   lines both sides changed; each conflicted file takes the branch's side and then the rename
   script; afterwards the script runs over the whole tree and anything it changes (names the branch
   added) becomes one commit "chore: voxstrata names"; then the grep check and the branch's focused
   tests on hu-gpu.

The order, by how close each is to merging (they are independent of each other):

| Branch | State | Crossing |
|---|---|---|
| `feat/voxel-mid-fronts` | scale PR 3, 1 commit ahead, 3 behind | first, unless merged before the freeze |
| `feat/voxel-lobule-two-engines` | lobule, untracked work in `crates/slidesim` | second; commit the untracked files before hop 1 |
| `feat/voxel-batched-transport` | being planned (2 docs commits) | third |
| `feat/voxel-driven-coupling` | design (1 docs commit) | fourth |
| `feat/voxel-delay-trees` | design (at main) | fifth |
| `spike/voxel-coupling`, `spike/diffusion`, `spike/vascular-1d` | spikes (1, 2 and 24 commits; vascular-1d 8 behind) | last; each squashed to one commit first (the backup keeps its history) **(call: a spike's inner history is not worth commit-by-commit conflict resolution)** |

Across phase 4 the simulator branches have nothing to do (none touches `viewer/`). A viewer branch
still open then is carried by the extraction's refs (phase 3); a viewer change found later on a
simulator branch moves by `git format-patch` and `git am -p2` (stripping `viewer/`) in the viewer
repository. Machine-local worktree directories keep their names; new worktrees are named
`voxstrata-*` and `voxstrata-viewer-*`.

## Verification

Every gate below runs on hu-gpu (long reruns on hu-hpc) and is compared with the phase 0 baseline.

**V1, after the rename (one repository still):**
- the full `scripts/check.sh`, including the viewer's lint, type check, unit tests and e2e against
  the native binary: green, with the same counts of tests and specs as the baseline (none lost);
- the grep check: no `slidesim` outside the records;
- a store of every format written by the new binary carries `voxstrata` keys and `result/4` or
  `result/5`; the readers (Rust and TS) refuse a `result/2` and a `result/3` store with the
  "rerun with voxstrata" message (tests);
- the wasm build, the host tests, the `@voxstrata/wasm` Node tests and the lobule demo's
  Playwright e2e;
- `zensical build --strict`, and the docs workflow's example and site e2e on the remade stores;
- the R14 gates on the migrated reference runs: medians within the baseline's spread;
- CI green on every job.

**V2, after the contract packages:** the `contract` job green (schemas current, golden stores valid
against the schemas, types compile, size budget, the packed wasm's Node smoke test); the full check
on hu-gpu.

**V3, the viewer on its own (dry run with the packed tarballs, then with the published ones):**
- tree equality: the extracted repository's package files equal `viewer/` of the renamed main
  (`git rev-parse <main>:viewer` against the extraction tip's root tree, before the layout
  commits), and the commit count equals `git rev-list --count <main> -- <kept paths>`;
- `npm ci`, lint, type check, unit tests: the readers open every golden case, the type test, the
  format test; the same count as the baseline plus the new tests;
- **drift is caught**: a golden store with one attribute renamed fails a unit test, and the
  previous contract package (with `result/2`) fails the format test (both done once, then
  discarded);
- the full e2e with the golden stores and no native binary on the machine's PATH or in the tree;
  the live e2e with `@voxstrata/wasm`; the site e2e on the showcase pages pointed at the golden
  stores;
- the R14 gates (`run-perf.sh`): medians within the baseline's spread;
- the showcase pages with the real showcase stores, opened in Chrome (chrome-devtools-axi) and
  compared pixel by pixel with the phase 0 screenshots; any difference beyond the renamed element
  is a defect.

**V4, the simulator without the viewer:** the full check on hu-gpu (counts: baseline minus exactly
the viewer's), the docs build strict with no link into a removed page, CI green.

**After the outward steps:** every old site URL in the redirect table reaches its new page (a curl
loop over the table); the GitHub redirect of the old git URL fetches; `npm view` lists both packages
at 0.2.0 with provenance; tui-lobule's asset test passes on the new bundle.

## Risks

- **The format bump invalidates every existing store**: the reference runs, the example assets and
  any store a user holds. Mitigated by the migration of the reference runs, the reruns of the
  examples before PR 1 merges, and the clear refusal message; accepted by the no-compatibility rule.
- **Rebase conflicts across the content rename** on lines open branches also changed. Mitigated by
  the freeze, the pure-move commit kept as a tag, the three hops and the idempotent script; spikes
  squashed first.
- **The repository redirect breaks if a repository named `slidesim` is ever created** under the
  account (also the end of the old site's redirect pages). Recorded in the README of the user site
  and here.
- **The npm scope or name is taken.** Not checked from here (it would send the name to an outside
  service unasked); checked at O4. If taken, the user decides the scope.
- **Golden stores too small to exercise a reader branch** (a level count, a missing image, a large
  pyramid). Mitigated by the case table tied to the readers' branches; a new reader branch needs a
  new case, reviewed with each format change.
- **Lost atomicity.** A format change is now a simulator release, then a viewer bump; the showcase
  lags in between. Accepted (the user's choice); the canary shows the gap early.
- **Two release lines to keep straight** (the simulator and the viewer). The bundle's
  `versions.json` and the viewer's pin say which simulator a viewer release reads.
- **External writers and readers**: slideviz (the registered pyramid key), tui-lobule (the bundle),
  links to the old site in papers and other READMEs. Each has its step (O7, O6, the redirects).
- **The remote environments** assume one tree with the viewer and the binary. O8 updates them;
  until then the old copies keep working on their own revisions.
- **Search and replace overreach** (`slide`, `whole-slide`, recorded paths). The script replaces
  whole tokens only and skips the records; the full check and the grep check catch the rest.

## Open questions for the user

1. **Crate prefix.** Only the three crates named after the project become `voxstrata-*` (this
   design), or every crate (`voxstrata-voxel`, `voxstrata-pde`, ...; about 2170 lines in 241 files,
   more conflicts for every open branch)?
2. **Domain.** Stay on `matthiaskoenig.github.io/voxstrata/` and `/voxstrata-viewer/`, or a custom
   domain (which also makes later moves redirectable)?
3. **Owner and visibility.** Both repositories under `matthiaskoenig` and public, as `slidesim` is
   today, or a `voxstrata` GitHub organization to match the npm scope?
4. **npm.** Which npm account owns the `@voxstrata` organization, and is `@voxstrata/viewer` to be
   published at the viewer's first release or kept private (only the bundle released)?
