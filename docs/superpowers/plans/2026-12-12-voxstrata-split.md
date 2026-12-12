# slidesim becomes Voxstrata, in two repositories: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The project is renamed to Voxstrata everywhere it is not a record, its store formats move to `result/4` (FEM) and `result/5` (voxel) under the key `voxstrata`, each simulator release publishes `@voxstrata/contract` (schemas, TypeScript types, golden stores) and `@voxstrata/wasm`, and the viewer lives in its own repository `voxstrata-viewer` with its history, testing its readers against the pinned golden stores and needing no native binary.

**Architecture:** Four PRs on the simulator (S1 the rename inside one repository, so every consumer of the keys moves at once under the existing e2e; S2 the packages and the release automation; S3 the viewer leaves; S4 the rename tooling goes) and one bootstrap of the viewer repository, extracted with `git filter-repo` from the renamed main. A scripted, idempotent rename (`scripts/rename/voxstrata.py`) does the mechanical part and carries every open branch across (`scripts/rename/cross.sh`). Outward steps (repositories, npm, Pages, tags, releases, other projects) are controller steps C0 to C20, never an implementer's.

**Tech Stack:** Rust 2024 (contracts, simulation, voxel, the CLI), schemars, jsonschema; Python 3.13 (pytest, scripts); bash; Node 24 and npm (`wasm/js`, the viewer: TypeScript 5.9, Vue 3.5, Vite 8, vitest 5, Playwright, zarrita 0.7.7); `json-schema-to-typescript`; `git filter-repo`; GitHub Actions; zensical 0.1.3.

**Spec:** `docs/superpowers/specs/2026-12-12-voxstrata-split-design.md` (with the user's decisions of 2026-12-12, approved with "go ahead"). Read it, `split-seams.md` (`/datam2/workspaces/slidesim-liver-scale/`), `docs/contracts.md`, `docs/methods/voxel/store.md`, `/datam2/workspaces/slidesim-remote/README.md` and `README-viewer.md` before any task.

## PR boundaries

- **PR S1 (Tasks 1-6), `docs/voxstrata-split` on this repository: the rename, before the split.** The rename and crossing tools, the pure moves, the mechanical rename, the refusal of pre-Voxstrata stores on both sides, the remade example stores. The viewer is still here, so the full check's viewer e2e proves the key change against the binary. Merged by squash; the controller keeps its structure in two local tags first (C4).
- **PR S2 (Tasks 7-11), `feat/voxstrata-contract`: the packages and the release automation.** One workspace version and the release scripts, the golden stores, `@voxstrata/contract`, `@voxstrata/wasm`, the CI and release workflows. After it: the first prerelease `v0.2.0-rc.1` (C9).
- **Viewer bootstrap (Tasks 12-16), in `/datam2/workspaces/voxstrata-viewer`, local until C10:** the extraction, the layout, the golden-store tests, the live runs and the showcase on the packages, the viewer's CI and release automation. Its `main` is pushed by the controller when the repository is created (C10); no PR.
- **PR S3 (Tasks 17-18), `chore/viewer-moves-out`: the viewer leaves the simulator.** Merged only after the viewer repository is pushed and green (C10, C11).
- **tui-lobule (Task 19),** a branch in `/datam2/workspaces/tui-lobule`, after the viewer's first release; pushed by the controller (C17).
- **PR S4 (Task 20), `chore/voxstrata-rename-done`:** the rename tooling goes, once every branch of "Branches in flight" has crossed.

Each PR is green in CI on its own and verified on hu-gpu before it is opened; the PR description carries the verification's output.

## Controller steps

Implementers never push, tag a remote, create a repository or a release, or publish. These steps are the controller's (Claude in the coordinating session); **outward** ones change something outside this machine. The user confirms `v0.2.0` and any release that removes or renames a published package or asset (C13, C15b); Claude cuts `-rc` prereleases and other releases itself once CI is green and the change is reviewed; Claude merges PRs under the existing merge authorization, Dependabot's bumps included.

| Step | When | What | Outward |
|---|---|---|---|
| C0 | before Task 1 | Baseline at main F on hu-gpu: `remote-check.sh <worktree>` (full), the viewer's `npm test` and `run-e2e.sh` (README-viewer), the FEM timing gates (`run-perf.sh`); record test counts (`cargo nextest list --workspace \| wc -l`, vitest and Playwright totals), screenshots of every site page (chrome-devtools-axi, 1400 and 900 px, light and dark), the old site's page list (`site/**/index.html` of `zensical build`). Announce the freeze of main while S1 is open. | no |
| C1 | before S1 opens | Merge #95 (`feat/voxel-mid-fronts`) if green and reviewed; otherwise it crosses later (#94 merged as 0103f627). | no |
| C2 | after Task 6, before S1 merges | **Rename the GitHub repository** `matthiaskoenig/slidesim` to `matthiaskoenig/voxstrata`. Never create a repository named `slidesim` afterwards. | yes |
| C3 | after C2 | **Upload the remade example stores** of Task 6 as prereleases on `matthiaskoenig/voxstrata`, with exactly the tags and files Task 6 pinned. | yes |
| C4 | S1 green and reviewed | Push `docs/voxstrata-split`, open PR S1; before merging, tag locally `voxstrata/base` (its base on main) and `voxstrata/moves` (its pure-move commit, Task 3 Step 3); squash-merge; tag `voxstrata/squash` (the squash commit). | yes (push, merge) |
| C5 | after the first deploy at `/voxstrata/` | **Redirect pages** in `matthiaskoenig/matthiaskoenig.github.io` under `slidesim/`: one `index.html` per old page (meta refresh, canonical, hash kept by a two-line script) to its page under `/voxstrata/`, from C0's page list. | yes |
| C6 | after C4 | Tell each track to cross its branch: from the branch's worktree, `bash <renamed main checkout>/scripts/rename/cross.sh <branch>` ("Branches in flight"). | no |
| C7 | S2 green and reviewed | Push, PR S2, merge. | yes (push, merge) |
| C8 | before C9 | **npm:** confirm `@voxstrata` on the user's npm account; configure trusted publishing for `@voxstrata/contract` and `@voxstrata/wasm` from `matthiaskoenig/voxstrata`, workflow `release.yml`. If npm requires a package to exist before a trusted publisher can be set, the user publishes the first rc's two tarballs (from the release's assets) with `npm publish --tag next --access public`, and C9's job publishes from then on. | yes |
| C9 | after C7, C8 | **Prerelease `v0.2.0-rc.1`:** `scripts/release/cut.sh 0.2.0-rc.1` on main (a local commit and tag), push the commit and the tag; `release.yml` makes the GitHub prerelease with its assets and publishes both packages under `next`. | yes |
| C10 | Task 16 verified | **Create `matthiaskoenig/voxstrata-viewer`** (public, no template, no README), push the bootstrap's `main`; its CI runs green. | yes |
| C11 | after C10 | **The viewer's Pages:** enable Pages (source: GitHub Actions), let `docs.yml` deploy `/voxstrata-viewer/`. | yes |
| C12 | S3 green, C11 done | Push, PR S3, merge. | yes (push, merge) |
| C13 | after C12 | **Release `v0.2.0`, confirmed by the user:** `cut.sh 0.2.0`, push commit and tag; npm `latest`. | yes |
| C14 | after C13 | Merge Dependabot's bump of `@voxstrata/*` to 0.2.0 in the viewer, when green. | yes (merge) |
| C15 | after C14 | **The viewer's prerelease `v0.1.0-rc.1`** (`scripts/release/cut.sh` of the viewer), then (C15b) **`v0.1.0`, confirmed by the user** (its bundle replaces `slidesim-lobule-*`). | yes |
| C16 | after C11 | **Redirects, second pass:** the old viewer and demo pages (`slidesim/viewer/**`, `slidesim/demo/**`, `slidesim/viewer/index.html`, `slidesim/demo/index.html`, the two viewer reports) to `/voxstrata-viewer/`. | yes |
| C17 | Task 19 done | **Push the tui-lobule branch and open its PR**; merge when green. | yes |
| C18 | after C4 | **slideviz:** check whether it writes a root attribute `slidesim` on registered pyramids (`rg -n '"slidesim"\|registered_to'` over its tree and open branches); if so, a PR making it `voxstrata` and its wording "a voxstrata scene". | yes |
| C19 | after Task 5, before Task 6's runs | Remote state: the Slurm settings on hu-hpc (`docs/slurm.md`) name `VOXSTRATA_PREFIX` and the other renamed variables; hu-gpu's `env.sh` exports `VOXSTRATA_*` (the stores' variables, `VOXSTRATA_PERF_LOBULES7` once Task 6's store exists); after C2, `git remote set-url origin https://github.com/matthiaskoenig/voxstrata.git` on hu-hpc's checkout and the local main checkout; for Task 13, a second copy `repo-viewer/` in the viewer's hu-gpu environment, without the native binary link. | no |
| C20 | every branch crossed | Push, PR S4 (Task 20), merge. | yes (push, merge) |

## Branches in flight

Each crosses after C4 with `bash <renamed main checkout>/scripts/rename/cross.sh <branch>` (Task 2), run by its own session in its own worktree, in this order (closest to merging first); commit uncommitted files before crossing, or they stay behind at the old paths:

| Branch | State (2026-12-12) | Crossing |
|---|---|---|
| `feat/voxel-delay-trees` | PR #94 merged (0103f627); its PR 2 and later branch from main | nothing to cross (its tree equals 0103f627): reset it to the renamed main when PR 2 starts |
| `feat/voxel-mid-fronts` | PR #95, 1 docs commit | merged at C1 if green; else crosses (docs only) |
| `feat/voxel-batched-transport` | at Task 4 of 16, 10 commits (`crates/voxel`, docs, scripts) | at its next task boundary; rebase it onto 25a58a42 first (hop 1 conflicts in `crates/voxel/src/transport/plan.rs` against #94) |
| `feat/voxel-lobule-two-engines` | lobule PRs 4-6 to come; 3 untracked files in `crates/slidesim/` | commit the untracked files, then cross; its viewer tasks go to the viewer repository and pin an rc |
| `feat/voxel-driven-coupling` | design, 1 docs commit | crosses |
| `feat/voxel-disse-exchange` | new, at main | starts from the renamed main if still empty, else crosses |
| `docs/speed-and-streaming-proposal` (#86, draft) | docs only | crosses |
| `spike/voxel-coupling`, `spike/voxel-batched`, `spike/diffusion`, `spike/vascular-1d` | spikes | last, `cross.sh --squash` (the squashed commit drops the spike commits' authors and dates; the backup branch keeps them) |

The viewer-one plan's PRs 3-7 start after the split: their viewer tasks in the viewer repository, their Rust tasks (the tags image, the reference reruns of PR 7) on the simulator, released as an rc the viewer pins. Both plans (`2026-12-11-viewer-one.md`, `2026-12-10-voxel-lobule.md`) read with the new names (`voxstrata`, `result/4`, `result/5`, `<voxstrata-viewer>`, `VOXSTRATA_*`) when their tasks run; their files are records and are not rewritten.

## Global Constraints

- Names: CLI and crate `voxstrata` (`crates/voxstrata`), `voxstrata-wasm` (`crates/voxstrata-wasm`, output `voxstrata.wasm`), `voxstrata-host` (`wasm/host`); the other crates keep their names. Element `<voxstrata-viewer>`. Env vars `VOXSTRATA_*`. Store key `voxstrata`. Repositories `matthiaskoenig/voxstrata` and `matthiaskoenig/voxstrata-viewer`, public. Sites `https://matthiaskoenig.github.io/voxstrata/` and `https://matthiaskoenig.github.io/voxstrata-viewer/`, no custom domain.
- Formats: FEM `result/4` (schemas `result-4.schema.json`, `result-4-run.schema.json`), voxel `result/5` (`result-5.schema.json`); `scene/1`, `study/1`, `polygons/1`, `voxel-summary/2`, `summary`, image info keep their versions. Rust names: `RESULT_VERSION` (FEM, `"result/4"`), `RESULT_VOXEL_CONTRACT` (`"result/5"`), `VoxelResultMeta`, `schema_result_voxel`, module `result_voxel`.
- The refusal of an old store, Rust and TypeScript alike, contains exactly `written by slidesim: rerun it with voxstrata`.
- No backwards compatibility: nothing reads `slidesim` keys, `result/2`, `result/3`, `SLIDESIM_*`, `<slidesim-viewer>` or `@slidesim/*`; no alias, no fallback.
- Records are not renamed: `docs/superpowers/**`, `docs/results/**`, machine-local paths (`/data/slidesim`, `/work/slidesim`, `slidesim-work`, `/datam2/workspaces/slidesim*`, `/datam2/worktrees/slidesim*`, `/lustre/biologie/koenigmx/slidesim`), existing release tags. A line that must name the old project carries the marker `voxstrata-rename: keep`.
- Packages: `@voxstrata/contract` and `@voxstrata/wasm`, version equal to the simulator's (lockstep), published by `release.yml` only, prereleases under the npm tag `next`, releases under `latest`; packed `@voxstrata/contract` at most 20 MB, each golden case at most 4 MB. The viewer's `package.json` is `@voxstrata/viewer`, `"private": true`, never published.
- Versions: one workspace version in `[workspace.package]` (and the same in `crates/voxstrata-wasm`, `wasm/host`, `wasm/js/package.json`, `crates/contracts/npm/package.json`), `0.1.1` until the first cut; tags `vX.Y.Z[-rc.N]` equal to it. The viewer's own line starts at `0.1.0`.
- Implementers never push, never tag a remote, never create repositories, releases or packages.
- Tests run on hu-gpu: the simulator by `/datam2/workspaces/slidesim-remote/remote-check.sh <worktree> --fast` per task and without `--fast` before a PR; the viewer as `README-viewer.md` says (rsync to `hu-gpu:~/slidesim-work/agent.T28CWCvZ/`, `. ./env.sh`, `npm ci`, `npm run lint`, `npm run typecheck`, `npm test`, `run-e2e.sh <port>`); focused Rust tests by `ssh hu-gpu` in the synced tree. Long runs (the example stores, `lobules7`) on hu-hpc (Slurm, `/lustre/biologie/<user>`).
- Workstation budget: at most 10 CPUs (`taskset -c 0-9 nice -n 10`, cargo `-j 10`), a 1-min load below 16 and 12 GB free before a heavy step; temporary files via `mktemp -d /datam2/tmp/agent.XXXXXXXX`.
- Plain English in docs, comments, commits and PRs; never the em dash character; no agent attribution anywhere (no Co-Authored-By, no "Generated with" lines). Conventional commits. Never edit `CHANGELOG.md` or generated files by hand: schemas via `cargo run -p contracts --example write-schemas`, `Cargo.lock` via `cargo update --workspace`, `package-lock.json` via `npm install --package-lock-only --ignore-scripts`.
- Tools pinned exactly: `git-filter-repo==2.47.0` (`uvx --from git-filter-repo==2.47.0 git-filter-repo`), `json-schema-to-typescript` at its latest release when Task 9 runs, `zensical==0.1.3`.

## Review Focus

1. **A branch that added files in a moved directory** crosses: the files land under `crates/voxstrata/`, not at the old path (Task 2 test `a_file_added_in_a_moved_directory_follows_it`).
2. **The rename touching what it must not**: a recorded `/data/slidesim/...` path, `slide`, `slides`, `whole-slide`, a `voxstrata-rename: keep` line (Task 1 test `records_and_slide_words_and_kept_lines_stay`).
3. **Someone opens a store written before the rename** in the viewer or with `voxstrata`: refused with `written by slidesim: rerun it with voxstrata`, never a half-drawn view or a missing-key error (Task 4 `a_pre_voxstrata_store_is_refused_*`, Task 5 `a_pre_voxstrata_store_is_refused_naming_voxstrata`).
4. **A release whose tag and versions disagree, or an rc on npm's `latest`** (Task 7 `a_tag_unlike_the_workspace_version_is_refused`, `an_rc_goes_to_next_and_a_release_to_latest`).
5. **The viewer pinned to a contract whose formats it does not read**, or a golden store whose keys drifted (Task 14 `the_formats_read_equal_the_pinned_contract`, `a_golden_store_with_a_renamed_key_is_refused`).

---

## PR S1: the rename, before the split

### Task 1: The rename script

**Files:**
- Create: `scripts/rename/voxstrata.py`, `scripts/tests/test_rename_voxstrata.py`

**Interfaces:**
- Produces: `rename_text(text: str) -> str`; `is_skipped(path: str) -> bool`; CLI `python3 scripts/rename/voxstrata.py [--check] [PATH ...]` (no paths: every file of `git ls-files`; rewrites text files in place; `--check` rewrites nothing, prints `path:line: text` for each line `rename_text` would change and each non-skipped path containing `slidesim` (case-insensitive, explicit paths included), then a last line `skipped N binary or non-UTF-8 files`; exits 1 if any finding, else 0). Explicit paths are resolved and made relative to the git toplevel before `is_skipped`. Binary files (a NUL byte in the first 8 KiB) and non-UTF-8 files are skipped and counted.
- The mapping, applied in this order, a line containing `voxstrata-rename: keep` left as it is, the protected paths of Global Constraints left as they are, as is a cited record's path (`docs/results/...` or `docs/superpowers/...`, up to whitespace, `)`, a backtick or a quote) wherever it appears:
  1. identifiers: `RESULT_3_CONTRACT` to `RESULT_VOXEL_CONTRACT`, `Result3Meta` to `VoxelResultMeta`, `schema_result3` to `schema_result_voxel`, `result3` not preceded by `#` and not followed by a digit or `d` (so `a_result3_store_opens` and `result3.rs` move, `RESULT_3D` and `result3d` stay) to `result_voxel`;
  2. formats, each with a non-word character before (not for the `#` anchors) and after (`result/3d`, `myresult/2` stay): `result/2` to `result/4`, `result/3` to `result/5` (also with the slash escaped as in a regex literal: `result\/2` to `result\/4`, `result\/3` to `result\/5`), `result-2` to `result-4`, `result-3` to `result-5`, `#result2` to `#result4`, `#result3` to `#result5`;
  3. the name: `slidesim`, `Slidesim`, `SLIDESIM` to `voxstrata`, `Voxstrata`, `VOXSTRATA` where not preceded by `[A-Za-z0-9]` (except right after a regex escape `\b` or `\B`) and not followed by `[a-z0-9]`.
- `is_skipped`: `docs/superpowers/`, all of `docs/results/`, `Cargo.lock`, `package-lock.json`, `schemas/`, `scripts/rename/`, `scripts/tests/test_rename_voxstrata.py`, `scripts/tests/test_rename_cross.py`, `LICENSE`. One exception: in the records of `docs/results/` (`takes_anchors`) the anchor rules `#result2` and `#result3` apply (`rename_anchors`), since their links lead to the renamed headings of the site's other pages; nothing else in them changes, and `docs/superpowers/` (not on the site) keeps even its anchors.

- [ ] **Step 1: Write the failing tests** (pytest, importing the script by path): `the_name_is_renamed_in_its_three_cases` (`"SLIDESIM_THREADS slidesim run Slidesim"` to `"VOXSTRATA_THREADS voxstrata run Voxstrata"`); `compound_names_are_renamed` (`slidesim-viewer`, `slidesim_alloc`, `@slidesim/viewer`, `slidesim.wasm`, `matthiaskoenig.github.io/slidesim/` each with `voxstrata`); `formats_and_anchors_move` (`"result/2"`, `"result/3"`, `result-2-run.schema.json`, `contracts.md#result3` to `"result/4"`, `"result/5"`, `result-4-run.schema.json`, `contracts.md#result5`; `result/1` unchanged); `voxel_identifiers_move` (`use contracts::{RESULT_3_CONTRACT, Result3Meta};` and `mod result3;`); `records_and_slide_words_and_kept_lines_stay` (Review Focus 2: `/data/slidesim/performance/target/release/slidesim`, `slide slides whole-slide slideviz`, `"written by slidesim" // voxstrata-rename: keep` unchanged); `it_is_idempotent` (`rename_text(rename_text(t)) == rename_text(t)` over a sample of every case above); `skipped_paths` (`docs/superpowers/specs/x.md`, `docs/results/a/raw/b.json`, `Cargo.lock`, `schemas/result-2.schema.json` skipped; `docs/results/a.md`, `crates/voxel/src/lib.rs` not); `check_reports_and_fails` (a temporary git repository with one tracked file holding `slidesim`: `--check` exits 1 naming `file:1`, after a run without `--check` it exits 0).
- [ ] **Step 2: Run** `uvx --with numpy --with matplotlib pytest -q scripts/tests/test_rename_voxstrata.py`; Expected: FAIL (no module).
- [ ] **Step 3: Implement** the script: one compiled regex per rule, a protected-span pass (mask the protected paths, apply, unmask).
- [ ] **Step 4: Run** the tests, then `uvx --from ruff==0.17.6 ruff check scripts/rename scripts/tests` and `ruff format --check`; Expected: PASS, clean.
- [ ] **Step 5: Commit** `chore: a script that renames slidesim to voxstrata`.

### Task 2: The crossing script

**Files:**
- Create: `scripts/rename/cross.sh`, `scripts/tests/test_rename_cross.py`

**Interfaces:**
- Consumes: Task 1's CLI.
- Produces: `scripts/rename/cross.sh [--squash] <branch>`, run as `bash <renamed main checkout>/scripts/rename/cross.sh <branch>` in the branch's worktree (a pre-rename branch has no copy of its own) with the branch checked out and a clean tree; its rename script is the `voxstrata.py` beside it, copied away at the start; refs it needs: the local tags `voxstrata/base`, `voxstrata/moves`, `voxstrata/squash` (C4). Steps: refuse (exit 2, nothing changed) a dirty tree, untracked files included ("commit or stash first"), another branch checked out, a rebase or merge in progress, a missing tag or tags not nested as C4 makes them, a branch which already holds `voxstrata/squash` or `voxstrata/moves` or holds main's commits after `voxstrata/base`, an existing `backup/<branch>-pre-voxstrata`; then `git branch backup/<branch>-pre-voxstrata`; with `--squash`, squash the branch's commits since its merge base with `voxstrata/base` into one commit with the first commit's subject (made by `commit-tree`: the commit carries the crossing's author and date, not the spike commits'; the backup branch keeps those); hop 1 `git rebase voxstrata/base`, and on a conflict the rebase is aborted, the branch reset to its old tip and the backup branch deleted (exit 1: the session resolves that rebase by hand and runs again); hop 2 `git -c merge.directoryRenames=true rebase --onto voxstrata/moves voxstrata/base`, a conflict (a moved file the branch deleted) taking the branch's side, and if it still stops the branch goes back as in hop 1; hop 3 `git rebase --onto voxstrata/squash voxstrata/moves`, and on a conflict, for each conflicted file: the branch's side, renamed, without losing main's other changes in it: the three versions (base, main's, the branch's) each pass the rename script under the file's own path and are merged again with `git merge-file --diff3`, each conflicting hunk resolved by `scripts/rename/hunks.py`: where the base has no lines (both sides inserted at one place, such as a test appended to the end of a file on each side) main's lines then the branch's, else the branch's lines, counted for review; the result added; a file the branch deleted is `git rm`; a link, a binary file, or one added or deleted on one side only is the branch's version (`git checkout --theirs`), renamed; where such a resolution drops a change of main (main's version, renamed, differs from the base's and the result does not hold it: deleted or renamed past recognition on the branch, a binary both changed, deleted on main and changed on the branch) the file is listed as lost; the hunks which took the branch's side are counted ("N hunks took the branch's side in X: review") and leave the crossing to finish (exit 1); then `git rebase --continue` (`--skip` if the commit ends empty), repeated; if it stops otherwise, the rebase is left in progress (exit 1) with the steps to start over (abort, reset to the backup, delete the backup branch) or to finish by hand; afterwards files the branch added in a new subdirectory of a directory `voxstrata/moves` moved as a whole (which git's directory rename detection leaves at the old path) move to the new directory (`git mv`), the rename script runs over the tree, and if either changed anything, one commit `chore: voxstrata names`; then `voxstrata.py --check`. Every rebase runs with git's defaults pinned (merge backend, `--no-update-refs` so the backup never moves, no rerere, no autosquash, rename detection on) and the script's commits are made by `commit-tree`, without hooks. Prints the hops and their results; exit 0 when the check passes, no change of main was lost and no hunk took the branch's side, 1 otherwise (the branch crossed, "crossed, left for you to finish: <files>"); any other failure exits 1, naming its status, the command and the backup branch.

- [ ] **Step 1: Write the failing tests** (pytest, each in a temporary repository built by the test: a main with `crates/slidesim/src/main.rs` holding `slidesim` and `SLIDESIM_THREADS` lines, a rename commit pair made like Task 3: a pure `git mv` commit then the script's commit, squashed into a third commit on main; tags as C4): `an_edit_to_a_moved_file_follows_it` (the branch edits a line of `main.rs` without the name: after crossing the edit is in `crates/voxstrata/src/main.rs`); `a_file_added_in_a_moved_directory_follows_it` (Review Focus 1: a branch adds `crates/slidesim/tests/new.rs`: it ends at `crates/voxstrata/tests/new.rs`); `a_conflicting_line_takes_the_branch_and_the_new_name` (the branch changes a line holding `SLIDESIM_THREADS`: the result holds the branch's change with `VOXSTRATA_THREADS`); `names_the_branch_added_are_renamed_in_one_commit` (the branch adds `slidesim run` to a doc: the last commit is `chore: voxstrata names`); `a_dirty_tree_is_refused` (exit 2); `squash_makes_one_commit` (`--squash` on three commits: one commit above `voxstrata/squash` plus at most the names commit); `the_backup_branch_keeps_the_old_tip`.
- [ ] **Step 2: Run** `uvx --with numpy --with matplotlib pytest -q scripts/tests/test_rename_cross.py`; Expected: FAIL.
- [ ] **Step 3: Implement** `cross.sh` (sourcing `scripts/lib/proc.sh` as the other scripts do, `set -euo pipefail`).
- [ ] **Step 4: Run** the tests and `uvx --from shellcheck-py==0.11.0.1 shellcheck -x scripts/rename/cross.sh`; Expected: PASS, clean.
- [ ] **Step 5: Commit** `chore: a script that carries a branch across the rename`.

### Task 3: The moves and the rename

**Files:**
- Move (Step 3, nothing else in that commit): `crates/slidesim` to `crates/voxstrata`, `crates/slidesim-wasm` to `crates/voxstrata-wasm`, `crates/contracts/src/result3.rs` to `crates/contracts/src/result_voxel.rs`, `wasm/js/slidesim.mjs` to `wasm/js/voxstrata.mjs`, `wasm/js/slidesim.d.ts` to `wasm/js/voxstrata.d.ts`, `scripts/e2e/m2_real_slide/slidesim_io.py` to `scripts/e2e/m2_real_slide/voxstrata_io.py`, and any other path `git ls-files | grep -i slidesim` lists outside `docs/superpowers/` at the time.
- Modify (Step 5, by the script): every file it changes (about 300 files, 2400 hits); regenerated: `schemas/*` (`write-schemas`; `result-2*` and `result-3` files replaced by `result-4*`, `result-5`, which `write-schemas.rs` names after the script), `Cargo.lock`, `crates/voxstrata-wasm/Cargo.lock`, `wasm/host/Cargo.lock`, `viewer/package-lock.json`, `wasm/js/package-lock.json`.
- Modify (by hand): `scripts/check.sh` (a step `rename check` running `python3 scripts/rename/voxstrata.py --check`, in every mode), `.github/workflows/ci.yml` (the same step in the job `check`), `/datam2/workspaces/slidesim-remote/remote-driver.sh` (outside the repository: `unset SLIDESIM_REQUIRE_CUDA VOXSTRATA_REQUIRE_CUDA`, so it serves branches on both sides of the rename).
- Test: the whole suite.

**Interfaces:**
- Produces: the names of Global Constraints; the commit of Step 3 is the one C4 tags `voxstrata/moves` (its message `chore: move the paths named after slidesim`).

- [ ] **Step 1: Run** `python3 scripts/rename/voxstrata.py --check | tail -3`; Expected: exit 1, hundreds of lines.
- [ ] **Step 2: Record** `git grep -c slidesim -- . ':!docs/superpowers' | awk -F: '{s+=$2} END {print s}'` in the commit message of Step 6 (the count before).
- [ ] **Step 3: Move** with `git mv` only and commit `chore: move the paths named after slidesim`; `git show --stat HEAD | grep -c '=>'` equals the number of moved files and `git diff HEAD~1 HEAD -M100% --stat | tail -1` shows 0 insertions and 0 deletions.
- [ ] **Step 4: Run** `python3 scripts/rename/voxstrata.py`, then regenerate: `cargo run -p contracts --example write-schemas`, `cargo update --workspace`, the same with `--manifest-path crates/voxstrata-wasm/Cargo.toml` and `--manifest-path wasm/host/Cargo.toml`, `npm install --package-lock-only --ignore-scripts` in `viewer/` and `wasm/js/`. `git diff --stat Cargo.lock` shows only the renamed packages' entries. Then format what the rename changed (longer names reorder imports and wrap lines): `cargo fmt --all`, the same with `--manifest-path crates/voxstrata-wasm/Cargo.toml` and `--manifest-path wasm/host/Cargo.toml`, `npx prettier --write` on the changed files of `viewer/`; rewrap by hand the comments `scripts/tests/comment_width.py` finds past 100 columns. By hand in the same commit: the test name `..._slidesims_defaults` in `wasm/js/test/node.test.mjs` becomes `..._voxstrata_defaults` (the script's plural guard leaves it).
- [ ] **Step 5: Add** the `rename check` step to `check.sh` and `ci.yml`; update `remote-driver.sh`.
- [ ] **Step 6: Run** `python3 scripts/rename/voxstrata.py --check`; Expected: exit 0. Then `remote-check.sh /datam2/worktrees/<this worktree> --fast`; Expected: `all checks passed`. Then the viewer on hu-gpu (README-viewer: sync, `npm ci`, lint, typecheck, `npm test`); Expected: PASS.
- [ ] **Step 7: Commit** `chore: slidesim becomes voxstrata` (body: the count before, the count after outside the records: 0).

### Task 4: The simulator refuses pre-Voxstrata stores

**Files:**
- Modify: `crates/contracts/src/result.rs` (FEM: `result/2` refused like `result/1`), `crates/contracts/src/result_voxel.rs` (`VoxelResultMeta::check`: `contract` `result/3` refused), `crates/contracts/src/lib.rs` (`pub const PRE_VOXSTRATA_REFUSED`), `crates/voxel/src/store/mod.rs` (a root with `slidesim` and no `voxstrata` refused), `docs/contracts.md`, `docs/methods/voxel/store.md` (the refusal, one sentence each)
- Test: `crates/contracts/tests/contracts.rs`, `crates/voxel/tests/store.rs`

**Interfaces:**
- Produces: `pub const PRE_VOXSTRATA_REFUSED: &str = "written by slidesim: rerun it with voxstrata"; // voxstrata-rename: keep` in `contracts`; refusals are `ContractError::Invalid(format!("{what}: {PRE_VOXSTRATA_REFUSED}"))` where `what` names the version or key found (`result/2`, `result/3`, `the root attribute slidesim`). The old literals sit on lines marked `voxstrata-rename: keep`.

- [ ] **Step 1: Write the failing tests:** `a_pre_voxstrata_result_store_is_refused` (a `ResultMeta` JSON with `version: "result/2"`: the error contains `result/2` and `PRE_VOXSTRATA_REFUSED`); `a_pre_voxstrata_voxel_meta_is_refused` (`contract: "result/3"`: same with `result/3`); `result_1_is_still_refused_as_before`; in `store.rs`, `a_pre_voxstrata_store_is_refused_naming_voxstrata` (a store written by the test, then its root `zarr.json` rewritten to hold the attributes under `slidesim`: opening fails with the message); `a_new_store_holds_voxstrata_and_result_5` (root attributes have `voxstrata.contract == "result/5"` and no `slidesim`).
- [ ] **Step 2: Run** `cargo nextest run -p contracts -p voxel -E 'test(pre_voxstrata) | test(result_1) | test(voxstrata_and_result_5)'` on hu-gpu; Expected: FAIL.
- [ ] **Step 3: Implement** the constant and the three refusals.
- [ ] **Step 4: Run** the same, then `cargo nextest run -p contracts -p voxel -p simulation -p voxstrata`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(contracts): stores written before the rename are refused, naming voxstrata`.

### Task 5: The viewer refuses pre-Voxstrata stores

**Files:**
- Modify: `viewer/src/source/open.ts`, `viewer/src/source/zarr.ts` (`readRoot`), `viewer/voxel/store/meta.ts` (root check), `docs/viewer.md` (one sentence)
- Test: `viewer/test/open-result.test.ts`, `viewer/test/voxel-store.test.ts`

**Interfaces:**
- Produces: `export const PRE_VOXSTRATA_REFUSED = 'written by slidesim: rerun it with voxstrata' // voxstrata-rename: keep` in `viewer/src/source/open.ts`; `openResult` rejects a root with `version: 'result/2'` or `slidesim.contract: 'result/3'` (lines marked keep) with `the store at <href>: <result/2|result/3>, <PRE_VOXSTRATA_REFUSED>`.

- [ ] **Step 1: Write the failing tests:** `a_pre_voxstrata_store_is_refused_naming_voxstrata` (Review Focus 3; two fixtures written by the test from `scripts/fixture-result.ts` and `scripts/fixture-voxel.ts` with their roots rewritten to the old version and key: `openResult` rejects with `/written by slidesim: rerun it with voxstrata/`); `a_result4_store_opens_as_a_mesh_source` and `a_result5_store_opens_as_a_voxel_source` (the renamed fixtures); in `voxel-store.test.ts`, `the_root_check_names_the_voxstrata_key` (a root without `voxstrata`: the error names `voxstrata`).
- [ ] **Step 2: Run** on hu-gpu `npm test -- open-result voxel-store`; Expected: FAIL.
- [ ] **Step 3: Implement** the refusals in `open.ts` (the one place that dispatches; `zarr.ts` and `meta.ts` reuse the constant).
- [ ] **Step 4: Run** `npm run lint && npm run typecheck && npm test`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(viewer): stores written before the rename are refused, naming voxstrata`.

### Task 6: The example stores again, and the verification of S1

**Files:**
- Modify: `.github/workflows/docs.yml` (the pins of the vessels and voxel runs: URL and sha256), `docs/viewer.md` (the tags and the commit of the new stores), `scripts/examples/vessels_ged.sh` (if its names changed with Task 3 only by the script, nothing)
- Outside the repository: the stores, under `/datam2/workspaces/voxstrata-examples/<tag>/`

**Interfaces:**
- Consumes: the renamed binary of Tasks 3-4.
- Produces for C3, per store: the tag `example-<name>-<short sha of this branch's head>` and the file `<name>-<short sha>.result.zarr.tar` with its sha256: `vessels-ged` (as `scripts/examples/vessels_ged.sh` makes it), `voxel-bile-500um` and `voxel-bile-set1000-500um` (as `docs/viewer.md` "the example stores" says, on hu-gpu or hu-hpc); and, not uploaded, `lobules7-h150-<short sha>` (the FEM gate store of `view3d.perf.ts`, on hu-hpc) in `hu-gpu:~/slidesim-work/agent.T28CWCvZ/results/`, which C19's `env.sh` points `VOXSTRATA_PERF_LOBULES7` at. The release notes of each (study, commit, command, sbmlsim-core version) in `<tag>/notes.md`.

- [ ] **Step 1: Run** the four runs (hu-gpu for the GPU ones, hu-hpc for `lobules7` and set 1000), each store's root `zarr.json` checked: `grep -c '"voxstrata"' zarr.json` is at least 1 and `grep -c '"slidesim"' zarr.json` is 0; FEM `"version": "result/4"`, voxel `"contract": "result/5"`.
- [ ] **Step 2: Pack** each store (`tar -cf`, as the old assets are made), `sha256sum`, write the pins into `docs.yml` and `docs/viewer.md`.
- [ ] **Step 3: Hand over** to the controller for C2 and C3 (the files, tags and notes); wait for C3.
- [ ] **Step 4: Run** the full verification V1: `remote-check.sh <worktree>` (full); Expected: `all checks passed`, test counts equal to C0's (`cargo nextest list --workspace | wc -l`). On hu-gpu (README-viewer): `npm run lint`, `npm run typecheck`, `npm test`, `run-e2e.sh 5226` with the native binary built from this tree; Expected: PASS, counts equal to C0's. The FEM timing gates (`run-perf.sh` on the new `lobules7`, the view3d, slice and contours gates); Expected: within C0's spread. The docs workflow's site e2e locally: `VOXSTRATA_VIEWER_SITE*` set to the downloaded stores, `npx playwright test e2e/site.spec.ts --project e2e`; Expected: PASS.
- [ ] **Step 5: Commit** `chore(docs): example stores written by voxstrata`; hand over for C4.

## PR S2: the contract packages and the release automation

### Task 7: One version and the release scripts

**Files:**
- Create: `scripts/release/cut.sh`, `scripts/release/versions.py`, `scripts/tests/test_release.py`
- Modify: `Cargo.toml` (`[workspace.package] version = "0.1.1"`), every `crates/*/Cargo.toml` (`version.workspace = true`), `crates/voxstrata-wasm/Cargo.toml` and `wasm/host/Cargo.toml` (`version = "0.1.1"`), `wasm/js/package.json` (`"version": "0.1.1"`), the three `Cargo.lock`, `docs/development.md` (a section "Releases": who cuts what, C13 and C15b need the user)

**Interfaces:**
- Produces: `python3 scripts/release/versions.py check <tag>` (exit 0 if `<tag>` is `v` plus the version of every file listed below, else 1 naming each disagreeing file); `python3 scripts/release/versions.py set <version>` (writes it into `Cargo.toml` `[workspace.package]`, `crates/voxstrata-wasm/Cargo.toml`, `wasm/host/Cargo.toml`, `wasm/js/package.json`, `crates/contracts/npm/package.json` when it exists, refuses a version not matching `^\d+\.\d+\.\d+(-rc\.\d+)?$`); `python3 scripts/release/versions.py npm-tag <version>` (prints `next` for a prerelease, `latest` otherwise); `scripts/release/cut.sh <version>` (on a clean `main` up to date with `origin/main`: `versions.py set`, `cargo update --workspace` for the three locks, `npm install --package-lock-only --ignore-scripts` in `wasm/js` and `crates/contracts/npm`, commit `release: v<version>`, annotated tag `v<version>`; never pushes; prints `git push origin main v<version>` for the controller).

- [ ] **Step 1: Write the failing tests:** `a_tag_unlike_the_workspace_version_is_refused` (Review Focus 4; a copy of the version files in a temporary tree with `0.1.1`: `check v0.1.2` exits 1 naming `Cargo.toml`; `check v0.1.1` exits 0); `set_writes_every_file` (`set 0.2.0-rc.1`: every file reads `0.2.0-rc.1`); `a_bad_version_is_refused` (`0.2`, `v0.2.0`, `0.2.0-beta` exit 1); `an_rc_goes_to_next_and_a_release_to_latest` (Review Focus 4); `cut_refuses_a_dirty_tree_or_another_branch` (a temporary repository: exit 2).
- [ ] **Step 2: Run** `uvx --with numpy --with matplotlib pytest -q scripts/tests/test_release.py`; Expected: FAIL.
- [ ] **Step 3: Implement** the scripts and the one version (the manifests, the locks).
- [ ] **Step 4: Run** the tests, `cargo metadata --format-version 1 --locked >/dev/null`, `python3 scripts/release/versions.py check v0.1.1`; Expected: PASS, exit 0.
- [ ] **Step 5: Commit** `chore(release): one version for the workspace and a script to cut releases`.

### Task 8: The golden stores

**Files:**
- Create: `testdata/golden/cases.json`, `testdata/golden/fem-2d-lobule.study.json`, `testdata/golden/fem-3d-lobule.study.json`, `testdata/golden/fem-vessels.study.json`, `testdata/golden/voxel-lobule.study.json`, `testdata/golden/voxel-vessels.study.json`, `testdata/golden/voxel-vessels.scene.json`, `scripts/contract/golden.sh`, `crates/contracts/tests/golden.rs`

**Interfaces:**
- Produces: `cases.json`: `[{ "name": string, "study": string, "args": string[], "formats": string[] }]` with, in this order:
  - `fem-2d-lobule`: `../studies/lobules/spt_quick.study.json`'s content with `time.end` 600 and `outputs` `[0, 300, 600]`, args `["--threads", "2"]`, formats `["result/4"]`;
  - `fem-3d-lobule`: `../studies/lobules3d/spt.study.json` with the three outputs `viewer/e2e/global-setup.ts` uses (`LOBULE3D_TIMES`), args `["--threads", "2"]`;
  - `fem-vessels`: `../studies/vessels/vessels_10.study.json` cut to two outputs, args `["--threads", "4"]`;
  - `voxel-lobule`: `../studies/lobules/spt_batched.study.json` cut to two outputs, args `["--engine", "voxel", "--voxel-um", "10", "--device", "cpu"]`, formats `["result/5"]`;
  - `voxel-vessels`: the scene and study `docs.yml` derives today (`vessels_10_ged_trees` at 1000 um, two levels, the MRI at level 1) cut to 60 s with outputs every 30 s, args `["--device", "cpu", "--threads", "4"]`, formats `["result/5"]`.
  Paths in the studies are relative to `testdata/golden/`.
- `scripts/contract/golden.sh <voxstrata binary> <out dir>`: runs every case into `<out>/<name>/` (`--out`), each with `HWLOC_COMPONENTS=-gl`, fails on a case over 4 MB (`du -sb`) or over 300 s; writes `<out>/manifest.json`: `{ "voxstrata": <version>, "commit": <12 hex>, "sbmlsim_core": <version>, "formats": [<every format, sorted, deduplicated, from the stores>], "cases": [{ "name", "study", "formats", "files": { <path relative to the case>: <sha256> } }] }` (version, commit and sbmlsim-core read from the first store's run record).
- `golden.rs`: `golden_stores_match_the_schemas`, reading `VOXSTRATA_GOLDEN_DIR` (returns at once when unset): for each case, the root attributes against `result-4.schema.json` (FEM) or the root's `voxstrata` against `result-5.schema.json` (voxel); the FEM group `run`'s attributes against `result-4-run.schema.json`; each voxel image group's `voxstrata` against `image-info.schema.json`; `summary.json` against `summary.schema.json` or `voxel-summary-2.schema.json`; and `manifest.json`'s formats equal to the union of the stores'.

- [ ] **Step 1: Write the failing test** `golden_stores_match_the_schemas` and a second, `a_store_with_a_slidesim_key_fails_the_check` (a copy of one case with its key renamed back: the check reports it, through the same validation function `validate_case(dir: &Path) -> Result<(), Vec<String>>`).
- [ ] **Step 2: Run** on hu-gpu `VOXSTRATA_GOLDEN_DIR=<empty dir> cargo nextest run -p contracts --test golden`; Expected: FAIL (no cases).
- [ ] **Step 3: Implement** the studies, `cases.json`, `golden.sh`, the test. If a case breaks the 4 MB or 300 s bound with the cuts above, stop and report the case and its size to the controller (a ruling is needed, not a silent change).
- [ ] **Step 4: Run** on hu-gpu `cargo build --release --locked -p voxstrata`, `scripts/contract/golden.sh target/release/voxstrata target/contract/golden`, `VOXSTRATA_GOLDEN_DIR=target/contract/golden cargo nextest run -p contracts --test golden`; Expected: 5 cases, PASS, `du -sb target/contract/golden` under 20 MB.
- [ ] **Step 5: Commit** `feat(contract): golden stores of every format the viewer reads`.

### Task 9: The package `@voxstrata/contract`

**Files:**
- Create: `crates/contracts/npm/package.json`, `crates/contracts/npm/package-lock.json` (by npm), `crates/contracts/npm/build.mjs`, `crates/contracts/npm/test/types.test-d.ts`, `crates/contracts/npm/tsconfig.json`, `crates/contracts/npm/README.md`, `scripts/contract/pack-contract.sh`
- Modify: `.gitignore` (`crates/contracts/npm/dist/`, `crates/contracts/npm/node_modules/`)

**Interfaces:**
- Consumes: `schemas/*.schema.json`; Task 8's golden directory and manifest; Task 7's `versions.py set` writes this `package.json`'s version.
- Produces: `package.json` `{ "name": "@voxstrata/contract", "version": <workspace version>, "license": "MIT", "type": "module", "exports": { ".": { "types": "./dist/index.d.ts", "default": "./dist/index.js" }, "./schemas/*": "./schemas/*", "./golden/*": "./golden/*", "./manifest.json": "./golden/manifest.json" }, "files": ["dist", "schemas", "golden"], "repository": "github:matthiaskoenig/voxstrata" }`, devDependencies `json-schema-to-typescript` and `typescript` pinned exactly.
- `node build.mjs <schemas dir> <out dir>`: one `dist/types/<stem>.d.ts` per schema (`compile` of json-schema-to-typescript, `additionalProperties: false`, banner `generated from <file> by build.mjs`), `dist/index.d.ts` re-exporting them, and `dist/index.js` with `dist/index.d.ts` declaring the format constants, each the `const` of its schema's `version` or `contract` property: `RESULT_FEM` (`'result/4'`), `RESULT_VOXEL` (`'result/5'`), `SCENE` (`'scene/1'`), `STUDY` (`'study/1'`), `POLYGONS` (`'polygons/1'`), `VOXEL_SUMMARY` (`'voxel-summary/2'`), and `FORMATS` (the array of them). The root type names are the schemas' titles: `ResultMeta`, `RunInfo`, `VoxelResultMeta`, `ImageInfo` (the image info schema's title), `Scene`, `Study`, `Summary`, `VoxelSummary`.
- `scripts/contract/pack-contract.sh <golden dir> <out dir>`: stages `schemas/`, `golden/` (the directory with its manifest) and `dist/` (built) into a temporary copy of `crates/contracts/npm/`, `npm pack --pack-destination <out>`, fails if the tarball is over 20 MB; prints the tarball's path.

- [ ] **Step 1: Write the failing type test** `types.test-d.ts` (compiled by `tsc --noEmit`): `const meta: VoxelResultMeta = {...}` built from `golden/voxel-vessels/result.zarr/zarr.json`'s `voxstrata` (imported as JSON) compiles; `const v: typeof RESULT_VOXEL = 'result/5'` compiles and `// @ts-expect-error` on `'result/3'`; the same for `RESULT_FEM` and `'result/2'`; `FORMATS satisfies readonly string[]` compiles; and `pack-contract.sh` checks with Node that every format of `manifest.json` is in `FORMATS` (exit 1 naming the missing one).
- [ ] **Step 2: Run** `npm ci --prefix crates/contracts/npm && npx --prefix crates/contracts/npm tsc --noEmit -p crates/contracts/npm`; Expected: FAIL (no `dist`).
- [ ] **Step 3: Implement** `build.mjs` and `pack-contract.sh`.
- [ ] **Step 4: Run** on hu-gpu `scripts/contract/pack-contract.sh target/contract/golden target/packages`, then `tar -tzf target/packages/voxstrata-contract-0.1.1.tgz | grep -c golden/` (at least 5 cases' files) and the type test; Expected: PASS, the tarball under 20 MB.
- [ ] **Step 5: Commit** `feat(contract): the package @voxstrata/contract with types, schemas and golden stores`.

### Task 10: The package `@voxstrata/wasm`

**Files:**
- Create: `scripts/contract/pack-wasm.sh`, `wasm/js/test/packed.test.mjs`
- Modify: `wasm/js/package.json` (`"name": "@voxstrata/wasm"`, `"private"` removed, `"files"`, `"exports"` adding `./voxstrata.wasm`, `./artifacts.env`, `./sbmlsim-core/*`, `./live/*`, `"repository"`), `wasm/js/test/artifacts.mjs` (reads `artifacts.env` beside the package when the build's is absent), `.gitignore`
- Test: `wasm/js/test/packed.test.mjs`

**Interfaces:**
- Consumes: `target/wasm/voxstrata.wasm`, `target/wasm/artifacts.env`, `deps/install/sbmlsim-js/{compiler,mathlib}.wasm`, `wasm/js/sbmlsim-core/{compile,kernel}.mjs` (what `scripts/wasm/build.sh` makes); the live inputs `testdata/studies/lobules3d/{slab_h75,slab}.scene.json`, `viewer/src/live/demo.study.json`, `testdata/models/spt_liver_cell.xml`.
- Produces: `scripts/contract/pack-wasm.sh <out dir>`: stages `voxstrata.mjs`, `voxstrata.d.ts`, `pool.mjs`, `kernel-worker.mjs`, `voxstrata.wasm`, `artifacts.env`, `sbmlsim-core/{compile.mjs,kernel.mjs,compiler.wasm,mathlib.wasm}`, `live/{slab_h75.scene.json,slab.scene.json,demo.study.json,spt_liver_cell.xml}`, `package.json`, `README.md`, `LICENSE` into a temporary directory, `npm pack --pack-destination <out>`; prints the path. The live inputs' paths in the package are those names, the viewer imports them as `@voxstrata/wasm/live/<name>`.
- `packed.test.mjs` (`node --test`, given `VOXSTRATA_WASM_TGZ`): installs the tarball into a temporary project (`npm install <tgz>`), imports `@voxstrata/wasm`, compiles `live/spt_liver_cell.xml` with `sbmlsim-core/compile.mjs`, runs `createSimulation` on `live/slab.scene.json` for two steps, asserts finite values; test name `the_packed_wasm_runs_a_live_slab`.

- [ ] **Step 1: Write the failing test** `the_packed_wasm_runs_a_live_slab`.
- [ ] **Step 2: Run** on hu-gpu (wasi build present) `VOXSTRATA_WASM_TGZ=<none> node --test wasm/js/test/packed.test.mjs`; Expected: FAIL.
- [ ] **Step 3: Implement** `pack-wasm.sh` and the package manifest; `npm test --prefix wasm/js` keeps its two existing files and does not include `packed.test.mjs` (run by the contract job).
- [ ] **Step 4: Run** `bash scripts/wasm/build.sh`, `scripts/contract/pack-wasm.sh target/packages`, `VOXSTRATA_WASM_TGZ=target/packages/voxstrata-wasm-0.1.1.tgz node --test wasm/js/test/packed.test.mjs`, `npm test --prefix wasm/js`, `npm run typecheck --prefix wasm/js`; Expected: PASS.
- [ ] **Step 5: Commit** `feat(wasm): the package @voxstrata/wasm with the live runs' inputs`.

### Task 11: CI and the release workflow

**Files:**
- Create: `.github/workflows/packages.yml` (reusable, `on: workflow_call`), `.github/workflows/release.yml`, `scripts/contract/build.sh`
- Modify: `.github/workflows/ci.yml` (job `contract` calling `packages.yml`), `.github/workflows/docs.yml` (its `release` job goes: the lobule bundle moves to the viewer), `scripts/check.sh` (full mode: a step `contract` running `scripts/contract/build.sh`), `docs/contracts.md` (a section "The packages": names, contents, versioning, how to consume them), `docs/development.md`

**Interfaces:**
- Consumes: Tasks 7-10's scripts.
- Produces: `scripts/contract/build.sh <voxstrata binary> <out dir>`: checks `schemas/` is current (`write-schemas`, then `git diff --exit-code schemas`), `golden.sh`, the golden test with `VOXSTRATA_GOLDEN_DIR`, `pack-contract.sh`, the type test, `pack-wasm.sh` and `packed.test.mjs` when the wasm build exists (else says it skipped them; CI always has it); `<out>/packages/*.tgz`.
- `packages.yml`: inputs none; one job on `ubuntu-24.04` with the setup steps of `ci.yml`'s jobs `check` (native deps) and `wasm` (wasi deps, sbmlsim-core cache), `cargo build --release --locked -p voxstrata`, `scripts/wasm/build.sh`, `scripts/contract/build.sh`; uploads the artifact `packages` (the two tarballs).
- `release.yml`: `on: push: tags: ['v*']`; job `versions` (`versions.py check ${{ github.ref_name }}`); job `packages` (`uses: ./.github/workflows/packages.yml`); job `showcase` (today's `docs.yml` `example` runs of the 2D example, the 3D example with `mpiexec -n 2`, the voxel example; packs `voxstrata-showcase-<version>.tar` with a `manifest.json` naming each store, its study and its format, and its sha256); job `release` (`needs` all; `softprops/action-gh-release` pinned as in `docs.yml`; `prerelease: ${{ contains(github.ref_name, '-rc.') }}`; assets the two tarballs, the showcase archive, each with a `.sha256`); job `npm` (`needs: release`; `permissions: id-token: write, contents: read`; Node 24; `npm publish <tgz> --access public --provenance --tag "$(python3 scripts/release/versions.py npm-tag <version>)"` for both tarballs).
- `ci.yml`'s `contract` job runs on every PR and on main.

- [ ] **Step 1: Run** `uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 actionlint` before the change; Expected: PASS (the baseline).
- [ ] **Step 2: Implement** the workflows, `build.sh`, the check step and the docs.
- [ ] **Step 3: Run** `actionlint` again and the `workflow lint` step of `check.sh`; Expected: PASS. Run on hu-gpu `scripts/contract/build.sh target/release/voxstrata target/contract`; Expected: two tarballs, every step PASS.
- [ ] **Step 4: Run** V2: `remote-check.sh <worktree>` (full); Expected: `all checks passed`, counts as after S1 plus the new tests.
- [ ] **Step 5: Commit** `ci: the contract packages on every PR and their release on a tag`; hand over for C7, C8, C9.

## Viewer bootstrap (local until C10)

### Task 12: The extraction

**Files:**
- Create: `/datam2/workspaces/voxstrata-viewer/` (a fresh clone of `origin/main` after C7, filtered)

**Interfaces:**
- Consumes: main after C7 (renamed, with the packages), the rc of C9.
- Produces: a repository whose root is the former `viewer/`, with `docs/viewer.md`, `docs/viewer/`, `docs/demo.md`, `docs/demo/`, `docs/results/2026-12-lobule-3d-viewer.md`, `docs/results/2026-12-viewer-3d-benchmark.md`, `scripts/viewer/`, `scripts/wasm/bundle.sh`, `docs/superpowers/specs/*viewer*`, `docs/superpowers/plans/*viewer*` kept at their paths, and `main` its only branch (plus any viewer branch the controller names at the time, rebased onto the renamed main first).

- [ ] **Step 1: Run** in a `mktemp -d /datam2/tmp/agent.XXXXXXXX` directory: `git clone --branch main https://github.com/matthiaskoenig/voxstrata.git voxstrata-viewer` (read only), then `uvx --from git-filter-repo==2.47.0 git-filter-repo --path viewer/ --path docs/viewer.md --path docs/viewer/ --path docs/demo.md --path docs/demo/ --path docs/results/2026-12-lobule-3d-viewer.md --path docs/results/2026-12-viewer-3d-benchmark.md --path scripts/viewer/ --path scripts/wasm/bundle.sh --path-glob 'docs/superpowers/specs/*viewer*' --path-glob 'docs/superpowers/plans/*viewer*' --path-rename viewer/: --replace-message <file>` with the file's one line `regex:\(#(\d+)\)==>(matthiaskoenig/voxstrata#\1)`; move the result to `/datam2/workspaces/voxstrata-viewer`; `git remote remove origin` if filter-repo left one.
- [ ] **Step 2: Verify** against a second, unfiltered clone `<ref>` of the same main: `git -C <ref> rev-parse main:viewer` equals the tree of the extraction's root restricted to the package (`git ls-tree` of the root minus `docs` and `scripts`, compared file by file with `git -C <ref> ls-tree -r main viewer/` with the prefix stripped: no differences); `git rev-list --count HEAD` equals `git -C <ref> rev-list --count main -- <the kept paths>`; `git log --format=%s | grep -c 'matthiaskoenig/voxstrata#'` is the number of squashed PR subjects kept. Expected: all equal.
- [ ] **Step 3: Record** the three numbers in a note for the controller (no commit: the history is the deliverable).

### Task 13: The layout of the viewer repository

**Files:**
- Create: `README.md`, `LICENSE` (MIT, from the simulator), `zensical.toml`, `.gitignore`, `docs/index.md` (from `docs/viewer.md`, moved with `git mv`), `docs/showcase/` (from `docs/viewer/` and `docs/demo/`, moved), `scripts/bundle.sh` (from `scripts/viewer/bundle.sh` and `scripts/wasm/bundle.sh`, one script)
- Modify: `package.json` (`"name": "@voxstrata/viewer"`, `"private": true`, `"description"` without slidesim, `"repository": "github:matthiaskoenig/voxstrata-viewer"`, devDependency `"@voxstrata/contract": "0.2.0-rc.1"` and dependency `"@voxstrata/wasm": "0.2.0-rc.1"`, both exact), `package-lock.json` (by npm), `eslint.config.js` and `.prettierignore` (the new top level: `docs/`, `site/`), `vite.config.ts` (paths that went up to `../docs`), every link in the moved docs

**Interfaces:**
- Produces: the site `zensical.toml` (`site_name = "voxstrata-viewer"`, `site_url = "https://matthiaskoenig.github.io/voxstrata-viewer/"`, `repo_url = "https://github.com/matthiaskoenig/voxstrata-viewer"`, nav: Overview `index.md`, Showcase (the 2D app, the 3D app, vessels, voxel, the live lobule demo), the two reports, Development); `scripts/bundle.sh <site dir> <page> [<name>=<result.zarr> ...]` with the pages of `docs/showcase/` and the wasm from `node_modules/@voxstrata/wasm`.

- [ ] **Step 1: Run** `npm install --package-lock-only --ignore-scripts` after the `package.json` change, then on hu-gpu (README-viewer, a copy `repo-viewer/` beside `repo/`) `npm ci`, `npm run lint`, `npm run typecheck`; Expected: PASS.
- [ ] **Step 2: Run** `uvx --from zensical==0.1.3 zensical build --clean --strict`; Expected: PASS.
- [ ] **Step 3: Run** `npm test` (the tests that used the native binary are skipped: `existsSync` of `target/release/...` is false); Expected: PASS, count as C0's minus those skipped.
- [ ] **Step 4: Commit** `chore: the viewer on its own: layout, site and the pinned packages`.

### Task 14: The readers against the golden stores

**Files:**
- Create: `test/golden.ts` (helpers), `test/contract.test.ts`, `test/contract-types.test.ts`, `e2e/golden.ts`
- Modify: `e2e/global-setup.ts` (copies `fem-2d-lobule` and `fem-3d-lobule` from the package into a temporary directory, sets `LOBULE_RUN_ENV`, `LOBULE3D_RUN_ENV`; the binary, `SLIDESIM`/`REPO` and `VOXSTRATA_VIEWER_NO_RUNS`'s meaning "no runs" go: the stores always exist), `test/zarr-source.test.ts` and `test/zarr-info.test.ts` (the `skipIf(!existsSync(...))` tests read `fem-2d-lobule` instead of running the binary; renamed `zarr_source_matches_the_golden_store`, `zarr_source_reads_the_groups_of_the_golden_store`), `src/source/open.ts` (`export const FORMATS_READ = ['result/4', 'result/5'] as const`), `package.json` (`e2e:perf` without `VOXSTRATA_VIEWER_NO_RUNS`)

**Interfaces:**
- Consumes: `@voxstrata/contract` (`FORMATS`, `RESULT_FEM`, `RESULT_VOXEL`, the types, `golden/manifest.json`, `golden/<case>/`).
- Produces: `goldenDir(name: 'fem-2d-lobule' | 'fem-3d-lobule' | 'fem-vessels' | 'voxel-lobule' | 'voxel-vessels'): string` (an absolute path in `node_modules`, via `import.meta.resolve('@voxstrata/contract/golden/' + name)`) in `test/golden.ts` and `e2e/golden.ts`; `copyGolden(name, into: string): Promise<string>` (a writable copy for tests that change it).

- [ ] **Step 1: Write the failing tests** in `contract.test.ts`, each over `scripts/serve.ts` as the existing source tests serve stores: `every_golden_case_opens_with_its_reader` (for each case of the manifest, `openResult` resolves with `kind` `'store'` for `result/4` and `'voxel'` for `result/5`, `times.length` equal to the case's outputs, `layers().length > 0`); `the_formats_read_equal_the_pinned_contract` (Review Focus 5: `[...FORMATS_READ].sort()` equals the manifest's `result/*` formats, and `RESULT_FEM`, `RESULT_VOXEL` are in `FORMATS_READ`); `a_golden_store_with_a_renamed_key_is_refused` (Review Focus 5: `copyGolden('voxel-vessels')` with its root's `voxstrata` renamed `other`: `openResult` rejects naming the root); `a_golden_fem_store_with_another_version_is_refused` (`version` set to `result/9`: rejects naming `result/9`); `the_vessel_case_draws_its_trees` (`fem-vessels`: the source's vessel layers are present); `the_voxel_lobule_has_its_tags` (`voxel-lobule`: the tags the store names are offered). In `contract-types.test.ts` (vitest `expectTypeOf`): `the_run_record_type_agrees_with_the_contract` (the viewer's `RunInfo` in `src/source/types.ts` and the contract's `RunInfo` are mutually assignable on the fields the viewer reads, listed in the test); `the_voxel_meta_type_agrees_with_the_contract` (the same for `VoxelMeta`'s root fields and `VoxelResultMeta`).
- [ ] **Step 2: Run** on hu-gpu `npm test -- contract contract-types zarr-source zarr-info`; Expected: FAIL.
- [ ] **Step 3: Implement** the helpers, `FORMATS_READ`, the global setup and the two moved tests; where a type test finds a field that disagrees, fix the reader's type (the contract is the truth).
- [ ] **Step 4: Run** `npm run lint && npm run typecheck && npm test`, then `run-e2e.sh 5226` in `repo-viewer/` with no native binary anywhere in the tree or on `PATH`; Expected: PASS, the e2e specs that needed the binary's stores now run (count: C0's).
- [ ] **Step 5: Commit** `test: the readers against the golden stores of the pinned contract`.

### Task 15: The live runs and the showcase on the packages

**Files:**
- Create: `showcase.lock.json`, `scripts/showcase.mjs`, `test/showcase-lock.test.ts`
- Modify: `e2e/live-site.ts` (`BROWSER_BUILD` from `node_modules/@voxstrata/wasm`; `bundleSite` runs `scripts/bundle.sh`; `HAS_BROWSER_BUILD` is always true and goes with its `skip`s), `src/live/study.ts` (`SLABS` built from `@voxstrata/wasm/live/slab_h75.scene.json` and `slab.scene.json`, imported as JSON; `DEMO_STUDY` from `live/demo.study.json`), `src/live/run.ts` (the bundle's names `voxstrata.mjs`), `e2e/site.spec.ts` (with no `VOXSTRATA_VIEWER_SITE*` set it uses the golden stores: `fem-2d-lobule` for the 2D app, `fem-3d-lobule` for the 3D app, `fem-vessels` for vessels, `voxel-vessels` for voxel), `scripts/bundle.sh`
- Delete: `test/live-study.test.ts`, `src/live/demo.study.json`

**Interfaces:**
- Consumes: `@voxstrata/wasm` (Task 10's layout), Task 14's `goldenDir`.
- Produces: `showcase.lock.json`: `{ "voxstrata": "0.2.0-rc.1", "stores": [{ "page": "app" | "app3d" | "vessels" | "voxel", "name": string, "url": string, "sha256": string, "format": "result/4" | "result/5" }] }` (the 2D, 3D and voxel examples from the release's `voxstrata-showcase-<version>.tar`, the vessels and the two bile runs from C3's prereleases); `node scripts/showcase.mjs <out dir>`: downloads each, checks its sha256 (fails naming the store), unpacks to `<out>/<page>/<name>/result.zarr`, checks the root's format equals the lock's.

- [ ] **Step 1: Write the failing test** `showcase-lock.test.ts`: `every_showcase_store_is_in_a_format_the_viewer_reads` (each lock entry's `format` is in `FORMATS_READ`); `the_lock_names_the_pinned_simulator` (`voxstrata` equals the version of `@voxstrata/wasm` in `package.json`); `every_page_has_a_store` (pages `app`, `app3d`, `vessels`, `voxel` each at least one).
- [ ] **Step 2: Run** `npm test -- showcase-lock`; Expected: FAIL.
- [ ] **Step 3: Implement** the lock, `showcase.mjs`, the live inputs from the package, the bundle and the site e2e on the golden stores.
- [ ] **Step 4: Run** on hu-gpu `npm run lint && npm run typecheck && npm test`, `npx playwright test e2e/live.spec.ts e2e/info-live.spec.ts e2e/flow2d.spec.ts e2e/site.spec.ts --project e2e --workers=2`, then `node scripts/showcase.mjs <tmp>` and the site e2e with `VOXSTRATA_VIEWER_SITE*` pointing at the downloaded stores; Expected: PASS. Then the showcase pages in Chrome (chrome-devtools-axi) against C0's screenshots; Expected: no difference but the renamed element.
- [ ] **Step 5: Commit** `feat: the live runs and the showcase on the simulator's packages`.

### Task 16: The viewer's CI and release automation

**Files:**
- Create: `.github/workflows/ci.yml`, `.github/workflows/docs.yml`, `.github/workflows/release.yml`, `.github/dependabot.yml`, `scripts/release/cut.sh`, `test/release.test.ts`
- Modify: `docs/development.md` (CI, releases, the hu-gpu environment), `README.md`

**Interfaces:**
- Produces: `ci.yml` (on PRs and main: `npm ci`, lint, typecheck, `npm test`, `npx playwright install --with-deps chromium`, `npm run e2e` on SwiftShader, uploading the results on failure, as the simulator's viewer job did); `docs.yml` (on main and PRs: `zensical build --strict`, `node scripts/showcase.mjs`, `scripts/bundle.sh` per page, the site e2e on the downloaded stores, deploy with `actions/deploy-pages` on main only); `release.yml` (tags `v*`: `cut.sh`'s version check, the bundle of the live demo with `scripts/bundle.sh`, packed as `voxstrata-lobule-<tag>.tar.gz` unpacking into `voxstrata/` with `versions.json` `{ "voxstrata-viewer": <version>, "voxstrata": <the pinned @voxstrata/wasm version> }`, its `.sha256`, `tar -tzf | sort | head -40` listed, attached by `softprops/action-gh-release` pinned as in the simulator, `prerelease` for `-rc.`); `dependabot.yml` (npm, daily, a group `voxstrata` for `@voxstrata/*` including prereleases, other dependencies weekly); `scripts/release/cut.sh <version>` (as the simulator's: `package.json` version, lock, commit `release: v<version>`, annotated tag, never pushes, prints the push command); `test/release.test.ts` `cut_refuses_a_version_unlike_semver` and `the_bundle_lists_its_versions` (the packing function exported from `scripts/release/pack.mjs` writes `versions.json` with both keys).
- [ ] **Step 1: Write the failing tests** of `release.test.ts`.
- [ ] **Step 2: Run** `npm test -- release`; Expected: FAIL.
- [ ] **Step 3: Implement** the workflows, `cut.sh`, `scripts/release/pack.mjs`, Dependabot.
- [ ] **Step 4: Run** `uvx --from actionlint-py==1.7.12.25 --with shellcheck-py==0.11.0.1 actionlint`, `npm test`, and V3 on hu-gpu in `repo-viewer/`: lint, typecheck, unit, `run-e2e.sh`, the FEM timing gates (`run-perf.sh` with `VOXSTRATA_PERF_LOBULES7` at Task 6's store); Expected: PASS, gates within C0's spread (the voxel gates wait for viewer-one PR 7: say so in the note).
- [ ] **Step 5: Commit** `ci: tests, the site and the lobule bundle of the viewer`; hand over for C10, C11.

## PR S3: the viewer leaves the simulator

### Task 17: Remove the viewer

**Files:**
- Delete: `viewer/`, `docs/viewer.md`, `docs/viewer/`, `docs/demo.md`, `docs/demo/`, `docs/results/2026-12-lobule-3d-viewer.md`, `docs/results/2026-12-viewer-3d-benchmark.md`, `scripts/viewer/`, `scripts/wasm/bundle.sh`
- Modify: `scripts/check.sh` (the viewer steps of `--fast` and the full mode go), `.github/workflows/ci.yml` (job `viewer` goes; job `wasm` loses the bundle and the Playwright e2e; a job `canary`, `continue-on-error: true`, not required: checks out `matthiaskoenig/voxstrata-viewer` at main, `npm ci`, installs the `packages` artifact's two tarballs with `npm install --no-save`, runs `npm test`), `.github/workflows/docs.yml` (jobs `bundle` and `example` go; `docs` builds the site only), `zensical.toml` (nav: Viewer and Lobule demo become links `https://matthiaskoenig.github.io/voxstrata-viewer/` and `.../voxstrata-viewer/showcase/lobule/`; the two reports go from Results), `.gitignore` (viewer entries)

**Interfaces:**
- Consumes: Task 11's `packages` artifact (the canary).

- [ ] **Step 1: Run** `git rm -r` of the deletions and the edits.
- [ ] **Step 2: Run** `rg -n 'viewer/|docs/viewer|docs/demo|scripts/viewer|wasm/bundle' --glob '!docs/superpowers/**' --glob '!docs/results/**/*.json'`; Expected: only links to the viewer's site and mentions in prose of the other repository.
- [ ] **Step 3: Run** `zensical build --clean --strict`, `actionlint`, `remote-check.sh <worktree> --fast`; Expected: PASS.
- [ ] **Step 4: Commit** `chore: the viewer moves to voxstrata-viewer`.

### Task 18: The simulator's site and README without the viewer

**Files:**
- Modify: `README.md` (Voxstrata: what it is, the CLI, the packages, the viewer's repository and site), `docs/index.md`, `docs/examples.md`, `docs/methods/voxel/store.md`, `docs/development.md` (links into viewer pages become links to the viewer's site; the development of the viewer is in its repository), `docs/contracts.md` (consuming the packages, a short example: pin, import `RESULT_VOXEL`, open `golden/<case>`), `zensical.toml` (`site_description` without the viewer's claims)

- [ ] **Step 1: Run** `uvx --from zensical==0.1.3 zensical build --clean --strict` and `rg -n 'matthiaskoenig.github.io/voxstrata/viewer|matthiaskoenig.github.io/voxstrata/demo' docs README.md`; Expected: PASS, no matches.
- [ ] **Step 2: Run** V4: `remote-check.sh <worktree>` (full); Expected: `all checks passed`, the test count equal to S2's minus exactly the viewer's.
- [ ] **Step 3: Commit** `docs: the simulator's site and README after the split`; hand over for C12.

## After the split

### Task 19: tui-lobule takes the viewer's bundle

**Files (in `/datam2/workspaces/tui-lobule`, a branch `chore/voxstrata-viewer`):**
- Modify: `package.json` (`"slidesim": "v0.1.1"` becomes `"voxstrata-viewer": "v0.1.0"`, descriptions), `scripts/assets.mjs` (`REPOSITORY = "matthiaskoenig/voxstrata-viewer"`, archive `voxstrata-lobule-<version>.tar.gz`, folder `assets/voxstrata/`), `packages/lobule-table/src/viewer.ts` and `src/app.ts` and `src/roles.ts` (`<voxstrata-viewer>`), `apps/table/index.html`, `apps/table/vite.config.ts`, `docs/development.md`, `docs/index.md`, `README.md`, `AGENTS.md` (the names)
- Test: `test/assets.test.ts`

**Interfaces:**
- Consumes: the viewer's `v0.1.0` release (C15b).

- [ ] **Step 1: Update** `test/assets.test.ts`'s expectations to the new archive, folder and element; run `npm test`; Expected: FAIL.
- [ ] **Step 2: Implement** the move; `npm run assets:released` and `node scripts/assets.mjs --version v0.1.0`.
- [ ] **Step 3: Run** `npm test`, the app on its dev server with the bundle, looked at in Chrome; Expected: PASS, the lobule drawn as before.
- [ ] **Step 4: Commit** `chore: the lobule from voxstrata-viewer's release`; hand over for C17.

### Task 20: The rename tooling goes (PR S4)

**Files:**
- Delete: `scripts/rename/`, `scripts/tests/test_rename_voxstrata.py`, `scripts/tests/test_rename_cross.py`
- Modify: `scripts/check.sh`, `.github/workflows/ci.yml` (the `rename check` step goes); the `voxstrata-rename: keep` markers stay as comments where the old literals remain (reworded to `// the names before the rename`)

- [ ] **Step 1: Run** for each branch of "Branches in flight" `git merge-base --is-ancestor voxstrata/squash <branch>` (or the branch is merged or deleted); Expected: true for all; else stop.
- [ ] **Step 2: Delete** and edit; `rg -n 'voxstrata-rename|rename/voxstrata' --glob '!docs/superpowers/**'`; Expected: no matches.
- [ ] **Step 3: Run** `remote-check.sh <worktree> --fast`; Expected: PASS.
- [ ] **Step 4: Commit** `chore: the rename tooling goes, every branch has crossed`; hand over for C20.

---

## Self-review

1. **Spec coverage.** Intent and goals 1-6: Tasks 3-5 (names, keys, formats), 8-11 (contract), 12-16 (viewer repository, pins, golden tests, no binary), 15 and 17-18 (docs follow code), Tasks 4-5 (no compatibility), V1-V4 in Tasks 6, 11, 16, 18 (nothing breaks). The inventory: every row maps to Task 1's mapping or skip list, Task 3's moves, or Task 13 (the viewer's package). The contract packages, versioning and CI: Tasks 7, 9, 10, 11. Extraction: Task 12. CI per repository: Tasks 11, 16, 17. Sites and redirects: Tasks 13, 18, C5, C16. Releases and who cuts them: Task 7, Task 16, C9, C13, C15. tui-lobule: Task 19, C17. slideviz: C18. Order of steps and branches: the controller table and "Branches in flight", Task 2. The reference runs: viewer-one PR 7 (decision 5), the FEM gate store in Task 6.
2. **Step scan.** Every test step names its tests and assertions; every code step its file and interface; Task 12 is commands, Task 17 deletions with a grep. The one fork left to the implementer (a golden case over budget) is a stop and a report, not a choice.
3. **Type consistency.** `PRE_VOXSTRATA_REFUSED` (Rust, Task 4; TS, Task 5), `RESULT_VOXEL_CONTRACT`/`VoxelResultMeta` (Task 1 mapping, Task 4, Task 9's titles), `RESULT_FEM`/`RESULT_VOXEL`/`FORMATS` (Task 9, used in Tasks 14-15), `FORMATS_READ` (Task 14, used in 15), `goldenDir`/`copyGolden` (Task 14, used in 15), `versions.py` subcommands (Task 7, used in 11 and 16), `VOXSTRATA_GOLDEN_DIR` (Tasks 8, 11), `VOXSTRATA_WASM_TGZ` (Tasks 10, 11) agree.
4. **Review Focus.** Five lines, each with its test in the owning task (Tasks 2, 1, 4-5, 7, 14).
5. **Proportion.** The plan (about 470 lines) is shorter than the spec (about 540), mostly the controller table, the interfaces and test names; no task carries a body the signatures determine.

## Pre-flight check

**Tasks that share files or interfaces:**

| Tasks | Shared | How they stay apart |
|---|---|---|
| 1, 2 | `voxstrata.py`'s CLI | Task 2 calls it as Task 1 defines it; Task 2's tests build their own repositories |
| 1, 3 | `voxstrata.py`, its skip list | Task 3 only runs it; a file it must skip that Task 3 finds goes back to Task 1 (a new test), not a hand edit |
| 3, 4 | `crates/contracts/src/result.rs`, `result_voxel.rs`, `crates/voxel/src/store/mod.rs` | Task 3 renames mechanically, Task 4 adds the refusals on marked lines |
| 3, 5 | `viewer/src/source/open.ts`, `zarr.ts`, `viewer/voxel/store/meta.ts` | as 3, 4 |
| 3, 6, 11, 17 | `.github/workflows/docs.yml`, `ci.yml`, `scripts/check.sh` | in order: rename and the rename check (3), pins (6), packages and the release job's removal (11), the viewer's jobs and steps out (17) |
| 3, 20 | the `rename check` step | Task 20 removes what Task 3 added |
| 7, 9, 10 | `versions.py set` writes `wasm/js/package.json` and `crates/contracts/npm/package.json` | Task 7 writes the npm file only when it exists; Task 9 creates it at the workspace version |
| 7, 11, 16 | `versions.py check`, `npm-tag`; `cut.sh` | Task 11's and 16's workflows call Task 7's interface (the viewer has its own `cut.sh`) |
| 8, 9, 11 | the golden directory and `manifest.json` | Task 8 defines the layout; 9 packs it; 11 runs both |
| 10, 15 | `@voxstrata/wasm`'s file names and `live/` | Task 10 defines them; Task 15 imports them |
| 9, 14, 15 | `@voxstrata/contract`'s exports | Task 9 defines; 14 and 15 consume |
| 13, 14, 15, 16 | the viewer's `package.json` | 13 pins the packages; 14 the `e2e:perf` script; 15 nothing in it; 16 nothing in it (its own `scripts/release/`) |
| 14, 15 | `e2e/golden.ts`, `site.spec.ts` | 14 creates the helper; 15 uses it in `site.spec.ts` only |
| 17, 18 | `zensical.toml`, docs links | 17 keeps the build green by changing the nav; 18 rewrites prose and links |

**Each task's tests need only earlier tasks (and controller steps before it):**

| Task | Its tests need | Earlier? |
|---|---|---|
| 1 | nothing | yes |
| 2 | Task 1 | yes |
| 3 | Task 1 | yes |
| 4 | Task 3 (names) | yes |
| 5 | Task 3 (names, fixtures) | yes |
| 6 | Tasks 3-5 (the binary), C19 (remote variables, before its runs), C2, C3 (uploads, before its V1 step 4) | yes |
| 7 | nothing (temporary trees) | yes |
| 8 | Tasks 3-4 (`voxstrata`, `result/4`, `result/5`) | yes |
| 9 | Task 8 (golden), Task 7 (version) | yes |
| 10 | Task 3 (`voxstrata.wasm`), Task 7 | yes |
| 11 | Tasks 7-10 | yes |
| 12 | C7 (main with S1, S2) | yes |
| 13 | Task 12, C9 (the rc on npm) | yes |
| 14 | Task 13, Task 9's package (via C9) | yes |
| 15 | Tasks 13-14, Task 10's package and Task 11's showcase archive (via C9), C3 | yes |
| 16 | Tasks 13-15 | yes |
| 17 | Task 11 (canary artifact), C10 (the viewer repository exists for the canary) | yes |
| 18 | Task 17 | yes |
| 19 | C15b (the viewer's `v0.1.0`) | yes |
| 20 | Tasks 1-3, every crossing (C6) | yes |
