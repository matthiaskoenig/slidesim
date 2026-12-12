#!/usr/bin/env bash
# Carries a branch across the slidesim to voxstrata rename (the split plan, Task 2).
#
# Usage: bash <renamed main>/scripts/rename/cross.sh [--squash] <branch>
#
# Run it in the branch's worktree, with <branch> checked out and a clean tree (untracked files
# count: they would stay behind at the old paths), from a checkout of the renamed main (the
# branch's own tree has no such script before it crosses). It needs the local tags of C4:
# voxstrata/base (the main the rename was built on), voxstrata/moves (its pure-move commit) and
# voxstrata/squash (the rename squash-merged on main). Its rename script is the voxstrata.py
# beside it, copied away at the start.
#
# 1. Refuses (exit 2): a dirty tree ("commit or stash first"), another branch checked out, a
#    rebase or merge in progress, a missing tag, a branch which already holds voxstrata/squash
#    or voxstrata/moves or forks from main after voxstrata/base, an existing backup branch.
# 2. Makes backup/<branch>-pre-voxstrata at the branch's tip.
# 3. With --squash: the branch's commits since its merge base with voxstrata/base become one
#    commit with the first one's subject.
# 4. Hop 1, `git rebase voxstrata/base`: the branch up to date with the main before the rename.
#    On a conflict the branch goes back to its old tip, the backup branch goes, and it exits 1:
#    resolve that rebase by hand, then run it again.
# 5. Hop 2, `git -c merge.directoryRenames=true rebase --onto voxstrata/moves voxstrata/base`:
#    only pure moves lie between, so edits follow the moved files and files added in a moved
#    directory land in the new one (see 7). A conflict (a moved file the branch deleted) takes the
#    branch's side; if the hop still stops, the branch goes back as in hop 1.
# 6. Hop 3, `git rebase --onto voxstrata/squash voxstrata/moves`: only content changes lie
#    between. Each conflicted file takes the branch's side, renamed: the three versions of the
#    file (the common base, main's and the branch's) pass the rename script, are merged again
#    with every conflicting hunk taken from the branch (`git merge-file --theirs`), and the
#    result is added; main's other changes in that file stay. A file the branch deleted is
#    deleted; a binary file, a link, or a file added or deleted on one side only is the
#    branch's version (`git checkout --theirs`), renamed. A commit which ends empty is skipped.
#    If it stops otherwise, the rebase is left in progress and it exits 1.
# 7. Files the branch added in a new subdirectory of a moved directory, which git's directory
#    rename detection leaves at the old path, move to the new one; then the rename script over
#    the tree. What these changed (paths and names the branch added) is one commit
#    "chore: voxstrata names".
# 8. `voxstrata.py --check`: exit 0 when it passes, 1 otherwise (the branch crossed, for the
#    session to finish).
#
# Every rebase runs with git's defaults pinned (merge backend, rename detection, no rerere, no
# update-refs, so the backup branch never moves) and the script's commits are made without
# hooks, so the outcome depends on the commits alone. It prints each step and its result.
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -euo pipefail

export GIT_LITERAL_PATHSPECS=1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

BASE=voxstrata/base
MOVES=voxstrata/moves
SQUASH=voxstrata/squash

say() { printf '%s\n' "$*"; }
refuse() {
    printf 'cross.sh: %s\n' "$*" >&2
    exit 2
}
usage() { refuse "usage: cross.sh [--squash] <branch>"; }

# The flags of every rebase start: git's defaults, whatever the configuration says.
REBASE_FLAGS=(--merge --no-update-refs --no-autosquash --no-autostash --no-fork-point
    --no-rebase-merges --no-reapply-cherry-picks --empty=drop --no-verify)

# rebase <directoryRenames> <args...>: git rebase with the configuration pinned (also for
# --continue and --skip, which read it again), its output in the log.
rebase() {
    local dirs=$1
    shift
    GIT_EDITOR=true git -c rerere.enabled=false -c merge.renames=true \
        -c "merge.directoryRenames=$dirs" -c merge.renameLimit=7000 \
        rebase "$@" >>"$WORK/git.log" 2>&1
}

in_rebase() {
    [[ -d $(git rev-parse --git-path rebase-merge) || -d $(git rev-parse --git-path rebase-apply) ]]
}

# rename_file <path>: the rename script on one file of the tree.
rename_file() { python3 -I "$WORK/voxstrata.py" "$1"; }

# stage_text <stage> <path> <out> <rename>: the file's version at an index stage, renamed if
# <rename> is 1, in <out>. It passes through the file's own path, so the script's skipped paths
# hold.
stage_text() {
    local stage=$1 path=$2 out=$3 rename=$4
    git show ":$stage:$path" >"$path" || return 1
    if ((rename)); then rename_file "$path" || return 1; fi
    cp -- "$path" "$out"
}

# A regular file's mode (not a link or a submodule).
regular() { [[ $1 == 100644 || $1 == 100755 ]]; }

# resolve <path> <rename>: the branch's side of one conflicted file (see 6 above). Every
# command is checked: errexit does not hold in a function called in a condition.
resolve() {
    local path=$1 rename=$2 how
    local m1=${MODE1[$path]-} m2=${MODE2[$path]-} m3=${MODE3[$path]-}
    if [[ -z $m3 ]]; then
        git rm -q -- "$path" >/dev/null || return 1
        say "  resolved $path (deleted on the branch)"
        return 0
    fi
    git checkout -q --theirs -- "$path" || return 1
    how="the branch's version"
    if regular "$m1" && regular "$m2" && regular "$m3"; then
        if stage_text 2 "$path" "$WORK/main" "$rename" &&
            stage_text 1 "$path" "$WORK/base" "$rename" &&
            stage_text 3 "$path" "$WORK/branch" "$rename" &&
            git merge-file -p --theirs -L main -L base -L branch \
                "$WORK/main" "$WORK/base" "$WORK/branch" >"$WORK/merged" 2>>"$WORK/git.log"; then
            cp -- "$WORK/merged" "$path" || return 1
            how="the branch's side of each conflicting hunk"
        else
            git checkout -q --theirs -- "$path" || return 1
        fi
    fi
    if [[ $how == "the branch's version" ]] && regular "$m3" && ((rename)); then
        rename_file "$path" || return 1
    fi
    ((rename)) && how="$how, renamed"
    git add -- "$path" || return 1
    say "  resolved $path ($how)"
}

# resolve_all <rename>: every conflicted file of the stopped rebase; 1 if there was none.
resolve_all() {
    local rename=$1 record meta path stage mode
    MODE1=() MODE2=() MODE3=()
    local -a paths=()
    while IFS= read -r -d '' record; do
        meta=${record%%$'\t'*}
        path=${record#*$'\t'}
        mode=${meta%% *}
        stage=${meta##* }
        case $stage in
            1) MODE1[$path]=$mode ;;
            2) MODE2[$path]=$mode ;;
            3) MODE3[$path]=$mode ;;
        esac
        [[ ${#paths[@]} -gt 0 && ${paths[-1]} == "$path" ]] || paths+=("$path")
    done < <(git ls-files -u -z)
    ((${#paths[@]})) || return 1
    for path in "${paths[@]}"; do
        resolve "$path" "$rename" || return 1
    done
}

# hop <n> <directoryRenames> <rename> <upstream> <onto>: one rebase of the branch, its
# conflicts taken from the branch's side when <rename> is 0 or 1 (none for -1). 1 when it
# stops.
hop() {
    local n=$1 dirs=$2 rename=$3 upstream=$4 onto=$5 rounds=0 limit
    limit=$(($(git rev-list --count "$upstream..HEAD") + 1))
    say "hop $n: rebase --onto $onto $upstream, $((limit - 1)) to replay"
    rebase "$dirs" "${REBASE_FLAGS[@]}" --onto "$onto" "$upstream" && return 0
    while in_rebase; do
        ((rename >= 0 && rounds++ < limit)) || return 1
        say "  stopped at $(git rev-parse --short REBASE_HEAD 2>/dev/null || echo '?')"
        resolve_all "$rename" || return 1
        if git diff --cached --quiet; then
            say "  the commit ends empty: skipped"
            rebase "$dirs" --skip || true
        else
            rebase "$dirs" --continue || true
        fi
    done
    git merge-base --is-ancestor "$onto" HEAD
}

# follow_moved_dirs: git's directory rename detection (hop 2) takes a file the branch added
# into a moved directory along only if the file's own directory existed before
# (crates/slidesim/src/new.rs follows, crates/slidesim/benches/new.rs does not). The directories
# voxstrata/moves moved as a whole are read off its renames (the common trailing components of
# old and new path stripped); each file still under one of them moves to the new directory
# (git mv, committed with the names). A file whose new path is taken stays, and the check
# names it.
follow_moved_dirs() {
    local status old new o n file target
    local -A dirs=()
    while IFS= read -r -d '' status && IFS= read -r -d '' old && IFS= read -r -d '' new; do
        o=$old n=$new
        while [[ $o == */* && $n == */* && ${o##*/} == "${n##*/}" ]]; do
            o=${o%/*} n=${n%/*}
        done
        [[ $o != "$old" ]] || continue
        git cat-file -e "$MOVES:$o" 2>/dev/null || dirs[$o]=$n
    done < <(git diff -z --name-status -M100% --diff-filter=R "$BASE" "$MOVES")
    local -a olds=()
    ((${#dirs[@]} == 0)) || mapfile -t olds < <(printf '%s\n' "${!dirs[@]}" | LC_ALL=C sort)
    for o in "${olds[@]}"; do
        n=${dirs[$o]}
        while IFS= read -r -d '' file; do
            target=$n/${file#"$o"/}
            if [[ -e $target ]] || git cat-file -e "HEAD:$target" 2>/dev/null; then
                say "paths: $file stays, $target is taken"
                continue
            fi
            mkdir -p -- "$(dirname -- "$target")"
            git mv -- "$file" "$target"
            say "paths: $file -> $target"
        done < <(git ls-files -z -- "$o/")
        # The directories git mv left empty.
        [[ ! -d $o ]] || find "$o" -depth -type d -empty -delete
    done
}

# back_to_old_tip <n>: after a failed hop 1 or 2, the branch as it was and no backup branch.
back_to_old_tip() {
    local n=$1
    if in_rebase; then rebase false --abort || true; fi
    git reset -q --hard "$BACKUP"
    if [[ $(git rev-parse HEAD) == "$TIP" ]]; then
        git branch -q -D "$BACKUP"
        printf 'hop %s stopped (git says, last lines):\n' "$n" >&2
        tail -n 20 "$WORK/git.log" >&2
        printf 'cross.sh: %s is back at its old tip %s and %s is gone;' "$BRANCH" "${TIP:0:12}" \
            "$BACKUP" >&2
        printf ' resolve hop %s by hand, then run it again\n' "$n" >&2
    else
        printf 'cross.sh: hop %s stopped and %s could not go back: its old tip is %s\n' \
            "$n" "$BRANCH" "$BACKUP" >&2
    fi
    exit 1
}

main() {
    local squash=0
    while (($#)); do
        case $1 in
            --squash) squash=1 ;;
            -*) usage ;;
            *) [[ -z ${BRANCH-} ]] || usage; BRANCH=$1 ;;
        esac
        shift
    done
    [[ -n ${BRANCH-} ]] || usage

    local top
    top=$(git rev-parse --show-toplevel 2>/dev/null) || refuse "not in a git worktree"
    cd "$top"
    [[ -z $(git status --porcelain --untracked-files=all) ]] ||
        refuse "the tree of $top is not clean: commit or stash first"
    local head
    head=$(git symbolic-ref -q --short HEAD) || head="a detached HEAD"
    [[ $head == "$BRANCH" ]] ||
        refuse "not at the branch $BRANCH ($head is checked out): run it in the branch's worktree"
    local state
    for state in rebase-merge rebase-apply MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD; do
        [[ ! -e $(git rev-parse --git-path "$state") ]] || refuse "a $state is in progress"
    done
    local tag
    for tag in "$BASE" "$MOVES" "$SQUASH"; do
        git rev-parse -q --verify "refs/tags/$tag^{commit}" >/dev/null ||
            refuse "the tag $tag is missing (C4 makes it)"
    done
    if ! git merge-base --is-ancestor "$BASE" "$MOVES" ||
        ! git merge-base --is-ancestor "$BASE" "$SQUASH"; then
        refuse "$BASE is not below $MOVES and $SQUASH: the tags are not those of C4"
    fi
    ! git merge-base --is-ancestor "$SQUASH" HEAD ||
        refuse "$BRANCH already holds $SQUASH: it has crossed"
    ! git merge-base --is-ancestor "$MOVES" HEAD ||
        refuse "$BRANCH holds $MOVES: it was made from the rename branch"
    git merge-base --is-ancestor "$(git merge-base HEAD "$SQUASH")" "$BASE" ||
        refuse "$BRANCH holds main's commits after $BASE: rebase it onto $BASE by hand first"
    BACKUP=backup/$BRANCH-pre-voxstrata
    ! git show-ref -q --verify "refs/heads/$BACKUP" ||
        refuse "$BACKUP exists: a crossing ran before; delete it once that one is done with"

    WORK=$(mktemp -d -t voxstrata-cross.XXXXXXXX)
    # shellcheck disable=SC2154 # set in the trap
    trap 'cross_status=$?; set +e; rm -rf -- "$WORK"; (exit "$cross_status"); proc_cleanup' EXIT
    cp -- "$HERE/voxstrata.py" "$WORK/voxstrata.py"
    : >"$WORK/git.log"

    TIP=$(git rev-parse HEAD)
    git branch --no-track "$BACKUP" "$TIP"
    say "backup: $BACKUP at ${TIP:0:12}"

    if ((squash)); then
        local fork count subject commit
        local -a commits=()
        fork=$(git merge-base HEAD "$BASE")
        mapfile -t commits < <(git rev-list --reverse "$fork..HEAD")
        count=${#commits[@]}
        if ((count > 1)); then
            subject=$(git log -1 --format=%s "${commits[0]}")
            commit=$(git commit-tree "HEAD^{tree}" -p "$fork" -m "$subject")
            git update-ref -m "cross.sh: squash" HEAD "$commit" "$TIP"
            say "squash: $count commits into one, \"$subject\""
        else
            say "squash: $count commit, nothing to squash"
        fi
    fi

    # Hop 1 resolves nothing (-1); hop 2 takes the branch's side; hop 3 also renames.
    hop 1 conflict -1 "$BASE" "$BASE" || back_to_old_tip 1
    say "hop 1: done"
    hop 2 true 0 "$BASE" "$MOVES" || back_to_old_tip 2
    say "hop 2: done"
    if ! hop 3 conflict 1 "$MOVES" "$SQUASH"; then
        printf 'hop 3 stopped (git says, last lines):\n' >&2
        tail -n 20 "$WORK/git.log" >&2
        printf 'cross.sh: the rebase onto %s is left in progress: finish it (git status),' \
            "$SQUASH" >&2
        printf ' or abort it and reset %s to %s to start over\n' "$BRANCH" "$BACKUP" >&2
        exit 1
    fi
    say "hop 3: done, $(git rev-list --count "$SQUASH..HEAD") above $SQUASH"

    follow_moved_dirs
    python3 -I "$WORK/voxstrata.py"
    if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
        local files tree commit
        git add -u
        files=$(git diff --cached --name-only HEAD | wc -l)
        tree=$(git write-tree)
        commit=$(git commit-tree "$tree" -p HEAD -m "chore: voxstrata names")
        git update-ref -m "cross.sh: voxstrata names" HEAD "$commit" "$(git rev-parse HEAD)"
        say "names: $files files changed, committed \"chore: voxstrata names\""
    else
        say "names: nothing to rename"
    fi

    local findings status=0
    findings=$(python3 -I "$WORK/voxstrata.py" --check) || status=$?
    if ((status == 0)); then
        say "check: passed ($(tail -n 1 <<<"$findings"))"
        say "crossed: $BRANCH is on $SQUASH; its old tip is $BACKUP"
        exit 0
    fi
    say "$findings"
    say "check: failed; $BRANCH has crossed and is left for you to finish (its old tip is $BACKUP)"
    exit 1
}

declare -A MODE1=() MODE2=() MODE3=()
BRANCH='' BACKUP='' TIP='' WORK=''
main "$@"
