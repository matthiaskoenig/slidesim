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
# beside it, copied away at the start with hunks.py, which resolves the conflicting hunks.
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
#    directory land in the new one (see 7). A conflict (a moved file the branch deleted or
#    renamed) takes the branch's side; if the hop still stops, the branch goes back as in hop 1.
# 6. Hop 3, `git rebase --onto voxstrata/squash voxstrata/moves`: only content changes lie
#    between. Each conflicted file is merged again, renamed: the three versions of the file (the
#    common base, main's and the branch's) pass the rename script and are merged again
#    (`git merge-file --diff3`); a conflicting hunk where the base has no lines (both sides
#    inserted at one place, such as a test appended to the end of a file on each side) keeps
#    main's lines, then the branch's; any other conflicting hunk takes the branch's lines and is
#    counted for review (hunks.py). The result is added; main's other changes in that file stay.
#    A file the branch deleted is deleted; a binary file, a link,
#    or a file added or deleted on one side only is the branch's version (`git checkout
#    --theirs`), renamed. Where such a resolution drops a change of main (main's version,
#    renamed, differs from the base's and the result does not hold it: a file main changed and
#    the branch deleted or renamed past git's recognition, a binary both changed, a file main
#    deleted and the branch changed), the file is listed as lost. A commit which ends empty is
#    skipped. If the hop stops otherwise, the rebase is left in progress and it exits 1.
# 7. Files the branch added in a new subdirectory of a moved directory, which git's directory
#    rename detection leaves at the old path, move to the new one; then the rename script over
#    the tree. What these changed (paths and names the branch added) is one commit
#    "chore: voxstrata names".
# 8. `voxstrata.py --check`. Exit 0 when it passes, no change of main was lost and no hunk took
#    the branch's side; 1 otherwise (the branch crossed, left for the session to finish: the
#    findings, the hunks to review and the lost files).
#
# Any other failure exits 1, naming the status, the command and the backup branch. Every rebase
# runs with git's defaults pinned (merge backend, rename detection, no rerere, no update-refs, so
# the backup branch never moves) and the script's commits are made without hooks, so the outcome
# depends on the commits alone. It prints each step and its result.
# shellcheck source=scripts/lib/proc.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/proc.sh"
set -eEuo pipefail

export GIT_LITERAL_PATHSPECS=1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

BASE=voxstrata/base
MOVES=voxstrata/moves
SQUASH=voxstrata/squash

declare -A MODE=() OID=() MOVED_DIRS=()
BRANCH='' BACKUP='' TIP='' WORK='' DONE=0 FAILED_AT=''
LOST=() REVIEW=() MADE_DIRS=()

# finish <status>: a deliberate exit; any other exit is a failure (on_exit).
finish() {
    DONE=1
    exit "$1"
}

say() { printf '%s\n' "$*"; }
refuse() {
    printf 'cross.sh: %s\n' "$*" >&2
    finish 2
}
usage() { refuse "usage: cross.sh [--squash] <branch>"; }

# The command which failed last under errexit (an ERR trap, which functions inherit: set -E).
trap 'FAILED_AT="line $LINENO: $BASH_COMMAND"' ERR

# shellcheck disable=SC2329 # called by on_exit, which the EXIT trap invokes
# where_now: where the branch is, for a message after the backup was made.
where_now() {
    if in_rebase; then
        printf '%s is in the middle of a rebase (git status)' "$BRANCH"
    elif git merge-base --is-ancestor "$SQUASH" HEAD 2>/dev/null; then
        printf '%s is at %s, crossed onto %s' "$BRANCH" "$(git rev-parse --short HEAD)" "$SQUASH"
    else
        printf '%s is at %s, not crossed' "$BRANCH" "$(git rev-parse --short HEAD)"
    fi
}

# shellcheck disable=SC2329 # invoked by the trap below
# on_exit <status>: removes the work directory; an exit other than by finish becomes status 1,
# naming the real status, the command and the backup branch; then the cleanup of proc.sh.
on_exit() {
    local status=$1
    trap - ERR
    set +e
    [[ -z $WORK ]] || rm -rf -- "$WORK"
    if ((!DONE && status != 0)); then
        if ((status == 129 || status == 130 || status == 143)); then
            # A signal (HUP, INT, TERM) keeps its conventional status.
            printf 'cross.sh: stopped by a signal (status %s)' "$status" >&2
        else
            printf 'cross.sh: stopped unexpectedly with status %s%s' "$status" \
                "${FAILED_AT:+ at $FAILED_AT}" >&2
            status=1
        fi
        if [[ -n $BACKUP ]] && git show-ref -q --verify "refs/heads/$BACKUP"; then
            printf '; %s; its old tip is %s' "$(where_now)" "$BACKUP" >&2
        fi
        printf '\n' >&2
    fi
    (exit "$status")
    proc_cleanup
}
trap 'on_exit $?' EXIT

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

# log_tail: the last lines of git's output, without its progress line returns and erasures.
log_tail() {
    tr '\r' '\n' <"$WORK/git.log" | sed 's/\x1b\[K//g' | { grep -v '^$' || true; } | tail -n 20
}

in_rebase() {
    [[ -d $(git rev-parse --git-path rebase-merge) || -d $(git rev-parse --git-path rebase-apply) ]]
}

# rename_file <path>: the rename script on one file of the tree.
rename_file() { python3 -I "$WORK/voxstrata.py" "$1"; }

# A regular file's mode (not a link or a submodule).
regular() { [[ $1 == 100644 || $1 == 100755 ]]; }

# stage_copy <stage> <path> <rename>: the file's version at an index stage in $WORK/stage<n>:
# a regular file renamed if <rename> is 1, passing through its own path (removed first, so a
# link there is never written through; a missing directory made and listed in MADE_DIRS) so
# that the script's skipped paths hold; a link or a submodule as its mode and object; nothing
# for an absent stage.
stage_copy() {
    local stage=$1 path=$2 rename=$3 out=$WORK/stage$1
    local mode=${MODE[$stage,$path]-} oid=${OID[$stage,$path]-}
    rm -f -- "$out"
    [[ -n $mode ]] || return 0
    if regular "$mode"; then
        rm -f -- "$path" || return 1
        if [[ ! -d $(dirname -- "$path") ]]; then
            mkdir -p -- "$(dirname -- "$path")" || return 1
            MADE_DIRS+=("$(dirname -- "$path")")
        fi
        git cat-file blob "$oid" >"$path" || return 1
        if ((rename)); then rename_file "$path" || return 1; fi
        cp -- "$path" "$out"
    else
        printf '%s %s\n' "$mode" "$oid" >"$out"
    fi
}

# remove_made_dirs: the directories stage_copy made, if they stayed empty.
remove_made_dirs() {
    local dir
    for dir in "${MADE_DIRS[@]}"; do
        rmdir -p --ignore-fail-on-non-empty -- "$dir" 2>/dev/null || true
    done
    MADE_DIRS=()
}

# The size of the conflict markers of the merges: longer than any line of '<', '|', '=' or '>'
# a source file holds.
MARKER=31

# merge_hunks: stages 2 (main), 1 (the base) and 3 (the branch) merged into $WORK/merged, each
# conflicting hunk resolved by hunks.py; BOTH and TAKEN are its counts (both sides kept, the
# branch's side taken). 1 when git or hunks.py fails.
BOTH=0 TAKEN=0
merge_hunks() {
    local status=0 counts
    git merge-file -q -p --diff3 --marker-size="$MARKER" -L main -L base -L branch \
        "$WORK/stage2" "$WORK/stage1" "$WORK/stage3" >"$WORK/diff3" 2>>"$WORK/git.log" ||
        status=$?
    # The status is the number of conflicting hunks; above 127 an error.
    ((status < 128)) || return 1
    counts=$(python3 -I "$WORK/hunks.py" "$MARKER" "$WORK/diff3" "$WORK/merged" \
        2>>"$WORK/git.log") || return 1
    read -r BOTH TAKEN <<<"$counts"
}

# same <a> <b>: two stage copies are equal, or both absent.
same() { [[ ! -e $1 && ! -e $2 ]] || cmp -s -- "$1" "$2"; }

# resolve <path> <rename>: the branch's side of one conflicted file (see 6 above). Every
# command is checked: errexit does not hold in a function called in a condition.
resolve() {
    local path=$1 rename=$2 how result before
    local m1=${MODE[1,$path]-} m2=${MODE[2,$path]-} m3=${MODE[3,$path]-}
    stage_copy 1 "$path" "$rename" || return 1
    stage_copy 2 "$path" "$rename" || return 1
    stage_copy 3 "$path" "$rename" || return 1
    if [[ -z $m3 ]]; then
        # The branch has no file here: deleted, or (with a stage missing) renamed.
        git rm -q --cached -- "$path" >/dev/null || return 1
        rm -f -- "$path" || return 1
        remove_made_dirs
        if [[ -n $m1 && -n $m2 ]]; then
            how="deleted on the branch"
        elif [[ -n $m1 ]]; then
            how="renamed on both sides, this name goes"
        else
            how="main's name of a file renamed on the branch, this name goes"
        fi
        result=$WORK/absent
    elif regular "$m1" && regular "$m2" && regular "$m3" && merge_hunks; then
        # The branch's file first, for its mode.
        git checkout -q --theirs -- "$path" || return 1
        cp -- "$WORK/merged" "$path" || return 1
        git add -- "$path" || return 1
        how="merged: $BOTH conflicting hunks kept both sides, $TAKEN took the branch's"
        ((rename)) && how="$how, renamed"
        if ((TAKEN == 1)); then
            REVIEW+=("1 hunk took the branch's side in $path: review")
        elif ((TAKEN > 1)); then
            REVIEW+=("$TAKEN hunks took the branch's side in $path: review")
        fi
        say "  resolved $path ($how)"
        return 0
    else
        git checkout -q --theirs -- "$path" || return 1
        how="the branch's version"
        if regular "$m3" && ((rename)); then
            before=$WORK/before
            cp -- "$path" "$before" || return 1
            rename_file "$path" || return 1
            cmp -s -- "$before" "$path" || how="$how, renamed"
        fi
        git add -- "$path" || return 1
        result=$WORK/stage3
    fi
    # A change of main this resolution drops (hop 3 only: in hop 2 main only moves files).
    if ((rename)) && ! same "$WORK/stage1" "$WORK/stage2" && ! same "$result" "$WORK/stage2"; then
        LOST+=("$path")
        how="$how; main's change is lost"
    fi
    say "  resolved $path ($how)"
}

# resolve_all <rename>: every conflicted file of the stopped rebase; 1 if there was none.
resolve_all() {
    local rename=$1 record meta path stage
    MODE=() OID=()
    local -a paths=() fields
    while IFS= read -r -d '' record; do
        meta=${record%%$'\t'*}
        path=${record#*$'\t'}
        read -r -a fields <<<"$meta"
        stage=${fields[2]}
        MODE[$stage,$path]=${fields[0]}
        OID[$stage,$path]=${fields[1]}
        [[ ${#paths[@]} -gt 0 && ${paths[-1]} == "$path" ]] || paths+=("$path")
    done < <(git ls-files -u -z)
    ((${#paths[@]})) || return 1
    for path in "${paths[@]}"; do
        if ! resolve "$path" "$rename"; then
            # stage_copy may have left a raw stage version: the conflict markers back.
            git checkout -q -m -- "$path" 2>/dev/null || true
            say "  could not resolve $path: left conflicted"
            return 1
        fi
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

# read_moved_dirs: MOVED_DIRS[old]=new for each directory voxstrata/moves moved as a whole, read
# off its renames (the common trailing components of old and new path stripped; a directory
# still present in voxstrata/moves was not moved as a whole).
read_moved_dirs() {
    local status old new o n
    while IFS= read -r -d '' status && IFS= read -r -d '' old && IFS= read -r -d '' new; do
        o=$old n=$new
        while [[ $o == */* && $n == */* && ${o##*/} == "${n##*/}" ]]; do
            o=${o%/*} n=${n%/*}
        done
        [[ $o != "$old" ]] || continue
        git cat-file -e "$MOVES:$o" 2>/dev/null || MOVED_DIRS[$o]=$n
    done < <(git diff -z --name-status -M100% --diff-filter=R "$BASE" "$MOVES")
}

# The moved directories, old ones sorted.
moved_olds() {
    ((${#MOVED_DIRS[@]} == 0)) || printf '%s\n' "${!MOVED_DIRS[@]}" | LC_ALL=C sort
}

# follow_moved_dirs: git's directory rename detection (hop 2) takes a file the branch added
# into a moved directory along only if the file's own directory existed before
# (crates/slidesim/src/new.rs follows, crates/slidesim/benches/new.rs does not). Each file still
# under a moved directory moves to the new one (git mv, committed with the names). A file whose
# new path is taken stays, and the check names it.
follow_moved_dirs() {
    local o n file target
    local -a olds=()
    mapfile -t olds < <(moved_olds)
    for o in "${olds[@]}"; do
        n=${MOVED_DIRS[$o]}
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
        log_tail >&2
        printf 'cross.sh: %s is back at its old tip %s and %s is gone;' "$BRANCH" "${TIP:0:12}" \
            "$BACKUP" >&2
        if ((n == 1)); then
            printf ' resolve hop 1 by hand (git rebase %s), then run it again\n' "$BASE" >&2
        else
            printf ' resolve hop %s by hand, then run it again\n' "$n" >&2
        fi
    else
        printf 'cross.sh: hop %s stopped and %s could not go back: its old tip is %s\n' \
            "$n" "$BRANCH" "$BACKUP" >&2
    fi
    finish 1
}

# hop3_stopped: the rebase of hop 3 left in progress, with the ways out.
hop3_stopped() {
    local o line
    {
        printf 'hop 3 stopped (git says, last lines):\n'
        log_tail
        printf 'cross.sh: the rebase onto %s is left in progress (git status).\n' "$SQUASH"
        for line in "${REVIEW[@]}"; do printf '%s\n' "$line"; done
        for line in "${LOST[@]}"; do
            printf "lost: main's change in %s (resolved in an earlier commit; check it by hand)\n" \
                "$line"
        done
        printf 'To start over: git rebase --abort; git reset --hard %s;' "$BACKUP"
        printf ' git branch -D %s; then run cross.sh again.\n' "$BACKUP"
        printf 'To finish by hand: resolve, git rebase --continue until it is done; then\n'
        printf '  1. git mv the files still under a moved directory to the new one:\n'
        while IFS= read -r o; do
            [[ -z $o ]] || printf '       %s/ -> %s/\n' "$o" "${MOVED_DIRS[$o]}"
        done < <(moved_olds)
        printf '  2. python3 %s/voxstrata.py (the names over the tree);\n' "$HERE"
        printf '  3. git commit -am "chore: voxstrata names";\n'
        printf '  4. python3 %s/voxstrata.py --check.\n' "$HERE"
        printf 'Its old tip is %s.\n' "$BACKUP"
    } >&2
    finish 1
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
    local backup=backup/$BRANCH-pre-voxstrata
    ! git show-ref -q --verify "refs/heads/$backup" ||
        refuse "$backup exists: a crossing ran before; delete it once that one is done with"

    WORK=$(mktemp -d -t voxstrata-cross.XXXXXXXX)
    cp -- "$HERE/voxstrata.py" "$WORK/voxstrata.py"
    cp -- "$HERE/hunks.py" "$WORK/hunks.py"
    : >"$WORK/git.log"
    read_moved_dirs

    TIP=$(git rev-parse HEAD)
    git branch --no-track "$backup" "$TIP"
    BACKUP=$backup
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
    hop 3 conflict 1 "$MOVES" "$SQUASH" || hop3_stopped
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

    local findings status=0 line
    findings=$(python3 -I "$WORK/voxstrata.py" --check) || status=$?
    if ((status == 0)); then
        say "check: passed ($(tail -n 1 <<<"$findings"))"
    else
        say "$findings"
        say "check: failed"
    fi
    for line in "${REVIEW[@]}"; do say "$line"; done
    for line in "${LOST[@]}"; do say "lost: main's change in $line"; done
    if ((status == 0 && ${#LOST[@]} == 0 && ${#REVIEW[@]} == 0)); then
        say "crossed: $BRANCH is on $SQUASH; its old tip is $BACKUP"
        finish 0
    fi
    local left=() joined
    ((${#LOST[@]} == 0)) || left+=("${LOST[@]}")
    ((${#REVIEW[@]} == 0)) || left+=("the hunks to review above")
    ((status == 0)) || left+=("the check's findings above")
    joined=$(printf '%s, ' "${left[@]}")
    say "crossed, left for you to finish: ${joined%, } (its old tip is $BACKUP)"
    finish 1
}

main "$@"
