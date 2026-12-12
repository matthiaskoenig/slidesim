"""Tests of scripts/rename/cross.sh, which carries a branch across the rename.

Each test builds a repository shaped like the rename: a main before the
rename (`voxstrata/base`), the pure-move commit (`voxstrata/moves`), the
script's commit with a further change of main on top, and that pair squashed
onto main (`voxstrata/squash`). The branch under test forks one commit before
`voxstrata/base`, so the first hop has work to do.

Run: uvx --with numpy --with matplotlib pytest -q scripts/tests/test_rename_cross.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
CROSS = SCRIPTS / "rename" / "cross.sh"
RENAME = SCRIPTS / "rename" / "voxstrata.py"

MAIN_RS = """\
// slidesim: the command line.
fn main() {
    let threads = env("SLIDESIM_THREADS", 4);
    let size = 16;
    let steps = 100;
    let tol = 1e-6;
    let dt = 0.1;
    let out = "out";
    let seed = 7;
    let level = 2;
    run(threads, size, steps, tol, dt, out, seed, level);
}
"""
LIB_RS = "//! The slidesim library.\npub fn run() {}\n"
# Main adds a line above one it only renamed.
LIB_MAIN = "#![forbid(unsafe_code)]\n//! The voxstrata library.\npub fn run() {}\n"
# Main only renames util.rs, deletes old.rs and changes the binary logo.bin.
UTIL_RS = "// slidesim helpers\npub fn help() {}\n"
OLD_RS = "pub fn old() {}\n"
LOGO = "crates/slidesim/assets/logo.bin"
LOGO_BASE = b"\x00\x01slidesim"
LOGO_MAIN = b"\x00\x02slidesim"

# Changes of main besides the rename, as Tasks 4 to 6 make in the squash: one
# on the line of the threads, one further down.
THREADS_MAIN = '    let threads = env("VOXSTRATA_THREADS", 4).max(1);\n'
MAIN_CHANGES = [
    ('    let threads = env("VOXSTRATA_THREADS", 4);\n', THREADS_MAIN),
    ("    let level = 2;\n", "    let level = 2;\n    check_store(out);\n"),
]
EIGHT_THREADS = MAIN_RS.replace('THREADS", 4', 'THREADS", 8')


def renamed(text: str) -> str:
    return text.replace("slidesim", "voxstrata").replace("SLIDESIM", "VOXSTRATA")


def main_after_squash() -> str:
    text = renamed(MAIN_RS)
    for old, new in MAIN_CHANGES:
        text = text.replace(old, new)
    return text


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.org",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.org",
    )
    return env


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read(repo: Path, rel: str) -> str:
    return (repo / rel).read_text(encoding="utf-8")


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def cross(
    repo: Path, *args: str, path: str | None = None
) -> subprocess.CompletedProcess:
    env = _env()
    if path is not None:
        env["PATH"] = f"{path}:{env['PATH']}"
    return subprocess.run(
        ["bash", str(CROSS), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def make_repo(
    tmp_path: Path,
    fork_files: dict[str, str] | None = None,
    main_files: dict[str, str] | None = None,
) -> Path:
    """A repository at the branch `feat`, forked one commit before the rename: with the files
    `fork_files` at the fork (old paths) and `main_files` written by the squash (new paths)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    write(repo, "crates/slidesim/src/main.rs", MAIN_RS)
    write(repo, "crates/slidesim/src/lib.rs", LIB_RS)
    write(repo, "crates/slidesim/src/util.rs", UTIL_RS)
    write(repo, "crates/slidesim/src/old.rs", OLD_RS)
    (repo / "crates/slidesim/assets").mkdir()
    (repo / LOGO).write_bytes(LOGO_BASE)
    write(repo, "README.md", "# The project\n\nIt simulates.\n")
    for rel, text in (fork_files or {}).items():
        write(repo, rel, text)
    fork = commit(repo, "feat: the start")
    write(repo, "README.md", "# The project\n\nIt simulates tissue.\n")
    base = commit(repo, "docs: what it simulates")
    git(repo, "tag", "voxstrata/base")

    git(repo, "switch", "-q", "-c", "chore/voxstrata-rename")
    git(repo, "mv", "crates/slidesim", "crates/voxstrata")
    commit(repo, "chore: move the paths named after slidesim")
    git(repo, "tag", "voxstrata/moves")
    subprocess.run([sys.executable, str(RENAME)], cwd=repo, env=_env(), check=True)
    assert read(repo, "crates/voxstrata/src/main.rs") == renamed(MAIN_RS)
    write(repo, "crates/voxstrata/src/main.rs", main_after_squash())
    write(repo, "crates/voxstrata/src/lib.rs", LIB_MAIN)
    git(repo, "rm", "-q", "crates/voxstrata/src/old.rs")
    (repo / "crates/voxstrata/assets/logo.bin").write_bytes(LOGO_MAIN)
    for rel, text in (main_files or {}).items():
        write(repo, rel, text)
    commit(repo, "chore: slidesim becomes voxstrata")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    squash = git(repo, "commit-tree", tree, "-p", base, "-m", "chore: voxstrata (#1)")
    git(repo, "switch", "-q", "main")
    git(repo, "reset", "-q", "--hard", squash)
    git(repo, "tag", "voxstrata/squash")
    git(repo, "branch", "-q", "-D", "chore/voxstrata-rename")

    git(repo, "switch", "-q", "-c", "feat", fork)
    return repo


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository at the branch `feat`, forked one commit before the rename."""
    return make_repo(tmp_path)


def crossed(repo: Path) -> bool:
    found = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "voxstrata/squash", "HEAD"],
        cwd=repo,
        env=_env(),
        check=False,
    )
    return found.returncode == 0


def assert_clean(repo: Path) -> None:
    assert git(repo, "status", "--porcelain") == ""
    for state in ("rebase-merge", "rebase-apply"):
        assert not (repo / git(repo, "rev-parse", "--git-path", state)).exists()


def test_an_edit_to_a_moved_file_follows_it(repo):
    write(repo, "crates/slidesim/src/main.rs", MAIN_RS.replace("100", "200"))
    commit(repo, "feat: more steps")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert crossed(repo)
    main_rs = read(repo, "crates/voxstrata/src/main.rs")
    assert "let steps = 200;" in main_rs
    assert main_rs == main_after_squash().replace("100", "200")
    assert not (repo / "crates/slidesim").exists()
    assert_clean(repo)


def test_a_file_added_in_a_moved_directory_follows_it(repo):
    # Git's directory rename detection takes src/extra.rs along (src/ existed),
    # not tests/new.rs (tests/ is new): the script moves that one.
    write(repo, "crates/slidesim/tests/new.rs", "#[test]\nfn it_runs() {}\n")
    write(repo, "crates/slidesim/src/extra.rs", "pub fn extra() {}\n")
    commit(repo, "test: a new test")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert read(repo, "crates/voxstrata/tests/new.rs") == "#[test]\nfn it_runs() {}\n"
    assert read(repo, "crates/voxstrata/src/extra.rs") == "pub fn extra() {}\n"
    assert not (repo / "crates/slidesim").exists()
    tracked = git(repo, "ls-files").splitlines()
    assert "crates/voxstrata/tests/new.rs" in tracked
    assert not [path for path in tracked if "slidesim" in path]
    assert_clean(repo)


def test_a_conflicting_line_takes_the_branch_and_the_new_name(repo):
    # Main renamed the line and changed it (`.max(1)`), the branch changed it
    # (8 threads): a conflict beyond the rename, which the branch wins.
    write(repo, "crates/slidesim/src/main.rs", EIGHT_THREADS)
    commit(repo, "feat: eight threads")

    result = cross(repo, "feat")

    # A hunk which took the branch's side is left for review: crossed, exit 1.
    assert result.returncode == 1, result.stdout + result.stderr
    assert crossed(repo)
    assert "left for you to finish" in result.stdout
    assert "resolved crates/voxstrata/src/main.rs" in result.stdout
    main_rs = read(repo, "crates/voxstrata/src/main.rs")
    # The rebase's "theirs" is the replayed commit, the branch's side: with the
    # sides swapped the line would be main's, THREADS_MAIN.
    threads_branch = '    let threads = env("VOXSTRATA_THREADS", 8);\n'
    assert (
        "1 hunk took the branch's side in crates/voxstrata/src/main.rs: review"
        in result.stdout
    )
    assert main_rs == main_after_squash().replace(THREADS_MAIN, threads_branch)
    assert_clean(repo)


def test_a_line_only_renamed_on_main_takes_the_branch_change(repo):
    write(
        repo, "crates/slidesim/src/main.rs", MAIN_RS.replace("line.", "line, threaded.")
    )
    commit(repo, "docs: threaded")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "resolved crates/voxstrata/src/main.rs" in result.stdout
    main_rs = read(repo, "crates/voxstrata/src/main.rs")
    assert main_rs.startswith("// voxstrata: the command line, threaded.\n")
    assert_clean(repo)


def test_a_change_of_main_beside_a_renamed_line_stays(repo):
    # Main's hunk (the new first line and the renamed second) touches the
    # branch's (the third line): a conflict for git, none once all three
    # versions speak the new names, so main's first line stays.
    write(repo, "crates/slidesim/src/lib.rs", LIB_RS.replace("{}", "-> bool { true }"))
    commit(repo, "feat: run says if it ran")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "resolved crates/voxstrata/src/lib.rs" in result.stdout
    lib_rs = read(repo, "crates/voxstrata/src/lib.rs")
    assert lib_rs == LIB_MAIN.replace("{}", "-> bool { true }")
    assert_clean(repo)


def test_a_conflicted_file_keeps_the_other_changes_of_main(repo):
    # Taking the branch's whole file would lose `.max(1)` and `check_store`.
    write(
        repo, "crates/slidesim/src/main.rs", MAIN_RS.replace("line.", "line, threaded.")
    )
    commit(repo, "docs: threaded")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    main_rs = read(repo, "crates/voxstrata/src/main.rs")
    assert main_rs == main_after_squash().replace("line.", "line, threaded.")


def test_names_the_branch_added_are_renamed_in_one_commit(repo):
    write(repo, "docs/usage.md", "Run `slidesim run` to start.\n")
    commit(repo, "docs: usage")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert git(repo, "log", "-1", "--format=%s") == "chore: voxstrata names"
    assert git(repo, "rev-list", "--count", "voxstrata/squash..HEAD") == "2"
    assert read(repo, "docs/usage.md") == "Run `voxstrata run` to start.\n"
    assert_clean(repo)


def test_a_dirty_tree_is_refused(repo):
    tip = git(repo, "rev-parse", "HEAD")
    write(repo, "README.md", "changed\n")

    result = cross(repo, "feat")

    assert result.returncode == 2
    assert "commit or stash first" in result.stderr
    assert git(repo, "rev-parse", "HEAD") == tip
    assert git(repo, "branch", "--list", "backup/*") == ""

    git(repo, "checkout", "--", "README.md")
    write(repo, "crates/slidesim/src/untracked.rs", "fn f() {}\n")
    result = cross(repo, "feat")
    assert result.returncode == 2
    assert "commit or stash first" in result.stderr
    assert git(repo, "branch", "--list", "backup/*") == ""


def test_squash_makes_one_commit(repo):
    write(repo, "a.md", "a\n")
    commit(repo, "feat: first")
    write(repo, "b.md", "b\n")
    commit(repo, "feat: second")
    write(repo, "crates/slidesim/src/main.rs", MAIN_RS.replace("100", "200"))
    commit(repo, "feat: third")

    result = cross(repo, "--squash", "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    above = git(repo, "log", "--reverse", "--format=%s", "voxstrata/squash..HEAD")
    subjects = above.splitlines()
    assert subjects[0] == "feat: first"
    assert subjects[1:] in ([], ["chore: voxstrata names"])
    assert read(repo, "a.md") == "a\n"
    assert read(repo, "b.md") == "b\n"
    assert "let steps = 200;" in read(repo, "crates/voxstrata/src/main.rs")
    assert_clean(repo)


def test_the_backup_branch_keeps_the_old_tip(repo):
    # rebase.updateRefs would move a branch pointing into the rebased commits.
    git(repo, "config", "rebase.updateRefs", "true")
    write(repo, "a.md", "a\n")
    tip = commit(repo, "feat: a")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert git(repo, "rev-parse", "backup/feat-pre-voxstrata") == tip
    assert git(repo, "rev-parse", "HEAD") != tip

    # A second crossing from the old tip must not overwrite the backup.
    git(repo, "reset", "-q", "--hard", tip)
    again = cross(repo, "feat")
    assert again.returncode == 2
    assert "backup/feat-pre-voxstrata" in again.stderr
    assert git(repo, "rev-parse", "backup/feat-pre-voxstrata") == tip


def test_a_conflict_before_the_rename_leaves_the_branch_as_it_was(repo):
    write(repo, "README.md", "# The project\n\nIt simulates livers.\n")
    tip = commit(repo, "docs: livers")

    result = cross(repo, "feat")

    assert result.returncode == 1
    assert "hop 1" in result.stdout + result.stderr
    assert "git rebase voxstrata/base" in result.stderr
    assert git(repo, "rev-parse", "HEAD") == tip
    assert git(repo, "symbolic-ref", "--short", "HEAD") == "feat"
    assert git(repo, "branch", "--list", "backup/*") == ""
    assert_clean(repo)


def test_a_file_the_branch_deleted_stays_deleted(repo):
    # Main only renamed util.rs: nothing of main's is lost.
    git(repo, "rm", "-q", "crates/slidesim/src/util.rs")
    commit(repo, "refactor: no helpers")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "resolved crates/voxstrata/src/util.rs (deleted on the branch)" in result.stdout
    )
    assert not (repo / "crates/voxstrata/src/util.rs").exists()
    assert not (repo / "crates/slidesim").exists()
    assert (repo / "crates/voxstrata/src/main.rs").exists()
    assert_clean(repo)


def test_a_failing_check_leaves_the_crossed_branch(repo):
    write(repo, "scripts/slidesim_tool.py", "print(1)\n")
    commit(repo, "feat: a tool")

    result = cross(repo, "feat")

    assert result.returncode == 1
    assert "scripts/slidesim_tool.py: path contains slidesim" in result.stdout
    assert crossed(repo)
    assert_clean(repo)


def test_another_branch_or_a_crossed_one_is_refused(repo):
    result = cross(repo, "other")
    assert result.returncode == 2
    assert "not at the branch other" in result.stderr

    git(repo, "switch", "-q", "main")
    result = cross(repo, "main")
    assert result.returncode == 2
    assert "already holds voxstrata/squash" in result.stderr
    assert git(repo, "branch", "--list", "backup/*") == ""


def test_missing_tags_are_refused(repo):
    git(repo, "tag", "-d", "voxstrata/moves")

    result = cross(repo, "feat")

    assert result.returncode == 2
    assert "voxstrata/moves" in result.stderr
    assert git(repo, "branch", "--list", "backup/*") == ""


def left_to_finish(result: subprocess.CompletedProcess) -> str:
    lines = [x for x in result.stdout.splitlines() if "left for you to finish" in x]
    assert len(lines) == 1, result.stdout + result.stderr
    return lines[0]


def test_a_file_renamed_and_rewritten_on_the_branch_is_left_to_finish(repo):
    # Git sees lib.rs deleted and core.rs added, so main's new first line of
    # lib.rs would vanish: the crossing says so and exits 1.
    git(repo, "mv", "crates/slidesim/src/lib.rs", "crates/slidesim/src/core.rs")
    write(repo, "crates/slidesim/src/core.rs", "pub mod core;\npub fn start() {}\n")
    commit(repo, "refactor: the library is the core")

    result = cross(repo, "feat")

    assert result.returncode == 1, result.stdout + result.stderr
    assert crossed(repo)
    assert "crates/voxstrata/src/lib.rs" in left_to_finish(result)
    assert not (repo / "crates/voxstrata/src/lib.rs").exists()
    assert (repo / "crates/voxstrata/src/core.rs").exists()
    assert git(repo, "rev-parse", "--verify", "backup/feat-pre-voxstrata")
    assert_clean(repo)


def test_a_binary_both_sides_changed_is_left_to_finish(repo):
    (repo / LOGO).write_bytes(b"\x00\x03slidesim")
    commit(repo, "feat: a new logo")

    result = cross(repo, "feat")

    assert result.returncode == 1, result.stdout + result.stderr
    logo = "crates/voxstrata/assets/logo.bin"
    assert (repo / logo).read_bytes() == b"\x00\x03slidesim"
    line = next(x for x in result.stdout.splitlines() if f"resolved {logo}" in x)
    assert "the branch's version" in line
    assert "renamed" not in line
    assert logo in left_to_finish(result)
    assert_clean(repo)


def test_a_file_main_deleted_and_the_branch_changed_is_left_to_finish(repo):
    write(repo, "crates/slidesim/src/old.rs", "pub fn old() { slidesim() }\n")
    commit(repo, "feat: old calls home")

    result = cross(repo, "feat")

    assert result.returncode == 1, result.stdout + result.stderr
    old = "crates/voxstrata/src/old.rs"
    assert read(repo, old) == "pub fn old() { voxstrata() }\n"
    assert old in left_to_finish(result)
    assert_clean(repo)


def test_a_file_renamed_on_both_sides_is_not_called_deleted(repo):
    git(repo, "mv", "crates/slidesim/src/util.rs", "crates/slidesim/src/helpers.rs")
    commit(repo, "refactor: helpers")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "deleted on the branch" not in result.stdout
    assert "renamed on" in result.stdout
    assert read(repo, "crates/voxstrata/src/helpers.rs") == renamed(UTIL_RS)
    assert not (repo / "crates/voxstrata/src/util.rs").exists()
    assert_clean(repo)


def test_an_unexpected_failure_exits_1_naming_the_backup(repo, tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python3").write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    (fake / "python3").chmod(0o755)
    write(repo, "docs/usage.md", "Run it.\n")
    commit(repo, "docs: usage")

    result = cross(repo, "feat", path=str(fake))

    assert result.returncode == 1, result.stdout + result.stderr
    assert "status 3" in result.stderr
    assert "old tip is backup/feat-pre-voxstrata" in result.stderr
    # The names step failed after hop 3: the branch has crossed.
    assert "crossed onto voxstrata/squash" in result.stderr
    assert crossed(repo)


def test_a_hop_3_stop_reports_the_losses_so_far_and_keeps_the_markers(repo, tmp_path):
    # Commit 1 deletes lib.rs, which main changed (a loss); the resolve of
    # main.rs in commit 2 fails (python3 refuses that one file), so hop 3 stops.
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python3").write_text(
        "#!/bin/sh\n"
        "for arg; do last=$arg; done\n"
        '[ "$last" = crates/voxstrata/src/main.rs ] && exit 3\n'
        f'exec {sys.executable} "$@"\n',
        encoding="utf-8",
    )
    (fake / "python3").chmod(0o755)
    git(repo, "rm", "-q", "crates/slidesim/src/lib.rs")
    commit(repo, "refactor: no library")
    write(repo, "crates/slidesim/src/main.rs", EIGHT_THREADS)
    commit(repo, "feat: eight threads")

    result = cross(repo, "feat", path=str(fake))

    assert result.returncode == 1, result.stdout + result.stderr
    assert "lost: main's change in crates/voxstrata/src/lib.rs" in result.stderr
    assert "left in progress" in result.stderr
    assert (repo / git(repo, "rev-parse", "--git-path", "rebase-merge")).exists()
    main_rs = read(repo, "crates/voxstrata/src/main.rs")
    assert "<<<<<<<" in main_rs and ">>>>>>>" in main_rs
    assert "crates/voxstrata/src/main.rs" in git(
        repo, "diff", "--name-only", "--diff-filter=U"
    )


CONSTS = "pub const LEVEL: u8 = 1;\n"
CONSTS_MAIN = (
    CONSTS + 'pub const PRE_VOXSTRATA_REFUSED: &str = "rerun it with voxstrata";\n'
)
TESTS = "#[test]\nfn levels() {}\n"
TESTS_MAIN = TESTS + "\n#[test]\nfn refused() {}\n"


def test_lines_both_sides_append_to_the_end_of_a_file_are_all_kept(tmp_path):
    # Main appends a constant and a test, the branch another of each, at the
    # same place (the end): conflicts with an empty base, which keep main's
    # lines, then the branch's, and leave nothing for review.
    repo = make_repo(
        tmp_path,
        fork_files={
            "crates/slidesim/src/consts.rs": CONSTS,
            "crates/slidesim/tests/levels.rs": TESTS,
        },
        main_files={
            "crates/voxstrata/src/consts.rs": CONSTS_MAIN,
            "crates/voxstrata/tests/levels.rs": TESTS_MAIN,
        },
    )
    write(repo, "crates/slidesim/src/consts.rs", CONSTS + "pub const STEPS: u32 = 9;\n")
    write(repo, "crates/slidesim/tests/levels.rs", TESTS + "\n#[test]\nfn steps() {}\n")
    commit(repo, "feat: steps")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "review" not in result.stdout
    assert read(repo, "crates/voxstrata/src/consts.rs") == (
        CONSTS_MAIN + "pub const STEPS: u32 = 9;\n"
    )
    assert read(repo, "crates/voxstrata/tests/levels.rs") == (
        TESTS_MAIN + "\n#[test]\nfn steps() {}\n"
    )
    assert_clean(repo)


def test_a_mod_line_each_side_adds_at_one_spot_keeps_both(tmp_path):
    mods = "mod alpha;\nmod omega;\n"
    repo = make_repo(
        tmp_path,
        fork_files={"crates/slidesim/src/mods.rs": mods},
        main_files={
            "crates/voxstrata/src/mods.rs": "mod alpha;\nmod refusal;\nmod omega;\n"
        },
    )
    write(repo, "crates/slidesim/src/mods.rs", "mod alpha;\nmod delay;\nmod omega;\n")
    commit(repo, "feat: delay")

    result = cross(repo, "feat")

    assert result.returncode == 0, result.stdout + result.stderr
    assert read(repo, "crates/voxstrata/src/mods.rs") == (
        "mod alpha;\nmod refusal;\nmod delay;\nmod omega;\n"
    )
    assert_clean(repo)
