#!/usr/bin/env python3
"""Rename the slidesim project to voxstrata in text files.

Usage: python3 scripts/rename/voxstrata.py [--check] [PATH ...]

Without paths every file of `git ls-files` is taken. Text files are rewritten in
place. With --check nothing is written: each line the rename would change is
printed as `path:line: text`, as is each tracked path containing `slidesim`, and
the exit status is 1 if there was any output, else 0.

Left alone: the skipped paths (see `is_skipped`), lines holding the marker
`voxstrata-rename: keep`, machine-local record paths such as `/data/slidesim`,
citations of a record's path (`docs/results/...`, `docs/superpowers/...`), and
words such as slide, slides, whole-slide and slideviz. In the records of
`docs/results/` only the anchors `#result2` and `#result3` move: their links
lead to the renamed headings of the other pages.
"""

import re
import subprocess
import sys
from pathlib import Path

KEEP_MARKER = "voxstrata-rename: keep"

SKIPPED_PREFIXES = (
    "docs/superpowers/",
    "docs/results/",
    "schemas/",
    "scripts/rename/",
)
SKIPPED_NAMES = {"Cargo.lock", "package-lock.json", "LICENSE"}
SKIPPED_FILES = {
    "scripts/tests/test_rename_voxstrata.py",
    "scripts/tests/test_rename_cross.py",
}

# Machine-local paths and the paths of records, cited anywhere, are records: matched
# first and returned as they are. A record's path ends at whitespace, a closing bracket
# (`)`, `]`, `>`, `}`), a backtick, a quote, `,` or `;`.
PROTECTED = (
    r"(?P<keep>"
    r"(?<![\w-])docs/(?:results|superpowers)/[^\s)\]>}`'\",;]*"
    r"|"
    r"/data/slidesim[\w./-]*"
    r"|/work/slidesim[\w./-]*"
    r"|/datam2/(?:workspaces|worktrees)/slidesim[\w./-]*"
    r"|/lustre/biologie/koenigmx/slidesim[\w./-]*"
    r"|slidesim-work[\w./-]*"
    r")"
)

# Each rule is (compiled pattern, replacement). Order matters: identifiers,
# then formats, then the name. A rule never matches inside a protected span.
# Formats need a non-word character before and after (`result/3d`, `myresult/2`
# stay), and their slash may be escaped once or twice, as in a regex or a string literal
# (`result\/2`, `result\\/2`); the anchors `#result2` and `#result3` only need one after.
RULES = [
    (re.compile(PROTECTED + r"|RESULT_3_CONTRACT"), "RESULT_VOXEL_CONTRACT"),
    (re.compile(PROTECTED + r"|Result3Meta"), "VoxelResultMeta"),
    (re.compile(PROTECTED + r"|schema_result3"), "schema_result_voxel"),
    (re.compile(PROTECTED + r"|(?<!#)result3(?![0-9d])"), "result_voxel"),
    (
        re.compile(PROTECTED + r"|(?<!\w)result(?P<slash>\\{0,2}/)2(?!\w)"),
        r"result\g<slash>4",
    ),
    (
        re.compile(PROTECTED + r"|(?<!\w)result(?P<slash>\\{0,2}/)3(?!\w)"),
        r"result\g<slash>5",
    ),
    (re.compile(PROTECTED + r"|(?<!\w)result-2(?!\w)"), "result-4"),
    (re.compile(PROTECTED + r"|(?<!\w)result-3(?!\w)"), "result-5"),
]
ANCHOR_RULES = [
    (re.compile(PROTECTED + r"|#result2(?!\w)"), "#result4"),
    (re.compile(PROTECTED + r"|#result3(?!\w)"), "#result5"),
]
RULES += ANCHOR_RULES

# The records whose anchors move (`rename_anchors`); everything else in them stays.
ANCHOR_RECORDS = ("docs/results/",)

# The name is not preceded by a letter or digit, except right after a regex
# escape such as `\b` or `\B`, and not followed by a lowercase letter or digit.
NAME = re.compile(
    PROTECTED + r"|(?:(?<![A-Za-z0-9])|(?<=\\b)|(?<=\\B))"
    r"(?P<name>slidesim|Slidesim|SLIDESIM)(?![a-z0-9])"
)
NAME_TO = {"slidesim": "voxstrata", "Slidesim": "Voxstrata", "SLIDESIM": "VOXSTRATA"}


def _apply(pattern: re.Pattern[str], replacement: str, line: str) -> str:
    def sub(match: re.Match[str]) -> str:
        return (
            match.group(0)
            if match.groupdict().get("keep")
            else match.expand(replacement)
        )

    return pattern.sub(sub, line)


def _rename_line(line: str) -> str:
    if KEEP_MARKER in line:
        return line
    for pattern, replacement in RULES:
        line = _apply(pattern, replacement, line)

    def name(match: re.Match[str]) -> str:
        if match.group("keep"):
            return match.group(0)
        return NAME_TO[match.group("name")]

    return NAME.sub(name, line)


def rename_text(text: str) -> str:
    """The text with the old names, formats and identifiers replaced."""
    return "".join(_rename_line(line) for line in text.splitlines(keepends=True))


def rename_anchors(text: str) -> str:
    """The text with only the anchors `#result2` and `#result3` moved (the records)."""

    def line_anchors(line: str) -> str:
        if KEEP_MARKER in line:
            return line
        for pattern, replacement in ANCHOR_RULES:
            line = _apply(pattern, replacement, line)
        return line

    return "".join(line_anchors(line) for line in text.splitlines(keepends=True))


def _normalised(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./")


def is_skipped(path: str) -> bool:
    """Whether the file at the repository-relative `path` is left as it is."""
    path = _normalised(path)
    if path.startswith(SKIPPED_PREFIXES) or path in SKIPPED_FILES:
        return True
    return path.rsplit("/", 1)[-1] in SKIPPED_NAMES


def takes_anchors(path: str) -> bool:
    """Whether the skipped file at `path` is a record whose anchors move all the same."""
    return _normalised(path).startswith(ANCHOR_RECORDS)


def _read_text(path: Path) -> str | None:
    """The file's text, or None for a binary or unreadable file."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _toplevel() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return Path(out.strip())


def _tracked_files(top: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(top), "ls-files", "-z"], capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def _relative(arg: str, top: Path) -> str:
    """The path `arg` as a repository-relative posix path."""
    try:
        return Path(arg).resolve().relative_to(top.resolve()).as_posix()
    except ValueError:
        sys.exit(f"voxstrata.py: {arg} is outside the repository {top}")


def main(argv: list[str]) -> int:
    check = "--check" in argv
    args = [a for a in argv if a != "--check"]
    top = _toplevel()
    paths = [_relative(a, top) for a in args] if args else _tracked_files(top)

    findings: list[str] = []
    unreadable = 0
    for rel in paths:
        path = top / rel
        if is_skipped(rel):
            if not takes_anchors(rel) or not path.is_file():
                continue
            text = _read_text(path)
            if text is None:
                continue
            new = rename_anchors(text)
        else:
            if "slidesim" in rel.lower():
                findings.append(f"{rel}: path contains slidesim")
            if not path.is_file():
                continue
            text = _read_text(path)
            if text is None:
                unreadable += 1
                continue
            new = rename_text(text)
        if new == text:
            continue
        if check:
            old_lines = text.splitlines()
            for number, (old, changed) in enumerate(
                zip(old_lines, new.splitlines(), strict=True), start=1
            ):
                if old != changed:
                    findings.append(f"{rel}:{number}: {old}")
        else:
            path.write_bytes(new.encode("utf-8"))

    if check:
        for finding in findings:
            print(finding)
        print(f"skipped {unreadable} binary or non-UTF-8 files")
        return 1 if findings else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
