#!/usr/bin/env python3
"""Rename the slidesim project to voxstrata in text files.

Usage: python3 scripts/rename/voxstrata.py [--check] [PATH ...]

Without paths every file of `git ls-files` is taken. Text files are rewritten in
place. With --check nothing is written: each line the rename would change is
printed as `path:line: text`, as is each tracked path containing `slidesim`, and
the exit status is 1 if there was any output, else 0.

Left alone: the skipped paths (see `is_skipped`), lines holding the marker
`voxstrata-rename: keep`, machine-local record paths such as `/data/slidesim`,
and words such as slide, slides, whole-slide and slideviz.
"""

import re
import subprocess
import sys
from pathlib import Path

KEEP_MARKER = "voxstrata-rename: keep"

SKIPPED_PREFIXES = ("docs/superpowers/", "schemas/", "scripts/rename/")
SKIPPED_NAMES = {"Cargo.lock", "package-lock.json", "LICENSE"}
SKIPPED_FILES = {
    "scripts/tests/test_rename_voxstrata.py",
    "scripts/tests/test_rename_cross.py",
}

# Machine-local paths are records: matched first and returned as they are.
PROTECTED = (
    r"(?P<keep>"
    r"/data/slidesim[\w./-]*"
    r"|/work/slidesim[\w./-]*"
    r"|/datam2/(?:workspaces|worktrees)/slidesim[\w./-]*"
    r"|slidesim-work[\w./-]*"
    r")"
)

# Each rule is (compiled pattern, replacement). Order matters: identifiers,
# then formats, then the name. A rule never matches inside a protected span.
RULES = [
    (re.compile(PROTECTED + r"|RESULT_3_CONTRACT"), "RESULT_VOXEL_CONTRACT"),
    (re.compile(PROTECTED + r"|Result3Meta"), "VoxelResultMeta"),
    (re.compile(PROTECTED + r"|schema_result3"), "schema_result_voxel"),
    (re.compile(PROTECTED + r"|result3(?=::|;|\.rs)"), "result_voxel"),
    (re.compile(PROTECTED + r"|result/2(?!\d)"), "result/4"),
    (re.compile(PROTECTED + r"|result/3(?!\d)"), "result/5"),
    (re.compile(PROTECTED + r"|result-2(?!\d)"), "result-4"),
    (re.compile(PROTECTED + r"|result-3(?!\d)"), "result-5"),
    (re.compile(PROTECTED + r"|#result2(?!\d)"), "#result4"),
    (re.compile(PROTECTED + r"|#result3(?!\d)"), "#result5"),
]

NAME = re.compile(
    PROTECTED + r"|(?<![A-Za-z0-9])(?P<name>slidesim|Slidesim|SLIDESIM)(?![a-z0-9])"
)
NAME_TO = {"slidesim": "voxstrata", "Slidesim": "Voxstrata", "SLIDESIM": "VOXSTRATA"}


def _apply(pattern: re.Pattern[str], replacement: str, line: str) -> str:
    def sub(match: re.Match[str]) -> str:
        return match.group(0) if match.groupdict().get("keep") else replacement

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


def is_skipped(path: str) -> bool:
    """Whether the file at the repository-relative `path` is left as it is."""
    path = path.replace("\\", "/")
    path = path.removeprefix("./")
    if path.startswith(SKIPPED_PREFIXES) or path in SKIPPED_FILES:
        return True
    if path.startswith("docs/results/") and path.endswith(".json"):
        return True
    return path.rsplit("/", 1)[-1] in SKIPPED_NAMES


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


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def main(argv: list[str]) -> int:
    check = "--check" in argv
    paths = [a for a in argv if a != "--check"]
    explicit = bool(paths)
    if not explicit:
        paths = _tracked_files()

    findings: list[str] = []
    for rel in paths:
        if is_skipped(rel):
            continue
        if not explicit and "slidesim" in rel.lower():
            findings.append(f"{rel}: path contains slidesim")
        path = Path(rel)
        if not path.is_file():
            continue
        text = _read_text(path)
        if text is None:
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
        return 1 if findings else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
