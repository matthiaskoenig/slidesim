"""The width of the comments of the Rust sources and the CUDA kernels. Exits 1 naming every line
past 100 columns.

rustfmt wraps code at `max_width` (100, its default) but never rewraps a comment, so a comment
line past the limit survives `cargo fmt --check` and is found only by reading one; the CUDA C of
`crates/*/kernels` (`.cu`, `.cuh`) keeps the same limit by hand. This checks the lines no tool
wraps: a line whose first character is that of a comment, counted in
characters and not in bytes (the `-Δu` of a spike is three columns and five bytes).

A line may pass the limit where it cannot be wrapped: a row of a Markdown table (the modules of
crates/contracts document the stores as tables), and a line holding a word which would not fit
on a line of its own, such as a URL or a path.

Usage: python3 scripts/tests/comment_width.py
"""

import subprocess
import sys

LIMIT = 100
MARKERS = ("//!", "///", "//", "/*", "*/", "*")


def marker(stripped: str) -> str | None:
    """The comment marker a line starts with, or `None` where it starts with code."""
    return next((m for m in MARKERS if stripped.startswith(m)), None)


def too_wide(path: str) -> list[tuple[int, int, str]]:
    """The lines of `path` past the limit which could be wrapped: their number, width and text."""
    wide = []
    with open(path, encoding="utf-8") as f:
        for number, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            stripped = line.lstrip()
            mark = marker(stripped)
            if mark is None or len(line) <= LIMIT:
                continue
            body = stripped[len(mark) :].strip()
            if body.startswith("|"):
                # A row of a Markdown table: a cell of it holds the line together.
                continue
            indent = len(line) - len(stripped)
            budget = LIMIT - indent - len(mark) - 1
            if max((len(word) for word in body.split()), default=0) > budget:
                # One word of it is longer than a line of its own would hold.
                continue
            wide.append((number, len(line), line.strip()))
    return wide


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files", "*.rs", "*.cu", "*.cuh"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found = 0
    for path in files:
        for number, width, text in too_wide(path):
            print(
                f"{path}:{number}: {width} columns, {LIMIT} is the limit: {text[:60]}..."
            )
            found += 1
    if found:
        print(
            f"{found} comment lines past {LIMIT} columns; rustfmt does not rewrap a comment"
        )
        return 1
    print(
        f"no comment line of the {len(files)} Rust and CUDA sources is past {LIMIT} columns"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
