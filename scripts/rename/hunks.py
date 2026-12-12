"""Resolves the conflicting hunks of a diff3 merge for scripts/rename/cross.sh.

Usage: python3 hunks.py <marker size> <diff3 merge> <out>

The input is `git merge-file -p --diff3 --marker-size=<n> -L main -L base -L branch` of main's
version, the base and the branch's version of one file. Each conflicting hunk becomes:

- main's lines, then the branch's, where the base has no lines (both sides inserted at the same
  place: a test appended to the end of a file on each side, a `mod` line each added at one spot);
- the branch's lines otherwise (both sides changed the same lines: the branch's side wins, and
  the hunk is counted for review).

Writes the resolved file to <out> and prints "<both kept> <branch taken>". Exit 1 on a
malformed merge (a hunk without its base section or its end).
"""

import sys


def _is_marker(line: str, marker: str) -> bool:
    body = line.rstrip("\r\n")
    return body == marker or body.startswith(marker + " ")


def _joined(first: list[str], second: list[str]) -> list[str]:
    """`first` then `second`, the last line of `first` ended before `second` starts."""
    if first and second and not first[-1].endswith("\n"):
        first = [*first[:-1], first[-1] + "\n"]
    return first + second


def resolve(text: str, size: int) -> tuple[str, int, int]:
    """The merge with each conflicting hunk resolved, and the counts of both kept and the
    branch taken."""
    start, middle, separator, end = "<" * size, "|" * size, "=" * size, ">" * size
    out: list[str] = []
    main: list[str] = []
    base: list[str] = []
    branch: list[str] = []
    state = None
    both = taken = 0
    for line in text.splitlines(keepends=True):
        if state is None:
            if _is_marker(line, start):
                state, main, base, branch = "main", [], [], []
            else:
                out.append(line)
        elif state == "main":
            if _is_marker(line, middle):
                state = "base"
            elif line.rstrip("\r\n") == separator:
                raise ValueError(
                    "a conflicting hunk without its base section (not --diff3)"
                )
            else:
                main.append(line)
        elif state == "base":
            if line.rstrip("\r\n") == separator:
                state = "branch"
            else:
                base.append(line)
        elif _is_marker(line, end):
            if base:
                out.extend(branch)
                taken += 1
            else:
                out = _joined(out, _joined(main, branch))
                both += 1
            state = None
        else:
            branch.append(line)
    if state is not None:
        raise ValueError("a conflicting hunk without its end")
    return "".join(out), both, taken


def main() -> int:
    size, source, target = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    with open(source, encoding="utf-8", errors="surrogateescape", newline="") as f:
        text = f.read()
    try:
        merged, both, taken = resolve(text, size)
    except ValueError as error:
        print(f"hunks.py: {source}: {error}", file=sys.stderr)
        return 1
    with open(target, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write(merged)
    print(both, taken)
    return 0


if __name__ == "__main__":
    sys.exit(main())
