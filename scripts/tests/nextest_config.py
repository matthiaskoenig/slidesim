"""The CPUs of the tests in .config/nextest.toml. Exits 1 with what is wrong:

1. the list of the profile ci, whose tests run alone on the runners of CI, is the lists of the
   default profile which give a test more than one CPU (`threads-required`), joined in their
   order;
2. every test which starts more than one process or thread is in those lists: a `#[test]` fn of
   crates/ which calls, itself or through a fn of its file (or of its tests/common/; a free fn
   by its name, an associated fn by `Type::` or `Self::`, not a method after a `.`), one of
   test_support's `parallel*` and `on_threads*`, `Mpiexec::find`, `voxstrata_parallel*`,
   `on_ranks`, `run_on` with more than one process, `Parallel::new` or `Threads::from_options`
   with more than one thread, in the voxel crate `Transport::new`, `Transport::on_parts` or
   `Cells::new` with more than one thread, builds a rayon `ThreadPoolBuilder` of more than one
   thread (`num_threads` other than 1, or none: a thread per CPU; a file's own `on_threads` of
   such a pool is judged by its argument), starts its own test binary again (`current_exe()`), or
   (in tests/) runs the CLI on more than one thread (`--threads`, `VOXSTRATA_THREADS` other than 1
   or unset), must be named in them;
3. with `--list` (scripts/check.sh before its full suite, against the built tests): every test the
   lists name (`test(=name)`) and every binary (`binary_id(name)`) exists.

Usage: python3 scripts/tests/nextest_config.py [--list]
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".config" / "nextest.toml"

# A call which starts processes or threads unless its first argument is 1 (`None`: always, but
# `on_threads(1, &[1])`, one process on one thread).
CALLS = [
    (re.compile(r"test_support::parallel(?:_with_env)?\("), "1"),
    (re.compile(r"test_support::on_threads(?:_with_env)?\("), None),
    (re.compile(r"Mpiexec::find\("), None),
    (re.compile(r"\bvoxstrata_parallel(?:_with_env)?\("), "1"),
    (re.compile(r"\brun_on\("), "1"),
    (re.compile(r"\bParallel::new\("), "1"),
    (re.compile(r"\bon_ranks(?:::<[^>(]*>)?\("), None),
    (re.compile(r"Threads::from_options\("), "Some(1)"),
]
# A call of the voxel crate's (in its files alone: other crates have types of these names) which
# starts threads unless its argument at the index is one: its transports and cells, each on a
# rayon pool of that many threads.
VOXEL_POOLS = [
    (re.compile(r"\bTransport::new\("), 1),
    (re.compile(r"\bTransport::on_parts\("), 2),
    (re.compile(r"\bCells::new\("), 3),
]
# A rayon pool: of more than one thread unless its `num_threads` is one (none: a thread per CPU).
POOL = re.compile(r"\bThreadPoolBuilder::new\(\)")
NUM_THREADS = re.compile(r"\s*\.num_threads\(")
# A test which starts its own binary again, in a process beside its own.
REEXEC = re.compile(r"\bcurrent_exe\(\)")
# Arguments which are one thread: in a run of on_threads, `test_support::threads()` is its number
# (the call of on_threads counts), else 1.
ONE = {"1", "Some(1)", "test_support::threads()"}
# The CLI on more than one thread (only in tests/: the CLI's own code parses these).
CLI_THREADS = [
    re.compile(r'"--threads"'),
    re.compile(r'env_remove\(\s*"VOXSTRATA_THREADS"'),
    re.compile(r'\("VOXSTRATA_THREADS",\s*+(?!"1")'),
]
# The fns which CALLS judges by their arguments, whatever their bodies.
JUDGED = {"parallel", "parallel_with_env", "on_threads", "on_threads_with_env"}
JUDGED |= {"voxstrata_parallel", "voxstrata_parallel_with_env", "run_on"}
COMMENT = re.compile(r"//.*")
# An `impl` block of a type at the start of a line, its type in the group (`impl Trait for Type`
# its type), or a `mod` block (its fns of no type: the group `None`).
IMPL = re.compile(
    r"^impl(?:<[^>]*>)?\s+(?:[\w:]+(?:<[^>]*>)?\s+for\s+)?(\w+)"
    r"|^[ \t]*(?:pub\s+)?mod\s+\w+\s*\{",
    re.MULTILINE,
)
FN = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)\s*(?:<[^>]*>)?\(", re.MULTILINE
)


def bare(text: str) -> str:
    """The filter without its white space."""
    return "".join(text.split())


def arguments(text: str, start: int) -> tuple[list[str], int]:
    """The arguments of the call whose `(` is at `start - 1` in `text`, split at the commas outside
    brackets, and the index after its `)`."""
    depth, args, current, i = 0, [], "", start
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                args.append(current.strip())
                return [a for a in args if a], i + 1
            depth -= 1
        elif c == "," and depth == 0:
            args.append(current.strip())
            current = ""
            i += 1
            continue
        current += c
        i += 1
    return [a for a in args if a], i


class Fn:
    """A fn: its name, whether it is a `#[test]`, the names of its parameters, its body and the
    type of the `impl` it is in (`None` for a free fn)."""

    def __init__(
        self, name: str, is_test: bool, params: list[str], body: str, owner: str | None
    ):
        self.name, self.is_test, self.params, self.body = name, is_test, params, body
        self.owner = owner
        self.multi = False
        self.cond: set[int] = (
            set()
        )  # the parameters which, unless 1, make it start more

    def judge(self, arg: str) -> bool:
        """Records the argument `arg` of a call which starts more unless it is one: whether it
        makes this fn start more whatever its parameters."""
        if arg in ONE:
            return False
        if arg in self.params:
            self.cond.add(self.params.index(arg))
            return False
        return True


def functions(path: Path) -> list[Fn]:
    """The fns of the file `path`, each body up to the next fn, without comments."""
    text = COMMENT.sub("", path.read_text())
    starts = list(FN.finditer(text))
    impls = list(IMPL.finditer(text))
    out = []
    for i, m in enumerate(starts):
        # An indented fn is of the last `impl` before it, unless a `mod` (of the tests) opens
        # after that `impl`; a fn at the start of a line is free.
        at = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
        owner = None
        if at > text.rfind("\n", 0, at) + 1:
            before = [b for b in impls if b.start() < at]
            if before:
                owner = before[-1].group(1)
        params, after = arguments(text, m.end())
        names = [p.split(":")[0].strip().removeprefix("mut ") for p in params]
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        attributes = text[max(0, m.start() - 300) : m.start()].split("}")[-1]
        out.append(
            Fn(m.group(1), "#[test]" in attributes, names, text[after:end], owner)
        )
    return out


def own_calls(fn: Fn, in_tests: bool, voxel: bool) -> bool:
    """Whether the calls of CALLS (and CLI_THREADS) in the body of `fn` make it start more."""
    for pattern, single in CALLS:
        for m in pattern.finditer(fn.body):
            args, _ = arguments(fn.body, m.end())
            if single is None:
                if len(args) > 1 and args[0] == "1" and bare(args[1]) == "&[1]":
                    continue
                return True
            if args and fn.judge(args[0]):
                return True
    for pattern, index in VOXEL_POOLS if voxel else []:
        for m in pattern.finditer(fn.body):
            args, _ = arguments(fn.body, m.end())
            if index < len(args) and fn.judge(args[index]):
                return True
    for m in POOL.finditer(fn.body):
        threads = NUM_THREADS.match(fn.body, m.end())
        if threads is None:
            return True
        args, _ = arguments(fn.body, threads.end())
        if args and fn.judge(args[0]):
            return True
    if REEXEC.search(fn.body):
        return True
    return in_tests and any(p.search(fn.body) for p in CLI_THREADS)


def multi_cpu_tests() -> set[tuple[str, str]]:
    """The `#[test]` fns of crates/ which start more than one process or thread: (file, name)."""
    found = set()
    for path in sorted((ROOT / "crates").glob("*/**/*.rs")):
        rel = path.relative_to(ROOT)
        if rel.parts[1] == "test-support" and rel.parts[2] == "src":
            continue  # the helpers themselves
        in_tests = rel.parts[2] == "tests"
        own = functions(path)
        scope = list(own)
        common = path.parent / "common"
        if in_tests and path.parent.name == "tests" and common.is_dir():
            for helper in sorted(common.glob("*.rs")):
                scope += functions(helper)
        for fn in scope:
            fn.multi = own_calls(fn, in_tests, rel.parts[1] == "voxel")
        changed = True
        while changed:
            changed = False
            for caller in scope:
                for callee in scope:
                    if callee is caller or caller.multi:
                        continue
                    # A fn of JUDGED's names is judged by its arguments alone: CALLS judges
                    # test_support's, and a file's own (a local `on_threads` of a rayon pool)
                    # by the parameters its pool or its processes take.
                    multi = callee.multi and callee.name not in JUDGED
                    if not (multi or callee.cond):
                        continue
                    # A free fn called by its name, an associated fn by its type's path or
                    # `Self::` (not a method after a `.`: its receiver's type is not known here,
                    # and the names of methods repeat from type to type).
                    if callee.owner is None:
                        call = rf"(?<![\w:.]){callee.name}\("
                    else:
                        call = rf"\b(?:{callee.owner}|Self)::{callee.name}\("
                    if callee.owner is None and re.search(
                        rf"\blet\s+(?:mut\s+)?{callee.name}\b", caller.body
                    ):
                        continue  # a closure of the caller's of that name
                    for m in re.finditer(call, caller.body):
                        args, _ = arguments(caller.body, m.end())
                        before = (len(caller.cond), caller.multi)
                        if multi or any(
                            i < len(args) and caller.judge(args[i]) for i in callee.cond
                        ):
                            caller.multi = True
                        if (len(caller.cond), caller.multi) != before:
                            changed = True
        found |= {(str(rel), fn.name) for fn in own if fn.is_test and fn.multi}
    return found


def listed(name: str, text: str) -> bool:
    """Whether the filters `text` (without white space) name the test fn `name`."""
    return f"(={name})" in text or re.search(rf"\(=[\w:]*::{name}\)", text) is not None


def main() -> int:
    with_list = "--list" in sys.argv[1:]
    profiles = tomllib.loads(CONFIG.read_text())["profile"]
    tiers = [
        o["filter"]
        for o in profiles["default"]["overrides"]
        if o.get("threads-required", 1) != 1
    ]
    expected = "|".join(f"({bare(f)})" for f in tiers)
    alone = [
        o["filter"]
        for o in profiles["ci"].get("overrides", [])
        if o.get("threads-required") == "num-test-threads"
    ]
    errors = []
    if len(alone) != 1 or bare(alone[0]) != expected:
        errors.append(
            "the list of the profile ci which runs alone is not the lists of the default "
            f"profile with threads-required, joined:\nexpected:\n{expected}\nfound:\n"
            f"{[bare(a) for a in alone]}"
        )
    errors += [
        f"{file}: {name} starts more than one process or thread but is in no list of "
        "threads-required"
        for file, name in sorted(multi_cpu_tests())
        if not listed(name, expected)
    ]
    if with_list:
        run = subprocess.run(
            [
                "cargo",
                "nextest",
                "list",
                "--workspace",
                "--run-ignored",
                "all",
                "--message-format",
                "oneline",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        tests = [line.split(None, 1) for line in run.stdout.splitlines() if " " in line]
        binaries = {b for b, _ in tests}
        names = {n.strip() for _, n in tests}
        for name in sorted(set(re.findall(r"test\(=([\w:]+)\)", expected))):
            if not any(n == name or n.endswith("::" + name) for n in names):
                errors.append(f"the lists name the test {name}, which does not exist")
        for binary in sorted(set(re.findall(r"binary_id\(([\w:-]+)\)", expected))):
            if binary not in binaries:
                errors.append(
                    f"the lists name the binary {binary}, which does not exist"
                )
    if errors:
        print(f"{CONFIG}:", *errors, sep="\n", file=sys.stderr)
        return 1
    print(
        f"{len(tiers)} lists of tests on several CPUs: those of the profile ci, and every test "
        "which starts processes or threads in them"
        + (", every name in them a test" if with_list else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
