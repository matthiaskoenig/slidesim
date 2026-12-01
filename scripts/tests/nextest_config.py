"""The CPUs of the tests in .config/nextest.toml: the list of the profile ci, whose tests run alone
on the runners of CI, is the lists of the default profile which give a test more than one CPU
(`threads-required`), joined in their order. Exits 1 with the difference if not.

Usage: python3 scripts/tests/nextest_config.py
"""

import sys
import tomllib
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / ".config" / "nextest.toml"


def bare(text: str) -> str:
    """The filter without its white space."""
    return "".join(text.split())


def main() -> int:
    config = tomllib.loads(CONFIG.read_text())
    profiles = config["profile"]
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
    if len(alone) != 1 or bare(alone[0]) != expected:
        print(
            f"{CONFIG}: the list of the profile ci which runs alone is not the lists of the "
            "default profile with threads-required, joined:",
            file=sys.stderr,
        )
        print(f"expected:\n{expected}\nfound:\n{[bare(a) for a in alone]}", file=sys.stderr)
        return 1
    print(f"{len(tiers)} lists of tests on several CPUs, alone in the profile ci: agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
