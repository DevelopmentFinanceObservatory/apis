"""Check both migration sequences independently across a PR merge."""

import subprocess
import sys
from pathlib import Path


def check(base: set[str], head: set[str]) -> None:
    seen: set[int] = set()
    for name in sorted(head):
        prefix = int(name[:4])
        if prefix in seen:
            raise ValueError(f"duplicate migration prefix in {name}")
        seen.add(prefix)
        if name not in base and any(
            (int(old[:4]) >= 1000) == (prefix >= 1000) and int(old[:4]) >= prefix for old in base
        ):
            raise ValueError(f"migration out of order in its block: {name}")


if __name__ == "__main__":
    for store in ("stores/database", "presentation/store"):
        folder = Path("src/dfo_apis") / store / "migrations"
        names = subprocess.check_output(
            ["git", "ls-tree", "--name-only", f"{sys.argv[1]}:{folder}"], text=True
        )
        check(
            {s for s in names.splitlines() if s.endswith(".sql")},
            {p.name for p in folder.glob("*.sql")},
        )
