"""Refuse a changed answer contract under an already published memo version."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_KEYS = Path("src/search/engine/memo_keys.py")


def _contract(source: str) -> tuple[int, str]:
    fields = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"ANSWER_VERSION", "ANSWER_CONTRACT_SHA256"}
    }
    return fields["ANSWER_VERSION"], fields["ANSWER_CONTRACT_SHA256"]


def check_version(base: str, current: str) -> None:
    """Check that the version moves forward when the tested fingerprint changes."""
    version, digest = _contract(current)
    previous, old_digest = _contract(base)
    if version < previous or (digest != old_digest and version == previous):
        raise SystemExit("Increase ANSWER_VERSION before changing the answer contract.")


def main(base: str) -> None:
    """Read the actual PR base, including when its parent is outside a shallow checkout."""
    if subprocess.check_output(["git", "ls-tree", base, "--", str(_KEYS)]):
        before = subprocess.check_output(["git", "show", f"{base}:{_KEYS}"], text=True)
        check_version(before, _KEYS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1])
