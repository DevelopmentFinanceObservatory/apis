"""Read a boolean app setting from a Cloud Run revision's environment, as the app reads it.

The app's surface flags (`dfo_apis.app._SurfaceFlags`) are pydantic settings: the variable's
name matches in any case, and a value is on when, stripped and lowercased, it is `1` or `true`.
Any other value, an empty one, and an unset variable are off. `flag_is_on` applies the same
rule to the revision's serving container, the only container or the one that declares
`ports`. It raises `Unresolved` for what the app's own reading cannot be known from: a value
taken from a secret or a file (`valueFrom`), matching entries that disagree, or no single
serving container.

Usage: `revision_flag.py NAME < revision.json`, with the JSON that `gcloud run revisions
describe --format=json` prints. Prints `true` or `false`, or exits 1 with the reason on stderr.
"""

from __future__ import annotations

import json
import sys

TRUTHY = frozenset({"1", "true"})


class Unresolved(ValueError):
    """The revision's environment does not settle the flag's value."""


def _serving_container(revision: dict) -> dict:
    containers = (revision.get("spec") or {}).get("containers") or []
    if len(containers) == 1:
        return containers[0]
    ingress = [c for c in containers if c.get("ports")]
    if len(ingress) != 1:
        raise Unresolved(
            f"the revision has {len(containers)} containers and {len(ingress)} declare ports,"
            " so no one container serves"
        )
    return ingress[0]


def flag_is_on(revision: dict, name: str) -> bool:
    """Whether the app in `revision` reads the boolean setting `name` as on."""
    for container in (revision.get("spec") or {}).get("containers") or []:
        for entry in container.get("env") or []:
            if (entry.get("name") or "").lower() == name.lower() and "valueFrom" in entry:
                raise Unresolved(
                    f"{entry.get('name')} takes its value from a source, not a literal"
                )
    readings = {
        (entry.get("value") or "").strip().lower() in TRUTHY
        for entry in _serving_container(revision).get("env") or []
        if (entry.get("name") or "").lower() == name.lower()
    }
    if len(readings) > 1:
        raise Unresolved(f"{name} is set more than once, to values the app reads differently")
    return readings.pop() if readings else False


def main() -> int:
    try:
        revision = json.load(sys.stdin)
        print("true" if flag_is_on(revision, sys.argv[1]) else "false")
    except (Unresolved, ValueError, AttributeError, IndexError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
