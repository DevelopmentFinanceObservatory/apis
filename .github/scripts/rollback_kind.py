#!/usr/bin/env python3
"""Decide whether a deploy is a floor rollback, an ordinary rollback or a deploy.

deploy.yml runs this after the checkout of the target, before anything reads the cloud. The
floor is `FLOOR_COMMIT` in `src/dfo_apis/stores/database/rollback_preflight.py`, read from the
dispatched commit (WORKFLOW_SHA), the one place that names it.

- Without ROLLBACK=true the run is a `deploy`.
- A rollback on a branch whose history lacks the floor is `ordinary`: the floor's migrations
  have not reached it.
- A rollback to the floor itself is a `floor` rollback. The deploy then checks the databases,
  pauses the maintenance schedules and runs the floor preflight.
- A rollback to a commit strictly below the floor is refused: the floor is the oldest image
  the datasets v2 tables support.
- Any other rollback is `ordinary`, guarded by the target's own `verify-rollback`.

Env:
  TARGET        the resolved target commit -- required
  ROLLBACK      `true` on a rollback dispatch
  WORKFLOW_SHA  the dispatched commit, whose workflow runs -- required
  GITHUB_OUTPUT the step's output file -- required

A floor missing from the clone counts as off the branch, which holds only for a full history, so
a shallow or partial clone is refused.

Writes `kind=<deploy|floor|ordinary>` and `floor=<FLOOR_COMMIT>` to GITHUB_OUTPUT. Exits 1 with
`::error::` when the clone is shallow or partial, the floor cannot be read, or the target is
below it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

MODULE = "src/dfo_apis/stores/database/rollback_preflight.py"
_FLOOR = re.compile(r'^FLOOR_COMMIT = "([0-9a-f]{40})"$', re.MULTILINE)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def floor_commit(workflow_sha: str) -> str:
    """`FLOOR_COMMIT` as the dispatched commit's preflight module states it."""
    shown = _git("show", f"{workflow_sha}:{MODULE}")
    if shown.returncode != 0:
        raise LookupError(f"{workflow_sha} has no {MODULE}: {shown.stderr.strip()}")
    found = _FLOOR.findall(shown.stdout)
    if len(found) != 1:
        raise LookupError(f"{MODULE} at {workflow_sha} names {len(found)} FLOOR_COMMIT values")
    return found[0]


def _is_ancestor(older: str, newer: str) -> bool:
    ran = _git("merge-base", "--is-ancestor", older, newer)
    if ran.returncode not in (0, 1):
        raise LookupError(f"cannot compare {older} with {newer}: {ran.stderr.strip()}")
    return ran.returncode == 0


def kind(*, target: str, rollback: bool, workflow_sha: str) -> tuple[str, str]:
    """The run's kind and the floor commit."""
    floor = floor_commit(workflow_sha)
    if not rollback:
        return "deploy", floor
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        raise LookupError("the checkout is shallow; deploy.yml checks out with fetch-depth 0")
    if _git("config", "--get", "extensions.partialClone").stdout.strip():
        raise LookupError("the checkout is a partial clone, so a missing floor proves nothing")
    known = _git("cat-file", "-e", f"{floor}^{{commit}}").returncode == 0
    if not known or not _is_ancestor(floor, workflow_sha):
        return "ordinary", floor
    if target == floor:
        return "floor", floor
    if _is_ancestor(target, floor):
        raise ValueError(
            f"{target} is older than the rollback floor {floor}, the oldest image the datasets "
            "v2 tables support."
        )
    return "ordinary", floor


def main() -> int:
    try:
        found, floor = kind(
            target=os.environ["TARGET"],
            rollback=os.environ.get("ROLLBACK") == "true",
            workflow_sha=os.environ["WORKFLOW_SHA"],
        )
    except (LookupError, ValueError) as exc:
        print(f"::error::{exc}")
        return 1
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"kind={found}\nfloor={floor}\n")
    print(f"This run is a {found} (floor {floor}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
