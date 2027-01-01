"""Pin or release the serving graph release, or retry inputs the builder recorded as failed:

    python -m dfo_data_tools.release.jobs.hold set <release_id> | clear | retry

All three take the builder's lease, so pruning cannot delete the selected release.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from pydantic import Field

from dfo_data_tools.platform.publication.jobs import (
    AliasOnlySettings,
    acquire_lease,
    emit,
    new_build_id,
    release_lease,
)
from dfo_data_tools.release.format import ReleaseFormatError
from dfo_data_tools.release.jobs.job import StateConflict, clear_failed
from dfo_data_tools.release.jobs.publish import HoldError, clear_hold, hold_release

LEASE_TTL_SECONDS: Final[float] = 900.0
"""A hold killed mid-run keeps builds waiting this long."""

WRITE_MARGIN_SECONDS: Final[float] = 420.0
"""Lease time that must remain when the pointer write starts: the write and its confirming read take
up to 180 s each, plus 60 s of clock skew. A builder reclaiming the lease then finds the write
finished, so its prune keeps the held release.
"""


class HoldSettings(AliasOnlySettings):
    release_uri: str = Field(min_length=1, alias="GRAPH_RELEASE_URI")


def main(argv: Sequence[str] | None = None, *, clock: Callable[[], float] = time.monotonic) -> int:
    parser = argparse.ArgumentParser(prog="python -m dfo_data_tools.release.jobs.hold")
    parser.add_argument(
        "--local-dir", type=Path, help="act on this local directory in place of GRAPH_RELEASE_URI"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    held = commands.add_parser("set", help="point at a release and hold it")
    held.add_argument("release_id")
    commands.add_parser("clear", help="lift the hold")
    commands.add_parser("retry", help="build the last failed inputs again")
    args = parser.parse_args(argv)

    overrides = {"release_uri": args.local_dir.resolve().as_uri()} if args.local_dir else {}
    root = HoldSettings(**overrides).release_uri
    # Read before the lease is taken, so the deadline errs early.
    write_by = clock() + LEASE_TTL_SECONDS - WRITE_MARGIN_SECONDS
    lease = acquire_lease(root, build_id=new_build_id(), ttl_seconds=LEASE_TTL_SECONDS)
    if lease is None:
        print(
            f"dfo_data_tools.release.jobs.hold {args.command}: a build holds the lease at {root}; "
            "nothing was written. Retry once it finishes.",
            file=sys.stderr,
        )
        return 1
    try:
        if args.command == "retry":
            emit("graph_release_retry", inputs=clear_failed(root))
            return 0
        if args.command == "set":
            pointer = hold_release(root, args.release_id, write_by=write_by, clock=clock)
        else:
            pointer = clear_hold(root, write_by=write_by, clock=clock)
    except (HoldError, ReleaseFormatError, StateConflict) as exc:
        print(f"dfo_data_tools.release.jobs.hold {args.command}: {exc}", file=sys.stderr)
        return 1
    finally:
        release_lease(root, lease)
    emit("graph_release_hold", release_id=pointer.release_id, hold=pointer.hold)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["LEASE_TTL_SECONDS", "WRITE_MARGIN_SECONDS", "HoldSettings", "main"]
