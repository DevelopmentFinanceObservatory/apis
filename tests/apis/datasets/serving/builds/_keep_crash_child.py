"""A process that keeps a v2 version and kills itself with SIGKILL once the first object has
landed in the pinned bucket, for `test_keeping_live`. A real crash runs no `finally` block, so
neither does this one.

Usage: `python -m tests.apis.datasets.serving.builds._keep_crash_child <database> <working dir>
<pinned dir> <version id>`.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from pathlib import Path
from typing import override

from dfo_apis.datasets.serving.builds.keeping import Holder, keep
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.write_grants import WriteGrant
from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects
from tests.apis.stores.database import live_database


class _DieAfterFirstCopy(DirectoryCopies):
    """Copies run one at a time, so the process dies with one object landed."""

    _one_at_a_time = threading.Lock()

    @override
    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        with self._one_at_a_time:
            created = super().copy(object_name, grant=grant, size=size, sha256=sha256)
            if created:
                sys.stdout.flush()
                os.kill(os.getpid(), signal.SIGKILL)
            return created


def main(argv: list[str]) -> None:
    database, working, pinned, version_id = argv[:4]
    live_database._active = database
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(
        connect=live_database.connect_live_as(runtime) if runtime else live_database.connect_live,
        size=1,
    )
    copies = _DieAfterFirstCopy(DirectoryObjects(Path(working)), Path(pinned))
    keep(
        LiveDatasetStore(connections=pool),
        copies,
        version_id=version_id,
        holder=Holder(kind="component", id="cmp_crashed"),
    )
    raise SystemExit("the keep finished without copying an object")


if __name__ == "__main__":
    main(sys.argv[1:])
