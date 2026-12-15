"""A process that runs a v2 build attempt and kills itself with SIGKILL at one point, for
`test_build_crash_live`. A real crash runs no `finally` block, so neither does this one.

Usage: `python -m tests.apis.datasets.serving.builds._crash_child <database> <bucket dir>
<point> <dataset> [<job id> <submission>]`. `<point>` is one of:

- `after_202`: create the inline job, as a version request does before it answers `202`, print
  its id and die.
- `after_upload`: claim the job, build, and die once the attempt's files are written.
- `before_version_row`: claim the job, build, and die inside the publication transaction before
  the version row is written.
- `before_dispatch`: claim the job, build and publish, and die as the first file job the
  publication left is dispatched.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from dfo_apis.datasets.doors.worker.v2_jobs import run_build_job
from dfo_apis.datasets.serving.builds import build as build_module
from dfo_apis.datasets.serving.builds import publication as publication_module
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.release.serving.service import get_release_service
from tests.apis.datasets.serving.builds._support import DirectoryObjects, build_deps
from tests.apis.stores.database import live_database
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue


def _die(*_args: object, **_kwargs: object) -> None:
    sys.stdout.flush()
    os.kill(os.getpid(), signal.SIGKILL)


def main(argv: list[str]) -> None:
    database, bucket, point, dataset = argv[:4]
    live_database._active = database
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(
        connect=live_database.connect_live_as(runtime) if runtime else live_database.connect_live,
        size=2,
    )
    store = LiveDatasetStore(connections=pool)
    jobs = LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)
    if point == "after_202":
        job, _ = jobs.create_or_join(
            kind="build",
            dataset=dataset,
            mode="latest",
            build_rule="r1",
            estimate=Estimate(rows=2, requests=1),
            inline=True,
        )
        print(job.id, flush=True)
        _die()
    job_id, submission = argv[4], int(argv[5])
    if point == "after_upload":
        written = build_module.write_version_files

        def write_then_die(*args, **kwargs):
            written(*args, **kwargs)
            _die()

        build_module.write_version_files = write_then_die  # ty: ignore[invalid-assignment]
    elif point == "before_version_row":
        publication_module._write_version = _die  # ty: ignore[invalid-assignment]
    elif point != "before_dispatch":
        raise SystemExit(f"unknown point {point!r}")
    claimed = jobs.claim(job_id, submission_count=submission)
    assert claimed is not None
    with bound_catalogue(FakeCatalogue()), bound_served_release(get_release_service()):
        run_build_job(
            job=claimed,
            job_store=jobs,
            deps=build_deps(store),
            services=BuildServices(
                store=store, objects=DirectoryObjects(Path(bucket)), dispatch=_die
            ),
        )
    raise SystemExit("the build finished without reaching its crash point")


if __name__ == "__main__":
    main(sys.argv[1:])
