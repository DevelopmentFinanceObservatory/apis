"""Publication and pass helpers shared by v2 component tests."""

import hashlib
import io
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_apis.datasets.serving.builds.publication import Published
from dfo_apis.presentation.components.component_pass import PassDeps, run_component_pass
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from tests.apis.datasets.serving.builds._support import (
    _built,
    _claimed,
    grant_for,
    publish_registered,
)
from tests.apis.datasets.test_component_retention_live import _DATASET

_NOW = datetime.now(UTC) - timedelta(hours=2)


def _publish(store, copies, jobs, version_id, *, series="region", groups=1, step=0):
    data = io.BytesIO()
    # Each row carries the canonical columns a served frame row requires.
    frame = {
        STAT_VAR_COLUMN: ["Amount_ODA"] * groups,
        TIME_PERIOD_COLUMN: ["2024"] * groups,
        VALUE_COLUMN: list(range(groups)),
        series: [str(n) for n in range(groups)],
    }
    pq.write_table(pa.table(frame), data)
    payload = data.getvalue()
    object_name = f"{version_id}/job_1.1/parquet"
    with copies.source.create(
        object_name, grant=grant_for(copies.source, object_name), content_type="application/parquet"
    ) as sink:
        sink.write(payload)
    built = _built(
        _DATASET,
        read_at=_NOW + timedelta(minutes=step),
        version_id=version_id,
        files={
            "parquet": v2.RecordedFile(
                object_name, len(payload), hashlib.sha256(payload).hexdigest()
            )
        },
    )
    result = publish_registered(store, job=_claimed(jobs, _DATASET), built=built, serving=None)
    assert isinstance(result, Published)
    return result


class _NoLabels:
    """An `EnrichmentLookup` that knows no node, so every label cell is empty."""

    def lookup(self, refs, *, deadline=None):
        return {ref: {} for ref in refs}


PASS_LABELS = SimpleNamespace(enrichment=_NoLabels(), code_index=None, deadline=None)
"""The label read a test pass projects rows through (`PassDeps.definition`)."""


def _run(presentation, store, copies, jobs, published):
    assert published.pass_job is None
    pending = published.component_pass_job
    assert pending is not None
    job = jobs.claim(pending.id, submission_count=pending.submission_count)
    assert job is not None
    deps = PassDeps(
        presentation,
        store,
        copies,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        definition=PASS_LABELS,
    )
    assert run_component_pass(job=job, deps=deps)
    assert jobs.get(job.id).status == "succeeded"
