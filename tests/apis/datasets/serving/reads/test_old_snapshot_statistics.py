"""Old inline statistics do not become series counts on a stored snapshot."""

from __future__ import annotations

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads.snapshots import read_snapshot_manifest
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._snapshot_doubles import (
    _NOW,
    FakeSnapshotReader,
    FakeSpecReader,
    _store_and_locate,
    _version,
    version_body,
)
from tests.apis.datasets._version_facts import facts_from_body


def test_an_old_records_inline_statistics_key_is_dropped_not_translated():
    """A legacy inline `statistics` key is dropped; `series_count` stays unset."""
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"inline-statistics-body")
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv1"): _version(
                facts=facts_from_body(
                    {**version_body(), "statistics": [{"stat_var": "dcid:GrantA"}]}
                )
            )
        },
        locations={("spec_a", "cv1"): [location]},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert manifest.series_count is None
