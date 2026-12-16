"""Document reads participate in release dependency backoff and revision checks."""

import pytest

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import CatalogueArtifactError
from dfo_data_tools.release.format import read_pointer
from tests.data_tools.release.jobs.test_job import _named, _outcome
from tests.data_tools.release.jobs.test_job import builder as builder


@pytest.mark.parametrize(
    ("failure", "dependency"),
    [
        (GraphReadError("UN outage"), "mixer"),
        (TimeoutError("schema deadline"), "mixer"),
        (CatalogueArtifactError("unreadable catalogue"), "bucket"),
        (FileNotFoundError("missing object"), "bucket"),
    ],
)
def test_prepare_outage_backs_off(builder, failure, dependency):
    def fail(root, loaded):
        raise failure

    builder.run(prepare=fail)
    events = builder.events()
    assert _outcome(events) == "unavailable"
    (event,) = _named(events, "graph_release_unavailable")
    assert event["unavailable"][0]["dependency"] == dependency
    assert "prepare" in event["phases"]
    assert read_pointer(builder.root) is None
    assert builder.lease_free()
    assert _outcome(builder.tick()) == "unavailable_backoff"


def test_recheck_discards_prepare_outage_if_revision_moved(builder):
    def fail(root, loaded):
        builder.admin.revisions = ["dc-00002"]
        raise GraphReadError("revision no longer serving")

    builder.run(prepare=fail)
    events = builder.events()
    assert _outcome(events) == "serving_revision_moved"
    assert not _named(events, "graph_release_unavailable")
    assert not builder.state().get("last_unavailable")
    assert builder.lease_free()
    assert read_pointer(builder.root) is None
