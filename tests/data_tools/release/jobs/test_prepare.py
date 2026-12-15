"""Publishing the pointer depends on successful application preparation."""

import pytest

from dfo_data_tools.release.format import read_pointer
from tests.data_tools.release.jobs.test_job import builder as builder


def test_preparation_fails_before_pointer_and_releases_lease(builder):
    def fail(root, loaded):
        assert read_pointer(root) is None
        assert loaded.tables
        assert loaded.blobs
        raise RuntimeError("no documents")

    with pytest.raises(RuntimeError, match="no documents"):
        builder.run(prepare=fail)
    assert builder.lease_free()
    assert read_pointer(builder.root) is None
    builder.run()
    assert read_pointer(builder.root) is not None


def test_moved_revision_discards_documents_and_pointer(builder):
    writes = []

    def prepare(root, loaded):
        builder.admin.revisions = ["dc-00002"]
        return lambda: writes.append(loaded.manifest.release_id)

    builder.run(prepare=prepare)
    assert not writes
    assert read_pointer(builder.root) is None


def test_documents_write_before_the_pointer(builder):
    writes = []

    def prepare(root, loaded):
        def write():
            assert read_pointer(root) is None
            writes.append(loaded.manifest.release_id)

        return write

    builder.run(prepare=prepare)
    pointer = read_pointer(builder.root)
    assert pointer is not None
    assert writes == [pointer.release_id]


def test_installed_application_can_prepare_documents():
    from importlib.metadata import entry_points

    from dfo_apis.graph.doors.release_documents import prepare

    (provider,) = entry_points(group="dfo.release", name="prepare")
    assert provider.load() is prepare
