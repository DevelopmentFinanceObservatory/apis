"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from dfo_apis.datasets.doors.v1.routes import classify_datasets_exception
from dfo_apis.datasets.store_errors import (
    StoredFrameUnreadable,
)


def test_no_datasets_door_classifies_an_unreadable_stored_frame():
    """It answers the platform's `internal_error`, as a stored canonical frame that does not
    decode does, so its detail carries nothing of the artifact."""
    exc = StoredFrameUnreadable(digest="sha256:exemplar")

    assert classify_datasets_exception(exc) is None
