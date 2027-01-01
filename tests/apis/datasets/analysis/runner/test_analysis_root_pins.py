"""A dataset root that pins a file (`DatasetRoot.artifact_digest`): the frame-layout file its
version links for the rendering it names. It reads while that link holds the pinned file,
whatever file the run then reads, and refuses `artifact_expired` once the link names another
file or none that is served. An unpinned root states no pin."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from dfo_apis.datasets.analysis.recipes.root_options import RootRendering
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    PinnedFileReplaced,
    PinnedRootRevoked,
    RootExpired,
    RootNotStored,
    RootPin,
    SpecRoot,
)
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked

_PIN = RootPin(spec_id="s", content_version="cv", artifact_digest="sha256:" + "a" * 64)


@pytest.mark.parametrize(
    ("refusal", "advice"),
    [
        pytest.param(PinnedFileReplaced(pin=_PIN, linked=None), "same_version", id="link-moved"),
        pytest.param(
            PinnedFileReplaced(pin=replace(_PIN, posted=False), linked=None),
            "newest",
            id="link-moved-under-a-resolved-version",
        ),
        pytest.param(
            RootExpired(spec_id="s", content_version="cv", reason="gone", pin=_PIN),
            "newest",
            id="read-failed",
        ),
        pytest.param(
            RootNotStored(spec_id="s", content_version="cv", reason="none", pin=_PIN),
            "newest",
            id="not-stored",
        ),
        pytest.param(
            PinnedRootRevoked(
                SnapshotRevoked(id="s", content_version="cv", reason=None),
                artifact_digest="d",
            ),
            "newest",
            id="revoked",
        ),
    ],
)
def test_a_pinned_refusal_says_what_its_fix_advises(refusal: Any, advice: str) -> None:
    assert refusal.fix["advice"] == advice
    assert refusal.fix["content_version"] == "cv"


@pytest.mark.parametrize(
    "root",
    [
        DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32),
        SpecRoot(spec_id="spec_" + "a" * 32, rendering=RootRendering(columns=())),
    ],
    ids=["dataset", "spec"],
)
def test_an_unpinned_root_states_no_artifact_digest(root: DatasetRoot | SpecRoot) -> None:
    """A root's JSON form tells request roots apart, so an unpinned root's form holds no
    `artifact_digest` member."""
    assert "artifact_digest" not in root.model_dump()
    assert "artifact_digest" not in root.model_dump_json()
