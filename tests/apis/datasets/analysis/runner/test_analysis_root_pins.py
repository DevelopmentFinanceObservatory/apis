"""A dataset root that pins a file (`DatasetRoot.artifact_digest`): the frame-layout file its
version links for the rendering it names. It reads while that link holds the pinned file,
whatever file the run then reads, refuses `artifact_expired` once the link names another file or
none that is served, and keys its answer apart from the same root unpinned. An unpinned root
states no pin."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from dfo_apis.datasets.analysis.recipes.root_options import RootRendering
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    HeadFrameUnreadable,
    PinnedFileReplaced,
    PinnedRootRevoked,
    RootExpired,
    RootNotStored,
    RootPin,
    SpecRoot,
)
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked

_PIN = RootPin(spec_id="s", content_version="cv", artifact_digest="sha256:" + "a" * 64)


# The renderings a root names, with the step's `group_by`: as read, summed by the planner over
# the version's two StatVars, and cut of party totals and summed.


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
            HeadFrameUnreadable(
                spec_id="s", content_version="cv", artifact_digest="d", reason="gone", pin=_PIN
            ),
            "newest",
            id="head-frame-unreadable",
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
    """A root's JSON form tells request roots apart (`analysis._root_key`), so an unpinned
    root's form holds no `artifact_digest` member."""
    assert "artifact_digest" not in root.model_dump()
    assert "artifact_digest" not in root.model_dump_json()


# The points where a disturbance lands: the start of each plan of a root, of each look-up of
# the pin and of the version's records within a plan, of each source's location of a root,
# and of each read of a located root.
# The shapes whose answer reads the pinned file. The others read a rendering derived from the
# pin's version, which the pin vouches for at resolution.
# The points each shape's undisturbed request reaches, as resolution reaches them now. A
# refactor that renames or folds a method `_DISTURBED_AT` names reaches fewer, and the test
# would disturb fewer pass boundaries while it still passed.
