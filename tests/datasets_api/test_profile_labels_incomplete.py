"""A mint whose output profile's label read fails after its frame is stored still answers, and
records the version with a profile that says its labels are incomplete and why
(`serve.labelled_profile`, `ManifestFacts.labels_incomplete`). A later write of the version
whose read succeeds replaces the profile and clears the marker
(`version_store._refresh_labelled_profile`), for a raw version and for a head-hit derived one
(`current._record_head_hit_derived`)."""

from __future__ import annotations

from typing import Any

import pytest

from datasets_api.ledger import holding
from dc_graph import GraphDeadlineExceededError, GraphReadError
from materialise.profile import MeasuredProfile

from . import test_serve_groupby_collapse as groupby_fixture
from ._graph_doubles import FakeMintGraphReader
from .test_definition_door import _client as definition_door_client

_GROUPBY = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}


def _graph() -> FakeMintGraphReader:
    """The collapse fixture's graph, which also names the recipient, so a read profile covers
    its label."""
    return FakeMintGraphReader(
        arcs={
            groupby_fixture._MEMBER_A: {**groupby_fixture._MEMBER_ARCS, "testAxis": ("TestAxisA",)},
            groupby_fixture._MEMBER_B: {**groupby_fixture._MEMBER_ARCS, "testAxis": ("TestAxisB",)},
            groupby_fixture._RECIPIENT: {"name": ("Kenya",)},
        },
        labels={"OECD_DAC2A": "OECD DAC2a", groupby_fixture._RECIPIENT: "Kenya"},
    )


def _client(version_store) -> Any:
    return definition_door_client(
        graph=_graph(),
        sdmx_transport=groupby_fixture._sdmx_transport(),
        version_store=version_store,
        code_index=groupby_fixture._code_index(),
        coverage=groupby_fixture._coverage_service(),
    )


def _fail_profile_label_reads(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Make every output profile label read made holding no reservation raise `error`: the
    read a serve makes once its frame and statistics are stored. A build's own read under its
    reservation and a render's label reads go on as before."""
    labelled = MeasuredProfile.labelled

    def failing(self: MeasuredProfile, *args: Any, **kwargs: Any) -> Any:
        if not holding():
            raise error
        return labelled(self, *args, **kwargs)

    monkeypatch.setattr(MeasuredProfile, "labelled", failing)


def _recorded(version_store, spec_id: str, content_version: str) -> dict[str, Any]:
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT output_profile, labels_incomplete, immutable_body "
            "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    return dict(row)


def _label_coverage(profile: dict[str, Any]) -> tuple[int, int] | None:
    """The recipient column's `(entities, covered)` label coverage, `None` when unlisted."""
    for entry in profile["enrichments"]:
        if entry["column"] == "recipient" and entry["field"] == "label":
            return entry["entities"], entry["covered"]
    return None


def _label_option(manifest: dict[str, Any]) -> dict[str, Any]:
    (option,) = [
        option
        for option in manifest["output_options"]["enrichments"]
        if option["token"] == "recipient_label"
    ]
    return option


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (GraphDeadlineExceededError("deadline passed"), "deadline"),
        (GraphReadError("graph unavailable", upstream_status=503), "graph_error"),
    ],
)
def test_a_failed_label_read_records_the_version_marked_and_a_rebuild_clears_it(
    version_store, monkeypatch: pytest.MonkeyPatch, error: Exception, reason: str
) -> None:
    """The mint answers. Its version records a profile whose recipient label counts the one
    recipient as missing, marked with why the read failed, and the response offers the label
    as partial. A rebuild of the same version, whose read succeeds, stores the read profile in
    the column and the body and clears the marker."""
    spec_id, sidecar = groupby_fixture._spec_id_and_sidecar()
    with monkeypatch.context() as failing:
        _fail_profile_label_reads(failing, error)
        first = groupby_fixture._mint(
            _client(version_store), spec_id=spec_id, sidecar=sidecar, options={"bundle": False}
        )

    marked = _recorded(version_store, spec_id, first["content_version"])
    assert marked["labels_incomplete"] == reason
    assert _label_coverage(marked["output_profile"]) == (1, 0)
    option = _label_option(first)
    assert (option["state"], option["coverage"]) == ("partial", {"entities": 1, "covered": 0})

    # The client writes no head, so this mint builds the version again.
    again = groupby_fixture._mint(
        _client(version_store), spec_id=spec_id, sidecar=sidecar, options={"bundle": False}
    )

    assert again["content_version"] == first["content_version"]
    refreshed = _recorded(version_store, spec_id, first["content_version"])
    assert refreshed["labels_incomplete"] is None
    assert _label_coverage(refreshed["output_profile"]) == (1, 1)
    assert refreshed["immutable_body"]["output_profile"] == refreshed["output_profile"]
    assert _label_option(again)["state"] == "available"


def test_a_failed_label_read_of_a_head_hit_collapse_records_it_marked_and_a_render_clears_it(
    version_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A groupby collapse rendered from a recorded base answers when its profile's label read
    fails, and records the collapse marked. Its next render records it again with the labels
    read, which replaces the profile and clears the marker."""
    spec_id, sidecar = groupby_fixture._spec_id_and_sidecar()
    client = _client(version_store)
    base = groupby_fixture._mint(
        client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False}
    )
    with monkeypatch.context() as failing:
        _fail_profile_label_reads(failing, GraphDeadlineExceededError("deadline passed"))
        collapsed = groupby_fixture._mint(
            client, spec_id=spec_id, sidecar=sidecar, options=_GROUPBY
        )

    assert collapsed["content_version"] != base["content_version"]
    marked = _recorded(version_store, spec_id, collapsed["content_version"])
    assert marked["labels_incomplete"] == "deadline"
    assert _label_coverage(marked["output_profile"]) == (1, 0)
    assert _label_option(collapsed)["state"] == "partial"

    again = groupby_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=_GROUPBY)

    assert again["content_version"] == collapsed["content_version"]
    refreshed = _recorded(version_store, spec_id, collapsed["content_version"])
    assert refreshed["labels_incomplete"] is None
    assert _label_coverage(refreshed["output_profile"]) == (1, 1)
    assert refreshed["immutable_body"]["output_profile"] == refreshed["output_profile"]


def test_a_failed_label_read_leaves_a_read_profile_on_record(
    version_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version recorded with its labels read keeps its profile when a later build of it,
    raw or a head-hit collapse, fails the read: only a read of the labels moves a profile."""
    spec_id, sidecar = groupby_fixture._spec_id_and_sidecar()
    client = _client(version_store)
    base = groupby_fixture._mint(
        client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False}
    )
    collapsed = groupby_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=_GROUPBY)
    read = {
        version["content_version"]: _recorded(version_store, spec_id, version["content_version"])
        for version in (base, collapsed)
    }

    with monkeypatch.context() as failing:
        _fail_profile_label_reads(failing, GraphDeadlineExceededError("deadline passed"))
        groupby_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
        groupby_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=_GROUPBY)

    for content_version, recorded in read.items():
        assert recorded["labels_incomplete"] is None
        assert _label_coverage(recorded["output_profile"]) == (1, 1)
        assert _recorded(version_store, spec_id, content_version) == recorded
