"""A mint whose output profile's label read fails after its frame is stored still answers, and
records the version with a profile that says its labels are incomplete and why
(`serve.labelled_profile`, `ManifestFacts.labels_incomplete`). A later write of the version
whose read succeeds replaces the profile and clears the marker
(`version_store._refresh_labelled_profile`), for a raw version and for a head-hit derived one
(`current._record_head_hit_derived`). A head whose version is marked rebuilds once per recheck
window until a rebuild reads the labels (`current._labels_repair_due`). A write whose own read
fails over a labelled record answers and keeps what the record holds
(`manifest.recorded_output_options`, `serve._with_rebuilt_reads`)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from dfo_apis.datasets.admission.ledger import holding
from dfo_apis.datasets.serving.reads.serve import _with_rebuilt_reads
from dfo_apis.datasets.versions.storage.version_store import LiveHeadStore
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.materialise.output.profile import MeasuredProfile
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.doors.minting.test_definition_door import _client as definition_door_client
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as groupby_fixture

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


def _client(version_store, *, head_writer: Any = None) -> Any:
    return definition_door_client(
        graph=_graph(),
        sdmx_transport=groupby_fixture._sdmx_transport(),
        version_store=version_store,
        head_writer=head_writer,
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
        (
            GraphCapExceededError("body too large", cap_kind="bytes", cap=1, observed=2),
            "graph_error",
        ),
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
        answers = [
            groupby_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
            for options in ({"bundle": False}, _GROUPBY)
        ]
        # With no head, `/options` rebuilds the raw version and answers the rebuild's write.
        rebuilt = client.get(f"/api/datasets/{spec_id}/options")
    assert rebuilt.status_code == 200, rebuilt.text
    answers.append(rebuilt.json())

    for content_version, recorded in read.items():
        assert recorded["labels_incomplete"] is None
        assert _label_coverage(recorded["output_profile"]) == (1, 1)
        assert _recorded(version_store, spec_id, content_version) == recorded
    # Each answer offers the options the record's profile offers, as a snapshot read does.
    assert [_label_option(answer)["state"] for answer in answers] == ["available"] * 3


_PAST_RECHECK = timedelta(minutes=20)
"""Past the default 900-second recheck window, inside the maximum age."""


def _materialised_ago(version_store, spec_id: str, age: timedelta) -> None:
    """Date the head's materialisation `age` ago and confirm it now, so it stays fresh."""
    now = datetime.now(UTC)
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.subject_head SET confirmed_at = %s, materialised_at = %s "
            "WHERE subject_id = %s",
            (now.isoformat(), (now - age).isoformat(), spec_id),
        )


def test_a_marked_head_rebuilds_once_per_recheck_window_until_its_labels_are_read(
    version_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh head whose version is marked serves until it has stood a recheck window, then
    rebuilds. A rebuild whose read fails again moves the head's materialisation, so the next
    call serves from the head. The rebuild that reads the labels clears the marker, and the
    head serves from then on."""
    spec_id, sidecar = groupby_fixture._spec_id_and_sidecar()
    client = _client(version_store, head_writer=LiveHeadStore(store=version_store))

    def mint() -> dict[str, Any]:
        return groupby_fixture._mint(
            client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False}
        )

    with monkeypatch.context() as failing:
        _fail_profile_label_reads(failing, GraphReadError("graph unavailable", upstream_status=503))
        first = mint()
        inside_window = mint()
        _materialised_ago(version_store, spec_id, _PAST_RECHECK)
        failed_repair = mint()
        after_failed_repair = mint()

    assert [
        answer["trace"]["served_from"]
        for answer in (first, inside_window, failed_repair, after_failed_repair)
    ] == ["materialise", "head", "materialise", "head"]
    content_version = first["content_version"]
    assert _recorded(version_store, spec_id, content_version)["labels_incomplete"] == "graph_error"

    _materialised_ago(version_store, spec_id, _PAST_RECHECK)
    repaired = mint()
    settled = mint()

    assert repaired["trace"]["served_from"] == "materialise"
    assert repaired["content_version"] == content_version
    assert _label_option(repaired)["state"] == "available"
    assert _recorded(version_store, spec_id, content_version)["labels_incomplete"] is None
    assert settled["trace"]["served_from"] == "head"


_STORED_PROFILE = {"profile": "stored"}
_REBUILT_PROFILE = {"profile": "rebuilt"}


def _facts(profile: dict[str, object], labels_incomplete: str | None) -> ManifestFacts:
    return ManifestFacts(
        prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
        definition={},
        coverage={},
        citation={},
        trace={},
        warnings=[],
        output_profile=profile,
        labels_incomplete=labels_incomplete,
    )


@pytest.mark.parametrize(
    ("stored", "rebuilt", "profile", "marker"),
    [
        (None, None, _STORED_PROFILE, None),
        (None, "deadline", _STORED_PROFILE, None),
        ("deadline", None, _REBUILT_PROFILE, None),
        ("deadline", "graph_error", _STORED_PROFILE, "deadline"),
    ],
)
def test_a_rebuild_takes_the_profile_only_over_a_marked_one_with_its_labels_read(
    stored: str | None, rebuilt: str | None, profile: dict[str, str], marker: str | None
) -> None:
    """The record a write of a version on record carries keeps the stored profile and marker,
    unless the stored profile is marked and the rebuilt one's labels were read."""
    facts = _with_rebuilt_reads(_facts(_STORED_PROFILE, stored), _facts(_REBUILT_PROFILE, rebuilt))

    assert (facts.output_profile, facts.labels_incomplete) == (profile, marker)


_OTHER = {"code": "stat_vars_summed", "severity": "info", "message": "Summed."}
_COMBINED = {
    "code": "reporters_combined",
    "severity": "warn",
    "message": "Two.",
    "reporting_organisation_count": 2,
}


@pytest.mark.parametrize(
    ("stored", "rebuilt", "kept"),
    [
        pytest.param([_OTHER], [_COMBINED], [_OTHER, _COMBINED], id="a-verdict-the-row-lacks"),
        pytest.param([_COMBINED, _OTHER], [], [_OTHER], id="a-verdict-that-no-longer-holds"),
    ],
)
def test_a_rebuild_takes_its_reporter_verdict_over_the_stored_one(
    stored: list[dict[str, object]], rebuilt: list[dict[str, object]], kept: list[dict[str, object]]
) -> None:
    """A rebuild counts the frame's reporters again, under the policy its record is stamped
    with, so the record it writes carries that count in place of the stored reporter warning
    and keeps every other stored warning."""
    facts = _with_rebuilt_reads(
        replace(_facts(_STORED_PROFILE, None), warnings=stored),
        replace(_facts(_STORED_PROFILE, None), warnings=[_OTHER, *rebuilt]),
    )

    assert list(facts.warnings) == kept


@pytest.mark.parametrize(
    ("rebuilt_word", "word"),
    [(False, False), (True, True), (None, None)],
    ids=["rebuilt-outside", "rebuilt-within", "rebuilt-unsaid"],
)
def test_a_rebuild_that_replaces_the_trace_members_replaces_the_word_said_of_them(
    rebuilt_word: bool | None, word: bool | None
) -> None:
    """A stored profile said every StatVar of the frame was among the members its trace
    resolved. A rebuild that replaces those members keeps the stored profile, its labels read,
    and takes the rebuild's word on its own members, saying nothing where the rebuild says
    nothing, so a groupby's groups are never bound by members the word was not said of."""
    stored_profile = {**_STORED_PROFILE, "stat_vars_within_trace": True}
    rebuilt_profile = {**_REBUILT_PROFILE}
    if rebuilt_word is not None:
        rebuilt_profile["stat_vars_within_trace"] = rebuilt_word
    stored = _facts(stored_profile, None)
    rebuilt = replace(
        _facts(rebuilt_profile, None), trace={"resolved_stat_vars": [{"ref": "dcid:A"}]}
    )

    facts = _with_rebuilt_reads(stored, rebuilt)

    assert facts.trace["resolved_stat_vars"] == [{"ref": "dcid:A"}]
    assert facts.output_profile is not None
    assert facts.output_profile.get("profile") == "stored"
    assert facts.output_profile.get("stat_vars_within_trace") == word
    assert ("stat_vars_within_trace" in facts.output_profile) is (word is not None)


def test_a_rebuild_that_keeps_the_trace_members_keeps_the_stored_word() -> None:
    """A rebuild that states no members leaves the stored trace and the stored word."""
    stored = _facts({**_STORED_PROFILE, "stat_vars_within_trace": True}, None)
    rebuilt = _facts({**_REBUILT_PROFILE, "stat_vars_within_trace": False}, None)

    facts = _with_rebuilt_reads(stored, rebuilt)

    assert facts.output_profile == {**_STORED_PROFILE, "stat_vars_within_trace": True}
