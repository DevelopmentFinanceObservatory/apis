"""A mint whose output profile's label read fails after its frame is stored still answers, and
records the version with a profile that says its labels are incomplete and why
(`serve.labelled_profile`, `ManifestFacts.labels_incomplete`). A later write of the version
whose read succeeds replaces the profile and clears the marker
(`version_store._refresh_labelled_profile`), for a raw version and for a head-hit derived one
(`current._record_head_hit_derived`). A head whose version is marked rebuilds once per recheck
window until a rebuild reads the labels (`current._labels_repair_due`). A write whose own read
fails over a labelled record answers and keeps what the record holds
(`manifest.recorded_output_options`, `serve.with_rebuilt_reads`)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.serving.reads.serve import with_rebuilt_reads
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts

"""Past the default 900-second recheck window, inside the maximum age."""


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
    facts = with_rebuilt_reads(_facts(_STORED_PROFILE, stored), _facts(_REBUILT_PROFILE, rebuilt))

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
    facts = with_rebuilt_reads(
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

    facts = with_rebuilt_reads(stored, rebuilt)

    assert facts.trace["resolved_stat_vars"] == [{"ref": "dcid:A"}]
    assert facts.output_profile is not None
    assert facts.output_profile.get("profile") == "stored"
    assert facts.output_profile.get("stat_vars_within_trace") == word
    assert ("stat_vars_within_trace" in facts.output_profile) is (word is not None)


def test_a_rebuild_that_keeps_the_trace_members_keeps_the_stored_word() -> None:
    """A rebuild that states no members leaves the stored trace and the stored word."""
    stored = _facts({**_STORED_PROFILE, "stat_vars_within_trace": True}, None)
    rebuilt = _facts({**_REBUILT_PROFILE, "stat_vars_within_trace": False}, None)

    facts = with_rebuilt_reads(stored, rebuilt)

    assert facts.output_profile == {**_STORED_PROFILE, "stat_vars_within_trace": True}
