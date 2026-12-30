"""The description of a dataset version that stores none, made when it is read from the version's
manifest, the figures of its rows and today's code index (`backfill_record`).

The record names its basis `backfill` and the code index it derived dimensions through. A
dimension is partial when a variable with data has left the index, and the population admitted at
mint is kept whole. A manifest stored without observation counts reads `with_data` as unknown,
and one without a family member count takes its resolved variables as the population. Stored
documentation gives a source's download date and pipeline steps. The figures of the rows are
unknown where the rows are not read. Stored warning codes become the steps and caveats
`WARNING_DESTINATIONS` routes them to, and one naming nothing readable, or a code the trace has no
step for, is left out and listed.
"""

from __future__ import annotations

import copy
from datetime import UTC, date, datetime
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.versions.manifests.description_facts import series_figures
from dfo_apis.datasets.versions.manifests.description_record import (
    BackfilledRecord,
    backfill_record,
    served_record,
)
from dfo_apis.datasets.versions.manifests.origin import (
    un_unavailable_warnings,
    withheld_by_registry_warning,
)
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.description.records.facts import CaveatFact, DescriptionRecord
from dfo_data_tools.indexes.binding.catalogue import UnBlockedPlaces
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets import _groupby_doubles as family_fixture_fixtures
from tests.apis.datasets._description_doubles import FAMILY_AXIS
from tests.apis.datasets._version_facts import facts_from_body, golden_cases

_BACKFILL_AT = datetime(2026, 10, 20, 6, 0, tzinfo=UTC)
# The family fixture's definition, whose stored bodies these versions are.
_SPEC_ID = family_fixture_fixtures._spec_id_and_sidecar()[0]
_STALE_STAMP = {
    "content_hash": "sha256:the-mints-index",
    "exported_at": "2026-09-01T00:00:00Z",
    "graph_endpoint": "https://fixture.example.org",
}
_GONE = "FamilyMemberGone"
_DOCUMENTED_AT_MINT = {
    "last_update": "2026-10-08",
    "transformation_log": [
        {"transformation": "Filter to bilateral flows", "description": "Keeps bilateral rows."}
    ],
}


def _entry(stat_var: str, observations: int | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"ref": f"dcid:{stat_var}", "roles": ["recipient"]}
    if observations is not None:
        entry["observation_count"] = observations
    return entry


def _family_body(
    *,
    prepared_at: str = "2026-10-08T09:00:00Z",
    entries: list[dict[str, Any]] | None = None,
    family_member_count: int | None = 5,
    documentation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A stored body of the family fixture's definition, as a mint of `prepared_at` held it."""
    body = copy.deepcopy(golden_cases()["definition"]["body"])
    _spec_id, sidecar = family_fixture_fixtures._spec_id_and_sidecar()
    body["definition"] = {"identity": sidecar["identity"], "schema_version": 1, "spec_id": _SPEC_ID}
    body["prepared_at"] = prepared_at
    body["series_count"] = 2
    body["trace"]["resolved_stat_vars"] = (
        entries
        if entries is not None
        else [
            _entry(family_fixture_fixtures._MEMBER_A, 3),
            _entry(family_fixture_fixtures._MEMBER_B, 0),
            _entry(_GONE, 2),
        ]
    )
    body["trace"]["family_member_count"] = family_member_count
    body["trace"]["code_index_stamp"] = _STALE_STAMP
    source = {**body["citation"]["sources"][0], "documentation": documentation}
    body["citation"] = {"text": source["label"], "sources": [source]}
    return body


def _read(body: dict[str, Any], *, frame: Frame | None = None) -> BackfilledRecord:
    return backfill_record(
        StoredVersion(
            subject_id=_SPEC_ID,
            subject_kind="spec",
            content_version="cv_" + "2b" * 16,
            schema_version=1,
            facts=facts_from_body(body),
        ),
        statistics=None if frame is None else series_figures(frame, continuing=()),
        code_index=family_fixture_fixtures._code_index(),
        backfilled_at=_BACKFILL_AT,
    )


def _backfilled(body: dict[str, Any], *, frame: Frame | None = None) -> DescriptionRecord:
    """The record `body`'s version is given, with the figures of `frame` where it is read."""
    return _read(body, frame=frame).record


def test_a_backfilled_record_names_its_basis_and_todays_index() -> None:
    record = _backfilled(_family_body())

    assert record.basis == "backfill"
    assert record.index_stamp is not None
    assert (
        record.index_stamp.content_hash == family_fixture_fixtures._code_index().stamp.content_hash
    )
    assert record.evidence.prepared == date(2026, 10, 8)
    assert record.series.series == 2


def test_a_dimension_is_partial_when_a_variable_with_data_left_the_index() -> None:
    """Of three resolved variables, `FamilyMemberB` holds no data and `FamilyMemberGone`, which
    holds data, is gone from today's index. The population is the family's five members."""
    record = _backfilled(_family_body())

    assert record.variables is not None
    assert (
        record.variables.admitted_at_mint,
        record.variables.admitted_from,
        record.variables.with_data,
    ) == (5, "family_member_count", 2)
    assert record.variables.dimensions is not None
    (axis,) = [dim for dim in record.variables.dimensions if dim.property == FAMILY_AXIS]
    assert axis.partial is True
    assert [(value.value, value.variables) for value in axis.values] == [("TestAxisA", 1)]


def test_a_dimension_is_whole_when_only_variables_without_data_left_the_index() -> None:
    body = _family_body(
        entries=[
            _entry(family_fixture_fixtures._MEMBER_A, 3),
            _entry(family_fixture_fixtures._MEMBER_B, 1),
            _entry(_GONE, 0),
        ]
    )

    record = _backfilled(body)

    assert record.variables is not None
    assert record.variables.dimensions is not None
    (axis,) = [dim for dim in record.variables.dimensions if dim.property == FAMILY_AXIS]
    assert axis.partial is False
    assert [(value.value, value.variables) for value in axis.values] == [
        ("TestAxisA", 1),
        ("TestAxisB", 1),
    ]


def test_a_body_without_observation_counts_or_a_member_count_keeps_its_population() -> None:
    body = _family_body(
        entries=[
            _entry(stat_var, None)
            for stat_var in (
                family_fixture_fixtures._MEMBER_A,
                family_fixture_fixtures._MEMBER_B,
                _GONE,
            )
        ],
        family_member_count=None,
    )

    record = _backfilled(body)

    assert record.variables is not None
    assert (
        record.variables.admitted_at_mint,
        record.variables.admitted_from,
        record.variables.with_data,
    ) == (3, "resolved_variables", None)


def test_labels_read_from_todays_index_carry_the_backfill_date() -> None:
    record = _backfilled(_family_body())

    labels = {(label.ref, label.label): label.read for label in record.evidence.labels}
    assert labels[("TestAxisA", "Axis value A")] == _BACKFILL_AT.date()


def test_documentation_a_mint_read_gives_the_download_date_and_pipeline_steps() -> None:
    record = _backfilled(_family_body(documentation=_DOCUMENTED_AT_MINT))

    (source,) = record.evidence.sources
    assert source.downloaded == date(2026, 10, 8)
    assert source.pipeline_steps is not None
    assert [step.title for step in source.pipeline_steps] == ["Filter to bilateral flows"]


_PLACES = ("country/KEN", "country/TGO")
_PERIODS = ("2019", "2020")
_FACET = {"measurementMethod": "Estimated", "provenance": "dc/base/Fixture", "unit": "USDollar"}


def _two_series() -> Frame:
    """Two estimated series of `FamilyMemberA`, 2019 to 2020."""
    return build_frame(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": f"dcid:{family_fixture_fixtures._MEMBER_A}",
                "recipient": place,
                "time_period": period,
                "value": 1.0,
                **_FACET,
            }
            for place in _PLACES
            for period in _PERIODS
        ],
    )


@pytest.mark.parametrize("held", ["read", "not-read"])
def test_series_facts_come_from_the_rows_where_they_are_read(held: str) -> None:
    body = _family_body()

    record = _backfilled(body, frame=_two_series() if held == "read" else None)

    series = record.series
    assert (series.series, series.rows) == (2, body["coverage"]["rows"])
    figures = (
        series.span,
        series.latest_period,
        series.series_reaching_latest,
        series.by_source_unit,
        (series.status.estimated, series.status.provisional),
    )
    if held == "not-read":
        assert figures == (None, None, None, None, (None, None))
        assert record.evidence.builds.method_status is None
        return
    span, latest, reaching, by_source_unit, status = figures
    assert span is not None
    assert (span.start, span.end, latest, reaching, status) == ("2019", "2020", "2020", 2, (4, 0))
    assert by_source_unit is not None
    assert [(count.source, count.series) for count in by_source_unit] == [("dc/base/Fixture", 2)]


@pytest.mark.parametrize("held", ["read", "not-read"])
def test_an_open_role_is_a_dimension_known_where_the_rows_are_read(
    held: str,
) -> None:
    """The definition leaves the recipient open. Each of its two places is held by
    `FamilyMemberA` alone. Where the rows are not read, the recipient is still a dimension, its
    values unknown."""
    body = _family_body()
    body["definition"]["identity"] = {**body["definition"]["identity"], "entities": {}}

    record = _backfilled(body, frame=_two_series() if held == "read" else None)

    assert record.variables is not None
    assert record.variables.dimensions is not None
    (recipient,) = [dim for dim in record.variables.dimensions if dim.property == "recipient"]
    if held == "not-read":
        assert recipient.values is None
        return
    assert recipient.values is not None
    assert [(value.value, value.variables) for value in recipient.values] == [
        ("country/KEN", 1),
        ("country/TGO", 1),
    ]
    assert recipient.partial is False


_NAMED_PLACES = (
    "country/KEN",
    "country/NGA",
    "country/UGA",
    "country/TZA",
    "country/RWA",
    "country/BDI",
    "country/SSD",
)


@pytest.mark.parametrize(
    ("places", "count"), [(_NAMED_PLACES[:2], None), (_NAMED_PLACES, 7)], ids=["all", "capped"]
)
def test_stored_warning_codes_become_the_steps_and_caveats_they_route_to(
    places: tuple[str, ...], count: int | None
) -> None:
    """A registry withholding and an unanswered UN read are coverage gaps naming the series
    and places their fields carry, a sum is a step, and a code routed to the manifest adds
    nothing. A field counting more than five places carries five and counts the rest."""
    blocked = UnBlockedPlaces()
    blocked.add(places)
    withheld = withheld_by_registry_warning(
        family_fixture_fixtures._MEMBER_A, dict.fromkeys(places, ("dc/withheld",))
    )
    body = _family_body()
    body["warnings"] = [
        withheld.model_dump(mode="json"),
        *(warning.model_dump(mode="json") for warning in un_unavailable_warnings(blocked)),
        {
            "code": "stat_vars_summed",
            "severity": "info",
            "message": "summed",
            "contributing_member_count": 3,
            "stat_var_ref": f"dcid:{_SPEC_ID}",
        },
        {"code": "coverage_below_scope", "severity": "warn", "message": "below scope"},
    ]

    record = _backfilled(body)

    named = list(places[:5])
    assert [
        (caveat.kind, caveat.series, caveat.entities, caveat.count) for caveat in record.caveats
    ] == [
        ("coverage_gap", [family_fixture_fixtures._MEMBER_A], named, count),
        ("coverage_gap", [], named, count),
    ]
    assert record.steps is not None
    (step,) = record.steps
    assert step.op == "sum_variables"
    assert step.summed is not None
    assert step.summed.count == 3
    assert [ref.ref for ref in step.summed.variables] == [family_fixture_fixtures._MEMBER_A, _GONE]


_SUMMED = {
    "code": "stat_vars_summed",
    "severity": "info",
    "message": "summed",
    "contributing_member_count": 3,
    "stat_var_ref": f"dcid:{_SPEC_ID}",
}
_REPORTERS = {"code": "reporters_summed", "severity": "warn", "message": "stored"}


@pytest.mark.parametrize(
    "warnings", [[_SUMMED, _REPORTERS], [_REPORTERS, _SUMMED]], ids=["sum-first", "sum-last"]
)
def test_a_stored_reporters_summed_states_its_caveat_on_the_sum_step(
    warnings: list[dict[str, Any]],
) -> None:
    """A stored `reporters_summed` beside `stat_vars_summed` flags the sum step that code adds
    and points a `reporters_summed` caveat at it, whichever order the warnings are stored in."""
    body = _family_body()
    body["warnings"] = warnings

    record = _backfilled(body)

    assert record.steps is not None
    (step,) = record.steps
    assert (step.op, step.reporters_summed) == ("sum_variables", True)
    assert [(caveat.kind, caveat.step) for caveat in record.caveats] == [
        ("reporters_summed", step.id)
    ]


@pytest.mark.parametrize(
    ("stored", "caveats"),
    [(3, [CaveatFact(kind="reporters_combined", count=3)]), (None, [])],
    ids=["counted", "stored-without-a-count"],
)
def test_a_stored_reporters_combined_is_stated_on_read_not_stored(
    stored: int | None, caveats: list[CaveatFact]
) -> None:
    """A backfilled record stores no `reporters_combined` caveat. A read states one from the
    stored warning (`served_record`), naming nothing and counting the reporting organisations
    the warning counts. One stored without a count states no number to give, so it gives
    none."""
    body = _family_body()
    warning: dict[str, Any] = {"code": "reporters_combined", "severity": "warn", "message": "x"}
    if stored is not None:
        warning["reporting_organisation_count"] = stored
    body["warnings"] = [warning]

    record = _backfilled(body)
    served = served_record(record, warnings=body["warnings"])

    assert record.caveats == []
    assert served.caveats == caveats
    if caveats:
        assert served.schema_version == 5


def test_a_withholding_and_an_unanswered_read_the_trace_records_are_stated_once_from_it() -> None:
    """A version whose trace records the places (`trace.origin_gaps`) states each gap from the
    trace, naming every place, and its stored warnings add no second caveat."""
    blocked = UnBlockedPlaces()
    blocked.add(_NAMED_PLACES)
    withheld = withheld_by_registry_warning(
        family_fixture_fixtures._MEMBER_A, dict.fromkeys(_NAMED_PLACES, ("dc/withheld",))
    )
    body = _family_body()
    body["warnings"] = [
        withheld.model_dump(mode="json"),
        *(warning.model_dump(mode="json") for warning in un_unavailable_warnings(blocked)),
    ]
    body["trace"]["origin_gaps"] = [
        {
            "code": "withheld_by_registry",
            "variable": family_fixture_fixtures._MEMBER_A,
            "entities": list(_NAMED_PLACES),
            "provenances": ["dc/withheld"],
        },
        {"code": "un_system_unavailable", "entities": list(_NAMED_PLACES)},
    ]

    record = _backfilled(body)

    assert [
        (caveat.kind, caveat.series, caveat.entities, caveat.count) for caveat in record.caveats
    ] == [
        ("coverage_gap", [family_fixture_fixtures._MEMBER_A], list(_NAMED_PLACES), None),
        ("coverage_gap", [], list(_NAMED_PLACES), None),
    ]


# A conversion whose projected rates make its values estimated, as a trace records it.
_PROJECTED_CONVERSION = {"members": [{"native_unit": "dcid:EUR"}], "projected": {"count": 3}}


@pytest.mark.parametrize(
    ("code", "conversion", "steps"),
    [
        ("facet_default_selected", None, None),
        ("facet_default_selected", _PROJECTED_CONVERSION, None),
        ("currency_unmapped_omitted", None, None),
        ("deflator_missing_omitted", None, None),
        ("deflator_projected", None, []),
        ("reporters_summed", None, []),
    ],
    ids=[
        "choice",
        "choice-beside-a-conversion",
        "unmapped",
        "deflator-missing",
        "projected",
        "reporters-with-no-sum",
    ],
)
def test_a_stored_warning_the_trace_contradicts_is_left_out_and_listed(
    code: str,
    conversion: dict[str, Any] | None,
    steps: list | None,
) -> None:
    """The trace records no choice of source and no conversion, so a stored choice, conversion
    gap or projection has no step to point at. The version still has a record: a code
    routed to a step leaves the steps unknown, taking with them the caveats that point at a
    step, a code routed to a caveat adds none, and the code is listed."""
    body = _family_body()
    body["warnings"] = [{"code": code, "severity": "info", "message": "stored"}]
    if conversion is not None:
        body["trace"]["conversion"] = [conversion]

    record, unstated = _read(body)

    assert (record.steps, record.caveats) == (steps, [])
    assert unstated == [code]


def test_a_stored_message_without_counted_fields_leaves_its_caveat_out() -> None:
    """A `withheld_by_registry` or `un_system_unavailable` warning that names its places in the
    message alone adds no caveat. The record does not parse the message."""
    body = _family_body()
    body["warnings"] = [
        {
            "code": "withheld_by_registry",
            "severity": "warn",
            "message": "Withheld for country/KEN.",
        },
        {
            "code": "un_system_unavailable",
            "severity": "warn",
            "message": "No UN data was read for country/KEN, country/UGA.",
        },
    ]

    record, unstated = _read(body)

    assert record.caveats == []
    assert unstated == ["withheld_by_registry", "un_system_unavailable"]


def test_a_manifest_with_no_series_count_and_no_rows_read_has_no_record() -> None:
    body = _family_body()
    body["series_count"] = None

    with pytest.raises(ValueError, match="no series count"):
        _read(body)
