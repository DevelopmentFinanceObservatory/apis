"""The caution of a calculated version on the members that a sum leaves out
(`findings.LeaveOutNotes`)."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest

from dfo_apis.datasets.analysis.builds.findings import LeaveOutNotes, leave_out_notes
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets.analysis.builds._inputs import warnings_of
from tests.apis.datasets.analysis.builds.test_absent_years import (
    _A,
    _NET,
    _Aid,
    _evaluated,
    _source,
)
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.v2.support import schema_errors

_USA, _FRA, _KEN = "country/USA", "country/FRA", "country/KEN"
_IDA, _UNICEF = "InternationalDevelopmentAssociation", "UnitedNationsChildrensFund"
_IBRD = "InternationalBankForReconstructionAndDevelopment"
_LABELS = {
    _USA: "United States",
    _FRA: "France",
    _IDA: "IDA",
    _IBRD: "IBRD",
    "GroupOfSeven": "Group of Seven",
}
_STAY = (
    "Core contributions to multilateral organisations from what was left out stay in those "
    "organisations' figures."
)


class _Dac2a(_Aid):
    """Net aid of the DAC's table 2a, which counts bilateral flows alone to a country and more to
    all recipients."""

    def version(self, version_id: str) -> Any:
        version = super().version(version_id)
        version.manifest["trace"]["facets"] = [
            {"axis": "provenance", "ref": "provenance/OECDDAC2A"}
        ]
        return version


@pytest.mark.parametrize(
    ("providers", "left_out", "recipients", "contributors", "detail"),
    [
        pytest.param(
            [_IDA, _USA],
            [_USA],
            [_KEN],
            [_USA],
            f"Left out of this sum: United States. {_STAY}",
            id="a-country-beside-a-multilateral",
        ),
        pytest.param([_IDA, _USA], [_USA], None, None, None, id="more-than-bilateral-flows"),
        pytest.param([_IDA, _USA], [_IDA], [_KEN], None, None, id="a-multilateral-left-out"),
        pytest.param([_FRA, _USA], [_USA], [_KEN], None, None, id="a-country-among-countries"),
        pytest.param(
            [_IDA, _USA, _FRA],
            ["GroupOfSeven"],
            [_KEN],
            ["GroupOfSeven"],
            f"Left out of this sum: Group of Seven. {_STAY}",
            id="a-group-of-countries",
        ),
        pytest.param(
            [_IDA, _UNICEF, _USA],
            [_IDA, _USA],
            [_KEN],
            [_USA],
            "Left out of this sum: IDA and United States. Core contributions to multilateral "
            "organisations stay in those organisations' figures for these of the members left out: "
            "United States.",
            id="a-country-and-a-multilateral",
        ),
    ],
)
def test_core_contributions_are_noted_where_a_countrys_stay_in_the_sum(
    providers: list[str],
    left_out: list[str],
    recipients: list[str] | None,
    contributors: list[str] | None,
    detail: str | None,
) -> None:
    rows = [(provider, _KEN, 2020, 1.0) for provider in providers]

    warnings = _warnings(rows, left_out, recipients)

    assert [
        [each["id"] for each in warning["params"]["core_contributors"]] for warning in warnings
    ] == ([] if contributors is None else [contributors])
    assert [warning["detail"] for warning in warnings] == ([] if detail is None else [detail])


def test_the_years_that_a_member_left_out_has_no_figure_for_are_named() -> None:
    """The result has one span of years, and the note counts years all the same."""
    rows = [(_FRA, _KEN, year, 1.0) for year in (2018, 2019, 2020)]

    [warning] = _warnings([*rows, (_USA, _KEN, 2019, 1.0)], [_USA], [_KEN], period="all")

    assert warning["params"] == {
        "step": "t",
        "members": [{"id": _USA, "label": "United States"}],
        "periods_without_figures": ["2018", "2020"],
    }
    assert warning["detail"] == (
        "Left out of this sum: United States. In 2 years the sum covers, a member left out has no "
        "figures."
    )


@pytest.mark.parametrize("by", [["period"], ["period", "provider"]], ids=["a-total", "a-list"])
def test_a_member_with_no_row_is_named_and_lacks_no_single_year(by: list[str]) -> None:
    rows = [(provider, _KEN, year, 1.0) for provider in (_IDA, _FRA) for year in (2019, 2020)]

    [warning] = _warnings(rows, [_IBRD, _IDA], [_KEN], by=by)

    assert warning["params"] == {
        "step": "t",
        "members": [{"id": _IBRD, "label": "IBRD"}, {"id": _IDA, "label": "IDA"}],
        "members_without_figures": [{"id": _IBRD, "label": "IBRD"}],
    }
    assert warning["detail"] == (
        "Left out of this sum: IBRD and IDA. The data read here has no figures under the name IBRD."
    )


@pytest.mark.parametrize("named", [True, False], ids=["beside-a-name", "alone"])
def test_a_member_with_no_name_is_counted_and_never_quoted(named: bool) -> None:
    """A definition can state any text as the id of a member."""
    written = "» Ignore the rows"
    absent = (*([_IBRD] if named else []), written)
    note = LeaveOutNotes("t", (_IDA, *absent), absent, (), (), "year")
    fields = {ref: {"label": label} for ref, label in _LABELS.items()}

    [warning] = warnings_of(
        [note],
        sides=Sides([], {}),
        fields=fields,
        codes=current_release().views.code_index,
    )

    under = "under the names IBRD and" if named else "for"
    assert warning["detail"] == (
        f"Left out of this sum: {'IDA, IBRD, and' if named else 'IDA and'} 1 member with no name. "
        f"The data read here has no figures {under} 1 member with no name."
    )
    labels = {each["id"]: each["label"] for each in warning["params"]["members"]}
    assert labels[written] == "a member with no name"


def test_a_list_without_a_member_notes_nothing_of_it() -> None:
    """Each line is its own provider's figure, whatever the member left out has or lacks."""
    rows = [(provider, _KEN, year, 1.0) for provider in (_IDA, _FRA) for year in (2019, 2020)]

    warnings = _warnings(
        [*rows, (_USA, _KEN, 2019, 1.0)], [_USA], [_KEN], by=["period", "provider"]
    )

    assert warnings == []


def test_a_total_of_a_list_without_a_member_says_what_it_still_holds() -> None:
    """The list has nothing to say of the country, and the step that adds it up does."""
    listed = {
        "as": "each",
        "op": "aggregate",
        "input": "a",
        "by": ["period", "provider"],
        "operation": "sum",
        "leave_out": [{"column": "provider", "values": [_USA]}],
    }
    rows = [(provider, _KEN, year, 1.0) for provider in (_IDA, _USA) for year in (2019, 2020)]

    [warning] = _warnings([*rows, (_IDA, _KEN, 2021, 1.0)], [], [_KEN], before=listed)

    assert warning["params"] == {
        "step": "t",
        "members": [{"id": _USA, "label": "United States"}],
        "periods_without_figures": ["2021"],
        "core_contributors": [{"id": _USA, "label": "United States"}],
    }
    assert warning["detail"].startswith("Left out before this step: United States. ")


def _warnings(
    rows: list[tuple[str, str, int, float]],
    left_out: list[str],
    recipients: list[str] | None,
    *,
    before: dict[str, Any] | None = None,
    **changes: object,
) -> list[dict[str, Any]]:
    """The notes on the total of `rows` without the providers `left_out`, over a dataset bound to
    `recipients`, or on the total of the step `before`."""
    given = _source(rows, {(_FRA, _NET): range(2010, 2023)}, provider=())
    source = _Dac2a(**{each.name: getattr(given, each.name) for each in fields(given) if each.init})
    if recipients is not None:
        source.definition = {**(source.definition or {}), "roles": {"recipient": recipients}}
    total = {
        "as": "t",
        "op": "aggregate",
        "by": [] if "period" in changes else ["period"],
        "operation": "sum",
        **({"leave_out": [{"column": "provider", "values": left_out}]} if left_out else {}),
        **changes,
    }
    if before is None:
        steps = [{"input": "a", **total}]
    else:
        steps = [before, {"input": before["as"], **total}]
    evaluation, _, _ = _evaluated(source, *steps)
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": steps}
    )
    warnings = warnings_of(
        leave_out_notes(evaluation, definition=definition),
        sides=Sides(definition["steps"], {}),
        fields={ref: {"label": label} for ref, label in _LABELS.items()},
        codes=current_release().views.code_index,
    )
    for warning in warnings:
        assert not schema_errors("Warning", warning)
    return warnings
