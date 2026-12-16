"""The derived build's facts (`build.derived_facts`) over frames the engine computed, and the
continuations a derived build reads from the versions under its inputs
(`build.input_continuations`)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pyarrow.compute as pc
import pytest

from dfo_apis.datasets.analysis.builds.build import (
    derived_facts,
    half_start,
    input_continuations,
)
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_tree import _Frames

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_COLUMNS = ("stat_var", "recipient", "time_period", "value", "measurementMethod", "unit")
_ESTIMATED = ContinuedSeries(method="Estimated", continues="Reported", provenance=None)
# A version's manifest trace that records `_ESTIMATED`.
_TRACE = {
    "facets": [{"axis": "measurementMethod", "ref": "Reported"}],
    "continuations": [{"method": "Estimated"}],
}


def _filtered_frame():
    """The rows a `filter` on the recipient keeps of an input whose Kenya series is reported
    to 2020 and estimated in 2021, as the engine computes them."""
    frame = frame_of_rows(
        _COLUMNS,
        [
            ("dcid:SV", "country/KEN", "2019", 50.0, "Reported", "USD"),
            ("dcid:SV", "country/KEN", "2020", 100.0, "Reported", "USD"),
            ("dcid:SV", "country/KEN", "2021", 130.0, "Estimated", "USD"),
            ("dcid:SV", "country/UGA", "2021", 7.0, "Estimated", "USD"),
        ],
    )
    step = {
        "as": "f",
        "op": "filter",
        "input": "a",
        "where": {"column": "recipient", "in": ["country/KEN"]},
    }
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [step]}
    request = derived_request(
        definition,
        versions={"a": _A},
        lines={"a": Lines(keys=frozenset({"recipient"}), base=True)},
    )
    computed = compute_analysis(request, source=_Frames({_A.version_id: frame}))
    return computed.evaluation.frame


def test_an_estimate_continuation_folds_into_the_series_it_continues():
    frame = _filtered_frame()

    facts = derived_facts(
        lambda: iter([frame]),
        rows_sha256="0" * 64,
        fields={"country/KEN": {"label": "Kenya"}},
        files={},
        release="r",
        resolved=None,
        inputs={"a": _A.version_id},
        continuing=(_ESTIMATED,),
    )

    assert facts["series_total"] == facts["coverage"]["series"] == 1
    (kenya,) = facts["series"]
    assert (kenya["first"], kenya["latest"]) == (
        {"period": "2019", "value": 50.0},
        {"period": "2021", "value": 130.0},
    )
    assert kenya["change_value"] == 80.0


@pytest.mark.parametrize(
    "resolved",
    [
        {"from": {"grown": "2015"}},
        {"period": "2021", "rule": "half1", "left_out": [], "from": {"grown": "2015"}},
    ],
)
def test_the_facts_state_every_resolved_period_with_the_growth_starts(resolved):
    facts = derived_facts(
        lambda: iter([_filtered_frame()]),
        rows_sha256="0" * 64,
        fields={},
        files={},
        release="r",
        resolved=resolved,
        inputs={"a": _A.version_id},
    )

    assert facts["resolved_periods"] == resolved


def test_the_continuations_come_from_every_base_version_under_the_inputs():
    versions = {
        "cv_base": SimpleNamespace(manifest={"trace": _TRACE}, inputs={}),
        "cv_plain": SimpleNamespace(manifest={"trace": {}}, inputs={}),
        "cv_derived": SimpleNamespace(manifest=None, inputs={"x": "cv_plain", "y": "cv_base"}),
    }

    found = input_continuations(["cv_derived", "cv_gone", "cv_base"], read=versions.get)

    assert found == (_ESTIMATED,)


def _half_start_by_rows(rows: list[dict], keys: list[str]) -> str | None:
    """`half_start`'s rule over Python rows, the form it had before it counted in Arrow."""
    series: dict[tuple, set[str]] = {}
    for row in rows:
        series.setdefault(tuple(row[key] for key in keys), set()).add(row["time_period"])
    if not series:
        return None
    periods = sorted({period for held in series.values() for period in held})
    need = (len(series) + 1) // 2
    return next(
        period for period in periods if sum(period in held for held in series.values()) >= need
    )


@pytest.mark.parametrize("keys", [["recipient"], ["recipient", "measurementMethod"], []])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="empty"),
        pytest.param(
            [
                ("country/KEN", "2018", "Reported"),
                ("country/KEN", "2019", "Reported"),
                ("country/UGA", "2019", "Estimated"),
                ("country/TZA", "2020", "Reported"),
                ("country/TZA", "2021", "Reported"),
                ("country/RWA", "2020", "Reported"),
                ("country/RWA", "2021", "Reported"),
                ("country/UGA", "2020", "Estimated"),
                ("country/BDI", "2017", None),
            ],
            id="staggered-with-a-null-key",
        ),
        pytest.param(
            [("country/KEN", "2020", "Reported"), ("country/UGA", "2021", "Reported")],
            id="half-of-two",
        ),
    ],
)
@pytest.mark.parametrize("encoded", [False, True], ids=["plain", "dictionary-periods"])
def test_half_start_counts_in_arrow_as_the_row_rule_does(rows, keys, encoded):
    frame = frame_of_rows(
        _COLUMNS,
        [("dcid:SV", recipient, year, 1.0, method, "USD") for recipient, year, method in rows],
    )
    if encoded:
        table = frame.table
        index = table.schema.get_field_index("time_period")
        periods = pc.dictionary_encode(table.column("time_period"))
        frame = replace(frame, table=table.set_column(index, "time_period", periods))

    assert half_start(frame, keys) == _half_start_by_rows(frame.table.to_pylist(), keys)


def test_half_start_is_none_when_no_period_has_half_the_lines():
    frame = frame_of_rows(
        _COLUMNS,
        [
            ("dcid:SV", recipient, year, 1.0, "Reported", "USD")
            for recipient, year in (
                ("country/KEN", "2019"),
                ("country/UGA", "2020"),
                ("country/TZA", "2021"),
            )
        ],
    )

    assert half_start(frame, ["recipient"]) is None
