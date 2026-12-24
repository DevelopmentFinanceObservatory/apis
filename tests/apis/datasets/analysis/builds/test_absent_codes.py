"""A sum over codes that a derived build's input keeps apart, where a reporting organisation has no
data in a year (`absent_codes`), and the caution of a value that adds two organisations' rows."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.absent_codes import SummedCodes, summed_codes
from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.render.test_render_groupby_declaration import (
    _HELD_COVERAGE,
    _LEDGER,
    _NORTH,
    _PURPOSE_HEALTH,
    _PURPOSE_MALARIA,
    _SOUTH,
    _ledger_index,
)

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_LINES = {
    "a": Lines(
        keys=frozenset({"crsPurpose", "recipient"}),
        columns=frozenset({"provider"}),
        slots=frozenset({"crsPurpose"}),
        base=True,
    )
}
_FLOW = {"by": ["crsPurpose", "time_period"], "op": "sum"}


def _definition(*steps: dict[str, Any]) -> dict[str, Any]:
    return canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": list(steps)}
    )


def _sum(*by: Any, source: str = "a") -> dict[str, Any]:
    step = {"op": "aggregate", "input": source, "by": list(by), "operation": "sum"}
    return {"as": "t", **step}


def _filter(column: str, *members: str) -> dict[str, Any]:
    return {
        "as": "kept",
        "op": "filter",
        "input": "a",
        "where": {"column": column, "in": list(members)},
    }


def _source(
    monkeypatch: pytest.MonkeyPatch,
    *steps: dict[str, Any],
    last_year: int = 2024,
    first_year: int = 2021,
) -> StoredVersions:
    """A build over the rows of Kenya that North files on health in 2021 and 2023 and South files on
    malaria from `first_year` to `last_year`. North has no data in 2024."""
    rows = [
        *(("SV_health", year, 10.0, _NORTH) for year in ("2021", "2023")),
        *(("SV_malaria", str(year), 4.0, _SOUTH) for year in range(first_year, last_year + 1)),
    ]
    columns = ("financingProvider", "financingRecipient", "time_period", "value")
    frame = frame_of_rows(
        ("stat_var", *columns, "measurementMethod", "provenance", "reporting_organisation", "unit"),
        [
            (
                f"dcid:{stat_var}",
                "country/USA",
                "country/KEN",
                year,
                value,
                None,
                _LEDGER,
                by,
                "USD",
            )
            for stat_var, year, value, by in rows
        ],
    )
    monkeypatch.setattr(build, "read_version_frame", lambda version, *, reads: frame)
    parties = {"provider": ["country/USA"], "recipient": ["country/KEN"]}
    source = StoredVersions(
        store=cast(Any, None),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=_ledger_index(absent_zero=True),
        coverage=lambda: _HELD_COVERAGE,
        added_codes={_A.version_id: summed_codes(_definition(*steps), _LINES).get("a", [])},
        definitions={_A.dataset_id: {"identity_version": 2, "roles": parties}},
    )
    source.versions[_A.version_id] = cast(
        Any,
        SimpleNamespace(
            dataset_id=_A.dataset_id,
            version_id=_A.version_id,
            inputs={},
            facts={"coverage": {"rows": len(rows)}},
            manifest={
                "trace": {
                    "resolved_stat_vars": [
                        {"ref": ref, "observation_count": 1} for ref in ("SV_health", "SV_malaria")
                    ]
                }
            },
        ),
    )
    return source


@pytest.mark.parametrize(
    ("steps", "refused"),
    [
        ([_sum("recipient")], True),
        # The purposes stay apart, so no total lacks one.
        ([_sum("crsPurpose")], False),
        ([_filter("crsPurpose", _PURPOSE_MALARIA.dcid), _sum("recipient", source="kept")], False),
        (
            [
                _filter("crsPurpose", _PURPOSE_MALARIA.dcid, _PURPOSE_HEALTH.dcid),
                _sum("recipient", source="kept"),
            ],
            True,
        ),
    ],
    ids=["codes-added", "codes-apart", "one-code-kept", "both-kept"],
)
def test_a_sum_over_codes_lacks_none_in_a_year_its_reporter_has_no_data(
    monkeypatch, steps, refused
):
    source = _source(monkeypatch, *steps)
    version = source.version(_A.version_id)

    if refused:
        with pytest.raises(RollupNotSummableError) as missing:
            source.root_frame(version, groupby=_FLOW)
        assert missing.value.precondition == "missing_members"
        assert missing.value.cell is None or missing.value.cell["time_period"] == "2024"
        return
    assert source.root_frame(version, groupby=_FLOW).num_rows == 6


def test_the_sums_over_codes_are_read_from_the_steps():
    share = {"as": "s", "op": "share", "input": "a", "of": "a", "by": "recipient", "match": "keyed"}
    top = {"as": "kept", "op": "rank", "input": "a", "by": "value", "limit": 1}

    assert summed_codes(_definition(share), _LINES) == {"a": [SummedCodes(kept=frozenset())] * 2}
    # The sum adds the codes the rank chose.
    assert summed_codes(_definition(top, _sum("recipient", source="kept")), _LINES) == {}


@pytest.mark.parametrize("apart", [True, False], ids=["purposes-apart", "added"])
def test_a_value_that_adds_two_reporting_organisations_is_known(monkeypatch, apart):
    # The 2024 total is no part of this, so the build checks no absence.
    source = _source(monkeypatch, _sum("crsPurpose"))
    definition = _definition(_sum("crsPurpose" if apart else "recipient"))

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
        overlapping=frozenset({_NORTH, _SOUTH}),
    )

    assert build.adds_reporters(computed.evaluation) == (not apart)
    # Each purpose is filed by one organisation, so the read itself adds none.
    assert source.adds_reporters == set()


def test_a_read_that_adds_codes_counts_a_missing_one_as_zero_in_a_year_its_reporter_has(
    monkeypatch,
):
    source = _source(monkeypatch, _sum("crsPurpose"), last_year=2023)

    # North has no health row in 2022, and data of another recipient.
    by_modality = {"by": ["crsCooperationModality", "time_period"], "op": "sum"}
    frame = source.root_frame(source.version(_A.version_id), groupby=by_modality)

    totals = {row["time_period"]: row["value"] for row in frame.table.to_pylist()}
    assert totals == {"2021": 14.0, "2022": 4.0, "2023": 14.0}
    assert source.adds_reporters == {_A.version_id}


_UNNAMED = {"a": Lines(keys=frozenset(), columns=frozenset({"provider", "recipient"}), base=True)}
_LESS = {"as": "t", "op": "compare", "input": "a", "of": "a", "operation": "difference"}


@pytest.mark.parametrize(
    ("step", "first_year"),
    # With malaria from 2024 on, each year has a row of one purpose.
    [(_sum("provider"), 2021), (_LESS, 2021), (_LESS, 2024)],
    ids=["aggregate", "compare", "compare-of-one-row-a-year"],
)
def test_a_total_over_unnamed_codes_lacks_none_in_a_year_its_reporter_has_no_data(
    monkeypatch, step, first_year
):
    definition = _definition(step)
    source = _source(monkeypatch, step, first_year=first_year).reading(definition)
    # No step names the codes, so the build lists no sum of them.
    source.added_codes.clear()

    with pytest.raises(RollupNotSummableError) as missing:
        compute_analysis(
            derived_request(definition, versions={"a": _A}, lines=_UNNAMED),
            source=source,
            memberships=source.memberships,
        )

    assert missing.value.precondition == "missing_members"


def test_a_total_over_unnamed_codes_that_adds_two_reporting_organisations_is_known(monkeypatch):
    definition = _definition(_sum("provider"))
    source = _source(monkeypatch, _sum("provider"), last_year=2023).reading(definition)

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=_UNNAMED),
        source=source,
        memberships=source.memberships,
    )

    rows = computed.evaluation.frame.table.to_pylist()
    assert {row["time_period"]: row["value"] for row in rows} == {
        "2021": 14.0,
        "2022": 4.0,
        "2023": 14.0,
    }
    assert source.adds_reporters == {_A.version_id}


def test_the_latest_year_of_a_breakdown_is_counted_where_its_total_lacks_a_code(monkeypatch):
    """The year is counted over the lines that have a row, and no total is made for it."""
    rank = {"as": "r", "op": "rank", "input": "t", "by": "value", "limit": 1, "period": "latest"}
    definition = _definition(_sum("crsPurpose"), rank)
    source = _source(monkeypatch, _sum("crsPurpose")).reading(definition)
    lines = {"a": replace(_UNNAMED["a"], codes=frozenset({"crsPurpose"}))}

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=lines),
        source=source,
        memberships=source.memberships,
    )

    [largest] = computed.evaluation.frame.table.to_pylist()
    assert (largest["time_period"], largest["value"]) == ("2024", 4.0)
