"""A sum over codes that a derived build's input keeps apart, where it lacks a code whose amount is
not known (`absent_codes`), and the caution of a value that adds two organisations' rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.absent_codes import AbsentCodes
from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.shared_series import certain_faults
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.counted_twice import series_facts
from dfo_apis.datasets.analysis.runner.computing import Computed, compute_analysis
from dfo_apis.stores.specs import runtime
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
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
from tests.apis.v2.support import schema_errors

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_SCHOOLS = replace(_PURPOSE_HEALTH, dcid="dcid:CRSPurposeCode113", code="113", label="Schools")
_WATER = replace(_PURPOSE_HEALTH, dcid="dcid:CRSPurposeCode140", code="140", label="Water")
_EARLY = ("2021", "2022", "2023")
_LINES = {
    "a": Lines(
        keys=frozenset({"crsPurpose", "recipient"}),
        columns=frozenset({"provider"}),
        slots=frozenset({"crsPurpose"}),
        base=True,
    )
}


@pytest.fixture(autouse=True)
def _identity_version_2(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    runtime.mint_version.cache_clear()
    yield
    runtime.mint_version.cache_clear()


def _definition(*steps: dict[str, Any]) -> dict[str, Any]:
    return canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": list(steps)}
    )


def _sum(*by: Any, source: str = "a") -> dict[str, Any]:
    step = {"op": "aggregate", "input": source, "by": list(by), "operation": "sum"}
    return {"as": "t", **step, **({} if by else {"period": "all"})}


def _filter(column: str, *members: str) -> dict[str, Any]:
    return {
        "as": "kept",
        "op": "filter",
        "input": "a",
        "where": {"column": column, "in": list(members)},
    }


def _source(
    monkeypatch: pytest.MonkeyPatch,
    *,
    last_year: int = 2024,
    first_year: int = 2021,
    health: tuple[str, ...] = ("2021", "2023"),
    absent_zero: bool = True,
    summable: bool = True,
    net: Mapping[CodeRow, tuple[str, ...]] | None = None,
) -> StoredVersions:
    """A build over the rows of Kenya that North files on health in the years `health` and South
    files on malaria from `first_year` to `last_year`. North has no data in 2024. The definition
    resolved to both, and `absent_zero` is whether the dataset counts a code with no row as zero.
    South files the purposes `net` too in the years of each, under another measure. `summable` is
    whether the purposes are declared to add up."""
    years = range(first_year, last_year + 1)
    rows = [
        *(("SV_health", year, 10.0, _NORTH) for year in health),
        *(("SV_malaria", str(year), 4.0, _SOUTH) for year in years),
    ]
    index = _ledger_index(absent_zero=absent_zero)
    resolved = ["SV_health", "SV_malaria"]
    for purpose, filed in (net or {}).items():
        name = f"SV_net_{purpose.code}"
        rows += [(name, year, 3.0, _SOUTH) for year in filed]
        resolved.append(name)
        variable = replace(
            index.statvars[0],
            dcid=name,
            measurement_qualifier="Net",
            constraint_properties={"crsPurpose": purpose.dcid},
        )
        index = CodeIndex(
            stamp=index.stamp,
            declarations=tuple(index.declarations.values()),
            codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA, _SCHOOLS, _WATER),
            statvars=(*index.statvars, variable),
            datasets=tuple(index.datasets.values()),
            dataset_members={_LEDGER: (_NORTH, _SOUTH)},
        )
    purpose = replace(index.declarations["crsPurpose"], summable=summable)
    index.declarations = {**index.declarations, "crsPurpose": purpose}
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
    return _stored(monkeypatch, frame, resolved=resolved, index=index)


def _stored(
    monkeypatch: pytest.MonkeyPatch, frame: Frame, *, resolved: list[str], index: CodeIndex
) -> StoredVersions:
    """A build over the one base version `frame`, whose definition resolved to the variables
    `resolved`."""
    monkeypatch.setattr(build, "read_version_frame", lambda version, *, reads: frame)
    parties = {"provider": ["country/USA"], "recipient": ["country/KEN"]}
    source = StoredVersions(
        store=cast(Any, None),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=index,
        coverage=lambda: _HELD_COVERAGE,
        checks_codes=True,
        definitions={
            _A.dataset_id: {
                "identity_version": 2,
                "roles": parties,
                "shape": {"variable": resolved[0]},
                "facets": {"provenance": _LEDGER},
                "window": {"kind": "all"},
            }
        },
    )
    source.versions[_A.version_id] = cast(
        Any,
        SimpleNamespace(
            dataset_id=_A.dataset_id,
            version_id=_A.version_id,
            inputs={},
            facts={"coverage": {"rows": frame.num_rows}},
            manifest={
                "trace": {
                    "resolved_stat_vars": [
                        {"ref": f"dcid:{ref}", "observation_count": 1} for ref in resolved
                    ]
                }
            },
        ),
    )
    return source


def _computed(source: StoredVersions, *steps: dict[str, Any]) -> tuple[Computed, AbsentCodes]:
    """The calculation of `steps` over `source`, and the codes it lacks as a build checks them."""
    computed = compute_analysis(
        derived_request(_definition(*steps), versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
        overlapping=frozenset({_NORTH, _SOUTH}),
    )
    assert isinstance(computed, Computed)
    return computed, source.check_added_codes(computed)


def _years(*last: int, name: str = "recent") -> dict[str, Any]:
    comparison, value = ("<=", last[0]) if len(last) == 1 else ("=", last[1])
    where = {"column": "period", "comparison": comparison, "value": value}
    return {"as": name, "op": "filter", "input": "a", "where": where}


_BY_PURPOSE = _sum("crsPurpose")
_TOP = {"as": "kept", "op": "rank", "input": "a", "by": "value", "limit": 1, "period": 2024}


@pytest.mark.parametrize(
    ("steps", "refused"),
    [
        ([_sum("recipient")], True),
        # The purposes stay apart, so no total lacks one.
        ([_BY_PURPOSE], False),
        ([_filter("crsPurpose", _PURPOSE_MALARIA.dcid), _sum("recipient", source="kept")], False),
        (
            [
                _filter("crsPurpose", _PURPOSE_MALARIA.dcid, _PURPOSE_HEALTH.dcid),
                _sum("recipient", source="kept"),
            ],
            True,
        ),
        ([_years(2023), _sum("recipient", source="recent")], False),
        ([_years(2024, 2024), _sum("recipient", source="recent")], True),
        ([_BY_PURPOSE, {**_sum(source="t"), "as": "u"}], True),
        (
            [
                _BY_PURPOSE,
                {"as": "s", "op": "share", "input": "t", "of": "t", "by": "crsPurpose"}
                | {"match": "pooled"},
            ],
            True,
        ),
        (
            [
                {
                    "as": "s",
                    "op": "share",
                    "input": "a",
                    "of": "a",
                    "by": "recipient",
                    "match": "keyed",
                }
            ],
            True,
        ),
        # The sum adds the codes that the rank chose.
        ([_TOP, _sum("recipient", source="kept")], False),
    ],
    ids=[
        *("codes-added", "codes-apart", "one-code-kept", "both-kept", "years-with-data"),
        *("year-without", "sum-of-a-sum", "share-after-a-sum", "share-adds", "ranked-first"),
    ],
)
def test_a_sum_over_codes_lacks_none_in_a_year_its_reporter_has_no_data(
    monkeypatch, steps, refused
):
    source = _source(monkeypatch)

    if refused:
        with pytest.raises(RollupNotSummableError) as missing:
            _computed(source, *steps)
        assert missing.value.precondition == "missing_members"
        assert missing.value.cell is None or missing.value.cell["time_period"] == "2024"
        return
    computed, absent = _computed(source, *steps)
    assert computed.evaluation.frame.num_rows and not absent


@pytest.mark.parametrize("apart", [True, False], ids=["purposes-apart", "added"])
def test_a_value_that_adds_two_reporting_organisations_is_known(monkeypatch, apart):
    source = _source(monkeypatch)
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
    source = _source(monkeypatch, last_year=2023)

    # North has no health row in 2022, and data of another recipient.
    by_modality = {"by": ["crsCooperationModality", "time_period"], "op": "sum"}
    frame = source.root_frame(source.version(_A.version_id), groupby=by_modality)

    totals = {row["time_period"]: row["value"] for row in frame.table.to_pylist()}
    assert totals == {"2021": 14.0, "2022": 4.0, "2023": 14.0}
    assert source.adds_reporters == {_A.version_id}


@pytest.mark.parametrize("health", [("2021", "2023"), ()], ids=["one-year", "every-year"])
@pytest.mark.parametrize(
    ("steps", "refused"),
    [
        ([_sum("recipient")], True),
        ([_sum("crsPurpose")], False),
        ([_filter("crsPurpose", _PURPOSE_MALARIA.dcid), _sum("recipient", source="kept")], False),
    ],
    ids=["codes-added", "codes-apart", "one-code-kept"],
)
def test_a_code_with_no_row_is_unknown_where_its_dataset_does_not_count_it_as_zero(
    monkeypatch, steps, refused, health
):
    # North has data of other recipients up to 2023, so only the dataset's rule refuses here.
    source = _source(monkeypatch, last_year=2023, health=health, absent_zero=False)

    if refused:
        with pytest.raises(RollupNotSummableError) as missing:
            _computed(source, *steps)
        assert missing.value.precondition == "missing_members"
        return
    computed, absent = _computed(source, *steps)
    assert computed.evaluation.frame.num_rows and not absent


def test_a_read_that_adds_codes_misses_one_that_has_no_row_in_any_year(monkeypatch):
    source = _source(monkeypatch, health=(), absent_zero=False)

    with pytest.raises(RollupNotSummableError) as missing:
        source.root_frame(
            source.version(_A.version_id),
            groupby={"by": ["crsCooperationModality", "time_period"], "op": "sum"},
        )

    assert missing.value.precondition == "missing_members"


def test_a_code_missing_of_one_measure_is_missed_beside_rows_of_another(monkeypatch):
    source = _source(monkeypatch, health=(), absent_zero=False, net={_SCHOOLS: _EARLY})
    kept = _filter("crsPurpose", _PURPOSE_MALARIA.dcid, _PURPOSE_HEALTH.dcid)

    with pytest.raises(RollupNotSummableError) as missing:
        _computed(source, kept, _sum("recipient", source="kept"))

    assert missing.value.precondition == "missing_members"


@pytest.mark.parametrize("absent_zero", [True, False])
def test_a_sum_of_one_measure_passes_where_a_filter_removes_the_other(monkeypatch, absent_zero):
    # Net aid lacks a code in two years, which the filter leaves out of the sum.
    net = {_SCHOOLS: _EARLY[:1], _WATER: _EARLY}
    source = _source(monkeypatch, last_year=2023, health=_EARLY, absent_zero=absent_zero, net=net)
    kept = _filter("crsPurpose", _PURPOSE_MALARIA.dcid, _PURPOSE_HEALTH.dcid)

    computed, _ = _computed(source, kept, _sum("recipient", source="kept"))
    frame = computed.evaluation.frame

    totals = {row["time_period"]: row["value"] for row in frame.table.to_pylist()}
    assert totals == dict.fromkeys(_EARLY, 14.0)


@pytest.mark.parametrize("filed", [_EARLY, ()], ids=["with-rows", "with-none"])
def test_a_code_that_one_measure_alone_has_is_not_missed_of_the_other(monkeypatch, filed):
    source = _source(
        monkeypatch, last_year=2023, health=_EARLY, absent_zero=False, net={_SCHOOLS: filed}
    )

    frame = source.root_frame(
        source.version(_A.version_id),
        groupby={"by": ["crsCooperationModality", "time_period"], "op": "sum"},
    )

    totals = sorted((row["time_period"], row["value"]) for row in frame.table.to_pylist())
    assert totals == sorted((*((year, 14.0) for year in _EARLY), *((year, 3.0) for year in filed)))


@pytest.mark.parametrize("health", [_EARLY, ()], ids=["both-codes", "one-code"])
def test_the_total_of_a_measure_with_rows_of_one_code_misses_the_other(monkeypatch, health):
    """Of net aid malaria alone has rows, so its total lacks health."""
    net = {_PURPOSE_HEALTH: health, _PURPOSE_MALARIA: _EARLY}
    source = _source(monkeypatch, last_year=2023, health=_EARLY, absent_zero=False, net=net)
    version = source.version(_A.version_id)

    def summed() -> list[float]:
        frame = source.root_frame(version, groupby=build._TOTAL)
        return sorted(row["value"] for row in frame.table.to_pylist())

    if health:
        assert summed() == [6.0] * 3 + [14.0] * 3
        return
    with pytest.raises(RollupNotSummableError) as missing:
        summed()
    assert missing.value.precondition == "missing_members"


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
    source = _source(monkeypatch, first_year=first_year).reading(definition)

    with pytest.raises(RollupNotSummableError) as missing:
        compute_analysis(
            derived_request(definition, versions={"a": _A}, lines=_UNNAMED),
            source=source,
            memberships=source.memberships,
        )

    assert missing.value.precondition == "missing_members"


def test_a_total_over_unnamed_codes_that_adds_two_reporting_organisations_is_known(monkeypatch):
    definition = _definition(_sum("provider"))
    source = _source(monkeypatch, last_year=2023).reading(definition)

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
    source = _source(monkeypatch).reading(definition)
    lines = {"a": replace(_UNNAMED["a"], codes=frozenset({"crsPurpose"}))}

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=lines),
        source=source,
        memberships=source.memberships,
    )

    [largest] = computed.evaluation.frame.table.to_pylist()
    assert (largest["time_period"], largest["value"]) == ("2024", 4.0)


@pytest.mark.parametrize(
    ("steps", "absent_zero", "years"),
    [
        ([_sum("recipient")], False, 2),
        ([_years(2023), _sum("recipient", source="recent")], False, 1),
        ([_years(2021, 2021), _sum("recipient", source="recent")], False, 0),
        ([_sum("crsPurpose")], False, 0),
        (
            [_filter("crsPurpose", _PURPOSE_MALARIA.dcid), _sum("recipient", source="kept")],
            False,
            0,
        ),
        # The source says that a code with no row is zero.
        ([_sum("recipient")], True, 0),
    ],
    ids=["all-years", "to-2023", "complete-year", "codes-apart", "one-code", "read-as-zero"],
)
def test_a_sum_over_codes_not_declared_to_add_up_is_served_and_names_the_ones_it_lacks(
    monkeypatch, steps, absent_zero, years
):
    # North has no health row in 2022 and 2024.
    source = _source(monkeypatch, absent_zero=absent_zero, summable=False)

    computed, absent = _computed(source, *steps)

    assert computed.evaluation.frame.num_rows
    expected = {_PURPOSE_HEALTH.dcid.removeprefix("dcid:"): years} if years else {}
    assert absent.codes == expected
    assert absent.parties == ({("country/KEN",): years} if years else {})


def test_a_total_of_one_row_a_year_of_codes_not_declared_to_add_up_names_the_ones_it_lacks(
    monkeypatch,
):
    definition = _definition(_LESS)
    # Health has rows in 2021 and 2023, and malaria in 2024.
    source = _source(monkeypatch, first_year=2024, absent_zero=False, summable=False)
    source = source.reading(definition)

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines=_UNNAMED),
        source=source,
        memberships=source.memberships,
    )

    assert source.check_added_codes(computed).codes == {
        _PURPOSE_HEALTH.dcid.removeprefix("dcid:"): 1,
        _PURPOSE_MALARIA.dcid.removeprefix("dcid:"): 2,
    }


def test_the_caution_of_absent_codes_names_five_and_counts_the_rest():
    codes = Counter({f"Code{at}": 9 - at for at in range(7)})
    absent = AbsentCodes(codes=codes, parties=Counter({("country/KEN",): 1}))

    warning = build.absent_codes_warning(
        absent, fields={"country/KEN": {"label": "Kenya"}}, code_index=_ledger_index()
    )

    assert not schema_errors("Warning", warning)
    assert [code["id"] for code in warning["params"]["codes"]] == [f"Code{at}" for at in range(5)]
    assert warning["params"]["code_count"] == 7
    assert warning["params"]["places"] == [{"id": "country/KEN", "label": "Kenya"}]
    assert "2 more" in warning["detail"] and "Kenya" in warning["detail"]


@pytest.mark.parametrize(
    ("parties", "params", "said"),
    [
        (
            [("country/KEN",)],
            {"places": 1},
            "several types of aid, and Bilateral and Multilateral have no figure for Kenya",
        ),
        (
            [("country/KEN",), ("country/GHA",)],
            {"places": 2},
            "The types of aid are Bilateral and Multilateral. The places or donors are Ghana and "
            "Kenya.",
        ),
        # Two sums, of which one has several donors and the other several of both.
        (
            [("country/USA", "country/KEN"), ("country/USA",)],
            {"places": 2},
            "The places or donors are USA and Kenya.",
        ),
    ],
    ids=["one-party", "two", "two-sums"],
)
def test_codes_and_parties_are_listed_apart_where_some_pairs_have_a_figure(parties, params, said):
    index = current_release().views.code_index
    codes = [index.code_by_dcid(f"DAC1AidType{code}") for code in ("1015", "2000")]
    assert None not in codes
    names = {"DAC1AidType1015": "Bilateral", "DAC1AidType2000": "Multilateral"}
    named = SimpleNamespace(
        declarations=index.declarations,
        code_by_dcid=lambda code: replace(index.code_by_dcid(code), label=names[code]),
    )
    labels = {"KEN": "Kenya", "GHA": "Ghana", "USA": "USA"}

    warning = build.absent_codes_warning(
        AbsentCodes(codes=Counter(list(names)), parties=Counter(parties)),
        fields={f"country/{code}": {"label": label} for code, label in labels.items()},
        code_index=cast(Any, named),
    )

    assert not schema_errors("Warning", warning)
    assert said in warning["detail"]
    assert {name: len(warning["params"][name]) for name in params} == params
    assert warning["params"]["count"] == len(warning["params"]["places"])


@pytest.mark.parametrize(
    ("codes", "by", "refused"),
    [
        (("1010", "1015"), (), True),
        (("1010", "1015"), ("dac1AidType",), False),
        (("1015", "2000"), (), False),
    ],
    ids=["a-code-and-its-part", "codes-apart", "two-parts"],
)
def test_a_sum_over_codes_not_declared_to_add_up_is_refused_where_one_is_in_another(
    monkeypatch, codes, by, refused
):
    """Bilateral aid (1015) and multilateral aid (2000) are the two parts of ODA (1010)."""
    index = current_release().views.code_index
    variables = [f"Amount_FinancialFlow_Net_Disbursement_DAC1AidType{c}_Nominal" for c in codes]
    frame = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": f"dcid:{variable}",
                "financingProvider": "country/USA",
                "time_period": year,
                "value": 4.0,
                "measurementMethod": None,
                "provenance": "dcid:provenance/OECDDAC1",
                "unit": "USD",
            }
            for variable in variables
            for year in ("2021", "2022")
        ],
    )
    definition = _definition(_sum("provider", *by))
    source = _stored(monkeypatch, frame, resolved=variables, index=index).reading(definition)
    lines = Lines(
        keys=frozenset({"dac1AidType", "provider"}), slots=frozenset({"dac1AidType"}), base=True
    )

    computed = compute_analysis(
        derived_request(definition, versions={"a": _A}, lines={"a": lines}),
        source=source,
        memberships=replace(source.memberships, series=series_facts(index, unlisted={})),
    )

    assert bool(certain_faults(computed.evaluation)) is refused
    assert computed.evaluation.frame.num_rows == (4 if by else 2)
    assert not source.check_added_codes(computed)
