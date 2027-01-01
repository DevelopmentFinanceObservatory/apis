"""A sum over codes that a derived build's input keeps apart, where it lacks a code whose amount is
not known (`absent_codes`), and the caution of a value that adds two organisations' rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.definition.lines import Lines, output_lines
from dfo_analysis_engine.kernel.memberships import PlaceOverlap
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.builds import findings, step_columns, stored_versions
from dfo_apis.datasets.analysis.builds.absent_codes import AbsentCodes, passes
from dfo_apis.datasets.analysis.builds.added_codes import codes_lacking
from dfo_apis.datasets.analysis.builds.findings import (
    CodesLacking,
)
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.shared_series import certain_faults
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.summed_frames import TOTAL
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    calculation_plan,
    kept_by_filters,
    level_columns_read,
)
from dfo_apis.datasets.analysis.builds.variable_measures import distinct_cells
from dfo_apis.datasets.analysis.counted_twice import series_facts
from dfo_apis.datasets.analysis.runner.computing import Computed
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.stores.specs import runtime
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import (
    as_built,
    no_store,
    warnings_of,
)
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
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of, schema_errors

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_SCHOOLS = replace(_PURPOSE_HEALTH, dcid="dcid:CRSPurposeCode113", code="113", label="Schools")
_WATER = replace(_PURPOSE_HEALTH, dcid="dcid:CRSPurposeCode140", code="140", label="Water")
_UGANDA = "country/UGA"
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
    runtime.opens_new_definitions.cache_clear()
    yield
    runtime.opens_new_definitions.cache_clear()


def _definition(*steps: dict[str, Any], **other: InputVersion) -> dict[str, Any]:
    inputs = {name: version.dataset_id for name, version in {"a": _A, **other}.items()}
    return canonical_definition({"identity_version": 2, "inputs": inputs, "steps": list(steps)})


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
    uganda: tuple[str, ...] = (),
    reporters: bool = True,
) -> StoredVersions:
    """A build over the rows of Kenya that North files on health in the years `health` and South
    files on malaria from `first_year` to `last_year`. North has no data in 2024. The definition
    resolved to both, and `absent_zero` is whether the dataset counts a code with no row as zero.
    South files the purposes `net` too in the years of each, under another measure, and malaria in
    Uganda in the years `uganda`. `reporters` is whether the dataset says that its members report
    overlapping accounts, and `summable` whether the purposes are declared to add up."""
    years = range(first_year, last_year + 1)
    rows = [
        *(("SV_health", year, 10.0, _NORTH) for year in health),
        *(("SV_malaria", str(year), 4.0, _SOUTH) for year in years),
    ]
    index = _ledger_index(absent_zero=absent_zero, reporters=reporters)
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
        ]
        + [
            ("dcid:SV_malaria", "country/USA", _UGANDA, year, 7.0, None, _LEDGER, _SOUTH, "USD")
            for year in uganda
        ],
    )
    return _stored(monkeypatch, frame, resolved=resolved, index=index)


def _stored(
    monkeypatch: pytest.MonkeyPatch, frame: Frame, *, resolved: list[str], index: CodeIndex
) -> StoredVersions:
    """A build over the one base version `frame`, whose definition resolved to the variables
    `resolved`."""
    monkeypatch.setattr(stored_versions, "read_version_frame", lambda version, *, reads: frame)
    parties = {"provider": ["country/USA"], "recipient": ["country/KEN"]}
    source = StoredVersions(
        stored_inputs=no_store(
            definitions={
                _A.dataset_id: {
                    "identity_version": 2,
                    "roles": parties,
                    "shape": {"variable": resolved[0]},
                    "facets": {"provenance": _LEDGER},
                    "window": {"kind": "all"},
                }
            }
        ),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=index,
        coverage=lambda: _HELD_COVERAGE,
        checks_codes=True,
    )
    source.stored_inputs.versions[_A.version_id] = as_built(
        version_stand_in(
            dataset_id=_A.dataset_id,
            version_id=_A.version_id,
            inputs={},
            facts=facts_of(coverage={"rows": frame.num_rows}),
            manifest={
                "trace": {
                    "facets": [{"axis": "provenance", "ref": _LEDGER}],
                    "resolved_stat_vars": [
                        {"ref": f"dcid:{ref}", "observation_count": 1} for ref in resolved
                    ],
                }
            },
        ),
        code_index=index,
    )
    return source


def _computed(source: StoredVersions, *steps: dict[str, Any]) -> tuple[Computed, AbsentCodes]:
    """The calculation of `steps` over `source`, and the codes it lacks as a build checks them."""
    computed = compute_plan(
        calculation_plan(_definition(*steps), versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
        overlapping=frozenset({_NORTH, _SOUTH}),
    )
    assert isinstance(computed, Computed)
    return computed, codes_lacking(source, computed)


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

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
        overlapping=frozenset({_NORTH, _SOUTH}),
    )

    assert findings.adds_reporters(computed.evaluation) == (not apart)
    # Each purpose is filed by one organisation, so the read itself adds none.
    assert source.run.adds_reporters == set()


def test_a_read_that_adds_codes_counts_a_missing_one_as_zero_in_a_year_its_reporter_has(
    monkeypatch,
):
    source = _source(monkeypatch, last_year=2023)

    # North has no health row in 2022, and data of another recipient.
    by_modality = {"by": ["crsCooperationModality", "time_period"], "op": "sum"}
    frame = source.root_frame(source.version(_A.version_id), groupby=by_modality)

    totals = {row["time_period"]: row["value"] for row in frame.table.to_pylist()}
    assert totals == {"2021": 14.0, "2022": 4.0, "2023": 14.0}
    assert source.run.adds_reporters == {_A.version_id}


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
        frame = source.root_frame(version, groupby=TOTAL)
        return sorted(row["value"] for row in frame.table.to_pylist())

    if health:
        assert summed() == [6.0] * 3 + [14.0] * 3
        return
    with pytest.raises(RollupNotSummableError) as missing:
        summed()
    assert missing.value.precondition == "missing_members"


_LAST = ("2024",)
_PLACES = ("country/KEN", _UGANDA)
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
        compute_plan(
            calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
            source=source,
            memberships=source.memberships,
        )

    assert missing.value.precondition == "missing_members"


@pytest.mark.parametrize(
    ("base", "kept", "refused"),
    [
        ({"last_year": 2023}, _filter("recipient", "country/KEN"), False),
        ({}, _filter("recipient", "country/KEN"), True),
        ({"health": ()}, _filter("recipient", "country/KEN"), True),
        # Uganda lacks health in 2024, the one year with no known amount of it.
        ({"last_year": 2023, "uganda": _LAST}, _filter("recipient", "country/KEN"), False),
        ({"last_year": 2023, "uganda": _LAST}, _filter("recipient", _UGANDA), True),
        ({"last_year": 2023, "uganda": _LAST}, _filter("recipient", *_PLACES), True),
        ({"uganda": _LAST}, _years(2023, name="kept"), False),
        ({"uganda": _LAST}, _years(2024, name="kept"), True),
        ({}, _years(2024, 2024, name="kept"), True),
        ({"last_year": 2023}, _filter("provider", "country/USA"), False),
        ({}, _filter("provider", "country/USA"), True),
    ],
    ids=[
        *("known", "one-not-known", "one-with-no-row"),
        *("dropped-place", "kept-place", "both-places"),
        *("dropped-year", "every-year", "kept-year"),
        *("known-provider", "provider-not-known"),
    ],
)
@pytest.mark.parametrize(
    "step",
    [
        {"as": "t", "op": "growth", "input": "a", "operation": "difference"}
        | {"period": {"from": 2022, "to": 2023}},
        _sum("recipient"),
        _LESS,
    ],
    ids=["growth", "aggregate", "compare"],
)
def test_a_total_over_a_stored_filter_lacks_the_codes_its_base_does(
    monkeypatch, step, base, kept, refused
):
    """Of the rows its filter keeps, whether it is stored or a step of the same definition."""
    filtered = _definition(kept)
    stored = InputVersion(dataset_id="spec_" + "b" * 32, version_id="cv_" + "b" * 32)
    base = _source(monkeypatch, **base)
    whole = base.stored_frame(base.stored_inputs.versions[_A.version_id])
    [predicate] = kept_by_filters(filtered)[_A.dataset_id][0]
    words = {"origin": "financingProvider", "destination": "financingRecipient"}
    word = words.get(predicate["column"], predicate["column"])
    rows = whole.table.filter(passes(whole.table, [{**predicate, "column": word}]))
    left = Frame.from_table(columns=whole.columns, table=rows)
    monkeypatch.setattr(
        stored_versions,
        "read_version_frame",
        lambda version, *, reads: left if version.inputs else whole,
    )
    base.stored_inputs.definitions[stored.dataset_id] = filtered
    base.stored_inputs.versions[stored.version_id] = cast(
        Any,
        version_stand_in(
            dataset_id=stored.dataset_id,
            version_id=stored.version_id,
            inputs={"a": _A.version_id},
            facts=facts_of(
                coverage={"rows": base.rows(base.stored_inputs.versions[_A.version_id])}
            ),
            manifest=None,
        ),
    )
    monkeypatch.setattr(StoredInputs, "calculation", lambda *_: (filtered, _UNNAMED), raising=True)
    above = {side: "kept" for side in ("input", "of") if side in step}

    def answer(definition, version, lines):
        source = base.reading(definition)
        try:
            computed = compute_plan(
                calculation_plan(definition, versions={"a": version}, lines=lines),
                source=source,
                memberships=source.memberships,
            )
        except RollupNotSummableError as missing:
            return missing.precondition
        rows = computed.evaluation.frame.table.to_pylist()
        return sorted((row["time_period"], row["value"]) for row in rows)

    inline = answer(_definition(kept, {**step, **above}), _A, _UNNAMED)
    outer = canonical_definition(
        {"identity_version": 2, "inputs": {"a": stored.dataset_id}, "steps": [step]}
    )

    assert (inline == "missing_members") is refused
    assert answer(outer, stored, {"a": output_lines(filtered, _UNNAMED)}) == inline


def test_the_rows_held_for_the_check_of_codes_are_counted_once_a_frame(monkeypatch):
    """Both measures of the base are read from the one frame of the version."""
    source = _source(monkeypatch, net={_SCHOOLS: ("2021",)})
    version = source.version(_A.version_id)
    frame = source.stored_frame(version)

    source.root_frame(version, groupby={"by": ["crsPurpose", "time_period"], "op": "sum"})

    assert len(source.shared.code_rows[_A.version_id]) == 2
    assert source.held_bytes == frame.table.nbytes
    reads = source.shared.code_rows[_A.version_id]
    [first, *_] = reads
    copied = Frame.from_table(columns=frame.columns, table=frame.table.slice(0))
    reads[first] = replace(reads[first], frame=copied)
    assert source.held_bytes == 2 * frame.table.nbytes


def test_the_rows_held_for_the_check_of_totals_are_counted_once_a_frame(monkeypatch):
    definition = _definition(_LESS)
    source = _source(monkeypatch, first_year=2024, absent_zero=False, summable=False)
    source = source.reading(definition)
    compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
        source=source,
        memberships=source.memberships,
    )

    [totals] = source.run.total_rows.values()
    frame = source.stored_frame(source.version(_A.version_id))
    assert source.held_bytes == frame.table.nbytes
    [first] = totals
    copied = Frame.from_table(columns=frame.columns, table=frame.table.slice(0))
    totals[("SV_other",)] = replace(totals[first], frame=copied)
    assert source.held_bytes == 2 * frame.table.nbytes


def test_a_total_over_unnamed_codes_that_adds_two_reporting_organisations_is_known(monkeypatch):
    definition = _definition(_sum("provider"))
    source = _source(monkeypatch, last_year=2023).reading(definition)

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
        source=source,
        memberships=source.memberships,
    )

    rows = computed.evaluation.frame.table.to_pylist()
    assert {row["time_period"]: row["value"] for row in rows} == {
        "2021": 14.0,
        "2022": 4.0,
        "2023": 14.0,
    }
    assert source.run.adds_reporters == {_A.version_id}


def test_the_latest_year_of_a_breakdown_is_counted_where_its_total_lacks_a_code(monkeypatch):
    """The year is counted over the lines that have a row, and no total is made for it."""
    rank = {"as": "r", "op": "rank", "input": "t", "by": "value", "limit": 1, "period": "latest"}
    definition = _definition(_sum("crsPurpose"), rank)
    source = _source(monkeypatch).reading(definition)
    lines = {"a": replace(_UNNAMED["a"], codes=frozenset({"crsPurpose"}))}

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=lines),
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


@pytest.mark.parametrize(
    ("steps", "lacking"),
    [
        ([_LESS], (1, 2)),
        ([_years(2023), {**_LESS, "input": "recent", "of": "recent"}], (0, 2)),
        ([_years(2021, 2021), {**_LESS, "input": "recent", "of": "recent"}], (0, 1)),
        # A year that the steps count from the rows.
        (
            [
                {**_LESS, "operation": "sum"},
                {**_years(0, {"latest": 0}), "input": "t"},
            ],
            (1, 0),
        ),
        # A growth reads its first year and its last.
        (
            [
                {**_LESS, "operation": "sum"},
                {"as": "g", "op": "growth", "input": "t", "operation": "difference"}
                | {"period": {"from": 2021, "to": 2023}},
            ],
            (0, 2),
        ),
    ],
    ids=["every-year", "to-2023", "one-year", "latest-year", "two-years"],
)
def test_a_total_of_one_row_a_year_of_codes_not_declared_to_add_up_names_the_ones_it_lacks(
    monkeypatch, steps, lacking
):
    """In the years that the steps keep."""
    definition = _definition(*steps)
    # Health has rows in 2021 and 2023, and malaria in 2024.
    source = _source(monkeypatch, first_year=2024, absent_zero=False, summable=False)
    source = source.reading(definition)

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
        source=source,
        memberships=source.memberships,
    )

    codes = (_PURPOSE_HEALTH.dcid, _PURPOSE_MALARIA.dcid)
    expected = {code.removeprefix("dcid:"): n for code, n in zip(codes, lacking, strict=True) if n}
    absent = codes_lacking(source, computed)
    assert absent.codes == expected
    assert absent.parties == {("country/KEN",): sum(lacking)}


_LEVEL_LINES = {
    "a": replace(
        _UNNAMED["a"],
        keys=frozenset({"recipient"}),
        columns=frozenset({"provider"}),
        codes=frozenset({"crsPurpose"}),
    )
}
_EACH = {"as": "t", "op": "compare", "input": "a", "of": "a", "operation": "sum"}
_IN_2023 = {"period": 2023, "limit": 5}
_POSITIONS = {"period": "all", "per_period": True, "limit": "all", "output": "position"}
_UGANDA_ALONE = {"column": "recipient", "in": [_UGANDA]}
_AT_COUNTRY_ALONE = {"column": "recipient", "place_level": "Country"}
_SHARE = {"as": "r", "op": "share", "input": "t", "of": "t", "by": "recipient"}


def _ranked(**stated: Any) -> dict[str, Any]:
    return {"as": "r", "op": "rank", "input": "t", "by": "value", **stated}


def _then(where: dict[str, Any], *, source: str = "r") -> dict[str, Any]:
    return {"as": "kept", "op": "filter", "input": source, "where": where}


def _in_year(year: int) -> dict[str, Any]:
    return {"column": "period", "comparison": "=", "value": year}


@pytest.mark.parametrize(
    ("steps", "kenya", "uganda"),
    [
        ([_then(_UGANDA_ALONE, source="t"), {**_ranked(**_IN_2023), "input": "kept"}], 0, 1),
        ([_ranked(**_IN_2023), _then(_UGANDA_ALONE)], 1, 1),
        ([_ranked(**{**_IN_2023, "limit": "all"}), _then(_UGANDA_ALONE)], 1, 1),
        ([_ranked(**_POSITIONS), _then(_UGANDA_ALONE)], 3, 3),
        # Each year is ranked apart.
        ([_ranked(**_POSITIONS), _then(_in_year(2022))], 1, 1),
        ([_ranked(**_IN_2023, partition_by=["recipient"]), _then(_UGANDA_ALONE)], 0, 1),
        ([_ranked(**_IN_2023), _then(_AT_COUNTRY_ALONE)], 1, 1),
        ([_ranked(**_IN_2023, partition_by=["recipient"]), _then(_AT_COUNTRY_ALONE)], 0, 1),
        # The year of a peak rests on the other years.
        (
            [
                {**_sum("recipient", source="t"), "as": "r", "operation": "max", "period": "all"},
                _then(_in_year(2021)),
            ],
            3,
            3,
        ),
        # The denominator is the total of both.
        ([{**_SHARE, "match": "pooled"}, _then(_UGANDA_ALONE)], 3, 3),
        ([{**_SHARE, "match": "keyed"}, _then(_UGANDA_ALONE)], 0, 3),
    ],
    ids=[
        *("filter-first", "limit", "no-limit", "positions", "one-year", "partition"),
        *("level", "level-of-a-partition", "peak", "share-of-all", "keyed-share"),
    ],
)
def test_a_total_that_a_step_rests_on_is_checked_though_a_later_filter_drops_it(
    monkeypatch, steps, kenya, uganda
):
    """Kenya and Uganda have malaria alone in each year from 2021 to 2023."""
    typed = {"country/KEN": "City", _UGANDA: "Country"}

    def fields(enrichment, refs, *, deadline):
        return {ref: {"type": typed[ref]} for ref in refs}

    def kinds(field, ref, **_):
        return "party" if field == "party_kind" else None

    monkeypatch.setattr(step_columns, "read_entity_fields", fields)
    monkeypatch.setattr(step_columns, "row_party_cell", kinds)
    definition = _definition(_EACH, *steps)
    source = _source(
        monkeypatch, last_year=2023, health=(), uganda=_EARLY, absent_zero=False, summable=False
    ).reading(definition)
    lines = replace(_LEVEL_LINES["a"], keys=frozenset({"provider", "recipient"}))

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines={"a": lines}),
        source=source,
        memberships=source.memberships,
    )

    absent = codes_lacking(source, computed)
    expected = {("country/KEN",): kenya, (_UGANDA,): uganda}
    assert absent.parties == {party: years for party, years in expected.items() if years}


def test_an_average_position_rests_on_the_codes_of_every_party_ranked(monkeypatch):
    """Kenya and Uganda have malaria alone in each year from 2021 to 2023."""
    monkeypatch.setattr(
        step_columns,
        "row_party_cell",
        lambda field, ref, **_: "party" if field == "party_kind" else None,
    )
    definition = _definition(
        {**_ranked(**_POSITIONS), "input": "a"},
        _then(_UGANDA_ALONE),
        {**_sum("recipient", "period", source="kept"), "operation": "mean"},
    )
    source = _source(
        monkeypatch, last_year=2023, health=(), uganda=_EARLY, absent_zero=False, summable=False
    ).reading(definition)

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
    )

    absent = codes_lacking(source, computed)
    assert absent.parties == {("country/KEN",): 3, (_UGANDA,): 3}


@pytest.mark.parametrize("chooses", [False, True], ids=["every-row", "chosen-by-value"])
def test_a_group_total_that_a_sum_leaves_out_lacks_no_code(monkeypatch, chooses):
    """Each donor's total has bilateral aid alone, and that of all DAC countries is the sum of the
    others. A step that chooses rows by their values may have cut one off by the group's total."""
    index = current_release().views.code_index
    variables = [
        f"Amount_FinancialFlow_Net_Disbursement_DAC1AidType{code}_Nominal"
        for code in ("1015", "2000")
    ]
    amounts = {"DACCountriesTotal": 5.0, "country/DEU": 3.0, "country/FRA": 2.0}
    frame = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": f"dcid:{variables[0]}",
                "financingProvider": donor,
                "time_period": "2021",
                "value": value,
                "measurementMethod": None,
                "provenance": "dcid:provenance/OECDDAC1",
                "unit": "USD",
            }
            for donor, value in amounts.items()
        ],
    )
    definition = _definition(
        {**_LESS, "operation": "sum"}, {**_sum("period", source="t"), "as": "u"}
    )
    source = _stored(monkeypatch, frame, resolved=variables, index=index).reading(definition)
    lines = {"a": Lines(keys=frozenset({"provider"}), base=True)}

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=lines),
        source=source,
        memberships=replace(source.memberships, states_result=True),
    )

    assert computed.evaluation.frame.table.column("value").to_pylist() == [10.0]
    assert source.run.total_rows
    absent = codes_lacking(source, computed, chooses=chooses)
    group = {("DACCountriesTotal",): 1} if chooses else {}
    assert absent.parties == {("country/DEU",): 1, ("country/FRA",): 1, **group}


def test_the_caution_of_absent_codes_names_five_and_counts_the_rest():
    codes = Counter({f"Code{at}": 9 - at for at in range(7)})
    absent = AbsentCodes(codes=codes, parties=Counter({("country/KEN",): 1}))

    [warning] = warnings_of(
        [CodesLacking(absent)],
        sides=Sides([], {}),
        fields={"country/KEN": {"label": "Kenya"}},
        codes=_ledger_index(),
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

    [warning] = warnings_of(
        [CodesLacking(AbsentCodes(codes=Counter(list(names)), parties=Counter(parties)))],
        sides=Sides([], {}),
        fields={f"country/{code}": {"label": label} for code, label in labels.items()},
        codes=named,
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

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines={"a": lines}),
        source=source,
        memberships=replace(source.memberships, series=series_facts(index, unlisted={})),
    )

    assert bool(certain_faults(computed.evaluation)) is refused
    assert computed.evaluation.frame.num_rows == (4 if by else 2)
    assert not codes_lacking(source, computed)


def test_the_variables_of_a_column_are_read_whatever_the_codes_of_each_chunk():
    """Each chunk numbers its own words, so one code stands for two of them."""
    chunks = [
        pa.array(words, pa.string()).dictionary_encode()
        for words in (["b", "a", "b"], ["c", "b", None], ["", "a"])
    ]
    column = pa.chunked_array(chunks)
    assert len({tuple(chunk.dictionary.to_pylist()) for chunk in chunks}) == 3

    assert distinct_cells(pa.table({"stat_var": column}), "stat_var") == ("a", "b", "c")


_KENYA, _IN_UGANDA = (
    {**_filter("recipient", place), "as": name}
    for name, place in (("ken", "country/KEN"), ("uga", _UGANDA))
)
_TWO_YEARS = {"as": "r", "op": "rank", "by": "value", "limit": 1, "period": {"last": 2}}
_KENYA_LESS = {"as": "t", "op": "compare", "input": "ken", "operation": "difference"}


@pytest.mark.parametrize(
    ("steps", "totals"),
    [
        ([_KENYA, _sum("provider", source="ken")], [14.0, 4.0, 14.0]),
        # Uganda's total lacks a code, and a step reads it.
        ([_KENYA, {**_KENYA_LESS, "of": "a", "by": ["provider"]}], None),
        ([_KENYA, _IN_UGANDA, {**_KENYA_LESS, "of": "uga", "by": ["provider"]}], None),
        ([_IN_UGANDA, _KENYA, {**_KENYA_LESS, "of": "uga", "by": ["provider"]}], None),
        # What a filter keeps is not known before the latest year is.
        ([_years(2024, {"latest": 0}), _sum("provider", source="recent")], None),
        # The latest year is counted over Kenya, which has 2022 and 2023.
        ([_KENYA, {**_TWO_YEARS, "input": "ken"}], [18.0]),
        # It is counted over every year, so of 2023 and 2024 the filter keeps one.
        ([_years(2023), {**_TWO_YEARS, "input": "recent"}], [14.0]),
    ],
    ids=[
        "one-place",
        "every-place",
        "each-place",
        "places-in-turn",
        "latest-year",
        "latest-of-a-place",
        "latest-of-every-year",
    ],
)
def test_a_total_is_refused_for_a_code_missing_in_any_row_that_a_step_reads(
    monkeypatch, steps, totals
):
    definition = _definition(*steps)
    source = _source(monkeypatch, last_year=2023, uganda=_LAST).reading(definition)

    def run():
        request = calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED)
        return compute_plan(request, source=source, memberships=source.memberships)

    if totals is None:
        with pytest.raises(RollupNotSummableError) as missing:
            run()
        assert missing.value.precondition == "missing_members"
    else:
        assert run().evaluation.frame.table.column("value").to_pylist() == totals


@pytest.mark.parametrize(
    ("health", "last_year"),
    [(("2021",), 2024), ((), 2024), (("2024",), 2025)],
    ids=["two-codes-kept", "one-code-kept", "other-code-dropped"],
)
def test_a_dropped_line_counts_to_the_latest_year_as_its_total_would(
    monkeypatch, health, last_year
):
    """Of the lines of Kenya and Uganda one has `last_year`, half of them, whether the sum of the
    rows kept has the name of the dataset or of the one variable they are of."""
    before = {"from": {"latest": 2022 - last_year}, "to": {"latest": 2023 - last_year}}
    growth = {"as": "g", "op": "growth", "input": "recent", "operation": "difference"}
    definition = _definition(_years(2023), {**growth, "period": before})
    source = _source(monkeypatch, health=health, last_year=last_year, uganda=_EARLY)
    source = source.reading(definition)

    request = calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED)
    grown = compute_plan(request, source=source, memberships=source.memberships)

    assert set(grown.evaluation.frame.table.column("time_period").to_pylist()) == {"2022/2023"}


@pytest.mark.parametrize("net", [None, {_SCHOOLS: ("2021",)}], ids=["one-measure", "two-measures"])
@pytest.mark.parametrize(
    ("last_year", "stored"),
    [
        (2023, {"health": ()}),
        (2024, {"health": ()}),
        # Kenya's row of 2024 is of health, of which the filter keeps none.
        (2024, {"health": ("2024",), "last_year": 2023}),
    ],
    ids=["every-row", "rows-kept", "other-code-dropped"],
)
def test_an_amount_added_twice_is_found_beside_a_dropped_line(monkeypatch, last_year, stored, net):
    """Uganda's aid in one dataset is added to that of Kenya in another, which is here a part of it,
    in a year with rows of one measure. A total of 2024, which the filter on years drops, lacks a code."""
    in_2022 = _years(2023, {"latest": 2022 - last_year})
    other = InputVersion(dataset_id="spec_" + "b" * 32, version_id="cv_" + "b" * 32)
    definition = _definition(
        _years(2023),
        {**_years(2023), "input": "b", "as": "recent_b"},
        {**_KENYA, "input": "recent", "as": "ken_all"},
        {**in_2022, "input": "ken_all", "as": "ken"},
        {**_IN_UGANDA, "input": "recent_b", "as": "uga_all"},
        {**in_2022, "input": "uga_all", "as": "uga"},
        {**_KENYA_LESS, "of": "uga", "by": ["provider"], "operation": "sum"},
        b=other,
    )
    uganda = tuple(map(str, range(2021, last_year + 1)))
    source = _source(
        monkeypatch, **{"last_year": last_year, "uganda": uganda, "net": net, **stored}
    )
    source.stored_inputs.definitions[other.dataset_id] = source.stored_inputs.definitions[
        _A.dataset_id
    ]
    same = SimpleNamespace(**vars(source.stored_inputs.versions[_A.version_id]))
    same.dataset_id, same.version_id = other.dataset_id, other.version_id
    source.stored_inputs.versions[other.version_id] = cast(Any, same)
    source = source.reading(definition)
    part = PlaceOverlap(places=("country/KEN", _UGANDA), shared="country/KEN")
    memberships = replace(source.memberships, places=lambda refs: [part])

    request = calculation_plan(
        definition, versions={"a": _A, "b": other}, lines=dict.fromkeys("ab", _UNNAMED["a"])
    )
    computed = compute_plan(request, source=source, memberships=memberships)

    assert (found := computed.evaluation.counted_twice.found) is not None
    assert set(found.refs) == {"country/KEN", _UGANDA}


@pytest.mark.parametrize(
    ("dataset", "copied"),
    [
        # Every code with no row counts as zero, so no total is made again.
        ({"reporters": False}, False),
        ({"reporters": True}, True),
        ({"absent_zero": False, "reporters": False}, True),
    ],
    ids=["zero", "zero-in-some-years", "not-known"],
)
def test_a_copy_of_the_rows_a_filter_keeps_is_priced_where_a_total_can_lack_a_code(
    monkeypatch, dataset, copied
):
    def priced(*steps):
        source = _source(monkeypatch, **dataset).reading(_definition(*steps))
        return source.copy_bytes(source.version(_A.version_id), groupby=TOTAL, rows=1_800_000)

    # A step that reads every row refuses a total that lacks a code, with no copy.
    assert priced(_KENYA, {**_KENYA_LESS, "of": "a", "by": ["provider"]}) == 0
    assert priced(_KENYA, _sum("provider", source="ken")) == copied * 630_000_000


_AT_COUNTRY = {
    "as": "kept",
    "op": "filter",
    "input": "a",
    "where": {"column": "recipient", "place_level": "Country"},
}


@pytest.mark.parametrize(
    ("types", "refused"),
    [("Country,Place", True), ("ProvisionalNode", False)],
    ids=["country", "group"],
)
@pytest.mark.parametrize(
    "steps",
    [
        [
            _AT_COUNTRY,
            {"as": "g", "op": "growth", "input": "kept", "operation": "difference"}
            | {"period": {"from": 2022, "to": 2023}},
        ],
        [
            _sum("crsPurpose", "recipient"),
            {**_AT_COUNTRY, "input": "t"},
            {**_sum("recipient", source="kept"), "as": "u", "period": "all"},
        ],
    ],
    ids=["totals", "codes"],
)
def test_a_code_that_only_a_place_at_no_kept_level_lacks_refuses_nothing(
    monkeypatch, steps, types, refused
):
    """Kenya has every code. Uganda, of the graph's `types`, has no health row."""
    typed = {"country/KEN": "Country,Place", _UGANDA: types}

    def fields(enrichment, refs, *, deadline):
        return {ref: {"type": typed[ref]} for ref in refs}

    monkeypatch.setattr(step_columns, "read_entity_fields", fields)
    definition = _definition(*steps)
    source = _source(
        monkeypatch,
        last_year=2023,
        health=("2021", "2022", "2023"),
        absent_zero=False,
        uganda=("2022", "2023"),
    ).reading(definition)

    def run():
        computed = compute_plan(
            calculation_plan(definition, versions={"a": _A}, lines=_LEVEL_LINES),
            source=source,
            memberships=source.memberships,
        )
        assert isinstance(computed, Computed)
        assert not codes_lacking(source, computed)
        return computed.evaluation.frame.table.column("value").to_pylist()

    if refused:
        with pytest.raises(RollupNotSummableError) as missing:
            run()
        assert missing.value.precondition == "missing_members"
    else:
        assert run() == ([0.0] if steps[0] is _AT_COUNTRY else [42.0])


def test_the_types_a_filter_on_a_level_reads_are_priced(monkeypatch):
    def fields(enrichment, refs, *, deadline):
        return {ref: {"type": "Country"} for ref in refs}

    monkeypatch.setattr(step_columns, "read_entity_fields", fields)

    def priced(where):
        definition = _definition({**_AT_COUNTRY, "where": {"column": "recipient", **where}})
        source = _source(monkeypatch).reading(definition)
        monkeypatch.setattr(StoredVersions, "rows", lambda *_: 1_000)
        reserved = []

        def permit(price):
            reserved.append(price.bytes)
            return nullcontext()

        compute_plan(
            calculation_plan(definition, versions={"a": _A}, lines=_LEVEL_LINES),
            source=source,
            memberships=source.memberships,
            permit=permit,
        )
        [held] = reserved
        return held

    assert priced({"place_level": "Country"}) - priced({"in": ["country/KEN"]}) == 470_000


def test_the_types_are_read_and_priced_for_the_inputs_a_filter_on_a_level_reads_alone():
    def read(*steps, columns=("recipient",)):
        definition = _definition(*steps, b=InputVersion("spec_" + "b" * 32, "cv_" + "b" * 32))
        lines = {"a": _LEVEL_LINES["a"], "b": Lines(keys=frozenset(columns), base=True)}
        found = level_columns_read(definition, lines)
        return {dataset_id[-1]: set(found) for dataset_id, found in found.items()}

    kept = {**_AT_COUNTRY, "input": "a"}
    name = kept["as"]
    share = {"as": "s", "op": "share", "by": "recipient", "of": "b"}
    joined = {**share, "op": "join", "input": "a"}
    assert read(kept, {**share, "input": name}) == {"a": {"recipient"}}
    assert read({**share, "input": "a"}, {**kept, "input": "s"}) == {"a": {"recipient"}}
    assert read(joined, {**kept, "input": "s"}) == {"a": {"recipient"}, "b": {"recipient"}}
    assert read(
        {**joined, "by": {"recipient": "place"}}, {**kept, "input": "s"}, columns=["place"]
    ) == {"a": {"recipient"}}


@pytest.mark.parametrize(
    ("rows", "lacks", "total"),
    # The worker's ledger has room for growth over these rows, and over the first with a copy.
    [(1_600_000, True, True), (1_800_000, False, True), (1_800_000, True, False)],
    ids=["copy-fits", "no-room-and-none-missing", "no-room"],
)
def test_a_calculation_with_no_room_for_a_copy_is_refused_for_a_missing_code_alone(
    monkeypatch, rows, lacks, total
):
    """Uganda, which the filter drops, lacks a code in 2024 where `lacks`."""
    definition = _definition(
        _KENYA,
        {"as": "g", "op": "growth", "input": "ken", "operation": "difference"}
        | {"period": {"from": 2022, "to": 2023}},
    )
    source = _source(
        monkeypatch,
        last_year=2023,
        uganda=_LAST if lacks else ("2023",),
    ).reading(definition)
    monkeypatch.setattr(StoredVersions, "rows", lambda *_: rows)
    monkeypatch.setattr(StoredVersions, "fold_groups", lambda *_, **__: 100_000)
    ledger = ByteLedger.single(DatasetsBuildSettings().single_holder_bytes)
    reserved = []

    def permit(price):
        reserved.append(price.bytes)
        return nullcontext()

    def run():
        return compute_plan(
            calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
            source=source,
            memberships=source.memberships,
            permit=permit,
            ledger=ledger,
        )

    if total:
        [grown] = run().evaluation.frame.table.column("value").to_pylist()
        assert grown == 10.0
    else:
        with pytest.raises(RollupNotSummableError) as missing:
            run()
        assert missing.value.precondition == "missing_members"
    # 1,800,000 rows and a copy of them come to 3,764,326,592 bytes.
    assert reserved == [3_134_326_592 if rows == 1_800_000 else 3_377_326_592]
    assert reserved[0] <= ledger.budget


def test_totals_of_one_row_each_are_refused_for_any_missing_code_with_no_room_for_a_copy(
    monkeypatch,
):
    definition = _definition(_KENYA, {**_KENYA_LESS, "of": "ken"})
    source = _source(monkeypatch, last_year=2023, health=(), uganda=_LAST).reading(definition)
    reserved = []

    def run(ledger=None):
        return compute_plan(
            calculation_plan(definition, versions={"a": _A}, lines=_UNNAMED),
            source=source,
            memberships=source.memberships,
            permit=lambda price: nullcontext(reserved.append(price.bytes)),
            ledger=ledger,
        )

    run()
    run(ByteLedger.single(reserved[0]))
    with pytest.raises(RollupNotSummableError) as missing:
        run(ByteLedger.single(reserved[0] - 1))

    assert missing.value.precondition == "missing_members"
    assert reserved[0] == reserved[1] > reserved[2]
