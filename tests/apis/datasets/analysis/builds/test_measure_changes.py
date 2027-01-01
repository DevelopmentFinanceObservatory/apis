"""The warning of a figure that rests on two measures of one dataset (`measures_mixed`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow

from dfo_analysis_engine.definition.lines import Lines, output_lines
from dfo_analysis_engine.kernel.memberships import Amounts, CountedRows, Divisors
from dfo_analysis_engine.run.amounts import NOT_KNOWN
from dfo_apis.datasets.analysis.builds import measure_changes
from dfo_apis.datasets.analysis.builds.findings import MeasuresInOne, worded
from dfo_apis.datasets.analysis.builds.input_cautions import cautions_passed_on
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.measure_changes import (
    MeasuresMixed,
    measures_mixed,
    spliced_read,
)
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.builds.years_read import ALL_YEARS
from dfo_apis.datasets.serving.builds.repeated_cautions import beside_own
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.types import YearPeriod
from tests.apis.datasets.analysis.builds._inputs import (
    IN_CURRENT_PRICES,
    OwnInputs,
    no_store,
    warnings_of,
    words_of,
)
from tests.apis.datasets.analysis.builds.test_ops_decompile import _canonical
from tests.apis.datasets.analysis.builds.test_place_overlaps import _dataset, _enrichment
from tests.apis.datasets.analysis.builds.test_tree import _counts, _uk_headline_aid
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_HEADLINE = next(composite for composite in COMPOSITES if composite.kind == "spliced")
_LINES = Lines(keys=frozenset({"provider"}), base=True)


def _two_donors() -> Frame:
    """The United Kingdom's headline aid from 2010, and France's as the same amounts from 2018."""
    frame = _uk_headline_aid()
    table = frame.table.drop(["status"])
    rows = table.to_pylist()
    france = [
        {**row, "financingProvider": "country/FRA"} for row in rows if row["time_period"] >= "2018"
    ]
    both = type(table).from_pylist([*rows, *france], schema=table.schema)
    return build_frame_from_arrow(both, role_keys=["financingProvider"])


@dataclass(kw_only=True)
class _Headline(OwnInputs, StoredVersions):
    """`StoredVersions` over `base`, the rows of the datasets `a` and `b` of `provenance`, each of
    its window in `windows`, those in `gone` with no definition, and `stored`, the steps of a dataset
    computed from others, `None` where its definition is gone. Datasets are named by one letter
    each, and an origin of several letters is several datasets."""

    base: Frame
    provenance: str = _HEADLINE.provenance
    windows: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    gone: str = ""
    stored: Mapping[str, tuple[str, list[dict[str, Any]] | None]] = field(default_factory=dict)
    warnings: Mapping[str, list[dict[str, Any]]] = field(default_factory=dict)

    def version(self, version_id: str) -> Any:
        return self.stored_inputs.versions.setdefault(version_id, self._row(version_id))

    def _row(self, version_id: str) -> Any:
        name = version_id[-1]
        origin = self.stored[name][0] if name in self.stored else None
        return version_stand_in(
            dataset_id=_dataset(name),
            version_id=version_id,
            inputs={each: _version(each).version_id for each in origin or ""},
            resolved_periods=None,
            manifest={"trace": _counts([self.base])} if origin is None else None,
            facts=facts_of(build=IN_CURRENT_PRICES, warnings=self.warnings.get(name, [])),
        )

    def _definition(self, dataset_id: str) -> Any:
        if dataset_id in (_dataset("a"), _dataset("b")):
            if dataset_id[-1] in self.gone:
                raise InputUnreadable("gone")
            return {
                "facets": {"provenance": self.provenance},
                "window": dict(self.windows.get(dataset_id[-1], {"kind": "all"})),
            }
        return {"steps": self.stored[dataset_id[-1]][1] or []}

    def rows(self, version: Any) -> int:
        return self.base.num_rows

    def calculation(self, version: Any) -> Any:
        origin, steps = self.stored[version.dataset_id[-1]]
        if steps is None:
            raise InputUnreadable("gone")
        return self.tree(origin, steps)

    def tree(self, *names: Any) -> tuple[dict[str, Any], dict[str, Lines]]:
        """The definition of the steps last in `names` over the dataset before, and its lines."""
        origin, steps = names
        inputs = {name: _dataset(name) for name in origin}
        definition = _canonical({"identity_version": 2, "inputs": inputs, "steps": steps})
        return definition, {name: self._lines(name) for name in origin}

    def _lines(self, name: str) -> Lines:
        if name not in self.stored:
            return _LINES
        origin, steps = self.stored[name]
        return output_lines(*self.tree(origin, steps or [_YEARLY]))

    def stored_frame(self, version: Any) -> Any:
        name = version.dataset_id[-1]
        if name not in self.stored:
            return self.base
        origin, steps = self.stored[name]
        return self.computed(origin, steps or [_YEARLY]).frame

    def computed(self, origin: str, steps: list[dict[str, Any]], **asked: Any) -> Any:
        definition, lines = self.tree(origin, steps)
        versions = {name: _version(name) for name in origin}
        request = calculation_plan(definition, versions=versions, lines=lines)
        return compute_plan(
            request,
            source=self.reading(definition),
            memberships=replace(self.memberships, **asked),
        ).evaluation


def _version(name: str) -> InputVersion:
    return InputVersion(dataset_id=_dataset(name), version_id="cv_" + name * 32)


def _source(*, base: Frame | None = None, **stated: Any) -> _Headline:
    return _Headline(
        stored_inputs=no_store(),
        reads={},
        enrichment=_enrichment(),
        groupby_index=load_index(INDEX_FIXTURE),
        base=base or _two_donors(),
        **stated,
    )


def _stated(
    source: _Headline, origin: str, steps: list[dict[str, Any]], *, measure: str | None = None
) -> list[dict[str, Any]]:
    """The `measures_mixed` warnings of a build of `steps` over the datasets `origin`, each of
    which a reader calls by its `measure`."""
    versions = {name: _version(name) for name in origin}
    definition, lines = source.tree(origin, steps)
    read_inputs_again(source, definition, versions)
    evaluation = source.computed(origin, steps, states_result=True)
    sides = Sides(definition["steps"], dict.fromkeys(origin, measure))
    mixed = map(MeasuresInOne, source.stored_inputs.measures_mixed(evaluation, versions))
    own = worded(mixed, words_of(sides))
    years = {version.version_id: ALL_YEARS for version in versions.values()}
    passed = cautions_passed_on(
        source, definition, versions=versions, lines=lines, own=own, sides=sides, years=years
    )
    return cast(
        Any,
        [
            each.warning
            for each in (*own, *beside_own(passed, own))
            if each.finding.kind == "measures_mixed"
        ],
    )


def _spans(warnings: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    return [(span["from"], span["to"]) for each in warnings for span in each["params"]["spans"]]


def _growth(first: int, last: int, **stated: Any) -> dict[str, Any]:
    period = {"from": first, "to": last}
    return {
        "as": "g",
        "op": "growth",
        "input": "a",
        "operation": "relative",
        "period": period,
        **stated,
    }


def _only(name: str, source: str, member: str) -> dict[str, Any]:
    where = {"column": "provider", "in": [f"country/{member}"]}
    return {"as": name, "op": "filter", "input": source, "where": where}


def _over_years(source: str, operation: str, name: str = "m") -> dict[str, Any]:
    return {
        "as": name,
        "op": "aggregate",
        "input": source,
        "by": ["provider"],
        "operation": operation,
        "period": "all",
        "allow_sparse": True,
    }


_YEARLY = {"as": "y", "op": "aggregate", "input": "a", "by": ["provider"], "operation": "sum"}
_RANK = {"as": "r", "op": "rank", "input": "g", "by": "value", "limit": "all", "period": "latest"}
_TO_2018 = {"from": 2017, "to": 2018}


def _share(of: str, by: str | None = "provider", **stated: Any) -> dict[str, Any]:
    matched = {} if by is None else {"by": by}
    return {"as": "s", "op": "share", "input": "a", "of": of, **matched, **stated}


_MIXED = {
    "a change across the year": ([_growth(2017, 2018)], [(2017, 2018)]),
    "a change before it": ([_growth(2010, 2015)], []),
    "a change after it": ([_growth(2018, 2022)], []),
    "a mean of every year of the one donor with both": (
        [_over_years("a", "mean")],
        [(2010, 2025)],
    ),
    "a sum of the donor with one measure": (
        [_only("f", "a", "FRA"), _over_years("f", "sum")],
        [],
    ),
    "a peak, which is one year's amount": ([_over_years("a", "max")], []),
    "a rank by the sum of a span": (
        [{**_RANK, "input": "a", "period": {"from": 2016, "to": 2019}, "operation": "sum"}],
        [(2016, 2019)],
    ),
    "a rank of one year": ([{**_RANK, "input": "a", "period": 2018}], []),
    "each year's share of a total": (
        [
            {**_over_years("a", "sum", name="t"), "by": ["period"], "period": None},
            _share("t", by=None, match="pooled"),
        ],
        [],
    ),
}


def _steps(steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in step.items() if value is not None} for step in steps]


@pytest.mark.parametrize("case", _MIXED)
def test_a_figure_over_years_of_two_measures_names_its_years(case):
    steps, spans = _MIXED[case]

    assert _spans(_stated(_source(), "a", _steps(steps))) == spans


@pytest.mark.parametrize(
    ("origin", "measure", "figures"),
    [
        ("a", None, "The figures"),
        ("a", "headline aid", 'The figures of "headline aid"'),
        # The figures of a stored share are percentages, which rest on the two all the same.
        ("c", None, "The figures"),
    ],
    ids=["no-name", "named", "stored-share"],
)
def test_the_warning_names_what_each_measure_is_and_the_years_that_mix_them(
    origin, measure, figures
):
    share = [_over_years("a", "sum", name="t") | {"by": ["period"], "period": None}]
    share = _steps([*share, _share("t", by=None, match="pooled")])
    source = _source(stored={"c": ("a", share)})
    [warning] = _stated(source, origin, [{**_growth(2017, 2018), "input": origin}], measure=measure)

    assert warning == {
        "code": "measures_mixed",
        "severity": "warn",
        "detail": f"{figures} rest on net disbursements up to 2017 and on grant equivalents from 2018, "
        "which are different measures, so the change from 2017 to 2018 mixes the two.",
        "params": {
            "measures": [
                {"label": "net disbursements", "to": 2017},
                {"label": "grant equivalents", "from": 2018},
            ],
            "spans": [_TO_2018],
            "count": 1,
        },
    }


@pytest.mark.parametrize(
    ("first", "last", "spans"), [(2017, 2018, [(2017, 2018)]), (2010, 2015, [])]
)
def test_a_step_over_a_stored_change_says_it_again(first, last, spans):
    """The version says it of the rows it has, with no name of an input."""
    stored = {"c": ("a", [_growth(first, last)]), "d": ("c", [{**_RANK, "input": "c"}])}
    source = _source(stored=stored)

    for origin in stored:
        warnings = _stated(source, origin, [{**_RANK, "input": origin}])
        assert _spans(warnings) == spans
        assert all("inputs" not in warning for warning in warnings)


def test_a_rank_of_stored_means_names_the_years_each_was_made_of():
    """A mean has no column that says which dataset its years came from."""
    source = _source(stored={"c": ("a", [_over_years("a", "mean")])})

    [warning] = _stated(source, "c", [{**_RANK, "input": "c"}])

    assert _spans([warning]) == [(2010, 2025)]
    assert "the figure from 2010 to 2025 mixes the two" in warning["detail"]


def test_a_change_over_stored_yearly_sums_reads_the_years_of_each():
    source = _source(stored={"f": ("a", [_YEARLY])})

    assert _spans(_stated(source, "f", [_growth(2017, 2018, input="f")])) == [(2017, 2018)]


def _tied(*years: str) -> Frame:
    """The United Kingdom's headline aid, zero in `years`."""
    table = _uk_headline_aid().table.drop(["status"])
    rows = [
        {**row, "value": 0.0} if row["time_period"] in years else row for row in table.to_pylist()
    ]
    zero = type(table).from_pylist(rows, schema=table.schema)
    return build_frame_from_arrow(zero, role_keys=["financingProvider"])


@pytest.mark.parametrize("years", [("2012", "2020"), ("2012", "2013")])
def test_a_smallest_value_that_two_years_share_is_of_one_of_them(years):
    source = _source(base=_tied(*years))

    assert _stated(source, "a", [_over_years("a", "min")]) == []


def test_a_shared_smallest_value_mixes_with_another_where_its_measure_is_known():
    source = _uk_headline_aid().table
    at = {row["time_period"]: number for number, row in enumerate(source.to_pylist())}

    def counted(*years: str, in_doubt: bool = False) -> CountedRows:
        rows = pa.array([at[year] for year in years], pa.int32())
        values = pa.array([0] * len(years), pa.int32())
        return CountedRows(source=source, rows=rows, values=values, sides=values, in_doubt=in_doubt)

    later = counted("2018")
    one = Amounts(parts=(counted("2012", "2013", in_doubt=True), later))
    either = Amounts(parts=(counted("2012", "2020", in_doubt=True), later))

    assert _spans(_warned(_mixed(one))) == [(2012, 2018)]
    assert _mixed(either) == []


def test_components_that_declare_one_measure_are_not_two(monkeypatch):
    """Those of the first composite differ in their years alone, and so do two of the second's."""
    first, second = _HEADLINE.components
    alike = replace(_HEADLINE, components=(first, replace(second, basis=first.basis)))
    early = replace(first, periods=YearPeriod(first=None, last=2014))
    late = replace(first, periods=YearPeriod(first=2015, last=2017))
    three = replace(_HEADLINE, components=(early, late, second))

    def declared(composite: Any) -> None:
        held = {_HEADLINE.provenance: composite}
        monkeypatch.setattr(measure_changes, "DECLARED_COMPOSITES", held)

    declared(alike)
    assert _stated(_source(), "a", [_growth(2017, 2018)]) == []

    declared(three)
    assert _stated(_source(), "a", [_growth(2014, 2015)]) == []
    [warning] = _stated(_source(), "a", [_growth(2017, 2018)])
    assert "mixes the two" in warning["detail"]


def _warned(mixed: list[MeasuresMixed]) -> list[dict[str, object]]:
    return warnings_of(map(MeasuresInOne, mixed), sides=Sides([], {}))


def _mixed(amounts: Amounts) -> list[MeasuresMixed]:
    return measures_mixed(amounts, frame=_uk_headline_aid(), composites=[_HEADLINE])


def test_a_value_counts_the_years_of_the_sum_it_is_divided_by():
    """The second of two values, of 2017 as the first, is divided by an amount of 2018."""
    source = _uk_headline_aid().table
    at = {row["time_period"]: number for number, row in enumerate(source.to_pylist())}

    def counted(*years: str) -> CountedRows:
        rows = pa.array([at[year] for year in years], pa.int32())
        values = pa.array(range(len(years)), pa.int32())
        return CountedRows(source=source, rows=rows, values=values, sides=values)

    both = pa.array([0, 1], pa.int32())
    amounts = Amounts(
        parts=(counted("2017", "2017"),),
        divisors=(
            Divisors(
                parts=(counted("2016", "2018"),),
                sums=both,
                values=both,
                counted=(counted("2017", "2017"),),
                quotients=both,
            ),
        ),
    )

    assert _spans(_warned(_mixed(amounts))) == [(2017, 2018)]


def test_the_rows_of_another_dataset_are_not_read_for_the_years(monkeypatch):
    """A headline figure divided by an amount of a large dataset reads its own rows alone."""
    own = _uk_headline_aid().table
    place = own.column_names.index("provenance")
    other = own.set_column(place, "provenance", pa.array(["provenance/CRS"] * own.num_rows))
    both = pa.concat_tables([other.slice(0, 5), own.slice(0, 2)])
    read = []
    served_by = measure_changes._served_by

    def counting(source: pa.Table, composite: Any) -> Any:
        read.append(source.num_rows)
        return served_by(source, composite)

    monkeypatch.setattr(measure_changes, "_served_by", counting)

    def counted(source: pa.Table) -> CountedRows:
        rows = pa.array(range(source.num_rows), pa.int32())
        values = pa.array([0] * source.num_rows, pa.int32())
        return CountedRows(source=source, rows=rows, values=values, sides=values)

    zero = pa.array([0], pa.int32())
    divisor = Divisors(
        parts=(counted(other), counted(both)), sums=zero, values=zero, counted=(), quotients=zero
    )
    amounts = Amounts(parts=(counted(own),), divisors=(divisor,))

    assert _spans(_warned(_mixed(amounts))) == [(2010, 2025)]
    assert read == [own.num_rows, 2]


def test_a_dataset_of_one_measure_says_nothing():
    source = _source(provenance="provenance/OECD_DAC1")

    assert _stated(source, "a", [_growth(2017, 2018)]) == []


@pytest.mark.parametrize(
    "step",
    [
        {**_RANK, "input": "e", "period": 2018},
        {"as": "t", "op": "aggregate", "input": "e", "by": ["period"], "operation": "sum"},
    ],
    ids=["no-step-adds", "a-step-adds"],
)
@pytest.mark.parametrize("named", [True, False], ids=["base-known", "base-gone"])
@pytest.mark.parametrize("measure", ["headline aid", None], ids=["a-measure", "no-measure"])
def test_what_an_input_says_stands_where_it_cannot_be_computed_again(step, named, measure):
    [mixed] = _mixed(NOT_KNOWN)
    sides = Sides([], {"a": measure})
    [caution] = warnings_of([MeasuresInOne(replace(mixed, inputs=("a",)))], sides=sides)
    source = _source(
        stored={"e": ("a", None)}, warnings={"e": [caution]}, gone="" if named else "a"
    )

    [warning] = _stated(source, "e", [step], measure=measure)

    if named and step["op"] == "aggregate":
        # The calculation's own check comes to the same, and it is said once.
        assert warning == caution
        return
    lead = "" if measure else "In the data used here: "
    assert (warning["detail"], warning["inputs"]) == (f"{lead}{caution['detail']}", ["e"])


@pytest.mark.parametrize(
    ("window", "warned"),
    [
        ({"kind": "range", "from": 2021, "to": 2025}, False),
        ({"kind": "range", "from": 2010, "to": 2025}, True),
    ],
    ids=["one-measure", "two-measures"],
)
@pytest.mark.parametrize("origin", ["a", "e", "f"], ids=["base", "stored", "stored-over-stored"])
def test_a_window_of_one_measure_drops_a_warning_that_two_may_mix(window, warned, origin):
    """Where the rows that a value counts are not known, the window of the base says whether two
    measures can mix, through each calculation between them, and what a stored one says of it is
    passed on for a window of two alone."""
    [caution] = _warned(_mixed(NOT_KNOWN))
    source = _source(
        windows={"a": window},
        stored={"e": ("a", None), "f": ("e", [{**_YEARLY, "input": "e"}])},
        warnings={"e": [caution], "f": [caution]},
    )
    versions = {origin: _version(origin)}
    evaluation = cast(Any, SimpleNamespace(amounts=NOT_KNOWN, frame=_two_donors()))

    assert bool(source.stored_inputs.measures_mixed(evaluation, versions)) is warned

    step = {**_RANK, "input": origin, "period": 2022}
    assert bool(_stated(source, origin, [step])) is (warned and origin != "a")


def test_years_that_are_not_known_are_not_named():
    [warning] = _warned(_mixed(NOT_KNOWN))

    assert "may mix the two" in str(warning["detail"])
    assert "spans" not in cast(Any, warning["params"])


@pytest.mark.parametrize("facet", ["{}", {"state": "value", "ref": "{}"}])
def test_either_identity_version_names_its_composite(facet):
    def read(ref: str) -> object:
        bound = ref if isinstance(facet, str) else {**facet, "ref": ref}
        found = spliced_read({"facets": {"provenance": bound}})
        return None if found is None else found.composite

    stacked = next(composite for composite in COMPOSITES if composite.kind != "spliced")
    assert read(_HEADLINE.provenance) is _HEADLINE
    assert read(stacked.provenance) is None


_LAST_NET = next(r.periods.last for r in _HEADLINE.components if r.periods and r.periods.last)


@pytest.mark.parametrize(
    ("window", "mixes"),
    [
        pytest.param(("range", _LAST_NET + 1, _LAST_NET + 5), False, id="after"),
        pytest.param(("range", _LAST_NET + 1, None), False, id="after-open-end"),
        pytest.param(("range", _LAST_NET - 5, _LAST_NET), False, id="before"),
        pytest.param(("range", None, _LAST_NET), False, id="before-open-start"),
        pytest.param(("range", _LAST_NET, _LAST_NET + 1), True, id="across"),
        pytest.param(("range", _LAST_NET, None), True, id="open-end-across"),
        pytest.param(("range", None, _LAST_NET + 1), True, id="open-start-across"),
        pytest.param(("all", None, None), True, id="all"),
        pytest.param(("latest", None, None), True, id="latest"),
        pytest.param(None, True, id="missing"),
    ],
)
@pytest.mark.parametrize(
    ("member", "names"),
    [("requested_window", ("start_year", "end_year")), ("window", ("from", "to"))],
    ids=["version-1", "version-2"],
)
def test_a_window_that_reaches_one_measure_mixes_none(member, names, window, mixes):
    definition: dict[str, Any] = {"facets": {"provenance": _HEADLINE.provenance}}
    if window is not None:
        kind, *years = window
        bounds = {name: year for name, year in zip(names, years, strict=True) if year is not None}
        definition[member] = {"kind": kind, **bounds}

    read = spliced_read(definition)

    assert read is not None and read.mixes is mixes


@pytest.mark.parametrize(
    ("second", "years", "spans"),
    [((2018, 2025), (2017, 2018), [(2017, 2018)]), ((2005, 2016), (2010, 2015), [])],
    ids=["another-measure", "the-same"],
)
@pytest.mark.parametrize("names", ["ab", "ef", "c"], ids=["bases", "calculations", "one-of-both"])
@pytest.mark.parametrize("gone", ["", "a", "ab"], ids=["none-gone", "one-gone", "both-gone"])
def test_two_datasets_of_one_measure_each_mix_the_two(second, years, spans, names, gone):
    """A calculation can take a year of net flows from one input and one of grant equivalents
    from another, each of which holds one measure alone. A base whose definition is gone can
    hold either measure of what another reads. Where every definition is gone, no base says
    which dataset to check."""
    windows = {"a": (2010, 2017), "b": second}
    source = _source(
        windows={name: {"kind": "range", "from": a, "to": b} for name, (a, b) in windows.items()},
        stored={
            "e": ("a", [_YEARLY]),
            "f": ("b", [{**_YEARLY, "input": "b"}]),
            "c": ("ab", [_YEARLY]),
        },
        gone=gone,
    )
    versions = {name: _version(name) for name in names}
    across = source.computed("a", [_growth(*years)], states_result=True)
    unknown = cast(Any, SimpleNamespace(amounts=NOT_KNOWN, frame=across.frame))

    known = [] if gone == "ab" else spans
    assert _spans(_warned(source.stored_inputs.measures_mixed(across, versions))) == known
    assert bool(source.stored_inputs.measures_mixed(unknown, versions)) is (
        gone == "a" or bool(known)
    )


@pytest.mark.parametrize("gone", ["", "a"], ids=["none-gone", "one-gone"])
def test_the_rows_say_that_a_yearly_difference_mixes_nothing(gone):
    """No step adds, so the stored input is computed again for its measures alone, which its base
    leaves open only where it has no definition."""
    window = {"kind": "range", "from": 2018, "to": 2025}
    source = _source(
        windows={"a": window, "b": window},
        stored={"e": ("a", [_only("k", "a", "GBR")])},
        gone=gone,
    )
    step = {"as": "d", "op": "compare", "input": "e", "of": "b", "by": ["provider"]}

    assert _stated(source, "eb", [{**step, "operation": "difference"}]) == []
    assert (_version("e").version_id in source.run.not_read_again) is (not gone)


@pytest.mark.parametrize("gone", ["", "a"], ids=["none-gone", "one-gone"])
def test_what_an_input_says_is_checked_where_one_of_its_bases_is_gone(gone):
    """The other base names the dataset, and the rows of the input say which of its years mix."""
    [caution] = _warned(_mixed(NOT_KNOWN))
    halves = {"a": (2010, 2017), "b": (2018, 2025)}
    source = _source(
        windows={name: {"kind": "range", "from": a, "to": b} for name, (a, b) in halves.items()},
        stored={"c": ("ab", [_YEARLY])},
        warnings={"c": [caution]},
        gone=gone,
    )

    assert _stated(source, "c", [{**_RANK, "input": "c", "period": 2018}]) == []
    assert _spans(_stated(source, "c", [_growth(2017, 2018, input="c")])) == [(2017, 2018)]
