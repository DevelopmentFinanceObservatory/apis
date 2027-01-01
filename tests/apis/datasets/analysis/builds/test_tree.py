"""The derived build's analysis request (`tree.calculation_plan`) computed by the engine over
frames stated by hand."""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.definition.lines import Lines, output_lines
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import NOT_KNOWN
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.vocabulary.place_type import UNTYPED
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds import step_columns, stored_versions, summed_roots
from dfo_apis.datasets.analysis.builds.base_definitions import base_lines
from dfo_apis.datasets.analysis.builds.findings import keys_left_out, parties_left_out
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.plan import Read, compute_plan
from dfo_apis.datasets.analysis.builds.resolved_periods import lines_left_out
from dfo_apis.datasets.analysis.builds.step_kinds import StepsAsked
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.summed_frames import TOTAL, grouped_frame, summed_amounts
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    calculation_plan,
    compared_inputs,
    one_variable_inputs,
    reads_two_roots,
    value_filtered_inputs,
)
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
)
from dfo_apis.datasets.execution.step_refusals import step_refusal_detail
from dfo_apis.datasets.execution.v2_jobs import not_buildable_problem, step_refused_problem
from dfo_apis.datasets.frames.groupby import contributing_dcids
from dfo_apis.datasets.render.reshape import frame_rows
from dfo_apis.datasets.runtime.config import (
    ARROW_FOLD_BYTES_PER_GROUP,
    ARROW_FOLD_BYTES_PER_ROW,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.stores.dataset_records.build_record import BuildRecord
from dfo_apis.stores.specs.runtime import opens_new_definitions
from dfo_apis.v2.codes import stored_problem
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.output import formats, groupby_codes
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import (
    OwnInputs,
    as_built,
    inputs_of,
    kept_from,
    no_store,
)
from tests.apis.datasets.frames.test_groupby import _profile
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit")
_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_B = InputVersion(dataset_id="spec_" + "b" * 32, version_id="cv_" + "b" * 32)
_C = InputVersion(dataset_id="spec_" + "c" * 32, version_id="cv_" + "c" * 32)
_FRANCE = "country/FRA"
_DAC = "DACOfficialDonors"
_RECIPIENTS = Lines(
    keys=frozenset({"crsPurpose", "recipient"}), slots=frozenset({"crsPurpose"}), base=True
)
_BY_RECIPIENT = Lines(keys=frozenset({"recipient"}), base=True)

# The manifest of a base whose amounts are in current prices.
_NOMINAL = {"definition": {"identity": {"shape": {"measurement_qualifier": "Nominal"}}}}


def _frame(rows: Sequence[tuple[str, str, float]], *, variable: str = "dcid:SV") -> Frame:
    return frame_of_rows(
        _COLUMNS, [(variable, recipient, year, value, "USD") for recipient, year, value in rows]
    )


@dataclass
class _Frames:
    """`RootSource` over frames by version id."""

    frames: Mapping[str, Frame]
    reads: list[str] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        return None

    def resolve(self, root: object, **_: object) -> ResolvedRoot:
        assert isinstance(root, DatasetRoot)
        return self.resolve_read(Read(root.spec_id, root.content_version))

    def resolve_read(self, read: Read) -> ResolvedRoot:
        pair = FrameRef(spec_id=read.dataset_id, content_version=read.version_id)
        record = {
            "schema_version": 1,
            "frame": pair.model_dump(),
            "dataset": pair.model_dump(),
            "options": {},
        }
        return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}, source=None)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        self.reads.append(root.dataset.content_version)
        return self.frames[root.dataset.content_version]

    def recipe(self, **_: object) -> None:
        return None

    def is_ratio(self, _unit: UnitCell) -> bool:
        return False

    def rules(self) -> None:
        return None


def _computed(
    steps: list[dict],
    frames: Mapping[str, Frame],
    *,
    lines: Mapping[str, Lines] | None = None,
    growth_from: Mapping[str, str] | None = None,
) -> list[dict]:
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": steps,
    }
    request = calculation_plan(
        definition,
        versions={"a": _A, "b": _B},
        lines=lines or {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT},
        growth_from=growth_from,
    )
    computed = compute_plan(request, source=_Frames(frames))
    return computed.evaluation.frame.table.to_pylist()


def _cells(rows: list[dict], *columns: str) -> list[tuple]:
    return sorted(tuple(row.get(column) for column in columns) for row in rows)


_KEN_UGA = {
    _A.version_id: _frame(
        [("country/KEN", "2020", 10.0), ("country/UGA", "2020", 30.0), ("country/KEN", "2019", 4.0)]
    ),
    _B.version_id: _frame([("country/KEN", "2020", 3.0), ("country/UGA", "2020", 5.0)]),
}


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("difference", [("country/KEN", 7.0), ("country/UGA", 25.0)]),
        ("sum", [("country/KEN", 13.0), ("country/UGA", 35.0)]),
    ],
)
def test_compare_gives_input_less_of_per_shared_key(operation, expected):
    step = {"as": "c", "op": "compare", "input": "a", "of": "b", "operation": operation}

    rows = _computed([step], _KEN_UGA)

    assert _cells(rows, "recipient", "value") == expected


def _rank(period: object, limit: int) -> dict:
    return {
        "as": "r",
        "op": "rank",
        "input": "a",
        "by": "value",
        "order": "desc",
        "limit": limit,
        "period": period,
    }


def test_rank_at_one_period_reads_that_period_alone():
    rows = _computed([_rank("latest", 1)], _KEN_UGA)

    assert _cells(rows, "recipient", "time_period", "value") == [("country/UGA", "2020", 30.0)]


def test_rank_over_the_last_periods_sums_each_member():
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2019", 25.0),
                ("country/KEN", "2020", 10.0),
                ("country/UGA", "2019", 1.0),
                ("country/UGA", "2020", 30.0),
            ]
        ),
        _B.version_id: _frame([]),
    }

    rows = _computed([_rank({"last": 2}, 1)], frames)

    assert _cells(rows, "recipient", "value") == [("country/KEN", 35.0)]


def test_rank_keeps_every_member_tied_at_the_limit():
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2020", 30.0),
                ("country/UGA", "2020", 30.0),
                ("country/TZA", "2020", 10.0),
            ]
        ),
        _B.version_id: _frame([]),
    }

    rows = _computed([_rank("latest", 1)], frames)

    assert _cells(rows, "recipient") == [("country/KEN",), ("country/UGA",)]


def test_growth_with_no_from_starts_at_the_period_the_build_chose():
    step = {
        "as": "g",
        "op": "growth",
        "input": "a",
        "operation": "difference",
        "period": {"to": "latest"},
    }

    rows = _computed([step], _KEN_UGA, growth_from={"g": "2019"})

    assert _cells(rows, "recipient", "value") == [("country/KEN", 6.0)]


@pytest.mark.parametrize(
    "period",
    [{"from": 2015, "to": 2022}, {"from": {"latest": -7}, "to": "latest"}],
    ids=["years", "relative"],
)
def test_rank_of_a_growth_ranks_each_members_whole_span(period):
    frames = {
        _A.version_id: _frame(
            [
                ("country/KEN", "2015", 4.0),
                ("country/KEN", "2022", 10.0),
                ("country/UGA", "2015", 40.0),
                ("country/UGA", "2022", 30.0),
                ("country/TZA", "2015", 1.0),
                ("country/TZA", "2022", 20.0),
            ]
        ),
        _B.version_id: _frame([]),
    }
    grown = {"as": "g", "op": "growth", "input": "a", "operation": "difference", "period": period}
    ranked = {**_rank("latest", 2), "input": "g"}

    rows = _computed([grown, ranked], frames)

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2015/2022", 6.0),
        ("country/TZA", "2015/2022", 19.0),
    ]


@pytest.mark.parametrize(
    "period",
    [{"from": 2019, "to": 2022}, {"from": {"latest": -3}, "to": "latest"}],
    ids=["years", "relative"],
)
def test_a_relative_period_anchors_over_the_annual_inputs_beside_a_span(period):
    # `a` is a span, each line one row over the whole span; `b` is annual, and its growth's
    # relative period counts from `b`'s latest period alone.
    frames = {
        _A.version_id: _frame(
            [("country/KEN", "2019/2022", 6.0), ("country/UGA", "2019/2022", -10.0)]
        ),
        _B.version_id: _frame(
            [
                (recipient, str(year), float(year - 2000 + shift))
                for shift, recipient in enumerate(["country/KEN", "country/UGA"])
                for year in range(2017, 2023)
            ]
        ),
    }
    grown = {"as": "g", "op": "growth", "input": "b", "operation": "difference", "period": period}
    compared = {"as": "c", "op": "compare", "input": "g", "of": "a", "operation": "difference"}
    span = Lines(keys=frozenset({"recipient"}), kind="span")

    rows = _computed([grown, compared], frames, lines={"a": span, "b": _BY_RECIPIENT})

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2019/2022", -3.0),
        ("country/UGA", "2019/2022", 13.0),
    ]


def _ending(*last: int, variable: str) -> Frame:
    """Four recipients, each with a figure a year from 2018 to its year of `last`."""
    return _frame(
        [
            (f"country/{name}", str(year), 1.0 + place)
            for place, (name, end) in enumerate(
                zip(["GHA", "KEN", "TZA", "UGA"], last, strict=True)
            )
            for year in range(2018, end + 1)
        ],
        variable=variable,
    )


_KEYED = {"by": "recipient", "match": "keyed"}


_PAIRED = {
    "compare": {"op": "compare", "operation": "difference"},
    "sum_of": {"op": "compare", "operation": "sum"},
    "share": {"op": "share", "operation": "share", **_KEYED},
    "quotient": {"op": "share", "operation": "quotient", **_KEYED},
    "join": {"op": "join", "by": "recipient"},
}


# A rank takes one variable, and a join has two.
@pytest.mark.parametrize(
    ("verb", "above"),
    [
        (verb, above)
        for verb in _PAIRED
        for above in (False, True)
        if (verb, above) != ("join", True)
    ],
)
@pytest.mark.parametrize(
    ("last", "of_last", "year", "late"),
    [
        ((2024, 2024, 2023, 2023), (2023, 2023, 2024, 2024), "2023", []),
        ((2024,) * 4, (2024,) * 4, "2024", []),
        ((2024,) * 4, (2024, 2024, 2024, 2023), "2024", ["country/UGA"]),
    ],
    ids=["each-half-on-one-side", "complete", "one-late"],
)
def test_the_latest_year_of_a_pair_is_one_that_half_the_places_have_on_both_sides(
    last, of_last, year, late, verb, above
):
    """Whether the sides are ranked in the latest year or the result of the pair is."""
    paired = _PAIRED[verb]
    ranks = [{**_rank("latest", 4), "as": name, "input": name[0]} for name in ("a1", "b1")]
    steps = [*ranks, {"as": "p", "input": "a1", "of": "b1", **paired}]
    if above:
        steps = [{"as": "p", "input": "a", "of": "b", **paired}, {**ranks[0], "input": "p"}]
    frames = {
        _A.version_id: _ending(*last, variable="dcid:SV"),
        _B.version_id: _ending(*of_last, variable="dcid:Other"),
    }
    definition = {"inputs": {"a": _A.dataset_id, "b": _B.dataset_id}, "steps": steps}
    versions = {"a": _A, "b": _B}
    request = calculation_plan(
        definition, versions=versions, lines=dict.fromkeys(versions, _BY_RECIPIENT)
    )

    evaluation = compute_plan(request, source=_Frames(frames)).evaluation

    found = evaluation.resolved_periods
    assert found is not None
    assert (found.period, found.rule) == (year, "half1")
    assert lines_left_out(evaluation, versions) == [{"label": place} for place in late]
    dropped = keys_left_out(evaluation, definition=definition)
    assert {ref for each in dropped for ref in each.refs} >= {*late}


# A join of one latest year pairs the members whatever their years are.
@pytest.mark.parametrize(
    ("verb", "ranked"),
    [(verb, ("a", "b")) for verb in _PAIRED] + [(verb, "a") for verb in _PAIRED if verb != "join"],
)
def test_a_pair_with_no_common_year_is_refused_with_the_latest_year_of_each_side(verb, ranked):
    ranks = [{**_rank("latest", 4), "as": f"{name}1", "input": name} for name in ranked]
    sides = {"input": "a1", "of": "b1" if "b" in ranked else "b"}
    definition = {
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [*ranks, {"as": "p", **sides, **_PAIRED[verb]}],
    }
    lines = {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    early = [("country/KEN", "2015", 1.0), ("country/UGA", "2015", 1.0)]
    frames = {
        _A.version_id: _ending(2024, 2024, 2024, 2024, variable="dcid:SV"),
        _B.version_id: _frame(early, variable="dcid:Other"),
    }
    request = calculation_plan(definition, versions={"a": _A, "b": _B}, lines=lines)

    with pytest.raises(AnalysisRefused) as refused:
        compute_plan(request, source=_Frames(frames))

    detail = step_refusal_detail(refused.value, definition, lines=lines)
    if len(ranked) == 1:
        # Each side by its name, in the order the engine reads them.
        assert set(re.findall(r"of (a1|b)(?: is)? (\d{4})", detail)) == {
            ("a1", "2024"),
            ("b", "2015"),
        }
    else:
        assert set(re.findall(r"\d{4}", detail)) == {"2024", "2015"}
    assert ("latest year on both sides" in detail) == (len(ranked) == 1)


def _over_ranked(side: str, period: object) -> dict:
    return {**_rank(period, 4), "as": f"{side}1", "input": side}


# The steps under each side, the years of Kenya and of Uganda in each input, and the edit.
@pytest.mark.parametrize("verb", ["compare", "sum_of", "share", "quotient"])
@pytest.mark.parametrize(
    ("periods", "years", "says", "advises"),
    [
        (("latest", "latest"), ((2024, 2022), (2022, 2024)), "same year", "other members"),
        ((None, None), ((2024, 2022), (2022, 2024)), "same year", "other members"),
        ((2020, 2022), (None, None), "no year in common", "same period on both sides"),
        (("latest", {"latest": -1}), (None, None), "no year in common", "same period on both"),
        ((None, None), ((2024, 2024), (2022, 2022)), "no year in common", "windows that overlap"),
    ],
    ids=["latest-crossed", "crossed", "fixed-years", "offsets", "windows"],
)
def test_a_pair_that_matches_in_no_year_names_the_cause_and_an_edit_that_helps(
    periods, years, says, advises, verb
):
    def frame(held, variable: str) -> Frame:
        if held is None:
            return _ending(2024, 2024, 2024, 2024, variable=variable)
        pairs = zip(("country/KEN", "country/UGA"), held, strict=True)
        return _frame([(place, str(year), 1.0) for place, year in pairs], variable=variable)

    ranks = [
        _over_ranked(name, period)
        for name, period in zip("ab", periods, strict=True)
        if period is not None
    ]
    on = {"input": "a1", "of": "b1"} if ranks else {"input": "a", "of": "b"}
    definition = {
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [*ranks, {"as": "p", **on, **_PAIRED[verb]}],
    }
    lines = {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    request = calculation_plan(definition, versions={"a": _A, "b": _B}, lines=lines)
    frames = {_A.version_id: frame(years[0], "dcid:SV"), _B.version_id: frame(years[1], "dcid:O")}

    with pytest.raises(AnalysisRefused) as refused:
        compute_plan(request, source=_Frames(frames))

    detail = step_refusal_detail(refused.value, definition, lines=lines)
    assert says in detail
    assert advises in detail
    # No year has the same members on both sides, so none can be stated.
    assert "state one year" not in detail


def _over_years(operation: str) -> dict:
    return {
        "op": "aggregate",
        "by": ["recipient"],
        "operation": operation,
        "period": "all",
        "allow_sparse": True,
    }


_SUM, _MAX = _over_years("sum"), _over_years("max")
_GROWTH = {"op": "growth", "operation": "difference"}
_FIRST_YEARS, _LAST_YEARS = {"from": 2010, "to": 2011}, {"from": 2012, "to": 2013}


@pytest.mark.parametrize("swapped", [False, True], ids=["", "swapped"])
@pytest.mark.parametrize("verb", ["compare", "sum_of", "share", "quotient"])
@pytest.mark.parametrize(
    ("steps", "held", "says"),
    [
        ((None, None), (("2010",), ("2012",)), ["year in common", "windows that overlap"]),
        ((None, None), (("2010-01",), ("2010-03",)), ["month in common", "windows that overlap"]),
        ((None, None), (("2010",), ("2010-03",)), ["different lengths", "years", "months"]),
        (
            (_SUM, _SUM),
            (("2010", "2020"), ("2012", "2020")),
            ["cover different years", "2010 to 2020", "2012 to 2020", "same filters on period"],
        ),
        (
            (_SUM, _SUM),
            (("2010-01", "2010-05"), ("2010-03", "2010-05")),
            ["cover different months", "2010-01 to 2010-05", "same filters on period"],
        ),
        # A total whose data has one year covers that year.
        (
            (_SUM, _SUM),
            (("2010", "2020"), ("2020",)),
            ["cover different years", "2010 to 2020", "covers|and \\w+ 2020", "same filters"],
        ),
        (
            (_SUM, None),
            (("2010", "2020"), ("2019", "2020")),
            ["a1 covers 2010 to 2020", "each year"],
        ),
        ((_SUM, _SUM), (("2010", "2020"), ("2010-01", "2020-05")), ["different lengths"]),
        (
            ({**_GROWTH, "period": _FIRST_YEARS}, {**_GROWTH, "period": _LAST_YEARS}),
            (("2010", "2011"), ("2012", "2013")),
            ["cover different years", "2010 to 2011", "State the same period on both sides"],
        ),
        (
            ({**_GROWTH, "period": _FIRST_YEARS}, None),
            (("2010", "2011"), ("2010", "2011")),
            ["a1 covers 2010 to 2011", "each year"],
        ),
        ((_MAX, _MAX), (("2010",), ("2012",)), ["a1 and b1|b1 and a1", "highest or lowest"]),
        ((_MAX, None), (("2010",), ("2012",)), ["a1 keeps", "highest or lowest"]),
        ((_MAX, _SUM), (("2010",), ("2010", "2012")), ["a1 keeps", "highest or lowest"]),
    ],
    ids=[
        "years",
        "months",
        "year-month",
        "spans",
        "month-spans",
        "span-of-one-year",
        "span-years",
        "span-month-span",
        "growths",
        "growth-years",
        "peaks",
        "peak-years",
        "peak-span",
    ],
)
def test_a_pair_that_matches_in_no_period_is_worded_by_the_kinds_of_period(
    steps, held, says, verb, swapped
):
    each = {
        name: ({"as": f"{name}1", "input": name, **step} if step else None)
        for name, step in zip("ab", steps, strict=True)
    }
    sides = [f"{name}1" if step else name for name, step in each.items()]
    if swapped:
        sides.reverse()
    pair = {"as": "p", "input": sides[0], "of": sides[1], **_PAIRED[verb]}
    definition = {
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [*filter(None, each.values()), pair],
    }
    lines = {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    request = calculation_plan(definition, versions={"a": _A, "b": _B}, lines=lines)
    frames = {
        version.version_id: _frame(
            [("country/KEN", period, 1.0 + at) for at, period in enumerate(periods)],
            variable=variable,
        )
        for version, periods, variable in zip((_A, _B), held, ("dcid:SV", "dcid:O"), strict=True)
    }

    with pytest.raises(AnalysisRefused) as refused:
        compute_plan(request, source=_Frames(frames))

    detail = step_refusal_detail(refused.value, definition, lines=lines)
    for words in says:
        assert re.search(words, detail), detail
    assert ("in common" in detail) == (steps == (None, None) and "different lengths" not in says)


@pytest.mark.parametrize(
    ("periods", "says"),
    [
        ((["2010/2020"], ["2012/2020"]), "Read calculations that cover the same years"),
        ((["2020"], ["2012/2020"]), "a covers 2020, and b 2012 to 2020"),
        ((["2015", "2019"], ["2018"]), "a keeps the year of each member's highest"),
        (([], ["2018"]), "One side of the step p has no rows"),
    ],
    ids=["spans", "one-year", "peaks", "empty"],
)
def test_a_pair_of_stored_values_over_years_is_worded_by_what_they_cover(periods, says):
    pair = {"as": "p", "input": "a", "of": "b", **_PAIRED["sum_of"]}
    definition = {"inputs": {"a": _A.dataset_id, "b": _B.dataset_id}, "steps": [pair]}
    spans = replace(_BY_RECIPIENT, base=False, spans=True)
    refusal = Refusal.comparison_periods_disjoint(left_periods=periods[0], right_periods=periods[1])
    refused = AnalysisRefused(refusal, verb="sum_of", path=())

    detail = step_refusal_detail(refused, definition, lines={"a": spans, "b": spans})

    assert says in detail


def _kept(name: str, *places: str) -> dict:
    where = {"column": "recipient", "in": [f"country/{place}" for place in places]}
    return {"as": name, "op": "filter", "input": "a", "where": where}


@pytest.mark.parametrize(
    ("steps", "versions", "late"),
    [
        ([], {"a": _B, "b": _A}, {"b"}),
        ([_kept("f", "GHA", "KEN"), _kept("g", "TZA", "UGA")], {"a": _A}, {"a"}),
        ([], {"a": _A, "b": replace(_A, version_id=_B.version_id)}, {None}),
    ],
    ids=["datasets-in-another-order", "one-input-in-two-parts", "one-dataset-as-two-inputs"],
)
def test_a_line_that_the_latest_year_leaves_out_names_the_input_it_was_read_from(
    steps, versions, late
):
    """The sides of a pooled share are counted apart, each over its own lines."""
    sides = [step["as"] for step in steps] or [*versions]
    ranks = [{**_rank("latest", 4), "as": f"r{side}", "input": side} for side in sides]
    share = {"as": "p", "op": "share", "input": f"r{sides[0]}", "of": f"r{sides[1]}"}
    share |= {"operation": "share", "by": "recipient", "match": "pooled"}
    definition = {
        "inputs": {name: version.dataset_id for name, version in versions.items()},
        "steps": [*steps, *ranks, share],
    }
    frames = {
        _A.version_id: _ending(2024, 2024, 2024, 2023, variable="dcid:SV"),
        _B.version_id: _ending(2024, 2024, 2024, 2024, variable="dcid:SV"),
    }
    request = calculation_plan(
        definition, versions=versions, lines=dict.fromkeys(versions, _BY_RECIPIENT)
    )

    evaluation = compute_plan(request, source=_Frames(frames)).evaluation

    lines = lines_left_out(evaluation, versions)
    assert {line.get("input") for line in lines} == late
    assert all(line["label"].startswith("country/UGA") for line in lines)


def test_an_annual_input_beside_a_rolling_step_builds():
    # A latest-period rank of `b`, compared with `a`, which no rolling step reads. The engine
    # counts a population over `b` alone, so the anchor is `b`'s latest period.
    annual = _frame(
        [
            (recipient, str(year), float(year - 2000 + shift))
            for shift, recipient in enumerate(["country/KEN", "country/UGA"])
            for year in range(2017, 2023)
        ]
    )
    ranked = {"as": "r", "op": "rank", "input": "b", "by": "value", "limit": 5}
    ranked |= {"order": "desc", "period": "latest"}
    compared = {"as": "c", "op": "compare", "input": "r", "of": "a", "operation": "difference"}

    rows = _computed([ranked, compared], {_A.version_id: annual, _B.version_id: annual})

    assert _cells(rows, "recipient", "time_period", "value") == [
        ("country/KEN", "2022", 0.0),
        ("country/UGA", "2022", 0.0),
    ]


@pytest.mark.parametrize(
    ("match", "expected"),
    [
        ("keyed", [("country/KEN", 10 / 3), ("country/UGA", 30 / 5)]),
        ("pooled", [("country/KEN", 10 / 8), ("country/UGA", 30 / 8)]),
    ],
)
def test_share_by_a_column_divides_by_its_match(match, expected):
    frames = {
        _A.version_id: _frame([("country/KEN", "2020", 10.0), ("country/UGA", "2020", 30.0)]),
        _B.version_id: _KEN_UGA[_B.version_id],
    }
    step = {
        "as": "s",
        "op": "share",
        "input": "a",
        "of": "b",
        "operation": "quotient",
        "by": "recipient",
        "match": match,
    }

    rows = _computed([step], frames)

    assert [
        (cell, pytest.approx(value)) for cell, value in _cells(rows, "recipient", "value")
    ] == expected


def test_aggregate_sums_over_the_columns_its_by_leaves_out():
    step = {"as": "t", "op": "aggregate", "input": "a", "by": [], "operation": "sum"}

    rows = _computed([step], _KEN_UGA)

    assert _cells(rows, "time_period", "value") == [("2019", 4.0), ("2020", 40.0)]


_BELOW = "spec_" + "0" * 32
"""The dataset that a stored calculation of `_Stored` was made from."""


class _Stored(StoredVersions):
    """`StoredVersions` over frames by version id, with no store."""

    def __init__(
        self,
        frames: Mapping[str, Frame],
        index,
        rows: Mapping[str, int] | None = None,
        manifest: Mapping[str, object] | None = None,
        inputs: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            stored_inputs=inputs_of(self),
            reads={},
            enrichment=None,  # ty: ignore[invalid-argument-type]
            groupby_index=index,
        )
        self.frames = frames
        self.recorded = rows or {}
        self.manifest = manifest
        self.inputs = inputs or {}

    def version(self, version_id: str):
        # A stored version's facts record its rows, which price its read: the frame's, or
        # those `rows` states. Its manifest, `None` as a derived version's, may bound the
        # groups a sum of it keeps. A base has one, and the base of a calculation no rows here.
        if version_id in self.inputs.values():
            below = version_stand_in(
                dataset_id=_BELOW,
                version_id=version_id,
                facts=facts_of(),
                inputs={},
                manifest=_NOMINAL,
            )
            return as_built(below, code_index=self.groupby_index)
        if version_id not in self.frames:
            raise InputUnreadable(f"version {version_id} has no row")
        rows = self.recorded.get(version_id, self.frames[version_id].num_rows)
        row = version_stand_in(
            dataset_id=(_B if version_id == _B.version_id else _A).dataset_id,
            version_id=version_id,
            facts=facts_of(coverage={"rows": rows}),
            inputs=self.inputs,
            manifest=self.manifest if self.inputs else {**_NOMINAL, **(self.manifest or {})},
        )
        known = kept_from(*map(self.version, self.inputs.values())) if self.inputs else None
        return as_built(row, code_index=self.groupby_index, known=known)

    def stored_frame(self, version) -> Frame:
        return self.frames[version.version_id]

    def _definition(self, dataset_id: str):
        if dataset_id not in self.stored_inputs.definitions:
            raise InputUnreadable(f"dataset {dataset_id} has no stored definition")
        return self.stored_inputs.definitions[dataset_id]

    def calculation(self, version):
        raise InputUnreadable("no store")


class _Counted(_Stored):
    """`_Stored` whose versions each record the rows of their own statistical variables."""

    def version(self, version_id: str):
        version = super().version(version_id)
        version.manifest = {"trace": _counts([self.frames[version_id]])}
        version.record = BuildRecord(version.manifest)
        return as_built(version, code_index=self.groupby_index)


_SECTOR = frozenset({"crsPurpose"})


@pytest.mark.parametrize(
    "base",
    [
        pytest.param(Lines(keys=_SECTOR, slots=_SECTOR, base=True), id="a-set-of-codes"),
        pytest.param(Lines(keys=frozenset(), codes=_SECTOR, base=True), id="a-column-left-out"),
    ],
)
@pytest.mark.parametrize("level", [0, 1, None], ids=["level-0", "level-1", "slot"])
def test_an_aggregate_by_level_gives_the_rows_of_v1s_groupby_with_that_level(level, base):
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    index = fixture._index(extra=(), bare=False, absent_zero=False)
    # One provider and one recipient, which the derived aggregate sums away and v1 keeps.
    rows = [
        row
        for row in fixture._base().rows.values()
        if (row["financingProvider"], row["financingRecipient"]) == ("country/FRA", "country/KEN")
    ]
    frame = Frame.build(role_keys=fixture._ROLES, rows=rows)
    groupby = {"by": ["crsPurpose", "time_period"], "op": "sum"}
    if level is not None:
        groupby["levels"] = {"crsPurpose": level}
    v1 = grouped_frame(frame, groupby=groupby, code_index=index, subject_id=_A.dataset_id)
    step = {
        "as": "t",
        "op": "aggregate",
        "input": "a",
        "by": ["crsPurpose"] if level is None else [{"role": "crsPurpose", "level": level}],
        "operation": "sum",
    }
    definition = {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": [step]}

    request = calculation_plan(definition, versions={"a": _A}, lines={"a": base})
    derived = compute_plan(request, source=_Stored({_A.version_id: frame}, index))

    wanted = ("stat_var_crsPurpose", "time_period", "value")
    v1_rows = _cells(v1.table.to_pylist(), *wanted)
    assert len(v1_rows) > 1
    assert _cells(derived.evaluation.frame.table.to_pylist(), *wanted) == v1_rows


_RECORDED = (
    Path(__file__).resolve().parents[5]
    / "contract/client/scenarios/answer-several-readings-folded.parquet"
)
_LEFT_OUT = Lines(
    keys=frozenset(), columns=frozenset({"provider", "recipient"}), codes=_SECTOR, base=True
)


def _recorded() -> Frame:
    """Germany's aid to Kenya for health and education as version 1 served it: 593 rows of 123
    statistical variables."""
    roles = ["financingProvider", "financingRecipient"]
    kept = ["stat_var", *roles, "time_period", "value", "unit", "measurementMethod", "provenance"]
    table = pq.read_table(_RECORDED, columns=kept).replace_schema_metadata(None)
    period = table.column("time_period").cast(pa.string())
    table = table.set_column(kept.index("time_period"), "time_period", period)
    return build_frame_from_arrow(table, role_keys=roles)


def _over_base(
    frame: Frame, index, *steps: dict, lines: Lines = _LEFT_OUT, counted: bool = True
) -> list[dict]:
    """The rows the last of `steps` gives over `frame`, a dataset of `lines`, whose
    version records the rows of each statistical variable where `counted`."""
    return _over_bases({"a": frame}, index, steps, lines={"a": lines}, counted=counted)


def _counts(frames: Iterable[Frame]) -> dict:
    """What the trace of a version records of the statistical variables of `frames`."""
    rows = Counter(ref for frame in frames for ref in frame.table.column("stat_var").to_pylist())
    return {
        "resolved_stat_vars": [
            {"ref": ref, "observation_count": count} for ref, count in rows.items()
        ]
    }


def _over_bases(
    frames: Mapping[str, Frame],
    index,
    steps: Sequence[dict],
    *,
    lines: Mapping[str, Lines],
    counted: bool = True,
    inputs_of: Mapping[str, str] | None = None,
) -> list[dict]:
    """`_over_base` over a dataset for each of `frames`, two at most, by input name. `inputs_of`
    are the versions they were computed from, where they are stored calculations."""
    canonical = {"operation": "sum", "allow_sparse": True}
    stated = [{**canonical, **step} if step["op"] == "aggregate" else step for step in steps]
    versions = dict(zip(frames, (_A, _B), strict=False))
    inputs = {name: version.dataset_id for name, version in versions.items()}
    definition = {"identity_version": 2, "inputs": inputs, "steps": stated}
    request = calculation_plan(definition, versions=versions, lines=lines)
    stored = {versions[name].version_id: frame for name, frame in frames.items()}
    # A stored calculation records no variables.
    source = (
        _Counted(stored, index)
        if counted and inputs_of is None
        else _Stored(stored, index, inputs=inputs_of)
    )
    source.asked = StepsAsked(
        ops=frozenset(step["op"] for step in steps),
        one_variable=one_variable_inputs(definition),
        compared=compared_inputs(definition),
        value_filtered=value_filtered_inputs(definition),
    )
    with source.explains():
        return compute_plan(request, source=source).evaluation.frame.table.to_pylist()


def _built(row: Mapping) -> dict:
    """`row` of a frame as `Frame.build` takes it."""
    return {**{k: v for k, v in row.items() if k != "status"}, "unit": row["unit"]["ref"]}


def _by(*by: object, name: str = "t", **stated: object) -> dict:
    return {"as": name, "op": "aggregate", "input": "a", "by": list(by), **stated}


def _yearly(rows: Sequence[Mapping]) -> dict[str, float]:
    years: dict[str, float] = {}
    for row in rows:
        years[row["time_period"]] = years.get(row["time_period"], 0.0) + row["value"]
    return years


@pytest.mark.parametrize(
    ("sector", "lines"),
    [("crsPurpose", 34), ({"role": "crsPurpose", "level": 1}, 3)],
    ids=["each-code", "level-1"],
)
def test_the_lines_of_a_column_left_out_add_up_to_the_total(sector, lines):
    """The dataset names no code, so every one in its rows is one nobody listed, and is a line."""
    frame, index = _recorded(), load_index(INDEX_FIXTURE)
    stored = _yearly(frame.table.to_pylist())

    parts = _over_base(frame, index, _by(sector))
    total = _over_base(frame, index, _by("period"))

    assert len({row["stat_var_crsPurpose"] for row in parts}) == lines
    assert len(stored) == 28
    assert _yearly(parts) == pytest.approx(stored)
    assert _yearly(total) == pytest.approx(stored)


def test_a_rank_and_a_share_read_the_lines_of_a_column_left_out():
    frame, index = _recorded(), load_index(INDEX_FIXTURE)
    sectors = _by({"role": "crsPurpose", "level": 1}, name="s", period="all")
    rank = {"as": "r", "op": "rank", "input": "s", "order": "desc", "limit": 1, "period": "latest"}
    total = _by(name="all", period="all")
    share = {
        "as": "p",
        "op": "share",
        "input": "s",
        "of": "all",
        "by": "crsPurpose",
        "match": "pooled",
        "operation": "share",
    }

    lines = _over_base(frame, index, sectors)
    [largest] = _over_base(frame, index, sectors, rank)
    shares = _over_base(frame, index, sectors, total, share)

    assert largest["value"] == max(row["value"] for row in lines)
    assert len(shares) == len(lines) == 3
    assert sum(row["value"] for row in shares) == pytest.approx(100.0)


def test_a_total_added_to_its_own_sectors_is_counted_twice():
    """One dataset read by a column it leaves out and without it is two roots."""
    both = {"as": "t", "op": "compare", "input": "s", "of": "all", "operation": "sum"}
    steps = [_by("crsPurpose", name="s"), _by("period", name="all"), both]
    definition = {"inputs": {"a": _A.dataset_id}, "steps": steps}

    assert reads_two_roots(definition)
    assert not reads_two_roots({**definition, "steps": [steps[0]]})


def test_a_filter_and_a_compare_of_one_row_a_line_read_the_rows_as_stored(monkeypatch):
    """Versions computed from such rows are stored, and a version is named by its rows."""
    monkeypatch.setattr(summed_roots, "collapsed", None)
    index = load_index(INDEX_FIXTURE)
    first, *rest = _recorded().table.to_pylist()
    second = next(
        row
        for row in rest
        if row["stat_var"] != first["stat_var"] and row["time_period"] != first["time_period"]
    )
    rows = [_built(row) for row in (first, second)]
    frame = Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=rows)
    germany = {"column": "provider", "in": [first["financingProvider"]]}
    kept = {"as": "f", "op": "filter", "input": "a", "where": germany}
    less = {"as": "c", "op": "compare", "input": "a", "of": "f", "operation": "difference"}

    for steps in ([kept], [kept, less]):
        summed = _over_base(frame, index, *steps)
        assert summed == _over_base(frame, index, *steps, counted=False)
        assert len(summed) == 2


@pytest.fixture
def v2_identity(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Identity version 2 on, over the taxonomy the image ships."""
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    opens_new_definitions.cache_clear()
    yield
    opens_new_definitions.cache_clear()


_CALCULATIONS_AT = Path(__file__).parents[4] / "fixtures" / "calculations"
_CALCULATIONS = json.loads((_CALCULATIONS_AT / "several_variables.json").read_text())
"""Seven calculations over bases of several statistical variables: the definition of each input, the
steps, the total of each input a year, and the figures version 1 served. The growth of the United Kingdom's
aid has no totals, since it reads recorded rows (`_uk_headline_aid`)."""


def _variables(definition: Mapping, index) -> dict[str, list[str]]:
    """Some of the statistical variables of `definition` in `index`, by the first year they have
    data. The index has the sector's variables as gross disbursements alone, so a net one reads
    those."""
    provenance = definition.get("facets", {}).get("provenance", {}).get("ref")
    net = "Amount_FinancialFlow_Net_Disbursement"
    if provenance == "provenance/ONEDAC2aBilateralAndImputedMultilateral":
        imputed = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"
        return {"": [f"{net}_DAC2aAidType206_Nominal", imputed]}
    bound = {
        slot["property"]: [
            # The purposes of a sector such as 110 share its first two digits.
            re.sub(r"(PurposeCode\d\d)0$", r"\1", ref)
            for ref in slot["binding"].get("refs") or [slot["binding"]["ref"]]
        ]
        for slot in definition["slots"]
        if slot["binding"]["state"] != "unbound" and slot["property"].startswith("crs")
    }
    found = [
        row.dcid
        for row in index.statvars
        if row.dcid.startswith("Amount_FinancialFlow_Gross_Disbursement_")
        and row.measurement_denominator is None
        and all(
            row.constraint_properties.get(column, "").startswith(tuple(codes))
            for column, codes in bound.items()
        )
    ]
    return {"": found[:: max(1, len(found) // 6)]}


def _base(definition: Mapping, totals: Mapping[str, float], index) -> Frame:
    """Rows of `definition` that add up to `totals`: one for each statistical variable, two
    providers and two recipients where it names no single one."""
    held = _variables(definition, index)
    provenance = definition.get("facets", {}).get("provenance", {}).get("ref", "provenance/CRS")
    entities = definition["entities"]
    parties = {}
    for role, column, several in (
        ("origin", "financingProvider", ["country/FRA", "country/DEU"]),
        ("destination", "financingRecipient", ["country/KEN", "country/GHA"]),
    ):
        named = entities.get(role, [])
        if named and named[0].startswith("country/"):
            parties[column] = named
        elif named or role in definition.get("open_roles", ()):
            parties[column] = several
    keys = [
        dict(zip(parties, places, strict=True)) for places in itertools.product(*parties.values())
    ]
    rows = []
    for year, total in totals.items():
        variables = held[max(start for start in held if start <= year)]
        cells = [(variable, key) for variable in variables for key in keys]
        weight = len(cells) * (len(cells) + 1) / 2
        rows += [
            {
                "stat_var": f"dcid:{variable}",
                **key,
                "time_period": year,
                "value": total * part / weight,
                "unit": "CurrencyUSD",
                "provenance": provenance,
            }
            for part, (variable, key) in enumerate(cells, start=1)
        ]
    return Frame.build(role_keys=list(parties), rows=rows)


def _uk_headline_aid() -> Frame:
    """The United Kingdom's headline aid from 2010 to 2025 as a stored version has it: net
    disbursements to 2017 and grant equivalents from 2018, one row a year."""
    table = pq.read_table(_CALCULATIONS_AT / "uk_headline_aid.parquet")
    table = table.replace_schema_metadata(None).drop(["status"])
    return build_frame_from_arrow(table, role_keys=["financingProvider"])


def test_the_two_measures_of_headline_aid_are_one_line():
    """Its dataset declares grant equivalents to follow net disbursements, so a growth reads
    across the year they change and an aggregate gives each year's one amount."""
    frame, index = _uk_headline_aid(), load_index(INDEX_FIXTURE)
    amounts = {row["time_period"]: row["value"] for row in frame.table.to_pylist()}
    change = {
        "as": "g",
        "op": "growth",
        "input": "a",
        "operation": "relative",
        "period": {"from": 2017, "to": 2018},
    }
    lines = Lines(keys=frozenset(), columns=frozenset({"provider"}), base=True)

    [growth] = _over_base(frame, index, change, lines=lines)
    each_year = _over_base(frame, index, _by("provider"), lines=lines)

    assert growth["value"] == pytest.approx(amounts["2018"] / amounts["2017"] - 1)
    assert {row["time_period"]: row["value"] for row in each_year} == amounts


@pytest.mark.parametrize("name", sorted(_CALCULATIONS))
def test_a_base_of_several_variables_gives_version_1s_figures(name, v2_identity):
    case, index = _CALCULATIONS[name], load_index(INDEX_FIXTURE)
    frames = {
        key: _base(definition, case["totals"][key], index)
        if "totals" in case
        else _uk_headline_aid()
        for key, definition in case["definitions"].items()
    }
    lines = {
        key: base_lines(definition, between_parties=lambda _: False)
        for key, definition in case["definitions"].items()
    }

    rows = _over_bases(frames, index, case["steps"], lines=lines)

    assert all(
        len(set(frame.table.column("stat_var").to_pylist())) > 1 for frame in frames.values()
    )
    assert [row["value"] for row in rows] == pytest.approx([*case["version_1"].values()])


def _answered(refused: AnalysisRefused, step: dict) -> ProblemError:
    """What a caller reads of a build whose `step` over the dataset `a` `refused`."""
    definition = {"inputs": {"a": _A.dataset_id}, "steps": [step]}
    answer = stored_problem(
        step_refused_problem(
            refused, definition=definition, lines={"a": _LEFT_OUT}, labels=lambda _: {}
        )
    )
    assert answer.pointer is None and "groupby" not in str(answer.detail)
    return answer


_GRANT = "CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModality"


def _figures(row: Mapping) -> dict:
    """`row` without its label and the party columns that a build reads beside its rows."""
    return {key: cell for key, cell in row.items() if key != "stat_var" and "_party_" not in key}


def _over_stored(frame: Frame, index, first: dict, *steps: dict) -> list[dict]:
    """The rows `steps` give over the step `first` of `_over_base`, stored as the dataset `_B`."""
    rows = [
        {key: cell for key, cell in _built(row).items() if "_party_" not in key}
        for row in _over_base(frame, index, first)
    ]
    roles = [key for key in rows[0] if key.startswith(("financing", "stat_var_"))]
    canonical = {"operation": "sum", "allow_sparse": True}
    definition = {
        "identity_version": 2,
        "inputs": {first["as"]: _B.dataset_id},
        "steps": [{**canonical, **step} if step["op"] == "aggregate" else step for step in steps],
    }
    below = {"inputs": {"a": _A.dataset_id}, "steps": [first]}
    lines = {first["as"]: output_lines(below, {"a": _LEFT_OUT})}
    source = _Stored(
        {_B.version_id: Frame.build(role_keys=roles, rows=rows)},
        index,
        inputs={"a": _A.version_id},
    )
    source.asked = StepsAsked(
        ops=frozenset(step["op"] for step in steps),
        one_variable=one_variable_inputs(definition),
    )
    request = calculation_plan(definition, versions={first["as"]: _B}, lines=lines)
    return compute_plan(request, source=source).evaluation.frame.table.to_pylist()


@pytest.mark.parametrize("operation", ["difference", "sum", "relative"])
def test_a_compare_of_a_base_reads_the_sum_of_its_variables(operation):
    """As the same compare over an aggregate of each side does."""
    index = load_index(INDEX_FIXTURE)
    table = _recorded().table
    year = table.column("time_period").to_pylist()
    halves = {
        name: Frame.build(
            role_keys=["financingProvider", "financingRecipient"],
            rows=[
                _built(row)
                for row, held in zip(table.to_pylist(), year, strict=True)
                if held in ("2019", "2020") and ("PurposeCode11" in row["stat_var"]) == education
            ],
        )
        for name, education in (("a", True), ("b", False))
    }
    lines = dict.fromkeys(halves, _LEFT_OUT)
    compare = {"as": "c", "op": "compare", "operation": operation}
    totals = [{**_by("period", name=f"total_{name}"), "input": name} for name in halves]

    direct = _over_bases(halves, index, [{**compare, "input": "a", "of": "b"}], lines=lines)
    summed = [*totals, {**compare, "input": "total_a", "of": "total_b"}]
    stated = _over_bases(halves, index, summed, lines=lines)

    assert [row["time_period"] for row in direct] == ["2019", "2020"]
    assert [row["value"] for row in direct] == pytest.approx([row["value"] for row in stated])


_SAME_PURPOSE = f"Disbursement_{_GRANT}A01_CRSPurposeCode15110_Nominal"
_GROSS_AND_NET = (f"FinancialFlow_Gross_{_SAME_PURPOSE}", f"FinancialFlow_Net_{_SAME_PURPOSE}")


@pytest.mark.parametrize(
    ("variables", "words"),
    [
        (
            (
                "FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal",
                "FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal",
            ),
            "reads several codes of dac1AidType from a, which are not declared to add up. Set "
            "shape.slots.dac1AidType of that dataset to one code, or to a set of codes for a line",
        ),
        (
            _GROSS_AND_NET,
            "nettingBasis is Gross in one variable and Net in another. Make one dataset for each "
            "measure, told apart by shape.slots.nettingBasis.",
        ),
        (
            (
                f"FinancialFlow_Gross_Disbursement_{_GRANT}B01_CRSPurposeCode11110_Nominal",
                f"FinancialFlow_Net_Disbursement_{_GRANT}B04_CRSPurposeCode15210_Nominal",
            ),
            "told apart by shape.slots.nettingBasis.",
        ),
        (
            (
                f"FinancialFlow_Gross_Disbursement_{_GRANT}B01_CRSPurposeCode11110_Nominal",
                f"FinancialObligation_Commitment_{_GRANT}A01_CRSPurposeCode15110_Nominal",
            ),
            "told apart by shape.population_type.",
        ),
    ],
    ids=[
        "codes-that-overlap",
        "gross-and-net-of-one-purpose",
        "gross-and-net",
        "commitments-and-disbursements",
    ],
)
@pytest.mark.parametrize("op", ["aggregate", "breakdown", "compare"])
def test_variables_that_do_not_add_up_are_refused_and_one_dataset_for_each_builds(
    variables, words, op
):
    index = load_index(INDEX_FIXTURE)
    assert all(index.statvar_by_dcid(f"Amount_{variable}") for variable in variables)
    if op == "breakdown" and "DAC1" in variables[0]:
        pytest.skip("The variables of DAC1 state no purpose.")
    step = {
        "aggregate": _by("period"),
        "breakdown": _by("crsPurpose"),
        "compare": {"as": "t", "op": "compare", "input": "a", "of": "a", "operation": "difference"},
    }[op]
    rows = [
        {
            "stat_var": f"dcid:Amount_{variable}",
            "financingProvider": "country/FRA",
            "time_period": "2020",
            "value": 5.0,
            "unit": "CurrencyUSD",
            "provenance": "provenance/OECDDAC1",
        }
        for variable in variables
    ]
    frame = Frame.build(role_keys=["financingProvider"], rows=rows)

    with pytest.raises(AnalysisRefused) as refused:
        _over_base(frame, index, step)

    answer = _answered(refused.value, step)
    assert answer.code == "derive_step_invalid"
    assert str(answer.detail).startswith("The step t reads ") and words in str(answer.detail)
    for row in rows:
        apart = Frame.build(role_keys=["financingProvider"], rows=[row])
        [built] = _over_base(apart, index, step)
        assert built["value"] == (0.0 if op == "compare" else 5.0)


def _measures_by_place(
    purposes: Sequence[str],
    places: Mapping[str, Sequence[str]],
    *,
    times: Mapping[str, float] | None = None,
) -> Frame:
    """Aid of France in 2019 and 2020, for each of `purposes` in the netting bases `places` gives
    each recipient, whose amounts are multiplied by its number of `times`."""
    return Frame.build(
        role_keys=["financingProvider", "financingRecipient"],
        rows=[
            {
                "stat_var": f"dcid:Amount_FinancialFlow_{basis}_Disbursement_"
                f"{_GRANT}A01_CRSPurposeCode{purpose}_Nominal",
                "financingProvider": "country/FRA",
                "financingRecipient": f"country/{place}",
                "time_period": year,
                "value": amount * (times or {}).get(place, 1.0),
                "unit": "CurrencyUSD",
                "provenance": "provenance/OECDCreditorReportingSystem",
            }
            for place, bases in places.items()
            for basis in bases
            for purpose in purposes
            for year, amount in (("2019", 2.0), ("2020", 3.0))
        ],
    )


_PLACES = {"KEN": ["Gross"], "UGA": ["Net"]}
_COMPARED = {"as": "t", "op": "compare", "input": "a", "of": "b"}
_DIVIDED = {"as": "t", "op": "share", "input": "a", "of": "b", "by": "recipient", "match": "keyed"}
_EVERY_STEP = {
    "sum": _by("period"),
    "sum-by-place": _by("recipient"),
    "mean": _by("recipient", operation="mean", period="all"),
    "rank": {"as": "t", "op": "rank", "input": "a", "order": "desc", "limit": 5, "period": 2020},
    "growth": {
        "as": "t",
        "op": "growth",
        "input": "a",
        "operation": "difference",
        "period": {"from": 2019, "to": 2020},
    },
    "compare": {**_COMPARED, "operation": "difference"},
    "compare-of": {**_COMPARED, "input": "b", "of": "a", "operation": "difference"},
    "compare-sum": {**_COMPARED, "operation": "sum"},
    "share": {**_DIVIDED, "operation": "share"},
    "quotient": {**_DIVIDED, "operation": "quotient"},
    "share-of": {**_DIVIDED, "input": "b", "of": "a", "operation": "share"},
    "join": {"as": "t", "op": "join", "input": "a", "of": "b", "by": ["provider", "recipient"]},
}
_TWO_PLACES = {"column": "recipient", "in": ["country/KEN", "country/UGA"]}


@pytest.mark.parametrize("step", _EVERY_STEP.values(), ids=_EVERY_STEP)
@pytest.mark.parametrize(
    ("purposes", "where", "stored"),
    [
        (["15110"], None, False),
        (["15110", "15130"], None, False),
        (["15110"], None, True),
        (["15110"], _TWO_PLACES, False),
        (["15110"], {"column": "value", "comparison": ">", "value": 1}, False),
    ],
    ids=["one-row-a-line", "two-codes-a-line", "stored-filter", "filter", "filter-on-value"],
)
def test_no_step_puts_places_of_two_measures_under_one_key(purposes, where, stored, step):
    """Kenya's aid is gross alone and Uganda's net alone, so no line has rows of both."""
    index = load_index(INDEX_FIXTURE)
    frames = {
        "a": _measures_by_place(purposes, _PLACES),
        "b": _measures_by_place(purposes, {place: ["Net"] for place in _PLACES}),
    }
    keys = frozenset({"provider", "recipient"})
    lines = Lines(keys=keys, base=not stored)

    def built(chosen):
        steps = [step]
        if chosen is not None:
            read = {
                at: "f" if step[at] == "a" else step[at] for at in ("input", "of") if at in step
            }
            steps = [{"as": "f", "op": "filter", "input": "a", "where": chosen}, {**step, **read}]
        inputs_of = {"x": "cv_" + "0" * 32} if stored else None
        rows = _over_bases(
            frames, index, steps, lines=dict.fromkeys(frames, lines), inputs_of=inputs_of
        )
        return steps, rows

    with pytest.raises(AnalysisRefused) as refused:
        built(where)

    definition = {"inputs": {"a": _A.dataset_id}, "steps": [step]}
    detail = step_refusal_detail(refused.value, definition, lines={"a": lines})
    names = {
        f"Amount_FinancialFlow_{basis}_Disbursement_{_GRANT}A01_CRSPurposeCode15110_Nominal": name
        for basis, name in (("Gross", "Aid paid"), ("Net", "Aid less repayments"))
    }
    named = step_refusal_detail(
        refused.value, definition, lines={"a": lines}, labels=lambda _refs: names
    )
    assert detail.startswith("The step t reads two measures from a, ")
    # Without names to tell them apart, no id of a variable is shown.
    assert "nettingBasis is Gross in one variable and Net in another." in detail
    assert 'Gross in "Aid paid" and Net in "Aid less repayments"' in named
    assert detail.endswith(
        "Read one dataset for each measure in place of a."
        if stored
        else "Make one dataset for each measure, told apart by shape.slots.nettingBasis."
    )

    # A filter keeps each variable apart, and one that leaves one measure is read by any step.
    _, rows = built({"column": "recipient", "in": ["country/KEN"]})
    assert rows


def test_a_filter_and_a_join_of_two_datasets_keep_gross_and_net_side_by_side():
    index = load_index(INDEX_FIXTURE)
    both = _measures_by_place(["15110"], {"KEN": ["Gross", "Net"]})
    kept = {"as": "f", "op": "filter", "input": "a", "where": _TWO_PLACES}
    frames = {
        name: _measures_by_place(["15110"], {"KEN": [basis]})
        for name, basis in (("a", "Gross"), ("b", "Net"))
    }

    filtered = _over_base(both, index, kept)
    joined = _over_bases(
        frames, index, [_EVERY_STEP["join"]], lines=dict.fromkeys(frames, _LEFT_OUT)
    )

    for rows in (filtered, joined):
        assert len({row["stat_var"] for row in rows}) == 2
        assert len(rows) == 4


_PARTIES = ["provider", "recipient"]


@pytest.mark.parametrize("filtered", [False, True], ids=["joined", "joined-and-filtered"])
def test_a_step_over_a_join_of_two_measures_is_told_to_read_one_side(filtered):
    """Each side is a dataset of one measure already."""
    index = load_index(INDEX_FIXTURE)
    frames = {
        "a": _measures_by_place(["15110"], {"KEN": ["Gross"]}),
        "b": _measures_by_place(["15110"], {"KEN": ["Net"]}),
    }
    join = {"as": "j", "op": "join", "input": "a", "of": "b", "by": _PARTIES}
    kept = {"as": "f", "op": "filter", "input": "j", "where": _TWO_PLACES}
    rank = {**_EVERY_STEP["rank"], "input": "f" if filtered else "j"}
    steps = [join, *([kept] if filtered else []), rank]
    lines = dict.fromkeys(frames, _LEFT_OUT)

    with pytest.raises(AnalysisRefused) as refused:
        _over_bases(frames, index, steps, lines=lines)

    definition = {"inputs": {"a": _A.dataset_id, "b": _B.dataset_id}, "steps": steps}
    detail = step_refusal_detail(refused.value, definition, lines=lines)
    assert detail.startswith("The step t reads rows of more than one variable")
    assert "read an input of a join step in place of the join" in detail


@pytest.mark.parametrize(
    ("purposes", "basis", "refused"),
    [
        ((["15110", "15130"], ["15110", "15130"]), "Net", True),
        ((["15110", "15130"], ["16010", "24010"]), "Gross", False),
    ],
    ids=["gross-and-net", "gross-of-other-purposes"],
)
def test_the_summed_sides_of_a_join_keep_their_measures_through_a_filter(purposes, basis, refused):
    """The filter leaves Kenya's rows of one side and Uganda's of the other, one row a line, so
    nothing but the name of each sum says what it measures."""
    index = load_index(INDEX_FIXTURE)
    left, right = purposes
    frames = {
        "a": _measures_by_place(
            left, dict.fromkeys(_PLACES, ("Gross",)), times={"KEN": 100.0, "UGA": 1.0}
        ),
        "b": _measures_by_place(
            right, dict.fromkeys(_PLACES, (basis,)), times={"KEN": 1.0, "UGA": 100.0}
        ),
    }
    steps = [
        {"as": "j", "op": "join", "input": "a", "of": "b", "by": _PARTIES},
        {
            "as": "f",
            "op": "filter",
            "input": "j",
            "where": {"column": "value", "comparison": ">", "value": 100},
        },
        {"as": "t", "op": "compare", "input": "f", "of": "f", "operation": "difference"},
    ]
    lines = dict.fromkeys(frames, Lines(keys=frozenset(_PARTIES), base=True))

    if refused:
        with pytest.raises(AnalysisRefused) as caught:
            _over_bases(frames, index, steps, lines=lines)
        assert caught.value.code is RefusalCode.STAT_VAR_UNRESOLVED
        assert set(caught.value.refusal.fix["two_measures"]["values"]) == {"Gross", "Net"}
    else:
        assert len(_over_bases(frames, index, steps, lines=lines)) == 4


@pytest.mark.parametrize(
    ("names", "refused"),
    [
        (("ops_" + "1" * 32, "mv_" + "2" * 32), True),
        (("spec_" + "1" * 32, _GROSS_AND_NET[0]), True),
        (("ops_" + "1" * 32,), False),
        (("sdg/NOT_IN_THE_INDEX", "sdg/NOR_IS_THIS"), False),
    ],
    ids=["two-results", "a-result-and-a-variable", "one-result", "variables-the-index-lacks"],
)
def test_a_result_counts_as_a_measure_of_its_own(names, refused):
    rows = [
        {
            "stat_var": f"dcid:{name}",
            "financingRecipient": f"country/{place}",
            "time_period": "2020",
            "value": 1.0,
            "unit": "CurrencyUSD",
        }
        for name, place in zip(names, ("KEN", "UGA"), strict=False)
    ]
    frame = Frame.build(role_keys=["financingRecipient"], rows=rows)

    source = _Stored({_A.version_id: frame}, load_index(INDEX_FIXTURE))
    root = {"spec_id": _A.dataset_id, "content_version": _A.version_id}

    refusal = source.input_refused(frame, {"frame": root, "root": 0})

    assert (refusal is not None) is refused


def test_a_sum_of_two_measures_is_priced_with_a_line_for_each_and_what_keeps_them_apart():
    index = load_index(INDEX_FIXTURE)
    groupby = {"by": ["financingProvider", "time_period"], "op": "sum"}
    rows = 100_000

    def priced(*bases: str) -> tuple[int, int]:
        frame = _measures_by_place(["15110"], {"KEN": bases})
        refs = [{"ref": ref} for ref in frame.table.column("stat_var").unique().to_pylist()]
        profile = _profile(within=True).to_json()
        manifest = {"output_profile": profile, "trace": {"resolved_stat_vars": refs}}
        source = _Stored({_A.version_id: frame}, index, manifest=manifest)
        version = source.version(_A.version_id)
        groups = source.fold_groups(version, groupby, rows=rows)
        assert groups is not None
        return groups, source.read_bytes(version, groupby=groupby, rows=rows)

    (one, alone), (two, apart) = priced("Gross"), priced("Gross", "Net")

    assert two == 2 * one
    assert alone == pricing.grouped_read_bytes(rows, groups=one, apart=False)
    assert apart > pricing.grouped_read_bytes(rows, groups=two, apart=False)


@pytest.mark.parametrize("bases", [("Gross",), ("Gross", "Net")], ids=["one-measure", "two"])
def test_a_summed_read_builds_no_row_as_python_objects(monkeypatch, bases):
    """Its price is that of a sum in Arrow, which a tuple for each row passes."""
    frame = _measures_by_place(["15110", "15130"], {"KEN": bases, "UGA": bases})
    source = _Stored({_A.version_id: frame}, load_index(INDEX_FIXTURE))

    def built(*_: object, **__: object) -> None:
        raise AssertionError("the rows were built")

    for module in (formats, groupby_codes):
        monkeypatch.setattr(module, "canonical_frame_rows", built)
    summed = source.root_frame(source.version(_A.version_id), groupby=TOTAL)

    assert 0 < summed.num_rows < frame.num_rows
    # A sum that is refused names the variables, which it reads in Arrow too.
    assert len(contributing_dcids(frame_rows(frame.columns, frame.table))) == 2 * len(bases)


@pytest.mark.parametrize("purposes", [["15110"], ["15110", "15130"]], ids=["one-code", "two-codes"])
def test_the_amounts_of_a_sum_of_two_measures_are_those_of_its_own_measure(purposes):
    """A filter may leave one of them, whose figures count no row of the other."""
    index = load_index(INDEX_FIXTURE)
    frame = _measures_by_place(purposes, {"KEN": ["Gross", "Net"]})
    source = _Stored({_A.version_id: frame}, index, manifest={"trace": _counts([frame])})
    source.asked, source.compares = StepsAsked(one_variable=frozenset({_A.dataset_id})), True
    read = Read(_A.dataset_id, _A.version_id, one_variable=True)
    root = LocatedRoot.of(source.resolve_read(read))

    summed = source.read(root)

    amounts = source.run.summed[root.frame.content_version]
    assert amounts.parts is not None
    assert summed.num_rows == 4
    [part] = amounts.parts
    names = summed.table.column("stat_var").take(part.values).to_pylist()
    refs = part.source.column("stat_var").take(part.rows).to_pylist()
    counted = list(zip(names, refs, strict=True))
    assert len(counted) == 4 * len(purposes)
    assert all(("_Net_" in str(name)) == ("_Net_" in str(ref)) for name, ref in counted)


def test_a_variable_the_code_index_lacks_is_named_in_the_refusal_of_a_total():
    """The total cannot tell whether the variable is a part of another."""
    index = load_index(INDEX_FIXTURE)
    unknown = f"Amount_FinancialFlow_Gross_Disbursement_{_GRANT}B01_CRSPurposeCode00000_Nominal"
    rows = [_built(row) for row in _recorded().table.to_pylist()]
    rows.append({**rows[0], "stat_var": f"dcid:{unknown}"})
    frame = Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=rows)

    for step in (_by("period"), _by("crsPurpose")):
        with pytest.raises(DefinitionNotBuildable, match=unknown) as refused:
            _over_base(frame, index, step)
        answer = stored_problem(not_buildable_problem(refused.value))
        assert (answer.code, answer.pointer) == ("requested_option_unavailable", None)
        assert unknown in str(answer.detail) and "groupby" not in str(answer.detail)


_PURPOSES = _by("crsPurpose", "provider", "recipient", "period", name="s")
_LARGEST = {"as": "r", "op": "rank", "input": "s", "order": "desc", "limit": 3, "period": "latest"}


def _aid(rows: Sequence[tuple[str, str, int]]) -> Frame:
    """Aid of 1 to Kenya for each provider, purpose and year of `rows`."""
    return Frame.build(
        role_keys=["financingProvider", "financingRecipient"],
        rows=[
            {
                "stat_var": "dcid:Amount_FinancialFlow_Gross_Disbursement_"
                f"{_GRANT}B01_CRSPurposeCode{purpose}_Nominal",
                "financingProvider": f"country/{provider}",
                "financingRecipient": "country/KEN",
                "time_period": str(year),
                "value": 1.0,
                "unit": "CurrencyUSD",
                "provenance": "provenance/OECDCreditorReportingSystem",
            }
            for provider, purpose, year in rows
        ],
    )


def test_the_largest_purposes_of_one_pair_in_the_latest_year_are_those_of_that_year():
    frame, index = _recorded(), load_index(INDEX_FIXTURE)

    latest = _over_base(frame, index, _PURPOSES, _LARGEST)

    assert latest == _over_base(frame, index, _PURPOSES, {**_LARGEST, "period": 2024})
    assert [row["value"] for row in latest] == [2912263.0, 6558519.0, 8391013.0]


@pytest.mark.parametrize(
    ("steps", "years"),
    [
        pytest.param([_PURPOSES, _LARGEST], ["2022"], id="rank"),
        pytest.param([_PURPOSES, {**_LARGEST, "period": 2020}], ["2020"], id="stated-year"),
        pytest.param([{**_LARGEST, "input": "a"}], ["2022"], id="rank-of-the-total"),
        pytest.param(
            [
                _PURPOSES,
                {
                    "as": "f",
                    "op": "filter",
                    "input": "s",
                    "where": {"column": "crsPurpose", "in": ["CRSPurposeCode11110"]},
                },
                {**_LARGEST, "input": "f"},
            ],
            ["2022"],
            id="rank-of-one-purpose",
        ),
        pytest.param(
            [
                _PURPOSES,
                {
                    "as": "g",
                    "op": "growth",
                    "input": "s",
                    "operation": "relative",
                    "period": {"from": 2020, "to": "latest"},
                },
            ],
            ["2020/2022"],
            id="growth",
        ),
        pytest.param(
            [
                _PURPOSES,
                _by("crsPurpose", "period", name="all"),
                {
                    "as": "p",
                    "op": "share",
                    "input": "s",
                    "of": "all",
                    "by": "crsPurpose",
                    "match": "keyed",
                    "operation": "share",
                },
                {
                    "as": "l",
                    "op": "filter",
                    "input": "p",
                    "where": {"column": "period", "comparison": "=", "value": "latest"},
                },
            ],
            ["2022"],
            id="share-by-purpose",
        ),
    ],
)
def test_the_latest_year_of_a_breakdown_is_that_of_the_parties(steps, years):
    """Every pair has aid until 2022 and one of four until 2023. Of six purposes, one alone has aid
    in 2022 and the rest in 2020 alone, so by the purposes the year would be 2020."""
    pairs = ("DEU", "FRA", "GBR", "SWE")
    purposes = ("11120", "11220", "11320", "11420", "12220")
    rows = [(pair, purpose, 2020) for pair in pairs for purpose in purposes]
    rows += [(pair, "11110", year) for pair in pairs for year in (2020, 2022)]
    frame = _aid([*rows, ("DEU", "11110", 2023)])

    index = load_index(INDEX_FIXTURE)

    found = _over_base(frame, index, *steps)

    assert sorted({row["time_period"] for row in found}) == years
    # The first step stored as a dataset of its own gives the steps over it the same rows.
    first, *above = steps
    if above and all(step["input"] != "a" != step.get("of") for step in above):
        apart = _over_stored(frame, index, first, *above)
        assert [_figures(row) for row in apart] == [_figures(row) for row in found]


def test_a_breakdown_with_a_latest_year_reads_its_dataset_once(monkeypatch):
    """The latest year is counted over the frame the breakdown read, which no root keeps after."""
    read: list[str] = []
    stored = _Stored.stored_frame
    kept: list[Mapping] = []

    def counting(self, version):
        read.append(version.version_id)
        kept.append(self.run.kept)
        return stored(self, version)

    monkeypatch.setattr(_Stored, "stored_frame", counting)

    assert _over_base(_recorded(), load_index(INDEX_FIXTURE), _PURPOSES, _LARGEST)

    assert read == [_A.version_id]
    assert kept == [{}]


_FINANCES = 5


def _sectors(*codes: str) -> Frame:
    """The rows of the purposes `codes`, one for each type of finance, provider France, recipient
    Kenya and year."""
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    held = {f"dcid:{row.dcid}" for row in fixture._STAT_VARS if row.dcid.split("_")[1] in codes}
    rows = [
        row
        for row in fixture._base().rows.values()
        if row["stat_var"] in held
        and (row["financingProvider"], row["financingRecipient"]) == ("country/FRA", "country/KEN")
    ]
    return Frame.build(role_keys=fixture._ROLES, rows=rows)


def _total(name: str) -> dict:
    return {
        "as": f"total_{name}",
        "op": "aggregate",
        "input": name,
        "by": ["period"],
        "operation": "sum",
    }


_ADDED = {"as": "t", "op": "compare", "input": "total_a", "of": "total_b", "operation": "sum"}


def _summed(
    frames: Mapping[str, Frame],
    *steps: dict,
    compares: bool | None = True,
    checked: bool = True,
) -> tuple[Evaluation, int]:
    """What `steps` give over `frames`, a dataset each with the sector as a slot, and the price
    of the run."""
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    named = {"a": _A, "b": _B}
    versions = {name: named[name] for name in frames}
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in versions.items()},
        "steps": list(steps),
    }
    request = calculation_plan(
        definition, versions=versions, lines=dict.fromkeys(versions, _SLOTTED)
    )
    source = _Stored(
        {named[name].version_id: frame for name, frame in frames.items()},
        fixture._index(extra=(), bare=False, absent_zero=False),
    )
    source.compares = reads_two_roots(definition) if compares is None else compares
    prices: list[int] = []

    def permit(price: Price):
        prices.append(price.bytes)
        return nullcontext()

    computed = compute_plan(
        request,
        source=source,
        memberships=source.memberships if checked else None,
        permit=permit,
    )
    return computed.evaluation, prices[0]


def _values(evaluation: Evaluation) -> list[float]:
    return evaluation.frame.table.column("value").to_pylist()


@pytest.mark.parametrize(
    ("a", "b", "named"),
    [
        (("201", "202"), ("202", "203"), ("country/FRA", "country/FRA")),
        (("201", "202"), ("201", "202"), None),
    ],
    ids=["one-sector-in-both", "the-same-sectors"],
)
def test_a_sector_two_datasets_have_is_named_where_their_sums_differ(a, b, named):
    """Two sums of the same amounts are one figure added to itself, as its definition asks."""
    summed, _ = _summed({"a": _sectors(*a), "b": _sectors(*b)}, _total("a"), _total("b"), _ADDED)

    found = summed.counted_twice.found
    assert (found and found.refs) == named


_BY_PARENT = {**_total("a"), "by": [{"role": "crsPurpose", "level": 0}, "period"], "as": "total_a"}


def _sector(code: str) -> list[dict]:
    return [
        {
            "as": "one",
            "op": "filter",
            "input": "a",
            "where": {"column": "crsPurpose", "in": [f"dcid:CRSPurposeCode{code}"]},
        },
        {**_total("b"), "input": "one"},
    ]


def test_a_sector_added_to_the_one_it_is_part_of_is_counted_twice():
    summed, _ = _summed(
        {"a": _sectors("201", "202", "209")},
        _BY_PARENT,
        {**_total("c"), "input": "total_a"},
        *_sector("201"),
        {**_ADDED, "input": "total_c"},
        compares=None,
    )

    found = summed.counted_twice.found
    assert found is not None
    assert found.refs == ("country/FRA", "country/FRA")


def test_a_sector_is_added_to_the_parent_of_others_in_one_input():
    frames = {"a": _sectors("201", "209")}
    steps = [
        _BY_PARENT,
        {
            "as": "other",
            "op": "filter",
            "input": "total_a",
            "where": {"column": "crsPurpose", "in": ["dcid:CRSPurposeCode209"]},
        },
        {**_total("c"), "input": "other"},
        *_sector("201"),
        {**_ADDED, "input": "total_c"},
    ]

    summed, price = _summed(frames, *steps, compares=None)
    _, plain = _summed(frames, *steps, compares=None, checked=False)

    figures = [row["value"] for row in frames["a"].table.to_pylist()]
    assert sum(_values(summed)) == pytest.approx(sum(figures))
    # The input is read at two places, by its parent sector and as it is.
    assert price - plain == 2 * frames["a"].num_rows * pricing.AMOUNT_BYTES_PER_ROW


def test_two_sectors_of_one_input_are_added():
    frames = {"a": _sectors("201", "202")}
    steps = [
        *_sector("201"),
        {**_sector("202")[0], "as": "two"},
        {**_total("a"), "input": "two"},
        _ADDED,
    ]

    summed, _ = _summed(frames, *steps, compares=None)

    figures = [row["value"] for row in frames["a"].table.to_pylist()]
    assert sum(_values(summed)) == pytest.approx(sum(figures))


def test_two_datasets_of_unlike_sectors_are_added():
    frames = {"a": _sectors("201", "202"), "b": _sectors("203")}

    summed, _ = _summed(frames, _total("a"), _total("b"), _ADDED)

    figures = [row["value"] for frame in frames.values() for row in frame.table.to_pylist()]
    assert sum(_values(summed)) == pytest.approx(sum(figures))


def test_a_sum_whose_stored_rows_do_not_match_adds_up_what_is_not_known():
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    index = fixture._index(extra=(), bare=False, absent_zero=False)
    groupby = {"by": ["crsPurpose", "time_period"], "op": "sum"}
    stored = _sectors("201", "202")
    summed = grouped_frame(stored, groupby=groupby, code_index=index, subject_id=_A.dataset_id)

    known = summed_amounts(summed, stored, groupby=groupby, code_index=index, apart={})
    unknown = summed_amounts(summed, _sectors("201"), groupby=groupby, code_index=index, apart={})

    assert known.parts is not None
    assert known.counted_rows == stored.num_rows == _FINANCES * summed.num_rows
    assert unknown is NOT_KNOWN


def test_a_price_counts_what_the_values_add_up_only_where_a_step_compares_them():
    frames = {"a": _sectors("201", "202"), "b": _sectors("203")}
    both = (_total("a"), _total("b"), _ADDED)

    _, compared = _summed(frames, *both)
    _, plain = _summed(frames, *both, checked=False)
    _, one = _summed({"a": frames["a"]}, _total("a"), compares=False)
    _, one_plain = _summed({"a": frames["a"]}, _total("a"), compares=False, checked=False)

    rows = sum(frame.num_rows for frame in frames.values())
    assert compared - plain == rows * pricing.AMOUNT_BYTES_PER_ROW
    assert one == one_plain


@dataclass(kw_only=True)
class _Again(OwnInputs, StoredVersions):
    """`StoredVersions` over `frames` by version id, that of `_B` computed from `_C` by `steps`."""

    frames: Mapping[str, Frame]
    steps: list[dict]
    lines: Lines = _RECIPIENTS

    def version(self, version_id: str):
        base = version_id != _B.version_id
        row = self.stored_inputs.versions[version_id] = version_stand_in(
            dataset_id=version_id.replace("cv_", "spec_"),
            version_id=version_id,
            facts=facts_of(coverage={"rows": self.frames[version_id].num_rows}),
            inputs={} if base else {"c": _C.version_id},
            manifest={**_NOMINAL, "trace": _counts([self.frames[version_id]])} if base else None,
            resolved_periods=None,
        )
        known = None if base else kept_from(self.version(_C.version_id))
        return as_built(row, code_index=self.groupby_index, known=known)

    def stored_frame(self, version) -> Frame:
        return self.frames[version.version_id]

    def calculation(self, version):
        inputs = {"c": _C.dataset_id}
        return {"identity_version": 2, "inputs": inputs, "steps": self.steps}, {"c": self.lines}


def test_a_summed_input_less_a_stored_difference_names_what_both_add():
    """France's aid to Kenya by sector, less a stored Ghana less Kenya, counts the aid to Kenya
    twice. The finding names it by its first role, the provider."""
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    france = [row for row in fixture._base().rows.values() if row["financingProvider"] == _FRANCE]
    by_sector = {"op": "aggregate", "by": ["crsPurpose", "period"], "operation": "sum"}

    def of(name: str, recipient: str) -> list[dict]:
        where = {"column": "recipient", "in": [recipient]}
        return [
            {"as": f"only_{name}", "op": "filter", "input": "c", "where": where},
            {**by_sector, "as": name, "input": f"only_{name}"},
        ]

    less = {"op": "compare", "operation": "difference"}
    steps = [
        *of("ghana", "country/GHA"),
        *of("kenya", "country/KEN"),
        {**less, "as": "d", "input": "ghana", "of": "kenya"},
    ]
    everyone = Frame.build(role_keys=fixture._ROLES, rows=france)
    index = fixture._index(extra=(), bare=False, absent_zero=False)
    index.parties = get_index().parties
    source = _Again(
        stored_inputs=no_store(),
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=index,
        frames={_A.version_id: _sectors("201", "202"), _C.version_id: everyone},
        steps=steps,
    )
    recorded, lines = source.calculation(None)
    stored = compute_plan(
        calculation_plan(recorded, versions={"c": _C}, lines=lines),
        source=source.reading(recorded),
        memberships=source.memberships,
    ).evaluation.frame
    source.frames = {**source.frames, _B.version_id: stored}
    versions = {"a": _A, "b": _B}
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in versions.items()},
        "steps": [{**less, "as": "t", "input": "a", "of": "b"}],
    }
    reading = source.reading(definition)
    read_inputs_again(reading, definition, versions)
    request = calculation_plan(
        definition,
        versions=versions,
        lines={"a": _SLOTTED, "b": Lines(keys=frozenset({"crsPurpose"}))},
    )

    found = compute_plan(
        request, source=reading, memberships=reading.memberships
    ).evaluation.counted_twice.found

    assert found is not None and set(found.refs) == {_FRANCE}


_KENYAS = {
    "as": "k",
    "op": "filter",
    "input": "c",
    "where": {"column": "recipient", "in": ["country/KEN"]},
}
_EVERY_RANK = {"as": "r", "op": "rank", "order": "desc", "limit": "all", "period": 2020}


@pytest.mark.parametrize(
    "step",
    [
        {**_EVERY_RANK, "input": "f"},
        {**_by("period"), "input": "f"},
        {
            "as": "p",
            "op": "share",
            "input": "f",
            "of": "f",
            "by": "provider",
            "match": "keyed",
            "operation": "share",
        },
    ],
    ids=["rank", "aggregate", "share"],
)
def test_a_filter_that_leaves_one_variable_of_several_gives_its_figures(step):
    rows = [("FRA", "11110", 2019), ("FRA", "11120", 2020), ("DEU", "11120", 2020)]
    frame, index = _aid(rows), load_index(INDEX_FIXTURE)
    where = {"column": "period", "comparison": "=", "value": 2020}
    kept = {"as": "f", "op": "filter", "input": "a", "where": where}

    summed = _over_base(frame, index, kept, step)
    apart = _over_base(frame, index, kept, step, counted=False)

    def figures(found: list[dict]) -> list[dict]:
        return [{key: cell for key, cell in row.items() if key != "stat_var"} for row in found]

    assert summed and figures(summed) == figures(apart)


@pytest.mark.parametrize(
    "steps",
    [
        [{**_EVERY_RANK, "input": "c"}],
        [_KENYAS, {**_EVERY_RANK, "input": "k"}],
        [_KENYAS, {"as": "d", "op": "compare", "input": "c", "of": "k", "operation": "sum"}],
    ],
    ids=["rank", "rank-of-a-filter", "compare"],
)
def test_a_stored_calculation_over_every_sector_added_to_one_of_them_is_counted_twice(steps):
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    france = [row for row in fixture._base().rows.values() if row["financingProvider"] == _FRANCE]
    index = fixture._index(extra=(), bare=False, absent_zero=False)
    index.parties = get_index().parties
    year = int(str(france[0]["time_period"]))
    steps = [{**step, "period": year} if step["op"] == "rank" else step for step in steps]
    source = _Again(
        stored_inputs=no_store(),
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=index,
        frames={
            _A.version_id: _sectors("201", "202"),
            _C.version_id: Frame.build(role_keys=fixture._ROLES, rows=france),
        },
        steps=steps,
        lines=Lines(keys=frozenset({"recipient"}), columns=frozenset({"provider"}), base=True),
    )
    recorded, lines = source.calculation(None)
    stored = compute_plan(
        calculation_plan(recorded, versions={"c": _C}, lines=lines),
        source=source.reading(recorded),
    ).evaluation.frame
    source.frames = {**source.frames, _B.version_id: stored}
    versions = {"a": _A, "b": _B}
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in versions.items()},
        "steps": [{**_ADDED, "input": "a", "of": "b"}],
    }
    reading = source.reading(definition)
    read_inputs_again(reading, definition, versions)
    request = calculation_plan(
        definition,
        versions=versions,
        lines={"a": source.lines, "b": Lines(keys=frozenset({"recipient"}))},
    )

    found = compute_plan(
        request, source=reading, memberships=reading.memberships
    ).evaluation.counted_twice.found

    assert found is not None and set(found.refs) == {_FRANCE}


def _summed_by_level_and_slot() -> tuple[dict, Frame, object]:
    """A definition that reads one version through two groupbys, a level's and a slot's, its
    frame and the code index they sum by."""
    from tests.apis.datasets.frames import test_groupby_codes_refusal_order as fixture

    index = fixture._index(extra=(), bare=False, absent_zero=False)
    rows = [
        row
        for row in fixture._base().rows.values()
        if (row["financingProvider"], row["financingRecipient"]) == ("country/FRA", "country/KEN")
    ]
    frame = Frame.build(role_keys=fixture._ROLES, rows=rows)
    steps = [
        {
            "as": "t",
            "op": "aggregate",
            "input": "a",
            "by": [{"role": "crsPurpose", "level": 0}],
            "operation": "sum",
        },
        {"as": "c", "op": "compare", "input": "t", "of": "b", "operation": "sum"},
    ]
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _A.dataset_id},
        "steps": steps,
    }
    return definition, frame, index


_SLOTTED = Lines(keys=frozenset({"crsPurpose"}), slots=frozenset({"crsPurpose"}), base=True)


@pytest.mark.parametrize(
    "case",
    ["two-inputs-of-1.2m", "one-input-of-1.5m-named-twice", "one-input-of-1.5m-summed-twice"],
)
def test_inputs_recording_more_rows_together_than_the_root_cap_still_compute(case):
    """The rows the input versions record price their reads and leave the row cap to the rows
    read, which these frames keep under it, as a derive computed before it priced them."""
    compare = {"as": "c", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    if case == "two-inputs-of-1.2m":
        definition = {
            "identity_version": 2,
            "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
            "steps": [compare],
        }
        versions, lines = {"a": _A, "b": _B}, {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
        source = _Stored(_KEN_UGA, None, rows={_A.version_id: 1_200_000, _B.version_id: 1_200_000})
    elif case == "one-input-of-1.5m-named-twice":
        definition = {
            "identity_version": 2,
            "inputs": {"a": _A.dataset_id, "b": _A.dataset_id},
            "steps": [compare],
        }
        versions, lines = {"a": _A, "b": _A}, {"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
        source = _Stored(_KEN_UGA, None, rows={_A.version_id: 1_500_000})
    else:
        definition, frame, index = _summed_by_level_and_slot()
        versions, lines = {"a": _A, "b": _A}, {"a": _SLOTTED, "b": _SLOTTED}
        source = _Stored({_A.version_id: frame}, index, rows={_A.version_id: 1_500_000})
    request = calculation_plan(definition, versions=versions, lines=lines)

    computed = compute_plan(request, source=source)

    assert computed.evaluation.frame.num_rows > 0


@pytest.mark.parametrize("recorded", [None, "profiled"])
def test_a_grouped_root_is_priced_as_a_fold(recorded: str | None):
    """Each root read through a groupby folds every recorded row before the first engine
    step, so its read is priced with a fold's bytes a row and a group's bytes for each group
    its version's stored profile bounds (`recorded_fold_groups`), one a row where the
    records bound none: a version with no manifest. The run's permit holds them."""
    rows = 100_000
    definition, frame, index = _summed_by_level_and_slot()
    manifest = (
        None
        if recorded is None
        else {
            "output_profile": _profile(within=False).to_json(),
            "trace": _counts([frame]),
        }
    )
    located: list[LocatedRoot] = []

    class Recording(_Stored):
        def locate(self, root: ResolvedRoot) -> LocatedRoot:
            located.append(super().locate(root))
            return located[-1]

    source = Recording({_A.version_id: frame}, index, rows={_A.version_id: rows}, manifest=manifest)
    request = calculation_plan(
        definition, versions={"a": _A, "b": _A}, lines={"a": _SLOTTED, "b": _SLOTTED}
    )
    held: list[Price] = []

    def permit(price: Price) -> nullcontext[None]:
        held.append(price)
        return nullcontext()

    compute_plan(request, source=source, permit=permit)

    # The profile's 2 StatVars, 3 providers, 4 recipients and 5 periods bound 120 groups.
    groups = 120 if recorded == "profiled" else rows
    fold = rows * ARROW_FOLD_BYTES_PER_ROW + groups * ARROW_FOLD_BYTES_PER_GROUP
    if recorded is None:
        # Nothing says that its rows are of one measure.
        fold += rows * pricing.MEASURE_COPY_BYTES_PER_ROW
        fold += groups * pricing.MEASURE_STACK_BYTES_PER_GROUP
    assert [root.rendering.get("groupby") is not None for root in located] == [True, True]
    assert [root.read_bytes for root in located] == [
        pricing.root_read_bytes(None, rows=rows) + fold
    ] * 2
    (price,) = held
    assert price.bytes > sum(root.read_bytes or 0 for root in located)


@pytest.mark.parametrize("unnamed", [True, False], ids=["unnamed", "opened"])
def test_a_total_over_unnamed_codes_counts_no_group_total_of_the_donors(monkeypatch, unnamed):
    """The read of a dataset that names no donor leaves the group totals out code by code, before
    it adds the codes. It keeps the one row of the code that the group alone reports, which the
    step leaves out beside the group's members, as it does each row of the group where the dataset
    opens its donors with their totals. The step names the group either way."""
    index = load_index(INDEX_FIXTURE)
    index.parties = get_index().parties
    donors = [("FRA", "11110"), ("DEU", "11110"), ("DAC", "11110"), ("FRA", "11120")]
    donors += [("DAC", "11120"), ("DAC", "15110")]
    rows = [
        _built(row)
        for row in _aid(
            [(*each, year) for each in donors for year in (2019, 2020)]
        ).table.to_pylist()
    ]
    for row in rows:
        if row["financingProvider"] == "country/DAC":
            row["financingProvider"] = _DAC
    frame = Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=rows)
    monkeypatch.setattr(stored_versions, "read_version_frame", lambda version, *, reads: frame)
    stated = {"identity_version": 2, "roles": {"recipient": ["country/KEN"]}}
    if not unnamed:
        stated |= {"open_roles": ["provider"], "party_totals": "kept"}
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id},
        "steps": [{**_by("period"), "operation": "sum", "allow_sparse": True}],
    }
    source = StoredVersions(
        stored_inputs=no_store(definitions={_A.dataset_id: stated}),
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=index,
    ).reading(definition)
    source.stored_inputs.versions[_A.version_id] = version_stand_in(  # ty: ignore[invalid-assignment]
        dataset_id=_A.dataset_id,
        version_id=_A.version_id,
        inputs={},
        facts=facts_of(
            coverage={"rows": frame.num_rows},
            dimensions=[{"name": "financingProvider", "count": 3}],
        ),
        manifest={"trace": _counts([frame])},
    )
    lines = {"a": base_lines(stated, between_parties=lambda _: True)}

    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=lines), source=source
    )

    found = {
        row["time_period"]: row["value"] for row in computed.evaluation.frame.table.to_pylist()
    }
    assert found == {"2019": 3.0, "2020": 3.0}
    left_out = parties_left_out(computed.evaluation.steps)
    assert {party for each in left_out for party in each.parties} == {_DAC}
    assert [(cut.rows, cut.parties) for cut in source.run.cuts.values()] == (
        [(4, (_DAC,))] if unnamed else []
    )


def test_the_kind_of_a_party_is_looked_up_once_for_all_its_rows_of_a_year(monkeypatch):
    asked: list[tuple[str, str]] = []

    def kind(field, ref, *, role, parties, period, provenance):
        asked.append((ref, period))
        return "group" if ref == "africa" else None

    monkeypatch.setattr(step_columns, "row_party_cell", kind)
    index = load_index(INDEX_FIXTURE)
    index.parties = current_release().views.code_index.parties
    rows = [
        (f"dcid:SV{each}", place, year, 1.0, "OECD_DAC2A", "USD")
        for each in range(3)
        for year in ("2019", "2020")
        for place in ("country/KEN", "africa")
    ]
    frame = frame_of_rows(
        ("stat_var", "financingRecipient", "time_period", "value", "provenance", "unit"), rows
    )

    found = step_columns.with_step_columns(
        frame,
        columns={"party_kind"},
        code_index=index,
        enrichment=cast(Any, None),
        deadline=None,
        temporary={},
        alone={},
    ).table

    kinds = found.select(["financingRecipient", "financingRecipient_party_kind"]).to_pylist()
    assert Counter(tuple(row.values()) for row in kinds) == {
        ("country/KEN", UNTYPED): 6,
        ("africa", "group"): 6,
    }
    assert sorted(asked) == sorted(
        (place, year) for place in ("country/KEN", "africa") for year in ("2019", "2020")
    )
