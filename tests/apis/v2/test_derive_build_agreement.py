"""Route 5 refuses a derive exactly when every build of it refuses, whatever the data: each
step shape gets route 5's verdict (`derive._check_steps`) beside the build's, from its compiler
and engine (`tree.calculation_plan`, `compute_plan`) over frames stated by hand. A shape
route 5 stores computes, or meets a refusal that depends on the data, as a `join` keyed beyond
`by` over an input whose extra key holds two members."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.definition.lines import Lines, tree_lines
from dfo_analysis_engine.kernel.memberships import Memberships, PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds.base_definitions import base_lines
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    calculation_plan,
    refuse_added_wholes,
)
from dfo_apis.datasets.execution import step_refusals
from dfo_apis.datasets.execution.v2_jobs import step_refused_problem
from dfo_apis.v2 import derive
from dfo_apis.v2.edit_checks import check_buildable
from dfo_apis.v2.problems import ProblemError
from tests.apis.datasets._cell_rules import CellRules
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_tree import (
    _built,
    _Frames,
    _over_base,
    _recorded,
    _yearly,
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_VERSIONS = {
    name: InputVersion(dataset_id=f"spec_{letter * 32}", version_id=f"cv_{letter * 32}")
    for name, letter in (
        ("a", "a"),
        ("b", "b"),
        ("s", "c"),
        ("t", "d"),
        ("g", "e"),
        ("p", "f"),
        ("h", "0"),
        ("k", "1"),
    )
}
_BY_RECIPIENT = Lines(keys=frozenset({"recipient"}), base=True)
_BY_RECIPIENT_AND_SECTOR = Lines(keys=frozenset({"recipient", "sector"}), base=True)
_LINES = {
    "a": _BY_RECIPIENT,
    "b": _BY_RECIPIENT,
    "s": _BY_RECIPIENT_AND_SECTOR,
    "t": _BY_RECIPIENT_AND_SECTOR,
    "g": Lines(keys=frozenset(), columns=frozenset({"recipient"}), base=True),
    "k": Lines(keys=frozenset(), columns=frozenset({"recipient"}), base=True),
    "h": Lines(keys=frozenset(), columns=frozenset({"place"}), base=True),
    "p": Lines(keys=frozenset({"place"}), base=True),
}
_RECIPIENTS = ("country/KEN", "country/UGA")


def _flat(stat_var: str, years: range) -> object:
    return frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [(stat_var, code, str(year), float(year), "USD") for code in _RECIPIENTS for year in years],
    )


def _by_sector(stat_var: str, sectors: tuple[str, ...]) -> object:
    return frame_of_rows(
        ("stat_var", "recipient", "sector", "time_period", "value", "unit"),
        [
            (stat_var, code, sector, str(year), 1.0, "USD")
            for code in _RECIPIENTS
            for sector in sectors
            for year in range(2016, 2021)
        ],
    )


def _one_line(role: str, codes: tuple[str, ...]) -> object:
    """One row of 5,000 in 2020 for each of `codes` in the column `role`."""
    return frame_of_rows(
        ("stat_var", role, "time_period", "value", "unit"),
        [("dcid:G", code, "2020", 5000.0, "USD") for code in codes],
    )


_FRAMES = {
    _VERSIONS["a"].version_id: _flat("dcid:A", range(2016, 2024)),
    _VERSIONS["b"].version_id: _flat("dcid:B", range(2016, 2021)),
    _VERSIONS["s"].version_id: _by_sector("dcid:S", ("sector/110", "sector/120")),
    _VERSIONS["t"].version_id: _by_sector("dcid:T", ("sector/110",)),
    # A group's total, whose one recipient is the group, and a measure of each place.
    _VERSIONS["g"].version_id: _one_line("recipient", ("africa",)),
    _VERSIONS["k"].version_id: _one_line("recipient", ("africa",)),
    _VERSIONS["p"].version_id: _one_line("place", _RECIPIENTS),
    _VERSIONS["h"].version_id: _one_line("place", _RECIPIENTS[:1]),
}


def _rank(period: object) -> dict:
    return {"as": "r", "op": "rank", "input": "a", "by": "value", "period": period}


def _filter(where: dict) -> dict:
    return {"as": "f", "op": "filter", "input": "a", "where": where}


def _join(left: str, right: str) -> dict:
    return {"as": "j", "op": "join", "input": left, "of": right, "by": "recipient"}


def _share(of: str, source: str = "a", by: object = "recipient", **stated: str) -> dict:
    step = {"as": "q", "op": "share", "input": source, "of": of, "operation": "quotient"}
    return {**step, "by": by, **stated}


def _compare(source: str, of: str, **stated: object) -> dict:
    return {"as": "c", "op": "compare", "input": source, "of": of, **stated}


_SELF = {"as": "q", "op": "share", "input": "s", "of": "s"}


def _over(step: dict, source: str) -> dict:
    return {**step, "input": source}


def _total(**stated: object) -> dict:
    return {"as": "m", "op": "aggregate", "input": "a", "by": "recipient", **stated}


_KENYA_OUT = {"leave_out": [{"column": "recipient", "values": ["country/KEN"]}]}


def _positions() -> dict:
    return {**_rank("all"), "per_period": True, "limit": "all", "output": "position"}


def _kept_years(source: str) -> dict:
    return _over(_filter({"column": "period", "comparison": ">=", "value": 2018}), source)


def _change(operation: str, source: str) -> dict:
    period = {"from": 2018, "to": 2020}
    return {"as": "c", "op": "growth", "input": source, "operation": operation, "period": period}


# Each shape: its steps, the pointer route 5 refuses them at (`None` where it stores them), and,
# for a shape route 5 stores, the engine code its build refuses with (`None` where it computes).
# The build refuses every shape route 5 refuses.
_SHAPES = [
    pytest.param([_rank({"last": 3})], None, None, id="rank-last-3"),
    pytest.param([_rank("all")], None, None, id="rank-every-year"),
    pytest.param([_rank({"from": 2017, "to": "latest"})], None, None, id="rank-from-a-year"),
    pytest.param([_total(period="all"), _over(_rank("latest"), "m")], None, None, id="rank-totals"),
    pytest.param([_positions(), _change("difference", "r")], None, None, id="growth-of-positions"),
    pytest.param(
        [_positions(), _change("relative", "r")],
        "/derive/steps/1/input",
        None,
        id="relative-growth-of-positions",
    ),
    pytest.param(
        [_positions(), _kept_years("r"), {**_rank(2020), "input": "f", "as": "q"}],
        "/derive/steps/2/input",
        None,
        id="rank-of-positions",
    ),
    pytest.param(
        [_positions(), _share("r", by="recipient", match="keyed")],
        "/derive/steps/1/of",
        None,
        id="share-in-positions",
    ),
    pytest.param(
        [_positions(), _over(_total(), "r")],
        "/derive/steps/1/input",
        None,
        id="sum-of-positions",
    ),
    pytest.param(
        [_positions(), _compare("r", "a", operation="sum")],
        "/derive/steps/1/input",
        None,
        id="sum-of-positions-and-amounts",
    ),
    pytest.param(
        [_share("b", operation="share", match="keyed"), _over(_total(period="all"), "q")],
        "/derive/steps/1/input",
        None,
        id="sum-of-a-share-over-years",
    ),
    pytest.param(
        [_share("b", operation="share", match="keyed"), _over(_rank("all"), "q")],
        "/derive/steps/1/input",
        None,
        id="rank-by-the-sum-of-a-share",
    ),
    pytest.param(
        [_share("b", operation="share", match="keyed"), {**_over(_total(), "q"), "by": "period"}],
        "/derive/steps/1/input",
        None,
        id="sum-of-shares-of-each-member",
    ),
    pytest.param(
        [_share("b", match="keyed"), {**_over(_total(), "q"), "by": "period"}],
        "/derive/steps/1/input",
        None,
        id="sum-of-a-quotient-over-members",
    ),
    pytest.param(
        [_share("b", match="keyed"), _compare("q", "q", operation="sum")],
        "/derive/steps/1/input",
        None,
        id="sum-of-two-quotients",
    ),
    pytest.param(
        [_change("relative", "a"), _share("c", operation="share", match="keyed")],
        "/derive/steps/1/of",
        None,
        id="share-in-a-relative-growth",
    ),
    pytest.param(
        [
            _change("relative", "t"),
            {**_over(_total(operation="mean"), "c"), "as": "each"},
            {**_over(_total(period="all"), "each"), "by": []},
        ],
        "/derive/steps/2/input",
        None,
        id="sum-of-relative-growths-of-one-span",
    ),
    # Each change has one row, of the same span, so no line of the total adds two periods.
    pytest.param(
        [
            _share("t", "t", ["sector", "recipient"], operation="share", match="pooled"),
            _change("difference", "q"),
            {**_over(_total(operation="mean"), "c"), "as": "each"},
            {**_over(_total(period="all"), "each"), "by": []},
        ],
        None,
        None,
        id="sum-of-changes-in-shares-of-one-span",
    ),
    pytest.param(
        [
            _change("relative", "a"),
            {**_change("relative", "b"), "as": "d"},
            {**_compare("c", "d", operation="sum"), "as": "e"},
        ],
        "/derive/steps/2/input",
        None,
        id="sum-of-two-relative-growths",
    ),
    pytest.param(
        [
            _change("relative", "s"),
            {**_share("c", "c", "sector", operation="share", match="pooled")},
        ],
        "/derive/steps/1/input",
        None,
        id="pooled-share-of-relative-growths",
    ),
    pytest.param(
        [_positions(), _over(_total(operation="mean"), "r")], None, None, id="mean-of-positions"
    ),
    pytest.param(
        [_total(period="all"), _change("difference", "m")],
        "/derive/steps/1/input",
        None,
        id="growth-of-totals-over-every-year",
    ),
    pytest.param(
        [_total(period="all", operation="max"), _change("difference", "m")],
        "/derive/steps/1/input",
        None,
        id="growth-of-the-largest-of-every-year",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">", "value": {"latest": -2}})],
        None,
        None,
        id="filter-the-last-years",
    ),
    pytest.param(
        [_rank({"last": 20000})], "/derive/steps/0/period", None, id="rank-last-past-bound"
    ),
    pytest.param(
        [_rank({"latest": -20000})], "/derive/steps/0/period", None, id="latest-past-bound"
    ),
    pytest.param(
        [_filter({"column": "recipient", "in": ["country/KEN"]})], None, None, id="filter-role-in"
    ),
    pytest.param(
        [_filter({"column": "recipient", "comparison": "=", "value": "country/KEN"})],
        "/derive/steps/0/where",
        None,
        id="filter-role-compared",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": "2018-01-01/2019-01-01x"})],
        "/derive/steps/0/where",
        None,
        id="filter-period-string-past-bound",
    ),
    pytest.param(
        [_filter({"column": "recipient", "in": ["x" * 501]})],
        "/derive/steps/0/where",
        None,
        id="filter-code-past-bound",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": 2018})],
        None,
        None,
        id="filter-period-year",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": ">=", "value": 15})],
        "/derive/steps/0/where",
        None,
        id="filter-period-not-a-year",
    ),
    pytest.param(
        [_filter({"column": "period", "comparison": "<", "value": 2018.5})],
        None,
        None,
        id="filter-period-fraction-as-its-whole-year",
    ),
    pytest.param(
        [_filter({"column": "value", "comparison": ">", "value": 2000})],
        None,
        None,
        id="filter-value",
    ),
    pytest.param(
        [_filter({"column": "value", "comparison": ">", "value": "2000"})],
        "/derive/steps/0/where",
        None,
        id="filter-value-text",
    ),
    pytest.param([_join("a", "b")], None, None, id="join-by-every-key"),
    pytest.param([_join("t", "b")], None, None, id="join-key-beyond-by-one-member"),
    pytest.param([_join("s", "b")], None, "role_ambiguous", id="join-key-beyond-by-two-members"),
    pytest.param([_join("a", "a")], "/derive/steps/0/of", None, id="join-with-itself"),
    pytest.param(
        [{**_join("a", "p"), "by": {"recipient": "place"}}], None, None, id="join-by-a-map"
    ),
    pytest.param(
        [{**_join("s", "t"), "by": ["sector", "recipient"]}], None, None, id="join-by-two-columns"
    ),
    pytest.param(
        [{**_join("a", "p"), "by": {"place": "recipient"}}],
        "/derive/steps/0/by",
        None,
        id="join-by-a-map-the-wrong-way-round",
    ),
    pytest.param(
        [_compare("a", "p", by={"recipient": "place"})], None, None, id="compare-by-a-map"
    ),
    pytest.param(
        [_compare("g", "k", by="recipient")], None, None, id="compare-by-a-column-of-one-member"
    ),
]


def _route_5(
    steps: list[dict], lines: dict[str, Lines] = _LINES, at_one_date: Collection[str] = ()
) -> tuple[ProblemError | None, dict]:
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in _VERSIONS.items()},
        "steps": steps,
    }
    try:
        _, canonical = derive._canonical(definition, pointer="/derive")
    except ProblemError as problem:
        # The build reads the definition as posted, with the defaults canonical form adds.
        for step in steps:
            if step["op"] == "rank":
                step.setdefault("order", "desc")
                step.setdefault("limit", 10)
        return problem, definition
    document = json.loads(canonical)
    try:
        derive._check_steps(
            document,
            lines,
            posted=steps,
            pointer="/derive",
            restored=False,
            code_index=lambda: load_index(INDEX_FIXTURE),
            at_one_date=lambda: at_one_date,
        )
    except ProblemError as problem:
        return problem, document
    return None, document


# A derived build gives memberships. No frame here has a group of parties or overlapping places.
_UNCHECKED = Memberships(
    parties=lambda _ref: None,
    places=lambda _refs: (),
    party=lambda *_: PartyCells(),
    series=None,
    single=lambda _role, _ref: False,
    inside=lambda _role, _ref, _total: False,
    check=False,
)


class _Asked(CellRules, _Frames):
    """The frames of a build whose variables are in no code index, so no two are two measures."""

    units_as_stated = False
    is_ratio = StoredVersions.is_ratio


def _build(
    document: dict, lines: dict[str, Lines] = _LINES, frames: dict[str, object] = _FRAMES
) -> AnalysisRefused | None:
    try:
        refuse_added_wholes(document, lines=lines)
        request = calculation_plan(document, versions=_VERSIONS, lines=lines)
        compute_plan(request, source=_Asked(frames), memberships=_UNCHECKED)
    except AnalysisRefused as refused:
        return refused
    return None


@pytest.mark.parametrize(("steps", "pointer", "build_refusal"), _SHAPES)
def test_route_5_refuses_a_derive_exactly_when_every_build_of_it_refuses(
    steps, pointer, build_refusal
):
    problem, document = _route_5(steps)
    refused = _build(document)

    assert (None if problem is None else problem.pointer) == pointer
    if problem is not None:
        assert refused is not None
    else:
        assert (None if refused is None else refused.code.value) == build_refusal


@pytest.mark.parametrize(
    ("step", "match", "value"),
    [
        pytest.param(_share("b"), "keyed", 1.0, id="of-keyed-by-the-column"),
        pytest.param(_share("a", match="pooled"), "pooled", 0.5, id="pooled-stated"),
        pytest.param(
            _share("g", match="pooled"), "pooled", 2020 / 5000, id="one-member-pooled-stated"
        ),
        pytest.param(_share("h", "g"), "pooled", 1.0, id="one-line-of-one-line"),
        pytest.param(_share("a", "s", "sector"), "pooled", 2 / 4040, id="of-keys-the-input-has"),
        pytest.param(
            _share("p", match="pooled"), "pooled", 2020 / 10000, id="another-key-pooled-stated"
        ),
        pytest.param(
            _share("p", by={"recipient": "place"}), "keyed", 2020 / 5000, id="another-key-mapped"
        ),
        pytest.param(
            _share("a", "s", ["sector", "recipient"], match="pooled"),
            "pooled",
            1 / 4040,
            id="two-columns-pooled-stated",
        ),
        pytest.param(_share("t", "s", ["sector", "recipient"]), "keyed", 1.0, id="two-columns"),
    ],
)
def test_a_share_divides_each_line_by_the_total_its_match_names(step, match, value):
    problem, document = _route_5([step])

    assert problem is None
    assert document["steps"][0]["match"] == match
    request = calculation_plan(document, versions=_VERSIONS, lines=_LINES)
    rows = compute_plan(request, source=_Frames(_FRAMES)).evaluation.frame.table.to_pylist()
    in_2020 = [row["value"] for row in rows if row["time_period"] == "2020"]
    assert in_2020
    assert in_2020 == [pytest.approx(value)] * len(in_2020)


@pytest.mark.parametrize(
    ("steps", "pooled"),
    [
        pytest.param([_share("a")], "recipient", id="by-every-column"),
        pytest.param([_share("a", match="keyed")], "recipient", id="keyed-stated"),
        pytest.param([_share("a", operation="share")], "recipient", id="in-per-cent"),
        pytest.param([_share("s", "s", "sector")], "sector", id="by-one-of-two"),
        pytest.param([_total(), _share("m")], "recipient", id="of-its-own-sum"),
        pytest.param([_SELF], ["recipient", "sector"], id="by-nothing"),
        pytest.param([{**_SELF, "input": "g", "of": "g"}], None, id="one-line"),
    ],
)
def test_a_share_of_an_amount_in_itself_is_refused_with_the_share_of_the_total(steps, pooled):
    problem, _ = _route_5(steps)

    assert problem is not None
    assert (problem.code, problem.cause) == ("derive_step_invalid", "share_of_itself")
    assert problem.pointer == f"/derive/steps/{len(steps) - 1}/of"
    if pooled is None:
        assert problem.next_requests is None
        return
    assert problem.next_requests is not None
    [request] = problem.next_requests
    assert (request["href"], request["body"].keys()) == ("/v2/datasets", {"derive"})
    stored, document = _route_5(request["body"]["derive"]["steps"])
    assert stored is None
    assert (document["steps"][-1]["by"], document["steps"][-1]["match"]) == (pooled, "pooled")


@pytest.mark.parametrize("operation", ["difference", "sum"])
def test_a_compare_of_an_amount_with_itself_is_refused(operation):
    problem, _ = _route_5([_compare("a", "a", operation=operation)])

    assert problem is not None
    assert (problem.code, problem.pointer) == ("request_invalid", "/derive/steps/0/of")


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(_share("p"), id="of-keyed-by-another-column"),
        pytest.param(_share("g"), id="of-one-member-of-the-column"),
        pytest.param(_share("h"), id="of-one-member-of-another-column"),
        pytest.param(_share("p", match="keyed"), id="keyed-without-the-column"),
        pytest.param(_share("a", "s", ["sector", "recipient"]), id="of-keyed-by-one-of-two"),
    ],
)
def test_a_share_whose_lines_leave_two_readings_is_refused(step):
    problem, _ = _route_5([step])

    assert problem is not None
    assert (problem.code, problem.cause) == (
        "derive_step_invalid",
        "share_of_key_unknown",
    )
    assert problem.pointer == "/derive/steps/0/of"


@pytest.mark.parametrize(
    ("step", "code", "cause", "member"),
    [
        pytest.param(
            _share("p", by={"recipient": "place"}, match="pooled"),
            "request_invalid",
            None,
            "match",
            id="a-map-pooled",
        ),
        pytest.param(
            _share("b", by={"recipient": "place"}),
            "derive_step_invalid",
            "share_of_key_unknown",
            "by",
            id="a-map-to-a-column-of-lacks",
        ),
        pytest.param(
            {**_join("a", "b"), "by": ["recipient", "recipient"]},
            "request_invalid",
            None,
            "by",
            id="a-repeated-column",
        ),
        pytest.param(
            {**_join("a", "b"), "by": ["recipient", "period"]},
            "request_invalid",
            None,
            "by",
            id="period",
        ),
        pytest.param(
            {**_join("a", "b"), "by": []}, "request_invalid", None, "by", id="an-empty-list"
        ),
        pytest.param(
            _compare("s", "p", by={"recipient": "place"}),
            "derive_step_invalid",
            "role_ambiguous",
            "by",
            id="a-compare-that-leaves-a-key-out",
        ),
        pytest.param(
            _compare("a", "p"),
            "derive_step_invalid",
            "role_ambiguous",
            "of",
            id="a-compare-of-other-keys",
        ),
        *(
            pytest.param({**_rank("all"), **stated}, "request_invalid", None, member, id=name)
            for name, stated, member in (
                ("no-limit-by-name", {"limit": "none"}, "limit"),
                ("a-span-with-no-end", {"period": {"from": 2015}}, "period"),
                ("a-span-backwards", {"period": {"from": 2016, "to": 2015}}, "period"),
                ("an-operation-over-one-year", {"period": 2020, "operation": "mean"}, "operation"),
                ("each-of-one-year", {"period": 2020, "per_period": True}, "period"),
                ("each-with-an-operation", {"per_period": True, "operation": "max"}, "operation"),
                ("each-with-no-limit", {"per_period": True, "limit": "all"}, "limit"),
                ("positions-of-totals", {"limit": "all", "output": "position"}, "output"),
                ("within-every-key", {"partition_by": "recipient"}, "partition_by"),
                ("within-a-year", {"partition_by": "period"}, "partition_by"),
            )
        ),
        pytest.param(
            {**_rank("all"), "partition_by": "sector"},
            "derive_step_invalid",
            "role_ambiguous",
            "partition_by",
            id="within-a-column-the-input-lacks",
        ),
        *(
            pytest.param({**_total(), **stated}, "request_invalid", None, member, id=name)
            for name, stated, member in (
                ("no-column", {"by": []}, "by"),
                ("every-year-by-year", {"by": ["period"], "period": "all"}, "by"),
                ("a-span-of-years", {"period": {"from": 2015, "to": 2020}}, "period"),
                ("a-mean-that-leaves-out", {"operation": "mean", **_KENYA_OUT}, "leave_out"),
                (
                    "a-period-left-out",
                    {"leave_out": [{"column": "period", "values": ["2020"]}]},
                    "leave_out",
                ),
            )
        ),
        pytest.param(
            {**_total(by=["period"]), "leave_out": [{"column": "sector", "values": ["x"]}]},
            "derive_step_invalid",
            "role_ambiguous",
            "leave_out",
            id="left-out-of-a-column-the-input-lacks",
        ),
        pytest.param(
            _filter({"column": "value", "comparison": ">", "value": {"latest": -1}}),
            "request_invalid",
            None,
            "where/value",
            id="a-value-counted-from-the-latest-period",
        ),
    ],
)
def test_a_member_that_fits_no_other_is_refused_where_it_stands(step, code, cause, member):
    problem, _ = _route_5([step])

    assert problem is not None
    assert (problem.code, problem.cause, problem.pointer) == (
        code,
        cause,
        f"/derive/steps/0/{member}",
    )


def test_a_leave_out_has_one_form_with_each_column_and_member_once():
    def stated(*entries: tuple[str, list[str]]) -> dict:
        leave_out = [{"column": column, "values": values} for column, values in entries]
        return {**_total(by=["period"]), "input": "s", "leave_out": leave_out}

    problem, document = _route_5(
        [
            stated(
                ("sector", ["sector/110"]),
                ("recipient", ["country/UGA", "country/KEN"]),
                ("recipient", ["dcid:country/KEN"]),
            )
        ]
    )

    assert problem is None
    assert document["steps"][0]["leave_out"] == [
        {"column": "recipient", "values": ["country/KEN", "country/UGA"]},
        {"column": "sector", "values": ["sector/110"]},
    ]
    assert _route_5([stated()])[1] == _route_5([{**_total(by=["period"]), "input": "s"}])[1]


def test_a_sum_by_a_column_and_the_change_over_it_leave_members_of_the_column_out():
    problem, document = _route_5([_total(**_KENYA_OUT), _change("relative", "m")])

    assert problem is None
    assert document["steps"][0]["leave_out"] == _KENYA_OUT["leave_out"]


@pytest.mark.parametrize("listed", [True, False], ids=["its-id", "its-number"])
def test_a_code_to_leave_out_is_named_by_its_id(listed):
    lines = Lines(keys=frozenset({"recipient"}), base=True, codes=frozenset({"crsPurpose"}))
    code = load_index(INDEX_FIXTURE).codes_by_system["crsPurpose"][0].dcid
    left_out = [{"column": "crsPurpose", "values": [code if listed else "110"]}]

    index = load_index(INDEX_FIXTURE)
    # The check of a code reads no graph.
    runtime: Any = SimpleNamespace(
        request_scope=nullcontext,
        definition_deps=lambda: SimpleNamespace(code_index=index, graph=None),
        settings=SimpleNamespace(definition_timeout_seconds=30.0),
    )

    problem, document = _route_5([_total(leave_out=left_out)], {"a": lines})

    assert problem is None
    if listed:
        derive._check_members(runtime, document["steps"], pointer="/derive")
        return
    with pytest.raises(ProblemError) as refused:
        derive._check_members(runtime, document["steps"], pointer="/derive")
    problem = refused.value
    assert (problem.code, problem.cause) == ("derive_step_invalid", "left_out_member_absent")
    assert problem.pointer == "/derive/steps/0/leave_out"


def test_an_aggregate_over_a_span_names_the_filter_that_gives_it():
    years = {"from": 2019, "to": 2020}
    refused, _ = _route_5([_total(period=years)])
    where = {"column": "period", "comparison": ">=", "value": 2019}
    stored, _ = _route_5([_filter(where), _over(_total(period="all"), "f")])

    assert refused is not None
    assert "filter step on period" in refused.detail
    assert stored is None


@pytest.mark.parametrize("by", ["recipient", ["recipient"], {"recipient": "recipient"}])
def test_a_compare_by_every_key_both_sides_share_is_stored_with_no_by(by):
    assert _route_5([_compare("a", "b", by=by)])[1] == _route_5([_compare("a", "b")])[1]


def test_the_steps_after_a_map_name_its_columns_as_the_input_does():
    kept = {"column": "recipient", "in": ["country/KEN"]}
    steps = [
        _compare("a", "p", by={"recipient": "place"}),
        {"as": "f", "op": "filter", "input": "c", "where": kept},
    ]

    problem, document = _route_5(steps)

    assert problem is None
    request = calculation_plan(document, versions=_VERSIONS, lines=_LINES)
    [row] = compute_plan(request, source=_Frames(_FRAMES)).evaluation.frame.table.to_pylist()
    assert (row["recipient"], row["value"]) == ("country/KEN", 2020.0 - 5000.0)


_CRS = "provenance/OECDCreditorReportingSystem"
_COMMITMENTS = {
    "family": f"{_CRS}@FinancialObligation|amount|measuredValue|Nominal|",
    "shape": {
        "measure": "amount",
        "population_type": "FinancialObligation",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
}
_GDP = {
    "family": "@EconomicActivity|amount|measuredValue|Nominal|",
    "shape": {**_COMMITMENTS["shape"], "population_type": "EconomicActivity"},
}
_PEOPLE = {
    "family": "@Person|count|measuredValue||",
    "shape": {"measure": "count", "population_type": "Person", "stat_type": "measuredValue"},
}
# A statistical variable the code index observes between parties.
_BETWEEN = "Amount_BetweenParties"
_PURPOSES = {"crsPurpose": {"set": ["CRSPurposeCode120", "CRSPurposeCode130"]}}


@pytest.mark.parametrize(
    ("definition", "word", "is_column"),
    [
        pytest.param(_GDP, "place", True, id="place-unnamed"),
        pytest.param({"shape": {"variable": "Count_Person"}}, "place", True, id="place-variable"),
        pytest.param(
            {"shape": {"variable": _BETWEEN}}, "place", False, id="place-of-a-party-variable"
        ),
        pytest.param(_COMMITMENTS, "place", False, id="place-of-a-flow"),
        pytest.param(_PEOPLE, "place", True, id="place-of-a-family-of-both-kinds"),
        pytest.param(
            {**_PEOPLE, "facets": {"provenance": "provenance/OECDDAC1"}},
            "place",
            False,
            id="place-of-its-party-dataset",
        ),
        pytest.param(_COMMITMENTS, "provider", False, id="provider-unnamed"),
        pytest.param(
            {**_COMMITMENTS, "open_roles": ["provider"]}, "provider", True, id="provider-open"
        ),
        pytest.param(_COMMITMENTS, "recipient", False, id="recipient-unnamed"),
        pytest.param(
            {**_COMMITMENTS, "open_roles": ["recipient"]}, "recipient", True, id="recipient-open"
        ),
        pytest.param(_COMMITMENTS, "crsPurpose", False, id="code-column-unnamed"),
        pytest.param(
            {**_COMMITMENTS, "shape": {**_COMMITMENTS["shape"], "slots": _PURPOSES}},
            "crsPurpose",
            True,
            id="code-column-set",
        ),
    ],
)
def test_a_role_is_a_column_of_route_5_exactly_where_the_build_has_it(definition, word, is_column):
    """The frame of a base definition stated by hand: a column for the word where the build
    gives one, else the one total the definition asks for."""
    held = base_lines(
        {"identity_version": 2, "window": {"kind": "all"}, **definition},
        between_parties=lambda variable: variable == _BETWEEN,
    )
    lines = {**_LINES, "a": held}
    column = f"stat_var_{word}" if word in held.slots else word
    frame = _one_line(column if is_column else "other", _RECIPIENTS)
    frames = {**_FRAMES, _VERSIONS["a"].version_id: frame}

    problem, document = _route_5([_share("a", "a", word, match="pooled")], lines)

    assert (problem is None) == is_column
    assert (_build(document, lines, frames) is None) == is_column


@pytest.mark.parametrize(
    ("definition", "unstated"),
    [
        ({"roles": {"recipient": ["country/KEN"]}}, {"provider"}),
        ({"open_roles": ["provider"]}, {"recipient"}),
        ({}, {"provider", "recipient"}),
        ({"open_roles": ["provider"], "roles": {"recipient": ["country/KEN"]}}, set()),
        ({"roles": {"place": ["country/KEN"]}}, set()),
        ({**_PEOPLE}, set()),
    ],
    ids=["provider", "recipient", "both", "neither", "a-place", "every-place"],
)
def test_a_step_that_names_a_party_the_input_leaves_unstated_is_told_to_open_it(
    definition, unstated
):
    held = base_lines(
        {"identity_version": 2, "window": {"kind": "all"}, **_COMMITMENTS, **definition},
        between_parties=lambda variable: variable == _BETWEEN,
    )
    assert held.unstated == unstated

    for word in ("provider", "recipient"):
        problem, _ = _route_5([_share("a", "a", word, match="keyed")], {**_LINES, "a": held})

        assert isinstance(problem, derive._PartyUnstated) == (word in unstated)

        by_class = _of("x", "aggregate", "a", by=f"{word}_party_class")
        problem, _ = _route_5([by_class], {**_LINES, "a": held})

        assert isinstance(problem, derive._PartyUnstated) == (word in unstated)
        assert problem is None or word in unstated or word not in held.names


def _of(name: str, op: str, source: str, **stated: object) -> dict:
    return {"as": name, "op": op, "input": source, **stated}


_KENYA = {
    "identity_version": 2,
    "window": {"kind": "all"},
    "roles": {"provider": "country/DEU", "recipient": "country/KEN"},
    **_COMMITMENTS,
}
_MODALITY = "crsCooperationModality"


def _lines_of(definition: dict) -> Lines:
    return base_lines(definition, between_parties=lambda _: False)


@pytest.mark.parametrize(
    ("step", "cause", "pointer", "says"),
    [
        (
            _of("x", "filter", "a", where={"column": "provider_party_class", "in": ["public"]}),
            "filter_predicate_type_mismatch",
            "/where/in",
            "official, private, residual",
        ),
        (
            {**_rank(2022), "partition_by": ["provider_party_class"]},
            "role_ambiguous",
            "/partition_by",
            "An aggregate step over a by provider_party_class",
        ),
        (
            _of("x", "aggregate", "a", by="provider_party_kind"),
            "role_ambiguous",
            "/by",
            "has no column provider_party_kind",
        ),
    ],
    ids=["a-class-there-is-none-of", "within-a-class", "a-kind"],
)
def test_a_class_of_party_is_named_by_an_aggregate_or_a_filter_alone(step, cause, pointer, says):
    problem, _ = _route_5([step], {**_LINES, "a": _lines_of(_KENYA)})

    assert problem is not None
    assert (problem.cause, problem.pointer) == (cause, f"/derive/steps/0{pointer}")
    assert says in str(problem.detail)


def _by_code(source: str, by: str = "crsPurpose") -> dict:
    return _of("each", "aggregate", source, by=[by, "provider", "recipient"])


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(
            _of("x", "filter", "a", where={"column": "crsPurpose", "in": ["CRSPurposeCode12220"]}),
            id="filter",
        ),
        pytest.param(_share("a", "a", "crsPurpose", match="pooled"), id="share"),
        pytest.param({**_rank(2022), "partition_by": ["crsPurpose"]}, id="rank"),
        pytest.param(_of("j", "aggregate", "x", by="crsPurpose"), id="aggregate-over-a-step"),
    ],
)
def test_only_an_aggregate_over_the_dataset_names_a_code_column_it_leaves_out(step):
    """Each other step names the aggregate to add, which is stored and computes."""
    lines = {**_LINES, "a": _lines_of(_KENYA)}
    first = {"column": "provider", "in": ["country/DEU"]}
    under = [_of("x", "filter", "a", where=first)] if step["input"] == "x" else []

    problem, _ = _route_5([*under, step], lines)

    assert problem is not None
    assert "Add an aggregate step directly over that dataset by crsPurpose" in str(problem.detail)

    over = {side: "each" for side in ("input", "of") if side in step}
    problem, document = _route_5([_by_code("a"), {**step, **over}], lines)

    assert problem is None
    assert _over_base(_recorded(), load_index(INDEX_FIXTURE), *document["steps"], lines=lines["a"])


@pytest.mark.parametrize(
    ("definition", "column"),
    [
        pytest.param(_KENYA, _MODALITY, id="some-variables-lack-it"),
        pytest.param(
            {**_KENYA, "facets": {"provenance": "provenance/ONEBilateralAndImputedMultilateral"}},
            "crsTypeOfFinance",
            id="a-dataset-of-the-composite-lacks-it",
        ),
    ],
)
def test_a_code_column_whose_codes_some_variables_lack_is_a_line_for_each_code_of_a_set(
    definition, column
):
    steps = [_of("each", "aggregate", "a", by=column)]

    problem, _ = _route_5(steps, {**_LINES, "a": _lines_of(definition)})

    assert problem is not None
    assert f"Set shape.slots.{column} of that dataset to a set of codes" in str(problem.detail)

    index, table = load_index(INDEX_FIXTURE), _recorded().table
    stated = {
        ref: index.statvar_by_dcid(ref.removeprefix("dcid:")).constraint_properties.get(column)
        for ref in table.column("stat_var").unique().to_pylist()
    }
    codes = sorted({code for code in stated.values() if code})[:2]
    kept = [_built(row) for row in table.to_pylist() if stated[row["stat_var"]] in codes]
    slots = {column: {"set": codes}}
    lines = _lines_of({**definition, "shape": {**definition["shape"], "slots": slots}})
    problem, document = _route_5(steps, {**_LINES, "a": lines})
    assert problem is None
    frame = Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=kept)
    rows = _over_base(frame, index, *document["steps"], lines=lines)
    expected = Counter()
    for row in kept:
        expected[stated[row["stat_var"]]] += row["value"]
    found = Counter()
    for row in rows:
        found[row[f"stat_var_{column}"].removeprefix("dcid:")] += row["value"]
    assert len(codes) == 2 and found == pytest.approx(expected)


def test_a_code_column_not_declared_summable_is_read_from_a_set_of_its_codes():
    """A dataset that leaves the column out has no line for each code, and one of a set has."""
    definition = {
        **_KENYA,
        "family": "provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
        "shape": {**_COMMITMENTS["shape"], "population_type": "FinancialFlow"},
    }

    def lines_with(binding: object) -> Lines:
        slots = {"dac2aAidType": binding}
        return _lines_of({**definition, "shape": {**definition["shape"], "slots": slots}})

    problem, _ = _route_5(
        [_of("each", "aggregate", "a", by="dac2aAidType")], {**_LINES, "a": _lines_of(definition)}
    )

    assert problem is not None
    assert "Set shape.slots.dac2aAidType" in str(problem.detail)
    ref = "dcid:Amount_FinancialFlow_{}_Disbursement_DAC2aAidType206_Nominal"
    frame = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": ref.format("Net"),
                "financingProvider": "country/DEU",
                "time_period": "2020",
                "value": 3.0,
                "unit": "CurrencyUSD",
            }
        ],
    )
    index, steps = load_index(INDEX_FIXTURE), [_of("each", "aggregate", "a", by=["period"])]
    one = lines_with("DAC2aAidType206")
    problem, document = _route_5(steps, {**_LINES, "a": one})
    assert problem is None
    [row] = _over_base(frame, index, *document["steps"], lines=one)
    assert row["value"] == 3.0
    several = lines_with({"set": ["DAC2aAidType206", "DAC2aAidType106"]})
    by_code = [_of("each", "aggregate", "a", by=["dac2aAidType", "period"])]
    problem, document = _route_5(by_code, {**_LINES, "a": several})
    assert problem is None
    [row] = _over_base(frame, index, *document["steps"], lines=several)
    assert (row["stat_var_dac2aAidType"], row["value"]) == ("DAC2aAidType206", 3.0)


def test_a_column_a_definition_states_as_open_is_one_it_leaves_out():
    """A definition restored from version 1 states each open column as a slot with no code."""
    slots = {"crsPurpose": None, _MODALITY: None}
    stated = {**_KENYA, "shape": {**_KENYA["shape"], "slots": slots}}

    assert _lines_of(stated).codes == _lines_of(_KENYA).codes
    assert _route_5([_by_code("a")], {**_LINES, "a": _lines_of(stated)})[0] is None


def test_a_definition_with_no_family_leaves_out_the_columns_of_the_families_with_its_slots():
    """Debt and headline aid share the measure of aid by sector, and have no sector."""
    shape = {**_KENYA["shape"], "population_type": "FinancialFlow"}
    open_shape = {key: value for key, value in _KENYA.items() if key != "family"}

    codes = {
        name: _lines_of({**open_shape, "shape": {**shape, "slots": slots}}).codes
        for name, slots in {"none": {}, "purpose": {"crsPurpose": None}}.items()
    }

    assert codes == {
        "none": frozenset(),
        "purpose": {"crsPurpose", "crsTypeOfFinance", "crsTypeOfFlow"},
    }


@pytest.mark.parametrize(
    ("column", "edit"),
    [("crsPurpose", "aggregate step directly over it"), (_MODALITY, f"shape.slots.{_MODALITY}")],
)
def test_an_open_code_column_is_refused_with_the_edit_that_gives_its_lines(column, edit):
    canonical = json.dumps({**_KENYA, "open_roles": [column]}).encode()

    with pytest.raises(ProblemError) as refused:
        check_buildable(canonical, pointer=lambda member: f"/{member}")

    assert edit in str(refused.value.detail)


_CODES = load_index(INDEX_FIXTURE)


def _bound_to(*codes: str, column: str = "crsPurpose") -> Lines:
    """The lines of Germany's aid to Kenya with `column` bound to `codes`."""
    binding = codes[0] if len(codes) == 1 else {"set": [*codes]}
    return _lines_of({**_KENYA, "shape": {**_KENYA["shape"], "slots": {column: binding}}})


def _purpose(row: dict) -> str:
    row = _CODES.statvar_by_dcid(row["stat_var"].removeprefix("dcid:"))
    return row.constraint_properties["crsPurpose"]


_LOAN = (
    "dcid:Amount_FinancialObligation_Commitment_CRSTypeOfFlow21_CRSTypeOfFinance421"
    "_CRSPurposeCode{}_Nominal"
)
"""The commitments of a measure whose index has a variable on education itself."""


def _held(code: str) -> list[dict]:
    """The recorded rows of `code` and those below it, which a dataset bound to it has."""
    under = _CODES.expansion(code)
    return [_built(row) for row in _recorded().table.to_pylist() if _purpose(row) in under]


def _framed(rows: list[dict]) -> Frame:
    return Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=rows)


def _level(depth: int, column: str = "crsPurpose") -> dict:
    return {"role": column, "level": depth}


@pytest.mark.parametrize(
    ("by", "codes"),
    [
        (_level(1), {"110"}),
        (_level(2), {"111", "112", "113", "114"}),
        ("crsPurpose", None),
    ],
    ids=["its-own-level", "the-level-below", "each-code"],
)
def test_a_dataset_bound_to_one_code_gives_the_lines_below_it(by, codes):
    lines, held = _bound_to("CRSPurposeCode110"), _held("CRSPurposeCode110")
    problem, document = _route_5([_of("each", "aggregate", "a", by=[by])], {**_LINES, "a": lines})

    assert problem is None
    rows = _over_base(_framed(held), _CODES, *document["steps"], lines=lines)
    expected = {*map(_purpose, held)} if codes is None else {f"CRSPurposeCode{c}" for c in codes}
    assert {row["stat_var_crsPurpose"].removeprefix("dcid:") for row in rows} == expected
    assert _yearly(rows) == pytest.approx(_yearly(held))


@pytest.mark.parametrize("by", [_level(2), "crsPurpose"], ids=["a-level-below", "each-code"])
def test_amounts_recorded_on_the_bound_code_itself_are_a_line_of_their_own(by):
    lines, model = _bound_to("CRSPurposeCode110"), _held("CRSPurposeCode110")[0]
    amounts = {"110": 7.0, "11220": 20.0, "11330": 30.0}
    held = [
        {**model, "stat_var": _LOAN.format(code), "value": value} for code, value in amounts.items()
    ]
    _, document = _route_5([_of("each", "aggregate", "a", by=[by])], {**_LINES, "a": lines})

    rows = _over_base(_framed(held), _CODES, *document["steps"], lines=lines)

    under = ("112", "113") if isinstance(by, dict) else ("11220", "11330")
    assert {row["stat_var_crsPurpose"].removeprefix("dcid:"): row["value"] for row in rows} == {
        "CRSPurposeCode110": 7.0,
        **{f"CRSPurposeCode{code}": value for code, value in zip(under, (20.0, 30.0), strict=True)},
    }


@pytest.mark.parametrize(
    ("bound", "level", "whole"),
    [
        (["CRSPurposeCode110"], 0, "Send level 1 or 2 or 3,"),
        (["CRSPurposeCode11220"], 2, "Send level 3,"),
        (["CRSPurposeCode110", "CRSPurposeCode12220"], 1, "Send level 3,"),
        (["CRSPurposeCode110", "CRSPurposeCode120"], 0, "Send level 1 or 2 or 3,"),
        (["CRSPurposeCode110", "CRSPurposeCode11220"], 2, None),
        (["CRSPurposeCode110", "CRSPurposeCode12220"], 3, None),
    ],
)
def test_a_level_above_a_bound_code_is_refused_unless_the_dataset_holds_the_whole_code(
    bound, level, whole
):
    steps = [_of("each", "aggregate", "a", by=[_level(level)])]

    problem, _ = _route_5(steps, {**_LINES, "a": _bound_to(*bound)})

    if whole is None:
        assert problem is None
        return
    assert problem is not None
    assert (problem.code, problem.pointer) == ("rollup_not_summable", "/derive/steps/0/by/0")
    assert whole in str(problem.detail)


@pytest.mark.parametrize(
    ("binding", "held", "broken_down"),
    [
        ("CRSPurposeCode110", {"CRSPurposeCode110"}, True),
        ({"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}, {"110", "120"}, True),
        ({"exact": "CRSPurposeCode110"}, None, False),
        ({"absent": True}, None, False),
    ],
    ids=["a-code", "a-set", "a-code-without-those-below", "no-code"],
)
@pytest.mark.parametrize("by", ["crsPurpose", _level(2)], ids=["each-code", "a-level"])
def test_a_column_is_broken_down_only_where_the_dataset_holds_the_codes_below(
    binding, held, broken_down, by
):
    lines = _lines_of(
        {
            "identity_version": 2,
            "window": {"kind": "all"},
            "shape": {**_COMMITMENTS["shape"], "slots": {"crsPurpose": binding}},
        }
    )

    problem, _ = _route_5([_of("each", "aggregate", "a", by=by)], {**_LINES, "a": lines})

    codes = {f"CRSPurposeCode{code.removeprefix('CRSPurposeCode')}" for code in held or ()}
    assert dict(lines.bound) == ({"crsPurpose": codes} if held else {})
    assert (problem is None) == broken_down
    if problem is not None:
        # No edit is offered that would break the code down.
        assert "has no column crsPurpose" in str(problem.detail)
        assert "Add an aggregate step" not in str(problem.detail)


@pytest.mark.parametrize("column", ["dac1AidType", "dac2aAidType"])
def test_a_bound_code_column_that_does_not_add_up_is_refused_in_words_of_its_own(column):
    code = next(row.dcid for row in _CODES.codes if row.code_system == column)

    problem, _ = _route_5(
        [_of("each", "aggregate", "a", by=column)],
        {**_LINES, "a": _bound_to(code, column=column)},
    )

    assert problem is not None
    assert f"binds {column} to one code" in str(problem.detail)
    assert "leaves" not in str(problem.detail)


def test_a_filter_on_a_bound_code_column_is_told_of_the_aggregate():
    where = {"column": "crsPurpose", "in": ["CRSPurposeCode11220"]}

    problem, _ = _route_5(
        [_of("x", "filter", "a", where=where)], {**_LINES, "a": _bound_to("CRSPurposeCode110")}
    )

    assert "binds crsPurpose to one code. Add an aggregate step" in str(problem.detail)


@pytest.mark.parametrize("steps", [shape.values[0] for shape in _SHAPES if shape.values[1] is None])
def test_no_accepted_derive_changes_its_definition_with_a_bound_code_column(steps):
    """The canonical definition is what its id is made from."""
    codes, bound = frozenset({"crsPurpose"}), {"crsPurpose": frozenset({"CRSPurposeCode110"})}
    lines = {
        name: replace(held, codes=held.codes | codes, bound=bound) for name, held in _LINES.items()
    }

    accepted = _route_5(deepcopy(steps))

    assert accepted[0] is None
    assert _route_5(deepcopy(steps), lines) == accepted


def _measured(stat_var: str, role: str, rows: list[tuple[str, str, float]], unit: str) -> object:
    return frame_of_rows(
        ("stat_var", role, "time_period", "value", "unit"),
        [(stat_var, code, year, value, unit) for code, year, value in rows],
    )


def _without(year: int, source: str) -> dict:
    where = {"column": "period", "comparison": "!=", "value": year}
    return _of(f"{source}_kept", "filter", source, where=where)


_ELSEWHERE = {"p": _one_line("place", ("country/GHA", "country/TZA"))}
_NONE_IN_2020 = {
    "b": _measured(
        "dcid:B", "recipient", [("country/KEN", "2019", 2.0), ("country/KEN", "2020", 0.0)], "USD"
    )
}
_PEOPLE = {"p": _measured("dcid:P", "place", [("country/KEN", "2020", 10.0)], "Person")}
_HUGE = {
    name: _measured(
        f"dcid:{name}",
        "recipient",
        [("country/KEN", "2020", 1.7e308), ("country/UGA", "2020", 1.0)],
        "USD",
    )
    for name in ("a", "b")
}
_PER_HEAD = _share("p", by={"recipient": "place"})
_JOINED = _of("j", "join", "a", of="b", by="recipient")

# Each refusal of a share, a compare or a join that names an edit of the steps: the refused steps,
# the code of a build's refusal (`None` for route 5's), the words that name the edit, the steps
# after it, and the frames other than `_FRAMES`.
_EDITS = [
    pytest.param(
        [_share("p")], None, 'match "pooled"', [_share("p", match="pooled")], {}, id="share-pooled"
    ),
    pytest.param(
        [_share("p")],
        None,
        "a by that maps",
        [_share("p", by={"recipient": "place"})],
        {},
        id="share-by-a-map",
    ),
    pytest.param(
        [_share("p")],
        None,
        "an of with a line for each recipient",
        [_share("b")],
        {},
        id="share-of",
    ),
    pytest.param(
        [_share("b", by={"recipient": "place"})],
        None,
        "Its columns: recipient",
        [_share("b", by={"recipient": "recipient"})],
        {},
        id="share-by-a-column-of-has",
    ),
    pytest.param(
        [_share("p", by={"recipient": "place"}, match="pooled")],
        None,
        "it is keyed",
        [_share("p", by={"recipient": "place"}, match="keyed")],
        {},
        id="share-by-a-map-is-keyed",
    ),
    pytest.param(
        [_compare("a", "p")],
        None,
        "a by that maps each key column",
        [_compare("a", "p", by={"recipient": "place"})],
        {},
        id="compare-by-a-map",
    ),
    pytest.param(
        [_compare("s", "a")],
        None,
        "an aggregate step over s by recipient",
        [_of("each", "aggregate", "s", by="recipient"), _compare("each", "a")],
        {},
        id="compare-with-fewer-columns",
    ),
    pytest.param(
        [_compare("p", "s", by={"place": "recipient"})],
        None,
        "an aggregate step over s that keeps 1 of its key columns",
        [
            _of("each", "aggregate", "s", by="recipient"),
            _compare("p", "each", by={"place": "recipient"}),
        ],
        {},
        id="compare-with-fewer-columns-of-other-names",
    ),
    pytest.param(
        [_compare("a", "g")],
        None,
        "an aggregate step over a by period alone",
        [_of("all", "aggregate", "a", by="period"), _compare("all", "g")],
        {},
        id="compare-with-one-line",
    ),
    pytest.param(
        [_join("a", "a")], None, "two different inputs", [_join("a", "b")], {}, id="join-itself"
    ),
    pytest.param(
        [_join("a", "p")],
        None,
        "Its columns: place",
        [{**_join("a", "p"), "by": {"recipient": "place"}}],
        {},
        id="join-by-a-column-of-has",
    ),
    *(
        pytest.param(
            [_share("p", by={"recipient": "place"}, operation=operation)],
            code,
            "set by to the input's columns alone",
            [_share("p", match="pooled", operation=operation)],
            _ELSEWHERE,
            id=f"{operation}-by-a-map-matches-nothing",
        )
        for operation, code in (
            ("share", RefusalCode.SHARE_OF_KEY_UNMATCHED),
            ("quotient", RefusalCode.QUOTIENT_OF_NO_KEY_MATCHED),
        )
    ),
    pytest.param(
        [_share("b", match="keyed")],
        RefusalCode.QUOTIENT_OF_NO_KEY_MATCHED,
        "or set match to pooled",
        [_share("b", match="pooled")],
        {"b": _one_line("recipient", ("country/GHA",))},
        id="share-matches-nothing",
    ),
    pytest.param(
        [_share("b", operation="share")],
        RefusalCode.SHARE_OF_ZERO_DENOMINATOR,
        "a filter step that leaves that period out of both sides",
        [
            _without(2020, "a"),
            _without(2020, "b"),
            _share("b_kept", "a_kept", operation="share"),
        ],
        _NONE_IN_2020,
        id="share-of-zero",
    ),
    pytest.param(
        [_PER_HEAD, {**_PER_HEAD, "as": "r"}, _compare("q", "r", operation="sum")],
        RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED,
        "Add up each measure first, then divide the sums",
        [
            _compare("a", "b", operation="sum"),
            _share("p", "c", by={"recipient": "place"}),
        ],
        _PEOPLE,
        id="sum-of-ratios",
    ),
    pytest.param(
        [_PER_HEAD, {**_share("b", "q"), "as": "r"}],
        RefusalCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED,
        "Divide the figures the ratio was made from",
        [_share("b")],
        _PEOPLE,
        id="ratio-of-a-ratio",
    ),
    pytest.param(
        [_PER_HEAD, _over(_rank("all"), "q")],
        RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED,
        "or set the step's operation to mean",
        [_PER_HEAD, {**_over(_rank("all"), "q"), "operation": "mean"}],
        _PEOPLE,
        id="rank-by-a-sum-of-ratios",
    ),
    pytest.param(
        [_rank({"from": 2030, "to": "latest"})],
        RefusalCode.OP_SPEC_INVALID,
        "Choose an earlier from",
        [_rank({"from": 2020, "to": "latest"})],
        {},
        id="rank-from-a-year-to-come",
    ),
    pytest.param(
        [{**_total(period="all"), "by": []}, _over(_rank("latest"), "m")],
        None,
        "a step that keeps a column besides period",
        [_total(period="all"), _over(_rank("latest"), "m")],
        {},
        id="rank-of-one-line",
    ),
    pytest.param(
        [{**_over(_rank("all"), "s"), "partition_by": ["recipient", "sector"]}],
        None,
        "Leave out the column to rank",
        [{**_over(_rank("all"), "s"), "partition_by": ["recipient"]}],
        {},
        id="rank-within-every-column",
    ),
    pytest.param(
        [_compare("a", "b", operation="sum")],
        RefusalCode.NON_FINITE_RESULT,
        "a filter step that leaves those rows out",
        [
            *(
                _of(
                    f"{name}_kept",
                    "filter",
                    name,
                    where={"column": "value", "comparison": "<", "value": 1e300},
                )
                for name in ("a", "b")
            ),
            _compare("a_kept", "b_kept", operation="sum"),
        ],
        _HUGE,
        id="sum-too-large",
    ),
    pytest.param(
        [_join("s", "b")],
        RefusalCode.ROLE_AMBIGUOUS,
        "an aggregate step before it",
        [_of("each", "aggregate", "s", by="recipient"), _join("each", "b")],
        {},
        id="join-of-several-rows",
    ),
    pytest.param(
        [_join("a", "b")],
        RefusalCode.JOIN_OUTPUT_COLLISION,
        "Join two different variables",
        [{**_join("a", "p"), "by": {"recipient": "place"}}],
        {"b": _flat("dcid:A", range(2016, 2021))},
        id="join-of-one-variable",
    ),
    pytest.param(
        [_JOINED, _share("a", "j")],
        RefusalCode.STAT_VAR_UNRESOLVED,
        "read an input of a join step in place of the join",
        [_share("a", "b")],
        {},
        id="share-of-a-join",
    ),
]
# The codes whose words name another input or an edit of an input's definition, and those no
# share, compare or join refuses with.
_NO_EDIT_OF_A_TWO_SIDED_STEP = {
    RefusalCode.UNIT_HETEROGENEOUS,
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH,
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND,
    RefusalCode.FACET_HETEROGENEOUS,
    RefusalCode.CROSS_FRAME_FACET_MISMATCH,
    RefusalCode.COMPARISON_PERIODS_DISJOINT,
    RefusalCode.SHARE_OF_GRAIN_MISMATCH,
    RefusalCode.COMPARE_NO_KEY_MATCHED,
    RefusalCode.SUM_OF_NO_KEY_MATCHED,
    RefusalCode.QUOTIENT_OF_ZERO_DENOMINATOR,
    RefusalCode.LEFT_OUT_MEMBER_ABSENT,
    RefusalCode.LEFT_OUT_GROUP_WITHOUT_MEMBERS,
    RefusalCode.LEFT_OUT_MEMBER_HELD,
    RefusalCode.JOIN_NO_COMMON_KEY_COLUMNS,
    RefusalCode.COVERAGE_INSUFFICIENT,
    RefusalCode.GROWTH_GAP_YEAR,
    RefusalCode.MIXED_TIME_GRAIN,
    RefusalCode.FILTER_PREDICATE_TYPE_MISMATCH,
    RefusalCode.FILTER_UNIT_CONVERSION_UNSUPPORTED,
    RefusalCode.DERIVED_INPUT_ORDINAL,
    RefusalCode.DERIVED_INPUT_UNUSABLE,
    RefusalCode.ROLLING_ANCHOR_UNRESOLVED,
    RefusalCode.ROLLING_GRAIN_UNSUPPORTED,
    RefusalCode.ROLLING_POPULATIONS_DIFFER,
    RefusalCode.BREAKDOWN_LABEL_AMBIGUOUS,
}


@pytest.mark.parametrize(("steps", "code", "words", "edited", "frames"), _EDITS)
def test_the_edit_a_two_sided_refusal_names_is_stored_and_computes(
    steps, code, words, edited, frames
):
    held = {**_FRAMES, **{_VERSIONS[name].version_id: frame for name, frame in frames.items()}}
    problem, document = _route_5(steps)
    if code is None:
        assert problem is not None
        detail = problem.detail
    else:
        refused = _build(document, frames=held)
        assert refused is not None and refused.code is code
        detail = step_refusals.step_refusal_detail(refused, document, lines=_LINES)
        if problem is not None:
            assert problem.cause == code.value
            assert words in problem.detail
    # The words tie the edit below to the text a caller reads.
    assert words in detail

    problem, document = _route_5(edited)

    assert problem is None
    assert _build(document, frames=held) is None


def test_every_detail_of_a_refused_step_has_its_edit_checked():
    checked = {case.values[1] for case in _EDITS} - {None}
    assert checked | _NO_EDIT_OF_A_TWO_SIDED_STEP == set(step_refusals._DETAILS)
    assert not checked & _NO_EDIT_OF_A_TWO_SIDED_STEP


@pytest.mark.parametrize("of", ["g", "h"])
def test_a_share_is_told_of_a_map_only_where_the_of_input_has_a_column_for_it(of):
    problem, _ = _route_5([_share(of)])

    assert problem is not None and problem.detail is not None
    assert ("maps" in problem.detail) == (of == "h")


def _amounts(stat_var: str, by_year: dict[int, tuple[float, float]]) -> object:
    """An amount of each recipient a year."""
    return frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [
            (stat_var, code, str(year), value, "USD")
            for year, values in by_year.items()
            for code, value in zip(_RECIPIENTS, values, strict=True)
        ],
    )


# The first year of the whole has no part, and no year of the two has one ratio.
_PARTS = {
    **_FRAMES,
    _VERSIONS["a"].version_id: _amounts("dcid:A", {2019: (1.0, 4.0), 2020: (90.0, 10.0)}),
    _VERSIONS["b"].version_id: _amounts(
        "dcid:B", {2018: (500.0, 500.0), 2019: (10.0, 10.0), 2020: (380.0, 500.0)}
    ),
}
_PART = _share("b", operation="share", match="pooled")
_ALL_YEARS = _over(_total(period="all"), "q")
_KEPT = _over(_filter({"column": "period", "comparison": ">=", "value": 2019}), "q")
_POOLED = {"country/KEN": 91 / 900 * 100, "country/UGA": 14 / 900 * 100}


def _values(steps: list[dict], source: _Frames, checks: Memberships | None) -> dict[str, float]:
    """The value of each recipient, by the last of `steps` over `source`."""
    _, document = _route_5(steps)
    request = calculation_plan(document, versions=_VERSIONS, lines=_LINES)
    frame = compute_plan(request, source=source, memberships=checks).evaluation.frame
    return {row["recipient"]: row["value"] for row in frame.table.to_pylist()}


def _refused_sum(steps: list[dict], at_one_date: Collection[str] = ()) -> dict:
    """The problem that a build of `steps` over `_PARTS` stores, which route 5 refuses them with, but
    for the request that needs the years of the rows."""
    problem, document = _route_5(steps, at_one_date=at_one_date)
    refused = _build(document, frames=_PARTS)
    assert refused is not None
    stored = step_refused_problem(
        refused,
        definition=document,
        lines=_LINES,
        labels=lambda _: {},
        at_one_date=at_one_date,
    )
    assert problem is not None
    assert (problem.code, problem.cause) == (stored["code"], stored["cause"])
    assert problem.detail == stored["detail"].removesuffix(" The request in next divides the sums.")
    return stored


@pytest.mark.parametrize(
    ("steps", "totals"),
    [
        pytest.param([_PART, _ALL_YEARS], _POOLED, id="aggregate"),
        pytest.param([_PART, _KEPT, _over(_ALL_YEARS, "f")], _POOLED, id="through-a-filter"),
        pytest.param([_PART, _over(_rank("all"), "q")], _POOLED, id="rank"),
        pytest.param([_PART, _over(_rank({"last": 2}), "q")], _POOLED, id="rank-of-the-last-years"),
        pytest.param(
            [{**_PART, "match": "keyed"}, _ALL_YEARS],
            {"country/KEN": 91 / 390 * 100, "country/UGA": 14 / 510 * 100},
            id="each-by-its-own",
        ),
        pytest.param(
            [{**_PART, "operation": "quotient"}, _ALL_YEARS],
            {name: share / 100 for name, share in _POOLED.items()},
            id="quotient",
        ),
    ],
)
def test_a_ratio_added_over_years_is_refused_with_the_ratio_of_the_totals(steps, totals):
    problem = _refused_sum(steps)

    assert problem["code"] == "derive_step_invalid"
    assert problem["cause"] == RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value
    (request,) = problem["next"]
    settled = request["body"]["derive"]
    assert settled["inputs"].keys() == {"a", "b"}
    assert settled["steps"][-1]["as"] == steps[-1]["as"]
    assert _values(settled["steps"], _Asked(_PARTS), _UNCHECKED) == pytest.approx(totals)


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                {**_over(_rank("all"), "q"), "per_period": True, "limit": 2},
                _over(_ALL_YEARS, "r"),
            ],
            id="through-a-rank",
        ),
        pytest.param(
            [
                _over(_filter({"column": "value", "comparison": ">", "value": 1}), "q"),
                _over(_ALL_YEARS, "f"),
            ],
            id="through-a-filter-on-the-ratio",
        ),
        pytest.param([{**_ALL_YEARS, **_KENYA_OUT}], id="members-left-out"),
    ],
)
def test_a_ratio_chosen_among_others_is_refused_with_no_request(steps):
    problem = _refused_sum([_PART, *steps])

    assert problem["code"] == "derive_step_invalid"
    assert problem["cause"] == RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value
    assert "next" not in problem


def test_a_ratio_of_amounts_held_at_one_date_is_refused_with_no_sum_of_their_years():
    problem = _refused_sum([_PART, _ALL_YEARS], at_one_date={"b"})

    assert "next" not in problem
    assert "Read one year" in problem["detail"]


@pytest.mark.parametrize(
    ("step", "years"),
    [
        (_rank({"from": 2030, "to": "latest"}), {"from": "2030", "to": "2023"}),
        ({**_change("relative", "a"), "period": {"from": 2023, "to": "latest"}}, {"from": "2023"}),
    ],
    ids=["rank", "growth"],
)
def test_a_period_that_ends_before_it_starts_is_refused_with_its_years(step, years):
    problem, document = _route_5([step])
    refused = _build(document)
    assert problem is None and refused is not None

    stored = step_refused_problem(refused, definition=document, lines=_LINES, labels=lambda _: {})

    assert stored["cause"] == "period_ends_before_it_starts"
    assert stored["params"] == {"step": step["as"], "to": "2023", **years}


def test_an_input_is_held_at_one_date_by_what_a_stored_calculation_reads():
    def version(version_id: str, *variables: str, **inputs: str) -> SimpleNamespace:
        trace = {"resolved_stat_vars": [{"ref": f"dcid:{each}"} for each in variables]}
        return version_stand_in(version_id=version_id, inputs=inputs, manifest={"trace": trace})

    stored = (
        version(_VERSIONS["a"].version_id, "worldBank/NY_GDP_MKTP_CD"),
        version(_VERSIONS["b"].version_id, under="debt"),
        version("debt", "worldBank/DT_DOD_DECT_CD"),
    )
    rows = {each.version_id: each for each in stored}
    stored_inputs = StoredInputs(
        store=cast(Any, None), code_index=load_index(INDEX_FIXTURE), versions=cast(Any, rows)
    )
    versions = {name: _VERSIONS[name] for name in ("a", "b")}

    assert stored_inputs.held_at_one_date(versions) == {"b"}


def test_a_per_cent_that_an_input_holds_is_not_added_over_years():
    per_cent = frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [("dcid:A", "country/KEN", str(year), 10.0, "Percent") for year in (2019, 2020)],
    )
    _, document = _route_5([_total(period="all")])

    refused = _build(document, frames={**_FRAMES, _VERSIONS["a"].version_id: per_cent})

    assert refused is not None
    assert refused.code is RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_PART, {**_over(_total(), "q"), "by": "period"}], id="recipients-of-a-year"),
        *(
            pytest.param([_PART, {**_ALL_YEARS, "operation": operation}], id=operation)
            for operation in ("mean", "max", "min")
        ),
        pytest.param([_PART, {**_over(_rank("all"), "q"), "operation": "mean"}], id="rank-by-mean"),
        pytest.param(
            [
                _PART,
                _over(_filter({"column": "period", "comparison": "=", "value": 2020}), "q"),
                _over(_ALL_YEARS, "f"),
            ],
            id="one-year",
        ),
    ],
)
def test_ratios_of_one_year_add_up_and_those_of_several_have_a_mean(steps):
    problem, document = _route_5(steps)

    assert problem is None
    assert _build(document, frames=_PARTS) is None


_EACH = _share("b", operation="share", match="keyed")
_BY_YEAR = {**_over(_total(), "q"), "by": "period"}


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_change("relative", "a"), _over(_BY_YEAR, "c")], id="relative-growths"),
        pytest.param([_EACH, _BY_YEAR], id="keyed-share"),
        pytest.param([_EACH, {**_BY_YEAR, **_KENYA_OUT}], id="members-left-out"),
        pytest.param([_EACH, _KEPT, _over(_BY_YEAR, "f")], id="through-a-filter"),
    ],
)
def test_ratios_of_different_wholes_are_refused_with_no_request_that_gives_other_rows(steps):
    """A keyed share leaves out a recipient that one side lacks, and a total of each side has it."""
    problem, document = _route_5(steps)
    refused = _build(document)
    assert problem is not None and refused is not None

    stored = step_refused_problem(refused, definition=document, lines=_LINES, labels=lambda _: {})

    assert problem.code == stored["code"] == "derive_step_invalid"
    assert problem.cause == stored["cause"] == RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value
    assert problem.detail == stored["detail"]
    assert problem.next_requests is None and "next" not in stored


def _each_added(first: list[dict], second: list[dict], *, since: str | None) -> list[dict]:
    """The sum of the last of `first` and of `second` by year, each cut to some years before or after
    its own sum, as `since` says."""
    steps = [*first, *second]
    sides = []
    for source in (first[-1]["as"], second[-1]["as"]):
        years, total = f"{source}_years", f"{source}_total"
        if since == "before":
            steps.append({**_kept_years(source), "as": years})
            source = years
        steps.append({**_over(_total(by="period"), source), "as": total})
        if since == "after":
            steps.append({**_kept_years(total), "as": years})
            total = years
        sides.append(total)
    return [*steps, _compare(*sides, operation="sum")]


def _part(name: str, source: str, of: str, member: str | None = None) -> list[dict]:
    """The share `name` of `source`, or of its recipient `member`, in all of `of`."""
    kept = {**_filter({"column": "recipient", "in": [member]}), "as": f"{name}_of"}
    share = {**_share(of, source, operation="share", match="pooled"), "as": name}
    return [share] if member is None else [_over(kept, source), _over(share, kept["as"])]


def _aid_for(purpose: object, **stated: object) -> Lines:
    slots = {} if purpose is None else {"crsPurpose": purpose}
    shape = {**_COMMITMENTS["shape"], "slots": slots}
    window = {"kind": "all"}
    return _lines_of({"identity_version": 2, "window": window, "shape": shape, **stated})


_ONE_WHOLE_EACH = {
    **_LINES,
    "g": replace(_LINES["g"], members={"recipient": "africa"}),
    "k": replace(_LINES["k"], members={"recipient": "asia"}),
}
_HEALTH, _EDUCATION = "CRSPurposeCode12220", "CRSPurposeCode11220"
_OF_PURPOSES = {
    **_LINES,
    "a": _aid_for(_HEALTH, open_roles=["recipient"]),
    "b": _aid_for({"exact": _EDUCATION}, open_roles=["recipient"]),
    "g": _aid_for(_HEALTH),
    "k": _aid_for({"set": [_EDUCATION]}),
    "h": _aid_for(None),
}


@pytest.mark.parametrize("since", [None, "before", "after"])
@pytest.mark.parametrize(
    ("first", "second", "lines", "refused"),
    [
        pytest.param(
            _part("x", "a", "g", "country/KEN"),
            _part("y", "a", "g", "country/UGA"),
            _ONE_WHOLE_EACH,
            False,
            id="two-recipients-in-africa",
        ),
        pytest.param(
            _part("x", "a", "g", "country/KEN"),
            _part("y", "a", "k", "country/KEN"),
            _ONE_WHOLE_EACH,
            True,
            id="one-recipient-in-africa-and-in-asia",
        ),
        pytest.param(
            _part("x", "a", "g"),
            _part("y", "b", "k"),
            _OF_PURPOSES,
            True,
            id="health-in-health-and-education-in-education",
        ),
        pytest.param(
            _part("x", "a", "h"),
            _part("y", "b", "h"),
            _OF_PURPOSES,
            False,
            id="health-and-education-in-all-aid",
        ),
    ],
)
def test_shares_add_up_where_they_are_of_one_whole_whatever_is_cut(
    first, second, lines, refused, since
):
    problem, document = _route_5(_each_added(first, second, since=since), lines)

    assert (problem is not None) is refused
    if problem is not None:
        assert problem.cause == RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value
    if lines is _ONE_WHOLE_EACH:
        assert (_build(document, lines) is not None) is refused


def test_shares_of_one_recipient_in_two_wholes_are_not_matched_and_added():
    parts = [*_part("x", "a", "g", "country/KEN"), *_part("y", "a", "k", "country/KEN")]
    problem, _ = _route_5([*parts, _compare("x", "y", operation="sum")], _ONE_WHOLE_EACH)

    assert problem is not None
    assert problem.cause == RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value


def test_shares_of_each_purpose_in_its_own_whole_do_not_add_up():
    """A sum of health aid by the purposes under it has a row for each, and no one purpose."""
    lines = {**_LINES, "a": _aid_for(_HEALTH), "b": _aid_for(_HEALTH)}
    by_purpose = [
        {**_total(by="crsPurpose"), "as": name, "input": name.removeprefix("each_")}
        for name in ("each_a", "each_b")
    ]
    share = _share("each_b", "each_a", "crsPurpose", operation="share", match="keyed")

    problem, _ = _route_5([*by_purpose, share, _BY_YEAR], lines)

    assert problem is not None
    assert problem.pointer == "/derive/steps/3/input"


_PER_CENT = {
    **_FRAMES,
    **{
        _VERSIONS[name].version_id: _measured(
            f"dcid:{name}",
            "recipient",
            [(code, year, 40.0) for code in _RECIPIENTS for year in ("2018", "2019", "2020")],
            "Percent",
        )
        for name in ("a", "b")
    },
}
_IN_KENYA = {"column": "recipient", "in": ["country/KEN"]}
_KENYA_ONLY = _filter(_IN_KENYA)
_IN_UGANDA = {**_filter({**_IN_KENYA, "in": ["country/UGA"]}), "as": "u"}


@pytest.mark.parametrize(
    ("steps", "refused"),
    [
        pytest.param([_total(by="period")], True, id="sum-over-recipients"),
        pytest.param([_share("b", operation="share", match="pooled")], True, id="pooled-share"),
        pytest.param(
            [
                _KENYA_ONLY,
                _IN_UGANDA,
                {**_total(by="period"), "input": "f", "as": "one"},
                {**_total(by="period"), "input": "u", "as": "other"},
                _compare("one", "other", operation="sum"),
            ],
            True,
            id="sum-of-two-recipients",
        ),
        pytest.param([_compare("a", "b", operation="sum")], False, id="sum-of-two-variables"),
        pytest.param([_KENYA_ONLY, _over(_total(by="period"), "f")], False, id="one-recipient"),
        pytest.param([_compare("a", "b", operation="difference")], False, id="difference"),
        pytest.param([_rank("latest")], False, id="rank"),
        *(
            pytest.param([_total(by="period", operation=operation)], False, id=operation)
            for operation in ("mean", "max", "min")
        ),
    ],
)
def test_a_published_ratio_adds_up_within_one_recipient_alone(steps, refused):
    """The version says that its rows are ratios, so a build alone knows it."""
    of_ratios = {name: replace(_LINES[name], wholes={"recipient": None}) for name in ("a", "b")}
    problem, document = _route_5(steps)
    assert problem is None

    of_unknown = _build(document, frames=_PER_CENT)
    built = _build(document, lines={**_LINES, **of_ratios}, frames=_PER_CENT)

    assert (built is not None) is refused
    if built is not None:
        assert built.code is RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED
        assert "of_several_wholes" in built.refusal.fix
        assert of_unknown is None or of_unknown.refusal != built.refusal


def test_a_source_that_names_no_ratios_adds_the_years_of_a_share():
    added = _values([_PART, _ALL_YEARS], _Frames(_PARTS), None)

    assert added["country/KEN"] == pytest.approx((1 / 20 + 90 / 880) * 100)


_AID_LINES = _lines_of(
    {
        **_KENYA,
        "roles": {"provider": "country/DEU", "recipient": ["country/KEN", "country/UGA"]},
    }
)
_ONE_YEAR = replace(_AID_LINES, one_period=True)
_RANK = {"by": "value", "order": "desc", "limit": "all"}
_POSITIONS = {**_RANK, "period": "all", "per_period": True, "output": "position"}


@pytest.mark.parametrize(
    ("steps", "values", "one_period", "one_member"),
    [
        ([_of("s", "filter", "a", where=_IN_KENYA)], "figures", False, {"recipient"}),
        (
            [_of("s", "filter", "a", where={**_IN_KENYA, "in": ["country/KEN", "country/UGA"]})],
            "figures",
            False,
            set(),
        ),
        (
            [_of("s", "filter", "a", where={"column": "period", "comparison": "=", "value": 2020})],
            "figures",
            True,
            set(),
        ),
        (
            [
                _of(
                    "s",
                    "filter",
                    "a",
                    where={"column": "period", "comparison": ">=", "value": 2020},
                )
            ],
            "figures",
            False,
            set(),
        ),
        (
            [_of("s", "aggregate", "a", by=["provider", "recipient"], operation="sum")],
            "figures",
            False,
            {"provider"},
        ),
        (
            [_of("s", "aggregate", "a", by=["recipient"], operation="sum", period="all")],
            "figures",
            True,
            set(),
        ),
        ([_of("s", "rank", "a", **_RANK, period="latest")], "figures", True, set()),
        ([_of("s", "rank", "a", **_POSITIONS)], "positions", False, set()),
        (
            [
                _of("p", "rank", "a", **_POSITIONS),
                _of("s", "growth", "p", operation="difference", period={"from": 2010, "to": 2020}),
            ],
            "position_changes",
            True,
            set(),
        ),
        (
            [
                _of("p", "rank", "a", **_POSITIONS),
                _of("s", "compare", "p", of="p", operation="difference"),
            ],
            "position_changes",
            False,
            set(),
        ),
        ([_of("s", "compare", "a", of="one", operation="sum")], "figures", True, set()),
        (
            [_of("s", "share", "a", of="one", by="recipient", match="keyed", operation="quotient")],
            "rates",
            True,
            set(),
        ),
        (
            [_of("s", "share", "a", of="kenya", by="recipient", match="keyed", operation="share")],
            "shares",
            False,
            {"recipient"},
        ),
        (
            [_of("s", "growth", "a", operation="relative", period={"from": 2010, "to": 2020})],
            "relative_changes",
            True,
            set(),
        ),
        (
            [
                _of("q", "share", "a", of="a", by="recipient", match="keyed", operation="share"),
                _of("s", "join", "a", of="q", by="recipient"),
            ],
            None,
            False,
            set(),
        ),
        # A peak has the year of its line, so the sum of two peaks has two periods.
        (
            [
                _of("p", "aggregate", "a", by=["recipient"], operation="max", period="all"),
                _of("s", "aggregate", "p", by=["period"], operation="sum"),
            ],
            "figures",
            False,
            set(),
        ),
    ],
    ids=[
        "filter-to-one",
        "filter-to-two",
        "filter-to-a-year",
        "filter-from-a-year",
        "aggregate-by-a-bound-role",
        "aggregate-over-years",
        "rank-of-a-year",
        "positions",
        "change-of-positions",
        "difference-of-positions",
        "sum-with-one-year",
        "quotient",
        "share-of-one-recipient",
        "relative-growth",
        "amounts-beside-shares",
        "sum-of-peaks",
    ],
)
def test_the_lines_of_a_step_state_what_the_next_one_reads(steps, values, one_period, one_member):
    kenya = replace(_AID_LINES, one_member=frozenset({"recipient"}))
    lines = tree_lines(steps, {"a": _AID_LINES, "one": _ONE_YEAR, "kenya": kenya})["s"]

    assert (lines.values, lines.one_period, lines.one_member) == (values, one_period, one_member)


@pytest.mark.parametrize(
    ("definition", "values", "one_period"),
    [
        ({"window": {"kind": "latest"}}, "figures", True),
        ({"window": {"kind": "range", "from": 2020, "to": 2020}}, "figures", True),
        ({"window": {"kind": "range", "from": 2019, "to": 2020}}, "figures", False),
        ({"window": {"kind": "range", "to": 2020}}, "figures", False),
        ({"shape": {"variable": "Annual_Aid"}}, None, False),
        (
            {"shape": {**_COMMITMENTS["shape"], "measurement_denominator": "Count_Person"}},
            None,
            False,
        ),
    ],
    ids=["latest", "one-year", "two-years", "up-to-a-year", "a-variable-alone", "a-denominator"],
)
def test_a_base_states_what_its_definition_says_of_its_values_and_years(
    definition, values, one_period
):
    lines = _lines_of({**_KENYA, **definition})

    assert (lines.values, lines.one_period) == (values, one_period)
