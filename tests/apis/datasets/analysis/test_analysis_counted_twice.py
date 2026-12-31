"""The `places_or_donors_overlap` warning of an Analysis run that adds or averages two places or
donors that include the same amounts."""

from __future__ import annotations

import dataclasses
import json
import random
import re
from collections.abc import Iterable
from datetime import timedelta
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.kernel.memberships import (
    Amounts,
    Checked,
    CountedRows,
    CountedTwice,
    Divisors,
    Memberships,
    PlaceOverlap,
    ShareFault,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.run import amounts, shared_amounts
from dfo_analysis_engine.run.amounts import Feed, fed
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis import counted_twice, place_overlaps
from dfo_apis.datasets.analysis.derived import served_run_warnings
from dfo_apis.datasets.analysis.recipes.store import RunWarnings
from dfo_apis.datasets.analysis.runner import answers, computing
from dfo_apis.datasets.analysis.runner.answers import (
    prepare_analysis,
    request_key,
    stored_answered,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    ResolvedRoot,
    StepNode,
)
from dfo_apis.datasets.models.manifest import WarningModel
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._analysis_doubles import (
    FakeRootSource,
    Stores,
    dataset,
    source,
    step,
)
from tests.apis.datasets._analysis_runs import run_analysis
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.runner.test_analysis import _stored_frame_of
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_CODE = "places_or_donors_overlap"
_ONE, _OTHER = "spec_" + "1" * 32, "spec_" + "2" * 32
_V1 = "cv_" + "1" * 32
_KENYA, _UGANDA, _WORLD = "country/KEN", "country/UGA", "Earth"
_GERMANY, _DAC, _G7 = "country/DEU", "DACCountriesTotal", "GroupOfSeven"
_CANADA = "country/CAN"
_LOW_INCOME, _NIGERIA = "WorldBankLowIncome", "country/NGA"
_HIGH_INCOME = "WorldBankHighIncome"
_NAMES = {_KENYA: "Kenya", _UGANDA: "Uganda", _WORLD: "World", _NIGERIA: "Nigeria"}
# A region no list declares.
_NO_LIST = "undata-geo/G00152000"


def _places(
    *rows: tuple[Any, ...], stat_var: str = "dcid:Count_Person", typed: bool = False
) -> Frame:
    """The values of places, each row `(place, value)` in 2021 or `(place, value, period)`, with no
    place-type column, as `columns: []` reads them, unless `typed`."""
    return build_frame(
        role_keys=[
            "observationAbout",
            "stat_var_gender",
            *(["observationAbout_type"] if typed else []),
        ],
        rows=[
            {
                "stat_var": stat_var,
                "observationAbout": place,
                "stat_var_gender": "Female",
                "time_period": period[0] if period else "2021",
                "value": value,
                "unit": "Person",
                **(
                    {"observationAbout_type": "Place" if place == _WORLD else "Country"}
                    if typed
                    else {}
                ),
            }
            for place, value, *period in rows
        ],
    )


def _flows(
    *rows: tuple[str, str, float],
    stat_var: str = "dcid:Amount_Aid",
    reporter: str | None = None,
    period: str = "2021",
) -> Frame:
    """The aid of donors to recipients in `period`, each row `(donor, recipient, value)`, as `reporter`
    states it where one is named."""
    return build_frame(
        role_keys=["financingProvider", "financingRecipient"],
        rows=[
            {
                "stat_var": stat_var,
                "financingProvider": donor,
                "financingRecipient": recipient,
                "time_period": period,
                "value": value,
                "unit": "USDollar",
                "provenance": "provenance/OECD_DAC2A",
                **({} if reporter is None else {"reporting_organisation": reporter}),
            }
            for donor, recipient, value in rows
        ],
    )


class _SummedSource(FakeRootSource):
    """A source whose roots each summed `variables` when they were read."""

    variables: tuple[str, ...] = ()

    def resolve(self, *args: Any, **kwargs: Any) -> ResolvedRoot:
        root = super().resolve(*args, **kwargs)
        return dataclasses.replace(
            root, stat_vars_summed=self.variables, summed_count=len(self.variables)
        )


class _DownGraph(FakeMintGraphReader):
    """A graph whose reads fail with `error`."""

    error: Exception = GraphReadError("the graph is down")
    asked = 0

    def node_arcs_many(self, *args: Any, **kwargs: Any) -> Any:
        self.asked += 1
        raise self.error


def _reads(graph: FakeMintGraphReader | None = None) -> EnrichmentLookup:
    named = {ref: {"name": (name,)} for ref, name in _NAMES.items()}
    return EnrichmentLookup(cast("Any", graph or FakeMintGraphReader(arcs=named)))


def _prepared(tree: dict[str, Any], one: Frame, *, stores: Stores, enrichment: Any) -> Any:
    """The request over `one` as prepared, and the stores it reads."""
    roots = source(stores, frames={(_ONE, _V1): one}, newest={_ONE: _V1}, code_index=get_index())
    run = dataclasses.replace(stores.analysis(), enrichment=enrichment)
    return prepare_analysis(AnalysisRequest.model_validate({"tree": tree}), source=roots), run


def _working(node: Any) -> dict[str, Any]:
    """A request's tree as the runner's working tree, with one root."""
    if not isinstance(node, StepNode):
        return {"root": 0}
    sides = {"data": node.inputs.data, "other": node.inputs.other}
    return {
        "step": node,
        "inputs": {slot: _working(side) for slot, side in sides.items() if side is not None},
    }


def _run(
    tree: dict[str, Any],
    one: Frame,
    other: Frame | None = None,
    *,
    enrichment: EnrichmentLookup | None = None,
    variables: tuple[str, ...] = (),
    stores: Stores | None = None,
) -> tuple[Stores, Any]:
    stores = stores or Stores()
    frames = {(_ONE, _V1): one} | ({} if other is None else {(_OTHER, _V1): other})
    roots = source(
        stores,
        frames=frames,
        newest={spec_id: _V1 for spec_id, _ in frames},
        code_index=get_index(),
    )
    if variables:
        roots = _SummedSource(
            frames=roots.frames,
            newest=roots.newest,
            recipes=roots.recipes,
            code_index=roots.code_index,
        )
        roots.variables = variables
    run = dataclasses.replace(stores.analysis(), enrichment=enrichment or _reads())
    request = AnalysisRequest.model_validate({"tree": tree})
    return stores, run_analysis(request, source=roots, stores=run)


def _warnings(result: Any) -> list[dict[str, Any]]:
    return [each for each in result.body()["warnings"] if each["code"] == _CODE]


def _root(spec_id: str = _ONE) -> dict[str, str]:
    return dataset(spec_id, _V1)


def _total(data: Any, aggregation: str = "sum") -> dict[str, Any]:
    return step("aggregate", data, aggregation=aggregation, group_by=["time_period"])


def _both(one: Any, other: Any) -> dict[str, Any]:
    return step("sum_of", one, other)


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
def test_a_total_over_a_place_and_one_that_includes_it_warns_and_keeps_its_figure(aggregation):
    stores, result = _run(_total(_root(), aggregation), _places((_KENYA, 50.0), (_WORLD, 7000.0)))

    [warning] = _warnings(result)
    assert warning["severity"] == "warn"
    assert all(ref in warning["message"] for ref in ("World (Earth)", "Kenya (country/KEN)"))
    ref = result.evaluation.ref
    served = served_run_warnings(
        stores.recipe_store,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        serving_policy=frozenset({"provenance/Any", "provenance/Other"}),
    )
    assert [each["code"] for each in served] == [_CODE]
    values = _stored_frame_of(stores, ref).table.column("value").to_pylist()
    assert values == [7050.0 if aggregation == "sum" else 3525.0]


@pytest.mark.parametrize(
    ("left", "right", "warned"),
    [
        (_places((_KENYA, 50.0)), _places((_WORLD, 7000.0)), (_KENYA, _WORLD)),
        (_places((_KENYA, 50.0)), _places((_UGANDA, 45.0)), None),
        (_places((_KENYA, 50.0)), _places((_KENYA, 50.0)), None),
        (_places((_KENYA, 50.0)), _places((_WORLD, 9.0), stat_var="dcid:Count_Death"), None),
        (_flows((_GERMANY, _KENYA, 5.0)), _flows((_DAC, _KENYA, 90.0)), (_GERMANY, _DAC)),
        (_flows((_GERMANY, _KENYA, 5.0)), _flows(("country/FRA", _KENYA, 9.0)), None),
        (_flows((_GERMANY, _KENYA, 5.0)), _flows((_DAC, _UGANDA, 90.0)), None),
        (_flows(("country/ROU", _KENYA, 5.0)), _flows((_DAC, _KENYA, 90.0)), ("country/ROU", _DAC)),
    ],
    ids=[
        "place-in-place",
        "places-apart",
        "one-place-twice",
        "two-variables",
        "donor-in-total",
        "donors-apart",
        "total-to-another-recipient",
        "member-only-the-total-counts",
    ],
)
@pytest.mark.parametrize("summed_first", [False, True])
def test_a_sum_of_two_figures_warns_when_one_includes_the_other(left, right, warned, summed_first):
    sides = [_total(_root(spec)) if summed_first else _root(spec) for spec in (_ONE, _OTHER)]
    _, result = _run(_both(*sides), left, right)

    messages = [each["message"] for each in _warnings(result)]
    if warned is None:
        assert messages == []
    else:
        [message] = messages
        assert all(ref in message for ref in warned)


def test_a_place_in_a_sum_and_added_to_it_again_warns():
    tree = _both(_total(_root()), _root(_OTHER))
    _, result = _run(tree, _places((_KENYA, 50.0), (_UGANDA, 45.0)), _places((_KENYA, 50.0)))

    assert _KENYA in _warnings(result)[0]["message"]


@pytest.mark.parametrize(
    ("added", "warned"), [(_KENYA, None), (_NIGERIA, (_NIGERIA, _WORLD)), (_WORLD, (_WORLD,))]
)
@pytest.mark.parametrize("aggregation", ["sum", "max"])
def test_a_difference_counts_what_it_does_not_take_away(added, warned, aggregation):
    """World less Kenya, plus Kenya, is World, and plus Nigeria counts Nigeria twice."""
    data = _places((_KENYA, 50.0), (_WORLD, 7000.0), (_NIGERIA, 200.0))

    def only(place: str) -> dict[str, Any]:
        predicate = {"kind": "category_match", "column": "observationAbout", "values": [place]}
        return _total(step("filter", _root(), predicates=[predicate]), aggregation)

    _, result = _run(_both(step("compare", only(_WORLD), only(_KENYA)), only(added)), data)

    messages = [each["message"] for each in _warnings(result)]
    assert len(messages) == (warned is not None)
    assert all(ref in messages[0] for ref in warned or ())


@pytest.mark.parametrize("verb", ["aggregate", "rank"])
@pytest.mark.parametrize("aggregation", ["max", "min"])
@pytest.mark.parametrize(
    ("uganda", "nigeria", "message"),
    [
        (45.0, 200.0, None),
        (200.0, 45.0, "Uganda"),
        (200.0, 200.0, "could not be checked"),
    ],
    ids=["of-another", "its-own", "tied"],
)
def test_a_largest_or_smallest_value_counts_the_place_it_is_taken_from(
    uganda, nigeria, message, aggregation, verb
):
    """Aid to Uganda, plus the largest or smallest of three countries' aid."""
    sign = 1 if aggregation == "max" else -1
    three = _places((_KENYA, sign * 20.0), (_UGANDA, sign * uganda), (_NIGERIA, sign * nigeria))
    by = ["stat_var_gender"]
    end = (
        step("aggregate", _root(), aggregation=aggregation, group_by=by)
        if verb == "aggregate"
        else step("rank", _root(), rank_by=by, aggregation=aggregation)
    )
    added = step("aggregate", _root(_OTHER), aggregation="sum", group_by=by)
    _, result = _run(step("sum_of", end, added, on=by), three, _places((_UGANDA, sign * uganda)))

    messages = [each["message"] for each in _warnings(result)]
    assert len(messages) == (message is not None)
    assert message is None or message in messages[0]


@pytest.mark.parametrize(
    "reporters", [("DEU", None), (None, "DEU"), ("DEU", "DEU"), ("DEU", "FRA")]
)
def test_an_amount_that_names_no_reporter_may_be_any_reporters(reporters):
    one, other = (each and f"country/{each}" for each in reporters)
    _, result = _run(
        _both(_total(_root()), _total(_root(_OTHER))),
        _flows((_GERMANY, _KENYA, 5.0), reporter=one),
        _flows((_DAC, _KENYA, 90.0), reporter=other),
    )

    assert bool(_warnings(result)) is (reporters != ("DEU", "FRA"))


_SOVIET, _RUSSIA = "country/SUN", "country/RUS"


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
@pytest.mark.parametrize(
    ("rows", "period"),
    [
        (((_SOVIET, 1.0, "1988"), (_RUSSIA, 2.0, "1992")), None),
        (((_KENYA, 1.0, "2020"), (_WORLD, 2.0, "2021")), None),
        (((_KENYA, 1.0, "2020"), (_KENYA, 1.0, "2021"), (_WORLD, 2.0, "2021")), "2021"),
    ],
)
def test_places_of_different_years_count_nothing_twice(rows, period, aggregation):
    tree = step("aggregate", _root(), aggregation=aggregation, group_by=[])
    _, result = _run(tree, _places(*rows))

    messages = [each["message"] for each in _warnings(result)]
    assert len(messages) == (period is not None)
    assert all(period in message for message in messages)


@pytest.mark.parametrize(
    ("rows", "warned"),
    [
        (
            (
                (_SOVIET, 1.0, "1988"),
                (_SOVIET, 1.0, "1989"),
                (_RUSSIA, 2.0, "1992"),
                (_RUSSIA, 2.0, "1993"),
            ),
            False,
        ),
        (
            (
                (_KENYA, 1.0, "2020"),
                (_KENYA, 1.0, "2021"),
                (_WORLD, 2.0, "2021"),
                (_WORLD, 2.0, "2022"),
            ),
            True,
        ),
    ],
    ids=["no-year", "one-year"],
)
@pytest.mark.parametrize("verb", ["aggregate", "rank"])
def test_figures_over_some_years_are_compared_by_year(rows, warned, verb):
    """Each place is first summed over its years, and the figures of the places then are."""
    by = ["observationAbout", "stat_var_gender"]
    each = (
        step("aggregate", _root(), aggregation="sum", group_by=by)
        if verb == "aggregate"
        else step("rank", _root(), rank_by=by, aggregation="sum")
    )
    _, result = _run(step("aggregate", each, aggregation="sum", group_by=[]), _places(*rows))

    assert bool(_warnings(result)) is warned


@pytest.mark.parametrize("aggregation", ["mean", "max"])
@pytest.mark.parametrize("reporter", [None, _GERMANY])
def test_a_figure_that_is_no_plain_sum_beside_one_that_is_names_both(aggregation, reporter):
    """The two sides differ in columns too: the second alone names a reporter."""
    _, result = _run(
        _both(_total(_root(), aggregation), _total(_root(_OTHER))),
        _flows((_GERMANY, _KENYA, 5.0)),
        _flows((_DAC, _KENYA, 90.0), reporter=reporter),
    )

    [warning] = _warnings(result)
    assert _GERMANY in warning["message"] and _DAC in warning["message"]


def test_two_shares_of_which_one_was_summed_first_name_both():
    share = step("share_of", _total(_root()), _total(_root()))
    whole = step("share_of", _root(_OTHER), _root(_OTHER))
    _, result = _run(_both(share, whole), _places((_KENYA, 50.0)), _places((_WORLD, 7000.0)))

    [warning] = _warnings(result)
    assert _KENYA in warning["message"] and _WORLD in warning["message"]


@pytest.mark.parametrize("summed_first", [False, True])
def test_two_inputs_with_equal_figures_are_two_inputs(summed_first):
    sides = [_total(_root(spec)) if summed_first else _root(spec) for spec in (_ONE, _OTHER)]
    _, result = _run(_both(*sides), _places((_KENYA, 1.0)), _places((_WORLD, 1.0)))

    [warning] = _warnings(result)
    assert _KENYA in warning["message"] and _WORLD in warning["message"]


@pytest.mark.parametrize(("added", "warned"), [(_KENYA, False), (_NIGERIA, True)])
def test_a_stored_difference_counts_what_it_does_not_take_away(added, warned):
    """The stored result of World less Kenya is read through its recipe."""
    data = _places((_KENYA, 50.0), (_WORLD, 7000.0), (_NIGERIA, 200.0))

    def only(place: str) -> dict[str, Any]:
        predicate = {"kind": "category_match", "column": "observationAbout", "values": [place]}
        return _total(step("filter", _root(), predicates=[predicate]))

    stores, less = _run(step("compare", only(_WORLD), only(_KENYA)), data)
    ref = less.evaluation.ref
    stored = dataset(ref.spec_id, ref.content_version)
    _, result = _run(_both(stored, only(added)), data, stores=stores)

    messages = [each["message"] for each in _warnings(result)]
    assert len(messages) == warned
    assert all(added in message for message in messages)


@pytest.mark.parametrize("aggregation", ["sum", "mean", "max"])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("summed_first", [False, True])
def test_a_rank_that_adds_a_place_and_one_that_includes_it_warns(aggregation, typed, summed_first):
    data: dict[str, Any] = _root()
    if summed_first:
        by = ["stat_var_gender", "time_period"]
        one, other = (
            step("aggregate", _root(spec), aggregation="sum", group_by=by)
            for spec in (_ONE, _OTHER)
        )
        data = step("sum_of", one, other, on=["stat_var_gender"])
        frames = [_places((_KENYA, 50.0)), _places((_WORLD, 7000.0))]
    else:
        frames = [_places((_KENYA, 50.0), (_WORLD, 7000.0), typed=typed)]
    tree = step("rank", data, rank_by=["stat_var_gender"], aggregation=aggregation)
    _, result = _run(tree, *frames)

    assert bool(_warnings(result)) is (summed_first or aggregation != "max")


@pytest.mark.parametrize(
    ("one", "other", "warned"), [(_GERMANY, _DAC, True), (_GERMANY, _GERMANY, False)]
)
def test_two_datasets_that_summed_a_variable_in_common_are_of_one_measure(one, other, warned):
    """A dataset read summed names its sum by its own ref."""
    _, result = _run(
        _both(_root(), _root(_OTHER)),
        _flows((one, _KENYA, 5.0), stat_var=f"dcid:{_ONE}"),
        _flows((other, _KENYA, 90.0), stat_var=f"dcid:{_OTHER}"),
        variables=("Amount_Grants", "Amount_Loans"),
    )

    assert bool(_warnings(result)) is warned


@pytest.mark.parametrize(
    ("places", "graph", "named"),
    [((_NO_LIST, _KENYA), None, True), ((_NO_LIST, "geoId/06"), _DownGraph(), False)],
    ids=["no-list", "graph-down"],
)
def test_places_whose_overlap_is_not_known_warn_that_it_could_not_be_checked(places, graph, named):
    one, other = places
    _, result = _run(_total(_root()), _places((one, 1.0), (other, 2.0)), enrichment=_reads(graph))

    [warning] = _warnings(result)
    assert "could not be checked" in warning["message"]
    assert [ref in warning["message"] for ref in places] == [named, named]


@pytest.mark.parametrize("known", [None, _WORLD])
def test_many_places_the_graph_does_not_answer_for_are_never_listed_in_pairs(known, monkeypatch):
    places = [f"geoId/{at:05}" for at in range(5_000 - (known is not None))]
    asked: list[Any] = []

    class _Counted(counted_twice.PlaceOverlaps):
        def __call__(self, refs: Any) -> Any:
            for found in super().__call__(refs):
                asked.append(found)
                yield found

    monkeypatch.setattr(counted_twice, "PlaceOverlaps", _Counted)
    rows = [(place, 1.0) for place in (*places, *([known] if known else []))]
    _, result = _run(_total(_root()), _places(*rows), enrichment=_reads(_DownGraph()))

    [warning] = _warnings(result)
    assert len(asked) <= 5_000
    assert (_WORLD in warning["message"]) is (known is not None)
    assert ("could not be checked" in warning["message"]) is (known is None)


def _added_up(
    frame: Any, *, by: list[str], memberships: Memberships, counted: Any = None
) -> CountedTwice | None:
    """What the sums of the rows of `frame` by the columns `by`, each row with its amounts
    `counted`, count twice."""
    sums = frame.table.group_by(by).aggregate([]) if by else pa.table({"all": ["1"]})
    rows = frame.table.append_column("all", pa.repeat("1", frame.num_rows))
    feed = Feed(frame=frame, amounts=counted, rows=rows, on={key: key for key in by or ["all"]})
    checked = amounts.counted_twice(fed(sums, [feed]), memberships=memberships)
    assert checked.found is not None or checked.cut is None
    return checked.found


def _shared_of(*periods: tuple[str, str], pairs: Any = ()) -> CountedTwice | None:
    """What one sum over places and periods, each `(place, period)`, counts twice."""
    frame = _places(*((place, 1.0, period) for place, period in periods))
    return _added_up(frame, by=[], memberships=dataclasses.replace(_KNOWN, places=lambda _: pairs))


@pytest.mark.parametrize("summed_first", [False, True])
def test_places_of_another_purpose_count_nothing_twice(summed_first):
    """Aid to Kenya for health, and to the World for education."""
    frame = build_frame(
        role_keys=["observationAbout", "stat_var_purpose"],
        rows=[
            {
                "stat_var": "dcid:Amount_Aid",
                "observationAbout": place,
                "stat_var_purpose": purpose,
                "time_period": "2021",
                "value": 1.0,
                "unit": "USDollar",
            }
            for place, purpose in ((_KENYA, "health"), (_WORLD, "education"))
        ],
    )
    by = ["stat_var_purpose", "time_period"]
    data = step("aggregate", _root(), aggregation="sum", group_by=by) if summed_first else _root()
    _, result = _run(_total(data), frame)

    assert _warnings(result) == []


def _stored(stores: Stores) -> tuple[int, list[str]]:
    """How many answers the stores have, and the codes of the warnings stored for frames."""
    with stores.store.transaction() as tx:
        answers = tx.fetch_all("SELECT request_key FROM datasets.analysis_answer")
        rows = tx.fetch_all("SELECT warnings FROM datasets.frame_run_warning")
    return len(answers), [each["code"] for row in rows for each in row["warnings"]]


def test_a_sum_of_countries_reads_no_graph_and_is_stored():
    graph = _DownGraph()
    data = _places((_KENYA, 50.0), (_UGANDA, 45.0))
    stores, result = _run(_both(_total(_root()), _total(_root())), data, enrichment=_reads(graph))

    assert (_warnings(result), graph.asked, _stored(stores)) == ([], 0, (1, []))


@pytest.mark.parametrize(
    "error", [GraphReadError("down"), RuntimeError("graph client closed")], ids=["read", "any"]
)
def test_a_check_that_failed_warns_in_its_answer_and_the_next_run_corrects_it(error):
    """The places are two states, which overlap in nothing once the graph says what they are."""
    graph = _DownGraph()
    graph.error = error
    data, tree = _places(("geoId/06", 1.0), ("geoId/48", 2.0)), _total(_root())
    state = {"typeOf": ("AdministrativeArea1",), "containedInPlace": ("country/USA",)}
    states = FakeMintGraphReader(arcs={"geoId/06": state, "geoId/48": state})

    stores, failed = _run(tree, data, enrichment=_reads(graph))
    assert [each["code"] for each in _warnings(failed)] == [_CODE]
    # One read fails, and no later step asks again. The warning is in the answer alone.
    assert (graph.asked, _stored(stores)) == (1, (1, []))

    _, checked = _run(tree, data, enrichment=_reads(states), stores=stores)
    assert checked.evaluation.ref == failed.evaluation.ref
    assert (_warnings(checked), _stored(stores)) == ([], (1, []))

    _run(tree, data, enrichment=_reads(graph), stores=stores)
    assert _stored(stores) == (1, [])


def test_an_answer_whose_check_failed_is_due_a_new_one_after_a_quarter_of_an_hour():
    data, tree = _places(("geoId/06", 1.0), ("geoId/48", 2.0)), _total(_root())
    stores = Stores()

    def served(graph: FakeMintGraphReader | None) -> bool:
        prepared, run = _prepared(tree, data, stores=stores, enrichment=_reads(graph))
        answer = stored_answered(prepared, stores=run)
        assert answer is not None
        return not answer.recheck

    _run(tree, data, enrichment=_reads(_DownGraph()), stores=stores)
    assert served(None)
    stores.now += answers.UNCHECKED_FOR - timedelta(seconds=1)
    assert served(None)
    stores.now += timedelta(seconds=1)
    assert not served(None)
    _run(tree, data, stores=stores)
    stores.now += answers.UNCHECKED_FOR
    assert served(None)


def test_a_name_that_cannot_be_read_is_no_failed_check():
    """The lists say that Kenya is in the World, and only their names are read."""
    stores, result = _run(
        _total(_root()),
        _places((_KENYA, 50.0), (_WORLD, 7000.0)),
        enrichment=_reads(_DownGraph()),
    )

    assert _KENYA in _warnings(result)[0]["message"]
    with stores.store.transaction() as tx:
        [row] = tx.fetch_all("SELECT facts_basis FROM datasets.analysis_answer")
    assert answers.OVERLAP_UNCHECKED not in (row["facts_basis"] or {})
    assert _stored(stores) == (1, [_CODE])


def test_a_run_whose_check_failed_keeps_the_warning_a_checked_run_stored():
    """It writes the row of its overlap policy again, for the reporters it sums."""
    stores, _ = _run(_total(_root()), _places((_KENYA, 1.0), (_UGANDA, 2.0)))
    with stores.store.transaction() as tx:
        [row] = tx.fetch_all("SELECT * FROM datasets.frame_recipe")
    pair = {key: row[at] for key, at in (("spec_id", "subject_id"), ("cv", "content_version"))}
    recipe = stores.recipe_store.read_recipe(spec_id=pair["spec_id"], content_version=pair["cv"])
    assert recipe is not None
    overlap = {"code": _CODE, "severity": "warn", "message": "Kenya is in the World."}
    summed = {"code": "reporters_summed", "severity": "warn", "message": "Reporters."}
    checked = RunWarnings(
        policy_key="policy",
        overlapping_reporters=frozenset(),
        summed_reporters=frozenset(),
        warnings=(overlap,),
        settled=frozenset({_CODE}),
    )
    failed = dataclasses.replace(
        checked, warnings=(summed,), settled=frozenset(), undecided=frozenset({_CODE})
    )
    for warnings in (checked, failed):
        stores.recipe_store.write_recipe(recipe, run_warnings=warnings)

    assert _stored(stores)[1] == ["reporters_summed", _CODE]


@pytest.mark.parametrize(
    ("tree", "keyed"),
    [
        (_total(_root()), True),
        (step("filter", _total(_root()), predicates=[]), True),
        (step("rank", _root(), rank_by=["observationAbout"], aggregation="sum"), True),
        (step("rank", _root(), rank_by=["observationAbout"]), False),
        (step("compare", _root(), _root()), False),
        (step("compare", _root(), step("compare", _root(), _root())), True),
    ],
    ids=["aggregate", "below", "rank-sum", "rank", "compare", "difference-of-a-difference"],
)
def test_the_check_is_in_the_key_of_a_tree_that_adds_values_alone(tree, keyed, monkeypatch):
    def key() -> str:
        working = AnalysisRequest.model_validate({"tree": tree}).tree
        return request_key(_working(working), (), latest=False, overlapping=frozenset())

    before = key()
    monkeypatch.setattr(answers, "OVERLAP_CHECK_FORMAT", 0)

    assert (key() != before) is keyed


def test_a_run_that_was_checked_leaves_the_other_warnings_of_its_frame():
    data, tree = _places((_KENYA, 1.0), (_UGANDA, 2.0)), _total(_root())
    stores, _ = _run(tree, _places((_KENYA, 1.0), (_UGANDA, 2.0)))
    other = {"code": "reporters_summed", "severity": "warn", "message": "Reporters."}
    held = [other, {"code": _CODE, "severity": "warn", "message": "Not checked."}]
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.frame_run_warning (subject_id, content_version, policy_key, "
            "overlapping_reporters, summed_reporters, warnings, recorded_at) "
            "SELECT subject_id, content_version, 'another policy', %s, %s, %s, recorded_at "
            "FROM datasets.frame_recipe",
            ("[]", "[]", json.dumps(held)),
        )
        tx.execute("DELETE FROM datasets.analysis_answer", ())

    _run(tree, data, stores=stores)

    assert _stored(stores) == (1, ["reporters_summed"])


def test_the_reads_of_one_run_share_the_time_of_its_check(monkeypatch):
    clock = [100.0]
    left: list[float] = []

    class _Slow:
        def lookup(self, refs: Any, *, deadline: float) -> dict[str, dict[str, str]]:
            left.append(deadline - clock[0])
            clock[0] += 2.0
            return {}

    monkeypatch.setattr(counted_twice, "monotonic", lambda: clock[0])
    reads = counted_twice.OverlapReads(enrichment=cast("Any", _Slow()))
    reads.lookup(["geoId/06"])
    clock[0] += 1.0  # Comparing takes of the same time.
    reads.lookup(["geoId/06"])
    with pytest.raises(GraphReadError):
        reads.lookup(["geoId/06"])

    reading = counted_twice.CHECK_BUDGET_S - counted_twice._COMPARING_S
    assert left == [reading, reading - 3.0]


@pytest.mark.parametrize("divided", [False, True])
def test_the_time_of_a_check_covers_its_comparisons_and_its_divisors(divided, monkeypatch):
    """Each look at the clock takes a tenth of a second. No year can show an amount counted twice,
    since the World is taken away, so the search has every pair to compare."""
    clock = [0.0]

    def ticking() -> float:
        clock[0] += 0.1
        return clock[0]

    monkeypatch.setattr(counted_twice, "monotonic", ticking)
    regions = ("africa", "asia", "europe", "EasternAfrica", "WesternAfrica", "SouthernAsia")
    countries = sorted(place_members().countries)[:40]
    data = _places(*((place, 1.0) for place in (_WORLD, *regions, *countries)))
    tree = _less(_only(*regions, *countries), _only(_WORLD))
    if divided:
        tree = step("share_of", _only(_KENYA, spec_id=_OTHER), tree)
    stores, result = _run(tree, data, _places((_KENYA, 1.0)))

    assert "could not be checked" in _warnings(result)[0]["message"]
    assert clock[0] < counted_twice.CHECK_BUDGET_S + 1.0
    # Another run may end in time, so this answer stands for a short while alone.
    assert _stored(stores) == (1, [])
    with stores.store.transaction() as tx:
        [row] = tx.fetch_all("SELECT facts_basis FROM datasets.analysis_answer")
    assert answers.OVERLAP_UNCHECKED in row["facts_basis"]


def test_two_places_are_compared_once_for_all_the_years_of_a_sum(monkeypatch):
    """Two regions and their countries less the World, over 2 years and over 30."""
    asked: list[Any] = []
    left_twice = shared_amounts._Pairs.left_twice

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        asked.append(args)
        return left_twice(self, *args, **kwargs)

    monkeypatch.setattr(shared_amounts._Pairs, "left_twice", counting)
    regions = ("africa", "WesternEurope")
    lists = place_members()
    inside = {country for region in regions for country in lists.regions[region]}
    countries = sorted(inside & lists.countries)[:60]
    tree = _less(_only(*regions, *countries), _only(_WORLD))

    def compared(years: int) -> int:
        asked.clear()
        places = (_WORLD, *regions, *countries)
        rows = [(place, 1.0, f"{1990 + at}") for place in places for at in range(years)]
        _, result = _run(tree, _places(*rows))
        assert _warnings(result) == []
        return len(asked)

    assert 0 < compared(2) == compared(30)


def _frame_of(table: pa.Table) -> Any:
    return SimpleNamespace(table=table, columns=table.column_names, num_rows=table.num_rows)


def _summed_twice(rows: int) -> Frame:
    """The figures of 100 countries in as many years and purposes as give `rows`, none of which
    overlap."""
    countries = sorted(place_members().countries - {"country/ANT"})[:100]
    table = pa.table(
        {
            "stat_var": pa.repeat("dcid:Count_Person", rows),
            "observationAbout": pa.array([countries[at % 100] for at in range(rows)]),
            "stat_var_purpose": pa.array([f"purpose {at // 1000}" for at in range(rows)]),
            "time_period": pa.array([f"20{at // 100 % 10}0" for at in range(rows)]),
        }
    )
    return _frame_of(table)


def _checked(frame: Any, memberships: Memberships) -> CountedTwice | None:
    """What the second of two sums counts twice, the first over the purposes of `frame`."""
    by = ["observationAbout", "time_period"]
    result = frame.table.group_by(by).aggregate([])
    counted = fed(
        result, [Feed(frame=frame, amounts=None, rows=frame.table, on={k: k for k in by})]
    )
    return _added_up(
        _frame_of(result), by=["time_period"], memberships=memberships, counted=counted
    )


_KNOWN = Memberships(
    parties=lambda _ref: None,
    places=lambda refs: [PlaceOverlap(places=(refs[0], refs[1]), shared=refs[0])],
    party=lambda *_: PartyCells(),
    series=None,
    single=lambda role, ref: False,
    inside=lambda role, ref, total: False,
)


# Arrow's threads can free a buffer after the call that made it returns, and freeing one whose
# pool is gone crashes the process. The module keeps the pool.
_MEASURED = pa.proxy_memory_pool(pa.default_memory_pool())


def test_the_check_of_a_large_frame_takes_less_memory_than_a_reducer_reserves(monkeypatch):
    """The cheapest reservation covers the step's own work as well, so the check has half."""
    monkeypatch.setattr(amounts, "entity_roles", lambda _: ("observationAbout", "stat_var_purpose"))
    rows = 100_000
    frame = _summed_twice(rows)
    default = pa.default_memory_pool()
    pa.set_memory_pool(_MEASURED)
    try:
        found = _checked(frame, dataclasses.replace(_KNOWN, places=lambda _: ()))
    finally:
        pa.set_memory_pool(default)

    assert found is None
    assert _MEASURED.max_memory() < rows * pricing.LOW_CARDINALITY_REDUCER_BYTES_PER_ROW / 2


@pytest.mark.parametrize(("spare", "checked"), [(3, True), (2, False)])
def test_a_run_compares_no_amounts_past_those_its_reservation_holds(spare, checked, monkeypatch):
    """The two sums read three rows each, and the run counts its root's rows once."""
    compared = []

    def coded(*args: Any, **kwargs: Any) -> Any:
        compared.append(1)
        return shared_amounts_coded(*args, **kwargs)

    shared_amounts_coded = shared_amounts._coded
    monkeypatch.setattr(shared_amounts, "_coded", coded)
    monkeypatch.setattr(computing, "UNPRICED_AMOUNT_ROWS", spare)
    tree = _both(_total(_root()), _total(_root(), "mean"))
    _, result = _run(tree, _places((_WORLD, 9.0), (_KENYA, 1.0), (_NIGERIA, 2.0)))

    [warning] = _warnings(result)
    assert (_WORLD in warning["message"], bool(compared)) == (checked, checked)


@pytest.mark.parametrize("summed_first", [False, True])
def test_a_place_that_was_in_a_group_in_some_years_only_may_be_counted_twice(summed_first):
    """Nigeria was a low income country until 2008."""
    group, nigeria = (_LOW_INCOME, 700.0), (_NIGERIA, 200.0)
    if summed_first:
        tree = _both(_total(_root()), _total(_root(_OTHER)))
        _, result = _run(tree, _places(group), _places(nigeria))
    else:
        _, result = _run(_total(_root()), _places(group, nigeria))

    [warning] = _warnings(result)
    assert f"({_LOW_INCOME}) may include Nigeria ({_NIGERIA})" in warning["message"]
    assert "are counted twice" not in warning["message"]


def test_the_warning_is_a_manifest_warning_within_the_length_a_reader_is_shown():
    _, result = _run(_total(_root()), _places((_KENYA, 50.0), (_WORLD, 7000.0)))

    [warning] = _warnings(result)
    assert len(WarningModel.model_validate(warning).message) <= 600


def _only(*places: str, spec_id: str = _ONE) -> dict[str, Any]:
    """The total of `places` in 2021."""
    predicate = {"kind": "category_match", "column": "observationAbout", "values": list(places)}
    return _total(step("filter", _root(spec_id), predicates=[predicate]))


def _less(one: Any, other: Any) -> dict[str, Any]:
    return step("compare", one, other)


@pytest.mark.parametrize(
    ("places", "group_by"),
    [
        (((_SOVIET, "Country"), (_RUSSIA, "Country")), ["time_period"]),
        ((("country/YUG", "Country"), ("country/HRV", "Country")), ["time_period"]),
        ((("country/DDR", "Country"), (_GERMANY, "Country")), ["time_period"]),
        (
            (("SubSaharanAfrica", "UNGeoRegion"), ("EasternAfrica", "UNGeoRegion")),
            ["observationAbout_type", "time_period"],
        ),
    ],
    ids=["soviet-union", "yugoslavia", "east-germany", "grouped-by-type"],
)
def test_places_of_one_type_can_include_one_another(places, group_by):
    data = build_frame(
        role_keys=["observationAbout", "stat_var_gender", "observationAbout_type"],
        rows=[
            {
                "stat_var": "dcid:Count_Person",
                "observationAbout": place,
                "observationAbout_type": kind,
                "stat_var_gender": "Female",
                "time_period": "1991",
                "value": 1.0,
                "unit": "Person",
            }
            for place, kind in places
        ],
    )
    tree = step("aggregate", _root(), aggregation="sum", group_by=group_by)
    _, result = _run(tree, data)

    [warning] = _warnings(result)
    assert all(place in warning["message"] for place, _ in places)


def test_the_places_of_a_level_inside_countries_are_told_apart_with_no_read():
    graph = _DownGraph()
    data = build_frame(
        role_keys=["observationAbout", "observationAbout_type"],
        rows=[
            {
                "stat_var": "dcid:Count_Person",
                "observationAbout": place,
                "observationAbout_type": "AdministrativeArea1",
                "time_period": "2021",
                "value": 1.0,
                "unit": "Person",
            }
            for place in ("geoId/06", "geoId/48")
        ],
    )
    _, result = _run(_total(_root()), data, enrichment=_reads(graph))

    assert (_warnings(result), graph.asked) == ([], 0)


def test_a_certain_overlap_is_stored_where_another_could_not_be_checked():
    """The lists say that the World has every place, and the graph would tell the states apart."""
    tree = _total(_root())
    data = _places((_WORLD, 9.0), ("geoId/06", 1.0), ("geoId/48", 2.0))
    state = {"typeOf": ("AdministrativeArea1",), "containedInPlace": ("country/USA",)}
    states = FakeMintGraphReader(arcs={"geoId/06": state, "geoId/48": state})

    stores, failed = _run(tree, data, enrichment=_reads(_DownGraph()))
    assert _WORLD in _warnings(failed)[0]["message"]
    assert _stored(stores) == (1, [_CODE])

    for graph in (states, _DownGraph()):
        _run(tree, data, enrichment=_reads(graph), stores=stores)
        assert _stored(stores) == (1, [_CODE])


@pytest.mark.parametrize("sides", [(_ONE, _OTHER), (_OTHER, _ONE)])
def test_a_name_that_cannot_be_read_stops_no_other_check(sides):
    """The overlap of one step is known from the lists, and that of the other from the graph, which
    fails where it is asked for a name."""

    class _Nameless(FakeMintGraphReader):
        def node_arcs_many(self, refs: Any, *args: Any, **kwargs: Any) -> Any:
            if _WORLD in refs:
                raise GraphReadError("no name")
            return super().node_arcs_many(refs, *args, **kwargs)

    state = {"typeOf": ("AdministrativeArea1",), "containedInPlace": ("country/USA",)}
    graph = _Nameless(arcs={"geoId/06": state, "geoId/48": state})
    stores, result = _run(
        _both(*(_total(_root(spec_id)) for spec_id in sides)),
        _places((_KENYA, 50.0), (_WORLD, 7000.0)),
        _places(("geoId/06", 1.0), ("geoId/48", 2.0), stat_var="dcid:Count_Household"),
        enrichment=_reads(graph),
    )

    assert _KENYA in _warnings(result)[0]["message"]
    with stores.store.transaction() as tx:
        [row] = tx.fetch_all("SELECT facts_basis FROM datasets.analysis_answer")
    assert answers.OVERLAP_UNCHECKED not in (row["facts_basis"] or {})


_W, _A, _K, _N = _WORLD, "africa", _KENYA, _NIGERIA
_EAST, _WEST, _POOR = "EasternAfrica", "WesternAfrica", _LOW_INCOME


@pytest.mark.parametrize(
    ("tree", "warned"),
    [
        (_both(_less(_only(_W), _only(_A)), _only(_K)), None),
        (_both(_only(_K), _less(_only(_W), _only(_A))), None),
        (_both(_less(_only(_W), _only(_A)), _only(_EAST)), None),
        (_both(_both(_less(_only(_W), _only(_A)), _only(_K)), _only(_N)), None),
        (_both(_less(_only(_W), _only(_A)), _only(_K, spec_id=_OTHER)), None),
        (_both(_both(_less(_only(_W), _only(_A)), _only(_K)), _only(_K)), (_W, _K)),
        (_both(_less(_only(_W), _only(_A)), _both(_only(_K), _only(_K))), None),
        (_both(_both(_less(_only(_W), _only(_A)), _only(_EAST)), _only(_K)), (_W, _EAST)),
        (_less(_both(_only(_K), _only(_W, _K)), _only(_A)), (_K,)),
        (_both(_both(_less(_only(_W), _only(_A)), _only(_EAST)), _only(_N)), None),
        (_both(_less(_only(_W), _only(_K)), _only(_A)), (_W, _A)),
        (_both(_less(_only(_W), _only(_A)), _only("country/FRA")), (_W, "country/FRA")),
        (_both(_less(_only(_W), _only(_A)), _only(_W)), (_W,)),
        (_both(_less(_less(_only(_W), _only(_EAST)), _only(_WEST)), _only(_A)), (_W, _A)),
        (_both(_less(_only(_W), _only(_A)), _only(_POOR)), (_W, _POOR)),
        (_both(_less(_only(_W), _only(_A)), _less(_only(_EAST), _only(_K))), None),
        (_both(_less(_only(_W), _only(_K)), _only(_N)), (_W, _N)),
        (_both(_both(_less(_only(_W), _only(_K)), _only(_A)), _only(_K)), (_W, _A)),
        (_both(_less(_only(_W), _only("WorldBankLowAndMiddleIncome")), _only(_POOR)), None),
        (_both(_less(_only(_W), _only("groups/EEA")), _only("EuropeanUnion")), None),
        (_both(_less(_only(_W), _only(_A)), _only("country/ZAR")), None),
        (_less(_both(_only(_W), _only(_K)), _only(_K)), None),
        (_less(_both(_only(_W), _only(_K)), _only(_A)), None),
        (_less(_both(_only(_W), _only(_K)), _only(_N)), (_W, _K)),
        (_less(_less(_only(_W), _only(_A)), _only(_K)), ("takes away", _A, _K)),
        (_less(_only(_N), _less(_only(_K), _only(_W))), (_W, _N)),
        (_both(_only(_K, _N), _only(_K, _N)), None),
        (_both(_only(_K, _N), _only(_K)), (_K,)),
        (_both(_only(_W), _both(_only(_K), _only(_K))), (_W, _K)),
    ],
    ids=[
        "member-back",
        "member-first",
        "region-back",
        "two-members-back",
        "member-of-another-dataset",
        "member-twice",
        "member-twice-on-one-side",
        "region-and-its-member",
        "member-of-a-sum-again",
        "region-and-a-country-outside-it",
        "whole-after-member",
        "not-in-what-was-taken",
        "world-again",
        "parts-taken",
        "partly-in-what-was-taken",
        "part-of-a-region-back",
        "another-country",
        "region-and-the-member-taken",
        "part-of-an-income-group",
        "group-in-a-group",
        "former-state",
        "member-taken-later",
        "region-taken-later",
        "another-taken-later",
        "taken-twice",
        "less-a-difference",
        "a-sum-and-itself",
        "a-sum-and-a-part-of-it",
        "a-figure-and-itself-beside-the-world",
    ],
)
def test_a_place_is_counted_as_often_as_it_is_added_less_what_is_taken_away(tree, warned):
    places = (_W, _A, _K, _N, _EAST, _WEST, _POOR, "country/FRA", "country/ZAR")
    places += ("WorldBankLowAndMiddleIncome", "groups/EEA", "EuropeanUnion")
    data = _places(*((place, float(at + 1)) for at, place in enumerate(places)))
    _, result = _run(tree, data, data)

    messages = [each["message"] for each in _warnings(result)]
    assert len(messages) == (warned is not None)
    assert all(part in messages[0] for part in warned or ())


@pytest.mark.parametrize(
    ("added", "warned"),
    [((_GERMANY,), False), ((_GERMANY, _GERMANY), True), (("country/NLD",), True)],
)
def test_a_total_taken_away_takes_its_donors_with_it(added, warned):
    """DAC countries less the G7, plus Germany, counts Germany once, and plus Germany again twice."""

    def only(donor: str) -> dict[str, Any]:
        predicate = {"kind": "category_match", "column": "financingProvider", "values": [donor]}
        return step("filter", _root(), predicates=[predicate])

    tree = _less(only(_DAC), only("GroupOfSeven"))
    for donor in added:
        tree = _both(tree, only(donor))
    donors = (_DAC, "GroupOfSeven", _GERMANY, "country/NLD")
    _, result = _run(tree, _flows(*((donor, _KENYA, 9.0) for donor in donors)))

    assert bool(_warnings(result)) is warned


def _kept(data: Any, column: str, *values: str) -> dict[str, Any]:
    predicate = {"kind": "category_match", "column": column, "values": list(values)}
    return step("filter", data, predicates=[predicate])


_YEARS = _places((_WORLD, 9.0, "2020"), (_KENYA, 1.0, "2020"), (_KENYA, 2.0, "2021"))


@pytest.mark.parametrize(
    ("tree", "warned"),
    [
        (_total(_root()), True),
        (_kept(_total(_root()), "time_period", "2020"), True),
        (_kept(_total(_root()), "time_period", "2021"), False),
        (step("share_of", _kept(_root(), "observationAbout", _KENYA), _total(_root())), True),
        (
            _kept(
                step("share_of", _kept(_root(), "observationAbout", _KENYA), _total(_root())),
                "time_period",
                "2021",
            ),
            False,
        ),
        (step("growth", _total(_root()), window_start="2020", window_end="2021"), True),
        (
            _both(
                _kept(_root(), "observationAbout", _WORLD),
                _kept(_root(), "observationAbout", _KENYA),
            ),
            True,
        ),
    ],
    ids=[
        "sum",
        "the-year-kept",
        "the-year-left-out",
        "divided-by",
        "divided-by-and-left-out",
        "twice-at-the-start-of-a-growth",
        "one-year-of-two",
    ],
)
def test_only_what_the_values_of_the_last_step_count_is_checked(tree, warned):
    _, result = _run(tree, _YEARS)

    assert bool(_warnings(result)) is warned


@pytest.mark.parametrize(
    ("tree", "warned"),
    [
        (_both(_less(_only(_W), _only(_K)), _only(_N, "geoId/06")), True),
        (_both(_less(_only(_W), _only(_A)), _only(_K, "geoId/06")), False),
        (_both(_less(_only(_W), _only(_A)), _only("country/FRA")), False),
    ],
    ids=["countries", "one-in-what-was-taken", "not-in-what-was-taken"],
)
def test_two_countries_are_told_apart_though_the_graph_is_down(tree, warned):
    """A certain finding is one the lists alone give, so it is stored."""
    places = (_W, _A, _K, _N, "country/FRA", "geoId/06")
    data = _places(*((place, float(at + 1)) for at, place in enumerate(places)))
    stores, result = _run(tree, data, enrichment=_reads(_DownGraph()))

    messages = [each["message"] for each in _warnings(result)]
    assert any(f"({_N})" in message for message in messages) is warned
    assert not any(f"({_K})" in message for message in messages)
    assert _stored(stores)[1] == ([_CODE] if warned else [])


def test_an_answer_whose_amounts_could_not_be_read_says_so_once(monkeypatch):
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the amounts of a step")

    monkeypatch.setattr("dfo_analysis_engine.run.checked_calls.fed", broken)
    tree = _both(_both(_only(_W), _only(_K)), _only(_N))
    _, result = _run(tree, _places((_W, 9.0), (_K, 1.0), (_N, 2.0)))

    [warning] = _warnings(result)
    assert "could not be checked" in warning["message"]

    adds_nothing = step("compare", _root(), _root(_OTHER))
    assert _warnings(_run(adds_nothing, _places((_W, 9.0)), _places((_K, 1.0)))[1]) == []


class _CountingGraph(FakeMintGraphReader):
    """A graph that keeps the places each read of containers asks for."""

    def __init__(self) -> None:
        super().__init__(arcs={})
        self.asked: list[list[str]] = []

    def node_arcs_many(self, refs: Any, *args: Any, **kwargs: Any) -> Any:
        self.asked.append(sorted(refs))
        return super().node_arcs_many(refs, *args, **kwargs)


def test_the_members_two_groups_share_are_read_in_one_batch():
    """Sub-Saharan Africa, the low and middle income countries, Niger, and Sudan, less Africa and
    the low income countries. The first two share some forty countries, each counted at most once."""
    graph = _CountingGraph()
    added = ("SubSaharanAfrica", "WorldBankLowAndMiddleIncome", "country/NER", "country/SDN")
    data = _places(*((ref, 1.0) for ref in (*added, _A, _LOW_INCOME)))
    tree = _less(_less(_only(*added), _only(_A)), _only(_LOW_INCOME))
    _, result = _run(tree, data, enrichment=_reads(graph))

    assert _warnings(result) == []
    # The types of the places, the countries in no group taken away, and those in one of the two.
    assert len(graph.asked) == 3
    assert len(graph.asked[-1]) > 1


class _FailingGraph(_CountingGraph):
    """A graph that answers the first `most` reads alone."""

    def __init__(self, most: int) -> None:
        super().__init__()
        self.most = most

    def node_arcs_many(self, refs: Any, *args: Any, **kwargs: Any) -> Any:
        if len(self.asked) >= self.most:
            raise GraphReadError("the graph is down")
        return super().node_arcs_many(refs, *args, **kwargs)


def test_no_read_that_fails_leaves_a_double_untold():
    """The World and Africa, less Western Africa."""
    tree = _less(_both(_only(_W), _only(_A)), _only("WesternAfrica"))
    data = _places((_W, 9.0), (_A, 4.0), ("WesternAfrica", 1.0))
    whole = _CountingGraph()
    _, result = _run(tree, data, enrichment=_reads(whole))
    [warning] = _warnings(result)
    assert "Earth and africa" in warning["message"]
    assert whole.asked

    told = []
    for most in range(len(whole.asked)):
        _, result = _run(tree, data, enrichment=_reads(_FailingGraph(most)))
        [each] = _warnings(result)
        told.append("could not be checked" in each["message"] or each == warning)
    assert all(told)


def test_the_world_less_a_group_and_each_of_its_members_over_many_years_is_no_finding():
    members = sorted(place_members().regions["africa"] & place_members().countries)
    years = [str(1960 + at) for at in range(60)]
    data = _places(*((place, 1.0, year) for place in (_W, _A, *members) for year in years))
    _, result = _run(_both(_less(_only(_W), _only(_A)), _only(*members)), data)

    assert _warnings(result) == []


_NATO, _FINLAND, _EU, _CROATIA = "groups/NATO", "country/FIN", "EuropeanUnion", "country/HRV"
_UN_EURO_AREA = "undata-geo/G00500270"


@pytest.mark.parametrize(
    ("tree", "year", "member", "in_some_years"),
    [
        (_both(_only(_NATO), _only(_FINLAND)), "2010", _FINLAND, _NATO),
        (_both(_only(_NATO), _only(_FINLAND)), "2024", _FINLAND, None),
        (_only(_NATO, _FINLAND), "2010", _FINLAND, _NATO),
        (_both(_only(_EU), _only(_CROATIA)), "2005", _CROATIA, _EU),
        (_both(_only(_EU), _only("EasternEurope")), "1990", "country/BGR", _EU),
        (_both(_only(_EU), _only("EasternEurope")), "2005", "country/CZE", None),
        (
            _both(_both(_less(_only(_W), _only(_A)), _only(_NATO)), _only(_FINLAND)),
            "2010",
            _NATO,
            None,
        ),
        (_both(_less(_only(_NATO), _only(_K)), _only(_FINLAND)), "2010", _FINLAND, _NATO),
        (_both(_less(_only(_NATO), _only("groups/EEA")), _only(_FINLAND)), "2024", None, None),
        (_both(_only(_EU), _only("geoId/HRV")), "2005", "geoId/HRV", _EU),
        (_both(_only(_EU), _only("geoId/HRV")), "2020", "geoId/HRV", None),
        (_both(_less(_only(_EU), _only("country/GBR")), _only("europe")), "1950", None, None),
        (_both(_only(_UN_EURO_AREA), _only(_CROATIA)), "2010", _CROATIA, _UN_EURO_AREA),
        (_both(_only(_UN_EURO_AREA), _only(_CROATIA)), "2024", _CROATIA, None),
        (_both(_only(_EU), _only("country/FXX")), "1950", "country/FXX", _EU),
        (_both(_only(_EU), _only("country/FXX")), "2010", "country/FXX", None),
        (_both(_only(_EU), _only("country/DDR")), "1980", None, None),
        (_both(_only(_EU), _only("country/DDR")), "1991", "country/DDR", None),
    ],
    ids=[
        "joined-later",
        "joined",
        "in-one-sum",
        "a-second-group",
        "all-shared-joined-later",
        "one-shared-had-joined",
        "the-world-has-it-in-every-year",
        "taken-from-neither",
        "taken-with-it",
        "part-of-a-country-that-joined-later",
        "part-of-a-country-that-had-joined",
        "no-witness-that-had-joined",
        "a-group-under-the-id-of-another-source",
        "a-group-under-the-id-of-another-source-joined",
        "a-part-with-a-country-id-before-its-country-joined",
        "a-part-with-a-country-id",
        "a-former-state-before-it-merged",
        "a-former-state-that-had-merged",
    ],
)
def test_a_country_is_in_a_group_from_the_year_it_joined(tree, year, member, in_some_years):
    places = (_W, _A, _K, _NATO, _FINLAND, _EU, _CROATIA, "EasternEurope", "groups/EEA")
    places += ("geoId/HRV", "country/GBR", "europe", _UN_EURO_AREA, "country/FXX", "country/DDR")
    state = {"typeOf": ("AdministrativeArea1",), "containedInPlace": (_CROATIA,)}
    graph = FakeMintGraphReader(arcs={"geoId/HRV": state})
    data = _places(*((place, float(at + 1), year) for at, place in enumerate(places)))
    _, result = _run(tree, data, enrichment=_reads(graph))

    found = result.evaluation.counted_twice.found
    assert (found and (found.member, found.in_some_years)) == (member and (member, in_some_years))
    assert len(_warnings(result)) == (member is not None)


def test_the_year_of_a_true_double_is_named_before_one_in_which_none_is_sure():
    data = _places(*((ref, 1.0, year) for ref in (_NATO, _FINLAND) for year in ("2010", "2024")))
    tree = step("aggregate", _root(), aggregation="sum", group_by=[])
    _, result = _run(tree, data)

    found = result.evaluation.counted_twice.found
    assert (found.period, found.member, found.in_some_years) == ("2024", _FINLAND, None)


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        ({_FINLAND: "2000-01-01"}, (_FINLAND, None)),
        ({_FINLAND: "2023-04-04"}, (_FINLAND, _NATO)),
        ({_KENYA: "2000-01-01"}, None),
        ({}, None),
        (None, (_FINLAND, None)),
    ],
    ids=["joined", "later", "no-day-for-the-member", "no-days-left", "a-group-without-days"],
)
def test_a_member_whose_day_is_not_known_is_no_overlap(days, expected):
    found = place_overlaps.overlap_from(
        (_NATO, days), (_FINLAND, None), {_FINLAND}, start="2010-01-01", shared=_FINLAND
    )

    assert (found and (found.shared, found.in_some_years)) == expected
    assert (_FINLAND in place_overlaps.in_all_from("2010-01-01", {_FINLAND}, days, None)) is (
        expected == (_FINLAND, None)
    )


@pytest.mark.parametrize(
    ("member", "year", "sure"),
    [(_CANADA, "1965", False), (_CANADA, "2021", True), (_GERMANY, "1965", True)],
    ids=["before-it-joined", "since", "of-those-that-began-it"],
)
def test_a_party_is_in_a_total_from_the_year_it_joined(member, year, sure):
    parties = counted_twice._Parties(codes=get_index())
    found = parties.shared_in(member, _G7, member, year)

    assert found is not None and found.shared == member
    assert found.in_some_years == (None if sure else _G7)
    assert (parties.left_over(member, _G7, (_KENYA,), year) == member) is sure
    assert parties.left_over(member, _G7, (_KENYA,), None) == member


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(
    ("one", "other", "shared"),
    [
        ("DACAsia", "DACMiddleEast", "DACMiddleEast"),
        # The policy does not state every territory of Africa, of the Caribbean, or of America.
        ("DACAfrica", "DACSouthOfSahara", "DACSouthOfSahara"),
        ("DACAmerica", "DACCaribbean", "country/ABW"),
        # A country that left Eastern Africa may be on no list.
        ("DACEasternAfrica", "DACSouthOfSahara", "country/BDI"),
        ("DACCaribbean", "DACCaribbeanAndCentralAmerica", "country/ABW"),
        # Russia has been in the G7's list and in no list of donors.
        (_DAC, _G7, _CANADA),
    ],
    ids=[
        "inside",
        "gap-in-the-outer",
        "gap-in-the-inner",
        "past-not-known",
        "crossing",
        "past-outside",
    ],
)
def test_two_totals_share_the_one_inside_the_other_or_else_a_country(one, other, shared, swapped):
    parties = counted_twice._Parties(codes=get_index())
    members, beside = (counted_twice.total_members(get_index(), ref) for ref in (one, other))
    first = min((members or frozenset()) & (beside or frozenset()))
    pair = (other, one) if swapped else (one, other)

    found = parties.shared_in(*pair, first, "2022")

    assert found is not None
    assert (found.shared, found.in_some_years) == (shared, None)


@pytest.mark.parametrize(
    ("one", "other", "year", "shared", "in_some_years"),
    [
        ("africa", "WesternAfrica", "2022", "WesternAfrica", None),
        (_G7, "groups/G20", "2022", _G7, None),
        (_G7, "groups/G20", "1996", _CANADA, "groups/G20"),
        ("groups/EEA", "groups/EU27_2020", "2005", "country/AUT", None),
        ("groups/OECD.DAC", _HIGH_INCOME, "2022", "country/AUS", None),
    ],
    ids=["region", "since-all-joined", "before-any", "before-the-last-joined", "changed-undated"],
)
def test_two_regions_share_the_one_inside_the_other_in_the_period(
    one, other, year, shared, in_some_years
):
    overlaps = place_overlaps.PlaceOverlaps(reads=_reads())
    first = min(place_overlaps._listed(one) & place_overlaps._listed(other))

    found = overlaps.shared_in(one, other, first, year)

    assert found is not None
    assert (found.shared, found.in_some_years) == (shared, in_some_years)


def test_the_message_names_the_total_that_includes_the_other():
    asia, middle_east = (
        _flows((_GERMANY, ref, value))
        for ref, value in (("DACAsia", 47.0), ("DACMiddleEast", 19.0))
    )
    _, result = _run(_both(_root(), _root(_OTHER)), asia, middle_east)

    [warning] = _warnings(result)
    assert "(DACAsia) includes " in warning["message"]
    assert "both include" not in warning["message"]
    assert result.evaluation.counted_twice.found.member == "DACMiddleEast"


_KOREA, _POLAND, _TURKEY = "country/KOR", "country/POL", "country/TUR"
_NON_DAC = "DACNonDACCountries"


def _donor(ref: str) -> dict[str, Any]:
    predicate = {"kind": "category_match", "column": "financingProvider", "values": [ref]}
    return step("filter", _root(), predicates=[predicate])


@pytest.mark.parametrize(
    ("tree", "year", "member", "in_some_years"),
    [
        (_both(_donor(_DAC), _donor(_KOREA)), "1995", _KOREA, _DAC),
        (_both(_donor(_DAC), _donor(_KOREA)), "2010", _KOREA, _DAC),
        (_both(_donor(_DAC), _donor(_KOREA)), "2011", _KOREA, None),
        (_both(_donor(_DAC), _donor(_POLAND)), "2010", _POLAND, _DAC),
        (_both(_donor(_DAC), _donor(_POLAND)), "2021", _POLAND, None),
        (_both(_donor(_NON_DAC), _donor(_TURKEY)), "2021", _TURKEY, _NON_DAC),
        (_both(_donor(_DAC), _donor("country/ROU")), "1995", "country/ROU", None),
        (_both(_less(_donor(_DAC), _donor(_G7)), _donor(_POLAND)), "2010", _POLAND, _DAC),
        (_both(_less(_donor(_DAC), _donor(_G7)), _donor(_GERMANY)), "2021", None, None),
        (_both(_less(_donor(_DAC), _donor(_GERMANY)), _donor(_KOREA)), "1995", _KOREA, _DAC),
    ],
    ids=[
        "joined-later",
        "joined-in-the-year",
        "joined",
        "joined-in-2013",
        "joined-in-2013-and-since",
        "a-member-no-source-dates",
        "one-the-total-counts-in-every-year",
        "beside-others-taken",
        "taken",
        "joined-later-beside-another-taken",
    ],
)
def test_a_donor_is_surely_in_a_total_of_donors_only_from_a_year_a_source_gives(
    tree, year, member, in_some_years
):
    donors = (_DAC, _NON_DAC, _G7, _GERMANY, _KOREA, _POLAND, _TURKEY, "country/ROU")
    data = _flows(*((donor, _KENYA, 9.0) for donor in donors), period=year)
    _, result = _run(tree, data)

    found = result.evaluation.counted_twice.found
    assert (found and (found.member, found.in_some_years)) == (member and (member, in_some_years))


@pytest.mark.parametrize(
    ("period", "in_some_years"), [("2020/2024", None), ("2024", None), ("2005/2024", _EU)]
)
@pytest.mark.parametrize("swapped", [False, True])
def test_two_periods_share_the_days_from_the_later_start_on(period, in_some_years, swapped):
    overlaps = place_overlaps.PlaceOverlaps(reads=_reads())
    known = dataclasses.replace(
        _KNOWN, places=overlaps, shared_in=lambda _role, *pair: overlaps.shared_in(*pair)
    )
    periods = (period, "2010/2024") if swapped else ("2010/2024", period)
    frame = _places((_EU, 9.0, periods[0]), (_CROATIA, 1.0, periods[1]))
    found = _added_up(frame, by=[], memberships=known)

    assert (found.member, found.in_some_years) == (_CROATIA, in_some_years)


_NET_ODA = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_GROSS_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_DAC1_ODA = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal"
_GRANT_EQUIVALENT = "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal"
_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"
_CRS = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110"
    "_CRSCooperationModalityB01_CRSPurposeCode"
)
_HEALTH, _EDUCATION = f"{_CRS}12220_Nominal", f"{_CRS}11220_Nominal"
_US, _UK, _FRANCE, _GERMANY, _SAUDI = (
    f"country/{code}" for code in ("USA", "GBR", "FRA", "DEU", "SAU")
)
_GATES, _DAC, _G7 = "GatesFoundation", "DACCountriesTotal", "GroupOfSeven"
_OFFICIAL, _AFRICA, _DEVELOPING = "DACOfficialDonors", "DACAfrica", "DACDevelopingCountries"
_EVERY_DONOR = (_US, _UK, _FRANCE, _GERMANY, _SAUDI, _GATES)

type _Side = tuple[tuple[str, ...], tuple[str, ...], str | tuple[str, ...] | None]
"""The series, the donors and the recipient, or each of several, that one side of a share adds. A side with no recipient
is of a table that names none."""


@pytest.fixture(scope="module")
def every_series() -> CodeIndex:
    return load_index(INDEX_FIXTURE)


def _side(side: _Side, *, role: str) -> Feed:
    series, givers, given = side
    recipients = given if isinstance(given, tuple) else (given,)
    cells = list(product(series, givers, recipients))
    columns = {
        "stat_var": [f"dcid:{name}" for name, *_ in cells],
        role: [giver for _, giver, _ in cells],
        "time_period": ["2021"] * len(cells),
    }
    if given is not None:
        columns["financingRecipient"] = [recipient for *_, recipient in cells]
    table = pa.table(columns)
    roles = [name for name in columns if name not in ("stat_var", "time_period")]
    frame = SimpleNamespace(
        table=table, columns=table.column_names, metadata=SimpleNamespace(entity_roles=roles)
    )
    return Feed(
        frame=cast("Any", frame), amounts=None, rows=table, on={"time_period": "time_period"}
    )


def _knowing_series(index: CodeIndex) -> Memberships:
    known = counted_twice.run_memberships(
        codes=index,
        reads=counted_twice.OverlapReads(enrichment=_reads()),
        roots=[],
        frames={},
    )
    return dataclasses.replace(known, series=counted_twice.series_facts(index, unlisted={}))


def _fault_of(part: _Side, whole: _Side, *, index: CodeIndex, role: str) -> ShareFault | None:
    divisor = dataclasses.replace(_side(whole, role=role), whole=True)
    counted = fed(pa.table({"time_period": ["2021"]}), [_side(part, role=role)], divisor=divisor)
    found = amounts.part_of_no_whole(counted, memberships=_knowing_series(index))
    assert found.found is not None or found.cut is None
    return found.found and found.found.fault


_NONE_KNOWN, _SOME = ShareFault.NOT_KNOWN, ShareFault.PARTLY


@pytest.mark.parametrize(
    ("part", "whole", "fault"),
    [
        (((_NET_ODA,), (_US,), _UGANDA), ((_NET_ODA,), (_OFFICIAL,), _UGANDA), None),
        (((_NET_ODA,), (_GATES,), _UGANDA), ((_NET_ODA,), (_OFFICIAL,), _UGANDA), _NONE_KNOWN),
        (((_GRANT_EQUIVALENT,), (_FRANCE,), None), ((_GRANT_EQUIVALENT,), (_DAC,), None), None),
        (
            ((_NET_ODA, _IMPUTED), (_G7,), _AFRICA),
            ((_NET_ODA, _IMPUTED), (_G7,), _DEVELOPING),
            None,
        ),
        (((_NET_ODA,), (_GERMANY,), _KENYA), ((_NET_ODA,), _EVERY_DONOR, _KENYA), None),
        (((_NET_ODA,), (_US, _UK), _KENYA), ((_NET_ODA,), _EVERY_DONOR, _KENYA), None),
        (((_HEALTH,), _EVERY_DONOR, _KENYA), ((_GROSS_ODA,), _EVERY_DONOR, _KENYA), None),
        (((_HEALTH,), _EVERY_DONOR, _KENYA), ((_NET_ODA,), _EVERY_DONOR, _KENYA), None),
        (((_EDUCATION,), _EVERY_DONOR, _KENYA), ((_NET_ODA,), (_US, _UK), _KENYA), _SOME),
        (((_GRANT_EQUIVALENT,), (_SAUDI,), None), ((_GRANT_EQUIVALENT,), _EVERY_DONOR, None), None),
        (((_DAC1_ODA,), (_UK,), None), ((_DAC1_ODA,), (_DAC,), None), None),
        (((_NET_ODA,), (_US,), _KENYA), ((_DAC1_ODA,), (_US,), None), None),
        (
            ((_NET_ODA,), (_US,), _AFRICA),
            ((_NET_ODA,), (_US,), (_KENYA, _NIGERIA)),
            _NONE_KNOWN,
        ),
        (((_NET_ODA,), (_US,), _AFRICA), ((_NET_ODA,), (_US,), _KENYA), _SOME),
        (((_GROSS_ODA,), (_US,), _KENYA), ((_GROSS_ODA,), _EVERY_DONOR, _KENYA), None),
        (((_NET_ODA,), (_US,), _NIGERIA), ((_NET_ODA,), (_OFFICIAL,), _NIGERIA), None),
        (((_EDUCATION,), (_US,), _KENYA), ((_HEALTH,), (_US,), _KENYA), ShareFault.OUTSIDE),
        (((_NET_ODA,), (_US,), _KENYA), ((_NET_ODA,), (_UK,), _KENYA), ShareFault.OUTSIDE),
        (((_NET_ODA,), (_US,), _KENYA), ((_HEALTH,), (_US,), _KENYA), ShareFault.REVERSED),
    ],
    ids=[
        "a-donor-of-official-aid",
        "a-private-donor-of-official-aid",
        "a-donor-of-the-dac",
        "a-region-of-developing-countries",
        "a-donor-of-all-listed",
        "two-donors-of-all-listed",
        "health-of-gross-aid",
        "health-of-net-aid",
        "education-of-fewer-donors-aid",
        "saudi-arabia-of-all-listed",
        "a-donor-of-the-dac-in-dac1",
        "aid-to-a-country-of-all-a-donor-gives",
        "a-region-of-its-countries",
        "a-region-of-one-of-its-countries",
        "a-donor-of-gross-aid",
        "a-donor-of-official-aid-to-another",
        "a-sector-of-another",
        "a-donor-of-another",
        "all-aid-of-health",
    ],
)
def test_a_share_that_people_ask_for_is_not_refused(part, whole, fault, every_series):
    """Aid as the shares people ask for take it, and three that divide by something else. A
    private donor is in no total of official ones, and aid to one country is of a table that DAC1's
    total does not name."""
    found = _fault_of(part, whole, index=every_series, role="financingProvider")

    assert found == fault


@pytest.mark.parametrize(
    ("place", "whole", "fault"),
    [
        (_NIGERIA, _WORLD, None),
        (_NIGERIA, _KENYA, ShareFault.OUTSIDE),
    ],
)
@pytest.mark.parametrize(
    "series", ["Count_Person", "Amount_EconomicActivity_GrossDomesticProduction_Nominal"]
)
def test_a_share_of_the_world_is_sound(place, whole, fault, series, every_series):
    """Neither variable is one that the code index lists."""
    sides = [((series,), (each,), None) for each in (place, whole)]

    assert _fault_of(*sides, index=every_series, role="observationAbout") == fault


type _Given = tuple[str, str, str, str]
"""A series, a donor, a recipient and a year."""

_FROM, _TO = "2024", "2025"
_DONORS = (
    _US,
    *(
        f"country/{code}"
        for code in ["GBR", "FRA", "DEU", "JPN", "CAN", "ITA", "ESP", "NLD", "BEL", "SWE"]
    ),
)
_RECIPIENTS = (
    _KENYA,
    *(f"country/{code}" for code in ["NGA", "ETH", "TZA", "UGA", "GHA", "SEN", "MLI"]),
)


@pytest.fixture(scope="module")
def sectors(every_series: CodeIndex) -> list[str]:
    """Aid by purpose and type of finance, many of whose series may share amounts."""
    names = sorted(
        row.dcid
        for row in every_series.statvars
        if re.fullmatch(
            r"Amount_\w*Gross_Disb\w*CRSTypeOfFlow10_CRSTypeOfFinance\w*PurposeCode1[23]\d*_Nominal",
            row.dcid,
        )
        and "IATI" not in row.dcid
    )
    return random.Random(3).sample(names, 60)


def _cells(
    series: Iterable[str], donors: Iterable[str], recipients: Iterable[str], *, some: float = 1
) -> list[_Given]:
    chosen = random.Random(1)
    each = product(series, donors, recipients, (_FROM, _TO))
    return [cell for cell in each if chosen.random() < some]


def _share_of(part: list[_Given], whole: list[_Given], *, of_changes: bool) -> Amounts:
    """The share of the first in the second, in the last year or in the change to it."""

    def counted(cells: list[_Given]) -> tuple[CountedRows, ...]:
        names = ("stat_var", "financingProvider", "financingRecipient", "time_period")
        columns = zip(*((f"dcid:{series}", *rest) for series, *rest in cells), strict=True)
        source = pa.table(dict(zip(names, map(list, columns), strict=True)))
        sides = []
        for year in (_TO, _FROM) if of_changes else (_TO,):
            rows = pa.array([at for at, cell in enumerate(cells) if cell[-1] == year], pa.int32())
            value = pa.array([0] * len(rows), pa.int32())
            sides.append(
                CountedRows(
                    source=source,
                    rows=rows,
                    values=value,
                    sides=value,
                    in_part=of_changes,
                    taken=year == _FROM,
                )
            )
        return tuple(sides)

    one, ours = pa.array([0], pa.int32()), counted(part)
    divisors = Divisors(
        parts=counted(whole), sums=one, values=one, counted=ours, quotients=one, whole=True
    )
    return Amounts(parts=ours, divisors=(divisors,))


@pytest.mark.parametrize("of_changes", [False, True], ids=["amounts", "changes"])
@pytest.mark.parametrize(
    "kept",
    [
        lambda cell, series: cell[1] == _US,
        lambda cell, series: cell[2] == _KENYA,
        lambda cell, series: cell[0] in series[:3],
    ],
    ids=["a-donor", "a-recipient", "sectors"],
)
def test_a_share_of_aid_by_sector_is_known_to_be_one(kept, of_changes, sectors, every_series):
    whole = _cells(sectors, _DONORS, _RECIPIENTS, some=0.5)
    part = [cell for cell in whole if kept(cell, sectors)]
    share = _share_of(part, whole, of_changes=of_changes)

    assert amounts.part_of_no_whole(share, memberships=_knowing_series(every_series)) == Checked()


@pytest.mark.parametrize("recipient", [_DEVELOPING, _KENYA])
@pytest.mark.parametrize(
    ("donors", "less", "whole"),
    [((_DAC,), _US, _DAC), ((_DAC,), _US, _OFFICIAL), (_DONORS, _US, _DAC)],
    ids=["a-donor", "of-another-group", "of-those-added"],
)
def test_the_change_of_a_total_less_a_donor_is_in_that_of_the_total(
    donors, less, whole, recipient, sectors, every_series
):
    every = _share_of(
        _cells(sectors, donors, (recipient,)),
        _cells(sectors, (whole,), (recipient,)),
        of_changes=True,
    )
    alone = _cells(sectors, (less,), (recipient,))
    away = _share_of(alone, alone, of_changes=True)
    left = (
        *(every.parts or ()),
        *(dataclasses.replace(each, taken=not each.taken) for each in away.parts or ()),
    )
    divisors = tuple(dataclasses.replace(each, counted=left) for each in every.divisors)
    share = dataclasses.replace(every, parts=left, divisors=divisors)

    assert amounts.part_of_no_whole(share, memberships=_knowing_series(every_series)) == Checked()


@pytest.mark.parametrize(
    ("without", "fault", "lacking"),
    [
        (lambda cell: cell[1] == _US, ShareFault.OUTSIDE, None),
        (lambda cell: cell[2] == _KENYA, ShareFault.PARTLY, (_KENYA, _TO)),
        (lambda cell: cell[1] == _US and cell[3] == _FROM, ShareFault.PARTLY, (_US, _FROM)),
    ],
    ids=["the-donor", "a-recipient", "the-donor-in-the-first-year"],
)
def test_a_share_of_a_change_that_lacks_some_of_its_part_says_so(
    without, fault, lacking, sectors, every_series
):
    every = _cells(sectors[:4], _DONORS[:3], _RECIPIENTS[:3])
    part = [cell for cell in every if cell[1] == _US]
    whole = [cell for cell in every if not without(cell)]
    share = _share_of(part, whole, of_changes=True)
    found = amounts.part_of_no_whole(share, memberships=_knowing_series(every_series)).found

    assert found is not None and found.fault == fault
    assert ((*found.refs, found.period) if found.lacking else None) == lacking


@pytest.mark.parametrize("of_changes", [False, True], ids=["amounts", "changes"])
@pytest.mark.parametrize(
    ("part", "whole", "fault"),
    [
        ((_DONORS, (_AFRICA,)), (_DONORS, (_DEVELOPING,)), None),
        ((_DONORS, _RECIPIENTS), (_DONORS, (_DEVELOPING,)), None),
        (((_US,), _RECIPIENTS), ((_DAC,), _RECIPIENTS), None),
        (((_US,), _RECIPIENTS), ((_DAC,), (_DEVELOPING,)), None),
        (((_SAUDI,), (_KENYA,)), ((_DAC,), (_KENYA,)), ShareFault.NOT_KNOWN),
    ],
    ids=["a-region", "countries", "a-donor", "a-donor-to-countries", "a-donor-not-in-it"],
)
def test_a_share_of_the_total_of_a_group_is_known_where_the_group_has_it(
    part, whole, fault, of_changes, sectors, every_series
):
    series = sectors if fault is None else sectors[:1]
    share = _share_of(*(_cells(series, *side) for side in (part, whole)), of_changes=of_changes)
    checked = amounts.part_of_no_whole(share, memberships=_knowing_series(every_series))

    assert checked.cut is None
    assert (checked.found and checked.found.fault) == fault


_EU_DONOR, _EU_MEMBERS = "EuropeanUnionInstitutions", "DACEUMembers"
_DAC1_MULTILATERAL = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType2000_Nominal"
_DAC1_BILATERAL = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal"
_ALL = "DACAllRecipients"


@pytest.mark.parametrize(
    ("ours", "donor", "to", "theirs", "period", "funded"),
    [
        (_DAC1_ODA, _FRANCE, None, _DAC1_ODA, "2021", True),
        (_GRANT_EQUIVALENT, _FRANCE, None, _GRANT_EQUIVALENT, "2021", True),
        (_NET_ODA, _FRANCE, _ALL, _NET_ODA, "2021", True),
        (_DAC1_MULTILATERAL, _FRANCE, None, _DAC1_ODA, "2021", True),
        (_DAC1_MULTILATERAL, _FRANCE, None, _DAC1_MULTILATERAL, "2021", False),
        (_DAC1_BILATERAL, _FRANCE, None, _DAC1_ODA, "2021", None),
        (_NET_ODA, _FRANCE, "country/KEN", _NET_ODA, "2021", None),
        (_HEALTH, _FRANCE, "country/KEN", _HEALTH, "2021", None),
        (_IMPUTED, _FRANCE, "country/KEN", _NET_ODA, "2021", False),
        (_DAC1_ODA, _DAC, None, _DAC1_ODA, "2021", True),
        (_DAC1_ODA, _G7, None, _DAC1_ODA, "2021", True),
        (_DAC1_ODA, _EU_MEMBERS, None, _DAC1_ODA, "2021", True),
        (_DAC1_ODA, _UK, None, _DAC1_ODA, "2022", True),
        (_DAC1_ODA, _US, None, _DAC1_ODA, "2021", None),
        (_DAC1_ODA, "country/HRV", None, _DAC1_ODA, "2012", None),
        (_DAC1_ODA, "country/TUR", None, _DAC1_ODA, "2023", True),
    ],
)
def test_a_figure_with_what_its_donor_pays_the_eu_institutions_beside_their_own(
    ours, donor, to, theirs, period, funded, every_series
):
    """`funded` is `None` where nothing is counted twice, and false where it only may be."""
    rows = pa.array([0], pa.int32())
    parts = []
    for series, giver in ((theirs, _EU_DONOR), (ours, donor)):
        cells = {"stat_var": f"dcid:{series}", "time_period": period, "financingProvider": giver}
        cells |= {} if to is None else {"financingRecipient": to}
        source = pa.table({name: [cell] for name, cell in cells.items()})
        parts.append(CountedRows(source=source, rows=rows, values=rows, sides=rows))
    memberships = _knowing_series(every_series)

    found = amounts.counted_twice(Amounts(parts=tuple(parts)), memberships=memberships).found

    assert (found and found.funded) == funded
    assert not funded or (found.donors, found.refs) == ((donor, _EU_DONOR), ())


_FCDO, _UNDER_FCDO, _DEFRA = "ForeignCommonwealthAndDevelopmentOffice", "UnderTheFCDO", "DEFRA"
_IATI_DATA = "dataset/InternationalAidTransparencyInitiative"
_CRS_DATA = "provenance/OECDCreditorReportingSystem"


@pytest.fixture
def with_agencies(every_series, monkeypatch) -> CodeIndex:
    """The index with two ministries under the United Kingdom, and an agency under one of them."""
    office = every_series.parties[_FCDO]
    parents = {_FCDO: _UK, _DEFRA: _UK, _UNDER_FCDO: _FCDO}
    under = {
        ref: dataclasses.replace(office, dcid=ref, parent=parent) for ref, parent in parents.items()
    }
    monkeypatch.setattr(every_series, "parties", {**every_series.parties, **under})
    return every_series


@pytest.mark.parametrize("theirs", [_HEALTH, _GROSS_ODA], ids=["one-series", "a-wider-series"])
@pytest.mark.parametrize(
    ("one", "other", "warned"),
    [
        ((_FCDO, _IATI_DATA), (_UK, _CRS_DATA), True),
        ((_UNDER_FCDO, _IATI_DATA), (_UK, _CRS_DATA), True),
        ((_UNDER_FCDO, _IATI_DATA), (_FCDO, _CRS_DATA), True),
        ((_FCDO, _IATI_DATA), (_DAC, _CRS_DATA), True),
        ((_UNDER_FCDO, _IATI_DATA), (_DAC, _CRS_DATA), True),
        ((_FCDO, _IATI_DATA), (_UK, None), True),
        ((_UNDER_FCDO, _IATI_DATA), (_FCDO, _IATI_DATA), False),
        ((_FRANCE, _CRS_DATA), (_GERMANY, _CRS_DATA), False),
        ((_FCDO, _IATI_DATA), (_FRANCE, _CRS_DATA), False),
        ((_FCDO, _IATI_DATA), (_DEFRA, _CRS_DATA), False),
    ],
    ids=[
        "its-country",
        "its-country-two-levels-up",
        "the-agency-above",
        "a-total-with-its-country",
        "a-total-with-its-country-two-levels-up",
        "a-dataset-not-named",
        "the-agency-above-in-one-dataset",
        "two-countries",
        "another-country",
        "another-agency-of-its-country",
    ],
)
def test_an_agency_beside_what_it_is_a_part_of_may_be_counted_twice(
    one, other, warned, theirs, with_agencies
):
    rows = pa.array([0], pa.int32())
    parts = []
    for series, (donor, source_data) in ((_HEALTH, one), (theirs, other)):
        cells = {
            "stat_var": f"dcid:{series}",
            "time_period": "2021",
            "financingProvider": donor,
            "financingRecipient": _KENYA,
            "provenance": source_data,
        }
        source = pa.table({name: pa.array([cell], pa.string()) for name, cell in cells.items()})
        parts.append(CountedRows(source=source, rows=rows, values=rows, sides=rows))
    added, known = Amounts(parts=tuple(parts)), _knowing_series(with_agencies)

    checked = amounts.counted_twice(added, memberships=known)
    found = checked.found

    assert checked.cut is None
    assert (found and set(found.refs)) == ({one[0], other[0]} if warned else None)
    assert found is None or (found.certain, found.member) == (False, None)
    unrelated = dataclasses.replace(known, series=None)
    assert amounts.counted_twice(added, memberships=unrelated) == Checked()
