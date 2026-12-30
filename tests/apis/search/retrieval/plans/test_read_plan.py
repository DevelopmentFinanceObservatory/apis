"""Resolve plans an answer's preview read once, from the members and entities the preview
reads, and coverage follows that plan."""

from __future__ import annotations

import functools
import gc
import itertools
import weakref
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

import dfo_apis.search.retrieval.plans.read_plan as read_plan
from dfo_apis.search.families.series.facts import FiveTuple
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.values.measure_election import SeriesRows, ServedRows, served_rows
from dfo_apis.search.models.spec.coverage import CoverageBreadth, CoverageExact
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.search.reading.words.dates import DateRequest, TrailingSpan
from dfo_apis.search.retrieval.download import download_facts, pair_extent
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.role_resolve import elect_admitted_role_class, role_plan
from dfo_apis.search.retrieval.materialise.role_scope import discover_role_scope, pair_series
from dfo_apis.search.retrieval.plans import plan_kinds, plan_series
from dfo_apis.search.retrieval.plans.coverage import CoverageForm, answer_coverage, answer_headline
from dfo_apis.search.retrieval.plans.facet_policy import (
    NO_DECLARED_POLICIES,
    read_declared_policies,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
    PlanSeries,
    plan_window,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    NoYearsToRead,
    WindowGap,
    asked_years,
    plan_role_read,
    plan_standard,
    plan_years,
    read_range,
    served_dates,
    unserved_entities,
    window_gap,
)
from dfo_apis.search.retrieval.units.conversion import UNDECIDED, CountedConversion
from dfo_apis.search.retrieval.units.unit_refs import unit_prices
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    FacetMetadata,
    RoleNames,
    YearHorizon,
)
from dfo_data_tools.materialise.conversion.series_conversion import series_key
from dfo_data_tools.materialise.facets.candidates import (
    ElectedDataset,
    bound_variable_breadth,
    coverage_probe,
)
from dfo_data_tools.materialise.facets.group_facets import group_served
from search.engine.app import _note_breadth_fallback
from search.engine.region.convertibility import _served_keys
from search.engine.region.facets import FacetAdmission, answer_facets, filter_answer
from search.engine.region.observations import party_totals
from search.engine.region.observations.bulk_role_series import (
    _bulk_role_series,
    _plan_role_bulk_fetch,
)
from search.engine.region.observations.fetch import _dispatched_series, _dispatches
from search.engine.region.observations.party_totals import LeftOutTotals
from search.engine.region.option_coverage import RoleServedFilter
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient, plan_observations
from tests.apis.search.support._harness import lead_selected
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_TOTAL = "TEST/PreviewRoute_Total"
_HEALTH = "TEST/PreviewRoute_BySector_Health"
_CONSTRAINTS = {_TOTAL: {}, _HEALTH: {"sector": "Health"}}


@dataclass(frozen=True)
class _Constraints:
    """Member facts that read only what the plan and the role-class election need: resolved
    constraints, one declared role and an elected dataset, none by default."""

    constraints: dict[str, str] = field(default_factory=dict)
    dataset: ElectedDataset | None = None

    def constraints_known(self) -> bool:
        return True

    def read_constraints(self) -> dict[str, str]:
        return dict(self.constraints)

    def read_unresolved_constraints(self) -> frozenset[str]:
        return frozenset()

    def read_declared_roles(self) -> tuple[str, ...]:
        return ("debtor",)

    def read_dataset(self) -> ElectedDataset | None:
        return self.dataset


_FAMILY_FACTS = {sv: _Constraints(c) for sv, c in _CONSTRAINTS.items()}


def _recipients(count: int) -> list[str]:
    return [f"country/R{i:03d}" for i in range(count)]


def _plan(sv_dcids, entity_lists) -> ReadPlan:
    return plan_role_read(
        sv_dcids,
        entity_lists,
        years=None,
        read_years=None,
        candidates=lambda members: {},
        series_count=lambda members: 0,
        pair_series=lambda members: [],
        member_probes=lambda members: {},
        roles=PlanRoles(bound={}, role_names={"recipient": "debtor"}),
        elect=lambda plan: {},
        declared=NO_DECLARED_POLICIES,
    )


def _elected(sv_dcids: list[str]) -> list[str]:
    """The members the role path's one reducer, the role-class election, hands the plan."""
    elected = elect_admitted_role_class(sv_dcids, _FAMILY_FACTS, ["destination"], ())
    assert elected is not None
    return elected


def test_the_plan_reads_the_members_the_role_class_election_keeps() -> None:
    """A total and its health part at 70 recipients are 140 pairs. The election keeps the
    total, so the preview reads 70 pairs, within the 120-pair cap. The plan reduces nothing
    itself: handed both members it counts 140 pairs and reads in bulk."""
    recipients = _recipients(70)
    assert 2 * len(recipients) > observation_settings().obs_preview_max_pairs

    assert _elected([_TOTAL, _HEALTH]) == [_TOTAL]
    plan = _plan(_elected([_TOTAL, _HEALTH]), [recipients])
    assert isinstance(plan, PairPlan) and plan.members == (_TOTAL,)
    handed_both = _plan([_TOTAL, _HEALTH], [recipients])
    assert isinstance(handed_both, BulkPlan) and handed_both.members == (_TOTAL, _HEALTH)
    over_cap = _recipients(observation_settings().obs_preview_max_pairs + 1)
    assert isinstance(_plan(_elected([_TOTAL, _HEALTH]), [over_cap]), BulkPlan)


def test_the_pair_count_multiplies_each_bound_roles_entities() -> None:
    """One member at 11 donors and 11 recipients is 121 pairs, over the cap."""
    assert isinstance(_plan(["sv"], [_recipients(11), _recipients(11)]), BulkPlan)
    assert isinstance(_plan(["sv"], [_recipients(11)]), PairPlan)


def test_an_open_role_reads_in_bulk_when_its_series_pass_the_cap() -> None:
    """One debtor bound and the creditors open is one bound pair, but the preview reads one
    series per creditor: 121 creditors with data send it to the bulk read, decided from the
    series count before any series is built."""
    debtor = ("debtor", "country/D")
    built: list[int] = []

    def series(creditors: int) -> list[PlanSeries]:
        built.append(creditors)
        return [
            PlanSeries(
                stat_var="sv",
                role_tuple=(debtor, ("creditor", f"country/C{i}")),
                candidates=(_facet("f1", range(2020, 2022)),),
            )
            for i in range(creditors)
        ]

    def plan(creditors: int) -> ReadPlan:
        return plan_role_read(
            ["sv"],
            [["country/D"]],
            years=None,
            read_years=None,
            candidates=lambda members: {},
            series_count=lambda members: creditors,
            pair_series=lambda members: series(creditors),
            member_probes=lambda members: {},
            roles=PlanRoles(bound={}, role_names={"recipient": "debtor", "donor": "creditor"}),
            elect=lambda plan: {},
            declared=NO_DECLARED_POLICIES,
        )

    cap = observation_settings().obs_preview_max_pairs
    assert isinstance(plan(cap), PairPlan)
    assert built == [cap]
    assert isinstance(plan(cap + 1), BulkPlan)
    assert built == [cap]


def test_named_destinations_plan_on_the_members_the_preview_reads() -> None:
    """Resolve records the per-pair plan for a total and part at 70 recipients: the
    election keeps the total alone, so the plan reads 70 pairs where both members would send
    it to bulk."""
    recipients = _recipients(70)
    index = build_coverage_index(
        [
            (sv, "f1", ABSENT_ENTITY, recipient, [2024])
            for sv in (_TOTAL, _HEALTH)
            for recipient in recipients
        ],
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in (_TOTAL, _HEALTH)},
    )

    plan = role_plan(
        _elected([_TOTAL, _HEALTH]),
        member_facts=_FAMILY_FACTS,
        names={"destination": "debtor"},
        subject_dcids=recipients,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(recipients)},
        years=read_plan.role_years(None, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    assert isinstance(plan, PairPlan) and plan.members == (_TOTAL,)
    assert {s.stat_var for s in plan.series} == {_TOTAL}
    assert plan.series[0].rows == (recipients[0], None)


def test_a_named_destination_plan_reads_a_member_whose_constraints_are_unknown_beside_the_total():
    """The election keeps a member whose constraints are unknown beside the total, as the
    mint's walk does, and the plan reads both. Reduced again by resolved constraints alone,
    the unread member would read as asserting nothing and displace the total."""
    unread = "TEST/PreviewRoute_Unread"
    total_arcs = {
        "constraintProperties": {"nodes": [{"dcid": "flowType"}]},
        "observationProperties": {"nodes": [{"dcid": "debtor"}]},
        "flowType": {"nodes": [{"dcid": "X"}]},
    }
    facts = {_TOTAL: ArcsMemberFacts(arcs=total_arcs), unread: ArcsMemberFacts(arcs={})}
    assert facts[unread].constraints_known() is False
    index = build_coverage_index(
        [
            (sv, "f1", ABSENT_ENTITY, debtor, [2024])
            for sv in (_TOTAL, unread)
            for debtor in _DEBTORS
        ],
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in (_TOTAL, unread)},
    )

    elected = elect_admitted_role_class([_TOTAL, unread], facts, ["destination"], ())
    plan = role_plan(
        elected or [],
        member_facts=facts,
        names={"destination": "debtor"},
        subject_dcids=_DEBTORS,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(_DEBTORS)},
        years=read_plan.role_years(None, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    assert elected == [_TOTAL, unread]
    assert plan.members == (_TOTAL, unread)
    assert read_plan.minimal_constraint_svs(
        elected, {sv: member.read_constraints() for sv, member in facts.items()}
    ) == [unread]


# Kenya's pair holds `f-a` from one import to 2024, Norway's `f-b` from another to 2022.
_DISCOVERY_ROWS = [
    ("V", "f-a", ABSENT_ENTITY, "country/KEN", list(range(2010, 2025))),
    ("V", "f-b", ABSENT_ENTITY, "country/NOR", list(range(2010, 2023))),
]
_DISCOVERY_METADATA = {
    "f-a": FacetMetadata(provenance_id="dc/base/ImportA"),
    "f-b": FacetMetadata(provenance_id="dc/base/ImportB"),
}


def _discover(max_pairs: int, search_settings) -> Materialised:
    search_settings(obs_preview_max_pairs=max_pairs)
    index = build_coverage_index(
        _DISCOVERY_ROWS,
        role_names={"V": RoleNames(donor=None, recipient="debtor")},
        facet_metadata=_DISCOVERY_METADATA,
    )
    result = discover_role_scope(
        surviving_svs=["V"],
        admitted_dcids=["V"],
        member_facts={},
        member_population_exact=True,
        open_flow_axis="destination",
        role_name="debtor",
        opposite_role_name=None,
        opposite_dcids=(),
        facet_filters={},
        date_request=DateRequest(window=None, latest=True),
        coverage_snapshot=FakeCoverageService(index).snapshot(),
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(result, Materialised)
    return result


def _sources(result: Materialised) -> int:
    assert isinstance(result.coverage, CoverageBreadth)
    return next(d.count for d in result.coverage.dimensions or [] if d.label == "sources")


def test_discovery_within_the_cap_serves_one_group_across_its_pairs(search_settings) -> None:
    """Two discovered recipients fit the cap, and the variable serves one group at every
    pair: each import covers one recipient, so the one holding more observations leads.
    Kenya's `f-a` serves, Norway's `f-b` does not, and the answer cites one source and
    dates its latest values 2024."""
    result = _discover(120, search_settings)

    plan = result.read_plan
    assert isinstance(plan, PairPlan) and plan.members == ("V",)
    assert {facet_id for s in plan.series for facet_id in s.group_ids} == {"f-a"}
    assert [s.role_tuple for s in plan.uncovered] == [(("debtor", "country/NOR"),)]
    assert _sources(result) == 1
    assert result.coverage.window == TimeWindow(start_year=2024, end_year=2024)
    assert result.headline is not None
    assert (result.headline.year, result.headline.series) == (2024, 1)


def test_discovery_above_the_cap_covers_the_one_elected_facet(search_settings) -> None:
    """Above the cap one facet serves every pair: `f-a` leads on observations, so one
    source counts and the window is its latest year."""
    result = _discover(1, search_settings)

    plan = result.read_plan
    assert isinstance(plan, BulkPlan)
    assert (plan.members, plan.years, plan.facet_id) == (("V",), "latest", "f-a")
    assert _sources(result) == 1
    assert result.coverage.window == TimeWindow(start_year=2024, end_year=2024)


# A one-role variable at three named debtors, read 2015 to 2020. `fA` holds AAA through the
# window but BBB and CCC only before it; `fB` holds AAA and BBB inside it. Both are in USD.
_FLOW = "TEST/PreviewRoute_Flow"
_AAA, _BBB, _CCC = "country/AAA", "country/BBB", "country/CCC"
_BULK_ROWS = [
    (_FLOW, "fA", ABSENT_ENTITY, _AAA, list(range(2010, 2021))),
    (_FLOW, "fA", ABSENT_ENTITY, _BBB, list(range(2000, 2006))),
    (_FLOW, "fA", ABSENT_ENTITY, _CCC, list(range(2000, 2006))),
    (_FLOW, "fB", ABSENT_ENTITY, _AAA, list(range(2015, 2021))),
    (_FLOW, "fB", ABSENT_ENTITY, _BBB, list(range(2015, 2021))),
]
_WINDOW = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
_YEARS = [str(y) for y in range(2015, 2021)]


def _bulk_named_answer(search_settings, metadata: dict[str, FacetMetadata]):
    search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _BULK_ROWS,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata=metadata,
    )
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB, _CCC],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB, _CCC})},
        years=read_plan.role_years(_WINDOW, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    return index, plan


def _read_facets(plan: BulkPlan, sv_dcids: list[str]) -> set[str]:
    """The facet ids the bulk read requests for `plan`, the same in each of its reads."""
    sdmx = FakeSdmxClient(observations={})
    _bulk_role_series(
        plan, sv_dcids, sdmx=sdmx, graph=FakeGraph(), facet_filter=None, stated_units={}
    )
    (facet_ids,) = {frozenset(call["facet_ids"]) for call in sdmx.series_calls}
    return set(facet_ids)


def _preview_facet(index, plan, unit: str) -> str | None:
    (facet_id,) = _read_facets(
        plan.narrowed(lambda _sv, candidate: candidate.unit == unit), [_FLOW]
    )
    return facet_id


def _filtered_coverage(plan, unit: str):
    """Coverage under a unit filter, as `filter_answer` builds it: the plan narrows to the
    admitted facets and coverage states the narrowed plan."""
    return answer_coverage(
        plan.narrowed(lambda _sv, candidate: candidate.unit == unit), CoverageForm()
    )


def test_named_bulk_election_ranks_the_window_the_preview_reads(search_settings) -> None:
    """Inside 2015 to 2020 `fB` covers two debtors and `fA` one, so resolve elects `fB` as
    the preview does, where lifetime series would elect `fA` over three. A unit filter that
    keeps both leaves coverage and the preview on `fB` and its 12 points."""
    metadata = {
        "fA": FacetMetadata(provenance_id="dc/base/A", unit="USD"),
        "fB": FacetMetadata(provenance_id="dc/base/B", unit="USD"),
    }
    index, plan = _bulk_named_answer(search_settings, metadata)

    assert isinstance(plan, BulkPlan)
    assert plan.facet_id == "fB"
    assert _preview_facet(index, plan, "USD") == "fB"
    coverage = _filtered_coverage(plan, "USD")
    assert isinstance(coverage, CoverageExact)
    assert coverage.observation_count == 12


def test_a_filter_that_drops_the_elected_facet_reelects_alike(search_settings) -> None:
    """A EUR filter removes `fB`, so coverage and the preview both fall back to `fA`, the
    only EUR facet, and coverage counts its one pair's six points in the window."""
    metadata = {
        "fA": FacetMetadata(provenance_id="dc/base/A", unit="EUR"),
        "fB": FacetMetadata(provenance_id="dc/base/B", unit="USD"),
    }
    index, plan = _bulk_named_answer(search_settings, metadata)

    assert plan.facet_id == "fB"
    assert _preview_facet(index, plan, "EUR") == "fA"
    assert plan.narrowed(lambda _sv, c: c.unit == "EUR").facet_id == "fA"
    coverage = _filtered_coverage(plan, "EUR")
    assert isinstance(coverage, CoverageExact)
    assert coverage.observation_count == 6


# A total and its health part at three debtors. The preview reads the total alone.
_DEBTORS = ["country/AAA", "country/BBB", "country/CCC"]
_LATEST = DateRequest(window=None, latest=True)
_FAMILY_ROLES = {sv: RoleNames(donor=None, recipient="debtor") for sv in _CONSTRAINTS}


def test_named_family_coverage_dates_the_total_the_preview_reads() -> None:
    """The total reaches 2022 at every debtor and its health part 2024. The preview reads the
    total alone, so coverage names 2022 with three points and the headline 2022 with three
    series, where counting the part would say 2022 to 2024 and six."""
    index = build_coverage_index(
        [(_TOTAL, "f1", ABSENT_ENTITY, r, list(range(2015, 2023))) for r in _DEBTORS]
        + [(_HEALTH, "f1", ABSENT_ENTITY, r, list(range(2015, 2025))) for r in _DEBTORS],
        role_names=_FAMILY_ROLES,
    )
    plan = role_plan(
        _elected([_TOTAL, _HEALTH]),
        member_facts=_FAMILY_FACTS,
        names={"destination": "debtor"},
        subject_dcids=_DEBTORS,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(_DEBTORS)},
        years=read_plan.role_years(_LATEST, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    assert plan.members == (_TOTAL,)
    coverage = answer_coverage(plan, CoverageForm())
    headline = answer_headline(plan, index, date_request=_LATEST)
    assert isinstance(coverage, CoverageExact)
    assert (coverage.window, coverage.observation_count) == (
        TimeWindow(start_year=2022, end_year=2022),
        3,
    )
    assert headline is not None
    assert (headline.year, headline.series) == (2022, 3)


@pytest.mark.parametrize(
    ("newest", "year"),
    [(2022, 2022), (2019, None)],
    ids=["inside-the-asked-years", "only-before-them"],
)
def test_a_trailing_request_keeping_its_years_heads_its_answer_inside_them(
    newest: int, year: int | None
) -> None:
    """ "The last five years" read in 2025 names 2021 to 2025 and reads every span it may
    settle on, back to 2014. An answer that keeps that request is headed by the latest year
    its rows reach inside 2021 to 2025, naming those years; rows that end in 2019 head
    nothing."""
    index = build_coverage_index(
        [(_TOTAL, "f1", ABSENT_ENTITY, r, list(range(2015, newest + 1))) for r in _DEBTORS],
        role_names=_FAMILY_ROLES,
    )
    trailing = DateRequest(
        window=TimeWindow(start_year=2021, end_year=2025),
        latest=False,
        trailing=TrailingSpan(years=5, stale_years=3),
    )
    plan = role_plan(
        [_TOTAL],
        member_facts=_FAMILY_FACTS,
        names={"destination": "debtor"},
        subject_dcids=_DEBTORS,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(_DEBTORS)},
        years=read_plan.role_years(trailing, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    headline = answer_headline(plan, index, date_request=trailing)

    if year is None:
        assert headline is None
    else:
        assert headline is not None
        assert (headline.year, headline.series, headline.named_window) == (
            year,
            3,
            TimeWindow(start_year=2021, end_year=2025),
        )


_ELECTION_DEBTORS = [f"country/E{i:02d}" for i in range(11)]


def _election_rows(sv: str, series_by_year: dict[int, int]) -> list:
    """One series per debtor, the first `series_by_year[year]` debtors holding `year`."""
    return [
        (sv, "f1", ABSENT_ENTITY, debtor, [y for y, held in series_by_year.items() if i < held])
        for i, debtor in enumerate(_ELECTION_DEBTORS[: max(series_by_year.values())])
    ]


def _election_plan(index, sv_dcids: list[str], date_request: DateRequest) -> ReadPlan:
    return role_plan(
        sv_dcids,
        member_facts={sv: _Constraints({"sector": sv}) for sv in sv_dcids},
        names={"destination": "debtor"},
        subject_dcids=_ELECTION_DEBTORS,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(_ELECTION_DEBTORS)},
        years=read_plan.role_years(date_request, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )


def _bulk_reads(plan: BulkPlan) -> list[tuple[list[str], str | list[str]]]:
    """The `(variables, time_period)` of each `role_series` call a bulk preview of `plan`
    makes, in order, against an SDMX that agrees with coverage (`plan_observations`)."""
    sdmx = FakeSdmxClient(observations=plan_observations(plan))
    _bulk_role_series(
        plan,
        list(plan.members),
        sdmx=sdmx,
        graph=FakeGraph(),
        facet_filter=None,
        stated_units={},
    )
    return [(call["variables"], call["time_period"]) for call in sdmx.series_calls]


def _bulk_pairs(plan: BulkPlan) -> dict[str, int]:
    """The pairs a bulk preview of `plan` dispatches for each member."""
    fetch = _plan_role_bulk_fetch(plan)
    return {
        sv: sum(1 for member, _role_tuple in fetch.to_fetch if member == sv)
        for sv in fetch.facet_svs
    }


def _latest_read(plan: PairPlan) -> dict[str, tuple[int | None, int]]:
    """What a per-pair `latest` preview of `plan` reads for each member: the year it names
    beside `LATEST` (`_Dispatch.elected_year`), None for `LATEST` alone, and the series it
    dispatches."""
    read: dict[str, tuple[int | None, int]] = {}
    for dispatch in _dispatches(
        _dispatched_series(plan, plan.members),
        {"debtor": _ELECTION_DEBTORS},
        years=plan.years,
        elected=plan.elected_years or {},
    ):
        year = dispatch.elected_year
        read[dispatch.stat_var] = (year, read.get(dispatch.stat_var, (year, 0))[1] + 1)
    return read


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
@pytest.mark.parametrize(
    ("date_request", "year", "series"),
    [
        pytest.param(_LATEST, 2024, 9, id="latest"),
        pytest.param(
            DateRequest(window=TimeWindow(start_year=2025, end_year=2025), latest=False),
            2025,
            5,
            id="named_year",
        ),
    ],
)
def test_a_latest_headline_and_download_count_the_year_the_held_series_elect(
    monkeypatch, search_settings, bulk: bool, date_request: DateRequest, year: int, series: int
) -> None:
    """Five debtors hold 2025, nine 2024 and eleven 2023. A `latest` answer heads 2024 with
    the nine holding it, its preview reads 2024, in bulk for those nine and per pair beside
    the `LATEST` row of all eleven, and its file and an option's served test count them, on
    both routes, from one election. The series at the newest
    period, or the nine alone, would elect 2025, and the headline keeps the raw counts of
    all three years. A request naming 2025 heads it with five and elects nothing."""
    if bulk:
        search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 5, 2024: 9, 2023: 11}),
        role_names={_TOTAL: RoleNames(donor=None, recipient="debtor")},
    )
    elections: list[object] = []
    elect = index.elected_family_year
    monkeypatch.setattr(
        index, "elected_family_year", lambda **rows: elections.append(rows) or elect(**rows)
    )
    plan = _election_plan(index, [_TOTAL], date_request)
    assert isinstance(plan, BulkPlan if bulk else PairPlan)

    headline = answer_headline(plan, index, date_request=date_request)
    download = download_facts(
        plan,
        index,
        requested_window="latest" if date_request.latest else None,
        conversion=None,
        provenance=None,
    )

    assert headline is not None
    assert (headline.year, headline.series, headline.role_counts) == (
        year,
        series,
        {"debtor": series},
    )
    assert served_dates(plan) == {_TOTAL: (str(year), str(year))}
    assert isinstance(answer_coverage(plan, CoverageForm()), CoverageExact)
    assert len(elections) == (1 if date_request.latest else 0)
    if date_request.latest:
        if isinstance(plan, BulkPlan):
            assert _bulk_pairs(plan) == {_TOTAL: 9}
            # Five pairs end after 2024, so the year is read once more.
            assert _bulk_reads(plan) == [([_TOTAL], "LATEST"), ([_TOTAL], ["2024"])]
        else:
            assert _latest_read(plan) == {_TOTAL: (2024, 11)}
        assert [(c.year, c.series) for c in headline.recent_years] == [
            (2025, 5),
            (2024, 9),
            (2023, 11),
        ]
        ((option, elected),) = RoleServedFilter(
            probe_entities={"debtor": _ELECTION_DEBTORS},
            open_axes=frozenset(),
            years="latest",
            coverage=index,
        ).served_picks({_TOTAL: _Constraints()}, [[_TOTAL]])
        epoch = index.horizon.epoch_year
        assert {rows.years for rows in option.values()} == {1 << (2024 - epoch)}
        assert (len(option), elected) == (series, "2024")
    assert (download.rows, download.series, download.window) == (
        series,
        series,
        TimeWindow(start_year=year, end_year=year),
    )


_AID = "TEST/Count_Aid"
_GRANTS = "TEST/Count_Grants"
_LOANS = "TEST/Count_Loans"
_DEBT = "TEST/Count_Debt"
_COUNT_DATASET = "provenance/TestCount"
_COUNT_TOTAL = "DACTotal"
_COUNT_FRANCE = "country/FRA"
_COUNT_KENYA = "country/KEN"
_COUNT_ROWS = [
    (_AID, "dollars", _COUNT_TOTAL, _COUNT_KENYA, [2020, 2021]),
    (_AID, "dollars", _COUNT_FRANCE, _COUNT_KENYA, [2021, 2022]),
    (_GRANTS, "dollars", _COUNT_FRANCE, _COUNT_KENYA, [2020]),
    (_GRANTS, "projections", _COUNT_FRANCE, _COUNT_KENYA, [2023]),
    (_LOANS, "euros", _COUNT_FRANCE, _COUNT_KENYA, [2021]),
    (_DEBT, "dollars", ABSENT_ENTITY, _COUNT_KENYA, [2021]),
]
_COUNT_ROLES = RoleNames(donor="provider", recipient="recipient")
_COUNT_CONVERSION = CountedConversion(
    tables=cast(Any, None),
    recipe=cast(Any, None),
    natives=frozenset({"USD"}),
    base_year=None,
    deflator_role=None,
    target_role="provider",
    named=frozenset({_COUNT_FRANCE}),
)
_COUNT_CUT = LeftOutTotals.of_identity({"entities": {"destination": [_COUNT_KENYA]}})


@pytest.mark.parametrize(
    ("members", "read", "cut_rows", "counted"),
    [
        pytest.param([_AID, _GRANTS], {}, None, (5, True), id="all-years"),
        pytest.param([_AID, _GRANTS, _DEBT], {}, None, (6, True), id="two-role-classes"),
        pytest.param(
            [_AID, _GRANTS],
            {"years": TimeWindow(start_year=2021, end_year=2023)},
            None,
            (3, True),
            id="range",
        ),
        pytest.param(
            [_AID, _GRANTS],
            {"years": TimeWindow(start_year=2021, end_year=2023, include=["projected"])},
            None,
            (4, True),
            id="range-opt-in",
        ),
        # One group has 2022 and two have 2021, so 2022 has enough of them to be elected.
        pytest.param([_AID, _GRANTS], {"years": "latest"}, None, (1, True), id="latest"),
        pytest.param([_AID], {"facets_pinned": True}, None, (4, False), id="pinned-facet"),
        pytest.param([_AID, _GRANTS], {"bulk_read": True}, None, (5, True), id="bulk-one-facet"),
        pytest.param([_AID, _LOANS], {"bulk_read": True}, None, (5, False), id="bulk-two-facets"),
        pytest.param([_AID, _LOANS], {}, None, (5, True), id="pairs-two-facets"),
        # The conversion's target role leaves out the total, which no single currency names.
        pytest.param([_AID], {"conversion": _COUNT_CONVERSION}, None, (2, True), id="converted"),
        pytest.param(
            [_AID, _LOANS], {"conversion": _COUNT_CONVERSION}, None, (3, False), id="other-unit"
        ),
        pytest.param([_AID], {"conversion": UNDECIDED}, None, (4, False), id="undecided-unit"),
        # The cut empties the total's group, whose cell France is in too.
        pytest.param([_AID, _GRANTS], {"party_totals": _COUNT_CUT}, None, (3, True), id="cut"),
        pytest.param(
            [_AID, _GRANTS], {"party_totals": _COUNT_CUT}, 1, (5, False), id="cut-over-the-limit"
        ),
        pytest.param([], {}, None, (0, True), id="no-members"),
    ],
)
def test_a_count_from_arrays_states_what_the_served_groups_sum_to(
    monkeypatch, members, read, cut_rows, counted
) -> None:
    """`RoleServedFilter.count` states the rows and exactness `served_rows` sums from the
    groups `RoleServedFilter.served_picks` lists for one pick of every member, and builds none of those groups."""
    parties = {
        _COUNT_TOTAL: PartyRow(
            dcid=_COUNT_TOTAL, kind="total", published=((_COUNT_DATASET, "origin"),)
        ),
        _COUNT_FRANCE: PartyRow(
            dcid=_COUNT_FRANCE, kind="party", published=((_COUNT_DATASET, "origin"),)
        ),
    }
    monkeypatch.setattr(
        party_totals,
        "get_index",
        lambda: SimpleNamespace(parties=parties, dataset_of=lambda provenance: provenance),
    )
    if cut_rows is not None:
        monkeypatch.setattr(party_totals, "SAMPLED_CUT_ROWS", cut_rows)
    served_filter = RoleServedFilter(
        **{
            "probe_entities": {"recipient": [_COUNT_KENYA]},
            "open_axes": frozenset({"origin"}),
            "years": None,
            "coverage": build_coverage_index(
                _COUNT_ROWS,
                role_names={
                    **dict.fromkeys((_AID, _GRANTS, _LOANS), _COUNT_ROLES),
                    _DEBT: RoleNames(donor=None, recipient="recipient"),
                },
                facet_metadata={
                    facet: FacetMetadata(
                        provenance_id=_COUNT_DATASET, observation_period="P1Y", unit=unit
                    )
                    for facet, unit in (("dollars", "USDollar"), ("euros", "Euro"))
                }
                | {
                    "projections": FacetMetadata(
                        provenance_id=_IDS,
                        observation_period="P1Y",
                        unit="USDollar",
                        measurement_method="Estimated",
                    )
                },
            ),
            **read,
        }
    )
    facts = {sv: _Constraints() for sv in members}
    ((groups, _elected),) = served_filter.served_picks(facts, [members])
    summed = served_rows(groups)

    def refuse(self, **_fields: object) -> None:
        raise AssertionError("the count builds an observation group")

    monkeypatch.setattr(SeriesRows, "__init__", refuse)

    assert served_filter.count(facts) == summed == ServedRows(*counted)


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
def test_a_two_member_latest_read_serves_the_year_elected_over_both_members(
    search_settings, bulk: bool
) -> None:
    """The total holds 2025 at four of five debtors and would elect it alone. Its health
    part holds 2025 at one of six. Pooled, 2025 is held by five of eleven series and 2024
    by all eleven, so the read elects 2024 for both, as a mint of the two does. The
    headline names 2024 with the eleven series, the preview reads both members in 2024,
    per pair at all eleven series and in bulk in one read naming both, and the file holds
    those eleven rows, on both routes."""
    if bulk:
        search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 4, 2024: 5}) + _election_rows(_HEALTH, {2025: 1, 2024: 6}),
        role_names=_FAMILY_ROLES,
    )
    plan = _election_plan(index, [_TOTAL, _HEALTH], _LATEST)
    assert isinstance(plan, BulkPlan if bulk else PairPlan)
    assert plan.elected_years == {_TOTAL: 2024, _HEALTH: 2024}
    # A plan narrowed by a facet filter elects for itself, here over the same rows.
    assert plan.narrowed(lambda _sv, _candidate: True).elected_years == plan.elected_years
    if isinstance(plan, BulkPlan):
        assert _bulk_pairs(plan) == {_TOTAL: 5, _HEALTH: 6}
        # Both members hold a pair ending after 2024, and one read names both that year.
        assert _bulk_reads(plan) == [
            ([_TOTAL, _HEALTH], "LATEST"),
            ([_TOTAL, _HEALTH], ["2024"]),
        ]
    else:
        assert _latest_read(plan) == {_TOTAL: (2024, 5), _HEALTH: (2024, 6)}
    assert served_dates(plan) == {_TOTAL: ("2024", "2024"), _HEALTH: ("2024", "2024")}
    # A conversion checks each member's rows in the year the read serves.
    assert {
        sv: {block.year for rows in keys.values() for block in rows()}
        for sv, keys in _served_keys(plan).items()
    } == {_TOTAL: {2024}, _HEALTH: {2024}}

    headline = answer_headline(plan, index, date_request=_LATEST)
    download = download_facts(
        plan, index, requested_window="latest", conversion=None, provenance=None
    )

    assert headline is not None
    assert (headline.year, headline.series, headline.role_counts) == (2024, 11, {"debtor": 6})
    assert [(c.year, c.series) for c in headline.recent_years[:2]] == [(2025, 5), (2024, 11)]
    assert (download.rows, download.series, download.window) == (
        11,
        11,
        TimeWindow(start_year=2024, end_year=2024),
    )


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
def test_a_member_the_index_cannot_elect_for_serves_its_newest_year(
    search_settings, bulk: bool
) -> None:
    """Five debtors hold 2025, nine 2024 and eleven 2023, counts that elect 2024. An index
    built in 2022, before every year held, elects no year. The
    preview reads `LATEST` and the answer serves, heads and counts the five series at 2025,
    on both routes. A per-pair read fetches the latest row of all eleven to find that
    period, and a bulk read the five pairs coverage dates in it."""
    if bulk:
        search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 5, 2024: 9, 2023: 11}),
        role_names={_TOTAL: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={"f1": FacetMetadata(provenance_id="dc/base/Ids", observation_period="P1Y")},
        build_year=2022,
    )
    plan = _election_plan(index, [_TOTAL], _LATEST)
    assert isinstance(plan, BulkPlan if bulk else PairPlan)

    headline = answer_headline(plan, index, date_request=_LATEST)
    download = download_facts(
        plan, index, requested_window="latest", conversion=None, provenance=None
    )

    assert plan.elected_years == {}
    if isinstance(plan, BulkPlan):
        assert _bulk_pairs(plan) == {_TOTAL: 5}
        assert _bulk_reads(plan) == [([_TOTAL], "LATEST")]
    else:
        assert _latest_read(plan) == {_TOTAL: (None, 11)}
    assert served_dates(plan) == {_TOTAL: ("2025", "2025")}
    assert headline is not None and (headline.year, headline.series) == (2025, 5)
    assert (download.rows, download.series, download.window) == (
        5,
        5,
        TimeWindow(start_year=2025, end_year=2025),
    )
    # A plan holding no election elects nothing too, and its file holds the same rows.
    assert (
        download_facts(
            replace(plan, elect=None),
            index,
            requested_window="latest",
            conversion=None,
            provenance=None,
        )
        == download
    )


def _lagging_plan(search_settings) -> BulkPlan:
    """A bulk plan whose total and health part elect 2024 together, the total with debtors
    ending after it, so a `latest` read asks `LATEST` and then 2024."""
    search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 5, 2024: 9, 2023: 11})
        + _election_rows(_HEALTH, {2024: 2, 2023: 9, 2022: 11}),
        role_names=_FAMILY_ROLES,
    )
    plan = _election_plan(index, [_TOTAL, _HEALTH], _LATEST)
    assert isinstance(plan, BulkPlan)
    assert plan.elected_years == {_TOTAL: 2024, _HEALTH: 2024}
    return plan


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        pytest.param(
            GraphInfraError("year read failed"), "observations_bulk_fetch_failed", id="failed"
        ),
        pytest.param(TimeoutError(), "observations_timed_out", id="timed_out"),
    ],
)
def test_a_failed_year_read_of_a_bulk_preview_serves_no_series(
    search_settings, failure: BaseException, reason: str
) -> None:
    """The bulk read asks `LATEST` and then 2024. When the read of 2024 fails or crosses
    the deadline the preview is omitted for that reason with no series, as when the first
    read fails: no member is served from `LATEST` rows alone, and no `LATEST` row stands in
    for the year that could not be read."""
    plan = _lagging_plan(search_settings)
    sdmx = FakeSdmxClient(
        observations=plan_observations(plan), raise_series=lambda i: failure if i == 1 else None
    )

    observations, warning = _bulk_role_series(
        plan,
        [_TOTAL, _HEALTH],
        sdmx=sdmx,
        graph=FakeGraph(),
        facet_filter=None,
        stated_units={},
    )

    assert len(sdmx.series_calls) == 2
    assert observations.omitted is not None and observations.omitted.reason == reason
    assert observations.series == []
    assert warning is not None and warning.code == reason


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
def test_a_dateless_role_plan_runs_no_election(monkeypatch, search_settings, bulk: bool) -> None:
    """A read of every date serves no elected year, so its plan never asks the index for
    one."""
    if bulk:
        search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 5, 2024: 9, 2023: 11}),
        role_names={_TOTAL: RoleNames(donor=None, recipient="debtor")},
    )
    elections: list[object] = []
    monkeypatch.setattr(index, "elected_family_year", lambda **rows: elections.append(rows) or None)
    plan = role_plan(
        [_TOTAL],
        member_facts={_TOTAL: _Constraints({"sector": _TOTAL})},
        names={"destination": "debtor"},
        subject_dcids=_ELECTION_DEBTORS,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(_ELECTION_DEBTORS)},
        years=read_plan.role_years(None, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan if bulk else PairPlan)

    assert plan.elected_years is None
    assert elections == []


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
def test_a_plan_less_omitted_rows_elects_again_over_the_rows_it_keeps(
    monkeypatch, search_settings, bulk: bool
) -> None:
    """Five debtors hold 2025, nine 2024 and eleven 2023, which elects 2024. Without one
    debtor that holds 2025 and the four that stop at 2024 the counts are four, four and
    six, and the plan less their rows elects 2025 and serves its four series there. A
    per-pair preview reads every series the plan holds, eleven and six. Each plan elects
    once, however many counts read it."""
    if bulk:
        search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _election_rows(_TOTAL, {2025: 5, 2024: 9, 2023: 11}),
        role_names={_TOTAL: RoleNames(donor=None, recipient="debtor")},
    )
    elections: list[object] = []
    elect = index.elected_family_year
    monkeypatch.setattr(
        index, "elected_family_year", lambda **rows: elections.append(rows) or elect(**rows)
    )
    plan = _election_plan(index, [_TOTAL], _LATEST)
    kept = plan.omitting(frozenset((_TOTAL, "debtor", d) for d in _ELECTION_DEBTORS[4:9]))

    for read, year, series, held in ((plan, 2024, 9, 11), (kept, 2025, 4, 6)):
        headline = answer_headline(read, index, date_request=_LATEST)
        download = download_facts(
            read, index, requested_window="latest", conversion=None, provenance=None
        )
        if isinstance(read, BulkPlan):
            assert _bulk_pairs(read) == {_TOTAL: series}
            # No pair the plan keeps ends after 2025, so that plan reads `LATEST` alone.
            assert (
                _bulk_reads(read)
                == [([_TOTAL], "LATEST"), ([_TOTAL], ["2024"])][: 2 if year == 2024 else 1]
            )
        else:
            assert _latest_read(read) == {_TOTAL: (year, held)}
        assert served_dates(read) == {_TOTAL: (str(year), str(year))}
        assert headline is not None and (headline.year, headline.series) == (year, series)
        assert (download.rows, download.series) == (series, series)
    assert len(elections) == 2


def test_discovered_family_elects_over_the_total_the_preview_reads(search_settings) -> None:
    """`f-a` holds the total at two debtors to 2020; `f-b` holds only the health part, at
    three debtors to 2024. The election keeps the total, and discovery elects among its
    facets, as the bulk preview reads it, so it plans `f-a` and names 2020; electing over
    the part would name 2024."""
    search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        [(_TOTAL, "f-a", ABSENT_ENTITY, r, list(range(2010, 2021))) for r in _DEBTORS[:2]]
        + [(_HEALTH, "f-b", ABSENT_ENTITY, r, list(range(2010, 2025))) for r in _DEBTORS],
        role_names=_FAMILY_ROLES,
    )
    snapshot = FakeCoverageService(index).snapshot()
    result = discover_role_scope(
        surviving_svs=_elected([_TOTAL, _HEALTH]),
        admitted_dcids=_elected([_TOTAL, _HEALTH]),
        member_facts=_FAMILY_FACTS,
        member_population_exact=True,
        open_flow_axis="destination",
        role_name="debtor",
        opposite_role_name=None,
        opposite_dcids=(),
        facet_filters={},
        date_request=_LATEST,
        coverage_snapshot=snapshot,
        declared=NO_DECLARED_POLICIES,
    )

    assert isinstance(result, Materialised)
    plan = result.read_plan
    assert isinstance(plan, BulkPlan)
    assert (plan.members, plan.facet_id) == ((_TOTAL,), "f-a")
    assert result.coverage.window == TimeWindow(start_year=2020, end_year=2020)
    assert result.headline is not None and result.headline.year == 2020
    assert _read_facets(plan, list(plan.members)) == {"f-a"}


_SPAN_ROWS = [
    (_FLOW, facet_id, ABSENT_ENTITY, recipient, list(years))
    for facet_id, years in (("fShort", range(2018, 2021)), ("fLong", range(2015, 2020)))
    for recipient in (_AAA, _BBB)
]


def test_a_bulk_election_ranks_the_span_and_count_a_mint_ranks(search_settings) -> None:
    """Two facets hold two pairs each inside 2015 to 2020. `fShort` runs 2018 to 2020 and
    `fLong` 2015 to 2019, so `fLong`'s span covers more of the window. The bulk plan ranks
    each facet's span and count over every year, the values the mint's coverage probe
    holds, and both elect `fLong`."""
    search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        _SPAN_ROWS,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            "fShort": FacetMetadata(provenance_id="dc/base/Short"),
            "fLong": FacetMetadata(provenance_id="dc/base/Long"),
        },
    )
    bound: BoundRoles = {"recipient": frozenset({_AAA, _BBB})}
    years = read_plan.role_years(_WINDOW, index.horizon)
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB],
        origin_dcids=[],
        bound_roles=bound,
        years=years,
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    probe = coverage_probe(stat_var=_FLOW, bound=bound, coverage=index)
    window = plan_window(years.years)
    (minted,) = group_served({_FLOW: probe}, window=window)[_FLOW]

    assert isinstance(plan, BulkPlan)
    assert {
        facet_id: (c.lifetime[_FLOW].first_year, c.lifetime[_FLOW].last_year)
        for facet_id, c in plan.candidates.items()
    } == {"fShort": (2018, 2020), "fLong": (2015, 2019)}
    assert plan.facet_id == minted.facet_id == "fLong"


_FLOW_B = "TEST/PreviewRoute_FlowB"
_FLOW_C = "TEST/PreviewRoute_FlowC"
_GROUP_ROWS = [
    *(
        (_FLOW, "fWide", ABSENT_ENTITY, recipient, list(range(2015, 2021)))
        for recipient in (_AAA, _BBB, _CCC)
    ),
    (_FLOW, "fShared", ABSENT_ENTITY, _AAA, list(range(2015, 2021))),
    (_FLOW_B, "fShared", ABSENT_ENTITY, _AAA, list(range(2015, 2021))),
    (_FLOW_C, "fOwn", ABSENT_ENTITY, _BBB, list(range(2015, 2021))),
]


@pytest.mark.parametrize("max_pairs", [1, 1_000], ids=["bulk", "pairs"])
def test_a_plan_of_several_members_serves_the_group_a_mint_elects(
    search_settings, max_pairs: int
) -> None:
    """`fWide` holds three of `_FLOW`'s pairs, `fShared` one pair each of `_FLOW` and
    `_FLOW_B`, and `fOwn` one of `_FLOW_C`'s. The members serve one group, the facet held
    by the most of them, `fShared`, as the mint's election over the same probes does,
    though `fWide` holds the most pairs. `_FLOW_C` holds none of it and serves nothing, so
    its series and the debtors only it and `fWide` hold go unserved, and the plan names it as
    a member the group leaves out (`unserved_members`)."""
    search_settings(obs_preview_max_pairs=max_pairs)
    members = [_FLOW, _FLOW_B, _FLOW_C]
    index = build_coverage_index(
        _GROUP_ROWS,
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in members},
        facet_metadata={
            facet_id: FacetMetadata(provenance_id=f"dc/base/{facet_id}")
            for facet_id in ("fWide", "fShared", "fOwn")
        },
    )
    bound: BoundRoles = {"recipient": frozenset({_AAA, _BBB, _CCC})}
    years = read_plan.role_years(_WINDOW, index.horizon)
    plan = role_plan(
        members,
        member_facts=dict.fromkeys(members, _Constraints()),
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB, _CCC],
        origin_dcids=[],
        bound_roles=bound,
        years=years,
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    minted = group_served(
        {sv: coverage_probe(stat_var=sv, bound=bound, coverage=index) for sv in members},
        window=plan_window(years.years),
    )

    assert {sv: [f.facet_id for f in facets] for sv, facets in minted.items()} == {
        _FLOW: ["fShared"],
        _FLOW_B: ["fShared"],
        _FLOW_C: [],
    }
    if isinstance(plan, BulkPlan):
        assert max_pairs == 1
        assert (plan.facet_id, plan.served_members) == ("fShared", (_FLOW, _FLOW_B))
    else:
        assert max_pairs == 1_000
        assert plan.selections == dict.fromkeys((_FLOW, _FLOW_B), frozenset({"fShared"}))
        assert {s.key for s in plan.uncovered} == {
            (_FLOW, _BBB),
            (_FLOW, _CCC),
            (_FLOW_C, _BBB),
        }
    assert read_plan.unserved_entities(plan) == {("destination", _BBB), ("destination", _CCC)}
    # The mint names `_FLOW_C` in `coverage_below_scope`'s `unserved_members`, on both routes.
    assert read_plan.unserved_members(plan) == (_FLOW_C,)


def test_a_member_whose_candidates_carry_no_facet_id_is_not_populated() -> None:
    """A member is populated by the test its mint applies (`group_facets.is_populated`): a
    candidate carrying a facet id. `_FLOW_B`'s one candidate carries none, so the mint
    dispatches it no rows and names it nowhere, and the plan names it in no unit
    departure."""
    series = tuple(
        PlanSeries(
            stat_var=sv,
            role_tuple=(("observationAbout", _AAA),),
            candidates=(
                Facet(obs_count=2, earliest_date="2019", latest_date="2020", facet_id=facet_id),
            ),
        )
        for sv, facet_id in ((_FLOW, "f1"), (_FLOW_B, None))
    )
    plan = PairPlan(
        share_latest_year=False,
        members=(_FLOW, _FLOW_B),
        years=None,
        series=series,
        declared=NO_DECLARED_POLICIES,
    )

    assert plan_kinds.populated_members(plan) == {_FLOW}


_METHOD_ROWS = [
    *(
        (_FLOW, "fM1", ABSENT_ENTITY, recipient, list(range(2015, 2021)))
        for recipient in (_AAA, _BBB)
    ),
    (_FLOW_B, "fM2", ABSENT_ENTITY, _AAA, list(range(2015, 2021))),
]


@pytest.mark.parametrize(
    ("index_sourced", "served", "unserved"),
    [
        pytest.param(True, (_FLOW, _FLOW_B), (), id="index-sourced"),
        pytest.param(False, (_FLOW,), (_FLOW_B,), id="by-facet-id"),
    ],
)
def test_a_bulk_plan_serves_every_member_holding_the_group_s_source_and_unit(
    search_settings, index_sourced: bool, served: tuple[str, ...], unserved: tuple[str, ...]
) -> None:
    """`_FLOW` holds `fM1` and `_FLOW_B` `fM2`, one source, unit and annual cadence under
    two methods. An
    index-resolved family's group is that source and unit, so its bulk read serves each
    member the facet it holds them under, as its mint dispatches, in its one read, and
    names no member left out. A family grouped by facet id serves `fM1`'s holder alone and
    names `_FLOW_B`."""
    search_settings(obs_preview_max_pairs=1)
    members = [_FLOW, _FLOW_B]
    index = build_coverage_index(
        _METHOD_ROWS,
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in members},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in (("fM1", "Commitment"), ("fM2", "Disbursement"))
        },
    )
    plan = role_plan(
        members,
        member_facts=dict.fromkeys(members, _Constraints()),
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB})},
        years=read_plan.role_years(_WINDOW, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    plan = replace(plan, index_sourced=index_sourced).narrowed(lambda _sv, _candidate: True)

    assert plan.served_members == served
    assert {f.facet_id for f in read_plan.facets_served(plan)} == {
        plan.selected[sv][0] for sv in served
    }
    assert read_plan.unserved_members(plan) == unserved


_ONE_CLIMATE = "provenance/ONEClimateFinance"
_ONE_WEIGHTING = "ONEClimateFinanceWeighting"
_FULL_VALUE = "OECDClimateFinanceFullValue"

# `_FLOW` holds each pair under both methods, and `fFull` reaches back further, so the
# ranking alone elects it.
_TWO_METHOD_ROWS = [
    (_FLOW, facet_id, ABSENT_ENTITY, recipient, list(range(first, 2021)))
    for facet_id, first in (("fFull", 2010), ("fWeighting", 2015))
    for recipient in (_AAA, _BBB)
]


@pytest.mark.parametrize("bulk", [True, False], ids=["bulk", "pair"])
@pytest.mark.parametrize(
    "facts",
    [
        _Constraints(),
        _Constraints(
            dataset=ElectedDataset(
                provenance=_ONE_CLIMATE,
                provenances=(_ONE_CLIMATE,),
                recorded_provenances=(_ONE_CLIMATE,),
            )
        ),
    ],
    ids=["recalled", "indexed"],
)
@pytest.mark.parametrize(
    ("declared", "served", "basis"),
    [
        pytest.param(_ONE_WEIGHTING, "fWeighting", "declared_default", id="declared"),
        pytest.param("NoSuchMethod", "fFull", "fallback", id="declared-missing"),
    ],
)
def test_a_plan_serves_the_method_its_member_declares_in_the_graph(
    search_settings, bulk: bool, facts: _Constraints, declared: str, served: str, basis: str
) -> None:
    """`_FLOW` declares `declared` its default method in the graph. The per-pair and the bulk
    plan, recalled or index-resolved, serve the declared method alone and the answer's facets
    say so; a declared method no pair holds serves the ranking's one method, as a mint
    does."""
    search_settings(obs_preview_max_pairs=1 if bulk else 1_000)
    index = build_coverage_index(
        _TWO_METHOD_ROWS,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=_ONE_CLIMATE,
                measurement_method=method,
                unit="USDollar",
                observation_period="P1Y",
            )
            for facet_id, method in (("fFull", _FULL_VALUE), ("fWeighting", _ONE_WEIGHTING))
        },
    )
    graph = FakeGraph(default_methods={_FLOW: declared})
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: facts},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB})},
        years=read_plan.role_years(_WINDOW, index.horizon),
        coverage_index=index,
        declared=read_declared_policies(graph, [_FLOW], deadline=None),
    )

    assert isinstance(plan, BulkPlan) is bulk
    assert {f.facet_id for f in read_plan.series_facets(plan)} == {served}
    method = answer_facets(
        plan,
        {},
        bound_axes={},
        request_basis=None,
        unit_request=None,
        currency_of=lambda _ref: None,
    )["measurementMethod"]
    assert (method.basis, method.ref) == (
        basis,
        _ONE_WEIGHTING if served == "fWeighting" else _FULL_VALUE,
    )


@dataclass(frozen=True)
class _Qualified(_Constraints):
    """Member facts whose graph arcs declare `qualifier` as the member's
    `measurementQualifier`."""

    qualifier: str | None = None

    def read_five_tuple(self) -> FiveTuple:
        return FiveTuple("FinancialFlow", "amount", "measuredValue", self.qualifier, None)


@pytest.mark.parametrize("max_pairs", [1, 1_000], ids=["bulk", "pairs"])
@pytest.mark.parametrize(
    ("qualifiers", "prices", "stated"),
    [
        # Each StatVar's own qualifier prices its series, so one unit serves both bases.
        pytest.param(("Nominal", "RealValue"), ["current", "constant"], None, id="both"),
        pytest.param(("Nominal", "Nominal"), ["current"], None, id="nominal"),
        # Members no qualifier prices are in current prices the rule infers.
        pytest.param((None, None), ["current"], [], id="unqualified"),
    ],
)
def test_a_unit_served_under_each_member_s_qualifier_states_each_basis(
    search_settings,
    max_pairs: int,
    qualifiers: tuple[str | None, str | None],
    prices: list[str],
    stated: list[str] | None,
) -> None:
    """`_FLOW` and `_FLOW_B` serve one US-dollar facet. Their graph arcs, the members of a
    walked family the code index does not list, declare each one's qualifier, and the unit
    facet reads each series' basis under its own member's qualifier."""
    search_settings(obs_preview_max_pairs=max_pairs)
    members = [_FLOW, _FLOW_B]
    index = build_coverage_index(
        [(sv, "fUsd", ABSENT_ENTITY, _AAA, list(range(2015, 2021))) for sv in members],
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in members},
        facet_metadata={"fUsd": FacetMetadata(provenance_id=_ONE_CLIMATE, unit="USDollar")},
    )
    plan = role_plan(
        members,
        member_facts=dict.fromkeys(members, _Constraints()),
        names={"destination": "debtor"},
        subject_dcids=[_AAA],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA})},
        years=read_plan.role_years(_WINDOW, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    unit = answer_facets(
        plan,
        {},
        bound_axes={},
        request_basis=None,
        unit_request=None,
        currency_of=lambda _ref: "USD",
        prices_of=functools.partial(unit_prices, FakeGraph(), deadline=None),
        member_facts={
            sv: _Qualified(qualifier=qualifier)
            for sv, qualifier in zip(members, qualifiers, strict=True)
        },
    )["unit"]

    assert (unit.prices, unit.stated_prices) == (prices, prices if stated is None else stated)


def test_a_latest_bulk_plan_reads_the_member_s_year_under_every_facet_it_selects(
    search_settings,
) -> None:
    """`_FLOW` holds `fM1` at `_AAA` and `_CCC` to 2019, so `fM1` leads, and `fM2`, one
    source, unit and method, at `_BBB` to 2021. The member's election selects both, so
    under `latest` the member's year is the newest either reaches,
    2021, its dates are that year, and the facets its series state are those holding a pair
    there: `fM2` alone. The index is built in 2014, before every year held, so coverage
    elects the member no year (`CoverageIndex.elected_family_year`) and it serves its own latest
    period."""
    search_settings(obs_preview_max_pairs=1)
    rows = [
        *((_FLOW, "fM1", ABSENT_ENTITY, place, list(range(2015, 2020))) for place in (_AAA, _CCC)),
        (_FLOW, "fM2", ABSENT_ENTITY, _BBB, list(range(2015, 2022))),
    ]
    index = build_coverage_index(
        rows,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in (("fM1", "Commitment"), ("fM2", "Commitment"))
        },
        build_year=2014,
    )
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB, _CCC],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB, _CCC})},
        years=read_plan.role_years(DateRequest(window=None, latest=True), index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    plan = replace(plan, index_sourced=True).narrowed(lambda _sv, _candidate: True)

    assert (plan.facet_id, set(plan.selected[_FLOW])) == ("fM1", {"fM1", "fM2"})
    assert plan.member_year(_FLOW) == 2021
    assert read_plan.served_dates(plan) == {_FLOW: ("2021", "2021")}
    assert [f.facet_id for f in read_plan.series_facets(plan)] == ["fM2"]
    assert [f.facet_id for f in read_plan.facets_served(plan)] == ["fM2"]


def test_a_continuation_counted_in_given_years_cuts_after_the_selection_s_last_year_in_them(
    search_settings,
) -> None:
    """`_FLOW` holds `fM1` at `_AAA` and `_BBB` to 2020 and at `_CCC` in 2020 alone, and
    `fE`, an estimate of one source and unit reaching 2022, at `_AAA` to 2022 and at `_CCC`
    in 2019, so over 2015 to 2022 `fE` continues `fM1` at `_AAA` after 2020 alone. Counted
    in 2018 and 2019, as a
    member falling back to an earlier year ranks, the continuation keeps `fE`'s rows after
    `fM1`'s last year in those years: none at `_AAA`, and 2019 at `_CCC`, where `fM1`
    holds none, as a mint cuts its rows to that year before it masks them."""
    search_settings(obs_preview_max_pairs=1)
    rows = [
        *((_FLOW, "fM1", ABSENT_ENTITY, place, list(range(2015, 2021))) for place in (_AAA, _BBB)),
        (_FLOW, "fM1", ABSENT_ENTITY, _CCC, [2020]),
        (_FLOW, "fE", ABSENT_ENTITY, _AAA, list(range(2015, 2023))),
        (_FLOW, "fE", ABSENT_ENTITY, _CCC, [2019]),
    ]
    index = build_coverage_index(
        rows,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in (("fM1", "Commitment"), ("fE", "Estimated"))
        },
    )
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB, _CCC],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB, _CCC})},
        years=read_plan.role_years(
            DateRequest(window=TimeWindow(start_year=2015, end_year=2022), latest=False),
            index.horizon,
        ),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    assert (plan.facet_id, plan.continuing) == ("fM1", ("fE",))

    assert [
        (facet_id, by_year) for facet_id, _role_tuple, by_year in plan.continued_years(_FLOW)
    ] == [("fE", ((2021, 1), (2022, 1)))]
    assert [
        (facet_id, by_year)
        for facet_id, _role_tuple, by_year in plan.continued_years(_FLOW, (2018, 2019))
    ] == [("fE", ((2019, 1),))]


@pytest.mark.parametrize(
    ("years", "continued"),
    [
        pytest.param(frozenset({2020, 2022}), False, id="estimate-between-served-years"),
        pytest.param(frozenset({2020, 2021}), True, id="estimate-in-a-served-year"),
    ],
)
def test_a_bulk_plan_read_in_years_states_a_continuation_only_in_a_served_year(
    search_settings, years, continued
) -> None:
    """`_FLOW` holds `fM1` at `_AAA` and `_BBB` to 2020, and `fE`, an estimate of one source
    and unit, at `_AAA` in 2021 alone, so over 2015 to 2022 `fE` continues `fM1` there in
    2021. Narrowed to served years whose span holds 2021, the plan states the continuation
    only when 2021 is one of them, as its read lists the served years alone to SDMX."""
    search_settings(obs_preview_max_pairs=1)
    rows = [
        *((_FLOW, "fM1", ABSENT_ENTITY, place, list(range(2015, 2021))) for place in (_AAA, _BBB)),
        (_FLOW, "fE", ABSENT_ENTITY, _AAA, [2021]),
    ]
    index = build_coverage_index(
        rows,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="dc/base/Shared",
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in (("fM1", "Commitment"), ("fE", "Estimated"))
        },
    )
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB})},
        years=read_plan.role_years(
            DateRequest(window=TimeWindow(start_year=2015, end_year=2022), latest=False),
            index.horizon,
        ),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    assert (plan.facet_id, plan.continuing) == ("fM1", ("fE",))
    narrowed = read_plan.read_in_years(plan, years)

    assert narrowed is not None
    assert read_plan.serves_continuation(plan) is True
    assert read_plan.serves_continuation(narrowed) is continued


def _facet_dated(
    facet_id: str, dates: list[str], *, complete: bool, first_series_end: str | None = None
) -> Facet:
    """An annual facet of `dc/base/P` from its first to its last date, listing `dates`, the
    whole of its dates where `complete`."""
    return Facet(
        facet_id=facet_id,
        provenance_id="dc/base/P",
        observation_period="P1Y",
        obs_count=len(dates) if complete else len(dates) + 10,
        earliest_date=dates[0],
        latest_date=dates[-1],
        dates=tuple(dates),
        dates_complete=complete,
        first_series_end=first_series_end,
    )


@pytest.mark.parametrize(
    ("recorded", "continued"),
    [
        # The recorded facet's dates end in 2019, so the June 2020 estimate continues it.
        pytest.param(
            _facet_dated("fR", [str(y) for y in range(2010, 2020)], complete=True),
            True,
            id="recorded-ends-the-year-before",
        ),
        # The recorded facet runs to June 2021 at this place, another of its series ending
        # in 2019, without complete dates, so under the window its last date clips to the
        # bare 2020, the year the estimate falls in.
        pytest.param(
            _facet_dated("fR", ["2010", "2021-06"], complete=False, first_series_end="2019"),
            False,
            id="recorded-clipped-to-the-estimate-s-year",
        ),
    ],
)
def test_a_pair_plan_read_in_years_states_a_continuation_only_past_the_selection_s_year(
    recorded, continued
) -> None:
    """An `Estimated` facet of the recorded facet's source holds June 2020. Over the 2010 to
    2020 window, and read in 2020 alone, the plan states a continuation only when the
    estimate follows the recorded facet's last date under the window, compared by year
    where that date clipped to a bare year."""
    estimate = replace(
        _facet_dated("fE", ["2020-06"], complete=True), measurement_method="Estimated"
    )
    plan = plan_kinds.plan_pairs(
        [
            PlanSeries(
                stat_var="sv",
                role_tuple=(("observationAbout", "country/KEN"),),
                candidates=(recorded, estimate),
            )
        ],
        share_latest_year=False,
        members=["sv"],
        years=TimeWindow(start_year=2010, end_year=2020),
        declared=NO_DECLARED_POLICIES,
    )
    narrowed = read_plan.read_in_years(plan, frozenset({2020}))

    assert isinstance(narrowed, PairPlan)
    assert [(s.stat_var, s.group_ids) for s in narrowed.served] == [("sv", frozenset({"fR", "fE"}))]
    assert read_plan.serves_continuation(plan) is continued
    assert read_plan.serves_continuation(narrowed) is continued


def test_a_plan_names_the_entities_it_was_asked_for_and_serves_no_point_at(
    search_settings,
) -> None:
    """A standard plan asked for three places serves the one group: Ghana holds another
    source alone and Togo holds nothing, so neither is served. A scope read names no place.
    A bulk plan serves the bound recipients its elected facet holds a pair for in its
    years."""
    wide = _facet("fWide", range(2010, 2021), provenance="dc/base/Wide")
    other = _facet("fOther", range(2015, 2021), provenance="dc/base/Other")
    places = ["country/KEN", "country/UGA", "country/GHA", "country/TGO"]
    series = {
        ("sv", "country/KEN"): [wide],
        ("sv", "country/UGA"): [wide],
        ("sv", "country/GHA"): [other],
    }

    plan = plan_standard(
        series,
        share_latest_year=False,
        members=["sv"],
        years=None,
        places=places,
        declared=NO_DECLARED_POLICIES,
    )

    assert unserved_entities(plan) == {
        ("observationAbout", "country/GHA"),
        ("observationAbout", "country/TGO"),
    }
    assert unserved_entities(plan.narrowed(lambda _sv, _candidate: True)) == unserved_entities(plan)
    assert unserved_entities(plan.every_date()) == unserved_entities(plan)
    assert (
        unserved_entities(
            plan_standard(
                series,
                share_latest_year=False,
                members=["sv"],
                years=None,
                scope=True,
                places=places,
                declared=NO_DECLARED_POLICIES,
            )
        )
        == set()
    )
    assert (
        unserved_entities(
            plan_standard(
                {},
                share_latest_year=False,
                members=["sv"],
                years=None,
                places=places,
                declared=NO_DECLARED_POLICIES,
            )
        )
        == set()
    )
    assert unserved_entities(None) == set()

    _index, bulk = _bulk_named_answer(
        search_settings,
        {"fA": FacetMetadata(provenance_id="P"), "fB": FacetMetadata(provenance_id="Q")},
    )
    assert isinstance(bulk, BulkPlan)
    assert bulk.facet_id == "fB"
    assert unserved_entities(bulk) == {("destination", _CCC)}


_NOR = "country/NOR"


def test_a_bulk_plan_states_each_entity_unserved_on_its_own_role(search_settings) -> None:
    """mls-026 "How much does Norway give to the UN?": Norway is the donor and one of the
    recipients the group binds. It gives to AAA and BBB and never to itself, so it is
    unserved as a recipient and served as the donor."""
    search_settings(obs_preview_max_pairs=1)
    index = build_coverage_index(
        [(_FLOW, "fA", _NOR, recipient, list(range(2015, 2021))) for recipient in (_AAA, _BBB)],
        role_names={_FLOW: RoleNames(donor="lender", recipient="debtor")},
    )
    plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor", "origin": "lender"},
        subject_dcids=[_AAA, _BBB, _NOR],
        origin_dcids=[_NOR],
        bound_roles={"recipient": frozenset({_AAA, _BBB, _NOR}), "donor": frozenset({_NOR})},
        years=read_plan.role_years(_WINDOW, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    assert isinstance(plan, BulkPlan)
    assert unserved_entities(plan) == {("destination", _NOR)}


# ---------------------------------------------------------------------------
# The plan's years, groups and narrowing.
# ---------------------------------------------------------------------------


def _facet(
    facet_id: str,
    years: range,
    *,
    provenance: str = "dc/base/P",
    method: str | None = None,
    unit: str | None = None,
) -> Facet:
    dates = tuple(str(y) for y in years)
    return Facet(
        facet_id=facet_id,
        provenance_id=provenance,
        measurement_method=method,
        unit=unit,
        obs_count=len(dates),
        earliest_date=dates[0],
        latest_date=dates[-1],
        dates=dates,
        dates_complete=True,
    )


def _dateless(facets: list[Facet]) -> PairPlan:
    """The plan a one-place answer holding `facets` builds with no window."""
    return plan_standard(
        {("sv", "country/KEN"): facets},
        share_latest_year=False,
        members=["sv"],
        years=None,
        declared=NO_DECLARED_POLICIES,
    )


def test_a_window_gap_spans_the_group_an_every_date_read_serves() -> None:
    """Facets sharing one provenance, method and unit serve together, so the gap's span runs
    across all of them, reading a facet's dates when it states no bound and skipping a facet
    with no data."""
    years = TimeWindow(start_year=2021, end_year=2026)
    early, late = (
        replace(_facet(fid, span), earliest_date=None, latest_date=None)
        for fid, span in (("fB", range(2000, 2003)), ("fD", range(2028, 2031)))
    )
    empty = replace(_facet("fE", range(1990, 1991)), obs_count=0)
    gap = window_gap(_dateless([_facet("fA", range(2010, 2021)), early, late, empty]), years)
    assert gap == WindowGap(years=years, first="2000", last="2030")
    assert window_gap(_dateless([empty]), years) == WindowGap(years=years, first=None, last=None)
    assert window_gap(None, years) == WindowGap(years=years, first=None, last=None)


def test_a_window_gap_leaves_out_a_facet_the_election_passes_over() -> None:
    """`fA` from one source outranks `fB` from another, so the span is `fA`'s 2010 to 2020:
    the years a dateless answer serving `fA` names, not `fB`'s 2000 start."""
    years = TimeWindow(start_year=2023, end_year=2025)
    facets = [
        _facet("fA", range(2010, 2021)),
        _facet("fB", range(2000, 2005), provenance="dc/base/Other"),
    ]
    assert window_gap(_dateless(facets), years) == WindowGap(years=years, first="2010", last="2020")


@pytest.mark.parametrize("scope", [False, True], ids=["named", "scope"])
def test_a_window_gap_is_the_span_the_dateless_plan_of_the_same_series_serves(scope: bool) -> None:
    """Whatever the places hold, the gap names the first and last dates the dateless plan
    of the same series serves, so the note states the years a dateless answer states."""
    years = TimeWindow(start_year=2028, end_year=2030)
    alpha = {"provenance": "dc/base/Alpha"}
    beta = {"provenance": "dc/base/Beta"}
    for kenya, ghana in itertools.product(
        [
            [_facet("fA", range(2010, 2021), **alpha), _facet("fB", range(2015, 2025), **beta)],
            [_facet("fB", range(2019, 2022), **beta)],
            [_facet("fA", range(2005, 2023), **alpha)],
        ],
        [
            [_facet("fA", range(2012, 2019), **alpha), _facet("fB", range(2016, 2025), **beta)],
            [_facet("fB", range(2000, 2024), **beta), _facet("fA", range(2018, 2021), **alpha)],
            [],
        ],
    ):
        series = {("sv", "country/KEN"): kenya, ("sv", "country/GHA"): ghana}
        windowed = plan_standard(
            series,
            share_latest_year=False,
            members=["sv"],
            years=years,
            scope=scope,
            declared=NO_DECLARED_POLICIES,
        )
        dateless = plan_standard(
            series,
            share_latest_year=False,
            members=["sv"],
            years=None,
            scope=scope,
            declared=NO_DECLARED_POLICIES,
        )
        gap = read_plan.plan_window_gap(
            windowed, DateRequest(window=TimeWindow(start_year=2028, end_year=2030), latest=False)
        )
        first, last = read_plan.served_dates(dateless)["sv"]
        assert gap == WindowGap(years=years, first=first, last=last)


@pytest.mark.parametrize(
    ("asked", "years"),
    [
        (TimeWindow(start_year=None, end_year=2005), TimeWindow(start_year=None, end_year=2005)),
        (TimeWindow(start_year=2040, end_year=None), TimeWindow(start_year=2040, end_year=None)),
        (TimeWindow(start_year=2020, end_year=None), TimeWindow(start_year=2020, end_year=2026)),
        (TimeWindow(start_year=1950, end_year=2090), TimeWindow(start_year=1950, end_year=2090)),
    ],
    ids=["open_start", "future_start", "open_end", "past_the_horizon"],
)
def test_the_years_asked_keep_no_coverage_floor_or_cap(
    asked: TimeWindow, years: TimeWindow
) -> None:
    """The years a window answer names are the standard route's read of the request: an
    open start stays open, an open end runs to the pinned 2026 unless the request starts
    after it, and no coverage horizon bounds them."""
    assert asked_years(DateRequest(window=asked, latest=False)) == years
    assert asked_years(DateRequest(window=None, latest=True)) is None
    assert asked_years(None) is None


def test_an_open_end_stops_at_the_current_year_and_an_explicit_end_is_kept() -> None:
    """The pinned clock reads 2026: "since 2020" reads 2020 to 2026 on every route, a
    coverage horizon ending earlier stops it there, and "2028 to 2030" keeps its end."""
    since = DateRequest(window=TimeWindow(start_year=2020, end_year=None), latest=False)
    ahead = DateRequest(window=TimeWindow(start_year=2028, end_year=2030), latest=False)

    assert plan_years(since) == TimeWindow(start_year=2020, end_year=2026)
    assert plan_years(since, last_year=2024) == TimeWindow(start_year=2020, end_year=2024)
    assert plan_years(ahead, last_year=2087) == TimeWindow(start_year=2028, end_year=2030)
    assert plan_years(DateRequest(window=None, latest=True)) == "latest"
    assert plan_years(None) is None


def test_an_open_end_starting_in_the_future_reads_to_the_horizon() -> None:
    """ "Since 2028" under the 2026 clock asks about the future: it reads to the coverage
    horizon's last year, or every later year without one. A range with no year left once
    floored and capped raises `NoYearsToRead`, never an inverted window."""
    future = DateRequest(window=TimeWindow(start_year=2028, end_year=None), latest=False)
    this_year = DateRequest(window=TimeWindow(start_year=2026, end_year=None), latest=False)

    assert plan_years(future, last_year=2032) == TimeWindow(start_year=2028, end_year=2032)
    assert plan_years(future) == TimeWindow(start_year=2028, end_year=None)
    assert plan_years(this_year, last_year=2032) == TimeWindow(start_year=2026, end_year=2026)
    for window, first, last in (
        (TimeWindow(start_year=2040, end_year=None), 1960, 2032),
        (TimeWindow(start_year=2040, end_year=2045), 1960, 2032),
        (TimeWindow(start_year=1950, end_year=1955), 1960, 2032),
    ):
        assert read_range(window, first_year=first, last_year=last) is None
        with pytest.raises(NoYearsToRead):
            plan_years(DateRequest(window=window, latest=False), first_year=first, last_year=last)


# A horizon whose last year is 2032 and whose first, 1969, sits above `scope_min_year`.
_HORIZON = YearHorizon(epoch_year=1969, mask_words=1)


def _role_years(window: TimeWindow | None, *, latest: bool = False) -> read_plan.RoleYears:
    request = None if window is None and not latest else DateRequest(window=window, latest=latest)
    return read_plan.role_years(request, _HORIZON)


def test_role_years_confirm_plan_and_list_one_range() -> None:
    """A role read confirms on, plans and lists the same years: floored at the horizon's
    first year, capped at its last, and an open end stopping at the 2026 clock unless the
    window starts after it."""
    cases = [
        (TimeWindow(start_year=2020, end_year=2020), (2020, 2020)),
        (TimeWindow(end_year=1972), (1969, 1972)),
        (TimeWindow(start_year=2024), (2024, 2026)),
        (TimeWindow(start_year=2025, end_year=2040), (2025, 2032)),
        (TimeWindow(start_year=2028), (2028, 2032)),
    ]
    for window, (first, last) in cases:
        years = _role_years(window)
        assert years.years == TimeWindow(start_year=first, end_year=last)
        assert years.bounds == (first, last)
        assert years.listed == tuple(str(y) for y in range(first, last + 1))


def test_role_years_refuse_a_range_longer_than_the_cap(search_settings) -> None:
    """A range whose year list passes `scope_max_window_years` raises `WindowTooLong`, which
    every role route refuses as `scope_too_broad`."""
    search_settings(scope_max_window_years=5)
    with pytest.raises(WindowTooLong):
        _role_years(TimeWindow(start_year=2000, end_year=2020))
    assert _role_years(TimeWindow(start_year=2016, end_year=2020)).listed == tuple(
        str(y) for y in range(2016, 2021)
    )


def test_latest_and_dateless_role_years_confirm_on_every_year() -> None:
    for years, planned in ((_role_years(None, latest=True), "latest"), (_role_years(None), None)):
        assert years.years == planned
        assert years.bounds == (None, None)
        assert years.listed is None


def test_role_years_with_no_year_left_raise() -> None:
    for window in (
        TimeWindow(start_year=1950, end_year=1955),
        TimeWindow(start_year=2040),
        TimeWindow(start_year=2040, end_year=2045),
    ):
        with pytest.raises(NoYearsToRead):
            _role_years(window)


def test_each_series_serves_its_joint_dispatch_group() -> None:
    """Kenya's `f-a` and `f-b` share a provenance, method and unit, so its series holds both.
    Norway's `f-c` comes from another source and is passed over. Under `latest` the preview
    dispatches Kenya's series alone, since Norway's ends in 2022, before the variable's 2024.
    A place-keyed variable lies outside the coverage index, elects no year and serves its
    newest period."""
    plan = plan_standard(
        {
            ("sv", "country/KEN"): [
                _facet("f-a", range(1990, 2020)),
                _facet("f-b", range(2015, 2025)),
            ],
            ("sv", "country/NOR"): [
                _facet("f-a", range(1990, 2023)),
                _facet("f-c", range(2000, 2005), provenance="dc/base/Q"),
            ],
        },
        share_latest_year=False,
        members=["sv"],
        years="latest",
        declared=NO_DECLARED_POLICIES,
    )

    assert {s.key: s.group_ids for s in plan.held} == {
        ("sv", "country/KEN"): frozenset({"f-a", "f-b"}),
        ("sv", "country/NOR"): frozenset({"f-a"}),
    }
    assert plan.elected_years is None
    assert [s.key for s in plan.served] == [("sv", "country/KEN")]
    assert all(s.role_tuple == (("observationAbout", s.key[1]),) for s in plan.held)


def test_a_series_whose_group_misses_the_window_is_not_served() -> None:
    """Inside 2020 to 2022 Norway's group ends in 2005, so the preview reads Kenya alone."""
    plan = plan_standard(
        {
            ("sv", "country/KEN"): [_facet("f-a", range(2010, 2025))],
            ("sv", "country/NOR"): [_facet("f-b", range(2000, 2006))],
        },
        share_latest_year=False,
        members=["sv"],
        years=TimeWindow(start_year=2020, end_year=2022),
        declared=NO_DECLARED_POLICIES,
    )

    assert [s.key for s in plan.series] == [("sv", "country/KEN"), ("sv", "country/NOR")]
    assert [s.key for s in plan.served] == [("sv", "country/KEN")]


def test_a_scope_read_serves_one_facet_at_every_place() -> None:
    """`f-wide` covers three places and `f-deep` one with more observations; a scope read
    leads with places covered, so every place serves `f-wide`."""
    places = ["country/A", "country/B", "country/C"]
    series = {("sv", p): [_facet("f-wide", range(2015, 2021))] for p in places}
    series[("sv", "country/A")].append(_facet("f-deep", range(1950, 2021), provenance="dc/base/Q"))

    plan = plan_standard(
        series,
        share_latest_year=False,
        members=["sv"],
        years="latest",
        scope=True,
        declared=NO_DECLARED_POLICIES,
    )

    assert plan.scope_facet_id == "f-wide"
    assert {s.group_ids for s in plan.served} == {frozenset({"f-wide"})}


_UNIT_SERIES = {
    ("sv", "country/KEN"): [
        _facet("f-usd", range(2010, 2021), unit="USD"),
        _facet("f-eur", range(2010, 2025), provenance="dc/base/Q", unit="EUR"),
    ],
    ("sv", "country/NOR"): [_facet("f-eur", range(2010, 2023), provenance="dc/base/Q", unit="EUR")],
}


@pytest.mark.parametrize("scope", [False, True])
def test_narrowing_a_pair_plan_equals_planning_the_admitted_candidates(scope: bool) -> None:
    """A USD filter drops `f-eur`: the narrowed plan elects Kenya's `f-usd` and serves no
    Norway series, as a plan built from the USD facets alone does."""

    def usd(_sv: str, candidate) -> bool:
        return candidate.unit == "USD"

    plan = plan_standard(
        _UNIT_SERIES,
        share_latest_year=False,
        members=["sv"],
        years="latest",
        scope=scope,
        declared=NO_DECLARED_POLICIES,
    )
    admitted = {key: [f for f in facets if usd(key[0], f)] for key, facets in _UNIT_SERIES.items()}

    narrowed = plan.narrowed(usd)

    assert narrowed == plan_standard(
        admitted,
        share_latest_year=False,
        members=["sv"],
        years="latest",
        scope=scope,
        declared=NO_DECLARED_POLICIES,
    )
    assert [(s.key, s.group_ids) for s in narrowed.served] == [
        (("sv", "country/KEN"), frozenset({"f-usd"}))
    ]


def test_narrowing_a_bulk_plan_equals_planning_the_admitted_candidates(search_settings) -> None:
    """Above the cap `fB` covers two debtors inside 2015 to 2020 and is elected; a EUR filter
    leaves `fA`, which a plan built from the EUR rows alone also elects."""
    metadata = {
        "fA": FacetMetadata(provenance_id="dc/base/A", unit="EUR"),
        "fB": FacetMetadata(provenance_id="dc/base/B", unit="USD"),
    }
    _index, plan = _bulk_named_answer(search_settings, metadata)
    eur_index = build_coverage_index(
        [row for row in _BULK_ROWS if row[1] == "fA"],
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata=metadata,
    )
    eur_plan = role_plan(
        [_FLOW],
        member_facts={_FLOW: _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=[_AAA, _BBB, _CCC],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_AAA, _BBB, _CCC})},
        years=read_plan.role_years(_WINDOW, eur_index.horizon),
        coverage_index=eur_index,
        declared=NO_DECLARED_POLICIES,
    )

    narrowed = plan.narrowed(lambda _sv, c: c.unit == "EUR")

    assert isinstance(narrowed, BulkPlan) and isinstance(eur_plan, BulkPlan)
    assert narrowed == eur_plan
    assert narrowed.facet_id == "fA"
    assert narrowed.read_years == tuple(_YEARS)


def test_named_and_discovered_pairs_elect_over_the_same_in_window_counts(search_settings) -> None:
    """Kenya holds `f-long` 1970-2021 and `f-short` 2020-2022. Inside 2020 to 2022 a named
    Kenya and a discovered Kenya plan the same group, elected over the points each facet
    holds in those years (`dfo_data_tools.materialise.facets.selection.rank_pool`): `f-short` holds three, `f-long`
    two, though `f-long` holds 52 over its lifetime."""
    index = build_coverage_index(
        [
            ("V", "f-long", ABSENT_ENTITY, "country/KEN", list(range(1970, 2022))),
            ("V", "f-short", ABSENT_ENTITY, "country/KEN", [2020, 2021, 2022]),
        ],
        role_names={"V": RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            "f-long": FacetMetadata(provenance_id="dc/base/Long"),
            "f-short": FacetMetadata(provenance_id="dc/base/Short"),
        },
    )
    window = DateRequest(window=TimeWindow(start_year=2020, end_year=2022), latest=False)
    named = role_plan(
        ["V"],
        member_facts={"V": _Constraints()},
        names={"destination": "debtor"},
        subject_dcids=["country/KEN"],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({"country/KEN"})},
        years=read_plan.role_years(window, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    discovered = discover_role_scope(
        surviving_svs=["V"],
        admitted_dcids=["V"],
        member_facts={},
        member_population_exact=True,
        open_flow_axis="destination",
        role_name="debtor",
        opposite_role_name=None,
        opposite_dcids=(),
        facet_filters={},
        date_request=window,
        coverage_snapshot=FakeCoverageService(index).snapshot(),
        declared=NO_DECLARED_POLICIES,
    )

    assert isinstance(discovered, Materialised)
    assert isinstance(named, PairPlan) and isinstance(discovered.read_plan, PairPlan)
    assert named.served == discovered.read_plan.served
    assert [(s.role_tuple, s.group_ids) for s in named.served] == [
        ((("debtor", "country/KEN"),), frozenset({"f-short"}))
    ]


# A scope read whose places hold one facet's dates in part: a dated graph read can return
# fewer dates than its observation count (`dates_complete=False`).
_SCOPE_WINDOW = TimeWindow(start_year=2021, end_year=2026)


def test_a_scope_facet_with_a_short_read_spanning_the_window_stays_elected() -> None:
    """`fX` (p1) covers both places: complete dates 2010 to 2012 at A, and at B a short
    read, one date of twenty, spanning 2004 to 2023. `fY` (p2) holds 2022 and 2023 at B.
    B's `fX` cannot be ruled out of 2021 to 2026, so `fX` keeps its place in the election
    and leads it on places covered, and the answer cites p1, stating the most B's points
    can reach, 2021 to 2023."""
    fx_a = _facet("fX", range(2010, 2013), provenance="p1")
    fx_b = replace(
        _facet("fX", range(2004, 2024), provenance="p1"),
        obs_count=20,
        dates=("2004",),
        dates_complete=False,
    )
    fy_b = _facet("fY", range(2022, 2024), provenance="p2")
    plan = plan_standard(
        {("sv", "A"): [fx_a], ("sv", "B"): [fx_b, fy_b]},
        share_latest_year=False,
        members=["sv"],
        years=_SCOPE_WINDOW,
        scope=True,
        declared=NO_DECLARED_POLICIES,
    )
    coverage = answer_coverage(plan, CoverageForm())

    assert plan.scope_facet_id == "fX"
    assert [s.role_tuple[0][1] for s in plan.served] == ["B"]
    assert {d.label: d.count for d in coverage.dimensions or []}["sources"] == 1
    assert coverage.window == TimeWindow(start_year=2021, end_year=2023)


def test_a_scope_place_whose_short_read_ends_before_the_window_is_not_served() -> None:
    """`fX` at A is a short read spanning 2004 to 2012; at B it holds 2022 and 2023. Under
    2021 to 2026, A's span proves it holds no point, so the plan serves B alone, and
    coverage counts one place, B's two points and states 2022 to 2023."""
    fx_a = replace(
        _facet("fX", range(2004, 2013), provenance="p1"),
        obs_count=20,
        dates=("2004",),
        dates_complete=False,
    )
    fx_b = _facet("fX", range(2022, 2024), provenance="p1")
    plan = plan_standard(
        {("sv", "A"): [fx_a], ("sv", "B"): [fx_b]},
        share_latest_year=False,
        members=["sv"],
        years=_SCOPE_WINDOW,
        scope=True,
        declared=NO_DECLARED_POLICIES,
    )
    coverage = answer_coverage(plan, CoverageForm(facet_label="places", counts_places=True))

    assert [s.role_tuple[0][1] for s in plan.served] == ["B"]
    assert isinstance(coverage, CoverageExact)
    assert coverage.observation_count == 2
    assert {d.label: d.count for d in coverage.dimensions or []}["places"] == 1
    assert coverage.window == TimeWindow(start_year=2022, end_year=2023)


def test_a_filtered_latest_bulk_plan_serves_the_latest_year_its_pairs_keep(search_settings):
    """`latest` in bulk over flow A (to 2018) and flow B (to 2024) serves the one year
    elected over both, 2024, so flow A serves nothing and the read one series. A filter
    keeping flow A alone elects over its series and keeps A's 2018, with one series."""
    search_settings(obs_preview_max_pairs=1)
    flow_a, flow_b = "TEST/FlowA", "TEST/FlowB"
    index = build_coverage_index(
        [
            (flow_a, "f", ABSENT_ENTITY, "country/AAA", list(range(2015, 2019))),
            (flow_b, "f", ABSENT_ENTITY, "country/BBB", list(range(2015, 2025))),
        ],
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in (flow_a, flow_b)},
        facet_metadata={"f": FacetMetadata(provenance_id="dc/base/P", unit="USD")},
    )
    places = frozenset({"country/AAA", "country/BBB"})
    plan = role_plan(
        [flow_a, flow_b],
        member_facts={flow_a: _Constraints({"x": "a"}), flow_b: _Constraints({"x": "b"})},
        names={"destination": "debtor"},
        subject_dcids=sorted(places),
        origin_dcids=[],
        bound_roles={"recipient": places},
        years=read_plan.role_years(DateRequest(window=None, latest=True), index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    assert plan.member_years(flow_a) == (2024, 2024)
    assert plan.member_years(flow_b) == (2024, 2024)
    assert plan.population == 1

    narrowed = plan.narrowed(lambda sv, _candidate: sv == flow_a)
    assert narrowed.member_years(flow_a) == (2018, 2018)
    assert narrowed.population == 1


def test_a_bulk_plan_narrowed_per_statvar_serves_one_set_of_members(
    monkeypatch, search_settings
) -> None:
    """Health and Education both carry `fU` (USD) at three debtors; Education also carries
    `fE` (EUR) at one. Electing USD for Health and EUR for Education keeps `fU` elected for
    Health alone, so coverage, the population, the bulk read and the headline all serve
    Health's three series and count Education's none."""
    monkeypatch.setattr(read_plan, "absent_readings", lambda: {})
    search_settings(obs_preview_max_pairs=1)
    health, education = "TEST/Flow_Health", "TEST/Flow_Education"
    debtors = ["country/AAA", "country/BBB", "country/CCC"]
    rows = [
        (sv, "fU", ABSENT_ENTITY, debtor, list(range(2015, 2021)))
        for sv in (health, education)
        for debtor in debtors
    ]
    rows.append((education, "fE", ABSENT_ENTITY, debtors[0], list(range(2015, 2021))))
    index = build_coverage_index(
        rows,
        role_names={sv: RoleNames(donor=None, recipient="debtor") for sv in (health, education)},
        facet_metadata={
            "fU": FacetMetadata(provenance_id="dc/base/U", unit="USD"),
            "fE": FacetMetadata(provenance_id="dc/base/E", unit="EUR"),
        },
    )
    latest = DateRequest(window=None, latest=True)
    plan = role_plan(
        [health, education],
        member_facts={
            health: _Constraints({"sector": "Health"}),
            education: _Constraints({"sector": "Education"}),
        },
        names={"destination": "debtor"},
        subject_dcids=debtors,
        origin_dcids=[],
        bound_roles={"recipient": frozenset(debtors)},
        years=read_plan.role_years(latest, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan)
    form = CoverageForm(variables=True)
    answer = Materialised(
        sv_dcids=[health, education],
        has_data=True,
        coverage=answer_coverage(plan, form),
        coverage_form=form,
        read_plan=plan,
        headline=answer_headline(plan, index, date_request=latest),
    )

    filtered = filter_answer(
        answer,
        FacetAdmission(elected_units={health: frozenset({"USD"}), education: frozenset({"EUR"})}),
        date_request=latest,
        coverage_index=index,
    )

    narrowed = filtered.plan
    assert isinstance(narrowed, BulkPlan)
    assert narrowed.facet_id == "fU"
    assert narrowed.served_members == (health,)
    assert narrowed.population == 3
    assert narrowed.elected is not None
    fetch = _plan_role_bulk_fetch(narrowed)
    assert {sv for sv, _ in fetch.to_fetch} == {health}
    assert isinstance(filtered.coverage, CoverageExact)
    assert filtered.coverage.observation_count == 3
    assert filtered.headline is not None
    assert (filtered.headline.series, filtered.headline.observations) == (3, 3)


def test_a_plan_lists_its_served_facets_by_points_served_whatever_its_series_order() -> None:
    """A plan whose four series each serve one source: `fp` (Projections, ten points), `fw`
    (WDI, eleven) and two of ten. The plan lists WDI first whatever its series' order, and
    sources tied on points by dcid. The series' groups are set, since an election serves
    one source per Spec."""
    by_series = {
        "V1": _facet("fp", range(2021, 2031), provenance="dc/base/Proj"),
        "V2": _facet("fw", range(2010, 2021), provenance="dc/base/Wdi"),
        "V3": _facet("fa", range(2010, 2020), provenance="dc/base/B"),
        "V4": _facet("fb", range(2010, 2020), provenance="dc/base/A"),
    }
    series = [
        PlanSeries(
            stat_var=sv,
            role_tuple=(("observationAbout", "country/ZZZ"),),
            candidates=(facet,),
            group=(facet,),
        )
        for sv, facet in by_series.items()
    ]
    orders = [series, list(reversed(series))]

    listed = [
        [
            f.provenance_id
            for f in read_plan.facets_served(
                PairPlan(
                    share_latest_year=False,
                    members=tuple(by_series),
                    years=None,
                    series=tuple(order),
                    declared=NO_DECLARED_POLICIES,
                )
            )
        ]
        for order in orders
    ]

    assert listed[0] == listed[1] == ["dc/base/Wdi", "dc/base/A", "dc/base/B", "dc/base/Proj"]


def test_a_series_elects_the_facet_holding_the_most_points_in_the_years_read() -> None:
    """`f-long` holds 52 points from 1970 to 2021 and `f-short` three from 2020 to 2022.
    Inside 2020 to 2022 `f-short` holds more, so it serves; over every year `f-long` does."""
    candidates = [
        _facet("f-long", range(1970, 2022), provenance="dc/base/Long"),
        _facet("f-short", range(2020, 2023), provenance="dc/base/Short"),
    ]
    window = TimeWindow(start_year=2020, end_year=2022)

    def group(years) -> frozenset[str]:
        (series,) = plan_standard(
            {("V", "country/KEN"): candidates},
            share_latest_year=False,
            members=["V"],
            years=years,
            declared=NO_DECLARED_POLICIES,
        ).series
        return series.group_ids

    assert group(window) == {"f-short"}
    assert group(None) == {"f-long"}
    assert [read_plan.points_in_years(f, window) for f in candidates] == [2, 3]


_IDS = "provenance/WorldBankInternationalDebtStatistics"


@pytest.mark.parametrize(
    "years",
    [
        pytest.param("latest", id="latest"),
        pytest.param(None, id="every-date"),
        pytest.param(TimeWindow(start_year=2020, end_year=2030), id="range"),
    ],
)
def test_a_projection_pair_counts_no_point_a_read_without_its_opt_in_serves(years) -> None:
    """IDS's `Estimated` facet holds only projected points, which a read opting in to none
    serves nothing of, so option coverage counts none under any window. Its reported facet
    keeps every point in the years."""
    reported = _facet("f-reported", range(2020, 2026), provenance=_IDS)
    projected = _facet("f-estimated", range(2026, 2031), provenance=_IDS, method="Estimated")

    assert read_plan.points_in_years(reported, years) == 6
    assert read_plan.points_in_years(projected, years) == 0


def test_a_plan_holding_only_unservable_series_still_answers() -> None:
    """A series holding points in the years but no facet id the preview can dispatch is
    unservable: the plan serves nothing yet keeps its answer, whose preview says why."""
    undispatchable = replace(_facet("f", range(2010, 2021)), facet_id=None)
    plan = plan_standard(
        {("V", "country/KEN"): [undispatchable]},
        share_latest_year=False,
        members=["V"],
        years=None,
        declared=NO_DECLARED_POLICIES,
    )

    assert plan.served == ()
    assert len(plan.unservable) == 1
    assert not read_plan.serves_nothing(plan)


def test_a_pair_series_role_tuple_is_the_minted_series_key() -> None:
    """A two-role pair keys its series as a mint keys it (`series_key`, roles sorted by
    name), whatever order the plan's role names come in. Destination comes first here, which
    unsorted would put `financingRecipient` before `financingProvider`."""
    index = build_coverage_index(
        [("V", "f-a", "country/DEU", "country/KEN", [2020, 2021])],
        role_names={"V": RoleNames(donor="financingProvider", recipient="financingRecipient")},
        facet_metadata={"f-a": FacetMetadata(provenance_id="dc/base/A")},
    )

    (series,) = pair_series(
        index,
        variables=["V"],
        bound={"recipient": frozenset({"country/KEN"}), "donor": frozenset({"country/DEU"})},
        role_names={"recipient": "financingRecipient", "donor": "financingProvider"},
        years=read_plan.role_years(None, index.horizon),
    )

    assert (series.stat_var, series.role_tuple) == series_key(
        "V", ["financingRecipient", "financingProvider"], ["country/KEN", "country/DEU"]
    )
    assert series.rows == ("country/KEN", "country/DEU")


@pytest.mark.parametrize(
    ("places", "usd_count", "group", "reads"),
    [
        pytest.param(("country/FRA",), 46, {"fUSD"}, [("sv",)], id="one-place-broader-serves"),
        # The dollars hold more observations, so nothing ties and no breadth is read.
        pytest.param(("country/FRA",), 47, {"fUSD"}, [], id="one-place-no-tie-reads-none"),
        pytest.param(("country/FRA", "country/DEU"), 46, {"fEUR"}, [], id="two-places-read-none"),
    ],
)
def test_a_plan_at_one_place_breaks_a_tie_on_the_variable_s_whole_breadth(
    places, usd_count, group, reads
) -> None:
    """At one place the dollar and euro facets tie on years, count and latest date, so the
    facet broader across the whole variable serves, as a mint of the answer's Spec elects.
    Without a tie the breadth is never read. A plan naming several places reads no breadth
    and elects as before; here euros, which hold both places and lead on the unit's name."""
    eur = Facet(
        facet_id="fEUR",
        provenance_id="P",
        unit="CurrencyEUR",
        obs_count=46,
        earliest_date="1980",
        latest_date="2025",
    )
    usd = replace(eur, facet_id="fUSD", unit="CurrencyUSD", obs_count=usd_count)
    recorded: list[tuple[str, ...]] = []

    def reader(stat_vars, *, deadline):
        recorded.append(tuple(stat_vars))
        return {sv: {"fUSD": 197, "fEUR": 25} for sv in stat_vars}

    with bound_variable_breadth(reader, refuse_unread=False):
        plan = plan_standard(
            {("sv", place): (eur, usd) for place in places},
            share_latest_year=False,
            members=["sv"],
            years=None,
            places=places,
            declared=NO_DECLARED_POLICIES,
        )

    assert {f.facet_id for s in plan.series for f in s.group} == group
    assert recorded == reads


@pytest.mark.parametrize("narrowed_by", ["source-scope", "unit-filter"])
def test_a_tie_reads_the_breadth_of_the_facets_its_own_part_admits(narrowed_by) -> None:
    """Two parts of one request read one variable under different sources, or one under a unit
    filter. The dollars are the broader facet under one and the euros under the other, so each
    part's tie reads its own breadth, and a third read under the first finds it kept."""
    from dfo_data_tools.indexes.binding.catalogue import (
        bound_catalogue,
        current_source_scope,
        current_unit_hold_key,
        scoped_reads,
        unit_held_reads,
    )
    from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitRefHold
    from dfo_data_tools.materialise.facets.candidates import (
        BreadthUnread,
        joined_breadth,
        read_variable_breadths,
    )
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

    eur = Facet(
        facet_id="fEUR",
        provenance_id="P",
        unit="CurrencyEUR",
        obs_count=1,
        earliest_date="2020",
        latest_date="2020",
    )
    usd = replace(eur, facet_id="fUSD", unit="CurrencyUSD")
    reads = 0

    def reader(stat_vars, *, deadline):
        nonlocal reads
        reads += 1
        whole = current_source_scope() is None and current_unit_hold_key() is None
        counts = {"fUSD": 197, "fEUR": 25} if whole else {"fUSD": 3, "fEUR": 25}
        return dict.fromkeys(stat_vars, counts)

    def elected() -> set[str]:
        plan = plan_standard(
            {("sv", "country/FRA"): (eur, usd)},
            share_latest_year=False,
            members=["sv"],
            years=None,
            places=["country/FRA"],
            declared=NO_DECLARED_POLICIES,
        )
        return {f.facet_id for s in plan.series for f in s.group}

    hold = UnitRefHold(units=frozenset({"CurrencyEUR"}), stat_vars=frozenset({"sv"}))
    with bound_catalogue(FakeCatalogue()), bound_variable_breadth(reader, refuse_unread=False):
        whole = elected()
        # Built here: `scoped_reads` narrows the catalogue bound when it is called.
        narrowed = (
            scoped_reads(frozenset({"P"}))
            if narrowed_by == "source-scope"
            else unit_held_reads(hold)
        )
        with narrowed:
            narrow = elected()
            kept = read_variable_breadths(["sv"], places=["country/FRA"], deadline=None)["sv"]
        again = elected()
        later = (kept.known(), kept.resolve(), joined_breadth([kept, kept]).known())
        whole_breadth = read_variable_breadths(["sv"], places=["country/FRA"], deadline=None)["sv"]
        mixed = joined_breadth([kept, whole_breadth])

    assert (whole, narrow, again) == ({"fUSD"}, {"fEUR"}, {"fUSD"})
    # What was probed under the narrower catalogue keeps its counts once that has ended.
    assert later == ({"fUSD": 3, "fEUR": 25}, {"fUSD": 3, "fEUR": 25}, {"fUSD": 6, "fEUR": 50})
    assert mixed is BreadthUnread.FALLBACK
    assert reads == 2


def test_a_breadth_s_catalogue_is_freed_with_its_request() -> None:
    """A replaced catalogue is hundreds of megabytes, and the serving process collects rarely."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from dfo_data_tools.materialise.facets.candidates import read_variable_breadths
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

    catalogue = FakeCatalogue()
    held = weakref.ref(catalogue)
    gc.disable()
    try:
        with (
            bound_catalogue(catalogue),
            bound_variable_breadth(lambda stat_vars, *, deadline: {}, refuse_unread=False),
        ):
            read_variable_breadths(["sv"], places=["country/FRA"], deadline=None)["sv"].resolve()
        del catalogue
        assert held() is None
    finally:
        gc.enable()


@pytest.mark.parametrize(
    ("profiled", "usd_count", "group", "degraded"),
    [
        pytest.param({"sv": {"fUSD": 197, "fEUR": 25}}, 1, {"fUSD"}, [], id="profiled"),
        pytest.param({}, 1, {"fEUR"}, ["whole-variable breadth"], id="unread-tie-falls-back"),
        pytest.param({}, 2, {"fUSD"}, [], id="unread-without-a-tie-changes-nothing"),
    ],
)
def test_search_falls_back_on_an_unread_breadth_and_notes_a_degraded_read(
    profiled, usd_count, group, degraded
) -> None:
    """At one place the euro and dollar facets tie on every key before breadth. Search stores
    no election, so a failed breadth read leaves the tie to the unit's name and notes a
    degraded read, which marks the answer degraded and keeps it out of the cache. When the
    dollars hold more observations there is no tie, so the failed read changes nothing and
    the answer stays cacheable."""
    eur = Facet(
        facet_id="fEUR",
        provenance_id="P",
        unit="CurrencyEUR",
        obs_count=1,
        earliest_date="2020",
        latest_date="2020",
    )
    usd = replace(eur, facet_id="fUSD", unit="CurrencyUSD", obs_count=usd_count)

    with (
        recording_degraded_reads() as record,
        bound_variable_breadth(
            lambda stat_vars, *, deadline: profiled,
            refuse_unread=False,
            on_fallback=_note_breadth_fallback,
        ),
    ):
        plan = plan_standard(
            {("sv", "country/FRA"): (eur, usd)},
            share_latest_year=False,
            members=["sv"],
            years=None,
            places=["country/FRA"],
            declared=NO_DECLARED_POLICIES,
        )

    assert {f.facet_id for s in plan.series for f in s.group} == group
    assert record.reads == degraded


def test_a_one_role_continuation_counts_the_observations_of_every_row_of_a_member():
    """A one-role read of a two-role variable sums the rows each debtor holds under every
    creditor. Kenya's reported rows end in 2022 and both creditors' estimates run to 2025,
    so each later year adds two observations: the count a year-by-year read of the same
    pairs gives."""
    from dfo_apis.search.retrieval.materialise.role_scope import role_index_for_named_entities
    from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
    from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan

    sv, kenya = "TESTFIXTURE/OneRoleContinuation/Flow", "country/KEN"
    index = build_coverage_index(
        [
            (sv, "rec", "country/CHN", kenya, [2020, 2021, 2022]),
            (sv, "rec", "country/FRA", kenya, [2020, 2021]),
            (sv, "est", "country/CHN", kenya, [2023, 2024, 2025]),
            (sv, "est", "country/FRA", kenya, [2022, 2023, 2024, 2025]),
        ],
        role_names={sv: RoleNames(donor="creditor", recipient="debtor")},
    )
    first, last = 2020, 2025
    candidates = merge_role_candidates(
        role_index_for_named_entities(
            [sv],
            {"debtor": [kenya]},
            time_period=[str(y) for y in range(first, last + 1)],
            coverage_index=index,
        ),
        [sv],
    )
    plan = BulkPlan(
        members=(sv,),
        years=TimeWindow(start_year=first, end_year=last),
        facet_id="rec",
        selected=lead_selected(candidates, "rec"),
        continuing=("est",),
        candidates=candidates,
        declared=NO_DECLARED_POLICIES,
    )

    def counts(facet_id: str, start: int, end: int) -> dict:
        (candidate,) = candidates[facet_id].by_sv[sv]
        return dict(
            candidate.pairs.head(
                candidate.pair_count, first_year=start, last_year=end, with_data=True
            )
        )

    expected = counts("rec", first, last)
    for year in range(first, last + 1):
        later = counts("rec", year, last)
        for role_tuple, n_obs in counts("est", year, year).items():
            if role_tuple not in later:
                expected[role_tuple] = expected.get(role_tuple, 0) + n_obs

    assert expected == {(("debtor", kenya),): 11}
    assert plan.continued_pairs == {sv: expected}
    assert plan.observation_count == 11
    assert plan.max_pair_observations == 11


def test_a_bulk_plan_reads_its_pairs_once_for_its_scope_and_population(monkeypatch) -> None:
    """A bulk plan's scope members and population each read its pairs once, however many
    readers ask: coverage, the stated scope and each served-nothing gate read the same
    plan, which over a CRS family's hundreds of members cost a coverage scan apiece."""
    from dfo_apis.search.retrieval.materialise.role_scope import role_index_for_named_entities
    from dfo_apis.search.retrieval.plans.coverage import scope_members
    from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
    from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan

    sv, kenya = "TESTFIXTURE/BulkScopeOnce/Flow", "country/KEN"
    index = build_coverage_index(
        [
            (sv, "f1", "country/CHN", kenya, [2021, 2022]),
            (sv, "f1", "country/FRA", kenya, [2022]),
            (sv, "f1", "country/USA", kenya, [2019]),
        ],
        role_names={sv: RoleNames(donor="creditor", recipient="debtor")},
    )
    candidates = merge_role_candidates(
        role_index_for_named_entities(
            [sv], {"debtor": [kenya]}, time_period=["2021", "2022"], coverage_index=index
        ),
        [sv],
    )
    plan = BulkPlan(
        members=(sv,),
        years=TimeWindow(start_year=2021, end_year=2022),
        facet_id="f1",
        selected=lead_selected(candidates, "f1"),
        candidates=candidates,
        declared=NO_DECLARED_POLICIES,
    )
    reads: list[BulkPlan] = []
    read = BulkPlan.member_pairs

    def counted(self: BulkPlan):
        reads.append(self)
        return read(self)

    monkeypatch.setattr(BulkPlan, "member_pairs", counted)
    form = CoverageForm(open_axis=("creditors", "donor"))

    assert [scope_members(plan, form) for _ in range(3)] == [[kenya]] * 3
    assert [plan.population for _ in range(3)] == [2] * 3
    assert len(reads) == 2
    assert BulkPlan.population.__get__(replace(plan), BulkPlan) == 2
    assert len(reads) == 3


def test_a_plan_read_in_years_keeps_a_series_by_its_group_or_its_filtered_candidates() -> None:
    """Read in 2016 and 2018, the span 2016 to 2018. "group-gap" elects a group holding 2017
    alone, a gap year, beside a candidate outside the group holding 2016: it serves no point
    in those years and leaves the plan, since the span would read it and find nothing.
    "filtered" lost every candidate to the facet filter and stays, so the read counts it as
    rejected. "group" holds 2018 in its group, and "unservable" holds 2016 in a candidate
    with no facet id, which the read counts as failed: both stay."""
    in_group = _facet("g", range(2017, 2018))
    unservable = replace(_facet("u", range(2016, 2017)), facet_id=None)
    series = {
        "group-gap": ((in_group, _facet("o", range(2016, 2017))), (in_group,)),
        "filtered": ((), ()),
        "group": ((_facet("h", range(2018, 2019)),), (_facet("h", range(2018, 2019)),)),
        "unservable": ((unservable,), ()),
    }
    plan = PairPlan(
        share_latest_year=False,
        members=tuple(series),
        years=None,
        series=tuple(
            PlanSeries(
                stat_var=sv,
                role_tuple=(("observationAbout", "country/ZZZ"),),
                candidates=candidates,
                group=group,
            )
            for sv, (candidates, group) in series.items()
        ),
        declared=NO_DECLARED_POLICIES,
    )

    narrowed = read_plan.read_in_years(plan, frozenset({2016, 2018}))

    assert narrowed is not None
    assert narrowed.years == TimeWindow(start_year=2016, end_year=2018)
    assert [s.stat_var for s in narrowed.series] == ["filtered", "group", "unservable"]


@pytest.mark.parametrize("complete", [True, False], ids=["complete-dates", "span-only"])
def test_a_monthly_facet_is_cut_at_its_source_partial_month(complete):
    """A monthly source marked partial from June 2025 serves its facet through May 2025, as a
    mint judging each row keeps 2025-01 to 2025-05 of a range and serves 2025-05 under
    `latest`, whether the facet lists every date or only its span."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import documenting

    source = "provenance/SomeMonthlySource"
    months = tuple(f"{year}-{month:02d}" for year in (2024, 2025) for month in range(1, 13))
    months = months[: months.index("2025-09") + 1]
    facet = Facet(
        obs_count=len(months),
        earliest_date=months[0],
        latest_date=months[-1],
        facet_id="fMonthly",
        provenance_id=source,
        dates=months,
        values=(1.0,) * len(months),
        dates_complete=complete,
    )
    series = PlanSeries(stat_var="Count_Person", role_tuple=(), candidates=(facet,), group=(facet,))
    marked = {"lastDataRefreshDate": ("2026-10-29",), "partialObservationDate": ("2025-06",)}

    with bound_catalogue(documenting({source: marked})):
        assert plan_series.kept_dates(facet, (months[0], months[-1])) == ("2024-01", "2025-05")
        assert series.latest_period == "2025-05"
        assert plan_series.kept_points(facet, months, include=frozenset())[-1] == "2025-05"


def test_a_plan_serves_what_each_scope_and_build_serves_and_counts_it_once(monkeypatch) -> None:
    """South marks 2025 partial and North marks nothing. A read admitting both ends the ledger's
    series in 2024 beside the plain one, and a read of the same plan admitting North alone, or
    under a build with no mark, serves the ledger's 2025. A second read under the same scope and
    build finds the groups and dates of the first, and a facet's source is judged once for all
    its dates."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, scoped_reads
    from dfo_data_tools.indexes.source_facts import served_periods
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import documenting
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, PLAIN, SOUTH, bound_ledger_index

    def series(provenance: str, last: int) -> PlanSeries:
        dates = tuple(str(year) for year in range(2020, last + 1))
        facet = Facet(
            obs_count=len(dates),
            earliest_date=dates[0],
            latest_date=dates[-1],
            facet_id=provenance,
            provenance_id=provenance,
            dates=dates,
            values=(1.0,) * len(dates),
        )
        return PlanSeries(stat_var=provenance, role_tuple=(), candidates=(facet,), group=(facet,))

    ledger, plain = series(LEDGER, 2025), series(PLAIN, 2024)
    plan = PairPlan(
        share_latest_year=False,
        members=(LEDGER, PLAIN),
        years="latest",
        series=(ledger, plain),
        declared=NO_DECLARED_POLICIES,
    )
    in_2025 = replace(plan, years=TimeWindow(start_year=2025, end_year=2025))
    dates = {"lastDataRefreshDate": ("2026-10-29",)}
    marked = {**dates, "partialObservationDate": ("2025",)}

    def read() -> tuple[tuple[PlanSeries, ...], tuple[PlanSeries, ...], str]:
        return plan.served, in_2025.held, ledger.point_dates(None)[-1]

    with (
        bound_ledger_index(),
        bound_catalogue(documenting({NORTH: dates, SOUTH: marked, PLAIN: dates})),
    ):
        first = read()
        with scoped_reads(frozenset({NORTH, PLAIN})):
            assert read() == ((ledger,), (ledger,), "2025")
        assert first == ((ledger, plain), (), "2024")
        assert plan.served is first[0]
        assert plan.held is plan.held
        assert ledger.point_dates(None) is ledger.point_dates(None)
        assert plan_series.opt_in(None) is plan_series.opt_in(in_2025.years)
        judged, judge_facet = [], served_periods.judge_facet
        monkeypatch.setattr(
            served_periods, "judge_facet", lambda **kw: judged.append(kw) or judge_facet(**kw)
        )
        plan_series.kept_points(ledger.group[0], ledger.group[0].dates, include=frozenset())
        assert len(judged) == 1

    with (
        bound_ledger_index(),
        bound_catalogue(
            replace(
                documenting({NORTH: dates, SOUTH: dates, PLAIN: dates}), build_id="unmarked-build"
            )
        ),
    ):
        assert read() == ((ledger,), (ledger,), "2025")


def test_an_answer_reads_each_group_s_dates_once_per_window(monkeypatch) -> None:
    """The served dates, the download extent, the data's years and the continuation check of one
    plan, and of a plan derived from it, read each facet once under the plan's window and once
    under every date."""
    reads: list[tuple[str | None, object]] = []
    facet_dates = plan_series.facet_dates

    def counted(facet: Facet, years: plan_series.PlanYears) -> plan_series.ServedDates | None:
        reads.append((facet.facet_id, years))
        return facet_dates(facet, years)

    monkeypatch.setattr(plan_series, "facet_dates", counted)
    monkeypatch.setattr(read_plan, "facet_dates", counted)
    window = TimeWindow(start_year=2020, end_year=2022)
    plan = plan_standard(
        {
            ("sv", "country/KEN"): [_facet("f-a", range(2010, 2025))],
            ("sv", "country/NOR"): [_facet("f-b", range(2015, 2022))],
        },
        share_latest_year=False,
        members=["sv"],
        years=window,
        declared=NO_DECLARED_POLICIES,
    )
    reads.clear()

    for each in (plan, replace(plan, request_filtered=True)):
        assert served_dates(each) == {"sv": ("2020", "2022")}
        assert pair_extent(each, window).window == window
        assert read_plan.data_years(each) == (2010, 2024)
        assert not read_plan.serves_continuation(each)

    assert sorted(reads, key=str) == sorted(
        [("f-a", window), ("f-b", window), ("f-a", None), ("f-b", None)], key=str
    )


_MONTHS = ("2023-11", "2023-12", "2024-01", "2024-02", "2024-03")
_QUARTERS = ("2023-Q3", "2023-Q4", "2024-Q1")


@pytest.mark.parametrize(
    ("dates", "span", "years", "mark", "expected"),
    [
        (("2019", "2021", "2023"), None, (2020, 2022), None, ("2021", "2021")),
        (("2019", "2023"), None, (2020, 2022), None, None),
        (("2023", "2019", "2021"), None, (2020, None), None, ("2021", "2023")),
        (("2019", "2021", "2023"), None, (None, 2021), None, ("2019", "2021")),
        (_MONTHS, None, (2024, 2024), None, ("2024-01", "2024-03")),
        (_MONTHS, None, (2024, 2024), "2024-03", ("2024-01", "2024-02")),
        (_MONTHS, None, (2024, 2024, "partial"), "2024-03", ("2024-01", "2024-03")),
        (_MONTHS, None, "latest", "2024-03", ("2023-11", "2024-02")),
        (_MONTHS, None, None, None, ("2023-11", "2024-03")),
        (_QUARTERS, None, (None, 2023), None, ("2023-Q3", "2023-Q4")),
        (("2019", "undated"), None, (2020, 2022), None, ("undated", "undated")),
        (("2023",), None, (2023, 2023), "2023", None),
        ((), ("2010", "2030"), (2020, 2022), None, ("2020", "2022")),
        ((), ("2010-05", "2021-06"), (2010, None), None, ("2010-05", "2021-06")),
        ((), (None, "2021"), (2020, 2022), None, ("2020", "2021")),
        ((), (None, None), (2020, None), None, ("2020", None)),
        ((), ("undated", "undated"), (2020, 2022), None, ("2020", "2022")),
        ((), ("2010", "2015"), (2020, 2022), None, None),
        ((), (None, None), None, None, (None, None)),
    ],
)
def test_a_facet_s_dates_in_a_window(dates, span, years, mark, expected) -> None:
    """Years, months, quarters, dates with no year and unknown bounds, under ranges, `latest` and
    every date, with a source's partial mark and the opt-in to it."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import documenting

    source = "provenance/SomeSource"
    earliest, latest = span or (min(dates), max(dates))
    facet = Facet(
        obs_count=len(dates) or 5,
        earliest_date=earliest,
        latest_date=latest,
        facet_id="f",
        provenance_id=source,
        dates=dates,
        values=(1.0,) * len(dates),
    )
    if isinstance(years, tuple):
        start, end, *include = years
        years = TimeWindow(start_year=start, end_year=end, include=include or None)
    facts = {"lastDataRefreshDate": ("2026-10-29",)}
    if mark is not None:
        facts["partialObservationDate"] = (mark,)

    with bound_catalogue(documenting({source: facts})):
        assert plan_series.facet_dates(facet, years) == expected
        assert plan_series.facet_dates(replace(facet, obs_count=0), years) is None
        if dates:
            short = replace(facet, obs_count=len(dates) + 1, dates_complete=False)
            unlisted = replace(short, dates=(), values=())
            assert plan_series.facet_dates(short, years) == plan_series.facet_dates(unlisted, years)


def test_no_dates_need_no_catalogue() -> None:
    from dfo_data_tools.indexes.binding import catalogue

    facet = Facet(obs_count=1, earliest_date="2020", latest_date="2020", provenance_id="p")

    def kept_unbound(*dates: str) -> list[str]:
        catalogue.BOUND.set(None)
        return plan_series.kept_points(facet, dates, include=frozenset())

    with pytest.raises(catalogue.CatalogueNotBound):
        copy_context().run(kept_unbound, "2020")
    assert copy_context().run(kept_unbound) == []


def test_a_continuation_starts_after_the_selection_s_last_year_its_partial_cut_keeps(
    search_settings,
) -> None:
    """`_FLOW` holds `fM1` at `_AAA` to 2025, a year CRS marks partial, and at `_BBB` to
    2020, and `fE`, an estimate of CRS in the same unit, to 2026. A mint over 2015 to 2026
    cuts `fM1`'s 2025 and every `fE` row from 2025, so `fM1` ends at `_AAA` in 2024 and `fE`
    continues it with no row, and no continuation year is counted."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        dev_provenance_nodes,
        documenting,
    )

    crs = "provenance/OECDCreditorReportingSystem"
    search_settings(obs_preview_max_pairs=1)
    rows = [
        (_FLOW, "fM1", ABSENT_ENTITY, _AAA, list(range(2015, 2026))),
        (_FLOW, "fM1", ABSENT_ENTITY, _BBB, list(range(2015, 2021))),
        (_FLOW, "fE", ABSENT_ENTITY, _AAA, list(range(2015, 2027))),
    ]
    index = build_coverage_index(
        rows,
        role_names={_FLOW: RoleNames(donor=None, recipient="debtor")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=crs,
                measurement_method=method,
                unit="CurrencyUSD",
                observation_period="P1Y",
            )
            for facet_id, method in (("fM1", "Commitment"), ("fE", "Estimated"))
        },
    )
    with bound_catalogue(documenting({crs: dev_provenance_nodes()[crs]})):
        plan = role_plan(
            [_FLOW],
            member_facts={_FLOW: _Constraints()},
            names={"destination": "debtor"},
            subject_dcids=[_AAA, _BBB],
            origin_dcids=[],
            bound_roles={"recipient": frozenset({_AAA, _BBB})},
            years=read_plan.role_years(
                DateRequest(window=TimeWindow(start_year=2015, end_year=2026), latest=False),
                index.horizon,
            ),
            coverage_index=index,
            declared=NO_DECLARED_POLICIES,
        )
        assert isinstance(plan, BulkPlan)
        assert (plan.facet_id, plan.continuing) == ("fM1", ("fE",))

        assert sorted(plan.selected_ends(_FLOW).values()) == [2020, 2024]
        assert list(plan.continued_years(_FLOW)) == []


def test_a_download_counting_kept_years_leaves_out_the_partial_year():
    """A CRS series to 2025, a year CRS marks partial, read from 2020 with a conversion
    keeping 2020 to 2025 writes the five rows to 2024 a mint keeps, and serves those years."""
    from dfo_apis.search.retrieval.download import series_rows, series_years
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        dev_provenance_nodes,
        documenting,
    )

    crs = "provenance/OECDCreditorReportingSystem"
    dates = tuple(str(year) for year in range(2015, 2026))
    facet = Facet(
        obs_count=len(dates),
        earliest_date=dates[0],
        latest_date=dates[-1],
        facet_id="fCrs",
        provenance_id=crs,
        dates=dates,
        values=(1.0,) * len(dates),
    )
    series = PlanSeries(stat_var="Count_Person", role_tuple=(), candidates=(facet,), group=(facet,))
    years = TimeWindow(start_year=2020)

    with bound_catalogue(documenting({crs: dev_provenance_nodes()[crs]})):
        assert series_rows(series, years, frozenset(range(2020, 2026))) == (5, True)
        assert series_years(series, years) == frozenset(range(2020, 2025))
