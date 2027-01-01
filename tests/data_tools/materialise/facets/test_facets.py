from __future__ import annotations

import dataclasses
import itertools
import time
from dataclasses import replace
from functools import reduce
from itertools import product
from typing import Literal

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
    FacetDefaultPolicy,
    build_facet,
    earliest_date,
    latest_date,
    parse_ordered_facets,
)
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.datacommons.sdmx.query import Among
from dfo_data_tools.indexes.series_coverage.facets import facet_candidates
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.facets import facets as facets_facets
from dfo_data_tools.materialise.facets.candidates import (
    DEPLOYMENT_FACET_POLICY,
    DEPLOYMENT_FACET_POLICY_VERSION,
    MAX_ALTERNATIVES_PER_ISSUE,
    CoverageAdmission,
    FacetBinding,
    MemberProbe,
    PlaceAdmission,
    UnitRequest,
    default_scope_of,
    facet_from_coverage_candidate,
    fetch_role_bindings,
    merge_facets,
    nominal_currency,
    unit_currency_code,
)
from dfo_data_tools.materialise.facets.facets import (
    Cadence,
    cadences_by_member,
    declared_default_policies,
    narrow_to_window,
    overlaps_window,
    probe_collection_candidates,
    probe_facets,
    rank_candidates,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetElection,
    FacetSelection,
    facet_election,
    joint_dispatch_facet_ids,
    joint_matches,
    select_facet,
)
from dfo_data_tools.materialise.rates.recipes import NonCurrencyUnitError
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope, DefaultPresence
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import (
    CollectionProbeCeilingExceededError,
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.wire.problem import Alternative
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise._group_support import served_alone
from tests.data_tools.materialise._scope_availability import NO_SCOPE_READ
from tests.data_tools.materialise.conftest import FakeGraphReader

_STAT_VAR = "dcid:MalariaGrantDisbursements"

_FACET_KEN = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=402,
    earliest_date="1991",
    latest_date="2024",
)
_FACET_TGO = Facet(
    facet_id="facet2",
    provenance_id="IMF_WEO",
    measurement_method="Amount",
    unit="EUR",
    obs_count=10,
    earliest_date="2005",
    latest_date="2023",
)
_FACET_TGO_DUPLICATE_ID = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=999,
    earliest_date="1991",
    latest_date="2024",
)


def test_probe_facets_unions_across_entities_merging_a_recurring_facet_id():
    # facet1 is reported for KEN and TGO, merged into one candidate, so ranking reflects every
    # probed entity, not the order of `bound_entities`.
    graph = FakeGraphReader(
        facets={
            (_STAT_VAR, "country/KEN"): [_FACET_KEN, _FACET_TGO_DUPLICATE_ID],
            (_STAT_VAR, "country/TGO"): [_FACET_TGO],
        }
    )

    probe = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var=_STAT_VAR,
        bound_entities=["country/KEN", "country/TGO"],
        settle=True,
        graph=graph,
    )

    assert probe.candidates == (
        # Both places date the facet by year, so the merge keeps its annual evidence.
        replace(_FACET_KEN, obs_count=402 + 999, annual_evidence=True),
        _FACET_TGO,
    )
    # Each facet id keeps the places it was admitted at, which the merge drops.
    assert probe.admission == PlaceAdmission(
        places_by_facet={
            "facet1": frozenset({"country/KEN"}),
            "facet2": frozenset({"country/TGO"}),
        }
    )


def test_probe_facets_merge_widens_earliest_and_latest_date():
    early = Facet(
        facet_id="facet1",
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=5,
        earliest_date="1990",
        latest_date="2000",
    )
    late = Facet(
        facet_id="facet1",
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=7,
        earliest_date="1995",
        latest_date="2010",
    )
    graph = FakeGraphReader(
        facets={
            (_STAT_VAR, "country/KEN"): [early],
            (_STAT_VAR, "country/TGO"): [late],
        }
    )

    (merged,) = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var=_STAT_VAR,
        bound_entities=["country/KEN", "country/TGO"],
        settle=True,
        graph=graph,
    ).candidates

    assert merged.obs_count == 12
    assert merged.earliest_date == "1990"
    assert merged.latest_date == "2010"


_EARTH_COUNTRIES = {("Earth", "Country"): ["country/KEN", "country/TGO", "country/UGA"]}


def test_probe_facets_with_no_bound_entity_merges_every_place_availability_names():
    world = replace(_FACET_KEN, facet_id="facetWorld", obs_count=900)
    graph = FakeGraphReader(
        facets={
            (_STAT_VAR, "country/KEN"): [_FACET_KEN],
            (_STAT_VAR, "country/TGO"): [_FACET_TGO_DUPLICATE_ID, _FACET_TGO],
            (_STAT_VAR, "Earth"): [world],
        },
        child_places=_EARTH_COUNTRIES,
    )
    availability = graph.scope_availability()

    probe = probe_facets(
        stat_var=_STAT_VAR, bound_entities=(), settle=True, graph=graph, availability=availability
    )

    assert [(c.facet_id, c.obs_count) for c in probe.candidates] == [
        ("facet1", _FACET_KEN.obs_count + _FACET_TGO_DUPLICATE_ID.obs_count),
        ("facet2", _FACET_TGO.obs_count),
        ("facetWorld", 900),
    ]
    # Uganda has no data, so it is neither probed nor fetched.
    assert probe.admission == PlaceAdmission(
        places_by_facet={
            "facet1": frozenset({"country/KEN", "country/TGO"}),
            "facet2": frozenset({"country/TGO"}),
            "facetWorld": frozenset({"Earth"}),
        }
    )
    assert probe.scope == DefaultPlaceScope(
        places=("country/KEN", "country/TGO", "Earth"), every_place=True
    )
    assert availability.reads == [(_STAT_VAR,)]
    assert graph.calls["child_places_batch"] == 0
    assert graph.presence_reads == []
    assert graph.calls["variable_facets_batch"] == 1


def test_probe_facets_past_the_availability_cap_probes_the_countries_with_data():
    world = replace(_FACET_KEN, facet_id="facetWorld")
    graph = FakeGraphReader(
        facets={(_STAT_VAR, "country/KEN"): [_FACET_KEN], (_STAT_VAR, "Earth"): [world]},
        child_places=_EARTH_COUNTRIES,
    )

    probe = probe_facets(
        stat_var=_STAT_VAR,
        bound_entities=(),
        settle=True,
        graph=graph,
        availability=_CappedAvailability(),
    )

    # The countries fallback leaves Earth out of a scope that has a country.
    assert probe.scope == DefaultPlaceScope(places=("country/KEN",), every_place=False)
    assert probe.candidates == (_FACET_KEN,)
    assert graph.presence_reads == [
        ((_STAT_VAR,), ("country/KEN", "country/TGO", "country/UGA", "Earth"))
    ]


class _CappedAvailability:
    def source_key(self) -> str:
        return "fake-availability"

    def availability_values(self, *, variables, component, max_values: int, **_kwargs):
        raise SdmxCapExceededError(
            "too many places", cap_kind="values", cap=max_values, observed=max_values + 1
        )


def test_probe_facets_with_a_worldwide_total_alone_probes_earth():
    world = replace(_FACET_KEN, facet_id="facetWorld")
    graph = FakeGraphReader(facets={(_STAT_VAR, "Earth"): [world]}, child_places=_EARTH_COUNTRIES)

    probe = probe_facets(
        stat_var=_STAT_VAR,
        bound_entities=(),
        settle=True,
        graph=graph,
        availability=graph.scope_availability(),
    )

    assert probe == _admitted(world, "Earth", places=("Earth",))


def test_probe_facets_with_no_bound_entity_reads_no_facet_when_no_place_holds_data():
    graph = FakeGraphReader(child_places=_EARTH_COUNTRIES)

    probe = probe_facets(
        stat_var=_STAT_VAR,
        bound_entities=(),
        settle=True,
        graph=graph,
        availability=graph.scope_availability(),
    )

    assert probe == _NOTHING_ADMITTED
    assert graph.calls["variable_facets_batch"] == 0


def test_a_group_past_the_probe_pair_cap_refuses_before_any_facet_read(monkeypatch):
    # The pair cap is the backstop for many StatVars at a full scope: 40 at 5,000 places.
    monkeypatch.setattr(facets_facets, "MAX_COLLECTION_PROBE_PAIRS", 5)
    graph = FakeGraphReader(
        facets={
            (stat_var, place): [_FACET_KEN]
            for stat_var in ("A", "B")
            for place in ("country/KEN", "country/TGO", "Earth")
        }
    )

    with pytest.raises(CollectionProbeCeilingExceededError, match="6 stat_var") as refused:
        probe_collection_candidates(
            [_unbound("A"), _unbound("B")],
            settle=True,
            graph=graph,
            availability=graph.scope_availability(),
        )

    assert refused.value.code == "scope_too_broad"
    assert graph.calls["observation_facets_batch_many"] == 0


def test_the_pair_cap_counts_each_member_at_its_own_scope(monkeypatch):
    """1 + 1 + 2 = 4 pairs at the members' scopes, against 12 at the union of four places."""
    monkeypatch.setattr(facets_facets, "MAX_COLLECTION_PROBE_PAIRS", 4)
    graph = FakeGraphReader(
        facets={
            ("A", "country/KEN"): [_FACET_KEN],
            ("B", "country/TGO"): [_FACET_KEN],
            ("C", "country/UGA"): [_FACET_KEN],
            ("C", "Earth"): [_FACET_KEN],
        }
    )
    requests = [_unbound("A"), _unbound("B"), _unbound("C")]

    probed = probe_collection_candidates(
        requests, settle=True, graph=graph, availability=graph.scope_availability()
    )

    assert [member.places for member in probed] == [
        ("country/KEN",),
        ("country/TGO",),
        ("country/UGA", "Earth"),
    ]
    monkeypatch.setattr(facets_facets, "MAX_COLLECTION_PROBE_PAIRS", 3)
    with pytest.raises(CollectionProbeCeilingExceededError, match="4 stat_var"):
        probe_collection_candidates(
            requests, settle=True, graph=graph, availability=graph.scope_availability()
        )


_NOTHING_ADMITTED = MemberProbe(candidates=(), admission=PlaceAdmission(places_by_facet={}))


def _admitted(facet: Facet, *admitted_at: str, places: tuple[str, ...]) -> MemberProbe:
    return MemberProbe(
        candidates=(facet,),
        admission=PlaceAdmission(places_by_facet={facet.facet_id: frozenset(admitted_at)}),
        places=places,
    )


def _unbound(bare_stat_var: str) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=f"dcid:{bare_stat_var}",
        role_bindings={},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )


_BARE = "MalariaGrantDisbursements"


class _ProbeRecordingGraph(FakeGraphReader):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.probed: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def observation_facets_batch_many(
        self, *, stat_vars, entities, needs_dates=False, deadline=None
    ):
        self.probed.append((tuple(stat_vars), tuple(entities)))
        return super().observation_facets_batch_many(
            stat_vars=stat_vars, entities=entities, needs_dates=needs_dates, deadline=deadline
        )


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_members_probed_together_are_each_probed_and_admitted_at_their_own_places(order):
    other, togo, twin = "OtherStatVar", "TogoStatVar", "TwinStatVar"
    world = replace(_FACET_KEN, facet_id="facetWorld")
    graph = _ProbeRecordingGraph(
        facets={
            (_BARE, "country/KEN"): [_FACET_KEN],
            (_BARE, "Earth"): [world],
            (other, "Earth"): [world],
            (togo, "country/TGO"): [_FACET_TGO],
            (twin, "country/TGO"): [_FACET_TGO],
        }
    )
    stat_vars = [*((_BARE, other, togo)[position] for position in order), twin]

    probed = dict(
        zip(
            stat_vars,
            probe_collection_candidates(
                [_unbound(stat_var) for stat_var in stat_vars],
                settle=True,
                graph=graph,
                availability=graph.scope_availability(),
            ),
            strict=True,
        )
    )

    # One batch per distinct place list; members with the same places share one.
    assert sorted(graph.probed) == sorted(
        [
            ((_BARE,), ("country/KEN", "Earth")),
            ((other,), ("Earth",)),
            (tuple(sv for sv in stat_vars if sv in (togo, twin)), ("country/TGO",)),
        ]
    )
    assert probed == {
        _BARE: MemberProbe(
            candidates=(_FACET_KEN, world),
            admission=PlaceAdmission(
                places_by_facet={
                    "facet1": frozenset({"country/KEN"}),
                    "facetWorld": frozenset({"Earth"}),
                }
            ),
            places=("country/KEN", "Earth"),
        ),
        togo: _admitted(_FACET_TGO, "country/TGO", places=("country/TGO",)),
        twin: _admitted(_FACET_TGO, "country/TGO", places=("country/TGO",)),
        other: _admitted(world, "Earth", places=("Earth",)),
    }
    for stat_var in stat_vars:
        assert probed[stat_var] == probe_facets(
            stat_var=stat_var,
            bound_entities=(),
            settle=True,
            graph=graph,
            availability=graph.scope_availability(),
        )


def test_the_mint_orders_a_groups_scope_as_search_orders_a_union():
    presence = DefaultPresence(
        countries=(),
        scopes={
            "W": DefaultPlaceScope(places=("Earth",), every_place=True),
            "A": DefaultPlaceScope(places=("country/TGO", "country/KEN"), every_place=False),
        },
    )
    members = [
        MemberProbe(
            candidates=(),
            admission=PlaceAdmission(places_by_facet={}),
            places=presence.scope(stat_var).places,
            every_place=presence.scope(stat_var).every_place,
        )
        for stat_var in ("W", "A")
    ]

    assert default_scope_of(members) == presence.union_scope(["W", "A"])
    assert default_scope_of(members) == DefaultPlaceScope(
        places=("country/KEN", "country/TGO", "Earth"), every_place=False
    )
    assert default_scope_of(members[:1]).every_place


def test_fetch_role_bindings_names_the_default_places_only_for_a_request_binding_no_entity():
    places = ("country/KEN", "country/TGO")

    assert fetch_role_bindings({}, ("observationAbout",), places=places) == {
        "observationAbout": places
    }
    bound = {"observationAbout": ["country/UGA"]}
    assert fetch_role_bindings(bound, ("observationAbout",), places=places) is bound
    # Coverage supplies a role-bearing request's filter.
    assert fetch_role_bindings({}, ("recipient",), places=places) == {}


def test_probe_facets_role_bearing_with_no_bound_role_covers_every_coverage_row():
    coverage = build_coverage_index(
        [
            ("MalariaGrantDisbursements", "facet1", "country/FRA", "country/KEN", [2019, 2020]),
            ("MalariaGrantDisbursements", "facet1", "country/DEU", "country/TGO", [2020]),
        ],
        role_names={
            "MalariaGrantDisbursements": RoleNames(
                donor="financingProvider", recipient="financingRecipient"
            )
        },
    )
    graph = FakeGraphReader()

    unbound = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="MalariaGrantDisbursements",
        bound_entities=(),
        settle=True,
        graph=graph,
        declared_roles=("financingProvider", "financingRecipient"),
        role_bindings={},
        coverage=coverage,
    )
    kenya = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="MalariaGrantDisbursements",
        bound_entities=["country/KEN"],
        settle=True,
        graph=graph,
        declared_roles=("financingProvider", "financingRecipient"),
        role_bindings={"financingRecipient": ["country/KEN"]},
        coverage=coverage,
    )

    population = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="MalariaGrantDisbursements",
        bound_entities=(),
        settle=True,
        graph=graph,
        declared_roles=("financingProvider", "financingRecipient"),
        role_bindings={"financingRecipient": Among(members=("country/KEN",), side="bilateral")},
        coverage=coverage,
    )

    assert [(c.facet_id, c.obs_count) for c in unbound.candidates] == [("facet1", 3)]
    assert [(c.facet_id, c.obs_count) for c in kenya.candidates] == [("facet1", 2)]
    assert [(c.facet_id, c.obs_count) for c in population.candidates] == [("facet1", 2)]
    assert unbound.admission == kenya.admission == CoverageAdmission()
    assert sum(graph.calls.values()) == 0


_WINDOWS_READ_DATED = [
    (None, False),
    (RequestedWindow(kind="all"), False),
    (RequestedWindow(kind="latest"), False),
    (RequestedWindow(kind="range", start_year=2010, end_year=2020), True),
    (RequestedWindow(kind="range", start_year=2010, end_year=2026, end_unstated=True), True),
]


@pytest.mark.parametrize("bound", [("country/KEN",), ()], ids=["bound", "default_scope"])
@pytest.mark.parametrize(("window", "dated"), _WINDOWS_READ_DATED)
def test_probe_facets_forwards_deadline_and_reads_dates_under_a_range_only(
    window: RequestedWindow | None, dated: bool, bound: tuple[str, ...]
):
    graph = FakeGraphReader(facets={(_STAT_VAR, "country/KEN"): [_FACET_KEN]})
    deadlines: list[float | None] = []
    original = graph.variable_facets_batch

    def recording_variable_facets_batch(**kwargs):
        deadlines.append(kwargs.get("deadline"))
        return original(**kwargs)

    graph.variable_facets_batch = recording_variable_facets_batch  # type: ignore[method-assign]
    deadline = time.monotonic() + 30

    probe_facets(
        availability=NO_SCOPE_READ if bound else graph.scope_availability(),
        stat_var=_STAT_VAR,
        bound_entities=bound,
        settle=True,
        graph=graph,
        window=window,
        deadline=deadline,
    )

    assert deadlines == [deadline]
    assert graph.facet_reads == [("variable_facets_batch", dated)]


def test_probe_facets_observation_about_declared_roles_takes_graph_path_byte_identical():
    # Both ignore `role_bindings`, even when supplied.
    graph = FakeGraphReader(facets={(_STAT_VAR, "country/KEN"): [_FACET_KEN]})

    via_default = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var=_STAT_VAR,
        bound_entities=["country/KEN"],
        settle=True,
        graph=graph,
    )
    via_explicit = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var=_STAT_VAR,
        bound_entities=["country/KEN"],
        settle=True,
        graph=graph,
        declared_roles=("observationAbout",),
        role_bindings={"observationAbout": ["country/KEN"]},
    )

    assert via_default == via_explicit
    assert via_default.candidates == (_FACET_KEN,)
    assert graph.calls["variable_facets_batch"] == 2


def test_probe_facets_role_bearing_no_coverage_raises_usage_error():
    with pytest.raises(MaterialisationUsageError, match="MalariaGrantDisbursements"):
        probe_facets(
            availability=NO_SCOPE_READ,
            stat_var="MalariaGrantDisbursements",
            bound_entities=["country/KEN"],
            settle=True,
            graph=FakeGraphReader(),
            declared_roles=("financingRecipient",),
            role_bindings={"financingRecipient": ["country/KEN"]},
        )


def _coverage_naming_another_stat_var():
    return build_coverage_index(
        [("OtherStatVar", "facet1", "country/FRA", "country/KEN", [2020])],
        role_names={
            "OtherStatVar": RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
    )


def test_probe_facets_two_role_uncovered_stat_var_returns_no_candidates():
    graph = FakeGraphReader(facets={("MalariaGrantDisbursements", "country/KEN"): [_FACET_KEN]})

    probe = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="MalariaGrantDisbursements",
        bound_entities=["country/KEN"],
        settle=True,
        graph=graph,
        declared_roles=("financingProvider", "financingRecipient"),
        role_bindings={"financingRecipient": ["country/KEN"]},
        coverage=_coverage_naming_another_stat_var(),
    )

    assert probe == MemberProbe(candidates=(), admission=CoverageAdmission())
    assert graph.calls["variable_facets_batch"] == 0


def test_probe_facets_one_role_uncovered_stat_var_returns_no_candidates():
    # A one-role StatVar's rows have no donor.
    graph = FakeGraphReader(facets={("DebtService", "country/GHA"): [_FACET_KEN]})

    probe = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="DebtService",
        bound_entities=["country/GHA"],
        settle=True,
        graph=graph,
        declared_roles=("financingRecipient",),
        role_bindings={"financingRecipient": ["country/GHA"]},
        coverage=_coverage_naming_another_stat_var(),
    )

    assert probe == MemberProbe(candidates=(), admission=CoverageAdmission())
    assert graph.calls["variable_facets_batch"] == 0


def test_probe_facets_coverage_candidates_carry_both_year_bounds():
    coverage = build_coverage_index(
        [
            ("MalariaGrantDisbursements", "fRecorded", "", "country/KEN", [2020, 2021, 2022]),
            ("MalariaGrantDisbursements", "fEstimated", "", "country/KEN", [2025, 2026]),
        ],
        role_names={
            "MalariaGrantDisbursements": RoleNames(donor=None, recipient="financingRecipient")
        },
    )

    candidates = probe_facets(
        availability=NO_SCOPE_READ,
        stat_var="MalariaGrantDisbursements",
        bound_entities=["country/KEN"],
        settle=True,
        graph=FakeGraphReader(),
        declared_roles=("financingRecipient",),
        role_bindings={"financingRecipient": ["country/KEN"]},
        coverage=coverage,
    ).candidates

    bounds = {c.facet_id: (c.earliest_date, c.latest_date) for c in candidates}
    assert bounds == {"fRecorded": ("2020", "2022"), "fEstimated": ("2025", "2026")}
    [kept] = narrow_to_window(candidates, window=_range(2021, 2022))
    assert kept.facet_id == "fRecorded"


def test_probe_facets_role_bearing_without_role_bindings_raises_usage_error():
    with pytest.raises(MaterialisationUsageError, match="role_bindings"):
        probe_facets(
            availability=NO_SCOPE_READ,
            stat_var="MalariaGrantDisbursements",
            bound_entities=["country/KEN"],
            settle=True,
            graph=FakeGraphReader(),
            declared_roles=("financingRecipient",),
        )


def test_bound_matching_candidate_found():
    graph = FakeGraphReader()

    selection = select_facet(
        "unit",
        FacetBinding(state="bound", ref="USD"),
        candidates=[_FACET_KEN, _FACET_TGO],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="bound", ref="USD")}, graph=graph, stat_var=_STAT_VAR
        ),
    )

    assert selection.basis == "bound"
    assert selection.ref == "USD"
    assert selection.dispatch_facet_id == "facet1"
    assert selection.default_policy is None
    assert selection.default_policy_version is None
    assert selection.selection_reason is None


def test_bound_null_ref_selects_the_facet_that_declares_no_value():
    recorded = replace(_FACET_KEN, facet_id="recorded", measurement_method=None)
    estimated = replace(_FACET_KEN, facet_id="estimated", measurement_method="Estimated")
    candidates = [estimated, recorded]

    absent = select_facet(
        "measurementMethod",
        FacetBinding(state="bound", ref=None),
        candidates=candidates,
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="bound", ref=None)},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )
    named = select_facet(
        "measurementMethod",
        FacetBinding(state="bound", ref="Estimated"),
        candidates=candidates,
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="bound", ref="Estimated")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert (absent.basis, absent.ref, absent.dispatch_facet_id) == ("bound", None, "recorded")
    assert (named.ref, named.dispatch_facet_id) == ("Estimated", "estimated")


def test_a_bound_null_ref_with_no_match_names_no_declared_value():
    """It asks for facets with no declared value, never for a value named `None`."""
    estimated = replace(_FACET_KEN, facet_id="estimated", measurement_method="Estimated")

    with pytest.raises(FacetNotAvailableError) as excinfo:
        select_facet(
            "measurementMethod",
            FacetBinding(state="bound", ref=None),
            candidates=[estimated],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"measurementMethod": FacetBinding(state="bound", ref=None)},
                graph=FakeGraphReader(),
                stat_var=_STAT_VAR,
            ),
        )

    assert "bound to no declared value" in str(excinfo.value)
    assert "None" not in str(excinfo.value)


def test_bound_no_matching_candidate_raises_facet_not_available():
    graph = FakeGraphReader(labels={"USD": "US Dollar"})

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            FacetBinding(state="bound", ref="GBP"),
            candidates=[_FACET_KEN, _FACET_TGO],
            graph=graph,
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": FacetBinding(state="bound", ref="GBP")}, graph=graph, stat_var=_STAT_VAR
            ),
        )

    assert isinstance(excinfo.value, FacetNotAvailableError)
    assert excinfo.value.code == "facet_not_available"
    assert excinfo.value.alternatives is not None
    assert Alternative(ref="USD", label="US Dollar") in excinfo.value.alternatives
    # EUR has no fake label, so it falls back to the bare ref.
    assert Alternative(ref="EUR", label="EUR") in excinfo.value.alternatives
    assert excinfo.value.alternatives_truncated is False


def _unit_facet(facet_id: str | None, unit: str) -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit=unit,
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )


def test_alternatives_caps_node_label_lookups_at_first_seen_distinct_values():
    candidates = [
        _unit_facet(f"facet{i}", f"UNIT{i}") for i in range(MAX_ALTERNATIVES_PER_ISSUE + 5)
    ]
    graph = FakeGraphReader()

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            FacetBinding(state="bound", ref="NOMATCH"),
            candidates=candidates,
            graph=graph,
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": FacetBinding(state="bound", ref="NOMATCH")},
                graph=graph,
                stat_var=_STAT_VAR,
            ),
        )

    assert isinstance(excinfo.value, FacetNotAvailableError)
    assert excinfo.value.alternatives is not None
    assert graph.calls["node_label"] == MAX_ALTERNATIVES_PER_ISSUE
    assert [alt.ref for alt in excinfo.value.alternatives] == [
        f"UNIT{i}" for i in range(MAX_ALTERNATIVES_PER_ISSUE)
    ]
    assert excinfo.value.alternatives_truncated is True


def test_alternatives_excludes_a_facet_id_none_candidate_which_does_not_count_toward_the_cap():
    # If `facet_id=None` entered alternatives, it would displace the last dispatchable value.
    dispatchable = [_unit_facet(f"facet{i}", f"UNIT{i}") for i in range(MAX_ALTERNATIVES_PER_ISSUE)]
    candidates = [_unit_facet(None, "UNDISPATCHABLE"), *dispatchable]
    graph = FakeGraphReader()

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            FacetBinding(state="bound", ref="NOMATCH"),
            candidates=candidates,
            graph=graph,
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": FacetBinding(state="bound", ref="NOMATCH")},
                graph=graph,
                stat_var=_STAT_VAR,
            ),
        )

    assert isinstance(excinfo.value, FacetNotAvailableError)
    assert excinfo.value.alternatives is not None
    alt_refs = [alt.ref for alt in excinfo.value.alternatives]
    assert "UNDISPATCHABLE" not in alt_refs
    assert alt_refs == [f"UNIT{i}" for i in range(MAX_ALTERNATIVES_PER_ISSUE)]
    assert graph.calls["node_label"] == MAX_ALTERNATIVES_PER_ISSUE
    # Exactly `MAX_ALTERNATIVES_PER_ISSUE` values, so the list is untruncated.
    assert excinfo.value.alternatives_truncated is False


def test_unbound_no_policy_no_candidates_raises_default_facet_undefined():
    graph = FakeGraphReader()

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            FacetBinding(state="unbound"),
            candidates=[],
            graph=graph,
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": FacetBinding(state="unbound")}, graph=graph, stat_var=_STAT_VAR
            ),
        )

    assert isinstance(excinfo.value, DefaultFacetUndefinedError)
    assert excinfo.value.code == "default_facet_undefined"


def test_unbound_no_policy_sole_candidate_binds_via_deployment_default():
    graph = FakeGraphReader()

    selection = select_facet(
        "unit",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="unbound")}, graph=graph, stat_var=_STAT_VAR
        ),
    )

    assert selection.basis == "deployment_fallback"
    assert selection.ref == "USD"
    assert selection.dispatch_facet_id == "facet1"
    assert selection.default_policy == DEPLOYMENT_FACET_POLICY
    assert selection.default_policy_version == DEPLOYMENT_FACET_POLICY_VERSION
    assert selection.selection_reason == "sole_candidate"


def test_unbound_no_policy_multiple_agreeing_candidates_binds_most_observations():
    agreeing = replace(_FACET_TGO, facet_id="facet3", provenance_id="OECD_DAC2A", obs_count=5)
    graph = FakeGraphReader()

    selection = select_facet(
        "provenance",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN, agreeing],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"provenance": FacetBinding(state="unbound")}, graph=graph, stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "OECD_DAC2A"
    assert selection.basis == "deployment_fallback"
    assert selection.selection_reason == "most_observations"


def test_unbound_no_policy_disagreement_binds_top_ranked_candidates_value():
    # KEN outranks TGO on obs_count, so the default picks KEN's provenance though TGO disagrees.
    selection = select_facet(
        "provenance",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN, _FACET_TGO],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"provenance": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert selection.ref == "OECD_DAC2A"
    assert selection.basis == "deployment_fallback"
    assert selection.selection_reason == "most_observations_over_disagreement"
    assert selection.dispatch_facet_id == "facet1"
    # No window and no breadth leave `years` and `places` unread.
    assert selection.choice_entry() == {
        "axis": "provenance",
        "candidates": [
            {"ref": "OECD_DAC2A", "places": None, "years": None, "observations": 402},
            {"ref": "IMF_WEO", "places": None, "years": None, "observations": 10},
        ],
    }


def test_unbound_no_policy_axis_absent_on_top_ranked_facet_binds_null_not_a_refusal():
    top_ranked_absent = replace(_FACET_KEN, measurement_method=None)
    selection = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[top_ranked_absent, _FACET_TGO],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert selection.ref is None
    assert selection.basis == "deployment_fallback"
    assert selection.selection_reason == "absent_on_selected_facet"
    assert selection.dispatch_facet_id == "facet1"


def test_unbound_no_policy_provenance_absent_on_top_ranked_facet_raises_default_undefined():
    # Citation assembly needs a provenance ref.
    top_ranked_absent = replace(_FACET_KEN, provenance_id=None)

    with pytest.raises(DefaultFacetUndefinedError):
        select_facet(
            "provenance",
            FacetBinding(state="unbound"),
            candidates=[top_ranked_absent, _FACET_TGO],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"provenance": FacetBinding(state="unbound")},
                graph=FakeGraphReader(),
                stat_var=_STAT_VAR,
            ),
        )


def test_unbound_no_policy_narrows_by_a_sibling_bound_axis():
    # Binding `provenance` to TGO's value narrows `unit`'s pool to TGO's candidate.
    all_bindings = {"provenance": FacetBinding(state="bound", ref="IMF_WEO")}

    selection = select_facet(
        "unit",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN, _FACET_TGO],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        all_bindings=all_bindings,
        window=None,
        policies=declared_default_policies(
            all_bindings, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "EUR"
    assert selection.selection_reason == "sole_candidate"


def test_unbound_no_policy_narrowing_to_nothing_raises_default_facet_undefined():
    all_bindings = {"provenance": FacetBinding(state="bound", ref="NO_SUCH_PROVENANCE")}

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            FacetBinding(state="unbound"),
            candidates=[_FACET_KEN, _FACET_TGO],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            all_bindings=all_bindings,
            window=None,
            policies=declared_default_policies(
                all_bindings, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )

    assert isinstance(excinfo.value, DefaultFacetUndefinedError)


def test_rank_candidates_orders_by_obs_count_then_recency_then_lexicographic_then_facet_id():
    most_observed = Facet(
        facet_id="fZ",
        provenance_id="Z",
        measurement_method=None,
        unit=None,
        obs_count=100,
        earliest_date="2000",
        latest_date="2010",
    )
    recent_tiebreak_winner = Facet(
        facet_id="fB",
        provenance_id="B",
        measurement_method=None,
        unit=None,
        obs_count=10,
        earliest_date="2000",
        latest_date="2023",
    )
    recent_tiebreak_loser = Facet(
        facet_id="fA",
        provenance_id="A",
        measurement_method=None,
        unit=None,
        obs_count=10,
        earliest_date="2000",
        latest_date="2020",
    )
    facet_id_tiebreak_winner = Facet(
        facet_id="fA",
        provenance_id="same",
        measurement_method="same",
        unit="same",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    facet_id_tiebreak_loser = Facet(
        facet_id="fB",
        provenance_id="same",
        measurement_method="same",
        unit="same",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )

    ranked = rank_candidates(
        [
            recent_tiebreak_loser,
            most_observed,
            facet_id_tiebreak_loser,
            recent_tiebreak_winner,
            facet_id_tiebreak_winner,
        ],
        window=None,
    )

    assert ranked[0] is most_observed
    assert ranked[1] is recent_tiebreak_winner
    assert ranked[2] is recent_tiebreak_loser
    assert ranked[3] is facet_id_tiebreak_winner
    assert ranked[4] is facet_id_tiebreak_loser


# The IDS layout: recorded values with no method and projections in an `Estimated` facet.
_RECORDED = Facet(
    facet_id="facetRecorded",
    provenance_id="WorldBankIDS",
    measurement_method=None,
    unit="USDollar",
    obs_count=55,
    earliest_date="1970",
    latest_date="2024",
)
_ESTIMATED = Facet(
    facet_id="facetEstimated",
    provenance_id="WorldBankIDS",
    measurement_method="Estimated",
    unit="USDollar",
    obs_count=8,
    earliest_date="2025",
    latest_date="2032",
)


def _range(start_year: int | None, end_year: int | None) -> RequestedWindow:
    return RequestedWindow(kind="range", start_year=start_year, end_year=end_year)


@pytest.mark.parametrize(
    ("window", "expected_method", "expected_facet_id"),
    [
        (None, None, "facetRecorded"),
        (RequestedWindow(kind="all"), None, "facetRecorded"),
        (RequestedWindow(kind="latest"), None, "facetRecorded"),
        (_range(2027, 2027), "Estimated", "facetEstimated"),
        (_range(2027, None), "Estimated", "facetEstimated"),
        (_range(2020, 2027), None, "facetRecorded"),
    ],
)
def test_window_selects_the_recorded_or_estimated_facet_by_overlap(
    window, expected_method, expected_facet_id
):
    selection = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[_RECORDED, _ESTIMATED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=window,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert selection.ref == expected_method
    assert selection.dispatch_facet_id == expected_facet_id
    assert selection.default_policy == DEPLOYMENT_FACET_POLICY
    assert selection.default_policy_version == DEPLOYMENT_FACET_POLICY_VERSION


_IDS = "provenance/WorldBankInternationalDebtStatistics"
_REPORTED = replace(
    _RECORDED, provenance_id=_IDS, obs_count=6, earliest_date="2020", latest_date="2025"
)
_PROJECTED = replace(
    _ESTIMATED, provenance_id=_IDS, obs_count=6, earliest_date="2026", latest_date="2031"
)


@pytest.mark.parametrize("years", [(2025, 2027), (2024, 2029), (2023, 2031)])
@pytest.mark.parametrize("include", [frozenset(), frozenset({"projected"})])
def test_a_projection_the_window_does_not_opt_in_to_is_not_elected(years, include):
    """Such a read would hold back every projected row."""
    window = replace(_range(*years), include=include)
    selection = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[_REPORTED, _PROJECTED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=window,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert overlaps_window(_PROJECTED, window=window) is bool(include)
    if not include:
        assert selection.dispatch_facet_id == _REPORTED.facet_id


def test_window_selection_reasons_describe_the_narrowed_pool():
    unwindowed = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[_RECORDED, _ESTIMATED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )
    windowed = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[_RECORDED, _ESTIMATED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=_range(2027, 2027),
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert unwindowed.selection_reason == "absent_on_selected_facet"
    assert windowed.selection_reason == "sole_candidate"


def test_window_that_no_candidate_reaches_keeps_the_whole_pool():
    selection = select_facet(
        "measurementMethod",
        FacetBinding(state="unbound"),
        candidates=[_ESTIMATED, _RECORDED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=_range(1950, 1950),
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="unbound")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert selection.dispatch_facet_id == "facetRecorded"
    assert narrow_to_window([_ESTIMATED, _RECORDED], window=_range(1950, 1950)) == [
        _ESTIMATED,
        _RECORDED,
    ]


def test_window_bound_axis_ignores_the_window():
    selection = select_facet(
        "measurementMethod",
        FacetBinding(state="bound", ref="Estimated"),
        candidates=[_RECORDED, _ESTIMATED],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=_range(2000, 2010),
        policies=declared_default_policies(
            {"measurementMethod": FacetBinding(state="bound", ref="Estimated")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )

    assert selection.basis == "bound"
    assert selection.dispatch_facet_id == "facetEstimated"


def test_rank_candidates_puts_overlapping_candidates_first_then_the_usual_order():
    later_small = replace(_ESTIMATED, facet_id="fLaterSmall", obs_count=2)
    ranked = rank_candidates([_RECORDED, later_small, _ESTIMATED], window=_range(2026, None))

    assert ranked == (_ESTIMATED, later_small, _RECORDED)
    assert rank_candidates([_ESTIMATED, _RECORDED], window=None) == (_RECORDED, _ESTIMATED)


_OTHER_SOURCE = replace(_RECORDED, facet_id="fOther", provenance_id="OtherSource", obs_count=80)
"""Covers the same 9 years of a 2016 to 2030 window as `_RECORDED` with more observations, so it
outranks `_RECORDED` alone.
"""

_RECORDED_LATER = replace(
    _RECORDED, facet_id="fRecordedLater", obs_count=2, earliest_date="2025", latest_date="2026"
)
"""An election of either serves both, so their series runs to 2026."""

_ESTIMATED_TO_2025 = replace(_ESTIMATED, obs_count=6, earliest_date="2020", latest_date="2025")
"""Past `_RECORDED` alone but short of `_RECORDED_LATER`."""

_ESTIMATED_TO_2024 = replace(_ESTIMATED, obs_count=5, earliest_date="2020", latest_date="2024")


@pytest.mark.parametrize(
    ("candidates", "window", "expected"),
    [
        pytest.param(
            [_ESTIMATED, _RECORDED], _range(2022, 2030), (_RECORDED, _ESTIMATED), id="joined"
        ),
        # Joined, they span 2016 to 2030 and outrank the other source's 2016 to 2024.
        pytest.param(
            [_OTHER_SOURCE, _ESTIMATED, _RECORDED],
            _range(2016, 2030),
            (_RECORDED, _ESTIMATED, _OTHER_SOURCE),
            id="joined-span-outranks-another-source",
        ),
        # Monthly estimates sit at another cadence, and ones starting after 2030 have no point in
        # it.
        pytest.param(
            [_OTHER_SOURCE, replace(_ESTIMATED, observation_period="P1M"), _RECORDED],
            _range(2016, 2030),
            (_OTHER_SOURCE, _RECORDED, replace(_ESTIMATED, observation_period="P1M")),
            id="estimates-at-another-cadence-rank-alone",
        ),
        pytest.param(
            [_OTHER_SOURCE, replace(_ESTIMATED, earliest_date="2031"), _RECORDED],
            _range(2016, 2030),
            (_OTHER_SOURCE, _RECORDED, replace(_ESTIMATED, earliest_date="2031")),
            id="estimates-past-the-window-rank-alone",
        ),
        pytest.param(
            [_ESTIMATED, _RECORDED], None, (_RECORDED, _ESTIMATED), id="control-no-window"
        ),
        pytest.param(
            [_ESTIMATED, _RECORDED],
            _range(2026, 2030),
            (_ESTIMATED, _RECORDED),
            id="control-recorded-series-misses-the-window",
        ),
        pytest.param(
            [_OTHER_SOURCE, _RECORDED],
            _range(2016, 2030),
            (_OTHER_SOURCE, _RECORDED),
            id="control-no-estimates",
        ),
        # Estimates ending 2025 continue `_RECORDED`, which ends in 2024, though `_RECORDED_LATER`
        # reaches 2026.
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _RECORDED_LATER, _ESTIMATED_TO_2025],
            _range(2016, 2030),
            (_RECORDED, _ESTIMATED_TO_2025, _OTHER_SOURCE, _RECORDED_LATER),
            id="estimates-past-one-series-of-the-selection-join",
        ),
        # Estimates ending 2024 reach past no series, so they rank alone and the other source leads.
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _RECORDED_LATER, _ESTIMATED_TO_2024],
            _range(2016, 2030),
            (_OTHER_SOURCE, _RECORDED, _ESTIMATED_TO_2024, _RECORDED_LATER),
            id="estimates-short-of-every-series-of-the-selection-rank-alone",
        ),
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _ESTIMATED_TO_2025],
            _range(2016, 2030),
            (_RECORDED, _ESTIMATED_TO_2025, _OTHER_SOURCE),
            id="control-estimates-past-the-selections-last-year-join",
        ),
        pytest.param(
            [replace(_ESTIMATED, unit="Euro", obs_count=80), _RECORDED],
            _range(2022, 2030),
            (replace(_ESTIMATED, unit="Euro", obs_count=80), _RECORDED),
            id="control-estimates-in-another-unit-rank-alone",
        ),
        # On a full tie, an estimated method ranks after no method.
        pytest.param(
            [replace(_RECORDED, facet_id="fE", measurement_method="Estimated"), _RECORDED],
            None,
            (_RECORDED, replace(_RECORDED, facet_id="fE", measurement_method="Estimated")),
            id="tie-estimated-method-after-no-method",
        ),
        # Across sources too, though the estimates' source name sorts first.
        pytest.param(
            [
                replace(
                    _RECORDED,
                    facet_id="fE",
                    provenance_id="AlphaSource",
                    measurement_method="Estimated",
                ),
                _RECORDED,
            ],
            None,
            (
                _RECORDED,
                replace(
                    _RECORDED,
                    facet_id="fE",
                    provenance_id="AlphaSource",
                    measurement_method="Estimated",
                ),
            ),
            id="tie-estimated-method-after-another-sources-reported-series",
        ),
    ],
)
def test_a_series_and_the_estimates_continuing_it_rank_as_one_candidate(
    candidates, window, expected
):
    assert rank_candidates(candidates, window=window) == expected


@pytest.mark.parametrize(
    ("candidates", "served"),
    [
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _RECORDED_LATER, _ESTIMATED_TO_2025],
            (_RECORDED, _RECORDED_LATER, _ESTIMATED_TO_2025),
            id="estimates-past-one-series-of-the-selection",
        ),
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _RECORDED_LATER, _ESTIMATED_TO_2024],
            (_OTHER_SOURCE,),
            id="estimates-short-of-every-series-of-the-selection",
        ),
        pytest.param(
            [_OTHER_SOURCE, _RECORDED, _ESTIMATED_TO_2025],
            (_RECORDED, _ESTIMATED_TO_2025),
            id="control-estimates-past-the-selections-last-year",
        ),
    ],
)
def test_a_dispatch_serves_the_series_and_estimates_the_ranking_credited(candidates, served):
    """The election is never won on estimates the version then leaves out."""
    assert served_alone(candidates, stat_var=_STAT_VAR, window=_range(2016, 2030)) == served


def test_estimates_continuing_two_selections_leave_the_election_to_their_own_series():
    """Each selection is credited with the estimates its dispatch would serve."""
    longer = replace(
        _RECORDED, facet_id="fLonger", obs_count=4, earliest_date="2020", latest_date="2023"
    )
    shorter = replace(
        _RECORDED,
        facet_id="fShorter",
        measurement_method="Standard",
        obs_count=3,
        earliest_date="2020",
        latest_date="2022",
    )
    estimates = replace(_ESTIMATED, obs_count=7, earliest_date="2024", latest_date="2030")
    window = _range(2020, 2030)

    for order in itertools.permutations([longer, shorter, estimates]):
        assert served_alone(order, stat_var=_STAT_VAR, window=window) == (
            longer,
            estimates,
        ), [f.facet_id for f in order]
        assert rank_candidates(order, window=window)[0] == longer


def test_unknown_earliest_date_overlaps_when_latest_date_reaches_the_window_start():
    reaches = replace(_ESTIMATED, facet_id="fReaches", earliest_date=None, latest_date="2030")
    stops_short = replace(_RECORDED, facet_id="fShort", earliest_date=None, latest_date="2024")

    assert narrow_to_window([stops_short, reaches], window=_range(2027, 2027)) == [reaches]
    assert narrow_to_window([stops_short, reaches], window=_range(2020, 2020)) == [
        stops_short,
        reaches,
    ]


def test_a_dated_candidate_overlaps_a_window_only_where_it_holds_a_point():
    """Recorded to 2015 and projected from 2027, the facet spans 2016 to 2026 with no point there."""
    years = [*range(2010, 2016), *range(2027, 2031)]
    gapped = replace(
        _RECORDED,
        facet_id="fGap",
        obs_count=len(years),
        earliest_date="2010",
        latest_date="2030",
        dates=tuple(str(y) for y in years),
        dates_complete=True,
    )
    inside = replace(
        _RECORDED,
        facet_id="fInside",
        obs_count=2,
        earliest_date="2021",
        latest_date="2022",
        dates=("2021", "2022"),
        dates_complete=True,
    )
    window = _range(2018, 2026)

    assert narrow_to_window([gapped, inside], window=window) == [inside]
    assert rank_candidates([gapped, inside], window=window)[0] == inside
    assert narrow_to_window([gapped, inside], window=_range(2028, None)) == [gapped]
    unsure = replace(gapped, dates_complete=False)
    assert narrow_to_window([unsure, inside], window=window) == [unsure, inside]


def test_a_coverage_candidate_carries_its_years_with_data_as_dates():
    index = build_coverage_index(
        [("V", "f1", "country/D", "country/R", [*range(2010, 2016), *range(2027, 2031)])],
        role_names={"V": RoleNames(donor="creditor", recipient="debtor")},
    )
    (variable,) = index.filter_candidates(variables=["V"], bound={})
    (candidate,) = facet_candidates(variable.facets, metadata={})
    facet = facet_from_coverage_candidate(candidate)

    assert facet.dates == tuple(str(y) for y in (*range(2010, 2016), *range(2027, 2031)))
    assert not overlaps_window(facet, window=_range(2018, 2026))


def test_undated_candidate_is_never_excluded_by_the_window():
    undated = replace(_RECORDED, facet_id="fUndated", earliest_date=None, latest_date=None)

    assert narrow_to_window([undated, _ESTIMATED], window=_range(2027, 2027)) == [
        undated,
        _ESTIMATED,
    ]


def test_rank_candidates_sorts_a_missing_value_last_on_every_tiebreak_key():
    with_provenance = replace(_FACET_KEN, facet_id="fA", obs_count=1, provenance_id="P")
    without_provenance = replace(_FACET_KEN, facet_id="fB", obs_count=1, provenance_id=None)

    ranked = rank_candidates([without_provenance, with_provenance], window=None)

    assert ranked == (with_provenance, without_provenance)


def test_unbound_policy_resolved_ref_present_among_candidates():
    policy = FacetDefaultPolicy(
        resolved_ref="USD",
        policy_node="policy/unit-default",
        policy_version="v1",
        selection_reason="most-widely-reported currency",
    )
    graph = FakeGraphReader(policies={(_STAT_VAR, "unit"): policy})

    selection = select_facet(
        "unit",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN, _FACET_TGO],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="unbound")}, graph=graph, stat_var=_STAT_VAR
        ),
    )

    assert selection.basis == "declared_default"
    assert selection.ref == "USD"
    assert selection.dispatch_facet_id == "facet1"
    assert selection.default_policy == "policy/unit-default"
    assert selection.default_policy_version == "v1"
    assert selection.selection_reason == "most-widely-reported currency"


def test_unbound_policy_resolved_ref_absent_falls_back_to_the_ranking():
    policy = FacetDefaultPolicy(
        resolved_ref="GBP",
        policy_node="policy/unit-default",
        policy_version="v1",
        selection_reason="most-widely-reported currency",
    )
    graph = FakeGraphReader(policies={(_STAT_VAR, "unit"): policy})

    selection = select_facet(
        "unit",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN, _FACET_TGO],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="unbound")}, graph=graph, stat_var=_STAT_VAR
        ),
    )

    assert (selection.ref, selection.basis, selection.dispatch_facet_id) == (
        "USD",
        "deployment_fallback",
        "facet1",
    )


def _selection(axis: str, ref: str) -> FacetSelection:
    return FacetSelection(
        axis=axis,
        ref=ref,
        basis="bound",
        default_policy=None,
        default_policy_version=None,
        selection_reason=None,
        dispatch_facet_id="unused",
    )


def test_joint_dispatch_facet_ids_finds_the_sole_joint_match_not_the_witnesses():
    # A, B and C each match one axis; D matches all three, so it alone is the joint dispatch set.
    candidate_a = Facet(
        facet_id="fA",
        provenance_id="P",
        measurement_method="other",
        unit="other",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    candidate_b = Facet(
        facet_id="fB",
        provenance_id="other",
        measurement_method="M",
        unit="other",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    candidate_c = Facet(
        facet_id="fC",
        provenance_id="other",
        measurement_method="other",
        unit="U",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    candidate_d = Facet(
        facet_id="fD",
        provenance_id="P",
        measurement_method="M",
        unit="U",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    selections = {
        "provenance": _selection("provenance", "P"),
        "measurementMethod": _selection("measurementMethod", "M"),
        "unit": _selection("unit", "U"),
    }

    dispatch_ids = _dispatched([candidate_a, candidate_b, candidate_c, candidate_d], selections)

    assert dispatch_ids == ("fD",)


def test_joint_dispatch_facet_ids_empty_when_no_candidate_jointly_matches():
    candidate_a = Facet(
        facet_id="fA",
        provenance_id="P",
        measurement_method="other",
        unit="other",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    selections = {
        "provenance": _selection("provenance", "P"),
        "measurementMethod": _selection("measurementMethod", "M"),
        "unit": _selection("unit", "U"),
    }

    assert _dispatched([candidate_a], selections) == ()


def test_joint_dispatch_facet_ids_excludes_a_match_with_no_facet_id():
    candidate = Facet(
        facet_id=None,
        provenance_id="P",
        measurement_method="M",
        unit="U",
        obs_count=1,
        earliest_date=None,
        latest_date=None,
    )
    selections = {
        "provenance": _selection("provenance", "P"),
        "measurementMethod": _selection("measurementMethod", "M"),
        "unit": _selection("unit", "U"),
    }

    assert _dispatched([candidate], selections) == ()


_UNIT_REQUEST_USD_CURRENT = UnitRequest(currency="USD", prices="current")


def test_facet_binding_request_state_rejects_a_ref():
    with pytest.raises(MaterialisationUsageError):
        FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT, ref="USD")


def test_facet_binding_request_state_requires_a_request():
    with pytest.raises(MaterialisationUsageError):
        FacetBinding(state="request")


def test_select_facet_rejects_a_request_binding_for_an_axis_other_than_unit():
    # `select_facet` validates the unit-axis rule independently of `MaterialisationRequest`.
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    with pytest.raises(MaterialisationUsageError):
        select_facet(
            "provenance",
            binding,
            candidates=[_FACET_NATIVE_USD],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"provenance": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )


def test_facet_binding_bound_or_unbound_state_rejects_a_request():
    with pytest.raises(MaterialisationUsageError):
        FacetBinding(state="bound", ref="USD", request=_UNIT_REQUEST_USD_CURRENT)
    with pytest.raises(MaterialisationUsageError):
        FacetBinding(state="unbound", request=_UNIT_REQUEST_USD_CURRENT)


_FACET_NATIVE_USD = Facet(
    facet_id="facetNativeUSD",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="CurrencyUSD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2015",
)
_FACET_NATIVE_EUR = Facet(
    facet_id="facetNativeEUR",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="CurrencyEUR",
    obs_count=1000,
    earliest_date="2020",
    latest_date="2020",
)


def test_request_prefers_native_currency_candidate_over_a_higher_ranked_alternative():
    # The currency preference wins over obs_count (1 against 1000).
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    selection = select_facet(
        "unit",
        binding,
        candidates=[_FACET_NATIVE_EUR, _FACET_NATIVE_USD],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "CurrencyUSD"
    assert selection.dispatch_facet_id == "facetNativeUSD"
    assert selection.selection_reason == "native_currency_preferred"
    assert selection.request is _UNIT_REQUEST_USD_CURRENT


def test_request_selects_a_currency_unit_of_measure_facet_in_the_requested_currency():
    """`USDollar` is denominated in USD, so it is a native match over a higher-ranked `CurrencyEUR`."""
    facet_us_dollar = replace(_FACET_NATIVE_USD, facet_id="facetUSDollar", unit="USDollar")
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    selection = select_facet(
        "unit",
        binding,
        candidates=[_FACET_NATIVE_EUR, facet_us_dollar],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "USDollar"
    assert selection.dispatch_facet_id == "facetUSDollar"
    assert selection.selection_reason == "native_currency_preferred"


def test_request_prefers_the_currency_unit_over_its_currency_unit_of_measure_twin():
    facet_us_dollar = replace(
        _FACET_NATIVE_USD, facet_id="facetUSDollar", unit="USDollar", obs_count=5000
    )
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    selection = select_facet(
        "unit",
        binding,
        candidates=[facet_us_dollar, _FACET_NATIVE_USD],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "CurrencyUSD"
    assert selection.dispatch_facet_id == "facetNativeUSD"


def test_request_falls_to_ordinary_default_when_no_native_currency_candidate():
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    selection = select_facet(
        "unit",
        binding,
        candidates=[_FACET_NATIVE_EUR],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "CurrencyEUR"
    assert selection.selection_reason == "sole_candidate"
    assert selection.request is _UNIT_REQUEST_USD_CURRENT


def test_request_role_key_currency_skips_the_preference_and_uses_ordinary_default():
    # Role-key currencies use ordinary ranking, regardless of `prices`.
    request = UnitRequest(currency="observationAbout", prices="current")
    binding = FacetBinding(state="request", request=request)

    selection = select_facet(
        "unit",
        binding,
        candidates=[_FACET_NATIVE_USD],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "CurrencyUSD"
    assert selection.selection_reason == "sole_candidate"


def test_request_constant_prices_skips_the_preference_and_uses_ordinary_default():
    # Constant prices use ordinary ranking, even for an ISO currency.
    request = UnitRequest(currency="USD", prices="constant", base_year=2015)
    binding = FacetBinding(state="request", request=request)

    selection = select_facet(
        "unit",
        binding,
        candidates=[_FACET_NATIVE_USD],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert selection.ref == "CurrencyUSD"
    assert selection.selection_reason == "sole_candidate"


def test_request_empty_narrowed_pool_raises_facet_not_available_at_unit_not_default_undefined():
    # Bound to another provenance than the only candidate's, so the narrowed pool is empty.
    all_bindings = {"provenance": FacetBinding(state="bound", ref="OTHER_PROV")}
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    with pytest.raises(MaterialisationError) as excinfo:
        select_facet(
            "unit",
            binding,
            candidates=[_FACET_NATIVE_USD],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            all_bindings=all_bindings,
            window=None,
            policies=declared_default_policies(
                all_bindings, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )

    assert isinstance(excinfo.value, FacetNotAvailableError)
    assert excinfo.value.code == "facet_not_available"
    assert excinfo.value.facet_pointer == "/facets/unit"
    assert excinfo.value.alternatives is not None


def test_request_resolved_to_a_null_native_unit_raises_non_currency_unit_error():
    facet_no_unit = replace(_FACET_NATIVE_USD, unit=None)
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    with pytest.raises(NonCurrencyUnitError) as excinfo:
        select_facet(
            "unit",
            binding,
            candidates=[facet_no_unit],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )

    assert excinfo.value.code == "facet_binding_unsupported"
    assert excinfo.value.facet_pointer == "/facets/unit"


def test_request_resolved_to_a_non_currency_ref_raises_non_currency_unit_error():
    # `Percent` is no currency unit.
    request = UnitRequest(currency="EUR", prices="current")
    binding = FacetBinding(state="request", request=request)

    with pytest.raises(NonCurrencyUnitError) as excinfo:
        select_facet(
            "unit",
            binding,
            candidates=[dataclasses.replace(_FACET_KEN, unit="Percent")],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            window=None,
            policies=declared_default_policies(
                {"unit": binding}, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )

    assert excinfo.value.unit == "Percent"


def test_request_declared_policy_over_the_narrowed_pool_wins_over_ranking():
    policy = FacetDefaultPolicy(
        resolved_ref="CurrencyGBP",
        policy_node="policy/unit-default",
        policy_version="v1",
        selection_reason="most-widely-reported currency",
    )
    graph = FakeGraphReader(policies={(_STAT_VAR, "unit"): policy})
    facet_gbp = replace(_FACET_NATIVE_USD, facet_id="facetGBP", unit="CurrencyGBP", obs_count=1)
    # No `CurrencyUSD` candidate, so the declared policy wins ahead of ranking.
    binding = FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)

    selection = select_facet(
        "unit",
        binding,
        candidates=[facet_gbp],
        graph=graph,
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies({"unit": binding}, graph=graph, stat_var=_STAT_VAR),
    )

    assert selection.basis == "declared_default"
    assert selection.ref == "CurrencyGBP"
    assert selection.default_policy == "policy/unit-default"
    assert selection.selection_reason == "most-widely-reported currency"
    assert selection.request is _UNIT_REQUEST_USD_CURRENT


def test_request_binding_narrows_sibling_axes_to_the_currency_preferred_pool():
    # facet_p2 leads on obs_count; a USD request narrows every axis to facet_p1.
    facet_p1 = Facet(
        facet_id="f1",
        provenance_id="P1",
        measurement_method="M1",
        unit="CurrencyUSD",
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )
    facet_p2 = Facet(
        facet_id="f2",
        provenance_id="P2",
        measurement_method="M2",
        unit="CurrencyEUR",
        obs_count=1000,
        earliest_date="2015",
        latest_date="2015",
    )
    request_bound = {"unit": FacetBinding(state="request", request=_UNIT_REQUEST_USD_CURRENT)}
    unbound = {"unit": FacetBinding(state="unbound")}
    expected_ref = {"provenance": "P1", "measurementMethod": "M1"}
    expected_ref_unnarrowed = {"provenance": "P2", "measurementMethod": "M2"}

    for axis in ("provenance", "measurementMethod"):
        with_request = select_facet(
            axis,
            FacetBinding(state="unbound"),
            candidates=[facet_p1, facet_p2],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            all_bindings=request_bound,
            window=None,
            policies=declared_default_policies(
                request_bound, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )
        with_unbound_unit = select_facet(
            axis,
            FacetBinding(state="unbound"),
            candidates=[facet_p1, facet_p2],
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
            all_bindings=unbound,
            window=None,
            policies=declared_default_policies(
                unbound, graph=FakeGraphReader(), stat_var=_STAT_VAR
            ),
        )
        assert with_unbound_unit.ref == expected_ref_unnarrowed[axis]
        assert with_unbound_unit.selection_reason == "most_observations_over_disagreement"
        assert with_request.ref == expected_ref[axis]
        assert with_request.dispatch_facet_id == "f1"
        assert with_request.selection_reason == "sole_candidate"


def test_bound_and_unbound_unit_selections_carry_no_request():
    bound_selection = select_facet(
        "unit",
        FacetBinding(state="bound", ref="USD"),
        candidates=[_FACET_KEN],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="bound", ref="USD")},
            graph=FakeGraphReader(),
            stat_var=_STAT_VAR,
        ),
    )
    unbound_selection = select_facet(
        "unit",
        FacetBinding(state="unbound"),
        candidates=[_FACET_KEN],
        graph=FakeGraphReader(),
        stat_var=_STAT_VAR,
        window=None,
        policies=declared_default_policies(
            {"unit": FacetBinding(state="unbound")}, graph=FakeGraphReader(), stat_var=_STAT_VAR
        ),
    )

    assert bound_selection.request is None
    assert unbound_selection.request is None


def test_as_grammar_facet_ref_selection_projects_ref_and_basis():
    selection = _selection("provenance", "OECD_DAC2A")

    assert selection.as_grammar_facet() == {
        "axis": "provenance",
        "ref": "OECD_DAC2A",
        "basis": "bound",
    }


def test_as_grammar_facet_deployment_fallback_collapses_to_declared_default():
    selection = FacetSelection(
        axis="unit",
        ref="USD",
        basis="deployment_fallback",
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason="sole_candidate",
        dispatch_facet_id="unused",
    )

    assert selection.as_grammar_facet() == {
        "axis": "unit",
        "ref": "USD",
        "basis": "declared_default",
    }


def test_as_grammar_facet_uniform_iso_request_projects_the_request_object():
    request = UnitRequest(currency="USD", prices="current")
    selection = FacetSelection(
        axis="unit",
        ref="CurrencyUSD",
        basis="deployment_fallback",
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason="native_currency_preferred",
        dispatch_facet_id="unused",
        request=request,
    )

    assert selection.as_grammar_facet() == {
        "axis": "unit",
        "ref": {"currency": "USD", "prices": "current"},
        "basis": "bound",
    }


def test_as_grammar_facet_role_shaped_request_projects_the_role_object():
    request = UnitRequest(currency="origin", prices="current")
    selection = FacetSelection(
        axis="unit",
        ref="CurrencyEUR",
        basis="deployment_fallback",
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason="sole_candidate",
        dispatch_facet_id="unused",
        request=request,
    )

    assert selection.as_grammar_facet() == {
        "axis": "unit",
        "ref": {"currency": {"role": "origin"}, "prices": "current"},
        "basis": "bound",
    }


def test_as_grammar_facet_constant_request_carries_base_year():
    request = UnitRequest(currency="USD", prices="constant", base_year=2015)
    selection = FacetSelection(
        axis="unit",
        ref="CurrencyUSD",
        basis="declared_default",
        default_policy="policy/unit-default",
        default_policy_version="v1",
        selection_reason="most-widely-reported currency",
        dispatch_facet_id="unused",
        request=request,
    )

    assert selection.as_grammar_facet() == {
        "axis": "unit",
        "ref": {"currency": "USD", "prices": "constant", "base_year": 2015},
        "basis": "bound",
    }


def _merge_pair(existing: Facet, other: Facet) -> Facet:
    """The rule `merge_facets` applies across many."""

    def accounted(facet: Facet) -> bool:
        return facet.dates_complete and (bool(facet.dates) or facet.obs_count == 0)

    dates = existing.dates + other.dates
    latest = latest_date(existing.latest_date, other.latest_date)
    series_end = earliest_date(existing.earliest_series_end, other.earliest_series_end)
    return replace(
        existing,
        obs_count=existing.obs_count + other.obs_count,
        earliest_date=earliest_date(existing.earliest_date, other.earliest_date),
        latest_date=latest,
        first_series_end=None if series_end == latest else series_end,
        dates=dates,
        values=existing.values + other.values,
        dates_complete=(
            accounted(existing) and accounted(other)
            if dates
            else existing.dates_complete and other.dates_complete
        ),
        annual_evidence=existing.reads_annual and other.reads_annual,
    )


_MERGE_KINDS = (
    Facet(
        obs_count=2,
        earliest_date="2010",
        latest_date="2011",
        facet_id="f",
        unit="USD",
        dates=("2010", "2011"),
        values=(1.0, None),
    ),
    Facet(
        obs_count=3,
        earliest_date="2001",
        latest_date="2020",
        facet_id="f",
        unit="EUR",
        dates=("2001", "2020"),
        values=(2.0, 3.0),
        dates_complete=False,
    ),
    Facet(obs_count=4, earliest_date="1990", latest_date="2024", facet_id="f"),
    Facet(obs_count=5, earliest_date=None, latest_date="2030", facet_id="f", dates_complete=False),
    Facet(obs_count=0, earliest_date=None, latest_date=None, facet_id="f"),
)


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_merging_many_facets_equals_merging_them_one_pair_at_a_time(length: int):
    for facets in product(_MERGE_KINDS, repeat=length):
        assert merge_facets(facets) == reduce(_merge_pair, facets), facets


_COVERAGE_FACET = Facet(
    obs_count=3,
    earliest_date="2010",
    latest_date="2012",
    facet_id="f",
    dates=("2010", "2011", "2012"),
    dates_coarsened=True,
)


@pytest.mark.parametrize(
    ("others", "evidence"),
    [
        pytest.param(
            [
                Facet(
                    obs_count=2,
                    earliest_date="2013",
                    latest_date="2014",
                    facet_id="f",
                    dates=("2013", "2014"),
                )
            ],
            True,
            id="coverage-with-a-bare-year-graph-facet",
        ),
        pytest.param(
            [
                Facet(
                    obs_count=2,
                    earliest_date="2013-01",
                    latest_date="2013-02",
                    facet_id="f",
                    dates=("2013-01", "2013-02"),
                )
            ],
            False,
            id="coverage-with-a-month-dated-graph-facet",
        ),
        pytest.param([_COVERAGE_FACET], None, id="coverage-alone"),
    ],
)
def test_merged_annual_evidence_reads_the_non_coverage_facets_alone(others, evidence):
    assert merge_facets([_COVERAGE_FACET, *others]).annual_evidence is evidence


def _ilo_facet(facet_id: str, period: str | None, obs_count: int) -> Facet:
    """The UN graph publishes the same rate as `P1Y` and `P3M` facets, alike on every axis."""
    return Facet(
        facet_id=facet_id,
        provenance_id="undata/p/ILO",
        unit="Percent",
        observation_period=period,
        obs_count=obs_count,
        earliest_date="2019",
        latest_date="2022-10" if period == "P3M" else "2022",
    )


def _selected(
    basis: Literal["bound", "deployment_fallback"] = "deployment_fallback",
) -> dict[str, FacetSelection]:
    return {
        axis: FacetSelection(
            axis=axis,
            ref=ref,
            basis=basis,
            default_policy=None,
            default_policy_version=None,
            selection_reason=None,
            dispatch_facet_id="unused",
        )
        for axis, ref in (
            ("provenance", "undata/p/ILO"),
            ("measurementMethod", None),
            ("unit", "Percent"),
        )
    }


def _dispatched(
    candidates: list[Facet],
    selections: dict[str, FacetSelection],
    *,
    window: RequestedWindow | None = None,
    breadth: dict[str, int] | None = None,
) -> tuple[str, ...]:
    matching = joint_matches(candidates, selections)
    election = facet_election(
        selections,
        matching=matching,
        member_matches=[matching],
        cadence_of=cadences_by_member([candidates]),
        stat_vars=["dcid:UnemploymentRate"],
        window=window,
        breadth=breadth,
    )
    return joint_dispatch_facet_ids(candidates, election, member=0)


def _dispatched_at(candidates: list[Facet], cadence: Cadence | None) -> tuple[str, ...]:
    return joint_dispatch_facet_ids(
        candidates,
        FacetElection(_selected(), cadence, cadences_by_member([candidates])),
        member=0,
    )


def test_joint_dispatch_facet_ids_keeps_one_observation_period():
    # #347: both facets share provenance, method and unit, so the frame held 2019 beside 2019-01.
    quarterly = _ilo_facet("fQ", "P3M", 12)
    annual = _ilo_facet("fA", "P1Y", 3)

    assert _dispatched([quarterly, annual], _selected()) == ("fQ",)
    assert _dispatched_at([quarterly, annual], Cadence(period="P1Y")) == ("fA",)


def test_joint_dispatch_facet_ids_serves_an_unstated_annual_facet_beside_the_p1y_one():
    # A series split across a P1Y facet and an unstated one with bare-year dates is annual on both.
    annual = _ilo_facet("fA", "P1Y", 3)
    unstated = replace(_ilo_facet("fN", None, 3), earliest_date="2020", latest_date="2022")

    assert _dispatched([annual, unstated], _selected()) == ("fA", "fN")


def test_joint_dispatch_facet_ids_reads_coverage_years_as_no_cadence_evidence():
    # A coverage candidate stating no period has bare years whatever its cadence.
    annual = _ilo_facet("fA", "P1Y", 2)
    from_coverage = replace(
        _ilo_facet("fN", None, 6), earliest_date="2019", latest_date="2020", dates_coarsened=True
    )

    assert _dispatched_at([annual, from_coverage], Cadence(period="P1Y")) == ("fA",)


@pytest.mark.parametrize("latest", [None, "2022-10"])
def test_joint_dispatch_facet_ids_takes_no_incomplete_date_list_as_annual(latest):
    # A short dated graph read marks its dates incomplete, so a lone "2019" is no evidence of an
    # annual facet.
    raw = {
        "facetId": "fN",
        "obsCount": 12,
        "latestDate": latest,
        "observations": [{"date": "2019", "value": 1}],
    }
    unstated = build_facet(
        raw, {"fN": {"provenanceId": "undata/p/ILO", "unit": "Percent"}}, with_dates=True
    )
    annual = _ilo_facet("fA", "P1Y", 3)

    assert unstated.dates_complete is False
    assert _dispatched_at([annual, unstated], Cadence(period="P1Y")) == ("fA",)


def test_joint_dispatch_facet_ids_serves_a_complete_unbounded_annual_date_list_beside_p1y():
    # No stated period and no bounds, but every date listed, all years.
    annual = _ilo_facet("fA", "P1Y", 3)
    unstated = replace(
        _ilo_facet("fN", None, 3),
        earliest_date=None,
        latest_date=None,
        dates=("2000", "2001", "2002"),
        dates_complete=True,
    )

    assert _dispatched([annual, unstated], _selected()) == ("fA", "fN")


@pytest.mark.parametrize(
    ("other", "elected"),
    [
        pytest.param(_ilo_facet("fQ", "P3M", 12), "fQ", id="stated"),
        # Two unstated facets dated by month are two cadences.
        pytest.param(
            replace(_ilo_facet("fQ", None, 12), latest_date="2022-10"), "fQ", id="unstated"
        ),
    ],
)
def test_joint_dispatch_facet_ids_reads_an_unstated_facet_without_annual_dates_apart(
    other, elected
):
    # An unstated facet whose dates are not bare years is a separate cadence.
    unstated = replace(_ilo_facet("fN", None, 4), earliest_date="2019-01", latest_date="2019-04")

    assert _dispatched([other, unstated], _selected()) == (elected,)
    assert _dispatched_at([other, unstated], Cadence(facet_id="fN")) == ("fN",)


@pytest.mark.parametrize("order", [("fA", "fQ"), ("fQ", "fA")])
@pytest.mark.parametrize("basis", ["bound", "deployment_fallback"])
def test_joint_dispatch_facet_ids_lets_the_ranking_not_the_candidate_order_pick_the_period(
    order, basis
):
    # A bound axis's witness is only the first candidate, so ranking picks the period.
    by_id = {"fQ": _ilo_facet("fQ", "P3M", 12), "fA": _ilo_facet("fA", "P1Y", 50)}

    assert _dispatched([by_id[i] for i in order], _selected(basis)) == ("fA",)


@pytest.mark.parametrize(
    ("window", "breadth", "expected"),
    [
        # The window's years lead.
        pytest.param(
            RequestedWindow(kind="range", start_year=2019, end_year=2026), None, "fQ", id="window"
        ),
        # Breadth leads: three bound places beat one, despite fewer points.
        pytest.param(RequestedWindow(kind="all"), {"fA": 3, "fQ": 1}, "fA", id="breadth"),
    ],
)
def test_joint_dispatch_facet_ids_ranks_as_the_election_when_every_axis_is_bound(
    window, breadth, expected
):
    annual = replace(_ilo_facet("fA", "P1Y", 9), earliest_date="1960", latest_date="2009")
    quarterly = _ilo_facet("fQ", "P3M", 12)

    assert _dispatched([annual, quarterly], _selected("bound"), window=window, breadth=breadth) == (
        expected,
    )


def test_joint_dispatch_facet_ids_serves_one_period_when_no_witness_matches():
    monthly = _ilo_facet("fM", "P1M", 40)
    quarterly = _ilo_facet("fQ", "P3M", 12)

    assert _dispatched([quarterly, monthly], _selected()) == ("fM",)


def test_joint_dispatch_facet_ids_dispatches_nothing_without_a_decided_cadence():
    assert _dispatched_at([_ilo_facet("fA", "P1Y", 3)], None) == ()


@pytest.mark.parametrize(
    ("second", "annual"),
    [
        pytest.param(("2019", "2021"), True, id="both-blocks-annual"),
        pytest.param(("2020-01", "2020-12"), False, id="one-block-monthly"),
    ],
)
def test_a_read_merging_blocks_of_one_facet_keeps_annual_evidence_only_from_every_block(
    second, annual
):
    # The merged facet reads as annual only when each block's dates do.
    blocks = [
        {"facetId": "fN", "obsCount": 6, "earliestDate": "2018", "latestDate": "2023"},
        {"facetId": "fN", "obsCount": 3, "earliestDate": second[0], "latestDate": second[1]},
    ]

    (merged,) = parse_ordered_facets(blocks, {"fN": {}}, with_dates=False)

    assert (merged.earliest_date, merged.latest_date) == ("2018", "2023")
    assert merged.reads_annual is annual


@pytest.mark.parametrize(
    ("dates", "annual"),
    [
        pytest.param(["2015", "2017", "2020"], True, id="every-date-a-year"),
        pytest.param(["2015", "2016-06", "2020"], False, id="a-month-inside-year-bounds"),
    ],
)
def test_a_complete_date_list_reads_as_annual_only_when_every_date_is_a_year(dates, annual):
    # A complete dated read is judged on every date it lists, not its bounds.
    raw = {
        "facetId": "fN",
        "obsCount": len(dates),
        "earliestDate": "2015",
        "latestDate": "2020",
        "observations": [{"date": date, "value": 1} for date in dates],
    }

    facet = build_facet(raw, {"fN": {}}, with_dates=True)

    assert facet.dates_complete is True
    assert facet.reads_annual is annual


@pytest.mark.parametrize("facets_per_member", [1, 10])
def test_wide_group_election_bounds_cadence_lookups_by_actual_matches(facets_per_member):
    # The election runs before fetch chunking, so it must not search every member map for every
    # facet id.
    lookups = 0

    class CountingCadences(dict):
        def get(self, key, default=None):
            nonlocal lookups
            lookups += 1
            return super().get(key, default)

    member_count = 110
    members = [
        [
            _ilo_facet(f"member-{member}-facet-{facet}", "P1Y", 3)
            for facet in range(facets_per_member)
        ]
        for member in range(member_count)
    ]
    matching = [facet for member in members for facet in member]
    maps = tuple(CountingCadences(one) for one in cadences_by_member(members))
    election = facet_election(
        _selected(),
        matching=matching,
        member_matches=members,
        cadence_of=maps,
        stat_vars=["dcid:UnemploymentRate"],
        window=None,
        breadth=None,
    )

    assert election.cadence == Cadence(period="P1Y")
    assert election.members == frozenset(range(member_count))
    assert {selection.dispatch_facet_id for selection in election.selections.values()} == {
        "member-0-facet-0"
    }
    assert lookups <= 2 * len(matching)


@pytest.mark.parametrize(
    ("ref", "nominal", "currency"),
    [
        pytest.param("CurrencyKES", "KES", "KES", id="currency-prefix"),
        pytest.param("USDollar", "USD", "USD", id="currency-unit-of-measure"),
        pytest.param("INR", "INR", "INR", id="bare-iso-code"),
        pytest.param("SDG_CU_USD", "USD", "USD", id="current-prices"),
        pytest.param("undata/UNIT_MEASURE-CR_USD_K", None, "USD", id="constant-prices"),
        pytest.param("ChainedUSDollarBaseYr2017", None, "USD", id="chained"),
        pytest.param("Percent", None, None, id="no-currency"),
        pytest.param("CurrencyXYZW", None, None, id="prefix-without-a-code"),
    ],
)
def test_the_unit_registry_names_a_unit_currency(ref, nominal, currency):
    assert (nominal_currency(ref), unit_currency_code(ref)) == (nominal, currency)
