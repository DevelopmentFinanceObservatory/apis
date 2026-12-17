"""End-to-end tests for a recipient region read as one sum.

France's education aid to Africa goes through the parsed door. Bound to a sector, it is
counted in gross CRS disbursements (`dfo_data_tools.indexes.code_index.model.scope_conventions`), elects the CRS's
member, and finds no Africa total there (DAC2a publishes it), so Africa binds its members.
Read as one sum it binds the seven residual buckets DAC's Africa total counts beside them,
which the CRS publishes as recipients, and states the region choice. A ranking and a
request for "African countries" bind the members alone. France's ODA to Africa with no
sector is a recipient's total, counted on net DAC2a receipts, which publish Africa's
total, so it reads that total and settles no region axis. The graph holds Africa, its
members and its residuals, as the dev graph does; coverage holds France's CRS series to
every member and its DAC2a net series to Africa's total.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.doors.response import (
    DefinitePart,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.resolve.election import phase_election, vetted_reply
from dfo_apis.search.resolve.facets import scope_decision
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.parts import pipeline as pipeline_module
from dfo_apis.search.retrieval.units.departures import spec_departure_facts
from dfo_apis.search.service.entry import dataset_resubmit
from dfo_data_tools.indexes.code_index.model.scope_conventions import REGION_READINGS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.search.service.entry.test_aid_dataset_bind_e2e import CRS_MEMBER, DAC2A, ScriptedLLM
from tests.apis.search.service.entry.test_whole_total_bind_e2e import (
    FRA,
    VARIABLE,
    field_copies,
    parsed,
    whole_total_graph,
)
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


# The CRS member binds CRS 11330, under education (110), which "education" names.
SECTOR_VARIABLE = "education aid"
# DAC2a's net ODA receipts, the convention's basis for a recipient's total.
_DAC2A_NET = next(
    row.dcid
    for row in get_index().statvars
    if row.datasets == (DAC2A,)
    and (row.population_type, row.measured_property) == ("FinancialFlow", "amount")
    and row.measurement_denominator is None
    and row.constraint_properties.get("dac2aAidType") == "DAC2aAidType206"
    and row.constraint_properties.get("nettingBasis") == "Net"
)
_DAC_AFRICA = get_index().totals_by_group["africa"].dcid
AFRICA_MEMBERS = shared_membership_policy().members("africa").members
_AFRICA_RESIDUALS = get_index().totals_by_group["africa"].residuals
_ALL = "region:members_and_residuals"
_MEMBERS = "region:members_only"
FROM_FRANCE = {"role": "from", "text": "France"}


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    years = [2019, 2020, 2021]
    patch_coverage(
        monkeypatch,
        [
            *((CRS_MEMBER, "crs", FRA, member, years) for member in AFRICA_MEMBERS),
            (_DAC2A_NET, "dac2a", FRA, _DAC_AFRICA, years),
        ],
        role_names=dict.fromkeys(
            (CRS_MEMBER, _DAC2A_NET),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )


def africa_graph(variable: str = SECTOR_VARIABLE, member: str = CRS_MEMBER) -> FakeGraph:
    graph = whole_total_graph(variable=variable, members=(member,))
    nodes = graph._nodes
    nodes["africa"] = {"label": "Africa", "type": "Continent"}
    for member in AFRICA_MEMBERS:
        nodes.setdefault(member, {"label": member, "type": "Country"})
    for residual in _AFRICA_RESIDUALS:
        nodes[residual] = {"label": get_index().parties[residual].label, "type": "Organization"}
    graph._resolve["Africa"] = "africa"
    return graph


def _run(
    request: ResolveRequest, variable: str = SECTOR_VARIABLE, member: str = CRS_MEMBER
) -> DefinitePart:
    response = offline_resolve(
        request,
        graph=africa_graph(variable, member),
        llm=ScriptedLLM(variable),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _ask(africa: dict[str, Any], *operations: dict[str, str]) -> DefinitePart:
    return _run(
        parsed(
            {
                "variable": SECTOR_VARIABLE,
                "entities": [FROM_FRANCE, {"role": "to", "text": "Africa", **africa}],
                "operations": list(operations),
                "time": "2021",
            }
        )
    )


def _destination(spec: Spec) -> list[str]:
    return spec.definition.identity.entities["destination"]


def _region(spec: Spec) -> tuple[str, str, str | None]:
    """The region choice's active option, provenance and the residual option's code."""
    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = [c for c in scope.choices if c.axis == "region"]
    residuals = next(o for o in choice.options if o.option_id == _ALL)
    return choice.active, choice.provenance, residuals.availability.code


@pytest.mark.parametrize(
    "operations",
    [(), ({"phrase": "total aid", "verb": "aggregate", "over": "destination"},)],
    ids=["no-operation", "aggregate-over-the-recipients"],
)
def test_a_summed_region_binds_its_residuals_and_states_the_choice(operations):
    part = _ask({}, *operations)

    spec = part.spec
    assert _destination(spec) == sorted((*AFRICA_MEMBERS, *_AFRICA_RESIDUALS))
    assert _region(spec) == (_ALL, "default", None)
    assert spec.resolved.entity_groups is not None
    assert spec.resolved.entity_groups["destination"].ref == "africa"
    # The residuals hold no series and depart as no member; the group counts its members.
    codes = [d.code for d in part.departures]
    assert "group_read_as_members" in codes
    assert "entity_unavailable" not in codes
    (fact,) = spec_departure_facts(spec, operations=())
    assert (fact.group_size, fact.excluded, len(fact.included)) == (
        len(AFRICA_MEMBERS),
        (),
        len(_AFRICA_RESIDUALS),
    )


def test_settling_the_elected_shape_leaves_the_region_record_to_the_install(
    monkeypatch: pytest.MonkeyPatch,
):
    """The elected shape's settling assigns the query's places, which settle the part's
    region record, and writes nothing (`phase_election.settle_shape`): with the record
    cleared before it, every field of the state holds what it held, save the held codes
    read once per shape, and the install writes the record the answer states."""
    changed: list[set[str]] = []

    async def settle(state: ResolveState) -> Any:
        await phase_election.read_held_families(state.capped_shapes)
        vetted_reply._elect(state)
        del state.scope_selection.records["region"]
        before = field_copies(state)
        settled = phase_election.settle_shape(
            state,
            state.shape_draft,
            state.bind_result.bindings,
            vetted_reply._place_binder(state),
        )
        changed.append(
            {name for name, value in field_copies(state).items() if before[name] != value}
        )
        assert "region" not in state.scope_selection.records
        assert settled.repair is not None and settled.repair.region_record is not None
        return phase_election._install(state, settled)

    monkeypatch.setattr(
        pipeline_module,
        "_PHASES",
        tuple(
            settle if phase is phase_election._phase_settle else phase
            for phase in pipeline_module._PHASES
        ),
    )

    part = _ask({})

    (fields,) = changed
    assert fields <= {"shape_held_codes"}
    assert _region(part.spec) == (_ALL, "default", None)


@pytest.mark.parametrize(
    ("africa", "operation", "region"),
    [
        pytest.param(
            {},
            {"phrase": "top recipients", "verb": "rank"},
            (_MEMBERS, "default", "residuals_need_summed_region"),
            id="a-ranking",
        ),
        pytest.param(
            {"members": True},
            {"phrase": "which African countries received the most", "verb": "rank"},
            (_MEMBERS, "explicit", "residuals_need_summed_region"),
            id="a-ranking-of-african-countries",
        ),
        pytest.param(
            {"members": True},
            {"phrase": "total aid", "verb": "aggregate"},
            (_MEMBERS, "explicit", None),
            id="african-countries-summed",
        ),
    ],
)
def test_a_ranking_or_a_members_ask_binds_the_members_alone(africa, operation, region):
    part = _ask(africa, {**operation, "over": "destination"})

    spec = part.spec
    assert _destination(spec) == sorted(AFRICA_MEMBERS)
    assert _region(spec) == region
    entries = spec.resolved.scope_choices.entries if spec.resolved.scope_choices else []
    assert [(e.option_id, e.origin.kind) for e in entries if e.axis == "region"] == (
        [(_MEMBERS, "text")] if region[1] == "explicit" else []
    )


def test_a_carried_members_only_entry_reaches_the_region_binder():
    """A members-only choice the conversation settled earlier binds a summed region's
    members alone on a new part, and the scope states it as carried."""
    carried = Entry(
        axis="region",
        option_id=_MEMBERS,
        provenance="carried",
        origin=ChoiceOrigin(choice_id="earlier:region"),
    )
    request = parsed(
        {
            "variable": SECTOR_VARIABLE,
            "entities": [FROM_FRANCE, {"role": "to", "text": "Africa"}],
        }
    )
    assert isinstance(request.input, ParsedInput)
    request.input.carried_entries = [carried]

    spec = _run(request).spec

    assert _destination(spec) == sorted(AFRICA_MEMBERS)
    assert _region(spec) == (_MEMBERS, "carried", None)
    assert spec.resolved.scope_choices is not None
    assert [e for e in spec.resolved.scope_choices.entries if e.axis == "region"] == [carried]


def _without_left_out(spec: Spec) -> dict[str, dict[str, object]]:
    """`spec`'s entity groups by role, each less what its members leave out of its total."""
    return {
        role: group.model_dump(exclude={"left_out", "sum_differs"})
        for role, group in (spec.resolved.entity_groups or {}).items()
    }


def test_a_switch_round_trips_through_dataset_resubmit():
    """Switching the summed region to its members and back, each posted over the scope's
    base identity with its entries, returns the first answer's spec_id."""
    first = _ask({}).spec
    scope = first.resolved.scope_choices
    assert scope is not None

    def switched(option: str) -> Spec:
        switch = Entry(
            axis="region",
            option_id=option,
            provenance="explicit",
            origin=ChoiceOrigin(choice_id=f"{scope.id}:region"),
        )
        entry = ResubmitIdentityEntry(
            variable_text=SECTOR_VARIABLE,
            identity=scope.base.identity,
            entity_groups=first.resolved.entity_groups,
            scope_entries=[*(e for e in scope.entries if e.axis != "region"), switch],
        )
        return _run(ResolveRequest(input=DatasetResubmitInput(entries=[entry]))).spec

    members = switched(_MEMBERS)
    back = switched(_ALL)

    assert _destination(members) == sorted(AFRICA_MEMBERS)
    assert _region(members)[:2] == (_MEMBERS, "explicit")
    assert members.spec_id != first.spec_id
    assert back.spec_id == first.spec_id
    # The members alone leave the residuals out (`EntityGroup.left_out`), which the summed
    # answer binds, so the groups agree on all but the fields derived from that.
    assert _without_left_out(back) == _without_left_out(members)
    assert back.resolved.entity_groups == first.resolved.entity_groups
    assert _region(back)[:2] == (_ALL, "explicit")


def test_oda_to_africa_with_no_sector_reads_the_dac2a_total_on_net():
    """A recipient's total over every sector is counted on net DAC2a receipts, which
    publish Africa's total, so the part reads the total itself and settles no region
    axis."""
    part = _run(
        parsed(
            {
                "variable": VARIABLE,
                "entities": [FROM_FRANCE, {"role": "to", "text": "Africa"}],
                "time": "2021",
            }
        ),
        variable=VARIABLE,
        member=_DAC2A_NET,
    )

    spec = part.spec
    assert _destination(spec) == [_DAC_AFRICA]
    netting = {s.property: s.binding for s in spec.definition.identity.slots}["nettingBasis"]
    assert netting.model_dump() == {"state": "value", "ref": "Net"}
    scope = spec.resolved.scope_choices
    assert scope is not None
    assert "region" not in [c.axis for c in scope.choices]
    (basis,) = (c for c in scope.choices if c.axis == "measure_basis")
    assert (basis.active, basis.provenance) == ("measure_basis:net", "default")


_SSA = "SubSaharanAfrica"
_SSA_ROW = next(row for row in REGION_READINGS if row.region == _SSA)
_DAC_SSA = get_index().parties[_SSA_ROW.total]
assert _DAC_SSA.totals is not None
_OECD_SSA_MEMBERS = shared_membership_policy().members(_DAC_SSA.totals).members
_GRAPH_SSA_MEMBERS = shared_membership_policy().members(_SSA).members


def _ssa_world(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> Callable[[ResolveRequest], DefinitePart]:
    """The one definite part a request over France's CRS aid to Sub-Saharan Africa answers,
    where `text` names the graph region and each member of either reading holds data."""
    members = sorted({*_OECD_SSA_MEMBERS, *_GRAPH_SSA_MEMBERS})
    patch_coverage(
        monkeypatch,
        [(CRS_MEMBER, "crs", FRA, member, [2019, 2020, 2021]) for member in members],
        role_names={
            CRS_MEMBER: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
        facet_metadata={"crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )
    graph = africa_graph()
    graph._nodes[_SSA] = {"label": "Sub-Saharan Africa", "type": "GeoRegion"}
    for member in members:
        graph._nodes.setdefault(member, {"label": member, "type": "Country"})
    for residual in _DAC_SSA.residuals:
        graph._nodes.setdefault(
            residual, {"label": get_index().parties[residual].label, "type": "Organization"}
        )
    graph._resolve[text] = _SSA

    def run(request: ResolveRequest) -> DefinitePart:
        response = offline_resolve(
            request,
            graph=graph,
            llm=ScriptedLLM(SECTOR_VARIABLE),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
        (part,) = response.parts
        assert isinstance(part, DefinitePart), part
        return part

    return run


def _to_ssa(text: str) -> ResolveRequest:
    return parsed(
        {
            "variable": SECTOR_VARIABLE,
            "entities": [FROM_FRANCE, {"role": "to", "text": text}],
            "time": "2021",
        }
    )


def _region_switch(part: DefinitePart, option: str) -> ResolveRequest:
    """`part`'s entry with its region choice switched to `option`, posted back."""
    scope = part.spec.resolved.scope_choices
    assert scope is not None
    assert isinstance(part.entry, ResubmitIdentityEntry)
    switch = Entry(
        axis="region",
        option_id=option,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{scope.id}:region"),
    )
    entry = part.entry.model_copy(
        update={
            "identity": scope.base.identity,
            "scope_entries": [*(e for e in scope.entries if e.axis != "region"), switch],
        }
    )
    return ResolveRequest(input=DatasetResubmitInput(entries=[entry]))


def test_a_switch_between_a_regions_two_readings_names_the_group_each_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-Saharan Africa summed on the CRS reads as the OECD counts it, named by the
    registry group's label, and its departure quotes the request's words, on the first
    answer and on a verbatim replay of its entry. A switch to the graph region's members
    names the graph region, and a switch back names the registry group again, so each
    answer states its group and the members it was read as."""
    run = _ssa_world(monkeypatch, "Sub-Saharan Africa")
    asked = run(_to_ssa("Sub-Saharan Africa"))
    first = asked.spec
    assert first.resolved.entity_groups is not None
    oecd = first.resolved.entity_groups["destination"]
    assert (oecd.group_id, oecd.label) == (
        _DAC_SSA.totals,
        shared_membership_policy().get(_DAC_SSA.totals).label,
    )
    # The group is the registry's, and the departure asks for it in the request's words.
    assert [(d.code, d.asked) for d in asked.departures] == [
        ("group_read_as_members", "Sub-Saharan Africa")
    ]
    replayed = run(ResolveRequest(input=DatasetResubmitInput(entries=[asked.entry])))
    assert (replayed.asked, replayed.departures) == (asked.asked, asked.departures)

    to_members = run(_region_switch(asked, _MEMBERS))
    groups = to_members.spec.resolved.entity_groups

    assert _destination(to_members.spec) == sorted(_GRAPH_SSA_MEMBERS)
    assert groups is not None
    assert groups["destination"].ref == _SSA
    assert "group_read_as_members" in [d.code for d in to_members.departures]

    back = run(_region_switch(asked, _ALL))

    assert back.spec.spec_id == first.spec_id
    assert back.spec.resolved.entity_groups == first.resolved.entity_groups


def test_a_switch_to_the_graph_regions_members_quotes_the_requests_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "sub-saharan africa", words that are neither reading's label, read as the OECD's
    region, then switched to the graph region's members: the group's label moves from the
    registry's to the graph's, and the departure still asks in the request's words."""
    words = "sub-saharan africa"
    run = _ssa_world(monkeypatch, words)
    asked = run(_to_ssa(words))
    assert [(d.code, d.asked) for d in asked.departures] == [("group_read_as_members", words)]

    to_members = run(_region_switch(asked, _MEMBERS))

    groups = to_members.spec.resolved.entity_groups
    assert groups is not None
    assert (groups["destination"].ref, groups["destination"].label) == (_SSA, "Sub-Saharan Africa")
    assert [(d.code, d.asked) for d in to_members.departures] == [("group_read_as_members", words)]


def test_a_pinned_region_beside_its_words_quotes_the_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The region pinned by dcid under the key "region-1", then named in words, is one set
    read as the OECD counts it. Its departure asks for it in the words, as its set is
    named, whichever text gave the set its OECD reading."""
    words = "sub-saharan africa"
    run = _ssa_world(monkeypatch, words)
    request = _to_ssa(words)
    assert isinstance(request.input, ParsedInput)
    (part,) = request.input.parts
    pin = ParsedEntity(text="region-1", dcid=_SSA, role_text="to")
    entities = [part.entities[0], pin, *part.entities[1:]]
    asked = run(
        ResolveRequest(input=ParsedInput(parts=[part.model_copy(update={"entities": entities})]))
    )

    groups = asked.spec.resolved.entity_groups
    assert groups is not None
    assert groups["destination"].group_id == _DAC_SSA.totals
    assert [(d.code, d.asked) for d in asked.departures] == [("group_read_as_members", words)]


def test_the_scope_builds_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search and a switch build their scope in a worker thread, so a scope build's
    coverage reads never block the event loop."""
    on_loop: list[bool] = []

    def recording(build):
        def wrapper(**kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                on_loop.append(False)
            else:
                on_loop.append(True)
            return build(**kwargs)

        return wrapper

    for module in (scope_decision.scope_build, dataset_resubmit):
        monkeypatch.setattr(module, "build_part_scope", recording(module.build_part_scope))

    first = _ask({}).spec
    scope = first.resolved.scope_choices
    assert scope is not None
    switch = Entry(
        axis="region",
        option_id=_MEMBERS,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{scope.id}:region"),
    )
    _run(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text=SECTOR_VARIABLE,
                        identity=scope.base.identity,
                        entity_groups=first.resolved.entity_groups,
                        scope_entries=[switch],
                    )
                ]
            )
        )
    )

    assert on_loop == [False, False]
