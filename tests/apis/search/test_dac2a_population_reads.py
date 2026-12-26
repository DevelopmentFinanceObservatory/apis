"""Search reads a role a DAC2a composite binds to its bilateral population as the open role
the caller posted, within the population's members: at the resubmit door's role-scope
discovery and whole totals, in each component's preview, in the part memo key, and at the
options door. A posted identity binding the composite to an agency or the total spanning
both sides refuses, naming the dataset whose total ODA reads it. Search's SDMX reads key a
population filter (`dfo_data_tools.datacommons.sdmx.query.Among`) by its members.

The fixture is `test_dac2a_destination_populations`': France's 206 to Ethiopia, to the
European Commission and to `DACAllRecipients`, and its imputed 106 to Ethiopia. The United
States holds a 206 row to the European Commission alone.
"""

from __future__ import annotations

import time

import pytest

from dfo_apis.search.families import identity_edit
from dfo_apis.search.families.values import measure_election
from dfo_apis.search.families.values.measure_election import identity_query
from dfo_apis.search.models.doors.options_door import (
    OptionsFor,
    OptionsRequest,
)
from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.doors.response import (
    CandidatesPart,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.render.facts import pins
from dfo_apis.search.render.facts.pins import identity_pinned_properties
from dfo_apis.search.retrieval.clients.materialise_sdmx_cache import entities_key
from dfo_apis.search.runtime.answer_profile import AnswerProfile
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.datacommons.sdmx.query import Among
from dfo_data_tools.indexes.binding.read_identity import ReadIdentity
from dfo_data_tools.indexes.code_index.model.composites import (
    PopulationUnavailable,
    UnclassifiedDestinations,
    destination_population,
)
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from search.engine.entry import dataset_entries
from search.engine.options.options_response_cache import options_response_cache_key
from search.engine.options.resolve import resolve_options_target
from search.engine.options.surface import compute_options
from search.engine.region import composite_answer
from search.engine.region.observations.bulk_pair_reads import _bound_key
from search.engine.response_cache_keys import part_memo_key
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_dac2a_destination_populations import (
    AGENCY,
    BILATERAL,
    HELD,
    NAMES,
    SPURIOUS,
    YEARS,
    base_identity,
    fake_sdmx,
    graph_with_parties,
    resolve_resubmit,
    resubmit_request,
)
from tests.apis.search.test_whole_total_bind_e2e import (
    ALL_RECIPIENTS,
    DAC2A,
    DAC2A_ATTRIBUTED,
    DAC2A_MEMBER,
    ETH,
    VARIABLE,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.materialise.conftest import FakeGraphReader

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


_USA = "country/USA"
_DEVELOPING = "DACDevelopingCountries"
_COMPOSITES = [
    pytest.param(BILATERAL, id="bilateral"),
    pytest.param(DAC2A_INCLUSIVE, id="inclusive"),
]


def _rows(held: dict[tuple[str, str, str], int]) -> list:
    return [(sv, "dac2a", donor, recipient, list(YEARS)) for (sv, donor, recipient) in held]


def _patch(monkeypatch: pytest.MonkeyPatch, held: dict[tuple[str, str, str], int]):
    return patch_coverage(
        monkeypatch,
        _rows(held),
        role_names=dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), NAMES),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch):
    return _patch(monkeypatch, {**HELD, (DAC2A_MEMBER, _USA, AGENCY): 50})


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_a_resubmit_discovers_its_open_destination_within_the_population(provenance: str) -> None:
    part = resolve_resubmit(base_identity(provenance))

    scope = part.spec.resolved.scope
    assert scope is not None
    assert {member.ref for member in scope.members} == {ETH}


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_a_resubmit_offers_the_population_total_in_place_of_the_spanning_one(
    provenance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, {**HELD, (DAC2A_MEMBER, "country/FRA", _DEVELOPING): 600})

    part = resolve_resubmit(base_identity(provenance))

    totals = {w.params["total"] for w in part.warnings if w.code == "whole_total_available"}
    assert totals == {_DEVELOPING}
    assert {w.message for w in part.warnings if w.code == "whole_total_available"} == {
        'The source also publishes a total for developing countries, "developing countries (DAC)".'
    }


@pytest.mark.parametrize("destination", [AGENCY, ALL_RECIPIENTS])
@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_a_composite_posted_with_a_destination_off_its_side_refuses(
    provenance: str, destination: str
) -> None:
    identity = BaseIdentity.model_validate(
        base_identity(provenance).model_dump(exclude_none=True)
        | {"entities": {"origin": ["country/FRA"], "destination": [destination]}, "open_roles": []}
    )

    with pytest.raises(EngineInputError) as refused:
        offline_resolve(
            resubmit_request(identity),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    error = refused.value
    assert (error.code, error.status) == ("requested_option_unavailable", 422)
    assert error.pointer == "/input/entries/0/identity/entities/destination"
    assert error.cause is not None
    assert (error.cause.code, error.cause.entities) == ("multilateral_destination", [destination])
    assert [alternative.ref for alternative in error.alternatives or ()] == [DAC2A]


def test_a_population_read_and_a_named_list_of_its_members_key_apart() -> None:
    population = destination_population(get_index(), DAC2A)
    identity = BaseIdentity.model_validate(
        base_identity(DAC2A).model_dump(exclude_none=True)
        | {"entities": {"origin": ["country/FRA"], "destination": list(population.members)}}
        | {"open_roles": []}
    )

    def key(payload: ResubmitIdentityPayload) -> str:
        return part_memo_key(
            payload=payload,
            engine_flags={},
            build_commit="b",
            graph_generation="g",
            coverage_stamp="c",
            conversion_catalogue=None,
            origin_catalogue="o",
            un_system_enabled=False,
            today="2026-11-15",
            profile=AnswerProfile(),
            identity_version="spec1",
        )

    named = ResubmitIdentityPayload(identity=identity)
    within = ResubmitIdentityPayload(identity=identity, populations={"destination": population})

    assert key(within) != key(named)


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_each_component_preview_reads_its_destination_within_the_population(
    provenance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[ResubmitIdentityPayload] = []
    resolve = composite_answer.resolve_spec_resubmit

    def spy(*, inp: ResubmitIdentityPayload, **kwargs):
        posted.append(inp)
        return resolve(inp=inp, **kwargs)

    monkeypatch.setattr(composite_answer, "resolve_spec_resubmit", spy)

    offline_resolve(
        resubmit_request(base_identity(provenance), observations=True),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(),
    )

    assert posted
    assert all(set(payload.populations) == {"destination"} for payload in posted)


def _target(role: str, provenance: str | None, coverage: CoverageIndex):
    """The options target of `role` for the fixture identity under `provenance`, or under
    none, the table identity a DAC2a composite's option was set on."""
    identity = base_identity(provenance or DAC2A)
    if provenance is None:
        identity = identity.model_copy(update={"facets": None})
    request = OptionsRequest(identity=identity, **{"for": OptionsFor(role=role)})
    graph = graph_with_parties()
    graph._nodes.setdefault(_USA, {"label": "United States", "type": "Country"})
    return (
        request,
        graph,
        resolve_options_target(
            request,
            graph=graph,
            materialise_graph=FakeGraphReader(),
            coverage=FakeCoverageService(coverage).snapshot(),
        ),
    )


def _options(role: str, provenance: str, coverage) -> set[str]:
    request, graph, target = _target(role, provenance, coverage)
    computed = compute_options(
        request,
        target,
        graph=graph,
        deadline=time.monotonic() + 30.0,
        coverage=FakeCoverageService(coverage).snapshot(),
        plan=None,
    )
    return {item.value.ref.ref for item in computed.options.items if item.value.ref is not None}


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_the_destination_options_offer_no_agency_or_spanning_total(provenance: str, _coverage):
    offered = _options("destination", provenance, _coverage)

    assert ETH in offered
    assert not offered & SPURIOUS


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_the_origin_options_list_the_donors_holding_rows_at_the_population(
    provenance: str, _coverage
):
    offered = _options("origin", provenance, _coverage)

    assert offered == {"country/FRA", "DACOfficialDonors"}


@pytest.mark.parametrize("role", ["destination", "origin"])
def test_a_composite_s_options_key_apart_from_its_table_identity_s(role: str, _coverage) -> None:
    def key(provenance: str | None) -> str:
        request, _graph, target = _target(role, provenance, _coverage)
        return options_response_cache_key(
            request,
            target,
            build_commit="b",
            coverage=FakeCoverageService(_coverage).snapshot(),
            catalogue=FakeCatalogue(),
            plan=None,
            read=ReadIdentity(
                source="fake", generation="gen-a", catalogue="build-a", walk_current=False
            ),
        )

    assert key(BILATERAL) != key(None)


def test_a_population_filter_keys_search_s_sdmx_reads_by_its_members() -> None:
    members = ("country/ETH", "country/KEN")
    among = Among(members=members, side="bilateral")

    assert entities_key(among) == members
    assert _bound_key({"financingRecipient": among}) == (("financingRecipient", members),)


_UNPLACED = "DACRecipientOnNoSide"
"""A DAC2a destination the code index holds no row for, so `destination_side` cannot place it."""


def _refused_as_unavailable(
    error: EngineInputError, *, pointer: str, code: str = "requested_option_unavailable"
) -> None:
    assert (error.code, error.status, error.pointer) == (code, 422, pointer)
    assert error.cause is not None
    assert (error.cause.code, error.cause.entities) == ("provider_not_offered", [_UNPLACED])
    assert [alternative.ref for alternative in error.alternatives or ()] == [DAC2A]


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_a_composite_whose_coverage_holds_a_destination_on_no_side_refuses_at_resubmit(
    provenance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coverage snapshot holds a DAC2a recipient `destination_side` cannot place, so the
    population would leave it out without a word (`population_check`): a posted composite
    refuses as its scope option reads, not offered, with the destination named and total
    ODA as the alternative, where Search would otherwise answer a scope the mint refuses."""
    _patch(monkeypatch, {**HELD, (DAC2A_MEMBER, "country/FRA", _UNPLACED): 5})

    with pytest.raises(EngineInputError) as refused:
        offline_resolve(
            resubmit_request(base_identity(provenance)),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    _refused_as_unavailable(refused.value, pointer="/input/entries/0/identity/facets/provenance")


def _unavailable(provenance: str):
    """A `table_identity` whose code index publishes a destination no side places."""

    def read(_index, _identity):
        raise PopulationUnavailable(
            UnclassifiedDestinations(
                dataset=DAC2A, destinations=(_UNPLACED,), found_in="code_index"
            ),
            ref=provenance,
        )

    return read


@pytest.mark.parametrize("provenance", _COMPOSITES)
def test_a_composite_whose_code_index_places_no_side_refuses_at_resubmit(
    provenance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A code index publishing a destination `destination_side` cannot place makes the
    population unavailable where the composite derives (`PopulationUnavailable`): the
    resubmit door refuses it as a scope it does not offer, not as a server fault."""

    monkeypatch.setattr(identity_edit, "table_identity", _unavailable(provenance))

    with pytest.raises(EngineInputError) as refused:
        offline_resolve(
            resubmit_request(base_identity(provenance)),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    _refused_as_unavailable(refused.value, pointer="/input/entries/0/identity/facets/provenance")


def test_a_composite_whose_coverage_holds_a_destination_on_no_side_refuses_its_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coverage = _patch(monkeypatch, {**HELD, (DAC2A_MEMBER, "country/FRA", _UNPLACED): 5})

    with pytest.raises(EngineInputError) as refused:
        _target("destination", BILATERAL, coverage)

    # The options door registers no scope refusal, so it refuses the facet it cannot serve.
    _refused_as_unavailable(
        refused.value, pointer="/identity/facets/provenance", code="facet_not_available"
    )


@pytest.mark.parametrize("reader", ["pins", "family"])
def test_a_reader_of_a_composite_s_table_refuses_an_unavailable_population(
    reader: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader of the table a composite reads, its pins or its family query, refuses an
    unavailable population as Search's doors refuse it, not as a server fault."""
    monkeypatch.setattr(pins, "table_identity", _unavailable(BILATERAL))
    monkeypatch.setattr(measure_election, "table_identity", _unavailable(BILATERAL))
    read = identity_pinned_properties if reader == "pins" else identity_query

    with pytest.raises(EngineInputError) as refused:
        read(base_identity(BILATERAL))

    _refused_as_unavailable(refused.value, pointer="/input/identity/facets/provenance")


def test_the_candidate_door_reads_each_composite_s_table_identity_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A posted composite candidate that the window election and the served bilateral line
    leave unchanged derives its table identity once, at the check that refuses a composite
    its components cannot serve."""
    read = dataset_entries.composite_table_identity
    derived: list[str | None] = []

    def counted(identity: BaseIdentity, **kwargs: object):
        derived.append(identity.facets["provenance"].ref if identity.facets else None)
        return read(identity, **kwargs)

    monkeypatch.setattr(dataset_entries, "composite_table_identity", counted)

    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitCandidatesEntry(
                        variable_text=VARIABLE,
                        ordering="intent_rank",
                        truncated=False,
                        candidates=[
                            ResubmitCandidate(identity=base_identity(provenance))
                            for provenance in (BILATERAL, DAC2A_INCLUSIVE)
                        ],
                    )
                ]
            )
        ),
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(),
    )

    (part,) = response.parts
    assert isinstance(part, CandidatesPart), part
    assert sorted(derived) == sorted([BILATERAL, DAC2A_INCLUSIVE])
