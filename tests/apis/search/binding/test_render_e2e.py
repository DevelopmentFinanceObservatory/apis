from __future__ import annotations

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    EntityRefs,
    NoDataPart,
    Part,
)
from dfo_apis.search.models.terms.grammar import (
    SentenceToken,
)
from dfo_apis.search.render.tokens import sentence_from_plan
from tests.apis.search.render._helpers import assert_round_trip
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._binders import (
    REMITTANCES_CANDIDATES,
    KeyedBindReplyLLM,
    elected_reply,
)
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _resolve(
    query: str,
    *,
    pac: bool | None = None,
    sdmx: FakeSdmxClient | None = None,
    llm: KeyedBindReplyLLM | None = None,
) -> Part:
    request = ResolveRequest(
        input=RawTextInput(query=query),
        response_options=ResolveOptions(),
    )
    return offline_resolve(request, pac=pac, sdmx=sdmx or FakeSdmxClient(), llm=llm).parts[0]


def _remittances_candidates() -> Part:
    """Uses the hand-built `REMITTANCES_CANDIDATES` bind reply, since the sampled one answers
    definite.
    """
    return _resolve(
        "remittances as percentage of GDP in Nigeria",
        llm=KeyedBindReplyLLM(REMITTANCES_CANDIDATES),
    )


def test_standard_place_population_sentence():
    r = _resolve("total population India")
    assert isinstance(r, DefinitePart)
    rendered_sentence = r.spec.resolved.rendered_sentence
    assert rendered_sentence == "India's total population, 1960 to 2026."
    base_clause = rendered_sentence.split(",")[0]
    assert " from " not in base_clause
    assert " to " not in base_clause


def test_definite_sentence_plan_round_trips():
    r = _resolve("total population India")
    assert isinstance(r, DefinitePart)
    spec = r.spec
    assert spec.resolved.rendered_sentence is not None
    assert spec.resolved.sentence_plan is not None
    assert_round_trip(spec.resolved.sentence_plan, spec.resolved.rendered_sentence)


def test_candidates_count_summary_sentence():
    r = _remittances_candidates()
    assert isinstance(r, CandidatesPart)
    assert r.rendered_sentence == (
        "2 readings. "
        "Nigeria's inward remittances as a percentage of nominal gross domestic production. "
        "World Development Indicators · 1977 to 2024. "
        "Nigeria's volume of remittances as a proportion of total GDP. UN SDG · 2000 to 2022."
    )


def test_sentence_plan_present_on_the_resolved_spec():
    r = offline_resolve(ResolveRequest(input=RawTextInput(query="total population India"))).parts[0]
    assert isinstance(r, DefinitePart)
    assert r.rendered_sentence is None
    assert r.sentence_plan is None
    spec = r.spec
    assert spec.resolved.rendered_sentence is not None
    assert spec.resolved.sentence_plan is not None


def test_sentence_plan_wraps_candidates_summary():
    r = _remittances_candidates()
    assert isinstance(r, CandidatesPart)
    assert r.rendered_sentence is not None
    assert r.sentence_plan is not None
    assert sentence_from_plan(r.sentence_plan) == r.rendered_sentence
    assert all(token.kind == "text" for token in r.sentence_plan)
    for spec in r.candidates.specs:
        assert spec.resolved.rendered_sentence is not None
        assert spec.resolved.sentence_plan is not None


def test_sentence_plan_wraps_no_data_phrase():
    r = _resolve("   ")
    assert isinstance(r, NoDataPart)
    assert r.rendered_sentence is not None
    assert r.sentence_plan == [SentenceToken(kind="text", text=r.rendered_sentence)]


def test_no_data_sentence_names_unresolved_entity():
    r = _resolve("health ODA grants from USA to Atlantis")
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "entity_not_resolved"
    assert r.no_data.entity_terms == ["Atlantis"]
    assert r.rendered_sentence == (
        'Could not use "Atlantis" as a place for this query. Try a different place name.'
    )


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def test_place_other_kind_resolution_reaches_no_observations():
    graph = FakeGraph(resolve_any={"California": "geoId/06"})
    request = ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(variable_text="income", entities=[ParsedEntity(text="California")]),
            ]
        ),
        response_options=ResolveOptions(),
    )
    r = offline_resolve(
        request,
        graph=graph,
        llm=_FixedBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "no_observations"
    # The fixture code index has no label for either dcid, so each renders through `_humanize_ref`'s
    # dcid fallback.
    assert r.rendered_sentence == (
        "No data for California's person for years 15 onwards with income in the indicators checked. You asked for "
        "income. This checked person, the closest measure the data holds."
    )


@pytest.mark.parametrize(
    ("entity", "term"),
    [
        (ParsedEntity(text="African Development Bank"), "African Development Bank"),
        (ParsedEntity(text="AfDB", dcid="AfricanDevelopmentBank"), "AfDB"),
    ],
    ids=["named", "pinned"],
)
def test_no_data_sentence_names_role_not_admitted_entity(entity, term):
    graph = FakeGraph()
    request = ResolveRequest(
        input=ParsedInput(parts=[ParsedPart(variable_text="population", entities=[entity])]),
        response_options=ResolveOptions(),
    )
    r = offline_resolve(
        request,
        graph=graph,
        llm=_FixedBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "entity_role_not_admitted"
    assert r.no_data.entity_terms == [term]
    assert r.rendered_sentence == f'"population" data is not reported for "{term}".'


def test_no_data_sentence_names_ambiguous_entity_candidates():
    graph = FakeGraph()
    request = ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text="zzz nonexistent indicator zzz",
                    entities=[ParsedEntity(text="Congo")],
                ),
            ]
        ),
        response_options=ResolveOptions(),
    )
    r = offline_resolve(
        request,
        graph=graph,
        llm=_FixedBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "entity_ambiguous"
    assert r.no_data.entity_terms == ["Congo"]
    assert r.rendered_sentence == (
        '"Congo" matches more than one entity: "Democratic Republic of the Congo" and "Republic of the Congo".'
    )

    assert [g.text for g in r.no_data.ambiguous_entities] == ["Congo"]
    group = r.no_data.ambiguous_entities[0]
    assert {c.ref for c in group.candidates} == {"country/COD", "country/COG"}
    assert {c.label for c in group.candidates} == {
        "Democratic Republic of the Congo",
        "Republic of the Congo",
    }
    assert all(c.kind == "country" for c in group.candidates)

    assert r.restatement is not None
    restated_texts = {e.text for e in (r.restatement.entities or [])}
    assert all(g.text in restated_texts for g in r.no_data.ambiguous_entities)


def test_no_data_restatement_for_directional_ambiguous_entity():
    graph = FakeGraph()
    request = ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text="zzz nonexistent indicator zzz",
                    entities=[ParsedEntity(text="Congo", role_text="to")],
                ),
            ]
        ),
        response_options=ResolveOptions(),
    )
    r = offline_resolve(
        request,
        graph=graph,
        llm=_FixedBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "entity_ambiguous"
    assert r.restatement is not None
    assert [e.text for e in r.restatement.entities] == ["Congo"]
    assert r.restatement.entities[0].role_text == "to"
    assert r.entity_refs == [EntityRefs(text="Congo", refs=[])]
    restated_texts = {e.text for e in r.restatement.entities}
    assert all(g.text in restated_texts for g in r.no_data.ambiguous_entities)
    assert {c.ref for c in r.no_data.ambiguous_entities[0].candidates} == {
        "country/COD",
        "country/COG",
    }


def test_no_data_refused_before_binding_states_its_resolved_texts_refs():
    request = ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text="zzz nonexistent indicator zzz",
                    entities=[
                        ParsedEntity(text="Netherlands", role_text="from"),
                        ParsedEntity(text="Congo", role_text="to"),
                    ],
                ),
            ]
        ),
        response_options=ResolveOptions(),
    )
    r = offline_resolve(
        request,
        graph=FakeGraph(),
        llm=_FixedBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "entity_ambiguous"
    assert r.entity_refs == [
        EntityRefs(text="Netherlands", refs=["country/NLD"]),
        EntityRefs(text="Congo", refs=[]),
    ]


def test_the_no_data_sentence_of_a_described_dataset_quotes_no_display_slug():
    entities = [subject_entity("country/IND")]
    request = describe_request(
        make_identity({**GDP_SHAPE, "population_type": "NoSuchActivity"}, entities=entities),
        ResolveOptions(),
    )
    r = offline_resolve(request, graph=FakeGraph(), sdmx=FakeSdmxClient()).parts[0]
    assert isinstance(r, NoDataPart)
    assert r.no_data.reason == "no_matching_slice"
    assert r.rendered_sentence == (
        "The combination this query asks for was never published as a series."
    )
    assert "economicactivity_amount_measuredvalue" not in r.rendered_sentence
