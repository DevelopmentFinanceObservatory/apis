"""Fan-out restatement of direction and absence reasons."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.response import DeclinedAnswer
from dfo_apis.search.reading.words.role_text import ROLE_TEXT_TO_AXIS
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from search.engine.core import _quick_no_data
from search.engine.entry.interpreted import finished_region
from search.engine.entry.parsed import interpret_parts
from search.engine.envelope import now_ms
from search.engine.fanout import _unanswered_leg
from search.engine.region.result import RegionResult
from tests.apis.search.support._described import described
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._reading import (
    ReadingLLM,
    entity,
    patch_reading,
    target,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_TWO_ENDED_QUERY = "ODA commitments from the Asian Development Bank to Kenya"
_TWO_ENDED = ReadingLLM(
    target(
        measures=["ODA commitments"],
        entities=[entity("Asian Development Bank", "origin"), entity("Kenya", "destination")],
    )
)


class TestDirectionalLegEchoesItsAxis:
    def test_raw_text_leg_echoes_a_recognised_role_text_per_entity(self):
        part = offline_resolve(make_request(_TWO_ENDED_QUERY), llm=_TWO_ENDED).parts[0]

        assert part.restatement is not None, (
            "a leg bound on directional axes must still echo its inputs"
        )
        echoed = {e.text: e.role_text for e in part.restatement.entities or []}
        assert echoed == {"Asian Development Bank": "from", "Kenya": "to"}
        for role_text in echoed.values():
            assert role_text in ROLE_TEXT_TO_AXIS
        assert role_axis_for_text(echoed["Asian Development Bank"]) == "origin"
        assert role_axis_for_text(echoed["Kenya"]) == "destination"

    def test_the_echo_round_trips_through_the_parsed_door(self):
        original = offline_resolve(make_request(_TWO_ENDED_QUERY), llm=_TWO_ENDED).parts[0]
        assert original.restatement is not None

        reparsed = offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[original.restatement]))
        ).parts[0]
        assert reparsed.restatement == original.restatement
        assert reparsed.status == original.status

    def test_an_unspecified_entity_still_echoes_bare(self):
        llm = ReadingLLM(target(measures=["population", "GDP"], entities=["Brazil"]))
        part = offline_resolve(make_request("population and GDP in Brazil"), llm=llm).parts[0]
        assert part.restatement is not None
        assert [e.text for e in part.restatement.entities or []] == ["Brazil"]
        assert all(e.role_text is None for e in part.restatement.entities or [])


def _restated(*entities: tuple[str, str]) -> tuple[RegionResult, ParsedPart | None]:
    posted = ParsedPart(
        variable_text="aid",
        entities=[ParsedEntity(text=text, role_text=role) for text, role in entities],
    )
    request = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
    (part,) = request.parts
    region = finished_region(_unanswered_leg(part, 0), part, request=request)
    return region, part.restatement


class TestOneAxisRule:
    @pytest.mark.parametrize(
        "entities",
        [
            pytest.param((("Kenya", "from"), ("Kenya", "to")), id="one-name-on-both-axes"),
            pytest.param((("Kenya", "from"),), id="one-name-on-one-axis"),
            pytest.param((("France", "from"), ("Kenya", "to")), id="two-names-two-axes"),
        ],
    )
    def test_each_posted_axis_echoes_its_own_row(self, entities):
        _, restatement = _restated(*entities)
        assert restatement is not None
        assert [(e.text, e.role_text) for e in restatement.entities or ()] == list(entities)

    def test_a_placeholder_leg_echoes_the_axis_the_door_supplied(self):
        region, restatement = _restated(("Kenya", "to"))
        assert region.restatement == restatement
        assert region.restatement is not None
        assert [(e.text, e.role_text) for e in region.restatement.entities or []] == [
            ("Kenya", "to")
        ]


class TestRestatementIsNullPerCase:
    def test_no_phrase_inputs_on_a_described_dataset(self):
        from tests.apis.search.test_dataset_resubmit import gdp_identity

        part = described(gdp_identity("country/IND"))
        assert part.status == "definite"
        assert part.restatement is None

    def test_direction_unnameable_for_a_leg_resolved_without_a_door_axis(self):
        """An unbound entity has no direction to echo, so its restatement posts the entity with no
        role text.
        """
        query = "population in Nowherelandia"
        llm = ReadingLLM(target(measures=["population"], entities=["Nowherelandia"]))
        part = offline_resolve(make_request(query), llm=llm).parts[0]
        assert part.restatement is not None
        assert [(e.text, e.role_text) for e in part.restatement.entities or []] == [
            ("Nowherelandia", None)
        ]

    def test_inputs_exceed_caps_for_an_entity_over_the_parsed_doors_bound(self):
        """A 129-character entity exceeds the parsed door's 128-character cap."""
        long_entity = "N" * 129
        query = f"aid from {long_entity}"
        llm = ReadingLLM(target(measures=["aid"], entities=[entity(long_entity, "origin")]))
        part = offline_resolve(make_request(query), llm=llm).parts[0]
        assert part.restatement is None

    def test_no_phrase_inputs_on_an_empty_query(self):
        part = offline_resolve(make_request("   ")).parts[0]
        assert part.restatement is None

    def test_no_restatement_on_a_query_asking_no_statistic(self):
        response = offline_resolve(make_request("asdf qwerty"))
        assert isinstance(response, DeclinedAnswer)
        assert response.reason == "out_of_scope"

    def test_no_phrase_inputs_on_a_reading_the_parsed_door_refuses(self, monkeypatch):
        """The entity text runs past the parsed door's 128-character cap."""
        patch_reading(
            monkeypatch,
            target(measures=["aid"], entities=[entity("European Union " * 10, "origin")]),
        )
        part = offline_resolve(make_request("asdf qwerty")).parts[0]
        assert part.restatement is None

    def test_no_phrase_inputs_on_the_quick_no_data_shortcut(self):
        response = _quick_no_data(
            reason="variable_not_resolved",
            query="",
            engine_build="test",
            start_ms=now_ms(),
        )
        part = response.parts[0]
        assert part.restatement is None
