"""Pins per-part parsed-input restatements, including whitespace-only rejection."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedDate,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.reading.words.role_text import parsed_directions_contradicted
from search.engine.entry.interpreted import finished_region
from search.engine.entry.parsed import _part_restatement, interpret_parts
from search.engine.fanout import _unanswered_leg
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._reading import reader_of

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _a_parsed_part(**overrides) -> ParsedPart:
    """A part with values in every field copied by `_part_restatement`."""
    fields = {
        "variable_text": "fertility rate",
        "entities": [ParsedEntity(text="Kenya", role_text="in")],
        "time_text": "2020",
        "unit_text": "US dollars",
        "sources": [SourceMention(text="World Bank", polarity="exclude")],
        "operations": [Operation(verb="rank", phrase="top 5", over="place")],
        "open_roles": ["donor"],
    }
    fields.update(overrides)
    return ParsedPart(**fields)


class TestTheOverrideEchoesTheLegsOwnInputs:
    def test_a_parsed_part_comes_back_equal_on_every_carried_field(self):
        """A stripped variable text leaves all other posted fields unchanged."""
        posted = _a_parsed_part()
        restatement = _part_restatement(posted, variable_text="fertility rate")

        assert restatement is not None
        assert restatement == posted
        assert restatement.variable_text == "fertility rate"
        assert [(e.text, e.role_text) for e in restatement.entities or []] == [("Kenya", "in")]
        assert restatement.time_text == "2020"
        assert restatement.unit_text == "US dollars"
        assert restatement.sources == [SourceMention(text="World Bank", polarity="exclude")]
        assert restatement.operations == [Operation(verb="rank", phrase="top 5", over="place")]
        assert restatement.open_roles == ["donor"]

    def test_the_stripped_text_is_what_lands_in_the_echo(self):
        """The restatement echoes the stripped text passed to `resolve_variable`."""
        posted = _a_parsed_part(variable_text="fertility rate\n")
        restatement = _part_restatement(posted, variable_text="fertility rate")

        assert restatement is not None
        assert restatement.variable_text == "fertility rate"


class TestTheWhitespaceOnlyEdge:
    def test_an_all_whitespace_text_yields_no_restatement(self):
        """Stripping whitespace-only text yields no restatement."""
        posted = ParsedPart(variable_text="   ")

        assert _part_restatement(posted, variable_text="") is None

    def test_the_same_part_still_echoes_when_its_text_is_real(self):
        """A non-empty text yields a restatement."""
        restatement = _part_restatement(
            ParsedPart(variable_text="population"), variable_text="population"
        )
        assert restatement is not None
        assert restatement.variable_text == "population"


class TestThroughTheRealParsedDoor:
    def test_two_parts_each_echo_with_no_reason(self):
        """Each echoed part has its own restatement and no refusal reason."""
        parts = [
            ParsedPart(variable_text="population", entities=[ParsedEntity(text="Brazil")]),
            ParsedPart(variable_text="GDP", entities=[ParsedEntity(text="Brazil")]),
        ]
        result = offline_resolve(ResolveRequest(input=ParsedInput(parts=parts)))

        assert len(result.parts) == 2
        for part in result.parts:
            assert part.restatement is not None
        assert [part.restatement.variable_text for part in result.parts] == ["population", "GDP"]

    def test_one_refused_echo_one_present_echo(self):
        """Whitespace-only text refuses one part while its sibling is restated."""
        parts = [
            ParsedPart(variable_text="   "),
            ParsedPart(variable_text="population", entities=[ParsedEntity(text="Brazil")]),
        ]
        result = offline_resolve(ResolveRequest(input=ParsedInput(parts=parts)))

        assert len(result.parts) == 2
        refused, echoed = result.parts
        assert refused.restatement is None
        assert echoed.restatement is not None


def _interpreted(part: ParsedPart, *, query: str | None = None):
    """The one `InterpretedPart` `part` reads as: a reader's read from `query`, or a
    client's post when `query` is None."""
    (read,) = interpret_parts(
        [part], pointer_prefixes=["/input/parts/0"], reader=reader_of(query)
    ).parts
    return read


class TestTheRestatementPostsBackTheSameReading:
    """The restatement is the part as posted (`_part_restatement`), so a client posting it
    back reads the window, sides and parties the original read."""

    @pytest.mark.parametrize(
        "time",
        [
            pytest.param({"dates": [ParsedDate(kind="point", start=2020)]}, id="point"),
            pytest.param(
                {"dates": [ParsedDate(kind="range", start=2015, end=2020)]}, id="closed-range"
            ),
            pytest.param({"dates": [ParsedDate(kind="range", start=2010)]}, id="open-end"),
            pytest.param({"dates": [ParsedDate(kind="range", end=2010)]}, id="open-start"),
            pytest.param({"dates": [ParsedDate(kind="latest")]}, id="latest"),
            pytest.param({"dates": [ParsedDate(kind="recent", years=5)]}, id="recent"),
            pytest.param({"time_text": "2015 to 2020"}, id="time-text-range"),
            pytest.param({"time_text": "since 2010"}, id="time-text-open-end"),
            pytest.param({}, id="dateless"),
        ],
    )
    def test_a_reader_window_reads_the_same_when_posted_back(self, time):
        read = _interpreted(
            ParsedPart(variable_text="GDP", entities=[ParsedEntity(text="Brazil")], **time),
            query="GDP of Brazil",
        )
        assert read.restatement is not None
        reposted = _interpreted(read.restatement)
        assert reposted.date_request == read.date_request

    def test_a_debt_party_is_restated_by_its_party_word(self):
        """A creditor after "to" passes the parsed door's veto as its party, so its
        restatement names the party, which passes too (`parsed_directions_contradicted`)."""
        posted = ParsedPart(
            variable_text="external debt owed to",
            entities=[
                ParsedEntity(text="China", role_text="creditor"),
                ParsedEntity(text="Kenya", role_text="debtor"),
            ],
        )
        read = _interpreted(posted)
        assert read.restatement is not None
        assert [(e.text, e.role_text) for e in read.restatement.entities or []] == [
            ("China", "creditor"),
            ("Kenya", "debtor"),
        ]
        assert not parsed_directions_contradicted(read.restatement)
        assert _interpreted(read.restatement).entity_roles == read.entity_roles

    @pytest.mark.parametrize(
        "entities",
        [
            pytest.param(None, id="no-entities"),
            pytest.param([ParsedEntity(text="Brazil")], id="undirected"),
            pytest.param([ParsedEntity(text="France", role_text="from")], id="one-side"),
            pytest.param(
                [
                    ParsedEntity(text="Africa", role_text="to", members=True),
                    ParsedEntity(text="France", role_text="from"),
                ],
                id="members-on-one-side",
            ),
        ],
    )
    def test_a_placeholder_restates_its_part(self, entities):
        """A leg the soft deadline cut short restates its part as an answered leg does:
        the entities as read, each side by its role word and a set by its members flag,
        none when the part names none. A reader's side its query does not word
        (`role_text.states_direction`) is restated all the same, and a client posting it
        back states it."""
        posted = ParsedPart(variable_text="aid", entities=entities)
        request = interpret_parts(
            [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of("aid")
        )
        (part,) = request.parts
        region = finished_region(
            _unanswered_leg(part, 0, reason="timed_out"), part, request=request
        )
        assert region.restatement == part.restatement == posted
        reposted = _interpreted(posted)
        assert {
            name: [role.axis for role in roles] for name, roles in reposted.entity_roles.items()
        } == {name: [role.axis for role in roles] for name, roles in part.entity_roles.items()}
