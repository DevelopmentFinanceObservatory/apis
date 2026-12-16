"""Pins per-part parsed-input restatements, including whitespace-only rejection."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.service.entry.parsed import _part_restatement
from tests.apis.search.support._harness import offline_resolve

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
