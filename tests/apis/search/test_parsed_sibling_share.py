"""Pins the parsed door's reading of a share or rate whose base names another part's
measure (`parsed_fields.sibling_share_operations`)."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.doors.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.doors.response import Resolution
from dfo_apis.search.reading.matches.quantity import share_spans_variable
from search.engine.core import resolve_async
from search.engine.region import state as region_state
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_KENYA = {"text": "Kenya", "role_text": "destination"}


def _part(variable: str, quantity: dict | None = None, *qualifiers: str) -> dict:
    part: dict = {"variable_text": variable, "entities": [_KENYA]}
    if quantity is not None:
        part["quantity"] = quantity
    if qualifiers:
        part["qualifiers"] = list(qualifiers)
    return part


@pytest.mark.parametrize(
    ("query", "parts", "departed"),
    [
        # The parser's shape: the base is the whole's measure, and "total" its qualifier.
        (
            "health aid to Kenya as a share of total aid to Kenya",
            [_part("health aid", {"form": "share", "base": "aid"}), _part("aid", None, "total")],
            [True, False],
        ),
        (
            "debt service of Kenya as a ratio of exports of Kenya",
            [_part("debt service", {"form": "rate", "base": "exports"}), _part("exports")],
            [True, False],
        ),
        # The base is the sibling's measure only once casefolded.
        (
            "health aid to Kenya as a share of total Aid to Kenya",
            [_part("health aid", {"form": "share", "base": "Aid"}), _part("aid", None, "total")],
            [True, False],
        ),
        # A published ratio names no sibling, so it reads the published ratio as before.
        (
            "debt service of Kenya as a ratio of exports",
            [_part("debt service", {"form": "rate", "base": "exports"})],
            [False],
        ),
    ],
    ids=["sibling-share", "sibling-rate", "casefolded-base", "published-ratio"],
)
def test_a_share_of_a_sibling_part_answers_both_amounts(
    monkeypatch, query, parts, departed
) -> None:
    """A share or rate whose base names another part's measure answers every part as its
    plain amount, the share's leg reading as its numerator measure
    (`ResolveState.share_spans_variable`), and the share's part says Search did not compute
    the share (`operation_not_applied` on `share_of`); a published ratio asks for none."""
    spans: dict[str, bool] = {}

    def spy(variable, operations):
        spans[variable] = spanned = share_spans_variable(variable, operations)
        return spanned

    monkeypatch.setattr(region_state, "share_spans_variable", spy)
    body = {"kind": "parsed", "raw_query": query, "user_message": query, "parts": parts}
    request = ResolveRequest(input=ParsedInput.model_validate(body))
    response = asyncio.run(
        resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient())
    )
    assert isinstance(response, Resolution)
    assert [part.variable_text for part in response.parts] == [p["variable_text"] for p in parts]
    assert [
        any(d.code == "operation_not_applied" for d in part.departures) for part in response.parts
    ] == departed
    assert spans == {p["variable_text"]: d for p, d in zip(parts, departed, strict=True)}
