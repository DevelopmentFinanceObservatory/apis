"""Pins the parsed door's reading of a share or rate whose base names another part's
measure or its own (`operations.sibling_share_operations`)."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.reading.matches.quantity import share_spans_variable
from dfo_apis.search.reading.matches.stated_scope import part_scope_intakes
from dfo_apis.search.runtime.clients.parser_contract import Target, to_parsed
from search.engine.core import resolve_async
from search.engine.entry import parsed as parsed_entry
from search.engine.region import state as region_state
from tests.apis.search.support._binders import elected_reply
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
        # The base is the part's own measure, so the whole is that measure over more places.
        (
            "share of aid going to Kenya",
            [_part("aid", {"form": "share", "base": "aid"})],
            [True],
        ),
        # A kind of the measure over its whole is a ratio a source can publish.
        (
            "share of concessional debt of Kenya in its debt",
            [_part("debt", {"form": "share", "base": "debt"}, "concessional")],
            [False],
        ),
    ],
    ids=[
        "sibling-share",
        "sibling-rate",
        "casefolded-base",
        "published-ratio",
        "own-measure",
        "kind-of-own-measure",
    ],
)
def test_a_share_of_a_sibling_part_answers_both_amounts(
    monkeypatch, query, parts, departed
) -> None:
    """A share or rate whose base names another part's measure, or its own, answers every part
    as its plain amount, the share's leg reading as its numerator measure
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
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    assert isinstance(response, Resolution)
    assert [part.variable_text for part in response.parts] == [p["variable_text"] for p in parts]
    assert [
        any(d.code == "operation_not_applied" for d in part.departures) for part in response.parts
    ] == departed
    assert spans == {p["variable_text"]: d for p, d in zip(parts, departed, strict=True)}


class _ElectFirstLLM(FakeLLM):
    """The recorded bank, with every bind call electing the first shape on its menu: the
    tests read the request's operations and scope, which bind does not move."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema.__name__ == "_UniversalBindOutput":
            return elected_reply(0, also_plausible=[]), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _read(query: str, target: dict) -> tuple[Resolution, dict[str, bool], list[bool]]:
    """Resolve the parser's `target` for `query` as the parsed door reads it: the answer,
    whether each leg's `share_of` spans its variable, and whether each part's stated scope
    asks for a total."""
    spans: dict[str, bool] = {}
    totals: list[bool] = []

    def spans_spy(variable, operations):
        spans[variable] = spanned = share_spans_variable(variable, operations)
        return spanned

    def intakes_spy(**kwargs):
        intakes = part_scope_intakes(**kwargs)
        totals[:] = [intake.total for intake in intakes]
        return intakes

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(region_state, "share_spans_variable", spans_spy)
        patch.setattr(parsed_entry, "part_scope_intakes", intakes_spy)
        post = to_parsed(Target.model_validate(target), query=query)
        response = asyncio.run(
            resolve_async(
                ResolveRequest(input=post),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=_ElectFirstLLM(),
                sdmx=FakeSdmxClient(),
            )
        )
    assert isinstance(response, Resolution)
    return response, spans, totals


def _measure(measure: str, **fields: object) -> dict:
    return {"measure": measure, **fields}


_GDP_RATE = {"form": "rate", "base": "GDP"}
_TOTAL_AID_SHARE = {"form": "share", "base": "total aid"}


@pytest.mark.parametrize(
    ("query", "target", "shared", "totals"),
    [
        # A published series of the posted form wins over the sibling's amount.
        (
            "Kenya debt to GDP and GDP in 2020",
            {
                "kind": "resolution",
                "parts": [_measure("debt to GDP", quantity=_GDP_RATE), _measure("GDP")],
                "entities": [{"text": "Kenya"}],
                "dates": [{"kind": "point", "start": "2020", "end": "2020"}],
            },
            [False, False],
            [False, False],
        ),
        (
            "Kenya debt to GDP and Uganda GDP",
            {
                "kind": "resolution",
                "parts": [
                    _measure("debt to GDP", quantity=_GDP_RATE, entities=[{"text": "Kenya"}]),
                    _measure("GDP", entities=[{"text": "Uganda"}]),
                ],
            },
            [False, False],
            [False, False],
        ),
        # The base is the sibling's measure with its qualifier, which keeps its total.
        (
            "health aid to Kenya as a share of total aid to Kenya",
            {
                "kind": "resolution",
                "parts": [
                    _measure("health aid", quantity=_TOTAL_AID_SHARE),
                    _measure("aid", qualifiers=["total"]),
                ],
                "entities": [{"text": "Kenya", "role": "destination"}],
            },
            [True, False],
            [False, True],
        ),
        # A share of a sibling about another place has no amount to divide by.
        (
            "health aid to Kenya as a share of total aid to Uganda",
            {
                "kind": "resolution",
                "parts": [
                    _measure(
                        "health aid",
                        quantity=_TOTAL_AID_SHARE,
                        entities=[{"text": "Kenya", "role": "destination"}],
                    ),
                    _measure(
                        "aid",
                        qualifiers=["total"],
                        entities=[{"text": "Uganda", "role": "destination"}],
                    ),
                ],
            },
            [False, False],
            [False, True],
        ),
    ],
    ids=["published-rate", "other-place-published", "qualified-sibling", "other-place"],
)
def test_a_sibling_share_needs_an_unpublished_share_over_one_scope(
    query, target, shared, totals
) -> None:
    """The parser's reading asks for a share of a sibling part only when no published
    series has the posted form, as for a base naming no declared measure, and both parts
    have one place, date and source. The base names the sibling with its qualifiers, and
    the sibling's stated scope reads those qualifiers."""
    response, spans, read_totals = _read(query, target)
    assert [
        any(d.code == "operation_not_applied" for d in part.departures) for part in response.parts
    ] == shared
    assert [spans.get(part.variable_text, False) for part in response.parts] == shared
    assert read_totals == totals
