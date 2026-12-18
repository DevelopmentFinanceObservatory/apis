"""The registry's qualified names and a raw-text direction warning quoting the query's words."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from tests.apis.search.test_choice_options import FERTILITY, ShapeZeroLLM, fertility_client
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.mark.parametrize(
    "name",
    [
        "World Bank (DAC)",
        # A registry group the membership policy answers by the region `africa`.
        "Africa (DAC)",
    ],
)
def test_real_registry_recognizes_a_qualified_registered_name(name: str) -> None:
    resolver = make_resolver(FakeGraph())

    assert asyncio.run(resolver.is_exact_registered_name(name))
    assert not asyncio.run(resolver.is_exact_registered_name("World Bank (unregistered)"))


class _MeasuresFromKenia(ShapeZeroLLM):
    """Reads every query as `variables` from Kenya, written "Kenia" in the query, and elects
    shape 0 with no bindings."""

    def __init__(self, variables: list[str]) -> None:
        self.variables = variables

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            reading = {
                "kind": "resolution",
                "parts": [{"measure": variable} for variable in self.variables],
                "entities": [{"text": "Kenya", "role": "origin"}],
            }
            return Target.model_validate(reading), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.xfail(
    strict=True,
    reason="a reader's entity carries no span, so the warning quotes the read name, Kenya, "
    "where the query wrote Kenia; the name-correction notice will disclose the change",
)
@pytest.mark.parametrize(
    "variables", [[FERTILITY], [FERTILITY, "population"]], ids=["one measure", "two measures"]
)
def test_a_dropped_direction_quotes_the_query_s_words(variables: list[str]) -> None:
    """A subject-only shape drops the direction the query states for a place. Every
    measure's warning and departure quote the query's words for it, which differ from the
    extracted name."""
    client = fertility_client(_MeasuresFromKenia(variables))

    response = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": f"{' and '.join(variables)} from Kenia"}},
    )

    assert response.status_code == 200, response.text
    parts = response.json()["parts"]
    assert len(parts) == len(variables)
    for part in parts:
        assert [w["message"] for w in part["warnings"] if w["code"] == "direction_discarded"] == [
            "Kenia was named as the provider; this shape reports the place as its own subject, "
            "so the direction was dropped."
        ]
        assert [d["asked"] for d in part["departures"]] == ["Kenia"]
