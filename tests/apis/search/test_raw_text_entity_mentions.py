"""The registry's qualified names and a raw-text direction warning quoting the query's words."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from tests.apis.search.test_choice_options import ShapeZeroLLM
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
