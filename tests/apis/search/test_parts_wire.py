"""Pins the order of a response's parts, their options and the fields no payload holds."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.search.models.request import RawTextInput, ResolveOptions, ResolveRequest
from tests.apis.search.support._harness import (
    make_request,
    materialise_double_from_obs,
    offline_resolve,
)
from tests.apis.search.support._reading import ReadingLLM, target
from tests.fixtures import _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# Parts answer in query order
# ---------------------------------------------------------------------------

_THREE_VAR_QUERY = "population and left-handedness and GDP in Brazil"
_THREE_VARS = ["population", "left-handedness", "GDP"]


def _fake_llm_for_three_var_query() -> ReadingLLM:
    return ReadingLLM(target(measures=_THREE_VARS, entities=["Brazil"]))


def test_each_part_echoes_its_variable_in_query_order():
    response = offline_resolve(make_request(_THREE_VAR_QUERY), llm=_fake_llm_for_three_var_query())
    assert [p.variable_text for p in response.parts] == _THREE_VARS


_FERTILITY_KEY = "FertilityRate_Person_Female|country/BRA"


def test_parts_answer_in_query_order_with_their_own_counted_options():
    """The two definite parts and the one that finds no measure keep the query's order, and
    the part whose options are counted states them on its own Spec."""
    variables = ["population", "fertility rate", "left-handedness"]
    obs = _load_json("graph_obs.json")
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {_FERTILITY_KEY: obs[_FERTILITY_KEY]}
    )

    response = offline_resolve(
        ResolveRequest(
            input=RawTextInput(query="population and fertility rate and left-handedness in Brazil"),
            response_options=ResolveOptions(include_option_coverage=True),
        ),
        llm=ReadingLLM(target(measures=variables, entities=["Brazil"])),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )

    assert [p.variable_text for p in response.parts] == variables
    assert [p.status for p in response.parts] == ["definite", "definite", "no_data"]
    menus = response.parts[1].spec.resolved.slot_options
    assert any(o.coverage is not None for menu in menus for o in menu.options)


# ---------------------------------------------------------------------------
# No response carries a removed field anywhere
# ---------------------------------------------------------------------------

# Issue #567 retires `Warning.part_index`. `SentenceToken.part_index` remains valid.
# Check the key only inside warning objects because both models use that name.
_REMOVED_KEYS = ("interpretations",)
_REMOVED_KEYS_IN_WARNINGS = ("part_index",)


def _assert_no_removed_fields(obj: Any, *, in_warnings: bool = False) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in _REMOVED_KEYS, f"removed field {key!r} present in wire payload"
            if in_warnings:
                assert key not in _REMOVED_KEYS_IN_WARNINGS, (
                    f"removed field {key!r} present in wire payload"
                )
            if key == "query_echo":
                assert isinstance(value, dict)
                assert "variable_text" not in value, (
                    "query_echo.variable_text was removed; the parts' own "
                    "variable_text values replace it"
                )
            _assert_no_removed_fields(value, in_warnings=key == "warnings")
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_removed_fields(item, in_warnings=in_warnings)


def test_a_response_carries_no_removed_fields():
    result = offline_resolve(make_request(_THREE_VAR_QUERY), llm=_fake_llm_for_three_var_query())
    payload = result.model_dump(mode="json")
    _assert_no_removed_fields(payload)
