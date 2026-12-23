"""A part posted to the parsed door and the same part resubmitted as a `dataset_resubmit`
parsed entry reach `resolve_variable` with the same inputs (`interpreted.InterpretedPart`).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ParsedUnit,
    ResolveRequest,
    ResubmitParsedEntry,
)
from search.engine.region.result import RegionResult
from tests.apis.search.support._harness import offline_resolve

# A restatement carrying every field a resubmit used to drop before the fan-out: coded and
# dropped qualifiers (a method, a grant type, an edition), a negated qualifier, a quantity,
# a posted unit, and scope words in its measure.
_PART = ParsedPart(
    variable_text="net bilateral aid per person",
    entities=[ParsedEntity(text="Kenya")],
    qualifiers=["Atlas method", "standard grants", "2024 edition", "excluding loans"],
    quantity=ParsedQuantity(form="per_person"),
    unit=ParsedUnit(currency="USD"),
)

# Inputs that differ by how a door runs its legs, not by what it reads: the request's
# clients and options, the event sink, the step timing, and the entities resolved ahead of
# the leg, which a one-part parsed request resolves inside it.
_RUN_ONLY = {
    "graph",
    "resolver",
    "admission",
    "llm",
    "binder",
    "sdmx",
    "coverage",
    "options",
    "emit",
    "base_timing",
    "pre_resolved",
    "measure_words",
}


def _resolve_variable_inputs(request: ResolveRequest) -> tuple[dict[str, Any], Any]:
    """The inputs the one leg of `request` hands `resolve_variable`, which answers no data,
    and the part the response states for it."""
    seen: list[dict[str, Any]] = []

    async def spy(variable: str, **kwargs: Any) -> RegionResult:
        seen.append({"variable": variable, **kwargs})
        return RegionResult(
            variable_text=variable,
            status="no_data",
            specs=(),
            no_data_reason="variable_not_resolved",
            warnings=(),
            timing_by_step={},
        )

    with patch("search.engine.fanout.resolve_variable", new=spy):
        (part,) = offline_resolve(request).parts
    (inputs,) = seen
    return {
        **{key: value for key, value in inputs.items() if key not in _RUN_ONLY},
        "measure_words(variable)": inputs["measure_words"](inputs["variable"]),
    }, part


@pytest.mark.parametrize(
    "door",
    [
        ResolveRequest(input=ParsedInput(parts=[_PART])),
        ResolveRequest(input=DatasetResubmitInput(entries=[ResubmitParsedEntry(part=_PART)])),
    ],
    ids=["parsed", "dataset_resubmit"],
)
def test_a_resubmitted_part_reads_as_the_parsed_door_reads_it(door: ResolveRequest) -> None:
    """Both doors interpret the part through `interpret_parts` and run it through
    `run_parts`, so the resubmit keeps its qualifiers, exclusions, quantity, unit reading
    and stated scope, and the fan-out finishes its region with the same warnings and
    restatement."""
    parsed, parsed_part = _resolve_variable_inputs(ResolveRequest(input=ParsedInput(parts=[_PART])))
    inputs, part = _resolve_variable_inputs(door)
    assert inputs == parsed
    assert [w.code for w in part.warnings] == [w.code for w in parsed_part.warnings]
    assert part.restatement == parsed_part.restatement
    assert parsed_part.restatement is not None
    assert parsed["qualifiers"] or parsed["dropped_qualifier_phrases"]
    assert parsed["posted_quantity"] == _PART.quantity
    assert parsed["unit_text_best_effort"] is True


@pytest.mark.parametrize(
    ("phrases", "word"),
    [
        (["of every donor"], "donor"),
        (["by creditor"], "creditor"),
        (["from all donors"], None),
        ([], None),
    ],
)
def test_the_word_for_each_giver_reaches_the_election(phrases: list[str], word: str | None) -> None:
    part = ParsedPart(variable_text="GNI", qualifiers=phrases)
    inputs, _ = _resolve_variable_inputs(ResolveRequest(input=ParsedInput(parts=[part])))
    assert inputs["givers_alone"] == word
