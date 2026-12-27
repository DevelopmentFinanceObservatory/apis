"""The `as_input` of a dataset reads back as the lines it was written from."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from dfo_analysis_engine.definition.as_input import as_input, read_as_input
from dfo_analysis_engine.definition.lines import Lines, output_lines
from dfo_analysis_engine.definition.values import Use, Values

_BASE = Lines(
    keys=frozenset({"recipient", "crsPurpose"}),
    columns=frozenset({"provider"}),
    slots=frozenset({"crsPurpose"}),
    base=True,
    one_period=True,
    codes=frozenset({"crsChannel"}),
    overlapping=frozenset({"crsFinanceType"}),
    bound={"crsFlowType": frozenset({"crs/10"})},
    named=frozenset({"recipient"}),
)
_FLOW_OF_ONE_SIDE = Lines(
    keys=frozenset({"recipient"}), base=True, unstated=frozenset({"provider"})
)
_PEAK = output_lines(
    {
        "steps": [
            {
                "as": "one",
                "op": "filter",
                "input": "in",
                "where": {"column": "recipient", "in": ["a"]},
            },
            {
                "as": "peak",
                "op": "aggregate",
                "input": "one",
                "by": ["recipient"],
                "operation": "max",
                "period": "all",
            },
        ]
    },
    {"in": _BASE},
)


@pytest.mark.parametrize(
    ("lines", "depth"),
    [
        (_BASE, 0),
        (_FLOW_OF_ONE_SIDE, 0),
        (_PEAK, 1),
        *((replace(_PEAK, values=values), 2) for values in (*Values, None)),
    ],
)
def test_lines_read_back_as_written_less_what_the_form_does_not_state(
    lines: Lines, depth: int
) -> None:
    stated = json.loads(json.dumps(as_input(lines, depth=depth)))

    read = read_as_input(stated)

    assert read == replace(
        lines,
        slots=frozenset(),
        overlapping=frozenset(),
        bound={},
        broken_down=frozenset(),
        named=frozenset(),
        members={},
        wholes={},
    )
    assert as_input(read, depth=depth) == stated


def test_words_of_a_later_writer_read_as_the_contract_says() -> None:
    stated = as_input(_BASE, depth=0) | {"kind": "waves", "values": "odds"}
    stated["columns"].append({"name": "sector", "state": "folded"})

    read = read_as_input(stated)

    assert read.kind == "points"
    assert not read.groups_by("sector")
    assert read.values is not None
    assert not any(read.values.may(use) for use in (Use.ADD_YEARS, Use.ADD_MEMBERS))
