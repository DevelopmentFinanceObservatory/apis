"""A declaration edit fails here until the fixture is rewritten with the export's serialisers.

The fixture predates the climate finance tables, so it has only the measure partition labels keyed
on its code systems (`_HELD_LABELS`).
"""

from __future__ import annotations

import gzip
import json

import pytest

from dfo_data_tools.indexes.code_index.exchange.export import (
    measure_axis_to_dict,
    measure_partition_label_to_dict,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    MEASURE_AXES,
)
from dfo_data_tools.indexes.code_index.model.declared_words import (
    CODE_ALSO_CALLED,
    MEASURE_NOUNS,
    MEASURE_PARTITION_LABELS,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE

_DOCUMENT = json.loads(gzip.decompress(INDEX_FIXTURE.read_bytes()))
_FIXTURE_CODE_SYSTEMS = frozenset(entry["code_system"] for entry in _DOCUMENT["declarations"])
_HELD_LABELS = [
    label
    for label in MEASURE_PARTITION_LABELS
    if {prop for prop, _ in label.codes} <= _FIXTURE_CODE_SYSTEMS
]


@pytest.mark.parametrize(
    ("block", "declared"),
    [
        ("measure_axes", [measure_axis_to_dict(axis) for axis in MEASURE_AXES]),
        (
            "measure_partition_labels",
            [measure_partition_label_to_dict(label) for label in _HELD_LABELS],
        ),
        ("measure_nouns", [measure_partition_label_to_dict(noun) for noun in MEASURE_NOUNS]),
    ],
)
def test_the_fixture_measure_blocks_are_the_declarations(block: str, declared: list[dict]):
    assert _DOCUMENT[block] == declared


def test_each_fixture_code_row_holds_its_declared_also_called_names():
    assert {row["dcid"]: row["also_called"] for row in _DOCUMENT["codes"]} == {
        row["dcid"]: list(CODE_ALSO_CALLED.get(row["dcid"], ())) for row in _DOCUMENT["codes"]
    }
