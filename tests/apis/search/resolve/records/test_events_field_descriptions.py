"""Ensures event schemas define `variable_index` as the final response parts-list index."""

from __future__ import annotations

import pytest

from dfo_apis.search.resolve.records.events import SentenceEvent, ShapeEvent, StepEvent

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_variable_index_field_descriptions_name_the_parts_list():
    for model in (ShapeEvent, SentenceEvent, StepEvent):
        description = model.model_fields["variable_index"].description or ""
        assert "parts list" in description, (
            f"{model.__name__}.variable_index description does not name the "
            "final response's parts list"
        )
