"""Serialization tests distinguish meaningful nulls from absent optional fields.

Unconfirmed option coverage is omitted when unrequested; assertions inspect the serialized
payloads.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.options import (
    EntityOptions,
    SlotOption,
)
from dfo_apis.search.models.terms.grammar import (
    SlotValue,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_entity_options_coverage_omitted_on_buffered_when_never_probed():
    """Direct serialization covers omission because the fixture has no unconfirmed donor option."""
    eo = EntityOptions(
        entity_ref="country/FRA",
        role="origin",
        options=[SlotOption(value=SlotValue(value_kind="entity"))],
        truncated=False,
        source="observed",
    )
    dumped = eo.model_dump(mode="json", exclude_none=True)
    assert dumped["options"]  # sanity: candidates exist
    assert not any("coverage" in o for o in dumped["options"])


def test_slot_option_coverage_omitted_when_never_probed():
    opt = SlotOption(value=SlotValue(value_kind="literal", literal="foo"), coverage=None)
    assert (
        opt.model_dump_json(exclude_none=True)
        == '{"value":{"value_kind":"literal","literal":"foo"}}'
    )
