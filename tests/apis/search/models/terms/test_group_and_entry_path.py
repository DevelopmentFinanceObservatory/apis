"""The entity group of a role, and the entry-path vocabulary."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.vocab import EntryPath, Ordering
from search.engine.codes import WARNING_CODES

_AFRICA = {"ref": "africa", "label": "Africa", "entity_type": "Continent"}


class TestEntityGroup:
    def test_a_node_s_type_round_trips_and_a_typeless_group_serves_no_key(self):
        typed = EntityGroup.model_validate(_AFRICA)
        typeless = EntityGroup(label="Baltic states")

        assert typed.model_dump(mode="json", exclude_none=True) == _AFRICA
        assert typeless.entity_type is None
        assert typeless.model_dump(mode="json", exclude_none=True) == {"label": "Baltic states"}

    def test_the_schema_bounds_the_type_as_the_dcid_and_requires_neither(self):
        schema = EntityGroup.model_json_schema()

        properties = schema["properties"]
        assert properties["entity_type"]["anyOf"] == properties["ref"]["anyOf"]
        assert properties["entity_type"]["default"] is None
        assert schema["required"] == ["label"]
        with pytest.raises(ValidationError):
            EntityGroup(label="Africa", entity_type="C" * 1025)


def test_entry_path_is_the_three_served_doors():
    """`raw_text` and `parsed` answer a question, and `dataset_resubmit` a describe."""
    assert set(get_args(EntryPath)) == {
        "raw_text",
        "parsed",
        "dataset_resubmit",
    }


def test_a_candidates_set_has_one_ordering():
    assert set(get_args(Ordering)) == {"intent_rank"}


def test_part_restated_is_registered():
    assert "part_restated" in WARNING_CODES
