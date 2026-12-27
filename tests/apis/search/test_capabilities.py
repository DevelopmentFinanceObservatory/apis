"""Tests that published capabilities, version stamps, and door liveness match runtime behaviour.
Code routes must resolve every registered code.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import get_args

import pytest

from dfo_apis.search.models import capability_schema as schema
from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION, Axis, FacetAxis
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.config import (
    SEARCH_MAX_CODE_PARTS,
    SEARCH_MAX_ENTITY_TEXT_CHARS,
    SEARCH_MAX_PART_ENTITIES,
    SEARCH_MAX_PARTS,
    SEARCH_MAX_ROLE_TEXT_CHARS,
    SEARCH_MAX_SOURCE_TEXT_CHARS,
    SEARCH_MAX_STATED_SCOPE_TEXTS,
    SEARCH_MAX_TIME_TEXT_CHARS,
    SEARCH_MAX_UNIT_TEXT_CHARS,
    SEARCH_MAX_VARIABLE_TEXT_CHARS,
    settings,
)
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.runtime.build import build_commit
from search.engine.capabilities import build_capabilities

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.fixture
def capabilities_body() -> dict:
    return build_capabilities().model_dump(mode="json")


class TestCapabilitiesShape:
    def test_capability_version_distinct_from_schema_version(self, capabilities_body):
        # Distinct from schema_version's bare "1"/"1.0" literal.
        assert capabilities_body["capability_version"] != SCHEMA_VERSION
        assert capabilities_body["capability_version"] == settings().capability_version

    def test_build(self, capabilities_body):
        assert capabilities_body["build"] == build_commit()

    def test_axes_match_the_contract_frozen_enum(self, capabilities_body):
        assert sorted(capabilities_body["axes"]) == sorted(get_args(Axis))

    def test_facet_axes_match_facet_axis_vocabulary_and_are_sorted(self, capabilities_body):
        assert capabilities_body["facet_axes"] == sorted(get_args(FacetAxis))

    def test_recipe_classes_lists_the_conversion_recipe_members(self, capabilities_body):
        # Sourced from dfo_data_tools.materialise.rates.recipe_bodies.RECIPE_CLASSES, the sorted
        # keys of the deployed recipe bodies.
        assert capabilities_body["recipe_classes"] == [
            "ConversionRecipeDAC",
            "ConversionRecipeIDS",
            "ConversionRecipeIMF",
        ]

    def test_doors_cover_every_resolve_door_plus_options(self, capabilities_body):
        doors = {d["name"]: d["live"] for d in capabilities_body["doors"]}
        assert doors == {
            "raw_text": True,
            "parsed": True,
            "dataset_resubmit": True,
            "options": True,
            "stated_scope": True,
        }

    def test_default_policies_reflect_pac_default(self, capabilities_body):
        policies = {p["name"]: p for p in capabilities_body["default_policies"]}
        assert policies["place_as_constraint"]["live"] is True
        assert policies["place_as_constraint"]["default"] == settings().seam_default
        # Unit completion declares every member: the configured currency,
        # current prices, and the conversion tables' base year.
        for name in ("unit_currency", "unit_prices", "unit_base_year"):
            assert policies[name]["live"] is True


class TestCodeIndexStamp:
    """The published `dfo_data_tools.indexes.code_index` field must match the process-wide
    `CodeIndex` singleton, not a hand-copied value."""

    def test_code_index_matches_the_loaded_index(self, capabilities_body):
        stamp = get_index().stamp
        code_index = capabilities_body["code_index"]
        assert code_index["content_hash"] == stamp.content_hash
        assert code_index["exported_at"] == current_release().exported_at
        assert code_index["code_counts"] == dict(stamp.code_counts)


class TestPublishedCapsEqualEnforcedValues:
    """Published caps must equal the SAME constants the engine enforces --
    not a hand-copied list. Compares the wire body directly against the
    config constants the engine actually reads.
    """

    def test_caps_equal_config_constants(self, capabilities_body):
        caps = capabilities_body["caps"]
        assert caps["max_query_chars"] == settings().max_query_chars
        assert caps["max_candidates"] == settings().max_candidates
        assert caps["max_variables"] == settings().max_variables
        assert caps["obs_preview_points"] == observation_settings().obs_preview_points
        assert caps["obs_inline_max"] == observation_settings().obs_inline_max
        assert caps["role_bulk_rank_max_rows"] == observation_settings().role_bulk_rank_max_rows
        assert caps["max_options"] == settings().max_options
        assert caps["max_stated_scope_texts"] == SEARCH_MAX_STATED_SCOPE_TEXTS
        assert caps["max_stated_scope_text_chars"] == settings().max_query_chars
        assert caps["max_parts"] == SEARCH_MAX_PARTS
        assert caps["max_code_parts"] == SEARCH_MAX_CODE_PARTS
        assert caps["max_entities"] == settings().max_entities
        assert caps["max_part_entities"] == SEARCH_MAX_PART_ENTITIES
        assert caps["max_variable_text_chars"] == SEARCH_MAX_VARIABLE_TEXT_CHARS
        assert caps["max_entry_variable_text_chars"] == settings().max_query_chars
        assert caps["max_entity_text_chars"] == SEARCH_MAX_ENTITY_TEXT_CHARS
        assert caps["max_role_text_chars"] == SEARCH_MAX_ROLE_TEXT_CHARS
        assert caps["max_time_text_chars"] == SEARCH_MAX_TIME_TEXT_CHARS
        assert caps["max_unit_text_chars"] == SEARCH_MAX_UNIT_TEXT_CHARS
        assert caps["max_source_text_chars"] == SEARCH_MAX_SOURCE_TEXT_CHARS
        assert caps["region_max_members"] == settings().region_max_members
        assert caps["scope_min_year"] == scope_window_settings().scope_min_year
        assert caps["scope_max_window_years"] == scope_window_settings().scope_max_window_years

    def test_max_parts_is_distinct_from_max_variables(self, capabilities_body):
        # raw_text clamps an over-limit extraction (variables_clamped) and keeps
        # resolving; parsed refuses request_invalid on an over-limit parts list.
        # The two caps happen to start at the same number but must be able to
        # move independently, so they are published as two separate fields.
        caps = capabilities_body["caps"]
        assert caps["max_parts"] == SEARCH_MAX_PARTS
        assert caps["max_variables"] == settings().max_variables


def _renamed_ref_key(document: dict) -> None:
    graph_ref = document["response"]["$defs"]["GraphRef"]
    graph_ref["properties"] = {
        ("dcid" if key == "ref" else key): value for key, value in graph_ref["properties"].items()
    }
    graph_ref["required"] = ["dcid" if key == "ref" else key for key in graph_ref["required"]]


def _retyped_label(document: dict) -> None:
    document["response"]["$defs"]["GraphRef"]["properties"]["label"]["type"] = "integer"


def _reworded_description(document: dict) -> None:
    document["response"]["$defs"]["GraphRef"]["properties"]["label"]["description"] = "reworded"


_UNREADABLE_INDEX_PROBE = """
import dfo_data_tools.indexes.code_index.exchange.loader as loader

def unreadable(payload, **kwargs):
    raise RuntimeError("a code index was parsed")

loader.parse_index = unreadable
import dfo_apis.search.runtime.config as config
print("imported")
config.settings().capability_version
print("computed")
"""


def test_the_capability_token_reads_no_code_index():
    """The token hashes the served schema, whose datasets come from the declarations, so
    importing the config and computing the token read no code index. Parsing a code index
    raises in the probe, and no release is bound for `get_index()` to read."""
    result = subprocess.run(
        [sys.executable, "-c", _UNREADABLE_INDEX_PROBE],
        capture_output=True,
        text=True,
        env={**os.environ, "SEARCH_GRAPH_BASE": "https://graph.invalid/core/api"},
        check=False,
    )

    assert result.stdout.split() == ["imported", "computed"], result.stderr


class TestCapabilityVersionPerturbation:
    """A cap change must actually rotate capability_version -- not just be
    declared in CapabilityCaps. Proven by perturbing one of the parsed-door
    cap constants and recomputing the version function directly, rather than
    by auditing what the hash claims to cover.
    """

    @pytest.mark.parametrize(
        ("edit", "moves"),
        [
            pytest.param(_renamed_ref_key, True, id="renamed-field"),
            pytest.param(_retyped_label, True, id="retyped-field"),
            pytest.param(_reworded_description, False, id="reworded-description"),
        ],
    )
    def test_a_served_schema_change_moves_the_capability_version(self, monkeypatch, edit, moves):
        original = config.settings()._compute_capability_version()
        served = schema.schema_payload

        def edited() -> dict:
            document = served()
            edit(document)
            return document

        monkeypatch.setattr(schema, "schema_payload", edited)
        assert (config.settings()._compute_capability_version() != original) is moves

    def test_changing_a_new_cap_moves_the_capability_version(self, monkeypatch):
        original = config.settings()._compute_capability_version()
        monkeypatch.setattr(config, "SEARCH_MAX_PARTS", config.SEARCH_MAX_PARTS + 1)
        perturbed = config.settings()._compute_capability_version()
        assert perturbed != original

    def test_changing_each_new_cap_moves_the_capability_version(self, monkeypatch):
        # Every one of the nine parsed-door caps must individually be wired
        # into the hash -- not just the one spot-checked above. Fixed
        # constants, patched directly on the config module (SearchSettings'
        # own _capability_version_payload reads them as module globals, not
        # instance fields).
        new_cap_names = [
            "SEARCH_MAX_PARTS",
            "SEARCH_MAX_CODE_PARTS",
            "SEARCH_MAX_PART_ENTITIES",
            "SEARCH_MAX_VARIABLE_TEXT_CHARS",
            "SEARCH_MAX_ENTITY_TEXT_CHARS",
            "SEARCH_MAX_ROLE_TEXT_CHARS",
            "SEARCH_MAX_TIME_TEXT_CHARS",
            "SEARCH_MAX_UNIT_TEXT_CHARS",
            "SEARCH_MAX_SOURCE_TEXT_CHARS",
        ]
        baseline = config.settings()._compute_capability_version()
        for name in new_cap_names:
            with monkeypatch.context() as m:
                m.setattr(config, name, getattr(config, name) + 1)
                perturbed = config.settings()._compute_capability_version()
            assert perturbed != baseline, f"{name} is not wired into the capability_version hash"

    def test_changing_each_role_scope_cap_moves_the_capability_version(self):
        # The role-scope discovery caps must each be individually wired
        # into the hash too, the same as the parsed-door caps above.
        # region_max_members is a SearchSettings field, perturbed on a model_copy;
        # the scope window's are ScopeWindowSettings fields, installed by the fixture.
        base = config.settings()
        baseline = base._compute_capability_version()
        perturbed_settings = base.model_copy(
            update={"region_max_members": base.region_max_members + 1}
        )
        assert perturbed_settings._compute_capability_version() != baseline

    def test_changing_max_entities_moves_the_capability_version(self):
        base = config.settings()
        perturbed = base.model_copy(update={"max_entities": base.max_entities + 1})
        assert perturbed._compute_capability_version() != base._compute_capability_version()

    @pytest.mark.parametrize("cap", ["scope_min_year", "scope_max_window_years"])
    def test_changing_a_scope_window_cap_moves_the_capability_version(self, search_settings, cap):
        original = config.settings().capability_version
        search_settings(**{cap: getattr(scope_window_settings(), cap) + 1})
        assert config.settings().capability_version != original

    @pytest.mark.parametrize("cap", ["obs_inline_max", "role_bulk_rank_max_rows"])
    def test_changing_an_observation_cap_moves_the_capability_version(self, search_settings, cap):
        original = config.settings().capability_version
        search_settings(**{cap: getattr(observation_settings(), cap) + 1})
        assert config.settings().capability_version != original

    def test_changing_the_unit_ref_source_marker_moves_the_capability_version(self, monkeypatch):
        # The unit-ref answer is a graph read
        # (dfo_apis.search.retrieval.units.unit_refs, EngineGraphClient.currency_units()) that
        # cannot run at import time, so it cannot be hashed directly -- see
        # config.py's own comment on SEARCH_UNIT_REF_SOURCE. These two fixed
        # markers stand in for it and must each individually be wired into
        # the hash, the same as the parsed-door/role-scope caps above.
        original = config.settings()._compute_capability_version()
        monkeypatch.setattr(config, "SEARCH_UNIT_REF_SOURCE", "graph:currency_units_v2")
        perturbed = config.settings()._compute_capability_version()
        assert perturbed != original

        monkeypatch.undo()
        restored = config.settings()._compute_capability_version()
        assert restored == original

    def test_changing_the_unit_ref_prices_vocabulary_moves_the_capability_version(
        self, monkeypatch
    ):
        original = config.settings()._compute_capability_version()
        monkeypatch.setattr(config, "SEARCH_UNIT_REF_PRICES_VOCABULARY", ("current", "constant"))
        perturbed = config.settings()._compute_capability_version()
        assert perturbed != original

        monkeypatch.undo()
        restored = config.settings()._compute_capability_version()
        assert restored == original

    def test_changing_the_recipe_classes_moves_the_capability_version(self, monkeypatch):
        original = config.settings()._compute_capability_version()
        monkeypatch.setattr(config, "SEARCH_RECIPE_CLASSES", ("ConversionRecipeDAC",))
        perturbed = config.settings()._compute_capability_version()
        assert perturbed != original

        monkeypatch.undo()
        restored = config.settings()._compute_capability_version()
        assert restored == original
