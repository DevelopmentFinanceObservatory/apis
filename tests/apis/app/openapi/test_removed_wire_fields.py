"""No served contract document names a removed field. `trace.resolved_stat_vars` and
`applied_window` stay in the Datasets manifest, so those are checked on Search's trace alone.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from dfo_apis.app import all_surfaces
from dfo_apis.search.models.capability_schema import schema_payload
from dfo_data_tools.platform.web.app import create_app

_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)

_REMOVED_EVERYWHERE = frozenset(
    {
        "resolved_stat_var_dcids",
        "elected_stat_vars",
        "base_spec_id",
        "base_identity",
        "resolved_stat_vars_truncated",
        "resolved_stat_vars_max",
        "pipeline_trace",
        "n_recalled",
        "unit_lexicon_version",
        "declaration_version",
        "date_source",
        "restatement_reason",
        "measure_label_named_values",
        "unit_alternatives_truncated",
        "include_sentence",
    }
)
# Removed from one Search model; other models still use the name.
_REMOVED_FROM_MODEL = {
    "ResolvedStatVars": frozenset({"items", "truncated"}),
    "ResolutionTrace": frozenset({"resolved_stat_vars", "applied_window"}),
    "ResolveOptions": frozenset({"max_candidates"}),
    "RelatedMeasure": frozenset({"label"}),
}


def _documents() -> dict[str, Mapping[str, Any]]:
    for var in _GRAPH_ENV_VARS:
        os.environ.pop(var, None)
    return {
        "openapi": create_app(all_surfaces()).openapi(),
        "search_schema": schema_payload(),
    }


def _models(node: object, name: str = "") -> Iterator[tuple[str, frozenset[str]]]:
    if isinstance(node, Mapping):
        properties = node.get("properties")
        if isinstance(properties, Mapping):
            yield name, frozenset(properties)
        for key, child in node.items():
            if key in ("schemas", "$defs") and isinstance(child, Mapping):
                for model, schema in child.items():
                    yield from _models(schema, model)
            else:
                yield from _models(child, name)
    elif isinstance(node, list):
        for child in node:
            yield from _models(child, name)


@pytest.fixture(scope="module")
def documents() -> dict[str, Mapping[str, Any]]:
    return _documents()


@pytest.mark.parametrize("document", ["openapi", "search_schema"])
def test_no_model_names_a_removed_field(documents, document):
    found = {
        (model, field)
        for model, fields in _models(documents[document])
        for field in fields & _REMOVED_EVERYWHERE
    }
    assert found == set()


def _assert_search_model_fields(document):
    models = dict(_models(document))
    assert "ResolvedStatVar" not in models
    held = {model: models[model] & removed for model, removed in _REMOVED_FROM_MODEL.items()}
    assert held == dict.fromkeys(_REMOVED_FROM_MODEL, frozenset())
    assert {"served_count", "data_date_range"} <= models["ResolvedStatVars"]
    assert {"stat_var", "definition"} <= models["RelatedMeasure"]
    assert {"include_observations", "include_option_coverage"} <= models["ResolveOptions"]


def test_the_search_models_drop_their_removed_fields(documents):
    _assert_search_model_fields(documents["search_schema"])
