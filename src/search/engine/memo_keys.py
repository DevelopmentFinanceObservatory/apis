"""Content keys shared by Search instances across image and release changes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import rfc8785

from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from search.engine import config
from search.engine.response_cache_keys import normalise_query
from search.engine.studio_router import ROUTER_QUESTIONS
from search.observations import observation_settings
from search.scope_window import scope_window_settings

# Increase when answer semantics change or to invalidate every stored answer and reading.
ANSWER_VERSION = 1
# Checked against generated prompts and schemas by test_answer_version.py.
ANSWER_CONTRACT_SHA256 = "a1727467da13e420e1479c776c87f785156eb748e0395c9b9effb9ab4971e4a6"

# scope_document already includes the resolved binder and model names, thresholds,
# effective response options and the conversion catalogue's content digest.
_LOCAL_STAMPS = frozenset({"build_commit", "today", "seed", "graph_generation", "coverage_stamp"})
_INTERPRETATION_SETTINGS = {
    "llm_thinking_level",
    "bind_top_k",
    "resolve_target",
    "detect_k",
    "un_on_first_menu",
    "unknown_score_threshold",
    "un_unknown_score_threshold",
    "relevance_threshold",
    "weak_score_threshold",
    "acronym_canonicalize",
    "recall_score_floor",
    "max_variables",
    "max_entities",
    "max_entity_occurrences",
    "max_options",
    "max_dropped_qualifiers",
    "max_dropped_qualifier_length",
    "max_child_places",
    "topic_expand_margin",
    "topic_expand_max_depth",
    "topic_expand_max_members",
    "topic_expand_max_roots",
    "unit_default_currency",
    "region_max_members",
    "obs_preview_max_rows",
    "sdmx_max_rows",
    "sdmx_max_bytes",
}


def memo_scope(scope: dict, *, route: bool) -> dict | None:
    """Capture the bound views once, before a release or catalogue swap can intervene.

    Release.content_key hashes the code and measure indexes, coverage, entities and
    origin view inputs. It falls back to a release id for unkeyed views. Skip the
    durable memo in that case. The separate origin catalogue can rebuild identical
    tables under a new build id, so use its verified file digests where available.
    """
    release = bound_release_or_none()
    if release is None or release.unkeyed or not release.inputs:
        return None
    document = {key: value for key, value in scope.items() if key not in _LOCAL_STAMPS}
    catalogue = current_catalogue()
    if isinstance(catalogue, CatalogueSnapshot) and catalogue.manifest.file_sha256:
        document["origin_catalogue"] = {
            "files": dict(catalogue.manifest.file_sha256),
            "registry": catalogue.manifest.registry_hash,
            "walk_current": catalogue.walk_current(),
        }
    return {
        **document,
        "router_available": bool(
            scope.get("studio_routing") and config.settings().jev_api_key.get_secret_value()
        ),
        "router_model": ROUTER_QUESTIONS.model if scope.get("studio_routing") else None,
        "release_content": release.content_key,
        "answer_version": ANSWER_VERSION,
        "route": route,
        "settings": config.settings().model_dump(mode="json", include=_INTERPRETATION_SETTINGS),
        "observations": observation_settings().model_dump(mode="json"),
        "window": scope_window_settings().model_dump(mode="json"),
    }


def memo_key(
    *,
    scope: dict,
    query: str,
    provider_versions: Mapping[str, str],
    as_of: str | None,
    reading: str | None = None,
) -> str:
    """Key a complete answer or one reading, dated only when a day is supplied."""
    document = {
        "scope": scope,
        "query": normalise_query(query),
        "provider_versions": dict(provider_versions),
        "as_of": as_of,
        "reading": reading,
    }
    return hashlib.sha256(rfc8785.dumps(document)).hexdigest()
