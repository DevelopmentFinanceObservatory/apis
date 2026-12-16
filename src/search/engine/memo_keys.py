"""Content keys shared by Search instances across image and release changes."""

from __future__ import annotations

import hashlib
import logging
from functools import cache
from pathlib import Path

import dfo_data_tools
from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.reading.model_reads.studio_router import ROUTER_QUESTIONS
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients.llm_clients import STAGE_THINKING_LEVELS
from dfo_apis.search.runtime.durable_memo import memo_key as memo_key
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_apis.stores.specs.runtime import mint_version, rules_digest
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot

# Increase when answer semantics change or to invalidate every stored answer and reading.
ANSWER_VERSION = 1
# Checked against generated prompts and schemas by test_answer_version.py.
ANSWER_CONTRACT_SHA256 = "dded0f338daf18f57da688781f661592051c3a67a81a4ec203de98702f8a7d99"

# scope_document already includes the resolved binder and model names, thresholds,
# effective response options and the conversion catalogue's content digest.
_LOCAL_STAMPS = frozenset({"build_commit", "today", "seed", "coverage_stamp"})
_INTERPRETATION_SETTINGS = {
    "llm_thinking_level",
    "graph_base",
    "un_graph_base_url",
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


def _source_digest(roots: tuple[Path, ...]) -> str:
    """Hash installed answer code, independent of checkout path and image id."""
    digest = hashlib.sha256()
    for root in roots:
        files = sorted(p for p in root.rglob("*") if p.suffix in {".py", ".json", ".toml"})
        if not files:
            raise OSError(f"Missing answer sources under {root}")
        for path in files:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@cache
def engine_digest() -> str | None:
    """Compute once at startup, including post-processing and shared data readers."""
    try:
        return _source_digest(
            (
                Path(__file__).parent,
                Path(config.__file__).parents[1],
                Path(dfo_data_tools.__file__).parent,
            )
        )
    except OSError:
        logging.getLogger(__name__).warning("Cannot identify answer code, disabling durable reuse")
        return None


def memo_scope(scope: dict, *, route: bool) -> dict | None:
    """Capture the bound views once, before a release or catalogue swap can intervene.

    Release.content_key hashes the code and measure indexes, coverage, entities and
    origin view inputs. It falls back to a release id for unkeyed views. Skip the
    durable memo in that case. The separate origin catalogue can rebuild identical
    tables under a new build id, so use its verified file digests where available.
    """
    release = bound_release_or_none()
    engine = engine_digest()
    if release is None or release.unkeyed or not release.inputs or engine is None:
        return None
    # A floating provider alias cannot identify a model across deployments.
    router = ROUTER_QUESTIONS.model if scope.get("studio_routing") else None
    models = (scope["model"], scope["engine_model"], scope["move_decision_model"], router)
    if any(
        model and model.rsplit("/", 1)[-1].lower().split("-")[-1] == "latest" for model in models
    ):
        return None
    document = {key: value for key, value in scope.items() if key not in _LOCAL_STAMPS}
    if mint_version() == 2:
        document["identity"] = {"version": 2, "rules": rules_digest()}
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
        "router_model": router,
        # View inputs exclude live observation values. Keep the serving token
        # separate from the catalogue build id (already keyed by content above).
        "graph_generation": scope["graph_generation"].partition("@")[0],
        "import_execution": release.manifest.import_execution_id,
        "clock_year": scope["today"][:4],
        "release_content": release.content_key,
        "answer_version": ANSWER_VERSION,
        "engine_digest": engine,
        "stage_thinking_levels": dict(STAGE_THINKING_LEVELS),
        "route": route,
        "settings": config.settings().model_dump(mode="json", include=_INTERPRETATION_SETTINGS),
        "observations": observation_settings().model_dump(mode="json"),
        "window": scope_window_settings().model_dump(mode="json"),
    }
