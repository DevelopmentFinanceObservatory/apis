"""What a `/v2` answer serves of the engine's warnings.

A warning is served only when the contract declares its code, with only the params declared for it.
A code neither declared nor in `DROPPED` is left out and logged, so a new engine code reaches no
caller before it is decided on.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_apis import contract
from dfo_apis.search.models.parts.warning_codes import STATED_CHOICE_NOT_APPLIED
from dfo_apis.v2.scope_names import public_params

logger = logging.getLogger(__name__)

NOT_EMITTED = "The engine registers the code and no engine path emits a warning with it."
_PREVIEW = (
    "It describes the observations the engine reads ahead of a build. A part's preview is the "
    "latest reading of its one series and is absent without one, and the dataset's rows come "
    "from its version."
)
_OPTIONS = (
    "It reports a read of the options listed beside the answer and says nothing about the data "
    "the answer serves."
)
_GUIDES = "The guides description states that the list can be incomplete."

DROPPED: Mapping[str, str] = {
    "candidates_collapsed_definite": NOT_EMITTED,
    "candidates_collapsed_no_data": NOT_EMITTED,
    "default_not_declared": NOT_EMITTED,
    "degenerate_binding_detected": (
        "The part is refused, and its refusal states that no indicator was matched."
    ),
    "entity_label_unresolved": "The entity's label is its id, which the answer states.",
    "entity_role_disabled": NOT_EMITTED,
    "near_neighbor_ambiguous": NOT_EMITTED,
    "near_neighbor_pool_widened": NOT_EMITTED,
    "observations_bulk_fetch_failed": _PREVIEW,
    "observations_clients_unavailable": NOT_EMITTED,
    "observations_converted_scope_unsupported": _PREVIEW,
    "observations_no_dispatchable_facet": _PREVIEW,
    "observations_no_points": NOT_EMITTED,
    "observations_nothing_to_probe": NOT_EMITTED,
    "observations_omitted": _PREVIEW,
    "observations_preview_too_large": _PREVIEW,
    "observations_probe_failed": _PREVIEW,
    "observations_scope_partial": _PREVIEW,
    "observations_series_truncated": _PREVIEW,
    "observations_timed_out": _PREVIEW,
    "observations_windowed_scope_unsupported": _PREVIEW,
    "option_coverage_probe_failed": _OPTIONS,
    "option_coverage_timed_out": _OPTIONS,
    "organisation_read_as_party": NOT_EMITTED,
    "organisation_read_as_source": NOT_EMITTED,
    "place_constraint_seam_off": "The part's names state the role each entity is read on.",
    "redundant_binding_dropped": NOT_EMITTED,
    "skills_index_incomplete": _GUIDES,
    "skills_index_unavailable": _GUIDES,
    "skills_not_matchable": "The part is refused and has no dataset, so no guide applies to it.",
}
"""Codes left out on purpose, with the reason. One belongs here only when the answer states the same
fact another way in every case, says nothing about the data served, or cannot occur in `/v2`.
"""

PUBLIC_DETAIL: Mapping[str, str] = {
    "artifact_pair_stale": (
        "The indexes this answer was found with were built from different data updates, so it "
        "may miss data added recently."
    ),
    "catalogue_index_drift": (
        "The indexes this answer was found with describe at least one of its variables "
        "differently, so the answer may rest on an outdated description of that variable."
    ),
    "origin_catalogue_stale": (
        "The index of sources this answer was found with is out of date, so the answer may miss "
        "data added recently."
    ),
}
"""The fixed detail of each code whose engine message names builds, content hashes or ingestion
runs.
"""


def served(code: object) -> bool:
    if code in contract.warning_codes():
        return True
    if code not in DROPPED:
        logger.warning("v2 answer leaves out undeclared warning code %r", code)
    return False


def detail(warning: Mapping[str, Any]) -> str | None:
    """The warning's message, or the fixed sentence of a code in `PUBLIC_DETAIL`."""
    code, message = warning.get("code"), warning.get("message")
    public = PUBLIC_DETAIL.get(code) if isinstance(code, str) else None
    if public is None:
        return message
    logger.info("v2 answer states %s in public words for: %s", code, message)
    return public


def params(warning: Mapping[str, Any]) -> dict[str, Any] | None:
    code, stated = warning["code"], warning.get("params") or {}
    declared = contract.warning_params()[code]
    if undeclared := sorted(stated.keys() - declared):
        logger.warning("v2 answer leaves out undeclared params %s of warning %s", undeclared, code)
    found = {name: value for name, value in stated.items() if name in declared}
    if code == STATED_CHOICE_NOT_APPLIED:
        found = public_params(found, "axis", "stated", "served")
    return found or None


__all__ = ["DROPPED", "NOT_EMITTED", "PUBLIC_DETAIL", "detail", "params", "served"]
