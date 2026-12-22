"""What a `/v2` answer serves of the engine's warnings.

An answer serves an engine warning only when the contract declares its code in
`x-warning-codes` (`contract.warning_codes`), and with only the params the contract declares for
that code (`params`). `DROPPED` names each engine code the answer leaves out on purpose, with
the reason. A code is there only when the answer states the same fact another way in every case,
when the warning says nothing about the data the answer serves, or when no `/v2` answer can have
it. A code in neither is left out and logs one line naming it, so a new engine code reaches no
caller before the contract declares it or `DROPPED` names it.

A warning's `detail` is the engine's message, except for a code whose message names builds and
ingestion runs of DFO's own indexes, whose detail is a fixed sentence (`PUBLIC_DETAIL`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_apis.v2 import contract

logger = logging.getLogger(__name__)

NOT_EMITTED = "The engine registers the code and no engine path emits a warning with it."
_SCOPE_STATED = (
    "The part's sentence, scope tokens and assumptions state the places, entities and years it "
    "covers, and which of them the request left unnamed."
)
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
_NO_CANDIDATE_SET = "A /v2 request posts no candidate set, so no /v2 answer has it."

DROPPED: Mapping[str, str] = {
    "candidates_collapsed_definite": _NO_CANDIDATE_SET,
    "candidates_collapsed_no_data": _NO_CANDIDATE_SET,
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
    "part_restated": NOT_EMITTED,
    "place_constraint_seam_off": "The part's names state the role each entity is read on.",
    "place_scope_defaulted": _SCOPE_STATED,
    "redundant_binding_dropped": NOT_EMITTED,
    "role_scope_defaulted": _SCOPE_STATED,
    "skills_index_incomplete": _GUIDES,
    "skills_index_unavailable": _GUIDES,
    "skills_not_matchable": "The part is refused and has no dataset, so no guide applies to it.",
    "stated_choice_not_applied": "The part's departure of the same code states it.",
    "time_window_defaulted": _SCOPE_STATED,
}
"""Each engine warning code an answer leaves out on purpose, with the reason."""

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
"""The detail of each declared code whose engine message names builds, content hashes or
ingestion runs."""


def served(code: object) -> bool:
    """Whether an answer serves an engine warning with `code`: whether the contract declares
    it (`contract.warning_codes`). A code the contract does not declare and `DROPPED` does not
    name logs one line naming it."""
    if code in contract.warning_codes():
        return True
    if code not in DROPPED:
        logger.warning("v2 answer leaves out undeclared warning code %r", code)
    return False


def detail(warning: Mapping[str, Any]) -> str | None:
    """The detail the served engine `warning` has: its message, or for a code in
    `PUBLIC_DETAIL` that fixed sentence, with the message kept in one log line."""
    code, message = warning.get("code"), warning.get("message")
    public = PUBLIC_DETAIL.get(code) if isinstance(code, str) else None
    if public is None:
        return message
    logger.info("v2 answer states %s in public words for: %s", code, message)
    return public


def params(warning: Mapping[str, Any]) -> dict[str, Any] | None:
    """The params the served engine `warning` has: those the contract declares for its code
    (`contract.warning_params`), or None when it has none. The others are left out with one log
    line naming them."""
    code, stated = warning["code"], warning.get("params") or {}
    declared = contract.warning_params()[code]
    if undeclared := sorted(stated.keys() - declared):
        logger.warning("v2 answer leaves out undeclared params %s of warning %s", undeclared, code)
    return {name: value for name, value in stated.items() if name in declared} or None


__all__ = ["DROPPED", "NOT_EMITTED", "PUBLIC_DETAIL", "detail", "params", "served"]
