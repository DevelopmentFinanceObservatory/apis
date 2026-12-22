"""The engine warning codes a `/v2` answer serves.

An answer serves an engine warning only when the contract declares its code in
`x-warning-codes` (`contract.warning_codes`). `DROPPED` names each engine code the answer
leaves out on purpose, with the reason it leaves it out. A code in neither is left out and
logs one line naming it, so a new engine code reaches no caller before the contract
declares it or `DROPPED` names it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from dfo_apis.v2 import contract

logger = logging.getLogger(__name__)

_SCOPE_STATED = (
    "The part's sentence and scope tokens state the places, entities and years it covers."
)
_PREVIEW = (
    "It describes the observations the engine reads ahead of a build. A part's preview is the "
    "latest reading of its one series and is absent without one, and the dataset's rows come "
    "from its version."
)
_INTERNAL = "It reports a read or a setting inside the engine and says nothing about the data."

DROPPED: Mapping[str, str] = {
    "candidates_collapsed_definite": "The part's status states the definite answer.",
    "candidates_collapsed_no_data": "The part's status states no_data.",
    "catalogue_index_drift": (
        "It names two engine indexes that describe a variable differently, and the rows are the "
        "graph's."
    ),
    "default_not_declared": _INTERNAL,
    "degenerate_binding_detected": "The part is refused, and its refusal states why.",
    "elected_shape_no_data": "The part's closest_match departure states a reading shown in place of the measure asked.",
    "entity_label_unresolved": "The entity's label is its id, which the answer states.",
    "entity_role_disabled": _INTERNAL,
    "near_neighbor_ambiguous": "The part's status and candidates state the readings it serves.",
    "near_neighbor_pool_widened": _INTERNAL,
    "observations_bulk_fetch_failed": _PREVIEW,
    "observations_clients_unavailable": _PREVIEW,
    "observations_converted_scope_unsupported": _PREVIEW,
    "observations_no_dispatchable_facet": _PREVIEW,
    "observations_no_matching_source": _PREVIEW,
    "observations_no_points": _PREVIEW,
    "observations_nothing_to_probe": _PREVIEW,
    "observations_omitted": _PREVIEW,
    "observations_preview_too_large": _PREVIEW,
    "observations_probe_failed": _PREVIEW,
    "observations_scope_partial": _PREVIEW,
    "observations_series_truncated": _PREVIEW,
    "observations_timed_out": _PREVIEW,
    "observations_windowed_scope_unsupported": _PREVIEW,
    "option_coverage_probe_failed": _INTERNAL,
    "option_coverage_timed_out": _INTERNAL,
    "organisation_read_as_party": "The part's departure of the same code states it.",
    "organisation_read_as_source": "The part's departure of the same code states it.",
    "origin_catalogue_stale": (
        "It states the age of an engine index, and a version reads its rows from the graph."
    ),
    "part_restated": "The part restates what the caller posted back.",
    "place_constraint_seam_off": _SCOPE_STATED,
    "place_scope_defaulted": _SCOPE_STATED,
    "redundant_binding_dropped": _INTERNAL,
    "retrieval_score_weak": "The answer states a weak match as loose_match.",
    "role_declaration_unverified": _SCOPE_STATED,
    "role_scope_defaulted": _SCOPE_STATED,
    "skills_index_incomplete": "The guides description states that the list can be incomplete.",
    "skills_index_unavailable": "The guides description states that the list can be incomplete.",
    "skills_not_matchable": "The part is refused and has no dataset, so no guide applies to it.",
    "stated_choice_not_applied": "The part's departure of the same code states it.",
    "time_window_defaulted": _SCOPE_STATED,
    "variable_text_entity_like": _SCOPE_STATED,
}
"""Each engine warning code an answer leaves out on purpose, with the reason."""


def served(code: object) -> bool:
    """Whether an answer serves an engine warning with `code`: whether the contract declares
    it (`contract.warning_codes`). A code the contract does not declare and `DROPPED` does not
    name logs one line naming it."""
    if code in contract.warning_codes():
        return True
    if code not in DROPPED:
        logger.warning("v2 answer leaves out undeclared warning code %r", code)
    return False


__all__ = ["DROPPED", "served"]
