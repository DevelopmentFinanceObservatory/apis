"""Map observation entities to declared roles and flatten subject probes."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.families.shape import (
    ShapeDraft,
    entities_by_role,
    is_role_bearing,
    role_names_by_axis,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_PROBE_FAILED
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.render.observations import as_entity_role_key
from dfo_apis.search.runtime.errors import RoleEntityUnplaced

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from search.engine.region.place_context import PlaceContext

logger = logging.getLogger(__name__)


def _observation_entities(
    shape: ShapeDraft,
    *,
    destination_dcids: list[str] | None,
    destination_dcid: str | None,
    origin_dcids: list[str] | None = None,
) -> tuple[dict[str, list[str]], Warning | None]:
    """Build the role-to-entity map the observation probe reads.

    Place lists take precedence over the scalar destination. An unplaced role returns a warning and
    leaves the primary resolve intact.
    """
    subject = destination_dcids or ([destination_dcid] if destination_dcid else [])
    origin = origin_dcids or []
    try:
        if is_role_bearing(shape):
            return (
                entities_by_role(
                    shape=shape,
                    by_axis={
                        "destination": subject,
                        "origin": origin,
                    },
                ),
                None,
            )
        return entities_by_role(shape=shape, subject=subject), None
    except RoleEntityUnplaced:
        logger.warning(
            "observations preview skipped for shape_id=%r: the resolved "
            "entity has no role to bind under",
            shape.shape_id,
        )
        return {}, Warning(
            code=OBSERVATIONS_PROBE_FAILED,
            severity="warn",
            message="observations fetch failed; Spec.resolved.observations was not populated.",
        )


def scope_axis_dcids(
    mat_result: Materialised, member_dcids: list[str] | None
) -> tuple[list[str] | None, list[str] | None]:
    """Route discovered members to `(destination_dcids, origin_dcids)` by scope axis."""
    if mat_result.discovered_scope is not None and mat_result.discovered_scope.axis == "origin":
        return None, member_dcids
    return member_dcids, None


def answer_observation_entities(
    shape: ShapeDraft, mat_result: Materialised, place: PlaceContext
) -> tuple[dict[str, list[str]], Warning | None]:
    destination_dcids, origin_dcids = scope_axis_dcids(mat_result, place.probe_places)
    return _observation_entities(
        shape,
        destination_dcids=destination_dcids,
        destination_dcid=place.roles.obs_destination_dcid,
        origin_dcids=origin_dcids or place.roles.origin_dcids,
    )


def open_role_axis(
    shape: ShapeDraft, resolved_entities: Mapping[str, Sequence[str]]
) -> EntityRoleKey | None:
    """The open flow axis for discovery, preferring destination, or None."""
    if not is_role_bearing(shape):
        return None
    names = role_names_by_axis(shape)
    destination = names.get("destination")
    if destination is not None:
        return as_entity_role_key(destination) if not resolved_entities.get(destination) else None
    origin = names.get("origin")
    if origin is not None:
        return as_entity_role_key(origin) if not resolved_entities.get(origin) else None
    return None


def coverage_probe_role_entities(
    shape: ShapeDraft,
    mat_result: Materialised,
    *,
    destination_dcids: list[str] | None,
    destination_dcid: str | None,
    origin_dcids: list[str] | None,
) -> dict[str, list[str]]:
    """Map each bound role to the entities that slot and facet coverage probes read.

    Destination expansion is suppressed after discovery, to avoid probing scope members.
    """
    _probe_destination_dcids = destination_dcids if mat_result.discovered_scope is None else None
    _probe_entities, _ = _observation_entities(
        shape,
        destination_dcids=_probe_destination_dcids,
        destination_dcid=destination_dcid,
        origin_dcids=origin_dcids,
    )
    return _probe_entities


def _flat_obs_entities(obs_entities: Mapping[str, Sequence[str]]) -> list[str]:
    """Role-bearing maps yield no entity, since a flat probe cannot preserve role pairs."""
    return list(obs_entities.get("observationAbout") or [])
