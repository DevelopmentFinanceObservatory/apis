from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_names_by_axis
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
    logger,
)
from dfo_apis.search.retrieval.materialise.role_resolve import graph_confirm_resolve
from dfo_apis.search.retrieval.materialise.standard import FacetBatch, standard_resolve
from dfo_apis.search.runtime.errors import RoleEntityUnplaced
from dfo_apis.stores.specs.issued import IdentityVersion

if TYPE_CHECKING:
    from dfo_apis.search.families.places.place import ConsultedPresence
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def materialise(
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    entities: Mapping[str, list[str]],
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    date_request: DateRequest | None = None,
    deadline: float | None = None,
    place_dcids: list[str] | None = None,
    default_presence: ConsultedPresence | None = None,
    discover_scope: bool = False,
    open_axes: frozenset[RoleAxis] = frozenset(),
    coverage: CoverageSnapshot,
    facet_batch: FacetBatch | None = None,
    within: Mapping[RoleAxis, frozenset[str]] | None,
) -> Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft:
    """Resolve a shape through the standard or role-bearing path.

    Role-bearing shapes use ``graph_confirm_resolve`` with entities keyed by
    their declared role names. Others use ``standard_resolve``. ``entities`` is the
    shape's binding of the query's places (`region.place_roles.bind_place_roles`).
    An unplaced role entity becomes ``role_incompatible``. Roles absent from this
    deployment's flow-axis vocabulary yield ``role_not_resolved``. An open
    destination, or an unbound origin on an origin-only shape, is discovered
    only when ``discover_scope`` is true. A bound origin with no destination
    remains ``role_not_resolved``.
    ``open_axes`` are the role path's open flow axes, and ``within`` the members an open
    axis is discovered within (`graph_confirm_resolve`).

    Returns a materialised result, surviving candidates, an unsupported-scope
    refusal, or a named no-data outcome. ``coverage`` is the request's snapshot
    and is read only by the role path. ``sdmx`` and ``discover_scope`` are also
    role-path inputs. ``place_dcids``, ``default_presence`` and ``facet_batch`` are used
    only by the standard path, where ``default_presence`` derives a default place scope in
    place of ``place_dcids`` and ``facet_batch`` shares the facet reads of a Spec whose
    place sets are settling (`standard_resolve`).
    """
    if is_role_bearing(shape):
        names = role_names_by_axis(shape)
        subject_dcids = list(entities.get(names.get("destination", ""), ()))
        origin_dcids = list(entities.get(names.get("origin", ""), ()))
        if "destination" not in names and not (discover_scope and "origin" in names):
            logger.warning(
                "materialise: shape %r declares roles %r, none of which this "
                "deployment's axis vocabulary places on a flow axis materialise "
                "can resolve against",
                shape.shape_id,
                shape.declared_roles,
            )
            return NoDataDraft(reason="role_not_resolved")
        try:
            return graph_confirm_resolve(
                shape=shape,
                bindings=bindings,
                subject_dcids=subject_dcids,
                origin_dcids=origin_dcids,
                graph=graph,
                sdmx=sdmx,
                date_request=date_request,
                deadline=deadline,
                discover_scope=discover_scope,
                open_axes=open_axes,
                coverage_snapshot=coverage,
                within=within,
            )
        except RoleEntityUnplaced:
            return NoDataDraft(reason="role_incompatible")
    return standard_resolve(
        identity_version=identity_version,
        shape=shape,
        bindings=bindings,
        entities=entities,
        graph=graph,
        date_request=date_request,
        place_dcids=place_dcids,
        default_presence=default_presence,
        facet_batch=facet_batch,
    )
