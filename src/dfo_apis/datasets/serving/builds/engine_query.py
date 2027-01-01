"""The query a version build hands the legacy build core.

A version 1 definition is the query. A version 2 definition is translated into a version 1 shaped
identity under the version 2 id, so the `cv_` and every `/v2` body keep that id. The v1 manifest
records the translated query, which its v1 readers parse. The translated identity is never hashed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from dfo_spec_kit.identity import IdentityError

from dfo_analysis_engine.run.anchor import MAX_NAMED
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.facets.candidates import SUBJECT_ROLE_ONLY
from dfo_data_tools.materialise.run.request import MaterialisationRequest

__all__ = [
    "DefinitionNotBuildable",
    "definition_to_build",
    "scope_to_family",
    "sharing_years",
]


class DefinitionNotBuildable(Exception):
    """A version 2 definition the build core cannot build as written."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def definition_to_build(stored: StoredDefinition) -> StoredDefinition:
    """The definition the build core reads for `stored`, with the same id.

    Raises:
        DefinitionNotBuildable: a version 2 `stored` whose registry form is its public
            document, or whose family the working taxonomy does not state.
    """
    if stored.identity_version != "2":
        return stored
    identity = stored.identity
    shape = identity.get("shape")
    if not isinstance(shape, Mapping) or "kind" not in shape:
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} uses inputs and steps, a role other than provider and "
            "recipient, or a null provenance, which versions cannot build yet."
        )
    query = _plan(stored).query
    return replace(stored, identity=query.document)


def _plan(stored: StoredDefinition) -> DefinitionPlan:
    try:
        return definition_plan(stored.identity)
    except IdentityError as exc:
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} cannot be read as a member query: {exc}"
        ) from exc


def scope_to_family(
    stored: StoredDefinition, requests: Sequence[MaterialisationRequest]
) -> Sequence[MaterialisationRequest]:
    """`requests` limited to the datasets the definition plan of `stored` admits. A member read from
    the graph names no dataset, so it gets a facet filter instead, which keeps the build from
    reading a facet outside the plan.

    Raises:
        DefinitionNotBuildable: an elected dataset is outside the plan, or the working
            taxonomy does not state the family.
    """
    if stored.identity_version != "2" or stored.identity.get("family") is None:
        return requests
    plan = _plan(stored)
    scoped: list[MaterialisationRequest] = []
    for request in requests:
        if request.dataset is not None:
            if not plan.admits_dataset(request.dataset.provenance):
                raise DefinitionNotBuildable(
                    f"Dataset {stored.spec_id} states family {stored.identity['family']}, and "
                    f"its members resolve from {request.dataset.provenance}, outside that family."
                )
            scoped.append(request)
        elif plan.scopes_facets:
            scoped.append(
                replace(request, candidate_filter=_within(plan, request.candidate_filter))
            )
        else:
            scoped.append(request)
    return scoped


def sharing_years(
    stored: StoredDefinition, requests: Sequence[MaterialisationRequest]
) -> Sequence[MaterialisationRequest]:
    """`requests` with each latest-year read of a list of 2 to `MAX_NAMED` places reading the year
    they share.
    """
    if stored.identity_version != "2":
        return requests
    return [
        replace(request, window=replace(request.window, shared=True))
        if request.window.kind == "latest"
        and request.declared_roles == SUBJECT_ROLE_ONLY
        and isinstance(places := request.role_bindings.get("observationAbout"), list | tuple)
        and 1 < len(set(places)) <= MAX_NAMED
        else request
        for request in requests
    ]


def _within(
    plan: DefinitionPlan, candidate_filter: Callable[[Facet], bool] | None
) -> Callable[[Facet], bool]:
    def admits(facet: Facet) -> bool:
        return plan.admits_facet(facet.provenance_id) and (
            candidate_filter is None or candidate_filter(facet)
        )

    return admits
