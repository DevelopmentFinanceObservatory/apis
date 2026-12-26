"""The query a version build hands the legacy build core, and the checks that make it the
definition's.

A version 1 definition is the query (`legacy_build_definition` returns it unchanged). A version
2 definition is read through its definition plan
(`stores.specs.definition_plan.definition_plan`), the plan its describe reads too, whose query
`legacy_member_document` translates once: the
family's fixed bindings become value slots, every family property the definition omits becomes
an unbound slot, `absent` slots are dropped and `family` and `party_totals` are removed. The
result is a version 1 shaped identity under the version 2 id, so the build core reads the
members version 1 reads (`identities.adapter.require_legacy_data_path` lets it through) while
the `cv_` and every `/v2` body keep the version 2 id. The v1 manifest of the version records
the translated query under the version 2 id, since its v1 readers (`totals_axes`, the output
options, the xlsx split) parse that form; the public definition is read by id from the
registry. The translated identity is never hashed.

A definition stating `party_totals: left_out` reads the same query: the build cuts the group
totals out of its frame after materialisation (`build.leave_party_totals_out`).

A version 2 definition the translation cannot express refuses with `DefinitionNotBuildable`:
one whose registry form is its public document (`registry_projection` keeps `inputs`, `steps`,
an open role beyond provider and recipient, or a null provenance facet public), and one whose
family the working taxonomy does not state. After member resolution, `scope_to_family` refuses
a build whose members the build core elected from a dataset its definition plan does not admit.
The admitted datasets are the family's datasets and the component datasets of a declared composite the definition pins.
`scope_to_family` also limits every member read from the graph, which elects no dataset before facet selection, to
facets of those datasets.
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
    "legacy_build_definition",
    "scope_to_family",
    "sharing_years",
]


class DefinitionNotBuildable(Exception):
    """A version 2 definition the build core cannot build as written. `/v2` answers it with
    `doors.worker.v2_jobs.not_buildable_problem`."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def legacy_build_definition(stored: StoredDefinition) -> StoredDefinition:
    """The definition the build core reads for `stored`: `stored` itself at version 1, else a
    copy whose identity is the translated query (`legacy_member_document`), with the same id.

    Raises:
        DefinitionNotBuildable: `stored` is a version 2 definition whose registry form is its
            public document, or one whose family the working taxonomy does not state.
    """
    if stored.identity_version != "2":
        return stored
    identity = stored.identity
    shape = identity.get("shape")
    if not isinstance(shape, Mapping) or "kind" not in shape:
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} uses inputs and steps, an open role other than provider "
            "and recipient, or a null provenance, which versions cannot build yet."
        )
    query = _plan(stored).query
    return replace(stored, identity=query)


def _plan(stored: StoredDefinition) -> DefinitionPlan:
    """The definition plan of `stored` (`definition_plan.definition_plan`).

    Raises:
        DefinitionNotBuildable: the working taxonomy states no family `stored` names, or
            `stored` cannot be read as a member query.
    """
    try:
        return definition_plan(stored.identity)
    except IdentityError as exc:
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} cannot be read as a member query: {exc}"
        ) from exc


def scope_to_family(
    stored: StoredDefinition, requests: Sequence[MaterialisationRequest]
) -> Sequence[MaterialisationRequest]:
    """`requests`, the resolved members of a version 2 build of `stored`, reading only
    the datasets its definition plan admits (`definition_plan.DefinitionPlan`): the family's
    datasets, and the component datasets of a declared composite the definition pins.

    A member the code index resolved names its elected dataset
    (`MaterialisationRequest.dataset`), which the plan must admit
    (`DefinitionPlan.admits_dataset`). A member read from the graph names none: its dataset is
    the provenance of the facet selection elects. Every such member of a family with datasets
    gets a facet filter admitting only the facets the plan admits (`DefinitionPlan.admits_facet`),
    so the build reads no facet outside the plan. A family with no datasets admits graph
    reads alone. A definition with no family is returned unchanged.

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
    """`requests`, those of a version 2 build of `stored`, each that reads the latest year of a list
    of 2 to `MAX_NAMED` places reading the one they share (`RequestedWindow.shared`)."""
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
    """A facet filter admitting what `candidate_filter` admits, if any, that `plan` admits."""

    def admits(facet: Facet) -> bool:
        return plan.admits_facet(facet.provenance_id) and (
            candidate_filter is None or candidate_filter(facet)
        )

    return admits
