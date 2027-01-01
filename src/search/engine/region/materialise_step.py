"""Materialisation call and outcome classification shared by both region doors."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from dfo_apis.search.binding.bind import slot_label
from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.series.facts import read_declared_constraint_properties
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    bound_values_from_bindings,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import FAMILY_TOTAL_ABSENT, MEMBERSHIP_UNVERIFIED
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.vocab import NoDataReason
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.render.phrases.what import breakdown_phrase
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.dispatch import (
    materialise,
)
from dfo_apis.search.retrieval.materialise.results import (
    FamilyTotalAbsent,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.standard import (
    FacetBatch,
)
from dfo_apis.search.retrieval.materialise.standard_members import (
    BreakdownDecision,
    Keep,
    Narrow,
)
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.closest_match import substituted_measure_fact
from search.engine.region.grounding import (
    EntityRoles,
    carrier_flag_warnings,
    role_scope_defaulted_warnings,
)

__all__ = [
    "Departed",
    "NoDataMaterialise",
    "UnsupportedMaterialise",
    "definition_family_total_absent_departure",
    "family_total_absent_departure",
    "family_total_absent_departures",
    "interpret_materialised",
    "lone_breakdown_absent",
    "run_materialise",
]


def run_materialise(
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    entities: Mapping[str, list[str]],
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    date_request: DateRequest | None,
    deadline: float | None,
    place_dcids: list[str] | None,
    default_presence: ConsultedPresence | None = None,
    open_axes: frozenset[RoleAxis],
    coverage: CoverageSnapshot,
    facet_batch: FacetBatch | None = None,
    within: Mapping[RoleAxis, frozenset[str]] | None,
) -> Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft:
    """Materialise the chosen shape with scope discovery enabled."""
    return materialise(
        shape_draft,
        bindings,
        entities,
        identity_version=identity_version,
        graph=graph,
        sdmx=sdmx,
        date_request=date_request,
        deadline=deadline,
        place_dcids=place_dcids,
        default_presence=default_presence,
        discover_scope=True,
        open_axes=open_axes,
        coverage=coverage,
        facet_batch=facet_batch,
        within=within,
    )


@dataclass(frozen=True, slots=True)
class UnsupportedMaterialise:
    code: str
    pointer: str
    detail: str


@dataclass(frozen=True, slots=True)
class NoDataMaterialise:
    """Each caller decides whether to return or defer it."""

    reason: NoDataReason


type Departed = tuple[Warning, DepartureFact]


def _family_total_absent_message(
    fact: FamilyTotalAbsent, *, label_of: Callable[[Sequence[str]], Sequence[str]]
) -> tuple[str, str]:
    """The warning's message and the label of the member shown.

    A total may contain data in years other than those asked.
    """
    if fact.breakdown:
        (shown,) = label_of([fact.shown])
        return (
            "This indicator has no overall figure, so the answer shows it by "
            f"{breakdown_phrase(fact.breakdown)}.",
            shown,
        )
    if fact.total is None:
        (shown,) = label_of([fact.shown])
        return (
            f"No total for this family of variables was found, so the answer shows {shown}.",
            shown,
        )
    # A place-less answer probes up to every country, so only a lone place is labelled.
    lone_place = fact.places if len(fact.places) == 1 else ()
    total, shown, *named = label_of([fact.total, fact.shown, *lone_place])
    where = named[0] if named else f"any of the {len(fact.places)} places"
    when = " in the years asked" if fact.in_years_asked else ""
    return f"No data for {total} was found for {where}{when}, so the answer shows {shown}.", shown


def lone_breakdown_absent(
    decision: BreakdownDecision,
    *,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    served: Sequence[str],
) -> FamilyTotalAbsent | None:
    """The `family_total_absent` fact of an answer showing a total-less family by an unasked
    breakdown.

    None for any other decision.
    """
    if isinstance(decision, Narrow) and decision.lone_signature:
        properties = decision.properties
    elif isinstance(decision, Keep) and decision.unopened:
        arcs = shape_population_arcs(shape)
        properties = decision.unopened & {
            prop
            for sv in served
            if sv in arcs
            for prop in read_declared_constraint_properties(arcs[sv])
        }
    else:
        return None
    bound = bound_values_from_bindings(bindings)
    breakdown = tuple(
        slot_label(slot)
        for slot in shape.slot_keys
        if slot.property_dcid in properties and slot.property_dcid not in bound
    )
    if not breakdown:
        return None
    return FamilyTotalAbsent(total=None, shown=served[0], places=(), breakdown=breakdown)


def family_total_absent_departure(
    fact: FamilyTotalAbsent,
    *,
    spec: Spec | None,
    variable_text: str,
    label_of: Callable[[Sequence[str]], Sequence[str]],
) -> Departed:
    """The `family_total_absent` warning and its `closest_match` departure.

    The warning takes `spec`'s `spec_id`, so a candidates part, which states only what applies to
    every reading, leaves the departure out.
    """
    warning, departure = _family_total_absent(
        fact, spec=spec, variable_text=variable_text, label_of=label_of
    )
    if spec is not None:
        warning = warning.model_copy(update={"spec_id": spec.spec_id})
    return warning, departure


def family_total_absent_departures(
    specs: Iterable[Spec],
    facts: Mapping[str, FamilyTotalAbsent],
    *,
    variable_text: str,
    label_of: Callable[[Sequence[str]], Sequence[str]],
) -> list[Departed]:
    return [
        family_total_absent_departure(
            facts[spec.spec_id], spec=spec, variable_text=variable_text, label_of=label_of
        )
        for spec in specs
        if spec.spec_id in facts
    ]


def definition_family_total_absent_departure(
    fact: FamilyTotalAbsent,
    *,
    spec: Spec | None,
    label_of: Callable[[Sequence[str]], Sequence[str]],
) -> Departed:
    """The same warning and departure on a resubmit, which has no words for the measure.

    The warning has no `spec_id`, since a resubmit stamps ground warnings once its answer is
    definite.
    """
    return _family_total_absent(fact, spec=spec, variable_text=None, label_of=label_of)


def _family_total_absent(
    fact: FamilyTotalAbsent,
    *,
    spec: Spec | None,
    variable_text: str | None,
    label_of: Callable[[Sequence[str]], Sequence[str]],
) -> Departed:
    message, shown = _family_total_absent_message(fact, label_of=label_of)
    warning = Warning(code=FAMILY_TOTAL_ABSENT, severity="warn", message=message)
    noun = heading_for(spec).heading.noun.inline_text if spec is not None else shown
    return warning, substituted_measure_fact(variable_text=variable_text, measure_noun=noun)


def interpret_materialised(
    mat_result: Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft,
    *,
    boundary_roles: EntityRoles,
    label_of: Callable[[Sequence[str]], Sequence[str]],
    warnings: list[Warning],
    unnamed_wholes: Collection[RoleAxis],
) -> UnsupportedMaterialise | NoDataMaterialise | None:
    """Classify unsupported and no-data outcomes and append carrier warnings.

    Returns None for materialised outcomes. The `family_total_absent` fact describes one Spec, so
    the terminal that has that Spec raises it.
    """
    if isinstance(mat_result, UnsupportedDraft):
        return UnsupportedMaterialise(mat_result.code, mat_result.pointer, mat_result.detail)
    if isinstance(mat_result, NoDataDraft):
        return NoDataMaterialise(mat_result.reason)
    if isinstance(mat_result, Materialised):
        warnings.extend(
            role_scope_defaulted_warnings(
                mat_result,
                boundary_roles=boundary_roles,
                label_of=label_of,
                unnamed_wholes=unnamed_wholes,
                # Success paths restate the warning with the count of members their plan serves.
                state_count=False,
            )
        )
        warnings.extend(
            carrier_flag_warnings(
                role_declaration_unverified=mat_result.role_declaration_unverified,
                open_origin_defaulted=False,
                # The elected shape's unsettled membership already warned at binding.
                membership_unverified=mat_result.membership_unverified
                and all(warning.code != MEMBERSHIP_UNVERIFIED for warning in warnings),
            )
        )
    return None
