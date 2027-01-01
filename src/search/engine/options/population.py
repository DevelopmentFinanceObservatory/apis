"""Derive an options request's `StatVar` population and declared role signature.

The code index supplies the population where it decides membership, as for a mint. Other identities
use the mint's graph walk, so options and mint agree on what is refused. Neither source falls back
to the other.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from dfo_apis.search.families.values.bound_values import (
    declared_role_signature,
    shape_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    identity_query,
    index_decides_membership,
)
from dfo_apis.search.families.values.measure_families import (
    synthetic_shape_for_identity,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingExact,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapeDenominatorRef,
    IdentityShapeDenominatorUnresolved,
    IdentityShapeSchema,
    IdentitySlot,
)
from dfo_apis.search.retrieval.plans.elected_dataset import ElectedDatasets, elected_datasets
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError, RoleSignatureError
from dfo_data_tools.indexes.code_index.model.five_tuples import dedupe_first_seen
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    absent_readings,
    listed_group,
)
from dfo_data_tools.indexes.statvar_members.cache import (
    shared_enumerator,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import (
    MemberQueryUnanchored,
    SlotBinding,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple as MemberFiveTuple
from dfo_data_tools.materialise.facets.candidates import ElectedDataset
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.wire.named import named_capped


@dataclass(frozen=True, slots=True)
class OptionsPopulation:
    """The `StatVar` population and agreed role signature for one identity shape. `datasets` has
    each indexed member's elected dataset, which every facet read of the population is kept to.
    """

    stat_var_dcids: tuple[str, ...]
    declared_roles: tuple[str, ...]
    source: Literal["index", "graph"]
    datasets: ElectedDatasets = dataclasses.field(default_factory=dict, compare=False)


def _member_five_tuple(shape: IdentityShapeSchema) -> MemberFiveTuple:
    denominator = shape.measurement_denominator
    return MemberFiveTuple(
        population_type=shape.population_type,
        measured_property=shape.measured_property,
        stat_type=shape.stat_type,
        measurement_qualifier=shape.measurement_qualifier,
        measurement_denominator=(
            denominator.ref if isinstance(denominator, IdentityShapeDenominatorRef) else None
        ),
        denominator_unresolved=isinstance(denominator, IdentityShapeDenominatorUnresolved),
    )


def _member_slot_bindings(slots: Sequence[IdentitySlot]) -> dict[str, SlotBinding]:
    """`identity.slots` as `SlotBinding` tuples for `enumerate_members`.

    An `exact` binding is refused earlier. It raises here because reading it as unbound would widen
    it like a value binding.
    """
    result: dict[str, SlotBinding] = {}
    for slot in slots:
        binding = slot.binding
        if isinstance(binding, IdentityBindingValue):
            result[slot.property] = ("value", binding.ref)
        elif isinstance(binding, IdentityBindingSet):
            result[slot.property] = ("set", tuple(binding.refs))
        elif isinstance(binding, IdentityBindingExact):
            raise ValueError(  # pragma: no cover -- unreachable: refused earlier
                f"unsupported IdentityBinding type: {type(binding)!r}"
            )
        else:
            result[slot.property] = ("unbound",)
    return result


def _widen_hierarchical_slots(slots: Mapping[str, SlotBinding]) -> dict[str, SlotBinding]:
    """Expand value and set bindings to self-inclusive code descendants."""
    index = get_index()
    widened: dict[str, SlotBinding] = {}
    for prop, binding in slots.items():
        match binding:
            case ("value", ref):
                refs = index.expansion(ref)
                widened[prop] = ("set", refs) if len(refs) > 1 else binding
            case ("set", refs):
                widened[prop] = ("set", dedupe_first_seen(index.expansion(ref) for ref in refs))
            case _:
                widened[prop] = binding
    return widened


def _unusable_member(
    exc: MultiValuedConstraint | NotAStatisticalVariable | DegenerateObservationProperties,
) -> str:
    match exc:
        case MultiValuedConstraint():
            return (
                f"{exc.stat_var} matches this identity and carries {len(exc.values)} values "
                f"on {exc.property} where a member carries one: {named_capped(exc.values)}"
            )
        case NotAStatisticalVariable():
            typed = f"is typed {named_capped(exc.type_of)}" if exc.type_of else "has no type"
            return (
                f"{exc.stat_var} matches this identity and {typed} in the graph, where a "
                "member is a StatisticalVariable"
            )
        case DegenerateObservationProperties():
            return (
                f"{exc.stat_var} matches this identity and declares observationAbout among "
                "its observation properties, which a member does not"
            )


def _role_signature_incompatible(stat_vars: Iterable[str]) -> EngineInputError:
    return EngineInputError(
        "the StatVars this identity denotes declare different entity roles, so no "
        f"single role signature describes them: {named_capped(sorted(stat_vars))}",
        code="role_signature_incompatible",
        status=422,
        pointer="/identity",
    )


def options_population(
    identity: BaseIdentity, graph: GraphReader, *, deadline: float | None = None
) -> OptionsPopulation:
    """The `StatVar` population `identity`'s shape denotes.

    `identity.shape` must be the described arm, so call `check_described_arm` first. `deadline`
    bounds the graph walk's reads.

    Raises:
        EngineInputError: `population_empty`, `scope_too_broad`, `role_signature_incompatible`
            or, for other data-integrity refusals of the walk, `request_invalid`.
        MemberReadDeadline: the walk ran past `deadline`.
    """
    shape = cast(IdentityShapeSchema, identity.shape)
    synthetic_shape = dataclasses.replace(
        synthetic_shape_for_identity(shape), sv_arc_facts_complete=False
    )

    source: Literal["index", "graph"]
    datasets: dict[str, ElectedDataset] = {}
    if index_decides_membership(identity):
        source = "index"
        member_facts, _ = shape_member_facts(synthetic_shape, identity_query(identity))
        try:
            declared_roles = declared_role_signature(member_facts)
        except RoleSignatureError as exc:
            raise _role_signature_incompatible(member_facts) from exc
        stat_var_dcids = tuple(sorted(member_facts))
        datasets = elected_datasets(member_facts)
    else:
        source = "graph"
        five_tuple = _member_five_tuple(shape)
        slots = _widen_hierarchical_slots(_member_slot_bindings(identity.slots))
        enumerator = shared_enumerator()
        try:
            index = get_index()
            group = listed_group(
                index,
                FamilyQuery(
                    five_tuple,
                    slots,
                    None,
                    role_keys=frozenset(identity.entities),
                    open_role_keys=frozenset(identity.open_roles or ()),
                ),
                member_cap=enumerator.member_cap,
            )
            if group is None:
                group = enumerator.enumerate(
                    graph=graph,
                    stamp_key=graph.generation_stamp().key,
                    five_tuple=five_tuple,
                    slots=slots,
                    readings=absent_readings(index),
                    role_keys=frozenset(identity.entities),
                    open_role_keys=identity.open_roles or (),
                    subject_ceiling=settings().resubmit_subject_ceiling,
                    deadline=deadline,
                )
        except MemberEnumerationTooLarge as exc:
            raise EngineInputError(
                f"{exc.count} StatVars are consistent with this identity, exceeding the "
                f"{exc.member_cap}-member enumeration cap; bind an additional what/how slot "
                "to narrow the population",
                code="scope_too_broad",
                status=422,
                pointer="/identity",
            ) from exc
        except MemberRoleDisagreement as exc:
            raise _role_signature_incompatible(exc.roles_by_stat_var) from exc
        except MemberQueryUnanchored as exc:
            raise EngineInputError(
                "the posted identity's shape names no measured property, so its StatVars "
                "cannot be enumerated",
                code="request_invalid",
                status=400,
                pointer="/identity",
            ) from exc
        except (
            MultiValuedConstraint,
            NotAStatisticalVariable,
            DegenerateObservationProperties,
        ) as exc:
            raise EngineInputError(
                f"{_unusable_member(exc)}, so the identity's StatVars cannot be enumerated; "
                "bind a what/how slot that leaves it out",
                code="request_invalid",
                status=400,
                pointer="/identity",
            ) from exc
        if group.truncated and not group.proven_complete:
            # Past the subject ceiling the mint refuses the set, and the first page proves nothing
            # about the members beyond it.
            raise EngineInputError(
                "the identity's candidate population exceeds the graph walk's subject "
                "ceiling, so its members cannot be settled; bind an additional what/how "
                "slot to narrow it",
                code="scope_too_broad",
                status=422,
                pointer="/identity",
            )
        if group.undismissed_candidates:
            raise EngineInputError(
                "the graph walk could not settle whether "
                f"{named_capped(group.undismissed_candidates)} belong to the identity's "
                "StatVars, so its members cannot be enumerated",
                code="request_invalid",
                status=400,
                pointer="/identity",
                retryable=group.undismissed_rereadable,
            )
        stat_var_dcids = tuple(sorted(member.stat_var for member in group.members))
        declared_roles = group.members[0].declared_roles if group.members else ("observationAbout",)

    if not stat_var_dcids:
        raise EngineInputError(
            "the posted identity's shape denotes no StatVar population at all; "
            "there is nothing to enumerate options against",
            code="population_empty",
            status=422,
            pointer="/identity",
        )

    return OptionsPopulation(
        stat_var_dcids=stat_var_dcids,
        declared_roles=declared_roles,
        source=source,
        datasets=datasets,
    )
