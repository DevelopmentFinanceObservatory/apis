"""Derive an options request's `StatVar` population and declared role signature.

The release's code index supplies the population of an identity whose membership it
decides (`index_decides_membership`, the Datasets mint's test). Its synthetic
`ShapeDraft` sets `sv_arc_facts_complete=False` so `shape_member_facts` reads
the family the index resolves. An empty indexed result remains empty. Other
identities use the mint's graph walk, through the enumerator every surface shares
(`dfo_data_tools.indexes.statvar_members.cache.shared_enumerator`), with registry-defined absent readings: a first
page that truncates without proof reads the whole filtered set up to
`settings().resubmit_subject_ceiling` subjects, as the mint and a resubmit do. A family
with a row the index lists outside its code systems, as IDS families do, is elected
from the index in place of the walk (`dfo_data_tools.indexes.code_index.views.members.listed_group`), as the mint
elects it.

Index populations are uncapped; the ODA-to-Kenya family has 3,812 members.
Graph enumeration uses the shared enumerator's member cap and the request deadline. A
walk past the deadline raises `MemberReadDeadline`, a `TimeoutError` the door answers 504.
An empty result raises `population_empty`. A set past the subject ceiling raises
`scope_too_broad`, as the mint refuses it. A first page a confirmed root proves complete
answers without the full read.
Role disagreement raises `role_signature_incompatible`. Enumeration data
integrity failures raise `request_invalid`, as does a walk that leaves a candidate
undismissed, as the mint refuses it, retryable when a later walk can settle that candidate
(`MemberGroup.undismissed_rereadable`). The search-owned
`population_empty` code is registered on `search.options` as a 422 response.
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
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery, listed_group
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
from dfo_data_tools.indexes.statvar_members.types import (
    AbsentReading,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple as MemberFiveTuple
from dfo_data_tools.materialise.facets.candidates import ElectedDataset
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.wire.named import named_capped


@dataclass(frozen=True, slots=True)
class OptionsPopulation:
    """The `StatVar` population and agreed role signature for one identity shape.

    `source` identifies index or graph derivation. Neither source falls back
    to the other. `declared_roles` is shared by all members, including
    `("observationAbout",)` for subject-only populations.

    `datasets` has the elected dataset of each member of an index-resolved family, which
    every facet read of the population is kept to (`retrieval.elected_dataset`).
    """

    stat_var_dcids: tuple[str, ...]
    declared_roles: tuple[str, ...]
    source: Literal["index", "graph"]
    datasets: ElectedDatasets = dataclasses.field(default_factory=dict, compare=False)


def _absent_readings() -> Mapping[str, AbsentReading]:
    """Every declared code system's `absent_reading`, keyed by `code_system`: the
    registry-backed mapping `retrieval.read_plan._absent_readings` and
    `dfo_apis.datasets.identities.adapter._absent_readings` also build, and the one every production
    `enumerate_members` call site must pass
    (`tests/conformance/test_absent_reading_call_sites.py`).
    """
    return {
        code_system: declaration.absent_reading
        for code_system, declaration in get_index().declarations.items()
    }


def _member_five_tuple(shape: IdentityShapeSchema) -> MemberFiveTuple:
    """`shape`'s five schema members, translated into `dfo_data_tools.indexes.statvar_members.types.FiveTuple`, a field-for-field mirror
    (`dfo_data_tools.indexes.statvar_members`'s package docstring), so this is a retag, never
    a re-derivation. The `measurement_denominator` sub-union unpacks the
    same way `retrieval.bound_values.synthetic_shape_for_identity` unpacks
    it for `ShapeDraft`: a resolved ref's dcid, or `None` with
    `denominator_unresolved=True` for the unresolved-arc marker.
    """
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
    """`identity.slots`, retagged into `dfo_data_tools.indexes.statvar_members`'s `SlotBinding`
    triad -- the identical value/set/unbound states `IdentitySlot.binding`
    includes, converted from wire objects to tuples for `enumerate_members`.

    `IdentityBindingExact` has no arm here: `engine.identity_edit
    .validate_edited_identity` (run by `options/resolve.py` ahead of this
    function, at `resolve_options_target`) already refuses a posted `exact`
    slot with `exact_binding_unsupported`, so this function never sees one
    in practice. Raising rather than falling through to `("unbound",)`
    keeps that true structurally too -- an `exact` binding silently read as
    unbound would then be widened by `_widen_hierarchical_slots` as if it
    were `value`, the same failure mode `_binding_from_identity`
    (`resubmit_request.py`) guards against for the wire-binding side of the
    same union.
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
    """Expand value and set bindings to self-inclusive code descendants
    (`CodeIndex.expansion`).

    Leaves, flat code systems, and unknown dcids pass through unchanged.
    This accepts typed `IdentitySlot` bindings. The shared wire adapter
    accepts raw mappings, so only the widening loop is repeated here.
    """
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
    """Name the candidate the graph walk could not read as a member, and why."""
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
    """The `StatVar` population `identity`'s shape denotes, server-derived.

    `deadline` bounds the graph walk's reads, its full read included; `None` leaves them
    unbounded.

    `identity.shape` must already be the described arm (`IdentityShapeSchema`)
    -- the caller runs `identity_edit.check_described_arm` first, exactly as
    every other Search door does, so the pinned arm (`IdentityShapePin`)
    never reaches this function. A pinned identity has one `StatVar` and no
    population to derive at all.

    Raises:
        EngineInputError: the population is empty and, for a non-index
            enumeration, its candidate page read in full
            (`code="population_empty"`, 422 -- a Search code; see
            this module's docstring for the registry-lag note), a
            non-index enumeration exceeds the shared enumerator's member cap or passes
            the subject ceiling
            (`code="scope_too_broad"`, 422, mirroring `options/surface.py`'s use of that code for the same "too broad to enumerate"
            shape), the elected members disagree on declared entity roles on
            either source (`code="role_signature_incompatible"`,
            422, mirroring `options/resolve.py`'s use of that code), or a
            non-index enumeration hits one of `enumerate_members`'s other
            data-integrity refusals (`code="request_invalid"`, 400).
    """
    shape = cast(IdentityShapeSchema, identity.shape)
    synthetic_shape = dataclasses.replace(
        synthetic_shape_for_identity(shape), sv_arc_facts_complete=False
    )

    source: Literal["index", "graph"]
    datasets: dict[str, ElectedDataset] = {}
    if index_decides_membership(identity):
        source = "index"
        # The index decides this identity's membership, so the population is the elected
        # dataset's family, empty when the bound values match no row or the election refuses.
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
            group = listed_group(
                get_index(),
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
                    readings=_absent_readings(),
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
            # The walk read the whole filtered set and it runs past the subject ceiling,
            # which the mint refuses as too broad. Its first page proves nothing about
            # the members past it, so no member it confirmed answers for the population.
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
