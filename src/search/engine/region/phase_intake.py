"""Resolve recall candidates, place sets, and shape compatibility before ranking."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Final, cast

from dfo_apis.search.binding.whole_reading import total_label
from dfo_apis.search.families.places.place import expand_places
from dfo_apis.search.families.shape import ShapeDraft, role_names_by_axis
from dfo_apis.search.families.values.measure_election import declared_datasets
from dfo_apis.search.models.terms.vocab import EntityRoleKey, NoDataReason, elect_no_data_reason
from dfo_apis.search.render.parts.no_data import UnlistedPopulation
from dfo_apis.search.retrieval.clients.graph import (
    DetectedSV,
    force_full_facets,
    with_entry_basis_siblings,
)
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.graph_reads.interpret import Recall, recall
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    carry,
    note_degraded_read,
    note_words_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import EngineInfraError, RoleSignatureError, may_answer_later
from dfo_apis.search.scope.axes.basis import entry_measure
from dfo_apis.search.scope.axes.provider_options import CONTRIBUTIONS
from dfo_apis.search.scope.axes.region import oecd_region_reading
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    note_un_unserved,
    recording_un_blocked_places,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    bilateral_side_total,
    lists_bilateral_destinations,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyClass
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.entity_resolution.types import Ambiguous, Entity, Group, Resolved
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.envelope import now_ms
from search.engine.region.currency_pair import (
    CurrencyReading,
    joined_texts,
    read_currencies,
    read_recalled_families,
)
from search.engine.region.party_aliases import bound_party_spans
from search.engine.region.place_roles import (
    PlaceAssignment,
    bind_place_roles,
    held_party_words,
    named_place,
    part_sets,
    place_key,
    set_choices,
    single_node_dcids,
    stated_party_words,
    totalled_axes,
)
from search.engine.region.place_set import PlaceNode, PlaceReading, PlaceSet
from search.engine.region.result import (
    AmbiguousEntity,
    AmbiguousEntityCandidate,
    RegionResult,
    RoleNotAdmittedEntity,
)
from search.engine.region.source_choice import allows_un_system
from search.engine.region.state import ResolveState, UnLeg, UnPool
from search.engine.region.whole_totals import (
    containing_totals,
    named_whole,
    official_variables,
    population_totals,
    side_classes,
)
from search.engine.sector_choices import choice_terms, named_choices

# `derive_shapes` checks the confirmed count too, which bounds the actual read.
_FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES = 6

# With `SEARCH_UN_ON_FIRST_MENU`, the UN leg's shapes merge only when no shape scores at least this,
# so a strong pass does not wait on the leg.
UN_MERGE_WEAK_SCORE: Final = 0.7

logger = logging.getLogger(__name__)

# Upstream read or capacity failures of a UN derivation, which leave no UN pass. Anything else
# raises.
_UPSTREAM_FAILURES: Final = (
    EngineInfraError,
    TimeoutError,
    errors.GraphReadError,
    errors.GraphCapExceededError,
)

_UN_LATE: Final = (
    "The search over the UN System Data Commons' variables and their reads did not finish "
    "in time; only our Data Commons was searched."
)
_UN_RESOLVE_FAILED: Final = (
    "The UN System Data Commons did not answer the variable search; "
    "only our Data Commons was searched."
)
_UN_READS_FAILED: Final = (
    "The UN System Data Commons' variables could not be read; only our Data Commons was searched."
)


async def _phase_recall(state: ResolveState) -> None:
    """Run recall, leaving out words that name a party on an unnamed axis."""
    t0 = now_ms()
    rcl: Recall = await recall(
        state.variable,
        state.entities,
        graph=state.graph,
        resolver=state.resolver,
        raw_query=state.detect_query,
        pre_resolved=state.pre_resolved,
        entity_surfaces=state.entity_surfaces,
        members=None if state.source_code is None else state.source_code.dcids,
        party_words=frozenset(named.word for named in stated_party_words(state)),
    )
    state.rcl = rcl
    state.timing["recall"] = now_ms() - t0


async def _read_part_currencies(state: ResolveState) -> RegionResult | None:
    """Read which currencies an exchange-rate part names, and refuse ones no member has.

    The raw-text door reads currency words as places or a unit to convert to, so those leave the
    part. A parsed request states its entities and unit and keeps them. Unnamed self-rates leave the
    candidates.
    """
    rcl = cast(Recall, state.rcl)
    hits = rcl.candidates if rcl.hits is None else rcl.hits
    if state.pool != "ours" or state.source_code is not None or not hits:
        return None
    families = await read_recalled_families(hits)
    if families is None:
        return None
    raw = state.door == "raw_text"
    query = _currency_text(state)
    t0 = now_ms()
    reading, usage = await read_currencies(
        query,
        families,
        places=list(dict.fromkeys(state.entities)) if raw else [],
        phrases=state.dropped_qualifier_phrases,
        binder=state.binder,
        deadline=state.deadline,
    )
    state.timing["currencies"] = now_ms() - t0
    state.var_usage = sum_usage(state.var_usage, usage)
    state.currency_reading = reading
    if reading.unread:
        note_degraded_read("currencies", unfinished=reading.may_answer_later)
    if raw:
        _drop_currency_words(state, reading)
    if missing := reading.missing():
        return state.no_data(
            "qualifier_not_bound", unbound_qualifiers=missing, llm_usage=state.var_usage
        )
    score = max(hits[0].score, settings().unknown_score_threshold)
    named = [
        DetectedSV(
            dcid=families.members[code], score=score, type_of="StatisticalVariable", sentence=None
        )
        for code in reading.targets
    ]
    rcl = cast(Recall, state.rcl)
    held = {sv.dcid for sv in named}
    if not reading.both_sides and families.fixed in families.members:
        held.add(families.members[families.fixed])
    state.rcl = rcl.model_copy(
        update={
            "candidates": [*named, *(sv for sv in rcl.candidates if sv.dcid not in held)],
            "hits": [*named, *(sv for sv in hits if sv.dcid not in held)],
        }
    )
    return None


def _currency_text(state: ResolveState) -> str:
    if state.query_text is not None:
        note_words_read(state.query_text)
        return state.query_text
    for text in (state.variable, *state.dropped_qualifier_phrases):
        note_words_read(text)
    unit = () if state.unit_text is None else (state.unit_text,)
    return joined_texts([state.variable, *state.dropped_qualifier_phrases, *unit, *state.entities])


def _drop_currency_words(state: ResolveState, reading: CurrencyReading) -> None:
    """Drop entities that are only currency names, and the unit phrase when a currency is named."""
    for name in state.entities:
        if name in reading.places:
            logger.info("the entity %r names a currency and leaves the part", name)
    state.entities = [name for name in state.entities if name not in reading.places]
    rcl = cast(Recall, state.rcl)
    state.rcl = rcl.model_copy(
        update={
            "resolutions": {
                name: resolution
                for name, resolution in rcl.resolutions.items()
                if name not in reading.places
            }
        }
    )
    if reading.names_any and state.unit_text_best_effort:
        state.unit_text = None
        state.unit_text_best_effort = False
    state.state_frame()


async def _phase_resolve_places(state: ResolveState) -> RegionResult | None:
    """Build the place set of every name recall resolved, after reading the part's currencies.

    An empty or oversized group gets no set, so its name stays unresolved and is refused later. A
    text naming a whole population gets no place set. It binds whole totals, unless it asks for its
    members, which leaves that side open instead.
    """
    # Before any place is read, since a currency's words can look like a place.
    refused = await _read_part_currencies(state)
    if refused is not None:
        return refused

    # Type narrowing applies to locals, so state attributes need the cast.
    rcl = cast(Recall, state.rcl)

    # Truncating an oversized group would misstate the population, so `_phase_check_entities`
    # refuses it.
    groups = {
        name: resolution
        for name, resolution in rcl.resolutions.items()
        if isinstance(resolution, Group)
        and resolution.members
        and not is_oversized_group(resolution)
    }
    resolved = {
        name: resolution.entity
        for name, resolution in rcl.resolutions.items()
        if isinstance(resolution, Resolved)
    }
    # A population asked for its members, or under an operation over its side, leaves that side
    # open.
    whole_named = _whole_named(state, resolved)
    groups = {name: group for name, group in groups.items() if name not in whole_named}
    resolved = {name: entity for name, entity in resolved.items() if name not in whole_named}
    parties = get_index().parties
    over = {operation.over for operation in state.operations}
    sides = {name: parties[dcids[0]].sole_axis() for name, dcids in whole_named.items()}
    # A population's parties are published on one axis, so a text directing it to the other is
    # refused `role_incompatible`.
    state.whole_misdirected = tuple(
        name
        for name, axis in sides.items()
        if any(role.stated and role.axis != axis for role in state.entity_roles.get(name) or ())
    )
    state.whole_listed = {
        name: axis for name, axis in sides.items() if name in state.member_entities or axis in over
    }
    state.whole_listed_parties = {
        name: dcids for name, dcids in whole_named.items() if name in state.whole_listed
    }
    state.open_axes |= set(state.whole_listed.values())
    whole_named = {
        name: dcids for name, dcids in whole_named.items() if name not in state.whole_listed
    }
    membership = state.resolver.membership
    regions = [entity for entity in resolved.values() if membership.holds_region(entity.dcid)]

    # Groups and regions stay off recall's country set; their nodes and members enter the later
    # sample.
    state.recall_only_place_dcids = (
        list(dict.fromkeys(e.dcid for e in resolved.values() if e.kind == "country")) or None
    )

    labelled = sorted(
        {g.entity.dcid for g in groups.values() if g.entity is not None}
        | {entity.dcid for entity in regions}
    )
    labels = await asyncio.to_thread(state.graph.node_labels_batch, labelled) if labelled else {}
    expansions = (
        expand_places((entity.dcid for entity in regions), membership=membership) if regions else {}
    )

    def reading(name: str) -> PlaceReading:
        """A name posted with `members` true or false reads as posted."""
        if name in state.member_entities:
            return "members"
        if name in state.whole_entities:
            return "default"
        resolution = cast(Resolved | Group, rcl.resolutions[name])
        return "members" if resolution.reading == "members" else "default"

    totals = get_index().totals_by_group

    def total(group: str | None) -> str | None:
        row = None if group is None else totals.get(group)
        return None if row is None else row.dcid

    place_sets: dict[str, PlaceSet] = {}
    for name, group in groups.items():
        node = group.entity
        place_sets[name] = PlaceSet(
            name=name,
            kind="group",
            node=None if node is None else PlaceNode.of_entity(node),
            label=group.label if node is None else labels.get(node.dcid),
            members=tuple(member.dcid for member in group.members),
            # The resolver states no type for a member the graph gives none.
            member_type=group.members[0].graph_type or None,
            # The registry gives a member with no name its dcid as one.
            member_names={m.dcid: m.name for m in group.members if m.name != m.dcid},
            reading=reading(name),
            total=total(group.dcid or (None if node is None else node.dcid)),
            group_id=group.dcid,
        )
    for name, entity in resolved.items():
        region = membership.holds_region(entity.dcid)
        expansion = expansions.get(entity.dcid) if region else None
        place_set = PlaceSet(
            name=name,
            kind="region" if region else "place",
            node=PlaceNode.of_entity(entity),
            label=labels.get(entity.dcid) if region else None,
            members=None if expansion is None else tuple(expansion.children),
            member_type=None if expansion is None else expansion.child_type,
            reading=reading(name),
            total=total(entity.dcid) if expansion is not None else None,
        )
        place_sets[name] = replace(place_set, oecd=oecd_reading(place_set, membership=membership))
    state.place_sets = place_sets
    # Only a name bound as a place set reads as its party.
    state.party_alias_spans = bound_party_spans(
        state.variable, [rcl.resolutions[name] for name in place_sets]
    )
    state.party_sets = await _party_word_sets(state)
    state.whole_named = whole_named
    state.whole_sets = _whole_total_sets(state)


def oecd_reading(place_set: PlaceSet, *, membership: MembershipPolicy) -> PlaceSet | None:
    """The OECD's reading of `place_set`, or None where it has none."""
    if place_set.node is None or place_set.members is None:
        return None
    row = oecd_region_reading(place_set.node.dcid)
    if row is None:
        return None
    total = get_index().parties.get(row.total)
    if total is None or total.totals is None or total.totals not in membership:
        return None
    held = membership.places(total.totals)
    if not held:
        return None
    return replace(
        place_set,
        label=membership.get(total.totals).label,
        members=held,
        member_type="Country",
        total=total.dcid,
        group_id=total.totals,
        oecd_read=True,
    )


def _misdirected_side(state: ResolveState) -> RoleAxis | None:
    """The one side every misdirected population sits on, or None for both."""
    parties = get_index().parties
    sides = {
        state.whole_listed[name]
        if name in state.whole_listed
        else parties[state.whole_named[name][0]].sole_axis()
        for name in state.whole_misdirected
    }
    return sides.pop() if len(sides) == 1 else None


def _whole_named(state: ResolveState, resolved: Mapping[str, Entity]) -> dict[str, tuple[str, ...]]:
    named: dict[str, tuple[str, ...]] = {}
    for name in dict.fromkeys(state.entities):
        entity = resolved.get(name)
        if (dcids := named_whole(name, None if entity is None else entity.dcid)) is not None:
            named[name] = dcids
    return named


def _whole_total_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place set of each whole total the part can bind, by dcid.

    A total asks role admission nothing, having no members. Its node has no graph type, so no graph
    read runs for it.
    """
    named = [dcid for dcids in state.whole_named.values() for dcid in dcids]
    axes = totalled_axes(state)
    return {
        dcid: PlaceSet(
            name=total_label(dcid), kind="place", node=PlaceNode(dcid=dcid, graph_types=())
        )
        for dcid in dict.fromkeys((*named, *population_totals(axes), *containing_totals(axes)))
    }


async def _party_word_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place set of each party a word states on an unnamed axis.

    A party the graph gives no type has left it since the index was built, so it gets no set and the
    read is noted as degraded.
    """
    parties = sorted({named.party for named in stated_party_words(state)})
    if not parties:
        return {}
    types = await asyncio.to_thread(state.graph.node_types_batch, parties)
    untyped = [dcid for dcid in parties if dcid not in types]
    if untyped:
        logger.warning("declared parties with no graph type: %s", ", ".join(untyped))
        note_degraded_read("party word types")
    return {
        dcid: PlaceSet(
            name=total_label(dcid), kind="place", node=PlaceNode(dcid=dcid, graph_types=types[dcid])
        )
        for dcid in parties
        if dcid in types
    }


def _door_axes(state: ResolveState, name: str) -> tuple[RoleAxis | None, ...]:
    return tuple(dict.fromkeys(role.axis for role in state.entity_roles.get(name, ()))) or (None,)


def is_oversized_group(resolution: object) -> bool:
    return isinstance(resolution, Group) and len(resolution.members) > settings().max_child_places


def _ambiguous_candidate(
    candidate: Entity, *, group_nodes: frozenset[str], group_names: Mapping[str, str]
) -> AmbiguousEntityCandidate:
    group_node = candidate.dcid in group_nodes
    return AmbiguousEntityCandidate(
        dcid=candidate.dcid,
        name=candidate.name,
        kind=candidate.kind,
        group_node=group_node,
        group_name=group_names.get(candidate.dcid) if group_node else None,
    )


async def _phase_check_entities(state: ResolveState) -> RegionResult | None:
    """Refuse a part naming an unresolved entity, before shape derivation and the bind call.

    Also refuses a whole population directed to the wrong side, ahead of any shape refusal, and aid
    asked by a name of several sectors with no purpose code.
    """
    rcl = cast(Recall, state.rcl)
    reasons: dict[str, NoDataReason] = {
        name: _entity_reason(rcl.resolutions.get(name))
        for name in state.entities
        if name not in state.place_sets
        and name not in state.whole_named
        and name not in state.whole_listed
    }
    if not reasons:
        if state.whole_misdirected:
            refused = state.no_data(
                "role_incompatible", unresolved_entity_names=state.whole_misdirected
            )
            return replace(refused, no_data_role_axis=_misdirected_side(state))
        coded = any(qualifier.posted for qualifier in state.qualifiers or ())
        choices = named_choices(state.variable, state.dropped_qualifier_phrases)
        if choices and not coded:
            return state.no_data("qualifier_not_bound", unbound_qualifiers=choice_terms(choices))
        return None
    ambiguous = [name for name, name_reason in reasons.items() if name_reason == "entity_ambiguous"]
    # A pin on a group's node cannot ask for its members, so a candidate says whether it is one.
    asks_members = any(name in state.member_entities for name in ambiguous)
    group_nodes = await state.resolver.group_node_dcids() if asks_members else frozenset()
    group_names = await state.resolver.group_node_names() if asks_members else {}
    ambiguous_entities = tuple(
        AmbiguousEntity(
            text=name,
            candidates=tuple(
                _ambiguous_candidate(
                    candidate,
                    group_nodes=group_nodes if name in state.member_entities else frozenset(),
                    group_names=group_names,
                )
                for candidate in cast(Ambiguous, rcl.resolutions[name]).candidates
            ),
            role=role,
        )
        for name in ambiguous
        for role in _door_axes(state, name)
    )
    reason = elect_no_data_reason(reasons.values())
    return state.no_data(
        reason,
        ambiguous_entities=ambiguous_entities,
        resolved_entity_dcids=single_node_dcids(state) if reason == "entity_ambiguous" else None,
        unresolved_entity_names=tuple(
            name for name, name_reason in reasons.items() if name_reason != "entity_set_too_large"
        ),
    )


def _entity_reason(resolution: object) -> NoDataReason:
    if isinstance(resolution, Ambiguous):
        return "entity_ambiguous"
    if is_oversized_group(resolution):
        return "entity_set_too_large"
    return "entity_not_resolved"


async def _prune_shapes_by_admission(
    state: ResolveState, shapes: list[ShapeDraft]
) -> tuple[list[ShapeDraft], list[RoleNotAdmittedEntity]]:
    """Keep shapes that can serve every place set the part names.

    All admission questions are asked first in one batch, so settling reads the answers in hand.
    Rejected entities are returned only when all shapes fail, in query order.
    """
    place_sets = list(part_sets(state).values())
    parties = list(state.party_sets.values())
    if not place_sets and not parties:
        return shapes, []

    unasked = sorted(
        {
            (role, graph_type)
            for shape in shapes
            for role in shape.declared_roles or ("observationAbout",)
            for place_set in (*(named for named in place_sets if named.members), *parties)
            for graph_type in _set_types(place_set)
        }
        - state.node_admissions.keys()
    )
    answers = await asyncio.gather(
        *[state.admission.admits(role, graph_type) for role, graph_type in unasked]
    )
    state.node_admissions.update(zip(unasked, answers, strict=True))
    # Read after the answers arrive, which decide the kinds named places read as.
    sets_of = {
        id(shape): [
            *place_sets,
            *(state.party_sets[named.party] for named in held_party_words(state, shape)),
        ]
        for shape in shapes
    }

    async def _admits(role: str, graph_type: str) -> bool:
        asked = (role, graph_type)
        if asked not in state.node_admissions:
            state.node_admissions[asked] = await state.admission.admits(role, graph_type)
        return state.node_admissions[asked]

    async def _admits_any(roles: tuple[str, ...], place_set: PlaceSet) -> bool:
        types = _admission_types(place_set)
        for role in roles:
            if any(await asyncio.gather(*[_admits(role, graph_type) for graph_type in types])):
                return True
        return False

    def _unread(shape: ShapeDraft) -> frozenset[str]:
        """The places `shape` assigns and gives no reading, empty when it cannot assign them."""
        assignment = bind_place_roles(state, shape)
        if not isinstance(assignment, PlaceAssignment):
            return frozenset()
        names = role_names_by_axis(shape)

        def admits(key: EntityRoleKey, graph_type: str) -> bool:
            role = "observationAbout" if key == "observationAbout" else names[key]
            return state.node_admissions[(role, graph_type)]

        choices = set_choices(assignment, admits=admits, index=get_index())
        return frozenset(
            named_place(s) for s in assignment.distinct_sets if choices[place_key(s)] is None
        )

    survivors: list[ShapeDraft] = []
    judged: dict[str, PlaceSet] = {}
    admitted_anywhere: dict[str, bool] = {}
    for shape in shapes:
        roles = shape.declared_roles or ("observationAbout",)
        unread = _unread(shape)
        shape_admits_all = True
        for place_set in sets_of[id(shape)]:
            key = place_key(place_set)
            judged[key] = place_set
            served = key not in unread
            if served and await _admits_any(roles, place_set):
                admitted_anywhere[key] = True
            else:
                admitted_anywhere.setdefault(key, False)
                shape_admits_all = False
        if shape_admits_all:
            survivors.append(shape)

    if survivors:
        return survivors, []

    refused = [s for key, s in judged.items() if not admitted_anywhere[key]] or place_sets
    return [], [not_admitted_entity(place_set) for place_set in refused]


def _prune_shapes_by_listing(
    state: ResolveState, shapes: list[ShapeDraft]
) -> tuple[list[ShapeDraft], list[RoleNotAdmittedEntity]]:
    """Keep shapes on which each whole population asked for its members lists exactly its parties.

    An open side lists every party in its dataset and a Spec states no class it leaves out, so a
    shape with extra classes does not qualify, nor does one whose classes cannot be read. Rejected
    populations are returned only when every shape fails.
    """
    if not state.whole_listed:
        return shapes, []
    listed = state.whole_listed_parties
    parties = get_index().parties
    covered = {
        name: {cls for dcid in dcids for marker in parties[dcid].whole for cls in marker.covers}
        for name, dcids in listed.items()
    }

    # A first provider entry asking for total ODA keeps DAC2a's table, whose open side lists the
    # agencies.
    stated = state.scope_selection.entries_on("provider")
    total_kept = bool(stated) and stated[0].option_id == CONTRIBUTIONS

    def left_out(shape: ShapeDraft, name: str) -> set[PartyClass] | None:
        datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
        if all(bilateral_side_total(dcid) for dcid in listed[name]):
            lists = lists_bilateral_destinations(datasets, total_kept=total_kept)
            return set() if lists else None
        axis = state.whole_listed[name]
        if (
            axis == "origin"
            and covered[name] == {"official"}
            and datasets
            and all(
                official_variables(dataset, tuple(shape.sv_arc_facts or ())) for dataset in datasets
            )
        ):
            return set()
        classes = side_classes(axis, datasets=datasets)
        return set(classes) - covered[name] if classes else None

    def fails(classes: set[PartyClass] | None) -> bool:
        return classes is None or bool(classes)

    left_outs = {name: [left_out(shape, name) for shape in shapes] for name in listed}
    survivors = [
        shape
        for position, shape in enumerate(shapes)
        if not any(fails(classes[position]) for classes in left_outs.values())
    ]
    if survivors:
        return survivors, []
    nowhere = [name for name, classes in left_outs.items() if all(map(fails, classes))]
    unlisted: dict[str, UnlistedPopulation | None]
    if nowhere:
        held = {name: set.intersection(*(c or set() for c in left_outs[name])) for name in nowhere}
        unlisted = {
            name: UnlistedPopulation(axis=state.whole_listed[name], left_out=tuple(sorted(classes)))
            if classes
            else None
            for name, classes in held.items()
        }
    else:
        unlisted = {
            name: UnlistedPopulation(axis=state.whole_listed[name], left_out=(), listed_alone=True)
            for name, classes in left_outs.items()
            if any(map(fails, classes))
        }
    return [], [
        RoleNotAdmittedEntity(text=name, dcid=listed[name][0], graph_type=None, unlisted=population)
        for name, population in unlisted.items()
    ]


def _set_types(place_set: PlaceSet) -> tuple[str, ...]:
    node_types = () if place_set.node is None else place_set.node.graph_types
    member_type = (place_set.member_type,) if place_set.members and place_set.member_type else ()
    return tuple(dict.fromkeys((*node_types, *member_type)))


def _admission_types(place_set: PlaceSet) -> tuple[str, ...]:
    """A set asked for its members is judged by the members' type alone."""
    types = _set_types(place_set)
    if place_set.reading == "members" and place_set.members and place_set.member_type:
        return (place_set.member_type,)
    return types


def not_admitted_entity(place_set: PlaceSet) -> RoleNotAdmittedEntity:
    if place_set.node is not None:
        return RoleNotAdmittedEntity(
            text=place_set.name, dcid=place_set.node.dcid, graph_type=place_set.node.graph_type
        )
    return RoleNotAdmittedEntity(
        text=place_set.name,
        dcid=cast(tuple[str, ...], place_set.members)[0],
        graph_type=place_set.member_type,
    )


async def _derive_pool(
    state: ResolveState, pool: Sequence[DetectedSV], *, timings: PhaseTimings
) -> list[ShapeDraft]:
    """The shapes `pool` derives, off the event loop. Raises `RoleSignatureError`."""
    pool_svs = [c.dcid for c in pool]

    def derive() -> list[ShapeDraft]:
        with collecting(timings):
            return derive_shapes(
                confirmed_svs=pool_svs,
                graph=state.graph,
                sv_scores={c.dcid: c.score for c in pool},
                sv_types={c.dcid: c.type_of for c in pool},
                rival_svs=frozenset(c.dcid for c in pool if c.rival),
                closure_svs=frozenset(c.dcid for c in pool if c.closure),
                basis_of={c.dcid: c.basis_of for c in pool if c.basis_of},
                # Place sets and group members stay off the floor.
                place_dcids=state.recall_only_place_dcids,
                full_facets_max_candidates=_FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES,
                deadline=state.deadline,
                coverage=state.coverage.index,
            )

    # Dated reads use `needs_dates=True`, and this scope lets the availability probe share that
    # cache key.
    with force_full_facets(
        state.date_request is not None and len(pool_svs) <= _FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES
    ):
        return await asyncio.to_thread(derive)


async def _un_shapes(state: ResolveState, rcl: Recall) -> UnPool:
    """The shapes the UN candidates derive, with the reason when there is no pool to fill a gap
    with.
    """
    await rcl.settle_un()
    if rcl.un_unavailable:
        return UnPool(shapes=[], missed=_UN_RESOLVE_FAILED, refused=rcl.un_refused)
    candidates = rcl.un_candidates
    if not candidates:
        return UnPool(shapes=[])
    started = time.monotonic()
    refused = False
    with (
        recording_un_blocked_places() as un_blocked,
        recording_degraded_reads(detached=True) as lost,
    ):
        try:
            # The leg runs beside our pass, so its stages stay out of the part's timing.
            shapes = await _derive_pool(state, candidates, timings=PhaseTimings())
        except RoleSignatureError:
            shapes, missed = [], None
        except _UPSTREAM_FAILURES as exc:
            logger.warning("UN System Data Commons shape derivation failed: %s", exc)
            shapes, missed, refused = [], _UN_READS_FAILED, not may_answer_later(exc)
        else:
            shapes, missed = [replace(shape, pool="un_system") for shape in shapes], None
        finally:
            logger.info(
                "un_derive ms=%d candidates=%d",
                round((time.monotonic() - started) * 1000),
                len(candidates),
            )
    return UnPool(
        shapes=shapes,
        missed=missed,
        refused=refused,
        unserved=un_blocked.snapshot(),
        lost=lost,
    )


async def un_pool_shapes(leg: UnLeg, *, bound: float | None) -> UnPool:
    """The UN leg's pool, cancelling a leg still running at its end or `bound`.

    A cancelled leg's derivation thread runs on until its reads end.
    """
    ends = leg.ends if bound is None else min(leg.ends, bound)
    done, _ = await asyncio.wait({leg.task}, timeout=max(0.0, ends - time.monotonic()))
    if not done:
        leg.task.cancel()
        return UnPool(shapes=[], missed=_UN_LATE)
    return leg.task.result()


def _holds_a_strong_shape(shapes: Sequence[ShapeDraft]) -> bool:
    return any(
        score is not None and score >= UN_MERGE_WEAK_SCORE
        for score in (shape.measured_score for shape in shapes)
    )


async def _merge_un_pool(state: ResolveState, leg: UnLeg) -> None:
    """Append the UN leg's shapes when our pass has no strong shape, so both meet one admission and
    menu.

    A strong part never takes them, so its answer does not depend on the leg's latency.
    """
    if _holds_a_strong_shape(state.shapes_found):
        return
    state.un_pool = pool = await un_pool_shapes(leg, bound=state.deadline)
    if pool.missed is not None:
        return
    state.shapes_found = [*state.shapes_found, *pool.shapes]
    note_un_unserved(pool.unserved)
    carry(pool.lost)


def _with_entry_basis(state: ResolveState, hits: Sequence[DetectedSV]) -> Sequence[DetectedSV]:
    """Add the families of an entry's measure basis that recall missed, so house policies can elect
    it.
    """
    asked = entry_measure(state.scope_selection.entries_on("measure_basis"))
    if asked is None:
        return hits
    _entry, measure = asked
    return with_entry_basis_siblings(
        hits, measure=measure, catalogue=current_catalogue(), index=get_index()
    )


async def _phase_derive_shapes(state: ResolveState) -> RegionResult | None:
    """Confirm recall candidates and derive role-compatible shapes, starting the UN leg beside our
    pass.

    A `series` code part runs no UN pass and refuses `source_code_not_held` when it derives no
    shape.
    """
    rcl = cast(Recall, state.rcl)
    t0 = state.shape_t0 = now_ms()
    signature_refused = False
    if state.pool == "ours":
        if state.source_code is None and allows_un_system(state.scope):
            state.un_leg = UnLeg(
                task=asyncio.create_task(_un_shapes(state, rcl)),
                ends=time.monotonic() + settings().un_first_pass_wait_s,
            )
        # Hits keep their dcids so the confirm cap counts a superseded hit like any other.
        ours = _with_entry_basis(state, rcl.candidates if rcl.hits is None else rcl.hits)
        derive_timings = PhaseTimings()
        try:
            state.shapes_found = await _derive_pool(state, ours, timings=derive_timings)
        except RoleSignatureError:
            state.shapes_found, signature_refused = [], True
        finally:
            state.timing.update({name: round(ms) for name, ms in derive_timings.snapshot().items()})
        if state.un_leg is not None and settings().un_on_first_menu:
            await _merge_un_pool(state, state.un_leg)
    shapes_found = state.shapes_found

    if not shapes_found:
        state.timing["shape"] = now_ms() - t0
        if signature_refused:
            return state.no_data("role_signature_incompatible")
        if state.source_code is not None:
            logger.info(
                "source code %s: no shape derives from its StatVars %s",
                state.source_code.code,
                state.source_code.dcids,
            )
        return state.no_data("variable_not_resolved", no_measure_matched=True)

    # Prune before ranking so every later count sees only compatible shapes.
    admission_t0 = now_ms()
    shapes_found, never_admitted = await _prune_shapes_by_admission(state, shapes_found)
    if shapes_found:
        shapes_found, never_admitted = _prune_shapes_by_listing(state, shapes_found)
    state.timing["shape_admission"] = now_ms() - admission_t0
    state.shapes_found = shapes_found
    if not shapes_found:
        state.timing["shape"] = now_ms() - t0
        return state.no_data(
            "entity_role_not_admitted", role_not_admitted_entities=tuple(never_admitted)
        )

    return None
