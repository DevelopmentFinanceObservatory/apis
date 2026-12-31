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
from search.engine.envelope import _emit_step, now_ms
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

# Full-facet probing is capped at 6 candidates. This phase checks raw recall count before
# expansion. derive_shapes checks the confirmed count to bound the actual read.
_FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES = 6

# With `SEARCH_UN_ON_FIRST_MENU`, our pass merges the UN leg's shapes, waiting for them,
# only when no shape has a measured recall score of at least this
# (`_holds_a_strong_shape`). A pass with such a shape never takes the UN pool, so its
# answer does not wait on the leg.
UN_MERGE_WEAK_SCORE: Final = 0.7

logger = logging.getLogger(__name__)

# Failures of a UN shape derivation that mean an upstream read failed or hit a capacity
# limit. The part has no UN pass. Any other exception is a defect and raises.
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
    """Run recall and record its candidates for place-set resolution. Recall searches the
    part's text without each word that names a party on an axis the request leaves unnamed
    (`place_roles.stated_party_words`). A detection the door made of the part's text under
    its scope (`ResolveState.detected`) stands in for recall (`interpret.recall`)."""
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
    await _emit_step(
        state.emit,
        state.variable_index,
        "recall",
        ms=state.timing["recall"],
    )


async def _read_part_currencies(state: ResolveState) -> RegionResult | None:
    """Read which currencies the part names, when recall's best candidate measures an
    exchange rate and its family is keyed by a pair of currencies
    (`currency_pair.recalled_families`), and refuse ``qualifier_not_bound`` on a pair or a
    currency no member holds (`CurrencyReading.missing`). A part naming a publisher code
    answers from the code's own variables and reads none. When no model answers, the part
    keeps the binder's draft, and no cache stores the answer (`CurrencyReading.unread`).

    The raw-text door reads a currency's words as whatever they look like: "euro" as a place,
    "US" in "US dollar" as the United States, "Kenyan shilling" as a unit to convert to. Such
    an entity leaves the part, and so does the unit phrase, since an exchange rate is stated
    in the currency it converts to. A parsed request states its entities and unit itself, and
    keeps them. The member converting into each named currency joins the candidates at the
    best one's score, or at the score floor where that is higher: the resolve scores
    the name of the family, and the question names the member. The rate of a currency to itself
    leaves them unless the question names it on both sides, so recall is no evidence for it."""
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
    """The part's words, which may name a currency: the query of a raw-text request with one
    part, and otherwise the part's variable, dropped phrases, unit and entities, each once."""
    if state.query_text is not None:
        note_words_read(state.query_text)
        return state.query_text
    for text in (state.variable, *state.dropped_qualifier_phrases):
        note_words_read(text)
    unit = () if state.unit_text is None else (state.unit_text,)
    return joined_texts([state.variable, *state.dropped_qualifier_phrases, *unit, *state.entities])


def _drop_currency_words(state: ResolveState, reading: CurrencyReading) -> None:
    """Take from the part each entity that is a currency's name alone, and the unit phrase
    when the part names a currency, and state its frame again. The answer's trace records
    what those words bind (`CurrencyReading.records`)."""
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
    """Read the currencies the part names (`_read_part_currencies`), whose refusal ends the
    part, then build the place set of every name recall resolved (`state.place_sets`).

    A group is a set of its resolver-confirmed members, with the group's node when the
    resolver returned one. An empty or oversized group does not get any set, so its name stays
    unresolved and is refused later. A continent or subregion by the membership policy
    (`MembershipPolicy.holds_region`), whatever the node's graph type, is a set of its node and
    the countries the policy applies for it (`place.expand_places`). One the policy omits is a set
    of its node alone. A group or region a flow
    dataset publishes a total for includes that total (`PlaceSet.total`), found by the group's
    id or the region's node. Every
    other resolved name is a set of its node alone. The node of a group or region includes the
    graph's label for it, read in one batch, and a group with no node the registry's label
    (`dfo_data_tools.indexes.entity_resolution.types.Group.label`, the registry's `Membership.label`), the label a
    resubmit confirms it under (`resubmit_request.confirmed_named_sets`,
    `resubmit_named_groups`). A set takes the reading the door states for the name: the
    members reading where it asks for them (`ResolveState.member_entities`), the default
    where it states the name is read whole (`ResolveState.whole_entities`). A name the door
    states neither way takes the members reading where the resolver read it as its members
    (`reading`). Recall's country dcids are snapshotted for the availability
    floor. The party each word of the part names on an unnamed axis gets a set of its node
    (`ResolveState.party_sets`, `_party_word_sets`). A text naming a whole population (`"all donors"`) does not get any place set: it and each whole total the part can bind on a side it
    totals get a set of their node (`ResolveState.whole_sets`, `_whole_total_sets`). Such a
    text asked for its members, or under an operation over its side (`"official donors giving more than 100 million"`), is listed (`ResolveState.whole_listed`): it opens its side
    (`ResolveState.open_axes`) in place of naming a total there, on the shapes that list
    exactly its parties there (`_prune_shapes_by_listing`). Whether the request directs such
    a text to the other side is recorded too (`ResolveState.whole_misdirected`). The variable
    phrase's stretches naming a party a place set binds are read once, from the committed
    names (`ResolveState.party_alias_spans`, `bound_party_spans`).
    """
    # Before any place is read, since a currency's words can look like a place.
    refused = await _read_part_currencies(state)
    if refused is not None:
        return refused

    # The type checker narrows locals, while state attributes need this explicit cast.
    rcl = cast(Recall, state.rcl)

    # Truncating an oversized group's members would misstate the population the answer
    # covers. `_phase_check_entities` refuses an oversized `Group` with `entity_set_too_large`.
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
    # A text naming a whole population (`"all donors"`) binds as a whole total
    # (`_whole_total_sets`), so it has no place set. Asked for its members, or under an
    # operation over its side, which may filter, rank or count them, it asks for every
    # party of its side, which it leaves open and no total binds.
    whole_named = _whole_named(state, resolved)
    groups = {name: group for name, group in groups.items() if name not in whole_named}
    resolved = {name: entity for name, entity in resolved.items() if name not in whole_named}
    parties = get_index().parties
    over = {operation.over for operation in state.operations}
    sides = {name: parties[dcids[0]].sole_axis() for name, dcids in whole_named.items()}
    # A population's side is the one axis the code index publishes its parties on, so a text
    # the request directs to the other side (`"from France to official donors"`) is refused
    # `role_incompatible` however it is asked (`_phase_check_entities`).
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

    # Preserve recall's country set for derive_shapes' place-availability probe. Groups and
    # regions stay off it. Their nodes and members enter the later sibling probe sample.
    state.recall_only_place_dcids = (
        list(dict.fromkeys(e.dcid for e in resolved.values() if e.kind == "country")) or None
    )

    # A set served as a group is named by the graph's label for its node
    # (`request_named_groups`). All continent and subregion sets expand in one batch.
    labelled = sorted(
        {g.entity.dcid for g in groups.values() if g.entity is not None}
        | {entity.dcid for entity in regions}
    )
    labels = await asyncio.to_thread(state.graph.node_labels_batch, labelled) if labelled else {}
    expansions = (
        expand_places((entity.dcid for entity in regions), membership=membership) if regions else {}
    )

    def reading(name: str) -> PlaceReading:
        """The door's reading of `name` where it states one, else the resolver's: a name
        posted with `members` true or false reads as posted, whatever its words name."""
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
            # The registry gives a member it has no name for its dcid as one.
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
    # Only a name the part binds as a place set reads as its party in the variable: a whole
    # population (`"all donors"`) and a group with no usable members bind no party.
    state.party_alias_spans = bound_party_spans(
        state.variable, [rcl.resolutions[name] for name in place_sets]
    )
    state.party_sets = await _party_word_sets(state)
    state.whole_named = whole_named
    state.whole_sets = _whole_total_sets(state)


def oecd_reading(place_set: PlaceSet, *, membership: MembershipPolicy) -> PlaceSet | None:
    """The OECD's reading of `place_set` (`PlaceSet.oecd`), None for a do not set any row of
    `scope_conventions.REGION_READINGS` names or whose DAC group the membership policy applies
    no members for: the set with the members of the group the row's DAC total sums
    (`dfo_data_tools.indexes.code_index.model.declarations.TOTAL_GROUPS`), that total, and the group's registry id and
    label, the label a resubmit confirms it under (`resubmit_request._registry_named_group`)."""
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
    """The one side every whole population the request directs elsewhere
    (`ResolveState.whole_misdirected`) sits on, which the refusal's sentence names
    (`render.no_data.misdirected_sentence`), `None` where they sit on both. Each is a text
    the request names as a whole population or lists (`ResolveState.whole_named`,
    `ResolveState.whole_listed`)."""
    parties = get_index().parties
    sides = {
        state.whole_listed[name]
        if name in state.whole_listed
        else parties[state.whole_named[name][0]].sole_axis()
        for name in state.whole_misdirected
    }
    return sides.pop() if len(sides) == 1 else None


def _whole_named(state: ResolveState, resolved: Mapping[str, Entity]) -> dict[str, tuple[str, ...]]:
    """Each text of the part naming a whole population, with the dcids it names
    (`whole_totals.named_whole`): the phrase of a whole total set, or a name resolving to a
    whole total of every party on its side."""
    named: dict[str, tuple[str, ...]] = {}
    for name in dict.fromkeys(state.entities):
        entity = resolved.get(name)
        if (dcids := named_whole(name, None if entity is None else entity.dcid)) is not None:
            named[name] = dcids
    return named


def _whole_total_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place set of each whole total the part can bind (`ResolveState.whole_sets`), by
    dcid: each party a text names as a whole population (`ResolveState.whole_named`), and
    the totals of every party on each side the part totals (`place_roles.totalled_axes`,
    `whole_totals.population_totals`), and the containing totals of those sides
    (`whole_totals.containing_totals`). Each is its node, named by the code index's label
    for the party (`whole_reading.total_label`).

    A total of a side the part totals binds where the code index marks it on a side its
    dataset publishes (`place_roles.whole_total_candidates`), and a named one binds as a
    party on its side (`place_roles.bind_place_roles`). Its set asks role admission nothing
    (`_prune_shapes_by_admission`): it has no members, so it reads its node on the flow
    roles that take it (`place_roles.set_choices`), as the code index lists it on its side,
    and is otherwise unread, and its node has no graph type, so no graph read runs for
    it."""
    named = [dcid for dcids in state.whole_named.values() for dcid in dcids]
    axes = totalled_axes(state)
    return {
        dcid: PlaceSet(
            name=total_label(dcid), kind="place", node=PlaceNode(dcid=dcid, graph_types=())
        )
        for dcid in dict.fromkeys((*named, *population_totals(axes), *containing_totals(axes)))
    }


async def _party_word_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place set of the party of each word the part states on an axis the request leaves
    unnamed (`place_roles.stated_party_words`), by the party's dcid: its node, including every
    type one batched graph read gives it (`node_types_batch`), and named by the code
    index's label for the party (`whole_reading.total_label`). No read runs when the
    part states no such word.

    The index declares each party, so one the graph does not give any type has left the graph since
    the index was built. It does not get any set, the word then names no party on any shape, and the
    read is logged and noted as degraded (`degraded_reads.note_degraded_read`)."""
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
    """The flow axes the door gave `name`, in mention order, or `(None,)` when it gave none."""
    return tuple(dict.fromkeys(role.axis for role in state.entity_roles.get(name, ()))) or (None,)


def is_oversized_group(resolution: object) -> bool:
    """Whether `resolution` is a Group with more members than a Spec binds
    (``max_child_places``)."""
    return isinstance(resolution, Group) and len(resolution.members) > settings().max_child_places


def _ambiguous_candidate(
    candidate: Entity, *, group_nodes: frozenset[str], group_names: Mapping[str, str]
) -> AmbiguousEntityCandidate:
    """`candidate` as an ambiguous wording's candidate, marked a group node when it is one
    of `group_nodes`, the group nodes of a wording asked for its members, with its group's
    name from `group_names`."""
    group_node = candidate.dcid in group_nodes
    return AmbiguousEntityCandidate(
        dcid=candidate.dcid,
        name=candidate.name,
        kind=candidate.kind,
        group_node=group_node,
        group_name=group_names.get(candidate.dcid) if group_node else None,
    )


async def _phase_check_entities(state: ResolveState) -> RegionResult | None:
    """Refuse a part naming an entity that did not resolve, before shape derivation and
    the bind call.

    Each name with no place set that names no whole population (`ResolveState.whole_named`,
    `ResolveState.whole_listed`) mints one reason: ``entity_ambiguous`` for an Ambiguous
    resolution, ``entity_set_too_large`` for a Group with more members than a Spec binds,
    and ``entity_not_resolved`` otherwise. The part refuses with the reason
    `elect_no_data_reason` elects over them, and names, whatever the elected reason, an
    ambiguous name with its candidates, one group per flow axis the door gave it
    (``ambiguous_entities``), and every name that resolved to no single node, ambiguous ones included, as unresolved (``unresolved_entity_names``).
    An oversized group resolved, so it is never among the unresolved. Both keep query
    order. The place sets are final once `_phase_resolve_places` has run,
    so every later phase sees only resolved entities.

    A part whose names all resolved but which directs a whole population to the side other
    than the request (`ResolveState.whole_misdirected`) refuses ``role_incompatible`` here,
    naming those texts as unresolved, before any shape is derived or pruned: the conflict
    is the request itself and applies to every shape, so no listing or variable refusal
    stands in front of it. A part that asks for aid by a name of several sectors
    (`sector_choices.named_choices`) refuses ``qualifier_not_bound``, naming the sectors,
    unless it posts a purpose code, which says the sector.
    """
    rcl = cast(Recall, state.rcl)
    # One reason per name, in query order.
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
    # A pin on a group's node cannot ask for its members, so a candidate of a wording
    # asked for its members includes whether it is one, and the group's registered name for
    # its option to post.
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
        # Each option of an `entity_ambiguous` refusal pins these.
        resolved_entity_dcids=single_node_dcids(state) if reason == "entity_ambiguous" else None,
        unresolved_entity_names=tuple(
            name for name, name_reason in reasons.items() if name_reason != "entity_set_too_large"
        ),
    )


def _entity_reason(resolution: object) -> NoDataReason:
    """The reason one entity name with no place set mints, from its resolution."""
    if isinstance(resolution, Ambiguous):
        return "entity_ambiguous"
    if is_oversized_group(resolution):
        return "entity_set_too_large"
    return "entity_not_resolved"


async def _prune_shapes_by_admission(
    state: ResolveState, shapes: list[ShapeDraft]
) -> tuple[list[ShapeDraft], list[RoleNotAdmittedEntity]]:
    """Keep shapes that can serve every place set the part names, each once however many
    texts name it (`place_roles.part_sets`), and the set of each party a word of the part
    names on the shape (`place_roles.held_party_words`).

    A shape serves a set when a declared role admits the type of a reading the set can
    take: one of its node's or the one its members share, so a continent passes on a role
    that takes countries, and for a set asked for its members only theirs
    (`_admission_types`).
    Where the shape assigns the query's sets to its roles (`place_roles.bind_place_roles`),
    it must also give each set a reading every role it fills admits, by the rule settling
    applies (`place_roles.set_choices`), members asks from a rank included. A shape kept
    here then settles every set. A shape whose places cannot be assigned yet, as when an
    undirected place waits on the elected shape's axis, is judged by its declared roles
    alone.

    Every question settling can need is asked here first, in one gathered batch: each
    declared role of each shape, with each node type and the member type of each set that
    lists members (`place_roles.set_choices`) and the types of each party a word of the part
    can name (`ResolveState.party_sets`). The answers are recorded by role and type
    (`state.node_admissions`), so settling reads them in hand and a member type's class
    walk runs beside a node type's. A set with no member does not need any question of settling: it
    is judged a role at a time, with all its types asked together, until one admits it, and
    it reads its node only on the flow roles that take the node's kind
    (`place_roles.set_choices`), so a shape that leaves it unread is pruned.

    Return rejected-entity details only when all shapes fail, in query order. The fallback
    names all entities when each is admitted somewhere but no single shape admits all.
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
    # Read once the answers are in hand: a word names its party on a shape by the kinds
    # the named places read as there (`place_roles.held_party_words`), which the roles'
    # answers decide.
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
        """The places (`place_roles.named_place`) of the sets `shape` assigns and does not give any
        reading (`place_roles.set_choices`), from the answers in hand; empty when the shape
        cannot assign the query's places. A place read on each end apart is unread when
        either end is."""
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
    # Every set some shape must serve, by place key, and whether one does.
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
    """Keep shapes on which each whole population a text asks the members of
    (`ResolveState.whole_listed`) opens its side to exactly its parties: the classes of party
    the shape's declared datasets include there, totals aside (`whole_totals.side_classes`), are
    a subset of the ones the population's markers cover (`WholeMarker.covers`). An open side
    lists every party in its dataset, and a Spec states no class it leaves out, so
    `"official donors"` asked member by member lists on no CRS shape of private development
    finance, where private providers stand beside official ones. On a shape whose every
    dataset counts official finance alone on its variables (`whole_totals.official_variables`),
    the provider side lists the official providers, so the population of the official providers lists
    there and opens the side as `open_roles` does. A total of the bilateral destinations ("developing countries",
    `scope_conventions.bilateral_side_total`) covers no class: it lists on a shape whose datasets
    list the bilateral destinations alone (`scope_conventions.lists_bilateral_destinations`), the
    CRS, which has the DAC's recipient list, and DAC2a, whose bilateral composite reads that
    side's population unless a `provider:contributions` entry keeps its total ODA, and fails
    with no class account elsewhere. A shape whose datasets have no
    class the index reads on the side, such as one no declared dataset publishes, does not list any
    population, since nothing shows the classes on its open side.

    Return the rejected populations, each named by its first party (`UnlistedPopulation`),
    only when every shape fails. Where some population fails on every shape, those are the
    ones named, each with the classes every shape's datasets list beside it, or with no
    account (`RoleNotAdmittedEntity.unlisted` `None`) where the shapes do not share any class they
    are known to occur beside it, as where one shape's classes cannot be read. Otherwise each
    population fails only beside the others, and every one some shape fails is named as
    listing alone. A population every shape lists exactly is no cause of the refusal."""
    if not state.whole_listed:
        return shapes, []
    listed = state.whole_listed_parties
    parties = get_index().parties
    covered = {
        name: {cls for dcid in dcids for marker in parties[dcid].whole for cls in marker.covers}
        for name, dcids in listed.items()
    }

    # A first provider entry asking for total ODA keeps DAC2a's table, whose open side
    # lists the agencies (`provider.bilateral_default_reading`).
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
            # The provider side of an official-finance measure is its official providers.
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
    """The graph types of every reading `place_set` has: its node's, then the one its
    members share."""
    node_types = () if place_set.node is None else place_set.node.graph_types
    member_type = (place_set.member_type,) if place_set.members and place_set.member_type else ()
    return tuple(dict.fromkeys((*node_types, *member_type)))


def _admission_types(place_set: PlaceSet) -> tuple[str, ...]:
    """The graph types role admission judges `place_set` by, those of the readings it can
    take: its node's, then the one its members share. A set the request names for the members
    of reads only its members, so only their type counts."""
    types = _set_types(place_set)
    if place_set.reading == "members" and place_set.members and place_set.member_type:
        return (place_set.member_type,)
    return types


def not_admitted_entity(place_set: PlaceSet) -> RoleNotAdmittedEntity:
    """The refusal's account of `place_set`: its node, or for a set with none its first
    member and the type its members share."""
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
    """The shapes `pool`'s candidates derive, off the event loop, with derivation's stages
    (`derive.derive_shapes`) recorded on `timings`. Raises `RoleSignatureError` when no
    candidate group has a consistent entity-role signature."""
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
                # Use recall's country snapshot. Place sets and Group members stay off the
                # floor.
                place_dcids=state.recall_only_place_dcids,
                full_facets_max_candidates=_FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES,
                deadline=state.deadline,
                coverage=state.coverage.index,
            )

    # Dated observation reads use ``needs_dates=True``. This scope lets the availability
    # probe share that cache key when raw recall has at most 6 candidates. derive_shapes
    # rechecks the limit after confirmation and Topic expansion, bounding the full-history
    # read to 6 confirmed statistical variables. The context propagates through ``to_thread``.
    with force_full_facets(
        state.date_request is not None and len(pool_svs) <= _FLOOR_PROBE_FULL_FACETS_MAX_CANDIDATES
    ):
        return await asyncio.to_thread(derive)


async def _un_shapes(state: ResolveState, rcl: Recall) -> UnPool:
    """The shapes the UN System Data Commons' candidates derive, each stamped with its
    pool, and why the part has no UN pool to fill a gap with, `None` when it need not. A UN
    A pool exists only when derivation finds a consistent role signature. Otherwise, no pool
    is returned and no reason is needed. A failed resolve or upstream read adds none and gives its
    reason, and whether the same words meet it again (`UnPool.refused`). The
    derivation's reads note what they could not serve under the leg's records, which
    the pool includes (`UnPool`)."""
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
    """The UN leg's pool (`_un_shapes`), waiting for the leg until its end
    (`UnLeg.ends`) or `bound`, whichever comes first. A leg still running then is cancelled
    and the pool's reason says it was late. Its derivation thread runs on until its reads
    end."""
    ends = leg.ends if bound is None else min(leg.ends, bound)
    done, _ = await asyncio.wait({leg.task}, timeout=max(0.0, ends - time.monotonic()))
    if not done:
        leg.task.cancel()
        return UnPool(shapes=[], missed=_UN_LATE)
    return leg.task.result()


def _holds_a_strong_shape(shapes: Sequence[ShapeDraft]) -> bool:
    """Whether a shape of `shapes` has a measured recall score of at least
    `UN_MERGE_WEAK_SCORE`."""
    return any(
        score is not None and score >= UN_MERGE_WEAK_SCORE
        for score in (shape.measured_score for shape in shapes)
    )


async def _merge_un_pool(state: ResolveState, leg: UnLeg) -> None:
    """Append the UN leg's shapes to our pass's (`ResolveState.shapes_found`) when our pass
    has no strong shape (`_holds_a_strong_shape`), so both pools meet the same admission,
    each its score floor, and one menu.

    A part with a strong shape never takes the pool, whenever the leg finishes, so its
    answer does not depend on the UN leg's latency. The leg stays for `pipeline._fill_gap`.
    Any other part waits for the leg (`un_pool_shapes`), and a late or failed leg leaves
    the pool's reason in `ResolveState.un_pool` for its answer to include. The reads a merged
    pool could not serve join the part's records, since the pool reaches its menu."""
    if _holds_a_strong_shape(state.shapes_found):
        return
    state.un_pool = pool = await un_pool_shapes(leg, bound=state.deadline)
    if pool.missed is not None:
        return
    state.shapes_found = [*state.shapes_found, *pool.shapes]
    note_un_unserved(pool.unserved)
    carry(pool.lost)


def _with_entry_basis(state: ResolveState, hits: Sequence[DetectedSV]) -> Sequence[DetectedSV]:
    """`hits` with the families measuring the basis the part's stated or included
    measure-basis entry names (`scope.basis.entry_measure`) that recall left out
    (`clients.graph.with_entry_basis_siblings`), so the house policies can elect the basis
    the entry asks for whatever words recalled the hits."""
    asked = entry_measure(state.scope_selection.entries_on("measure_basis"))
    if asked is None:
        return hits
    _entry, measure = asked
    return with_entry_basis_siblings(
        hits, measure=measure, catalogue=current_catalogue(), index=get_index()
    )


async def _phase_derive_shapes(state: ResolveState) -> RegionResult | None:
    """Confirm the pass's recall candidates and derive role-compatible shapes.

    Our pass derives from our candidates, and starts the UN System Data Commons' resolve
    and shape derivation as one task beside it (`ResolveState.un_leg`) when the part's
    scope allows a UN provenance (`source_choice.allows_un_system`) and the part names no
    `series` code, since a code part's answer stands without a UN pass
    (`pipeline._un_pass_skip`). With `SEARCH_UN_ON_FIRST_MENU`, our pass with no strong
    shape appends that task's shapes to the pass (`_merge_un_pool`). Otherwise our pass never waits for the
    task; the UN pass, which runs when ours ends no_data (`pipeline._fill_gap`), takes its
    shapes, already in `state.shapes_found`. Return
    ``role_signature_incompatible`` or ``variable_not_resolved`` when the pass derives no
    shape, and ``entity_role_not_admitted`` when all shapes fail role checks or none lists
    a whole population asked member by member exactly (`_prune_shapes_by_listing`). A part whose
    `series` code named its candidates (`ResolveState.source_code`) and derives no shape from
    them refuses ``source_code_not_held`` in place of ``variable_not_resolved``
    (`ResolveState.no_data`). Surviving
    shapes proceed to ranking.

    Beside `shape`, `state.timing` gets our pass's derivation stages (`derive.derive_shapes`:
    `shape_arcs`, `shape_probe` with `shape_probe_coverage` inside it, `shape_labels`,
    `shape_groups`) and the admission prune,
    `shape_admission`. The UN leg's derivation runs concurrently and records none of them.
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
        # Our resolve's hits under their dcids, so the confirm cap counts a superseded
        # hit as it did while its provenance was admitted. Derivation reads each as its
        # successor.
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

    # No confirmed `StatVar` means there is no shape to bind.
    if not shapes_found:
        state.timing["shape"] = now_ms() - t0
        await _emit_step(
            state.emit,
            state.variable_index,
            "shape",
            ms=state.timing["shape"],
        )
        if signature_refused:
            # No candidate group has a consistent entity-role signature.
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
        await _emit_step(
            state.emit,
            state.variable_index,
            "shape",
            ms=state.timing["shape"],
        )
        return state.no_data(
            "entity_role_not_admitted", role_not_admitted_entities=tuple(never_admitted)
        )

    return None
