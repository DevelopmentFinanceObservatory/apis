from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

from dfo_apis.search.binding.bind_repair import word_stated
from dfo_apis.search.binding.whole_reading import WholeReading, whole_population
from dfo_apis.search.families.shape import (
    ShapeDraft,
    is_role_bearing,
    required_role_names,
    role_names_by_axis,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    declared_datasets,
    ratio_base_axis,
    shape_part_datasets,
    shape_vocabulary,
)
from dfo_apis.search.families.values.measure_families import shape_datasets
from dfo_apis.search.models.spec.scope import Entry
from dfo_apis.search.models.terms.role_kinds import entity_kind_of, role_takes
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.matches.qualifier_lookup import CONNECTIVES
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
)
from dfo_apis.search.reading.words.role_text import asks_members, role_contradicted
from dfo_apis.search.render.facts.departure_fact import UndirectedRule
from dfo_apis.search.resolve.places.place_set import PlaceNode, PlaceSet
from dfo_apis.search.resolve.places.wholes.coverage_series import reporters_at
from dfo_apis.search.resolve.places.wholes.whole_totals import covers_unpublished
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved
from dfo_apis.search.scope.axes.region import (
    REGION_RULE,
    counts_oecd_region,
    published_residuals,
    sums_recipients,
)
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.vocabulary import REGION_MEMBERS_AND_RESIDUALS, REGION_MEMBERS_ONLY
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow, PartyWord
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.indexes.code_index.views.donor_classes import table_exclusions
from dfo_data_tools.indexes.code_index.views.members import reports_overlapping_accounts
from dfo_data_tools.indexes.entity_resolution.types import Group, Kind, Resolved, entity_kind
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role

if TYPE_CHECKING:
    from dfo_apis.search.resolve.grounding.state import ResolveState
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex


PlaceRoleRefusal = Literal["role_incompatible", "role_not_resolved"]


@dataclass(frozen=True)
class PlaceAssignment:
    """One shape's assignment of the query's place sets to its roles. It has each set
    whole and no reading of it. `settle_place_sets` chooses the places a Spec binds."""

    # The sets on each role key the shape binds a place under, in query order: the flow
    # axes of a role-bearing shape, `observationAbout` of a subject-only one. A self-flow
    # lists one set on both axes. Each place key has one `PlaceSet` here (`part_sets`): a
    # place read as its members on one end and whole on the other is one set per end
    # (`PlaceSet.end`).
    sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]] = field(default_factory=dict)
    # The place keys of the sets whose members the request specifies: a set named for its
    # members, one a rank runs over (`members_asked`), and a party closure two or more
    # reporting organisations file (`closures_reported_apart`).
    members_asked: frozenset[str] = frozenset()
    # The residual buckets each recipient set read as one sum binds beside its members,
    # by place key (`with_region_residuals`). A set absent here binds its members alone.
    residuals: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Unfilled flow axes requested in full. Empty for a subject-only shape.
    open_axes: frozenset[RoleAxis] = frozenset()
    # Each directed text a subject-only shape reads as its subject, in query order: the
    # text, the axis it drops, and the place key of the set the text names.
    discarded_directions: tuple[tuple[str, RoleAxis, str], ...] = ()
    # The texts in `discarded_directions` whose direction the request's words did not state
    # (`DoorRole.stated`), so the extractor inferred it.
    inferred_directions: frozenset[str] = frozenset()
    # Original query words for texts in `discarded_directions` whose resolved wording
    # differs (`ResolveState.words_of`). The warning and departure quote these words.
    direction_words: Mapping[str, str] = field(default_factory=dict)
    # The side the shape reads as its whole population, whose parties' sets fill its role in
    # `sets` (`whole_total_candidates`), `None` when it reads none.
    whole: WholeReading | None = None
    # The sides no place is named on where a whole population a text names reads as left
    # unnamed (`named_wholes`) or is listed (`ResolveState.whole_listed`), set where the
    # places are bound (`bind_place_roles`). No `role_scope_defaulted` warning says the
    # request named nothing there.
    unnamed_wholes: frozenset[RoleAxis] = frozenset()

    @property
    def role_keys(self) -> RoleKeys:
        """The role keys an identity minted for the shape binds these sets under and the
        axes it leaves open, as `measure_election.entity_role_keys` reads them off a binding."""
        bound = frozenset(key for key, sets in self.sets.items() if sets)
        return RoleKeys(bound=bound, open=frozenset(self.open_axes) - bound)

    @property
    def binds_no_place(self) -> bool:
        """Whether the query names no place for the shape."""
        return not any(self.sets.values())

    def roles_of(self, place_set: PlaceSet) -> tuple[EntityRoleKey, ...]:
        """The role keys `place_set` fills."""
        return tuple(key for key, sets in self.sets.items() if place_set in sets)

    @property
    def distinct_sets(self) -> tuple[PlaceSet, ...]:
        """Every assigned set once, in role and query order."""
        return tuple({place_key(s): s for sets in self.sets.values() for s in sets}.values())


@dataclass(frozen=True)
class PlaceRoles:
    """One Spec's binding of the query's places, once its sets have settled."""

    # Places on each flow axis, in `place_order`. A subject-only shape leaves both empty.
    destination_dcids: list[str]
    origin_dcids: list[str]
    # Entity dcids by the shape's declared role names, as `dfo_data_tools.materialise` reads them.
    resolved_entities: dict[str, list[str]]
    # Resolved dcid-role pairs on the wire's role keys. A self-flow lists one dcid twice.
    roles: list[tuple[str, EntityRoleKey]]
    # The places the where slot binds: destinations on a role-bearing shape, every place
    # on a subject-only one.
    where_dcids: list[str]
    # The single place an observation probe falls back to.
    obs_destination_dcid: str | None
    # Directed query identifies a subject-only shape reads as its subject, with the dropped
    # axis, in place order, each name at its first place.
    discarded_directions: tuple[tuple[str, RoleAxis], ...] = ()
    # The names in `discarded_directions` whose direction the request's words did not state
    # (`DoorRole.stated`), so the extractor inferred it.
    inferred_directions: frozenset[str] = frozenset()
    # Original query words for names in `discarded_directions` whose wording differs
    # (`PlaceAssignment.direction_words`), quoted in the warning and departure.
    direction_words: Mapping[str, str] = field(default_factory=dict)
    # Unfilled flow axes requested in full. After election, keep only axes the elected
    # members declare (`PlaceContext.settled`). Role keys use these axes
    # (`measure_election.entity_role_keys`). A family that declares no role on one elects
    # as if the query omitted it. Empty for a subject-only shape.
    open_axes: frozenset[RoleAxis] = frozenset()
    # Each place the request named independently, as the role key it fills and its dcid. A
    # member of a set bound on that role is then named as the request named it
    # (`request_named_groups`).
    named_alone: frozenset[tuple[EntityRoleKey, str]] = frozenset()
    # The side the Spec reads as its whole population (`PlaceAssignment.whole`).
    whole: WholeReading | None = None
    # The sides a named whole population reads as left unnamed
    # (`PlaceAssignment.unnamed_wholes`).
    unnamed_wholes: frozenset[RoleAxis] = frozenset()
    # Each set the binding read otherwise than the request's set, by place key: the
    # OECD's reading of a set read as the OECD's region (`PlaceSet.oecd`,
    # `with_region_residuals`), the set of each end of a place read on each end alone
    # (`PlaceSet.end`), and a party read with its descendants (`PlaceSet.party_closure`).
    # The groups and refs the answer names read each set as the binding did
    # (`request_named_groups`, `bound_entity_refs`).
    readings: Mapping[str, PlaceSet] = field(default_factory=dict)
    # The place keys of the party closures two or more reporting organisations file
    # (`closures_reported_apart`). The answer names no group for them, so each party
    # stands apart. A closure one organisation files is named as its party's group.
    reported_apart: frozenset[str] = frozenset()


def _required_role_axis(shape: ShapeDraft) -> RoleAxis | None:
    """Return the flow axis of the shape's one required role, else None.

    None when the shape requires other than one role or that role has no flow axis.
    """
    required = required_role_names(shape)
    return axis_for_role(required[0]) if len(required) == 1 else None


# The rules that settle an undirected place's axis from the query's structure, which
# outrank a shape's one required role (`undirected_place_axis`).
_QUERY_RULES: frozenset[UndirectedRule] = frozenset({"operation", "complement"})


def undirected_place_axis(
    state: ResolveState, shape: ShapeDraft, place_set: PlaceSet
) -> RoleAxis | None:
    """Return the flow axis an undirected `place_set` fills on `shape`. Resolver groups,
    continents and subregions count as groups when the set includes members.

    A rule the query's structure settles comes first (`ResolveState.undirected`, rule
    `operation` or `complement`, `undirected.settle_undirected_axis`) where `shape`
    declares a role on its axis: "top creditors of external debt of Kenya" ranks over the
    creditors and reads Kenya as the debtor, and "Germany budget support to low income
    countries" reads Germany on the side the group leaves free.

    Next comes the axis of the shape's one required role, the one role every recalled
    member declares (`required_role_names`), if no directed place fills it (`directed_axes`).
    Recalled members are a sample of the family, so a debt
    shape requires the debtor alone when recall returns a total beside its by-creditor
    members, and both roles when it returns by-creditor members only. On the first,
    "Germany external debt stocks" reads Germany as the debtor though coverage settles
    Germany as a creditor for a currency share by creditor. Where a directed
    place has the required axis, the place stays open on the other: "Kenya as debtor"
    beside an undirected "China" leaves China's axis to `undirected.settle_undirected_axis`,
    whose `complement` rule seats China as the creditor if coverage confirms data in that role.

    On a shape that leaves the direction open, the axis a rule read from data settles
    (rule `coverage` or `declaration`) comes next where `shape` declares a role on it.
    "ODA as a share of GNI for Norway" settles Norway as the provider, the only side with
    data for Norway, so DAC2a's share of the recipient's GNI reads Norway on its provider side, the
    ratio's base is not Norway's, and DAC1's share of the provider's GNI answers. While the
    axis stays open, a ratio whose datasets declare the axis whose party's total it
    divides by (`measure_election.ratio_base_axis`) reads the place, a group too, as that
    party. Apply these rules to the elected shape and every alternate. Otherwise an
    alternate takes the axis the elected shape (`state.shape_draft`) assigned the place
    to, when it declares a role on that axis: an alternate reads the variable another way,
    not the place, so a debt total's recipient stays the recipient of a by-creditor
    alternate, and a place the elected shape reads on the one direction with data
    (`alternate_plans.settle_direction`) keeps that direction on every alternate
    the status rule weighs. That axis is read from the elected shape's assignment as
    admitted (`state.elected_place_roles`), taken before the role-class election narrowed
    it, since the narrowed shape can require two roles.
    """
    names = role_names_by_axis(shape)
    settled = state.undirected
    if settled is not None and settled.rule in _QUERY_RULES and settled.axis in names:
        return settled.axis
    axis = _required_role_axis(shape)
    if axis is not None and axis not in directed_axes(state):
        return axis
    if settled is not None and settled.axis in names:
        return settled.axis
    base = ratio_base_axis(shape, get_index())
    if base is not None and base in names:
        return base
    if state.shape_draft is None or state.shape_draft is shape:
        return None
    elected = state.elected_place_roles
    if elected is None:
        return None
    elected_axis: RoleAxis | None = next(
        (
            axis
            for axis in ("destination", "origin")
            if any(
                place_key(placed) == place_key(place_set) for placed in elected.sets.get(axis, ())
            )
        ),
        None,
    )
    return elected_axis if elected_axis in role_names_by_axis(shape) else None


def subject_shapes_refused(state: ResolveState) -> bool:
    """Whether every subject-only shape refuses ``role_incompatible`` for this query.

    True when a role-bearing eligible shape outranks the subject-only ones
    (`ResolveState.role_bearing_outranks`) and the query's resolved places name both flow
    ends. A subject-only shape has one subject slot, so it cannot have an origin and a
    destination at once. `bind_place_roles` refuses subject-only shapes on this predicate,
    and admissibility refuses them before bind (`admissibility.judge_measure_and_roles`).
    """
    if not state.role_bearing_outranks:
        return False
    query_directions = {
        role.axis
        for name in state.entities
        if name in state.place_sets
        for role in state.entity_roles.get(name) or ()
    }
    return {"origin", "destination"} <= query_directions | named_whole_axes(state)


def directed_axes(state: ResolveState) -> frozenset[RoleAxis]:
    """The flow axes the request identifies a place on with a direction."""
    return frozenset(
        role.axis
        for name in state.entities
        if name in state.place_sets
        for role in state.entity_roles.get(name) or ()
    )


def named_place(place_set: PlaceSet) -> str:
    """What makes two named sets one place: the node, or for a set with none its member
    dcids, sorted. A set without a node is a resolver group, so two texts
    the resolver reads as one group are one set."""
    if place_set.node is not None:
        return place_set.node.dcid
    return "members:" + ",".join(sorted(place_set.members or ()))


def place_key(place_set: PlaceSet) -> str:
    """What makes two sets one: the place they name (`named_place`), and for a set read on
    one end alone (`PlaceSet.end`), that end too. Use only the place for a set that reads
    on either end."""
    place = named_place(place_set)
    return place if place_set.end is None else f"{place}@{place_set.end}"


def part_sets(state: ResolveState) -> dict[str, PlaceSet]:
    """The place sets the part names, by place key, in query order.

    Texts that name one place are one set, which states what any of them says of the
    place, in whatever order they come. It expands when any text's set does: it takes that
    set's kind, members and graph label, so a group's node pinned by dcid beside the
    group's name is the group. Its reading is the members when any text asked for them. Its
    name is the identity of its first text that is no pin, else of its first text, so a
    refusal quotes it in the request's words (`ResolveState.words_of`).
    """
    texts: dict[str, list[PlaceSet]] = {}
    for name in state.entities:
        place_set = state.place_sets.get(name)
        if place_set is not None:
            texts.setdefault(place_key(place_set), []).append(place_set)
    sets: dict[str, PlaceSet] = {}
    for key, named in texts.items():
        # The first text's set that expands, else the first text's.
        whole = next((place_set for place_set in named if place_set.expands), named[0])
        asked = any(place_set.reading == "members" for place_set in named)
        sets[key] = dataclasses.replace(
            whole,
            name=next((s.name for s in named if pin_label(state, s.name) is None), named[0].name),
            reading="members" if asked else whole.reading,
        )
    return sets


def requests_members(state: ResolveState, name: str, axis: RoleAxis) -> bool:
    """Whether `name` requests its members on `axis`. A resolution with member reading
    (`Resolved.reading`) applies to every axis. Otherwise use the axes specified at the
    door (`role_text.asks_members`), or every axis for a member reading without a direction."""
    resolution = None if state.rcl is None else state.rcl.resolutions.get(name)
    if isinstance(resolution, Resolved | Group) and resolution.reading == "members":
        return True
    roles = state.entity_roles.get(name) or ()
    return asks_members(roles, axis, asked=state.place_sets[name].reading == "members")


def pin_label(state: ResolveState, name: str) -> str | None:
    """The graph's label for the dcid the caller pinned `name` to, or `None` when `name`
    is no pin. A pin's text is only the key the caller pinned the dcid under."""
    resolution = None if state.rcl is None else state.rcl.resolutions.get(name)
    return resolution.entity.name if isinstance(resolution, PinnedResolved) else None


def members_asked(
    state: ResolveState,
    sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]],
    named: Mapping[str, PlaceSet],
) -> frozenset[str]:
    """The place keys in `sets` requested as members, where
    `named` is every set of the part (`part_sets`).

    A set named for its members is one. So is a set a `rank` runs over, since one place
    cannot be ranked. A rank runs over a set when it is over the axis the set fills, where
    a subject fills `place`, when it is over `place`, `origin` or `destination` on a
    subject-only shape, where all three name the subject, and when it is over `place` and
    the set is the only one of the part that expands. A rank over `category` or `year`,
    and an aggregate, ask for no members.
    """
    ranked = {
        operation.over
        for operation in state.operations
        if operation.verb == "rank" and operation.over in ("place", "origin", "destination")
    }
    expanding = {key for key, place_set in named.items() if place_set.expands}
    asked: set[str] = set()
    for role_key, placed in sets.items():
        over_axis = bool(ranked) if role_key == "observationAbout" else role_key in ranked
        for place_set in placed:
            only_set = "place" in ranked and expanding == {named_place(place_set)}
            if place_set.reading == "members" or over_axis or only_set:
                asked.add(place_key(place_set))
    return frozenset(asked)


def _node_kind(state: ResolveState, place_set: PlaceSet) -> Kind | None:
    """The kind of the entity resolved to `place_set`'s node, found by dcid since a pinned
    place's set is named by its graph label and its resolution by the caller's text
    (`part_sets`), else the kind of the node's graph types (`entity_kind`)."""
    node = place_set.node
    if node is None:
        return None
    resolutions = state.rcl.resolutions.values() if state.rcl is not None else ()
    return next(
        (
            resolution.entity.kind
            for resolution in resolutions
            if isinstance(resolution, Resolved) and resolution.entity.dcid == node.dcid
        ),
        entity_kind(node.graph_types) if node.graph_types else None,
    )


def place_set_kinds(
    state: ResolveState,
    place_set: PlaceSet,
    choice: SetChoice | None,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> frozenset[Kind | None]:
    """The entity kinds (`dfo_data_tools.indexes.entity_resolution.types.Entity.kind`) of every reading
    `place_set` can settle to on `roles` (`choice`, from `set_choices`), `None` for one
    nothing states.

    Members, and the total a dataset publishes for them (`whole_places`), have the kind of the
    graph type the members share (`PlaceSet.member_type`, read as the resolver reads a
    node's types). A node has its kind (`_node_kind`). A group that can settle whole at
    a node the roles admit has both kinds, since the Spec's read decides which it binds: the
    EU's members are countries and its node an organisation. A party closure
    (`PlaceSet.party_closure`) has its node's kind, the party the request named. A set with no
    reading has no kind."""
    members = entity_kind((place_set.member_type,)) if place_set.member_type else None
    if choice is None:
        return frozenset()
    if place_set.party_closure:
        return frozenset({_node_kind(state, place_set)})
    if choice == "members":
        return frozenset({members})
    if choice == "node":
        return frozenset({_node_kind(state, place_set)})
    node = place_set.node
    if node is not None and _node_admitted(node, roles, admits=admits, index=index):
        return frozenset({members, _node_kind(state, place_set)})
    return frozenset({members})


def fills_with_kind(
    state: ResolveState,
    shape: ShapeDraft,
    assignment: PlaceAssignment,
    where: Mapping[RoleAxis, str],
) -> bool:
    """Whether `assignment` fills every axis of `where` with sets of the named kind, as
    `parties_of_kind` reads it. Return `True` for an empty `where`."""
    names = role_names_by_axis(shape)

    def admits(key: EntityRoleKey, graph_type: str) -> bool:
        role = "observationAbout" if key == "observationAbout" else names[key]
        return state.node_admissions.get((role, graph_type), True)

    index = get_index()
    choices = set_choices(assignment, admits=admits, index=index)
    return all(
        bool(sets := assignment.sets.get(axis))
        and all(
            place_set_kinds(
                state,
                place_set,
                choices[place_key(place_set)],
                assignment.roles_of(place_set),
                admits=admits,
                index=index,
            )
            == {kind}
            for place_set in sets
        )
        for axis, kind in where.items()
    )


def stated_party_words(state: ResolveState) -> tuple[PartyWord, ...]:
    """The words declared datasets name a party for (`DatasetDeclaration.party_words`) that
    the part states (`bind_repair.word_stated`, read in its variable and typed qualifier
    phrases) on a flow axis the request leaves unnamed: no name of the part is directed to
    it, no operation runs across it, and the part does not ask every member of it
    (`ResolveState.open_axes`), while a name is directed to each axis of the declaration's
    `where`. Each declaration once, in index order.

    Recall searches the part's text without these words as it does without a stated word
    (`interpret.recall`), and intake reads the place set of each one's party
    (`ResolveState.party_sets`). "Multilateral ODA to Kenya" states "multilateral" on the
    unnamed provider axis. "multilateral ODA from France" and `"multilateral ODA to Kenya by
    donor"` name or open it, and "multilateral ODA" names no recipient for the word's `where`
    to read. A part read without party words (`ResolveState.party_words_off`) states
    none."""
    if state.party_words_off:
        return ()
    index = get_index()
    directed = {role.axis for name in state.entities for role in state.entity_roles.get(name) or ()}
    taken = directed | {operation.over for operation in state.operations} | state.open_axes
    declared: list[PartyWord] = []
    for dataset in index.datasets.values():
        declared.extend(
            named
            for named in dataset.party_words
            if named.axis not in taken
            and directed.issuperset(named.where)
            and named not in declared
        )
    return tuple(named for named in declared if part_states(state, named.word))


def part_states(state: ResolveState, word: str) -> bool:
    """Whether the part states the casefolded `word`, one a declared dataset states of its
    rows or names a party for, as a modifier of its measure (`bind_repair.word_stated`),
    read in its variable and typed qualifier phrases."""
    return word_stated(word, (state.variable, *(coded.phrase for coded in state.qualifiers or ())))


def party_words_on_shape(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PartyWord, ...]:
    """The words of the part (`stated_party_words`) that name a party on `shape` beside the
    named places `assignment` gives it.

    A word names its party on a role-bearing shape when every dataset the shape answers from
    (`measure_election.declared_datasets`) declares it for the shape's measured property, the
    named places fill the axes of its `where` with parties of the kind it names
    (`fills_with_kind`), intake read the party's place set (`ResolveState.party_sets`), and
    the shape declares the word's axis and no place fills it there, an undirected one
    included. The part states the word only on an axis the request leaves unnamed
    (`stated_party_words`). "Multilateral ODA to Kenya" names `DACMultilaterals`, the DAC's
    total of the multilateral organisations, as DAC2a's provider, as "ODA from multilaterals
    to Kenya" does, and names no party on a CRS shape, whose datasets declare none.

    The word must also stand apart from any word the shape does not read
    (`_beside_words_read`): "multilateral development bank ODA to Kenya" names a kind of
    lender no table declares, so the word names no party there."""
    if not state.party_sets or not is_role_bearing(shape):
        return ()
    datasets = declared_datasets(shape, get_index())
    if not datasets:
        return ()
    unnamed = role_names_by_axis(shape).keys() - assignment.sets.keys()
    stated = stated_party_words(state)

    def holds(named: PartyWord) -> bool:
        return (
            named in stated
            and named.party in state.party_sets
            and named.axis in unnamed
            and named.measured_property == shape.meas_prop_dcid
            and all(named in dataset.party_words for dataset in datasets[1:])
            and fills_with_kind(state, shape, assignment, named.where)
            and _beside_words_read(state.variable, shape, named.word)
        )

    return tuple(named for named in datasets[0].party_words if holds(named))


def _beside_words_read(variable: str, shape: ShapeDraft, word: str) -> bool:
    """Whether `shape` reads every word of `variable` next to an occurrence of the
    casefolded `word`, with no separator between them. A phrase of the shape's code
    systems or a measure value (`qualifier_match.read_by_vocabulary`) reads the words it
    spans. A function word, a connective, an amount or data noun, a flow verb
    (`function_words`), a word of the plain name of a code system the shape declares, and a
    word that system's default reads (`DefaultDeclaration.when_named`) are read anywhere.

    "Multilateral" stands beside "ODA", a DAC2a aid type, in "net multilateral ODA" and
    beside "aid", DAC2a's "aid type", in "multilateral aid". In "multilateral development
    bank ODA" and "multilateral education aid" it stands beside a word a DAC2a shape does
    not read."""
    index = get_index()
    vocabulary = shape_vocabulary(shape)
    (reading,) = read_by_vocabulary(
        [variable],
        index,
        get_measure_index(),
        vocabularies=[vocabulary],
        datasets={vocabulary: shape_datasets(shape, index)},
    )
    spans = reading.by_vocabulary[vocabulary].spans
    declarations = [index.declarations[prop] for prop in vocabulary if prop in index.declarations]
    known = set(FUNCTION_WORDS | CONNECTIVES | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS)
    for declaration in declarations:
        known |= {token.text.casefold() for token in word_tokens(declaration.plain_name)}
        for default in declaration.defaults:
            known |= {named.casefold() for named in default.when_named}

    def read(token: Token) -> bool:
        return token.text.casefold() in known or any(
            span.start <= token.start and token.end <= span.end for span in spans
        )

    tokens = tokenize(variable)
    return all(
        read(tokens[beside])
        for position, token in enumerate(tokens)
        if token.kind == "word" and token.text.casefold() == word
        for beside in (position - 1, position + 1)
        if 0 <= beside < len(tokens) and tokens[beside].kind == "word"
    )


class PlacedRoles(NamedTuple):
    """The query's places assigned to a shape's roles, or the refusal (`placed_roles`),
    with the part's region record the assignment settles (`with_region_residuals`): None
    where it binds no recipient region or the part's scope selection already has one."""

    assignment: PlaceAssignment | PlaceRoleRefusal
    region_record: AxisRecord | None = None


def _region_sets(assignment: PlaceAssignment) -> tuple[tuple[PlaceSet, PartyRow], ...]:
    """Each recipient set of `assignment` with members, with the total that sums them
    with residuals (`PartyRow.sums_members`, `PartyRow.residuals`)."""
    parties = get_index().parties
    found = []
    for place_set in assignment.sets.get("destination", ()):
        total = None if place_set.total is None else parties.get(place_set.total)
        if place_set.members and total is not None and total.sums_members and total.residuals:
            found.append((place_set, total))
    return tuple(found)


def region_selection(state: ResolveState, assignment: PlaceAssignment) -> tuple[str, Entry | None]:
    """The region option the part's recipient sets take (`scope.region`), and the entry
    that settled it, None for the default.

    An explicit region entry wins. Next comes a set the request names for its members
    ("African countries"), which makes an explicit members-only entry from the request's
    words for it, then a included entry, then the default, the members and residuals. The residuals have only
    where the part sums the recipients (`region.sums_recipients`). Elsewhere the part takes
    the members alone by default, whatever an entry asked."""
    entries = state.scope_selection.entries_on("region")
    named = next(
        (place_set for place_set, _ in _region_sets(assignment) if place_set.reading == "members"),
        None,
    )
    if entries and entries[0].provenance == "explicit":
        entry: Entry | None = entries[0]
    elif named is not None:
        entry = _members_entry(state, named)
    else:
        entry = entries[0] if entries else None
    wanted = REGION_MEMBERS_AND_RESIDUALS if entry is None else entry.option_id
    if wanted == REGION_MEMBERS_AND_RESIDUALS and not sums_recipients(state.operations):
        return REGION_MEMBERS_ONLY, None
    return wanted, entry


def with_region_residuals(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> tuple[PlaceAssignment, AxisRecord | None]:
    """`assignment` with the residuals each recipient set binds beside its members where
    the part takes `region:members_and_residuals` (`region_selection`): those its total
    counts that a dataset `shape` answers from publishes on the recipient axis
    (`region.published_residuals`), in `PlaceAssignment.residuals`.

    A shape that binds a recipient region settles the part's region record, with the entry
    that settled it, returned beside the assignment while the part's scope selection
    (`ResolveState.scope_selection`) contains none. The first one written stands. An entry
    read from the request's words rides on the record, and `scope.build.build_part_scope`
    applies it where the answer's identity has the option the record settled.

    A recipient set with an OECD reading (`PlaceSet.oecd`, a graph region the OECD counts
    with other members) on a shape answering from a dataset that counts the OECD's region
    (`region.counts_oecd_region`) reads as the OECD's region where the part takes the
    members and residuals: its DAC members, total and registry group replace the graph
    region's. Elsewhere it keeps the graph region's members, as a ranking over the region
    does."""
    index = get_index()
    datasets = shape_part_datasets(shape, index)
    as_oecd = _with_oecd_readings(assignment, datasets)
    regions = _region_sets(as_oecd)
    if not regions:
        return assignment, None
    option, entry = region_selection(state, as_oecd)
    record = None
    if "region" not in state.scope_selection.records:
        record = AxisRecord(
            axis="region",
            rule=REGION_RULE,
            active=option,
            provenance="default" if entry is None else entry.provenance,
            entry=entry,
        )
    if option != REGION_MEMBERS_AND_RESIDUALS:
        return assignment, record
    residuals = {
        place_key(place_set): found
        for place_set, total in regions
        if (found := published_residuals(total, datasets=datasets, index=index))
    }
    return (dataclasses.replace(as_oecd, residuals=residuals) if residuals else as_oecd), record


def _with_oecd_readings(assignment: PlaceAssignment, datasets: Collection[str]) -> PlaceAssignment:
    """`assignment` with each recipient set that has an OECD reading (`PlaceSet.oecd`) whose
    region one of `datasets` counts (`region.counts_oecd_region`) replaced by that reading
    on every role it fills. The reading keeps the set's node, the reading asked of it and
    the end it is read on, so its place key is the set's."""
    index = get_index()
    readings = {
        place_key(place_set): dataclasses.replace(
            place_set.oecd, reading=place_set.reading, end=place_set.end
        )
        for place_set in assignment.sets.get("destination", ())
        if place_set.oecd is not None
        and place_set.oecd.total is not None
        and (total := index.parties.get(place_set.oecd.total)) is not None
        and counts_oecd_region(total, datasets=datasets, index=index)
    }
    if not readings:
        return assignment
    return dataclasses.replace(
        assignment,
        sets={
            key: tuple(readings.get(place_key(s), s) for s in sets)
            for key, sets in assignment.sets.items()
        },
    )


def _members_entry(state: ResolveState, place_set: PlaceSet) -> Entry:
    """The explicit members-only entry a set named for its members makes, read from the
    request's words for it, at their offset in the text the part's scope was read from
    (`ScopeState.origin_of`)."""
    return Entry(
        axis="region",
        option_id=REGION_MEMBERS_ONLY,
        provenance="explicit",
        origin=state.scope_selection.origin_of(state.words_of(place_set.name)),
    )


def in_axis_order(assignment: PlaceAssignment) -> PlaceAssignment:
    """`assignment` with its sets destination first, the order `assign_named_places` gives."""
    sets = assignment.sets
    ordered = {axis: sets[axis] for axis in ("destination", "origin") if axis in sets}
    return dataclasses.replace(assignment, sets=ordered)


def named_wholes(
    state: ResolveState, shape: ShapeDraft, assignment: PlaceAssignment
) -> PlaceAssignment:
    """`assignment` with the sets of each whole population a text names
    (`ResolveState.whole_named`) on its side, after any place named there, on a role-bearing
    `shape` that declares that side. Such a text names its parties as any named party does:
    `"official donors to Ethiopia"` binds `"Official Donors, Total"`, and `"France and official
    donors to Ethiopia"` binds France beside it. If there are no data for the total, the answer
    departs `entity_unavailable` for it or refuses, as for any party. A text the request's
    words direct to the side other than its population's is refused before any shape binds
    (`phase_intake._phase_check_entities`).

    A side that has one population alone reads it whole where every dataset the shape
    answers from (`measure_election.declared_datasets`) marks it whole
    (`whole_reading.whole_population`), and the assignment includes that reading
    (`PlaceAssignment.whole`). It is a label: the side binds the same parties either way. The
    Spec reads it again over its window (`spec_build.answer_identity`), as a resubmit of
    the Spec does, so the label depends only on the identity and its roles. A
    side no place is named on stays unnamed where, for every population named on it, no
    dataset the shape answers from publishes its total and every party they report there is
    of a class it covers (`whole_totals.covers_unpublished`), as the CRS's recipients do for
    "all recipients": summing that side covers every party in the population. A side
    where one population covers and another does not (`"official donors and all donors"` on
    the CRS) binds both as named parties. The assignment includes the sides left unnamed
    (`PlaceAssignment.unnamed_wholes`), where each population states itself
    (`whole_totals.whole_total_unpublished_facts`) in place of a `role_scope_defaulted`
    warning that the request named nothing there.

    A population reads only the parties the shape's datasets count on its side
    (`official_members`): on DAC2a, whose every variable counts official finance alone,
    `"all donors"` and `"all donors including private"` read `DACOfficialDonors`."""
    if not state.whole_named or not is_role_bearing(shape):
        return assignment
    declared = role_names_by_axis(shape)
    datasets = [dataset.id for dataset in declared_datasets(shape, get_index())]
    parties = get_index().parties
    populations = {
        text: official_members(dcids, datasets=datasets)
        for text, dcids in state.whole_named.items()
    }
    covered: dict[RoleAxis, bool] = {}
    for dcids in populations.values():
        axis = parties[dcids[0]].sole_axis()
        if axis in declared and axis not in assignment.sets:
            covered[axis] = covered.get(axis, True) and covers_unpublished(
                dcids, datasets=datasets, variables=tuple(shape.sv_arc_facts or ())
            )
    unnamed = frozenset(axis for axis, covers in covered.items() if covers)
    sets = dict(assignment.sets)
    named: dict[RoleAxis, list[tuple[str, ...]]] = {}
    for dcids in dict.fromkeys(populations.values()):
        axis = parties[dcids[0]].sole_axis()
        if axis not in declared or axis in unnamed:
            continue
        named.setdefault(axis, []).append(dcids)
        sets[axis] = (*sets.get(axis, ()), *(state.whole_sets[dcid] for dcid in dcids))
    if not named:
        return dataclasses.replace(assignment, unnamed_wholes=unnamed)
    whole = next(
        (
            reading
            for axis, populations in named.items()
            if axis not in assignment.sets and len(populations) == 1
            if (reading := whole_population(populations[0], datasets=datasets)) is not None
        ),
        None,
    )
    return in_axis_order(
        dataclasses.replace(
            assignment,
            sets=sets,
            open_axes=assignment.open_axes - named.keys(),
            whole=whole,
            unnamed_wholes=unnamed,
        )
    )


def official_members(dcids: tuple[str, ...], *, datasets: Sequence[str]) -> tuple[str, ...]:
    """`dcids`, a whole population's parties, less each that every one of `datasets`
    publishing it excludes from each of its variables
    (`dfo_data_tools.indexes.code_index.views.donor_classes.table_exclusions`), where some of the population is left: on
    DAC2a the private providers' total leaves `"all donors"`, which then reads the official providers'
    total. A population every party of which is excluded keeps them all, and binds as a named
    party with no data."""
    index = get_index()
    excluded = table_exclusions(index)

    def left_out(dcid: str) -> bool:
        party = index.parties[dcid]
        tables = [table for table in datasets if party.publishes(party.sole_axis(), (table,))]
        return bool(tables) and all(dcid in excluded.get(table, ()) for table in tables)

    kept = tuple(dcid for dcid in dcids if not left_out(dcid))
    return kept or dcids


def named_whole_axes(state: ResolveState) -> frozenset[RoleAxis]:
    """The side of each whole population a text of the part names (`ResolveState.whole_named`),
    the one axis the code index publishes its parties on."""
    parties = get_index().parties
    return frozenset(parties[dcids[0]].sole_axis() for dcids in state.whole_named.values())


def with_party_closures(
    shape: ShapeDraft, sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]]
) -> dict[EntityRoleKey, tuple[PlaceSet, ...]]:
    """`sets` with each origin set that names one party read with its `parentEntity`
    descendants the datasets `shape` answers from publish there
    (`CodeIndex.party_closure`, `PlaceSet.party_closure`): "UK aid" on IATI binds the
    Foreign, Commonwealth and Development Office's rows. A set whose closure is its node
    alone, as every party's is on the CRS, which does not list any agency, binds its node, and a set
    that expands or fills the destination axis too does not take any closure."""
    origin = sets.get("origin", ())
    if not origin:
        return dict(sets)
    index = get_index()
    datasets = shape_part_datasets(shape, index)
    elsewhere = {place_key(s) for key, placed in sets.items() if key != "origin" for s in placed}

    def closed(place_set: PlaceSet) -> PlaceSet:
        node = place_set.node
        if node is None or place_set.expands or place_key(place_set) in elsewhere:
            return place_set
        parties = index.party_closure(node.dcid, axis="origin", datasets=datasets)
        if parties == (node.dcid,):
            return place_set
        return dataclasses.replace(place_set, members=parties, party_closure=True)

    return {**sets, "origin": tuple(closed(place_set) for place_set in origin)}


def closures_reported_apart(
    state: ResolveState, shape: ShapeDraft, sets: Mapping[EntityRoleKey, tuple[PlaceSet, ...]]
) -> frozenset[str]:
    """The place keys of the party closures in `sets` (`PlaceSet.party_closure`) whose
    parties two or more reporting organisations of one dataset `shape` answers from that
    declares `members_report_overlapping_accounts` file at the part's places within its
    requested window (`coverage_series.reporters_at`). Their accounts can count one flow twice,
    so omit their `EntityGroup`. Read each party separately regardless of who files it.
    Include the group if one organisation files its parties, so a planner can sum them.
    An explicit aggregate over origin or place sums them either way and lists the reporting
    organisations it includes."""
    closures = [s for placed in sets.values() for s in placed if s.party_closure]
    if not closures or any(
        operation.verb == "aggregate" and operation.over in ("origin", "place")
        for operation in state.operations
    ):
        return frozenset()
    index = get_index()
    overlapping = [
        index.provenances_of(dataset)
        for dataset in shape_part_datasets(shape, index)
        if reports_overlapping_accounts(index, dataset)
    ]
    return frozenset(
        place_key(closure)
        for closure in closures
        if any(
            len(reporters_at(state, shape, {**sets, "origin": (closure,)}, provenances=members)) > 1
            for members in overlapping
        )
    )


# The readings one Spec can give a set: one of node or members, or either, which the
# Spec's read decides (`set_choices`). A set read whole binds its node or its total.
type SetChoice = Literal["node", "members", "either"]


def whole_places(
    place_set: PlaceSet,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> tuple[str, ...]:
    """The places that can read `place_set` whole on `roles`, in the order a Spec tries them:
    its node when every role admits it (`_node_admitted`), then its total (`PlaceSet.total`) when
    every role is a flow axis. A total is admitted by no type: the Spec's read decides whether
    its dataset publishes the total on the role."""
    wholes: list[str] = []
    node = place_set.node
    if node is not None and _node_admitted(node, roles, admits=admits, index=index):
        wholes.append(node.dcid)
    if place_set.total is not None and roles and "observationAbout" not in roles:
        wholes.append(place_set.total)
    return tuple(wholes)


def _roles_take(node: PlaceNode, roles: Sequence[EntityRoleKey], *, index: CodeIndex) -> bool:
    """Whether every flow role of `roles` takes `node` by its kind under the code index
    `index` (`role_kinds.role_takes`), the rule a resubmit and the Datasets mint refuse a
    bound entity by, so no answer binds a node its resubmit refuses. DAC and CRS data
    never list a continent or subregion as a provider. The kind is the resolver's
    (`PlaceNode.kind`), else the one its graph types give. The subject role takes any node."""
    kind = node.kind
    if kind is None:
        kind = entity_kind_of(node.dcid, node.graph_types, code_index=index)
    return all(
        role_takes(node.dcid, kind, role, code_index=index)
        for role in roles
        if role != "observationAbout"
    )


def _node_admitted(
    node: PlaceNode,
    roles: Sequence[EntityRoleKey],
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> bool:
    """Whether every role of `roles` admits `node`: its range admits one of the node's
    types (`admits`), and a flow role takes the node's kind (`_roles_take`)."""
    return all(
        any(admits(role, graph_type) for graph_type in node.graph_types) for role in roles
    ) and _roles_take(node, roles, index=index)


def set_choices(
    assignment: PlaceAssignment,
    *,
    admits: Callable[[EntityRoleKey, str], bool],
    index: CodeIndex,
) -> dict[str, SetChoice | None]:
    """The readings one Spec can give each set of `assignment`, by place key, where
    `admits(role key, graph type)` says whether a role admits a type and `index` is the code
    index whose parties say which kinds each flow role takes (`_roles_take`).

    A reading is used only on roles that admit its type. A set requested as members
    reads its members when every role it fills admits their type, and has no reading
    otherwise. Any other set with members can read them when every role it fills admits their
    type, and can read itself whole (`whole_places`) at its node when every role admits one of the
    node's types or at its total on flow roles: `either` when it can read both ways, its node
    when only the node is admitted, its members when it cannot read whole, and no reading
    when neither qualifies. A set with no member reads its node, and a set with no node its
    members, when admitted. Members that do not share any stated type are admitted on no role, as role
    admission judges them (`phase_intake._admission_types`). A node is read only on flow roles
    that take its kind (`_roles_take`), so a set with no member whose node no role takes has no
    reading. A party closure (`PlaceSet.party_closure`) reads its parties, the node among them
    where its datasets publish it, as one reading, since reading the node alone would drop its
    descendants' rows.
    """
    choices: dict[str, SetChoice | None] = {}
    for place_set in assignment.distinct_sets:
        key = place_key(place_set)
        roles = assignment.roles_of(place_set)
        node = place_set.node
        if place_set.party_closure:
            # Every party of a closure is one its datasets publish on the role.
            choices[key] = "members"
            continue
        if not place_set.members:
            choices[key] = "node" if node is None or _roles_take(node, roles, index=index) else None
            continue
        node_ok = node is not None and _node_admitted(node, roles, admits=admits, index=index)
        member_type = place_set.member_type
        members_ok = member_type is not None and all(admits(role, member_type) for role in roles)
        if key in assignment.members_asked:
            choices[key] = "members" if members_ok else None
        elif members_ok and whole_places(place_set, roles, admits=admits, index=index):
            choices[key] = "either"
        elif node_ok:
            choices[key] = "node"
        else:
            choices[key] = "members" if members_ok else None
    return choices


def contradicted_names(state: ResolveState, names: Iterable[str]) -> tuple[str, ...]:
    """The names in `names`, in order, one of whose stated directions the query's
    wording contradicts (`role_text.role_contradicted`): the occurrences the door tied the
    role to, else every occurrence in the role query."""
    return tuple(
        name
        for name in names
        if any(
            role_contradicted(role, query=state.role_query)
            for role in state.entity_roles.get(name) or ()
        )
    )
