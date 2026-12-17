from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from dfo_apis.search.binding.bind import claim_needs_walk, validate_requested_all_bindings
from dfo_apis.search.binding.bind_repair import (
    FiredDefault,
    apply_broad_readings,
    apply_declared_defaults,
    apply_named_exclusions,
    defaulted_slot_notes,
    defaulted_slots_named,
)
from dfo_apis.search.families.series.member_facts import MemberFacts, asserted_constraint_properties
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import identity_member_facts, shape_for_part
from dfo_apis.search.families.values.measure_election import (
    PartNotServed,
    RoleKeys,
    collapse_bindings,
    named_scope,
    part_source,
    without_values,
)
from dfo_apis.search.families.values.measure_families import MeasurePartition
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    canonical_pin_bindings,
    shape_invariants,
    sole_shared_value,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import SLOT_DEFAULTED
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    QualifierTie,
)
from dfo_apis.search.reading.model_reads.exclusion_read import LeftOut
from dfo_apis.search.reading.model_reads.extracted import slot_default_answers
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.resolve.election.admissibility import draft_evidence
from dfo_apis.search.resolve.election.rank_bind.menus import (
    _menu_choices,
    _unchosen_matches,
)
from dfo_apis.search.resolve.election.rank_bind.phase import (
    _with_named_values,
)
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _admit_qualifier_matches_against_elected_shape,
    _force_qualifier_bindings,
    _shape_qualifiers,
    _unheld_bound_codes,
)
from dfo_apis.search.resolve.election.rank_bind.query_records import (
    _elected_index,
    _open_breakdown_slots,
    _open_operation_slots,
)
from dfo_apis.search.resolve.election.sampled_claims import (
    sampled_claim_drafts,
    without_sampled_claims,
)
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.grounding.state_records import SlotDefaultDisclosure, for_shape
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
)
from dfo_apis.search.resolve.places.place_roles import (
    placed_roles,
)
from dfo_apis.search.resolve.places.wholes.coverage_series import holds_series
from dfo_apis.search.resolve.readings.closest_match import (
    words_name_elected_measure,
    words_name_offered_reading,
)
from dfo_apis.search.resolve.readings.named_source import with_named_source, without_dataset_drafts
from dfo_apis.search.resolve.readings.qualifier_readings import reading_for_shape
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.materialise.standard_members import (
    BreakdownDecision,
    family_totals,
    holds_broader_reading,
)
from dfo_apis.search.scope.axes.basis import BasisElection
from dfo_apis.search.scope.axes.sector import SECTOR_PROPERTIES, read_sector
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import BroadReading


def elected_measure_unnamed(state: ResolveState, result: RegionResult) -> bool:
    """Whether `result`, the final result of the pass `state` ran on a text naming sources
    alone (`ResolveState.sources_alone`), rests only on measures the request's words for
    the part's tables do not name.

    A result that includes specs rests on them: a definite answer on its one reading,
    whether or not the pass adopted the stand-in it answers on, and a candidates part on
    each reading it offers, so it keeps its candidates where the words name any of them
    (`closest_match.words_name_offered_reading`). A result with no specs, a refusal,
    rests on the election the pass settled, or the stand-in copy it adopted
    (`ResolveState.settled_measure_unnamed`), and no later rewrite of the shape draft
    changes that. A pass that refused before its election (`ResolveState.pre_election`
    unset) elected nothing. Read once, from the result the pass returns
    (`pipeline_phases._with_pass_facts`)."""
    words = state.sources_alone
    if words is None or state.pre_election is None:
        return False
    if result.specs:
        return not any(words_name_offered_reading(words, spec) for spec in result.specs)
    return state.settled_measure_unnamed


def _words_name_the_election(state: ResolveState) -> bool:
    """Whether the request's words for the part's tables (`ResolveState.sources_alone`) name
    the measure its settled shape states (`closest_match.words_name_elected_measure`), so
    a table named for its measure ("adolescent birth rate data") names it, and a publisher
    ("UNHCR data"), whose name does not give any words, names none. The rule reads
    the shape draft (`admissibility.draft_evidence`) and the codes the settled bindings
    bind on their what and how slots, the slots `closest_match.reading_inputs` reads on an
    answer."""
    bound_codes = (
        code
        for binding in state.bindings
        if binding.axis in ("what", "how")
        for code in binding.value_dcids
    )
    return words_name_elected_measure(
        state.sources_alone or "",
        evidence=draft_evidence(state.shape_draft, {}, state.denominator_reads),
        bound_codes=dict.fromkeys(bound_codes),
    )


def _elect(state: ResolveState) -> None:
    """Elect the highest-ranked of the menu shapes stated as the reading the model chose
    (`_elected_index`), so every later reader of the election sees one index, and keep the
    reply's drafts as the binder wrote them, before any grounding on a shape
    (`ResolveState.reply_drafts`, `bind._UniversalBindOutput.drafted`), which vetting
    settles in their place on `ResolveState.bind_result`."""
    state.elected_index = _elected_index(state)
    state.shape_draft = state.capped_shapes[state.elected_index]
    drafted = state.bind_result.drafted
    state.reply_drafts = tuple(state.bind_result.bindings if drafted is None else drafted)


def _place_binder(state: ResolveState) -> Callable[[ShapeDraft], PlacedRoles]:
    """The query's places assigned to a shape, with the region record they settle, without
    writing to the state (`place_roles.placed_roles`)."""
    return lambda shape: placed_roles(state, shape)


@dataclass(frozen=True)
class SettledShape:
    """The election's bindings of one shape under one reply's drafts (`settle_shape`), with
    every record and refusal they give, for `_install` to put on the state."""

    # The reply's drafts settled on the shape (`_settle_reply`).
    reply: _SettledReply
    # The shape naming the dataset the part is served from under the reply's bindings
    # (`_name_served_dataset`), else the shape as given.
    served: ShapeDraft
    # The reply's bindings with the dataset `served` names bound on the source
    # (`with_named_source`): the bindings binding repair starts from.
    bindings: list[SlotBindingDraft]
    # The codes the reply's bindings bind that no table of a source-scoped part includes
    # (`_unheld_bound_codes`). The part refuses ``qualifier_not_bound`` on them, and binding
    # repair does not run.
    unheld: tuple[ResolvedQualifier, ...] = ()
    # The part's region record the places settled while the served dataset was named
    # (`place_assignment.PlacedRoles.region_record`), None where none was read or none settles.
    region_record: AxisRecord | None = None
    # Binding repair (`_settle_repair`). None where `unheld` refuses.
    repair: _RepairedBindings | None = None

    @property
    def refusal(self) -> Literal["unheld_codes", "asked_in_full", "not_served"] | None:
        """Return the reason for refusal, if any.

        A code may be absent from every table in scope (`unheld`), the variables for the
        publisher code may fix a slot requested in full to one value
        (`_RepairedBindings.asked_in_full`), or no table may serve the settled bindings
        (`_SettledBindings.served`)."""
        if self.unheld:
            return "unheld_codes"
        assert self.repair is not None  # `settle_shape` repairs every shape vetting admits
        if self.repair.asked_in_full:
            return "asked_in_full"
        assert self.repair.settled is not None  # set wherever the publisher code admits
        return None if self.repair.settled.served else "not_served"


type RoleStageRule = Literal["measure", "slot_default", "named_member", "partition", "pin"]
"""The rule of the role-key stage that bound a slot (`_SettledBindings.authored`)."""


type BindingProvenance = Literal[
    "mentioned",
    "text_recognized",
    "stray",
    "named_exclusion",
    "when_named",
    "requested_all",
    "named_member",
    "when_open",
    "when_bound_under",
    "sole_option",
    "measure",
    "slot_default",
    "partition",
    "pin",
    "engine",
]
"""Where a settled binding came from (`binding_provenance`): the reply's own value
(``mentioned``), a code the query's text reads (``text_recognized``), a value the reply
drafted on a slot the elected reading lacks (``stray``), a value a left-out stretch names
(``named_exclusion``), a declared default by the trigger that fired it (``when_named``,
``when_bound_under``, ``when_open``), a slot asked for in full (``requested_all``), a
slot's one value (``sole_option``), or the rule of the role-key stage that bound it
(`RoleStageRule`). ``engine`` is any other engine rule: the values a family or a series
code's StatVars share, and the source the served dataset names."""


NAMED_PROVENANCE: frozenset[BindingProvenance] = frozenset(
    {
        "mentioned",
        "text_recognized",
        "stray",
        "named_exclusion",
        "when_named",
        "requested_all",
        "named_member",
    }
)
"""The provenances under which the question names a slot. Its words, or the reply reading
them, chose the binding. A default that fired on an open slot or under a binding's scope,
a sole option, the measure election, a pin and the other engine rules leave the slot
unnamed."""


def binding_provenance(
    settled: SettledShape, *, stray_properties: frozenset[str] = frozenset()
) -> dict[str, BindingProvenance]:
    """Where each binding `settled` leaves came from, by property: each slot it binds a
    value on, and each it leaves open as asked for in full. `stray_properties` are those the
    drafts included as stray drafts (`ResolveState.stray_drafts`). Empty for a settling that
    refused before binding repair settled its places.

    Each rule after the reply binds only a slot the rules before it leave open, save a
    declared default, which replaces a broader value the question does not name, and the
    query's codes, which replace the reply's. So the first rule that bound a slot, read from
    the last stage back, names it: the role-key stage (`_SettledBindings.authored`), a
    declared default, a left-out stretch, values shared by the family or the variables
    for the publisher code, the query's codes, a sole option, a stray draft, or the reply."""
    repair = settled.repair
    if repair is None or repair.settled is None:
        return {}
    fired = {
        prop: fired.trigger
        for fired in repair.fired_defaults
        if (prop := fired.entry.property_dcid) is not None
    }
    excluded = {prop for _phrase, prop, _value in repair.named_exclusions}
    shared = _bound_properties(repair.member_bindings) - _bound_properties(settled.bindings)
    reply = {b.property_dcid: b for b in settled.reply.bindings if b.property_dcid is not None}
    found: dict[str, BindingProvenance] = {}
    for binding in repair.settled.bindings:
        prop = binding.property_dcid
        if prop is None:
            continue
        if binding.evidence == "requested_all":
            found[prop] = "requested_all"
        elif not binding.value_dcids:
            continue
        elif prop in repair.settled.authored:
            found[prop] = repair.settled.authored[prop]
        elif prop in fired:
            found[prop] = fired[prop]
        elif prop in excluded:
            found[prop] = "named_exclusion"
        elif prop in shared:
            found[prop] = "engine"
        elif prop in settled.reply.text_recognized_properties:
            found[prop] = "text_recognized"
        elif (drafted := reply.get(prop)) is None or not drafted.value_dcids:
            found[prop] = "engine"
        elif drafted.evidence == "sole_option":
            found[prop] = "sole_option"
        elif prop in stray_properties:
            found[prop] = "stray"
        else:
            found[prop] = "mentioned"
    return found


def _settle_vetted(
    state: ResolveState,
    shape: ShapeDraft,
    drafts: Sequence[SlotBindingDraft],
    assign_places: Callable[[ShapeDraft], PlacedRoles],
) -> SettledShape:
    """Vet the reply's `drafts` on the elected `shape`, writing nothing to `state`: settle
    them on the shape (`_settle_reply`), name the dataset the part is served from under
    them, and find codes absent from all tables in the part's source scope. The result has no
    binding repair (`SettledShape.repair`).

    A part with a source scope refuses ``qualifier_not_bound`` when no row of its tables
    has a code the bindings bind (`_unheld_bound_codes`), naming those codes and, since it
    judges no answer, each requirement only an answer can meet
    (`requirements.settle_unanswered`), as every refusal of this stage does. A code term
    the elected shape's reading cannot apply in full refuses once the bindings are
    final, with the elected shape as its near match (`qualifier_admission._unavailable_qualifiers`).
    The elected shape then names the dataset the part is served from wherever its unnamed
    identity would resolve to another at the mint (`_name_served_dataset`), so every later
    read of the part's family names it, from the named places' role keys
    (`assign_places`), which bind no total on a side the part leaves unnamed. Binding
    repair names it again under the bindings it leaves, and refuses a part none of whose
    tables has a row for them (`_settle_query_places`). Every one of these decisions reads
    the final bindings (`_settle_reply`): the model's drafts, vetted, with the query's
    forced codes, settled against the shape the model bound from. This is the first point
    the elected shape is known, and every reader of the part's dataset comes after it, so
    an opt-in table that candidacy withheld from an unnamed part is the part's dataset
    before its invariants, its source binding or its family are read.
    Every drafted binding on the source is discarded. The dataset the elected shape
    names (`ShapeDraft.named_dataset`) binds the source (`with_named_source`): the one
    dataset the part's scope leaves it, or the one opt-in dataset that alone may answer
    the shape. Invalid ``requested_all`` claims are demoted. Only validated phrases
    suppress defaults and dropped-qualifier warnings.
    An operation over a category slot, or a breakdown phrase naming one, opens that slot
    as a valid claim whether or not bind made one.
    """
    reply = _settle_reply(state, shape, drafts)
    # The places are assigned only where several tables could serve, and the region record
    # they settle rides on the result.
    records: list[AxisRecord] = []

    def role_keys() -> RoleKeys:
        placed = assign_places(shape)
        if placed.region_record is not None:
            records.append(placed.region_record)
        return _query_role_keys(placed.assignment)

    # Binding repair can still change the codes, so a part no table serves under these
    # bindings is refused once the repair has run (`_settle_query_places`).
    try:
        served = _name_served_dataset(state, shape, reply.bindings, role_keys)
    except PartNotServed:
        served = shape
    unheld: tuple[ResolvedQualifier, ...] = ()
    if state.scope is not None:
        # The part's tables have every code it binds, the model's and the forced query
        # matches alike. A claim a recall sample alone backs binds none yet.
        unheld = _unheld_bound_codes(without_sampled_claims(reply.bindings), served)
    return SettledShape(
        reply=reply,
        served=served,
        bindings=with_named_source(reply.bindings, served),
        unheld=unheld,
        region_record=next(iter(records), None),
    )


@dataclass(frozen=True)
class _SettledReply:
    """A reply's drafts settled on one shape (`_settle_reply`), with what the settling
    records of the query's qualifiers."""

    # The settled bindings.
    bindings: list[SlotBindingDraft]
    # The dropped phrases a valid ``requested_all`` claim applies
    # (`bind.validate_requested_all_bindings`).
    applied_dropped_qualifier_phrases: frozenset[str]
    # The shape's qualifier ties, and the phrases of those one bound row satisfies.
    admitted_ties: tuple[QualifierTie, ...]
    elected_tie_phrases: frozenset[str]
    # The codes the model chose from a phrase's candidate menu that read the phrase
    # (`menus._menu_choices`), and the query's qualifier matches the shape admits
    # less those the choices read in place of.
    menu_choices: tuple[QualifierMatch, ...]
    admitted_qualifiers: tuple[QualifierMatch, ...]
    # The properties the query's text bound, and the sector properties that bound a
    # concept's grouping (`_bind_query_codes`, `_with_named_values`).
    text_recognized_properties: frozenset[str]
    grouped_properties: frozenset[str]
    # The sector axis record of each sector reading the query's codes bind, in order
    # (`scope.sector.read_sector`), for the part's scope selection.
    sector_records: tuple[AxisRecord, ...]
    # Each tie phrase the bindings leave unresolved, as its normalised phrase, its words and
    # the one property its rows name (`None` for several), in order.
    unresolved_ties: tuple[tuple[str, str, str | None], ...]
    # The reading the shape keeps of each two-reading span (`reading_for_shape`).
    readings: Mapping[QualifierReadings, QualifierMatch | None]


def _settle_reply(
    state: ResolveState, shape_draft: ShapeDraft, drafts: Sequence[SlotBindingDraft]
) -> _SettledReply:
    """Settle the reply's `drafts` on the shape the model bound from, writing nothing to
    `state`: the bindings, each tie phrase they leave unresolved, the reading the shape
    keeps of each two-reading span (`reading_for_shape`), which admission read, and the
    qualifier records `_install_reply` puts on the state.

    Each constraint slot of the shape the reply drafts nothing for gets an ``unbound``
    draft (`_with_every_slot_drafted`), so every later pass reads one draft per slot. The
    source drafts leave and invalid ``requested_all`` claims are demoted
    (`bind.validate_requested_all_bindings`). The binder applies it to its pick's drafts,
    and this pass keeps a claim only on a slot of the elected shape. Each slot
    whose taxonomy has one value and that the reply left unbound is claimed as that
    ``sole_option`` value (`_claim_single_member_slots`). A
    ``sole_option`` claim on a value the shape's population shows the slot a reading
    without leaves the slot unbound (`_validate_sole_option_bindings`), as does a value the
    headline measure already implies (`_unbind_implied_values`). A claim a recall
    sample alone backs stays bound, marked `SlotBindingDraft.sampled`, until the walk of the
    family confirms or refutes it (`place_bindings._judge_sampled_claims`). Every
    step after the implied values reads it open (`without_sampled_claims`). One value drafted
    on two properties that never appear together on a member keeps the property a measure noun pins
    (`_keep_the_noun_pinned_property`). An operation
    over a category slot opens that slot, and so does a breakdown phrase naming it ("by
    wealth quintile", `_open_breakdown_slots`), ahead of `bind_partition_values` in
    `_settle_role_bindings`, which leaves an opened slot open. Model tie choices are
    vetted against the model's bindings, and the query's qualifier matches the elected
    shape admits, with the codes the model chose from a phrase's candidate menu, are
    forced into the bindings (`_force_qualifier_bindings`). A slot still left ``unbound``,
    and not asked for in full, binds the one value of it the variable phrase names by its
    label or through a measure noun it names (`_with_named_values`), as text-recognised:
    "greenhouse gas emissions" binds `emittedThing` to GreenhouseGas whatever the reply
    drafted for it, and "GDP" binds ``activitySource`` to GrossDomesticProduction.
    """
    bindings = _with_every_slot_drafted(without_dataset_drafts(drafts), shape_draft)
    bindings, applied_dropped = validate_requested_all_bindings(
        bindings,
        state.dropped_qualifier_phrases,
        slot_keys=shape_draft.slot_keys,
    )
    bindings = _settle_sole_options(bindings, shape_draft)
    bindings = _unbind_implied_values(bindings, shape_draft)
    # The rules from here on read each claim a recall sample alone backs open, and the claims
    # return to the slots they leave open (`with_sampled_claims`).
    claims = sampled_claim_drafts(bindings)
    bindings = without_values(bindings, claims)
    bindings = _keep_the_noun_pinned_property(bindings, shape_draft)
    bindings = _open_operation_slots(bindings, state.operations, shape_draft)
    bindings = _open_breakdown_slots(
        bindings,
        state.variable,
        state.dropped_qualifier_phrases,
        shape_draft,
        entities=state.entity_texts,
    )

    # The elected shape's qualifiers: the matches its vocabulary reads and admits, and its
    # ties. Election vets only what that shape was shown, and reports its unheld ties, which
    # bind never offered, as dropped.
    own_matches, admitted_ties, unheld_ties = _shape_qualifiers(state, shape_draft)
    # Vet model tie choices against its original bindings before forced matches are added.
    # A row counts when a value binding names its code. One bound row satisfies the tie.
    # Zero or multiple rows leave it unresolved. Multiple bound properties reopen.
    bindings_by_property = {b.property_dcid: b for b in bindings if b.property_dcid is not None}
    elected_tie_phrases: set[str] = set()
    unresolved: list[tuple[str, str, str | None]] = []
    tie_dropped: dict[str, QualifierTie] = {}
    properties_to_unbind: set[str] = set()
    for tie in admitted_ties:
        bound_rows = [
            row
            for row in tie.rows
            if (binding := bindings_by_property.get(row.code_system)) is not None
            and binding.kind == "value"
            and row.code_dcid in binding.value_dcids
        ]
        phrase = normalize(tie.matched_text)
        if len(bound_rows) == 1:
            elected_tie_phrases.add(phrase)
        else:
            tie_dropped.setdefault(phrase, tie)
            properties_to_unbind.update(row.code_system for row in bound_rows)
    if properties_to_unbind:
        bindings = [
            SlotBindingDraft(axis=b.axis, property_dcid=b.property_dcid, kind="unbound")
            if b.property_dcid in properties_to_unbind
            else b
            for b in bindings
        ]
    for tie in unheld_ties:
        if tie.phrase not in elected_tie_phrases:
            tie_dropped.setdefault(tie.phrase, tie)
    for phrase in sorted(tie_dropped.keys() & state.variable_matched_qualifier_phrases):
        tie = tie_dropped[phrase]
        systems = {row.code_system for row in tie.rows}
        unresolved.append((phrase, tie.matched_text, systems.pop() if len(systems) == 1 else None))

    # Keep only the qualifier matches the elected shape's vocabulary reads and admits. A
    # two-reading span admits its code reading only when the elected shape includes that
    # reading alone.
    readings = {r: reading_for_shape(r, shape_draft) for r in state.query_qualifier_readings}
    # A code the model chose from a phrase's candidate menu that reads the phrase, a hit of
    # the menu or below one that nests under the terms inside the phrase on the code's
    # system (`_menu_choices`), binds in place of those terms. A phrase with no such
    # choice keeps its terms, which force as they would with no menu.
    terms = _admit_qualifier_matches_against_elected_shape(own_matches, shape_draft)
    if state.declined is not None:
        # A declined reading is flagged as it is: the codes it cannot bind stay off it.
        terms = tuple(m for m in terms if m not in state.declined.pinned_codes)
    choices = _menu_choices(state, shape_draft, bindings, terms=terms)
    admitted_qualifiers = _unchosen_matches(terms, choices)
    text_recognized: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    sector_records: list[AxisRecord] = []
    if admitted_qualifiers or choices:
        read = _bind_query_codes(
            bindings,
            shape_draft,
            admitted_qualifiers,
            variable=state.variable,
            scope=state.scope_selection,
            chosen=choices,
            write=sector_records.append,
        )
        bindings = read.bindings
        text_recognized = read.text_recognized
        grouped = read.grouped
    bindings, named = _with_named_values(
        bindings, shape_draft, state.variable, state.named_measures
    )
    return _SettledReply(
        bindings=with_sampled_claims(bindings, claims),
        applied_dropped_qualifier_phrases=applied_dropped,
        admitted_ties=admitted_ties,
        elected_tie_phrases=frozenset(elected_tie_phrases),
        menu_choices=choices,
        admitted_qualifiers=admitted_qualifiers,
        text_recognized_properties=text_recognized | named,
        grouped_properties=grouped,
        sector_records=tuple(sector_records),
        unresolved_ties=tuple(unresolved),
        readings=readings,
    )


class _QueryCodes(NamedTuple):
    """The bindings the query's codes leave on a shape (`_bind_query_codes`), the properties
    the text bound, and the sector properties that bound a concept's grouping."""

    bindings: list[SlotBindingDraft]
    text_recognized: frozenset[str]
    grouped: frozenset[str]


def _bind_query_codes(
    bindings: list[SlotBindingDraft],
    shape_draft: ShapeDraft,
    matches: tuple[QualifierMatch, ...],
    *,
    variable: str,
    scope: ScopeState,
    chosen: tuple[QualifierMatch, ...] = (),
    write: Callable[[AxisRecord], None] | None = None,
) -> _QueryCodes:
    """`bindings` with the codes the query's admitted `matches` and the model's menu
    choices (`chosen`) combine into forced onto `shape_draft`'s slots
    (`_force_qualifier_bindings`), each text-recognised sector binding read as the sector
    axis reads it (`scope.sector.read_sector`).

    A property whose admitted matches leave each other unresolved ("gross ODA, not net")
    keeps the model's binding, so the text did not bind it and the measure election may
    force it. Intersecting with the matches' systems keeps a property forced only by a menu
    choice at `binder` provenance, since the model chose its code, and out of the sector
    reading. A sector concept the matches name binds its declared grouping's codes, or the
    option an explicit or included entry in `scope` made for it chose, and its property is
    `grouped`: "health aid" binds CRS 120 and 130. A code the text named, "basic health" or
    "purpose code 120", keeps its binding. Each sector reading's record goes to `write`
    when given, the elected shape's scope selection."""
    bindings, forced = _force_qualifier_bindings(
        bindings, matches, shape_draft, variable=variable, chosen=chosen
    )
    recognised = forced & {m.code_system for m in matches}
    settled: list[SlotBindingDraft] = []
    grouped: set[str] = set()
    for draft in bindings:
        prop = draft.property_dcid
        if prop not in SECTOR_PROPERTIES or prop not in recognised or not draft.value_dcids:
            settled.append(draft)
            continue
        reading = read_sector(
            codes=draft.value_dcids,
            matches=[match for match in matches if match.code_system == prop],
            variable=variable,
            scope=scope,
        )
        if write is not None:
            write(reading.record)
        if reading.grouped:
            grouped.add(prop)
            draft = SlotBindingDraft(
                axis=draft.axis,
                property_dcid=prop,
                kind="value" if len(reading.codes) == 1 else "set",
                value_dcids=list(reading.codes),
            )
        settled.append(draft)
    return _QueryCodes(settled, recognised, frozenset(grouped))


def _with_every_slot_drafted(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """`bindings` with an ``unbound`` engine draft for each constraint slot of
    `shape_draft` without a draft, in slot order after the reply's drafts.

    The bind prompt asks the reply for one binding per constraint slot, and a reply can
    leave one out. Every pass after it reads the slot through its draft: a single-member
    slot is claimed as its sole option (`_claim_single_member_slots`), and a declared
    default fires on an open slot's draft (`bind_repair.apply_declared_defaults`). A slot
    left out is open, so it reads as one drafted ``unbound``: "German aid to Kenya" binds
    DAC2a's ODA aid type by its default whether or not the reply lists the slot."""
    drafted = {draft.property_dcid for draft in bindings}
    missing = [
        SlotBindingDraft(axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound")
        for slot in shape_draft.slot_keys
        if slot.property_dcid is not None and slot.property_dcid not in drafted
    ]
    return [*bindings, *missing] if missing else bindings


def _settle_sole_options(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """`bindings` with each single-member slot the reply left unbound claimed
    (`_claim_single_member_slots`) and every ``sole_option`` claim validated
    (`_validate_sole_option_bindings`). A claim the validator demotes leaves its slot as
    the reply drafted it."""
    claimed = _claim_single_member_slots(bindings, shape_draft)
    validated = _validate_sole_option_bindings(claimed, shape_draft)
    return [
        draft if claim is not draft and kept.kind == "unbound" else kept
        for draft, claim, kept in zip(bindings, claimed, validated, strict=True)
    ]


def with_sampled_claims(
    bindings: Sequence[SlotBindingDraft], claims: Mapping[str, SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """`bindings` with each of `claims` (`sampled_claim_drafts`) back on its slot where the
    rules that read it open (`without_sampled_claims`) left the slot unbound and asked for
    no more of it. A slot a rule bound keeps the rule's binding, and one opened as
    ``requested_all`` stays open."""
    return [
        claims[prop]
        if (prop := b.property_dcid) is not None
        and prop in claims
        and b.kind == "unbound"
        and b.evidence != "requested_all"
        else b
        for b in bindings
    ]


def _claim_single_member_slots(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """`bindings` with each ``unbound`` draft on a slot whose taxonomy has one value
    (`ShapeDraft.slot_taxonomy`) drafted as that value with evidence ``sole_option``.

    The bind prompt asks the reply to bind a single-member slot that way, and a reply can
    leave it unbound. The recorded reply to "infant mortality rate" leaves ``age`` unbound
    where the taxonomy has only ``Years0``. The claim is the one the prompt asks of the
    reply, so it is stamped as the reply's (`SlotBindingDraft.drafted_by`) and every reader
    of the reply's claims judges it. A taxonomy read from a recall sample can show one value
    absent from the family's total (a population shape whose sample has one gender).
    `_validate_sole_option_bindings` refutes the claim where the sample shows it, and
    otherwise marks it `SlotBindingDraft.sampled`, so the walk of the family reads the slot
    open and refutes it on the total (`place_bindings._judge_sampled_claims`). A
    ``requested_all`` draft asks for the slot in full and stays."""
    taxonomy = shape_draft.slot_taxonomy or {}
    claimed: list[SlotBindingDraft] = []
    for draft in bindings:
        values = taxonomy.get(f"{draft.axis}:{draft.property_dcid}", [])
        if (
            draft.kind == "unbound"
            and draft.evidence != "requested_all"
            and draft.property_dcid is not None
            and len(values) == 1
        ):
            draft = draft.model_copy(
                update={
                    "kind": "value",
                    "value_dcids": list(values),
                    "evidence": "sole_option",
                    "drafted_by": "reply",
                }
            )
        claimed.append(draft)
    return claimed


def _validate_sole_option_bindings(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Validate model ``sole_option`` claims against the shape's population.

    A ``sole_option`` claim says the slot forces one value and the phrase says nothing
    about it. The population is the family the shape's identity denotes
    (`identity_member_facts`): the rows the index includes for the dataset the part names,
    or for every dataset of the family when it names none, else the members of the family
    from the catalogue alongside recalled members, else its recalled members alone.
    A part excluding a dataset names none, so it mints the identity of the whole family,
    and a row of the excluded dataset with another value keeps the slot open. The phrase did not name the value and a slot that
    the population leaves a reading without it does not force it, so no binding rule
    produced the draft and the slot is left unbound.

    For a family from the index or catalogue, judge the claim as if the family were complete
    (`bind.claim_needs_walk`), even if a walk may extend it. The slot forces
    a value only when every member asserts the property with that one value (`sole_shared_value`,
    the rule the engine binds a shared value by). A member asserting another value or
    none fails the claim: "life expectancy" offers ``Resident`` as the one value of
    ``residentStatus``, but the catalogue's members have no resident status.

    A recalled sample can disprove a family-wide claim. Members outside the sample may
    still assert the value. A claim fails when a sampled member
    asserts another value, when a total of the sample asserts none, or when a member
    asserting none states nothing a member asserting the value does not (`_sample_forces`).
    The last case can apply when the sample has no total: "net transfers on external debt" beside
    "net flows on external debt" splits on what the flow is net of, and the member stating
    no maturity band is the reading without one on its side of the split.
    The IDS "debt service" shape is such a sample, since the catalogue has its family
    only beside the CRS rows of the same five-tuple: its members offer one value each of
    ``idsConcessionality``, ``includesIMFCredit`` and ``maturityBand``, but its
    by-creditor member, which asserts only the flow type every member shares, is the
    total and asserts none of them. A member that asserts none but narrows on another
    property is no reading without the value: "infant mortality rate" binds ``age=Years0``
    beside members that state an age group classification instead. A claim the sample
    does not refute is kept as `SlotBindingDraft.sampled`: a member outside the sample may
    still lack the value, and the walk of the family, which reads the slot open
    (`without_sampled_claims`), settles it (`place_bindings._judge_sampled_claims`).
    A shape with no members passes every claim through.
    """
    population, _ = identity_member_facts(shape_draft)
    if not population:
        return bindings
    complete = not claim_needs_walk(shape_draft)
    constraints = [member.read_constraints() for member in population.values()]
    # Other claims are under validation themselves, so only the rest state values.
    stated = collapse_bindings([b for b in bindings if b.evidence != "sole_option"])
    validated: list[SlotBindingDraft] = []
    for binding in bindings:
        prop = binding.property_dcid
        if binding.kind == "value" and binding.evidence == "sole_option" and prop is not None:
            value = binding.value_dcids[0] if len(binding.value_dcids) == 1 else None
            others = {p: values for p, values in stated.items() if p != prop}
            if value is None or not (
                sole_shared_value(constraints, prop) == value
                if complete
                else _sample_forces(population, constraints, prop, value, others)
            ):
                binding = binding.model_copy(
                    update={"kind": "unbound", "value_dcids": [], "evidence": "mentioned"}
                )
            elif not complete:
                binding = binding.model_copy(update={"sampled": True})
        validated.append(binding)
    return validated


def _unbind_implied_values(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Unbind each value the bind reply drafted that the shape's measure already implies.

    The code index declares the value an open slot of the measure means
    (`CodeIndex.implied_values_of`): life expectancy is life expectancy at age 0. The
    headline variable omits the property. A member stating the value is a narrower variable
    than the family's total, and the binding elects it instead. The
    binding is released where the family has totals under the other bindings
    (`family_totals`) and none of them asserts the property, so the total answers. A
    family with no total keeps the value, as does one whose totals assert the property or
    have unknown constraints, where the value may distinguish members of the family. The
    population is the one `_validate_sole_option_bindings` reads (`identity_member_facts`).

    The draft's evidence does not matter: the recorded bind reply to "life expectancy"
    drafts ``age=Years0`` as the slot's ``sole_option``, and a reply naming the age as
    ``mentioned`` is released the same way.
    """
    implied = get_index().implied_values_of(shape_draft.pop_type_dcid, shape_draft.meas_prop_dcid)
    if not implied:
        return bindings
    population, _ = identity_member_facts(shape_draft)
    settled = list(bindings)
    for i, binding in enumerate(settled):
        prop = binding.property_dcid
        if (
            binding.kind != "value"
            or binding.drafted_by != "reply"
            or prop is None
            or binding.value_dcids != [implied.get(prop)]
        ):
            continue
        totals = family_totals(population, collapse_bindings(settled[:i] + settled[i + 1 :]))
        asserted = [asserted_constraint_properties(population[sv]) for sv in totals]
        if totals and all(props is not None and prop not in props for props in asserted):
            settled[i] = binding.model_copy(
                update={"kind": "unbound", "value_dcids": [], "evidence": "mentioned"}
            )
    return settled


def _keep_the_noun_pinned_property(
    bindings: list[SlotBindingDraft], shape_draft: ShapeDraft
) -> list[SlotBindingDraft]:
    """Keep one of two reply-drafted ``mentioned`` bindings of one value on two properties
    that never occur together on a member of the shape's population. Leave the other binding open.

    "External debt service" names ``ServicingPayment`` as the flow type, and the debt
    statistics also contain it as what net transfers are net of. The bind reply to an external
    debt service question drafts ``financialFlowType=ServicingPayment`` and
    ``netOf=ServicingPayment``, both ``mentioned``. No member has both, and the answer
    resolved without the flow type refuses the term (`unrealisable.unbind_unrealisable`).
    A net transfers question drafts ``netOf`` alone, beside the flow type ``Disbursement``,
    and stands. The measure nouns of the code index (`MeasureIndex.nouns`) decide which
    property the value is read on: the one noun of the shape's measure that names the value
    on one of the two properties and whose every other constraint pair the drafts leave
    open or bind to its value. "Net transfers on external debt" names ``netOf`` with the
    flow type ``Disbursement``, which the draft contradicts, so only "external debt
    service" survives and the flow type keeps the value. With no such noun, or several,
    the bindings stand.
    """
    properties_by_value: dict[str, list[str]] = {}
    for b in bindings:
        if (
            b.kind == "value"
            and b.evidence == "mentioned"
            and b.drafted_by == "reply"
            and b.property_dcid is not None
            and len(b.value_dcids) == 1
        ):
            properties_by_value.setdefault(b.value_dcids[0], []).append(b.property_dcid)
    population, _ = identity_member_facts(shape_draft)
    stated = collapse_bindings(bindings)
    released: set[str] = set()
    for value, drafted in properties_by_value.items():
        props = set(drafted)
        if len(drafted) != 2 or len(props) != 2 or not population:
            continue
        if any(
            all(member.read_constraints().get(prop) == value for prop in props)
            for member in population.values()
        ):
            continue
        pinned = _noun_pinned_properties(shape_draft, stated, props, value)
        if len(pinned) == 1:
            released |= props - pinned
    if not released:
        return bindings
    return [
        b.model_copy(update={"kind": "unbound", "value_dcids": []})
        if b.property_dcid in released
        else b
        for b in bindings
    ]


def _noun_pinned_properties(
    shape_draft: ShapeDraft, stated: Mapping[str, list[str]], props: set[str], value: str
) -> set[str]:
    """The properties among `props` a measure noun of the shape's measure names `value` on,
    of the nouns whose other constraint pairs `stated` leaves open or binds to the noun's
    value. A noun that names `value` on several of `props` pins none of them."""
    shape_axes = {
        "populationType": shape_draft.pop_type_dcid,
        "measuredProperty": shape_draft.meas_prop_dcid,
        "statType": shape_draft.stat_type_dcid,
        "measurementQualifier": shape_draft.meas_qual_dcid,
        "measurementDenominator": shape_draft.meas_denom_dcid,
    }
    pinned: set[str] = set()
    for noun in get_measure_index().nouns:
        named = {prop for prop, v in noun.axis_values if prop in props and v == value}
        if len(named) != 1:
            continue
        if all(
            shape_axes[axis] == v
            if axis in shape_axes
            else axis in named or axis not in stated or v in stated[axis]
            for axis, v in noun.axis_values
        ):
            pinned |= named
    return pinned


def _sample_forces(
    population: Mapping[str, MemberFacts],
    constraints: Sequence[Mapping[str, str]],
    prop: str,
    value: str,
    stated_values: Mapping[str, list[str]],
) -> bool:
    """Whether a recalled sample leaves `prop` no reading but `value`: no member asserts
    another value on it (`constraints` are the members' `read_constraints`), no member of
    the part asserting none is a reading without it, and every total of the sample under
    the part's other bindings (`family_totals`), the member a slot left open serves,
    asserts `value`.

    A member of the part asserting nothing on `prop` is one of three readings beside the
    members asserting `value`. Its constraints can be a subset of an asserting member's,
    so it is the broader reading an open `prop` serves (`holds_broader_reading`): in a
    sample that splits on another open slot, which has no total, it is the broadest
    member of its side. It can differ from an asserting member on a property both state,
    so the two are siblings across a split and it is the reading of the part without
    `value` (`_splits_without_value`): gross domestic product beside the gross value added
    of agriculture. Or it can narrow on properties every asserting member leaves unstated,
    which forces nothing against the claim. The first two refute it. The third does not.

    The rule governs only answers the walk of the family cannot judge: where the walk
    reads the slot open, it confirms or refutes the claim on the whole family
    (`place_bindings._judge_sampled_claims`)."""
    if any(member.get(prop) not in (None, value) for member in constraints):
        return False
    if holds_broader_reading(population, stated_values, prop, value):
        return False
    if _splits_without_value(constraints, prop, value, stated_values):
        return False
    return all(
        population[sv].read_constraints().get(prop) == value
        for sv in family_totals(population, stated_values)
    )


def _splits_without_value(
    constraints: Sequence[Mapping[str, str]],
    prop: str,
    value: str,
    stated_values: Mapping[str, list[str]],
) -> bool:
    """Whether a member of the part (the members stating one of the `stated_values` on
    each bound property) asserting nothing on `prop` asserts, on another property, a value
    other than the one a member asserting `value` there asserts. The two are the sides of
    a slot the part leaves open, and the side without `value` is a reading of the part
    without it: "GDP" recalls gross domestic product, which states no economic sector,
    beside the gross value added of agriculture, so the sector is not forced.
    `holds_broader_reading` misses such a pair, since neither member's constraints are a
    subset of the other's. A member asserting none that narrows on a property the members
    asserting `value` leave unstated splits nowhere with them: the age group
    classification members beside the age of zero of "infant mortality rate"."""
    part = [
        member
        for member in constraints
        if all(member.get(bound) in values for bound, values in stated_values.items())
    ]
    asserting = [member for member in part if member.get(prop) == value]
    return any(
        other.get(other_prop) not in (None, other_value)
        for other in part
        if prop not in other
        for member in asserting
        for other_prop, other_value in member.items()
        if other_prop != prop
    )


def _name_served_dataset(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Callable[[], RoleKeys],
) -> ShapeDraft:
    """`shape`, the elected shape, naming the dataset the part is served from under
    `bindings`, where it names none and its unnamed identity would resolve to another
    dataset at the mint (`measure_election.part_source`): a part excluding the table that would
    serve, or a shape whose slot keys select a different family. `role_keys` gives
    the query's role keys, read where several tables could serve. Otherwise `shape` as
    candidacy stamped it, and the part mints the plain question's identity. An alternate is
    named the same way under its bindings when it is settled (`settle_shape`).

    Raises `measure_election.PartNotServed` when no table the part may answer the shape from,
    the one it names included, has a row matching `bindings` together.
    """
    source = part_source(shape, bindings, role_keys, scope=state.scope)
    if source is None or source == shape.named_dataset:
        return shape
    return shape_for_part(shape, named_scope(source))


def _served(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    role_keys: RoleKeys,
) -> tuple[ShapeDraft, list[SlotBindingDraft]]:
    """The elected shape naming the dataset the part is served from under `bindings`
    (`_name_served_dataset`), with `bindings` in that dataset's canonical form where the
    shape named none before (`canonical_pin_bindings`). Raises `measure_election.PartNotServed`
    as `_name_served_dataset` does."""
    served = _name_served_dataset(state, shape, bindings, lambda: role_keys)
    if shape.named_dataset is None and served.named_dataset is not None:
        bindings = canonical_pin_bindings(served, with_named_source(bindings, served), role_keys)
    return served, bindings


def _query_role_keys(bound: PlaceAssignment | PlaceRoleRefusal) -> RoleKeys:
    """The role keys an identity minted for a shape binds the query's named places under and
    the axes it leaves open, read before binding repair settles the places, from the
    assignment of the places to the shape (`place_roles.placed_roles`,
    `PlaceAssignment.role_keys`), which binds no total on a side the part leaves unnamed.
    Places that refuse to bind give none, as the flagged identity of a role refusal binds no
    entity and does not leave any axis open."""
    return RoleKeys() if isinstance(bound, str) else bound.role_keys


@dataclass(frozen=True, slots=True)
class QueryRuleFacts:
    """What the query rules read of a part beside the bindings and the shape
    (`query_rule_bindings`): the variable phrase, the raw query text (a single-variable
    request's only, as it enters the response cache key), the query's qualifier matches and
    ties on the shape, the stretches the question leaves out, the codes the question names
    (its admitted qualifiers and the model's menu choices), and the properties an engine
    rule bound (a measure election), which trigger no declared default."""

    variable: str
    query_text: str | None
    qualifier_matches: tuple[QualifierMatch, ...]
    qualifier_ties: tuple[QualifierTie, ...]
    exclusions: tuple[LeftOut, ...]
    named_codes: frozenset[str]
    engine_authored_properties: frozenset[str] = frozenset()


class QueryRuleBindings(NamedTuple):
    """The bindings the query rules leave (`query_rule_bindings`), with each phrase a
    left-out stretch binds as its property and value, each declared default that fired, and
    each broad reading that fired."""

    bindings: list[SlotBindingDraft]
    named_exclusions: tuple[tuple[str, str, str], ...]
    fired_defaults: list[FiredDefault]
    broad_readings: list[BroadReading]


def _query_rule_facts(
    state: ResolveState,
    shape: ShapeDraft,
    *,
    named_codes: frozenset[str],
    engine_authored_properties: frozenset[str] = frozenset(),
) -> QueryRuleFacts:
    """The part's `QueryRuleFacts` on `shape`'s slots, under the codes the question names."""
    return QueryRuleFacts(
        variable=state.variable,
        query_text=state.query_text,
        qualifier_matches=for_shape(state.query_qualifier_matches, shape),
        qualifier_ties=for_shape(state.query_qualifier_ties, shape),
        exclusions=state.exclusions,
        named_codes=named_codes,
        engine_authored_properties=engine_authored_properties,
    )


def query_rule_bindings(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft, facts: QueryRuleFacts
) -> QueryRuleBindings:
    """`bindings` on `shape` under the rules that read the query and no role key, in order.

    A stretch the question leaves out that is a value's label binds that value
    (`apply_named_exclusions`): "without IMF credit" binds `WithoutIMFCredit`. It binds
    before the defaults, which would otherwise take the slot. A declared default binds where
    the variable, the raw query text or the bindings trigger it (`apply_declared_defaults`),
    before the measure vote, so a default code published at one basis elects that basis. A
    value above the default that no code the question names (`QueryRuleFacts.named_codes`)
    reads gives way to the default where it fires ("total aid" read as official and private
    flows binds total ODA). If a `when_named` word triggers the default and the bound
    code identifies the system's measure, the default also replaces an unnamed reply value ("IATI
    disbursements" read as expenditure binds type 3), and a default word a union connective
    joins to a code the query names adds its code. A bound value the code index reads more
    broadly unless the query identifies a value on another slot binds the broader value
    (`apply_broad_readings`): "publicly guaranteed" reads public and publicly guaranteed
    debt. A slot an invariant of the dataset `shape` names fixes (`shape_invariants`) takes
    its value in canonical form, so neither an exclusion nor a default binds it."""
    index = get_index()
    pinned = frozenset(shape_invariants(shape))
    bindings, named = apply_named_exclusions(
        bindings, shape, exclusions=facts.exclusions, pinned_properties=pinned
    )
    bindings, fired = apply_declared_defaults(
        bindings,
        shape,
        index=index,
        variable=facts.variable,
        query_text=facts.query_text,
        query_qualifier_matches=facts.qualifier_matches,
        query_qualifier_ties=facts.qualifier_ties,
        engine_authored_properties=facts.engine_authored_properties,
        pinned_properties=pinned,
        named_codes=facts.named_codes,
    )
    bindings, broad = apply_broad_readings(bindings, shape, index=index)
    return QueryRuleBindings(bindings, named, fired, broad)


@dataclass(frozen=True)
class _RepairedBindings:
    """What binding repair settles on the vetted bindings of the elected shape
    (`_settle_repair`), for `_install_repaired` to put on the state."""

    # Bindings after applying values shared by the family or publisher code's variables.
    # Restore claims backed only by the recall sample so a code refusal can flag them.
    member_bindings: list[SlotBindingDraft]
    # True if the variables for the publisher code share one value for a slot requested
    # in full. The part then refuses with ``variable_not_resolved`` before settling the
    # remaining fields.
    asked_in_full: bool = False
    # Each left-out stretch that bound a value as its phrase, property and value
    # (`apply_named_exclusions`).
    named_exclusions: tuple[tuple[str, str, str], ...] = ()
    # Each declared default that fired, the warnings the fired defaults raise, in order,
    # and what each states, by property.
    fired_defaults: tuple[FiredDefault, ...] = ()
    default_warnings: tuple[Warning, ...] = ()
    default_disclosures: Mapping[str, SlotDefaultDisclosure] = field(default_factory=dict)
    # What each broad reading that fired states, by property (`apply_broad_readings`).
    broad_readings: tuple[tuple[str, SlotDefaultDisclosure], ...] = ()
    # The measure basis the part is counted on (`_part_basis`), the place roles the
    # bindings settled under, and the settled bindings (`_settle_query_places`).
    basis: BasisElection | None = None
    place_roles: PlaceAssignment | PlaceRoleRefusal | None = None
    settled: _SettledBindings | None = None
    # The part's region record the assignment of its places settled
    # (`place_assignment.PlacedRoles.region_record`).
    region_record: AxisRecord | None = None


def _default_disclosures(
    state: ResolveState, fired_defaults: Sequence[FiredDefault]
) -> tuple[tuple[Warning, ...], dict[str, SlotDefaultDisclosure]]:
    """The warnings the declared defaults that fired raise, in order, and what each states,
    by property.

    A default on a slot the query names by its plain name ("top 5 aid flows") warns, and
    answers each dropped phrase that asked for no more than that slot. A default that
    replaced a reply's value above or beside it names that value, and any other default
    that declares a note states it, whenever it fires. A default a `when_named` word fired
    says so (`SlotDefaultDisclosure.fired_on_word`). Each default's statements are kept
    under its property, so unbinding it takes them back (`ResolveState.forget_bound`)."""
    texts = [
        text
        for text in (
            state.variable,
            state.query_text,
            *state.dropped_qualifier_phrases,
            *(operation.phrase for operation in state.operations),
        )
        if text is not None
    ]
    defaulted = [
        (prop, fired) for fired in fired_defaults if (prop := fired.entry.property_dcid) is not None
    ]
    named = {
        prop: defaulted_slots_named([b], index=get_index(), texts=texts) for prop, b in defaulted
    }
    named_warnings = {
        prop: tuple(
            Warning(
                code=SLOT_DEFAULTED,
                severity="warn",
                message=(
                    f"No {plain_name} was named, so the answer covers {label}, "
                    f"the default {plain_name}."
                ),
            )
            for plain_name, label in pairs
        )
        for prop, pairs in named.items()
    }
    note_warnings = {
        prop: tuple(
            Warning(code=SLOT_DEFAULTED, severity="warn", message=note)
            for note in defaulted_slot_notes([b], index=get_index())
        )
        for prop, b in defaulted
    }
    warnings = (
        *(w for found in named_warnings.values() for w in found),
        *(w for found in note_warnings.values() for w in found),
    )
    triggers = {prop: fired.trigger for prop, fired in defaulted}
    disclosures = {
        prop: SlotDefaultDisclosure(
            warnings=named_warnings[prop] + note_warnings[prop],
            fired_on_word=triggers[prop] == "when_named",
            phrases=frozenset(
                normalize(phrase)
                for phrase in state.dropped_qualifier_phrases
                if any(
                    slot_default_answers(phrase, plain_name=plain_name, variable=state.variable)
                    for plain_name, _label in pairs
                )
            ),
        )
        for prop, pairs in named.items()
    }
    return warnings, disclosures


@dataclass(frozen=True)
class _SettledBindings:
    """What the binding steps after the declared defaults settle under one set of role keys
    (`_settle_role_bindings`), for binding repair to install (`_install_settled`)."""

    # The final bindings, in canonical form.
    bindings: list[SlotBindingDraft]
    # The elected shape, naming the dataset the part is served from where it names one.
    shape: ShapeDraft
    # Whether a table of the part has a row for `bindings` together.
    served: bool
    # The measure election (`measure_election.elect_measure_family`): the properties it forced,
    # the open axes the elected measure's members do not declare, and the partition.
    measure_forced: frozenset[str]
    measure_dropped_axes: tuple[str, ...]
    measure_elected_partition: MeasurePartition | None
    # The properties the shape's slot defaults bound, and the warning of each default no
    # member with data at the places reads.
    shape_defaulted: frozenset[str]
    warnings: tuple[Warning, ...]
    # Which what and how slots the identity includes (`_narrow_to_breakdown`), and the
    # elected shape it read, with every slot key.
    breakdown: BreakdownDecision
    breakdown_shape: ShapeDraft
    # The departures the answer states that no warning discloses: a total of a side the
    # settling passed over for the asked years (`_settle_places`).
    inferred_facts: tuple[DepartureFact, ...] = ()
    # The rule of this stage that bound each slot it bound, by property: the measure
    # election, the shape's slot defaults, the member the variable phrase names, the one
    # value a standard family's scored members state, and the canonical pins.
    authored: Mapping[str, RoleStageRule] = field(default_factory=dict)


# Coverage at the requested places, from unknown to confirmed absence to confirmed data
# (`_coverage_rank`).
_UNKNOWN, _UNHELD, _HELD = 0, 1, 2


def _coverage_rank(
    state: ResolveState,
    place_roles: PlaceAssignment | PlaceRoleRefusal,
    settled: _SettledBindings,
) -> int:
    """Rank coverage at bound places, ignoring sampled claims (`coverage_series.holds_series`).

    Use `_HELD` for data and `_UNHELD` if no table serves the bindings or the family has
    confirmed absence there. Use `_UNKNOWN` for a place refusal, no bound flow role, or a
    family absent from the snapshot."""
    if not isinstance(place_roles, PlaceAssignment):
        return _UNKNOWN
    if not settled.served:
        return _UNHELD
    held = holds_series(
        state, settled.shape, place_roles.sets, bindings=without_sampled_claims(settled.bindings)
    )
    return _UNKNOWN if held is None else _HELD if held else _UNHELD


def _bound_properties(bindings: Sequence[SlotBindingDraft]) -> frozenset[str]:
    """The properties `bindings` bind a value on."""
    return frozenset(b.property_dcid for b in bindings if b.property_dcid and b.value_dcids)
