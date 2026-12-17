from __future__ import annotations

import asyncio
import dataclasses
import itertools
import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final, Literal, cast

from dfo_apis.search.binding.bind import (
    grounded_drafts,
    left_to_the_engine,
    narrows_at,
    sole_option_properties,
)
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.series.reading_coverage import ReadingCoverage, holds_in
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import shape_population_arcs
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    applies_value,
    bound_values_from_bindings,
    shape_part_datasets,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import canonical_pin_bindings
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import SEAM_OFF_INFO_CODE
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.vocab import CandidateBasis
from dfo_apis.search.render.facts.departure_fact import UndirectedReading
from dfo_apis.search.resolve.answer.candidates.build.alternates import (
    _served_alternate,
    alternate_representative,
    walk_alternate,
)
from dfo_apis.search.resolve.election.alternate_guard import (
    AlternateJudge,
    DerivedReading,
    query_pins,
)
from dfo_apis.search.resolve.election.phase_election import narrowed_to_breakdown, settle_shape
from dfo_apis.search.resolve.election.requirements import stray_values
from dfo_apis.search.resolve.election.sampled_claims import without_sampled_claims
from dfo_apis.search.resolve.election.vetted_reply import (
    NAMED_PROVENANCE,
    BindingProvenance,
    SettledShape,
    binding_provenance,
)
from dfo_apis.search.resolve.facets.arcs import standard_bindings_from_arcs
from dfo_apis.search.resolve.grounding.availability import (
    has_data_where_asked,
    read_coverage,
    series_at_places,
)
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.grounding.state_records import for_shape
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
)
from dfo_apis.search.resolve.places.place_context import cannot_take_default_scope
from dfo_apis.search.resolve.places.place_roles import (
    bind_alternate_place_roles,
    direction_assignments,
    first_spellings,
    holds_whole_total,
    names_a_place,
    placed_roles,
    undirected_place_name,
    whole_total_candidates,
)
from dfo_apis.search.resolve.places.wholes.coverage_series import requested_window
from dfo_apis.search.resolve.readings.status_rule import (
    Alternative,
    MenuReading,
    OpenAxes,
    StatusPlan,
    open_axes,
    plan_status,
)
from dfo_apis.search.resolve.readings.value_labels import held_value_labels, named_values
from dfo_apis.search.resolve.records.refs import provenance_labels
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved, Recall
from dfo_apis.search.retrieval.materialise.standard_members import Candidates, Narrow
from dfo_apis.search.retrieval.units.departures import direction_inferred
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import LOST_READ_ERRORS, note_lost_read
from dfo_apis.search.runtime.errors import FamilyNotResolvableError, RoleSignatureError
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.runtime.executor import submit_with_context

logger = logging.getLogger(__name__)


_ALTERNATES_WORKERS: Final[int] = 8
"""Threads that make, process-wide, the optional reads candidate admission's alternates need
ahead of it, beside the shape in play's own reads (`_submit_alternates_read`): the listing
of Earth's countries and the presence read a query naming no place needs beyond the shape
in play's. No member walk runs here (`_WALK_POOL`), so these reads keep every worker. A
read holds one while its source answers, up to `SEARCH_GRAPH_TIMEOUT_S` per attempt. A read
that finds all of them busy is not made, so none waits in a queue or holds a worker of the
default executor: a presence read not made leaves its alternates unevaluated
(`_read_alternates_presence`). A read still running when the request ends finishes on its
worker, and nothing waits for it."""


_ALTERNATES_POOL: Final = ThreadPoolExecutor(
    max_workers=_ALTERNATES_WORKERS, thread_name_prefix="alternates-reads"
)


_ALTERNATES_SLOTS: Final = threading.BoundedSemaphore(_ALTERNATES_WORKERS)


# Sized from the walks a query part starts: the 73 first-answer scenarios
# (`tests/apis/search/resolve/parts/test_first_answer_place_scenarios.py`) start at most 3 and 1.1 on average,
# and a request runs at most `SEARCH_MAX_VARIABLE_CONCURRENCY` (8) parts at once, so 16
# workers run every walk of about 14 parts (16 / 1.1) with none queued, which is less than
# two requests at their full fan-out. A walk has its worker for its three or so graph
# reads.
_WALK_WORKERS: Final[int] = 16
"""Threads that run, process-wide, the member walks of the alternates and re-election
siblings a request may offer (`_start_alternate_walks`). Every walk is queued here and none
is refused: admission waits for a walk still queued, so a busy pool delays a request's
alternates and leaves none unevaluated. A walk still queued when its pass ends is
cancelled, and a running one finishes with its result dropped
(`pipeline_phases._cancel_queued_reads`). No walk runs on the default executor or on the presence
reads' pool (`_ALTERNATES_POOL`)."""


_WALK_POOL: Final = ThreadPoolExecutor(
    max_workers=_WALK_WORKERS, thread_name_prefix="alternate-walks"
)


def _note_named_places(state: ResolveState) -> None:
    """Record which named places the caller pinned, and warn when the place seam is off."""
    # The type checker cannot narrow ``state.rcl`` from an earlier phase.
    rcl = cast(Recall, state.rcl)

    # Subject shapes bind all places in ``where``. Role-bearing shapes bind destinations
    # there and include origins in ``identity.entities``. Arc-derived bindings describe only
    # alternate shapes, which have no bind call.
    if not state.pac:
        state.warnings.append(
            Warning(
                code=SEAM_OFF_INFO_CODE,
                severity="info",
                message="place_as_constraint is OFF; all entities treated as subjects.",
            )
        )

    # Pins prove existence. Graph labels supply their display text. A place takes the
    # text of its first spelling in the query (`place_roles.place_texts`), so it is pinned
    # when that spelling is a pin.
    state.pinned_entity_dcids = frozenset(
        dcid
        for dcid, name in first_spellings(state.entities, state.place_sets).items()
        if isinstance(rcl.resolutions.get(name), PinnedResolved)
    )


def _election_refusal(
    state: ResolveState, exc: RoleSignatureError | FamilyNotResolvableError
) -> RegionResult:
    """The refusal of an elected shape whose members the mint refuses: role sets its walk
    cannot order (`RoleSignatureError`), or a member at fault, so its members are not
    resolved (`FamilyNotResolvableError`)."""
    if isinstance(exc, RoleSignatureError):
        return state.no_data("role_signature_incompatible", llm_usage=state.var_usage)
    return state.no_data("variable_not_resolved", llm_usage=state.var_usage)


async def _state_read_direction(state: ResolveState, bound: PlaceAssignment) -> None:
    """State the direction a place named without one is read on where a rule settled it
    before election (`ResolveState.undirected_axis`) and the elected shape binds the place
    on that axis as named, as DAC1 binds "ODA in Germany" to the provider. The answer states
    it, with the rule that settled it, as `_settle_direction` states a direction it settles
    (`departures.direction_inferred`)."""
    name = undirected_place_name(state)
    if state.undirected is None or name is None:
        return
    reading = state.undirected
    if any(
        state.words_of(place_set.name) == name for place_set in bound.sets.get(reading.axis, ())
    ):
        listed_by = await _listing_source(state, reading)
        state.inferred_facts.append(
            direction_inferred(name, reading.axis, read_by=reading.rule, listed_by=listed_by)
        )


async def _listing_source(state: ResolveState, reading: UndirectedReading) -> str | None:
    """The name of the dataset a declaration reading cites, of those declaring every place
    of the set a provider (`UndirectedReading.listed_by`): the first by dcid the elected
    shape answers from (`shape_part_datasets`), else the first. `None` for another rule.
    The name read (`refs.provenance_labels`) runs off the event loop."""
    if not reading.listed_by:
        return None
    own = set(shape_part_datasets(state.shape_draft, get_index())).intersection(reading.listed_by)
    dataset = min(own) if own else reading.listed_by[0]
    labels = await asyncio.to_thread(
        provenance_labels, [dataset], state.graph, deadline=state.deadline
    )
    return labels.get(dataset, dataset)


def _settle_direction(
    state: ResolveState,
) -> PlaceAssignment | PlaceRoleRefusal | Literal["no_direction_holds"]:
    """The elected shape's places when one is named without a direction no rule places
    (`place_roles.direction_assignments`): the availability read runs once per role
    assignment (`availability.series_at_places`). Exactly one with data is served, and the
    answer states the direction it reads the place on (`departures.direction_inferred`).
    When several contain data the first is served and each other is offered beside it as a
    `direction` candidate: a copy of the elected shape on the menu, bound independently
    assignment (`ResolveState.direction_rivals`). When readings exist and every read says
    empty (`False`) the places refuse ``no_direction_holds``, a ``role_not_resolved`` that
    does not offer any reading, since each is known empty. A read the coverage index cannot answer
    (`None`) is unknown. Otherwise they refuse ``role_not_resolved``, as a question
    whose direction no rule settles. The served assignment binds the first whole total a
    side it leaves unnamed offers where the bindings select its indicators
    (`place_roles.holds_whole_total`). Each rival evaluates total availability when it is walked
    (`_walked_alternates`)."""
    shape = state.shape_draft
    series = series_at_places(state)
    reads = [
        (axis, assignment, series(shape, assignment))
        for axis, assignment in direction_assignments(state, shape)
    ]
    if reads and all(read is False for *_, read in reads):
        return "no_direction_holds"
    held = [(axis, assignment) for axis, assignment, read in reads if read]
    name = undirected_place_name(state)
    if not held or name is None:
        return "role_not_resolved"
    (axis, served), *others = held
    if not others:
        state.inferred_facts.append(direction_inferred(name, axis, read_by="coverage"))
    for _axis, assignment in others:
        state.direction_rivals[len(state.capped_shapes)] = assignment
        state.capped_shapes.append(shape)
    # Binding repair settled the bindings under no role keys, so each whole total the
    # served direction offers is judged under them, in the order offered
    # (`place_roles.whole_total_candidates`). A claim selects no statistical variables until the walk
    # confirms it, so the total is judged on the claim-free bindings.
    held_bindings = without_sampled_claims(state.bindings)
    return next(
        (
            whole
            for whole in whole_total_candidates(state, shape, served)
            if holds_whole_total(state, shape, whole, held_bindings)
        ),
        served,
    )


async def _settle_breakdown(state: ResolveState) -> None:
    """The elected shape's breakdown when its family has no total and the question names
    none that serves a member (`standard_members.Candidates`): one copy of the shape per breakdown
    signature, each narrowed to the bound properties and that signature
    (`phase_election.narrowed_to_breakdown`) and bound with the signature's slots open
    (`_breakdown_bindings`). The copies are ordered by `_breakdown_rank` and capped at
    `max_candidates`, a cut the candidate set states (`ResolveState.breakdown_truncated`,
    `CandidateSet.truncated`). The first is installed as the elected shape. Each other is
    offered beside it as a `breakdown` candidate (`ResolveState.breakdown_rivals`). A lone
    copy answers alone, narrower than asked (`standard_members.Narrow.lone_signature`)."""
    decision = state.breakdown
    if not isinstance(decision, Candidates):
        return
    if _breakdown_unread(state.shape_draft, decision):
        copies = await asyncio.to_thread(
            elect_breakdown, state, state.shape_draft, state.bindings, decision
        )
    else:
        copies = elect_breakdown(state, state.shape_draft, state.bindings, decision)
    state.breakdown_truncated = len(copies) < len(decision.signatures)
    (elected, bindings, signature), *others = copies
    state.shape_draft = state.capped_shapes[state.elected_index] = elected
    state.bindings = bindings
    if not others:
        state.breakdown = Narrow(decision.bound | signature, lone_signature=True)
    for copy, copy_bindings, _signature in others:
        state.breakdown_rivals[len(state.capped_shapes)] = copy_bindings
        state.capped_shapes.append(copy)


def elect_breakdown(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    decision: Candidates,
) -> list[tuple[ShapeDraft, list[SlotBindingDraft], frozenset[str]]]:
    """The copies of `shape`, bound as `bindings`, its `Candidates` breakdown `decision`
    offers, in rank order (`breakdown_copies`), ranked on the coverage of its members at the
    part's places (`_breakdown_coverage`) inside the years the part asks for. The elected
    shape installs the first (`_settle_breakdown`), and an alternate's plan walks it
    (`alternate_plan`), so both take the copy a question electing the shape takes. Reads
    coverage when `max_candidates` cuts a signature (`_breakdown_unread`), so a caller on
    the event loop runs it off the loop then."""
    coverage = _breakdown_coverage(state, shape, decision)
    return breakdown_copies(
        decision, shape, bindings, coverage, requested_window(state.date_request)
    )


def breakdown_copies(
    decision: Candidates,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    coverage: Mapping[str, ReadingCoverage],
    window: TimeWindow | None,
) -> list[tuple[ShapeDraft, list[SlotBindingDraft], frozenset[str]]]:
    """The copies of `shape` a `Candidates` breakdown `decision` offers, in rank order
    (`_breakdown_rank` on `coverage` and `window`) and capped at `max_candidates`: each
    narrowed to the bound properties and its signature
    (`phase_election.narrowed_to_breakdown`), bound as `bindings` with the signature's
    slots open (`_breakdown_bindings`), with the signature (`elect_breakdown`)."""
    rank = _breakdown_rank(decision, shape, coverage, window)
    signatures = sorted(decision.signatures, key=rank)[: settings().max_candidates]
    return [
        (
            narrowed_to_breakdown(shape, decision.bound | signature),
            _breakdown_bindings(bindings, shape, signature),
            signature,
        )
        for signature in signatures
    ]


def _breakdown_unread(shape: ShapeDraft, decision: Candidates) -> list[str]:
    """The members of `decision` whose coverage `_breakdown_coverage` reads. None unless
    `max_candidates` cuts a signature and `shape` includes coverage at places it can read
    more at (`ShapeDraft.availability_places`). Then those `shape`'s coverage lacks, at most
    `region_max_members` of them, the limit the facet prewarm applies, one from each breakdown
    in turn, so a family of thousands reads a sample of each breakdown."""
    coverage = shape.named_place_coverage or shape.member_coverage
    if (
        coverage is None
        or len(decision.members) <= settings().max_candidates
        or not shape.availability_places
    ):
        return []
    by_breakdown = [
        [sv for sv in members if sv not in coverage] for members in decision.members.values()
    ]
    return [sv for turn in itertools.zip_longest(*by_breakdown) for sv in turn if sv is not None][
        : settings().region_max_members
    ]


def _breakdown_coverage(
    state: ResolveState, shape: ShapeDraft, decision: Candidates
) -> Mapping[str, ReadingCoverage]:
    """The coverage `_breakdown_rank` reads for the members of `decision`: `shape`'s at the
    places the part names (`ShapeDraft.named_place_coverage`, else
    `ShapeDraft.member_coverage`). When `max_candidates` cuts a signature, the members
    recall did not return, which the catalogue's tables or the code index include in the
    family, are read at the same places (`ShapeDraft.availability_places`) in batched facet
    reads (`availability.read_coverage`), so a breakdown with data only among them is
    ranked as one recalled would be (`_breakdown_unread`). A failed read leaves them without
    data. A part naming no place has no coverage at places and does not make any read, so its cut
    ranks on the members recall returned. The read blocks."""
    coverage = shape.named_place_coverage or shape.member_coverage
    if coverage is None:
        return {}
    unread = _breakdown_unread(shape, decision)
    if not unread:
        return coverage
    read = read_coverage(
        unread,
        graph=state.graph,
        places=sorted(shape.availability_places or ()),
        deadline=state.deadline,
        read="breakdown availability",
    )
    return {**coverage, **(read or {})}


def _breakdown_rank(
    decision: Candidates,
    shape: ShapeDraft,
    coverage: Mapping[str, ReadingCoverage],
    window: TimeWindow | None,
) -> Callable[[frozenset[str]], tuple[int, int]]:
    """The sort key of a breakdown signature of `decision` over `shape`: its members with
    data in `coverage` inside `window`, the years the part asks for
    (`reading_coverage.holds_in`), then its recalled members (`ShapeDraft.scored_members`),
    most first."""

    def rank(signature: frozenset[str]) -> tuple[int, int]:
        members = decision.members[signature]
        with_data = sum(holds_in(coverage.get(sv) or {}, window) for sv in members)
        recalled = sum(sv in shape.scored_members for sv in members)
        return -with_data, -recalled

    return rank


def _breakdown_bindings(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft, signature: frozenset[str]
) -> list[SlotBindingDraft]:
    """`bindings` for the copy of `shape` narrowed to `signature`: each slot of the
    signature open, as a binding already open or ``unbound``, and every other what or how
    slot bound to a value or left out."""
    by_property = {b.property_dcid: b for b in bindings if b.property_dcid is not None}
    kept = [
        b
        for b in bindings
        if b.axis not in ("what", "how")
        or b.property_dcid is None
        or (b.kind == "unbound" if b.property_dcid in signature else b.kind in ("value", "set"))
    ]
    opened = [
        SlotBindingDraft(axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound")
        for slot in shape.slot_keys
        if slot.property_dcid in signature
        and (
            slot.property_dcid not in by_property
            or by_property[slot.property_dcid].kind != "unbound"
        )
    ]
    return [*kept, *opened]


def _open_axes(state: ResolveState) -> OpenAxes:
    """The axes the part leaves open for the elected shape (`status_rule.open_axes`). The
    frame names a stat type when a measure word states one, a form when a reader or the
    quantity read's model read one or that model read a denominator, and a price basis when the words
    match a measurement qualifier or leave a price-basis phrase unread."""
    frame = state.frame
    measure = frame.measure if frame is not None else None
    return open_axes(
        state.shape_draft,
        stat_type_named=measure is not None and measure.stat_type.stated_by != "default",
        form_named=bool(state.quantity_requirement.named) or state.named_denominator is not None,
        price_basis_named=state.unread_price_basis
        or (frame is not None and frame.price_basis.stated_by != "default"),
    )


def _plan_status(state: ResolveState) -> StatusPlan:
    """The status rule over the elected shape's admissible alternates
    (`status_rule.plan_status`): every capped shape beside it whose roles the query's places
    bind (`state.alternate_place_roles`, which has no `state.unbindable_alternates`) and
    that the alternate guard admits (`AlternateJudge.inadmissible`, as `_plan_admission`
    judges it), each with D read on its assignment
    (`availability.has_data_where_asked`), whether bind nominated it, and whether the
    registry pairs it with the elected shape. The guard runs first, so `sole` means P is
    the only admissible reading with data. Its shape-level checks judge every reading, and
    its member checks, which settle the reply on the alternate, judge only the readings a
    plan over the shape-level menu names (`_members_admitted`). The measure axes the
    question leaves open for the elected shape are read here
    (`_open_axes`) and kept as `state.open_measure_axes`, which the rule and the guard both
    read. A base the question states that the quantity read
    matched to no listed denominator (`NamedDenominator.ref` `None`) is the rule's
    `base_unmatched`. A reading the model declined in favour of a refused one has no
    alternatives: the part refuses with it."""
    if state.declined is not None:
        return StatusPlan()
    state.open_measure_axes = _open_axes(state)
    judge = _guard_judge(state, elected_has_data=state.elected_has_data)
    bindable = sorted(
        (i, state.capped_shapes[i])
        for i in state.alternate_place_roles
        if i != state.elected_index
        and i not in state.direction_rivals
        and i not in state.breakdown_rivals
    )
    refused = judge.shape_inadmissible(bindable)
    bindable = [(i, shape) for i, shape in bindable if i not in refused]
    twins = set(judge.twin_alternates(bindable))
    nominated = set(state.bind_result.also_plausible or ())
    series = series_at_places(state)
    menu = [
        MenuReading(
            index=i,
            shape=shape,
            has_data=i not in state.read_empty
            and has_data_where_asked(
                state, shape, series=series, assignment=state.alternate_place_roles[i]
            ),
            nominated=i in nominated,
            registry_twin=i in twins,
        )
        for i, shape in bindable
    ]
    base_unmatched = state.named_denominator is not None and state.named_denominator.ref is None
    menu = _members_admitted(
        judge,
        menu,
        plan_status(
            state.shape_draft, menu, axes=state.open_measure_axes, base_unmatched=base_unmatched
        ),
    )
    plan = plan_status(
        state.shape_draft, menu, axes=state.open_measure_axes, base_unmatched=base_unmatched
    )
    if not state.direction_rivals and not state.breakdown_rivals:
        return plan
    # The other directions of a place named without one, and the other breakdowns of a
    # family with no total, come first beside the elected reading: the question asks which
    # it means.
    asked = (
        *(Alternative(index=i, basis="direction") for i in state.direction_rivals),
        *(Alternative(index=i, basis="breakdown") for i in state.breakdown_rivals),
    )
    return dataclasses.replace(plan, rivals=(*asked, *plan.rivals), sole=False)


def _members_admitted(
    judge: AlternateJudge, menu: Sequence[MenuReading], plan: StatusPlan
) -> list[MenuReading]:
    """`menu`, the readings the shape-level checks admit, less those the alternate guard
    refuses on their members (`AlternateJudge.inadmissible`), judging only the readings
    the status rule's `plan` over `menu` names, so no other alternate is settled
    (`_derived_reading`). Each list of the plan filters readings one by one, so the plan
    over the result names what a plan over the fully judged menu names. `StatusPlan.sole`
    reads every present reading, so where none the plan names passes, the other present
    readings are judged until one does."""
    named = {
        *(alternative.index for alternative in plan.rivals),
        *plan.twins,
        *plan.equivalents,
        *plan.stand_ins,
        *plan.riders,
    }
    refused = set(judge.inadmissible([(r.index, r.shape) for r in menu if r.index in named]))
    if not any(r.has_data is not False for r in menu if r.index in named - refused):
        for reading in menu:
            if reading.index in named or reading.has_data is False:
                continue
            if judge.inadmissible([(reading.index, reading.shape)]):
                refused.add(reading.index)
            else:
                break
    return [reading for reading in menu if reading.index not in refused]


def _lacks_default_scope(state: ResolveState, shape: ShapeDraft) -> bool:
    """Whether `shape` would take a default scope it cannot take: the query names no place
    and the shape is subject-only and index-sourced (`cannot_take_default_scope`)."""
    return not names_a_place(state) and cannot_take_default_scope(shape)


def _bind_alternates(
    state: ResolveState, alternates: Iterable[tuple[int, ShapeDraft]]
) -> tuple[dict[int, PlaceAssignment], dict[int, str]]:
    """Assign each alternate's places (`bind_alternate_place_roles`), returning assignments
    and refusal reasons by index.

    An alternate that binds its places and cannot take the default scope the query gives it
    (`_lacks_default_scope`) refuses here too and is logged. The answer does not rest on it,
    so it stays out of every presence read and out of the offer, and the request proceeds;
    the same shape elected refuses the request (`default_scope_stat_vars`).
    `_phase_place_bindings` binds every alternate once and keeps the result as
    `state.alternate_place_roles` and `state.unbindable_alternates`. A shape the role-class
    election returns with other roles is bound here again (`_walked_alternates`).
    """
    shapes = dict(alternates)
    bound, refused = bind_alternate_place_roles(state, shapes.items())
    for index in [i for i in bound if _lacks_default_scope(state, shapes[i])]:
        del bound[index]
        refused[index] = (
            "places: the query names no place and this shape is index-sourced, so it takes "
            "no default scope"
        )
        logger.info(
            "shape %r is index-sourced and takes no default scope; dropped from the offer",
            shapes[index].shape_id,
        )
    return bound, refused


def _guard_judge(state: ResolveState, *, elected_has_data: bool) -> AlternateJudge:
    """The alternate guard's judge of the elected shape under this leg's pins: its phrase,
    its bindings, the properties the engine authored, its qualifier matches, whether a
    price-basis phrase went unread, whether the elected shape has data, the leg's quantity
    requirement (`state.quantity_requirement`, which the materialise check also reads), the
    kinds of the denominators read before bind (`state.denominator_kinds`), the
    denominator the quantity read chose (`state.named_denominator`) and the measure axes
    the status rule reads as open (`state.open_measure_axes`). It judges each alternate's
    members on the reading a question electing it gives (`_derived_reading`). A judge this
    pass built for the same elected shape under equal pins is reused
    (`state.alternate_judges`)."""
    pins = query_pins(
        state.variable,
        bindings=state.bindings,
        stray_values=stray_values(state.requirements),
        engine_authored=state.measure_elected_properties | state.defaulted_properties,
        qualifier_matches=for_shape(state.query_qualifier_matches, state.shape_draft),
        qualifier_readings=state.query_qualifier_readings,
        unread_price_basis=state.unread_price_basis,
        elected_has_data=elected_has_data,
        denominator_kinds=state.denominator_kinds,
        named_denominator=state.named_denominator,
        quantity=state.quantity_requirement,
        open_axes=state.open_measure_axes,
    )
    for judge in state.alternate_judges:
        if judge.elected is state.shape_draft and judge.pins == pins:
            return judge
    judge = AlternateJudge(
        pins,
        state.shape_draft,
        role_keys=_place_role_keys(state),
        derive=lambda shape: _derived_reading(state, shape),
    )
    state.alternate_judges.append(judge)
    return judge


def _derived_reading(state: ResolveState, shape: ShapeDraft) -> DerivedReading | str | None:
    """The reading of `shape`, a menu shape beside the elected one (`state.capped_shapes`),
    as a question electing it gives: the shape and bindings its walk reads
    (`alternate_plan`), the breakdown copy it walks included, the role keys its places bind
    under, and the properties those bindings name (`_named_properties`). Where its plan
    drops it, the reason the guard refuses it on, so nothing counts or admits an alternate
    the walk drops. `None` for a shape off the menu, as a sibling narrowed to its stand-in
    members is, and for a breakdown of the elected shape, which keeps its bindings."""
    index = next((i for i, menu in enumerate(state.capped_shapes) if menu is shape), None)
    if index is None or index == state.elected_index or index in state.breakdown_rivals:
        return None
    plan = alternate_plan(state, index)
    if isinstance(plan, Drop):
        return f"dropped: {plan.reason}"
    return DerivedReading(
        shape=plan.shape,
        bindings=tuple(plan.bindings),
        role_keys=plan.roles.role_keys,
        named=_named_properties(state.scope, plan.shape, plan.provenance),
    )


def _stray_properties(state: ResolveState) -> frozenset[str]:
    """The properties the reply drafted stray values on (`ResolveState.stray_drafts`)."""
    return frozenset(d.property_dcid for d in state.stray_drafts if d.property_dcid)


def _named_properties(
    scope: SourceScope | None, shape: ShapeDraft, provenance: Mapping[str, BindingProvenance]
) -> frozenset[str]:
    """The properties the question names on `shape` under bindings from `provenance`
    (`vetted_reply.NAMED_PROVENANCE`), and those a declared default fired on as open slots
    where the part's source scope names the dataset `shape` is served from
    (`_scope_names_dataset`)."""
    scope_named = _scope_names_dataset(scope, shape)
    return frozenset(
        prop
        for prop, source in provenance.items()
        if source in NAMED_PROVENANCE or (source == "when_open" and scope_named)
    )


def _scope_names_dataset(scope: SourceScope | None, shape: ShapeDraft) -> bool:
    """Whether the part's sources (`scope`) name the dataset `shape` is served from. True
    when the part includes a source (`SourceScope.named`) and the scope allows every dataset
    `shape` may answer from, the one it names, else those candidacy stamped
    (`ShapeDraft.datasets`)."""
    if scope is None or not scope.named:
        return False
    datasets = (shape.named_dataset,) if shape.named_dataset else shape.datasets or ()
    return bool(datasets) and all(dataset in scope.allowed for dataset in datasets)


def _place_role_keys(state: ResolveState) -> Callable[[ShapeDraft], RoleKeys]:
    """The role keys each shape's identity binds the query's places under and the axes they
    leave open (`entity_role_keys`), by shape id: the elected shape's as admitted and each
    bound alternate's (`state.alternate_place_roles`). A shape with no binding reads none.
    The guard elects the dataset that serves each shape under them."""
    bound = [
        (state.capped_shapes[index], roles) for index, roles in state.alternate_place_roles.items()
    ]
    if state.elected_place_roles is not None:
        bound.append((state.shape_draft, state.elected_place_roles))
    keys = {shape.shape_id: roles.role_keys for shape, roles in bound}
    return lambda shape: keys.get(shape.shape_id, RoleKeys())


def _offered_shapes(state: ResolveState, shapes: Mapping[int, ShapeDraft]) -> dict[int, ShapeDraft]:
    """Each alternate or sibling as the guard offers it (`AlternateJudge.offered`): a
    registry twin narrowed to its twin members, those matching the elected reading first,
    so it is offered as one of them (`_walk_plan`), and any other whole."""
    judge = _guard_judge(state, elected_has_data=False)
    return {index: judge.offered(shape) for index, shape in shapes.items()}


@dataclass(frozen=True)
class _AdmissionPlan:
    """The alternates candidate admission materialises beside the shape in play, decided by
    the status rule and the admission guards alone, before any read is made for them."""

    # Why each alternate the guards reject is left out, by capped-shape index: its roles
    # cannot bind the query's places, it cannot take the default scope the query gives it,
    # or it contradicts the query's wording.
    inadmissible: dict[int, str]
    # The offered alternates that pass the guards, and those within the candidate budget.
    eligible: list[int]
    alt_indices: list[int]


def _offered(state: ResolveState) -> dict[int, CandidateBasis | None]:
    """The alternates the status rule offers beside the shape in play, by capped-shape
    index in the order admission materialises them, each with its basis (`None` for one
    that rides on a refusal).

    The registry twins come first, whether or not P has data: the equivalent-indicator
    diversion serves the preferred one in P's place or lists them on P. Beside an elected
    shape with data, R follows (rule 2). Beside one without, rule 1's stand-ins re-election
    found with data follow, else the nominated readings that ride on the refusal. Before the
    elected shape is read, both cases are planned, so the walks either needs start beside
    its read. The other breakdowns of a family with no total come first, whether or not P
    has data: P is one breakdown among them."""
    plan = state.status_plan
    offered: dict[int, CandidateBasis | None] = dict.fromkeys(state.breakdown_rivals, "breakdown")
    offered.update(dict.fromkeys(plan.twins, "twin"))
    read = state.mat_result is not None
    if not read or state.elected_has_data:
        offered.update((alternative.index, alternative.basis) for alternative in plan.rivals)
    if read and not state.elected_has_data and state.sibling_candidates:
        offered.update(dict.fromkeys(state.sibling_candidates, "structural"))
    elif not read or not state.elected_has_data:
        offered.update((i, offered.get(i)) for i in plan.riders)
    return offered


def _plan_admission(state: ResolveState) -> _AdmissionPlan:
    """Apply the admission guards and the candidate budget to the alternates the status
    rule offers beside the shape in play (`_offered`), making no request.

    A shape that is not a reading of the shape in play (`alternate_guard`) is rejected
    before budget or materialisation. Registry twins pass for equivalent-indicator handling.
    A shape whose roles the query's places cannot bind, or that cannot take the default
    scope a query naming no place gives it (`state.unbindable_alternates`), is rejected the
    same way, twins included. The status rule plans over the guarded menu
    (`_plan_status`), so the guards reject here only readings a plan under other pins
    offered. The plan is made twice: before any read, and once the shape in play's data is
    known (`admit_alternates`), when a lower-ranked price basis of the same family is
    refused too on a closed price-basis axis. The budget applies once, to the eligible
    alternates in offer order, so `eligible` longer than `alt_indices` is the evidence that
    it dropped one (`CandidateSet.truncated`). Each planned alternate's basis is kept on
    the state (`ResolveState.offer_bases`).
    """
    chosen = state.elected_index
    budget = max(0, settings().max_candidates - 1)
    offered = _offered(state)
    bindable = [(i, state.capped_shapes[i]) for i in offered if i in state.alternate_place_roles]
    judge = _guard_judge(state, elected_has_data=state.elected_has_data)
    inadmissible = {**state.unbindable_alternates, **judge.inadmissible(bindable)}
    eligible = [
        i
        for i in offered
        if 0 <= i < len(state.capped_shapes) and i != chosen and i not in inadmissible
    ]
    alt_indices = [] if state.force_single_shape_path else eligible[:budget]
    state.offer_bases = {i: basis for i in alt_indices if (basis := offered[i]) is not None}
    return _AdmissionPlan(inadmissible=inadmissible, eligible=eligible, alt_indices=alt_indices)


@dataclass(frozen=True)
class _WalkPlan:
    """What the walk of an alternate reads (`_walk_plan`): the shape it walks, its
    bindings, the assignment of the query's places it is walked under, where each binding
    came from (`vetted_reply.binding_provenance`), and what rides on the alternate the
    walk returns (`candidates._Alternate`): the properties its settling binds as the query's
    text reads them, those that bound a grouping, those its measure election forced and
    those its declared and slot defaults bound. A breakdown or a registry twin includes
    none."""

    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    roles: PlaceAssignment
    text_recognized: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    measure_elected: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()
    provenance: Mapping[str, BindingProvenance] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class Drop:
    """Why an alternate's plan drops it (`alternate_plan`): no walk reads it, the guard
    refuses it on this reason (`_derived_reading`), and neither the status rule nor the
    candidate budget counts it."""

    reason: str


type AlternatePlan = _WalkPlan | Drop
"""An alternate's plan: what its walk reads, or why it drops (`alternate_plan`)."""


_WalkKey = tuple[object, ...]


def _walk_key(index: int, plan: _WalkPlan) -> _WalkKey:
    """The memo key of a walk: everything `walk_alternate` reads from the request and every
    field of the plan its result includes (`candidates._Alternate`). That is the alternate,
    by capped-shape index, the members it is walked through, the dataset its shape names
    and its slots, the role keys its places bind under, its bindings with the values
    grounding narrowed out of each (`_walk_plan`), and the properties its settling binds as
    the text reads them, by a grouping, by its measure election and by a default. The
    scope is the leg's, fixed once vetting runs."""
    role_keys = plan.roles.role_keys
    bindings = tuple(
        (
            b.axis,
            b.property_dcid,
            b.kind,
            tuple(b.value_dcids),
            b.evidence,
            b.sampled,
            tuple(b.narrowed_out),
        )
        for b in plan.bindings
    )
    return (
        index,
        tuple(plan.shape.sv_arc_facts or {}),
        plan.shape.named_dataset,
        tuple((key.axis, key.property_dcid) for key in plan.shape.slot_keys),
        tuple(sorted(role_keys.bound)),
        tuple(sorted(role_keys.open)),
        bindings,
        tuple(sorted(plan.text_recognized)),
        tuple(sorted(plan.grouped)),
        tuple(sorted(plan.measure_elected)),
        tuple(sorted(plan.defaulted)),
    )


def _alternate_settled(state: ResolveState, index: int) -> SettledShape:
    """The bindings of the alternate at `index` as the election's pipeline settles the
    reply on its shape (`phase_election.settle_shape`), writing nothing to `state`. The
    settling reads the part as it stood on entry to the election
    (`ResolveState.pre_election`), as the elected shape's does, so no install of the
    elected reading reaches it and no rule of that reading reads as engine-authored. The
    shape is the menu's as recalled (`state.capped_shapes`), so its sole options, partition
    values and breakdown read the whole population a question electing it reads. The
    drafts are the reply's as the binder wrote them (`ResolveState.reply_drafts`) and its
    stray drafts (`ResolveState.stray_drafts`), on the properties the shape declares
    (`_alternate_drafts`). The places are those assigned to the alternate (`_alternate_binder`).
    Settled once per election entry and assignment of the alternate's places
    (`ResolveState.alternate_settles`). A direction rival's places are the elected shape's
    (`ResolveState.direction_rivals`), fixed for its index within one election."""
    _settles_beside(state, index)
    memo = state.alternate_settles.get(index)
    if memo is not None:
        return memo[1]
    shape = state.capped_shapes[index]
    settled = settle_shape(
        _election_entry(state),
        shape,
        _alternate_drafts(state, shape),
        _alternate_binder(state, index),
    )
    state.alternate_settles[index] = (state.alternate_place_roles.get(index), settled)
    return settled


def _settles_beside(state: ResolveState, index: int | None = None) -> None:
    """Empty the settle and plan memos when another election has taken the place of the one
    they were made on, whose entry (`ResolveState.pre_election`) they read as
    `ResolveState.alternate_settles_entry`, and forget the alternate at `index`'s settling
    and plan when they were made under another assignment of its places than
    `state.alternate_place_roles` records: the part binds its alternates' places again each
    time it plans them (`_plan_alternates`), within one election too.

    A settling and a plan read the election's entry, the alternate's places and the reply's
    drafts, and nothing of the elected shape (`_alternate_settled`, `_alternate_plan`), so a
    copy of the elected shape installed in its place, a breakdown's among them, keeps
    both."""
    if state.alternate_settles_entry is not state.pre_election:
        state.alternate_settles.clear()
        state.alternate_plans.clear()
        state.alternate_settles_entry = state.pre_election
    if index is None:
        return
    memo = state.alternate_settles.get(index)
    if memo is not None and memo[0] != state.alternate_place_roles.get(index):
        del state.alternate_settles[index]
        state.alternate_plans.pop(index, None)


def alternate_plan(state: ResolveState, index: int) -> AlternatePlan:
    """The plan of the alternate at `index`, a capped shape settled on its reading:
    what its walk reads, or why it drops. The guard derives its reading from the plan
    (`_derived_reading`), and through the guard the status rule (`_plan_status`) and the
    candidate budget (`_plan_admission`) count only what the walk (`_walk_plan`) reads.
    Made once per election and assignment of its places, as its settling is
    (`ResolveState.alternate_plans`).

    The walk reads the bindings the election's pipeline settles the reply on its shape
    (`_alternate_settled`), under the places that settling binds, with the shape the
    settling leaves, naming the dataset the part is served from and narrowed to the slots
    its identity includes. A family with no total the settling offers as a breakdown walks as
    the copy a question electing the shape installs (`elect_breakdown`). A settling that
    refuses (`SettledShape.refusal`), a drafted value the question names that its shape does
    not appear in its taxonomy (`_named_unheld`), or places that refuse to bind drop the alternate. The plan
    includes the settling's records, so the alternate's Spec states the slots its measure
    election forced and its defaults bound as the same shape elected states them.

    Every reader is synchronous and reads the plan `ready_alternate_plans` made beside the
    elected shape in play, so no reader makes a plan or the read one can need."""
    _settles_beside(state, index)
    plan = state.alternate_plans.get(index)
    assert plan is not None, f"no plan made for alternate {index} (`ready_alternate_plans`)"
    return plan


async def ready_alternate_plans(state: ResolveState) -> None:
    """Make the plan of every alternate a reader can ask for (`alternate_plan`) beside the
    elected shape in play: each capped shape whose roles the query's places bind
    (`state.alternate_place_roles`) other than the elected shape and its breakdowns, whose
    readings the guard derives from no plan (`_derived_reading`). A plan already made
    under the alternate's places is kept. The settlings run off the event loop, one
    thread for the batch, and a plan whose breakdown election reads coverage
    (`_plan_reads`) is made off it too, as the elected shape's is (`_settle_breakdown`),
    the reads side by side. An alternate whose settling or plan raises drops
    (`_guarded_plan`, `_failed_optional_read`), so one alternate cannot fail the part, and
    one that lost a read on the way notes it."""
    _settles_beside(state)
    indices = [
        index
        for index in sorted(state.alternate_place_roles)
        if index != state.elected_index and index not in state.breakdown_rivals
    ]
    for index in indices:
        _settles_beside(state, index)
    indices = [index for index in indices if index not in state.alternate_plans]
    if not indices:
        return
    settled = await asyncio.to_thread(_settle_each, state, indices)
    reading: list[int] = []
    for index in indices:
        match settled[index]:
            case Drop() as dropped:
                state.alternate_plans[index] = dropped
            case True:
                reading.append(index)
            case False:
                state.alternate_plans[index] = _guarded_plan(state, index)
    plans = await asyncio.gather(
        *(asyncio.to_thread(_guarded_plan, state, index) for index in reading)
    )
    state.alternate_plans.update(zip(reading, plans, strict=True))


def _settle_each(state: ResolveState, indices: Sequence[int]) -> dict[int, bool | Drop]:
    """Settle each alternate at `indices` (`_alternate_settled`), by index: whether its plan
    reads coverage (`_plan_reads`), or the `Drop` of one whose settling raised
    (`_dropped_for`)."""
    settled: dict[int, bool | Drop] = {}
    for index in indices:
        try:
            settled[index] = _plan_reads(state, index)
        except Exception as exc:
            settled[index] = _dropped_for(state, index, exc)
    return settled


def _guarded_plan(state: ResolveState, index: int) -> AlternatePlan:
    """`_alternate_plan`, or the `Drop` of an alternate whose plan raised
    (`_dropped_for`)."""
    try:
        return _alternate_plan(state, index)
    except Exception as exc:
        return _dropped_for(state, index, exc)


def _dropped_for(state: ResolveState, index: int, exc: Exception) -> Drop:
    """The `Drop` of the alternate at `index`, whose settling or plan raised `exc`
    (`_failed_optional_read`)."""
    _failed_optional_read(
        exc,
        read="alternate settle",
        failure=f"part {state.variable_index}: the alternate at menu index {index} drops: "
        "its settling or plan",
    )
    return Drop(f"its settling or plan raised {type(exc).__name__}")


def _failed_optional_read(exc: Exception, *, read: str, failure: str) -> bool:
    """Record `exc`, which an optional reading beside the elected one raised, and return
    whether it lost a read. The reading drops and the elected result stands: an alternate's
    settling (`_settle_each`) or plan (`_guarded_plan`), or a stand-in's replayed election
    (`_replayed_election`). A read it lost (`degraded_reads.LOST_READ_ERRORS`) is noted as
    `read` (`note_lost_read`), so no cache stores an answer the reading is missing from only
    because a read failed, and logged at warning. Any other exception is a fault in the code,
    logged at error with its traceback. `failure` names the reading in the log line.
    Cancellation is no exception of the reading's, so it never reaches here."""
    if isinstance(exc, LOST_READ_ERRORS):
        note_lost_read(read, exc)
        logger.warning("%s lost a read: %s: %s", failure, type(exc).__name__, exc)
        return True
    logger.error("%s raised %s", failure, type(exc).__name__, exc_info=exc)
    return False


def _plan_reads(state: ResolveState, index: int) -> bool:
    """Whether the plan of the alternate at `index` reads coverage: its settling offers a
    `Candidates` breakdown whose election reads members recall missed
    (`_breakdown_unread`)."""
    settled = _alternate_settled(state, index)
    repair = settled.repair
    if settled.refusal is not None or repair is None or repair.settled is None:
        return False
    decision = repair.settled.breakdown
    return isinstance(decision, Candidates) and bool(
        _breakdown_unread(repair.settled.shape, decision)
    )


def _alternate_plan(state: ResolveState, index: int) -> AlternatePlan:
    """`alternate_plan`, made from the alternate's settling (`_alternate_settled`), which
    `ready_alternate_plans` has kept. Where `max_candidates` cuts the signatures of a
    breakdown the settling offers, `elect_breakdown` reads coverage, so this blocks then."""
    settled = _alternate_settled(state, index)
    if (refusal := settled.refusal) is not None:
        return Drop(f"its settled bindings refuse ({refusal})")
    if named := _named_unheld(state, state.capped_shapes[index], settled):
        return Drop(f"it holds no value of {named} the question names")
    repair = settled.repair
    assert repair is not None and repair.settled is not None  # set wherever none refuses
    if not isinstance(repair.place_roles, PlaceAssignment):
        return Drop(f"its places do not bind ({repair.place_roles})")
    shape, bindings = repair.settled.shape, repair.settled.bindings
    if isinstance(decision := repair.settled.breakdown, Candidates):
        shape, bindings, _signature = elect_breakdown(state, shape, bindings, decision)[0]
    return _WalkPlan(
        shape,
        bindings,
        repair.place_roles,
        text_recognized=settled.reply.text_recognized_properties,
        grouped=settled.reply.grouped_properties,
        measure_elected=repair.settled.measure_forced,
        defaulted=frozenset(
            prop
            for fired in repair.fired_defaults
            if (prop := fired.entry.property_dcid) is not None
        )
        | repair.settled.shape_defaulted,
        provenance=binding_provenance(settled, stray_properties=_stray_properties(state)),
    )


def _election_entry(state: ResolveState) -> ResolveState:
    """The part as it stood on entry to the election (`ResolveState.pre_election`), which
    every settling reads."""
    snapshot = state.pre_election
    assert snapshot is not None  # taken on entry to `phase_election._phase_settle`
    return snapshot


def _alternate_drafts(state: ResolveState, shape: ShapeDraft) -> list[SlotBindingDraft]:
    """The reply's drafts as the binder answered, then its stray drafts, on the properties
    `shape` declares, grounded on `shape` as a reply electing it is (`bind.grounded_drafts`):
    what a reply electing `shape` would leave it. The drafts are taken before any grounding
    on the elected shape, so no rule of that grounding reaches `shape`. A stray draft on a
    property already has the same draft.

    A drafted value absent from `shape`'s taxonomy was written for the elected `shape` and does
    not transfer. A draft with no matching taxonomy value leaves its slot to the engine. A
    set retains only values present in the taxonomy. One the question's words name drops the alternate
    (`_named_unheld`)."""
    return [draft for draft, _unheld in _held_drafts(state, shape)]


def _named_unheld(
    state: ResolveState, shape: ShapeDraft, settled: SettledShape
) -> tuple[tuple[str, str], ...]:
    """The values of each draft on a property `shape` declares that no taxonomy value of
    `shape` has at all, which the question names for `shape`
    (`value_labels.named_values`), by property. A value is named when a qualifier match or
    menu choice of the alternate's settling (`settled`) covers it, or when the
    question's words spell a name of it, under the labels available to the part without a graph read
    (`value_labels.held_value_labels`). Such a draft leaves its slot to the engine
    (`_held_drafts`), so the alternate would serve every value of the slot where the elected
    answer refuses on the named one (`region.unrealisable`). The alternate is dropped
    (`_walk_plan`). A set the shape has a value of binds that value, by membership, as on
    the elected shape."""
    named: list[tuple[str, str]] = []
    for draft, unheld in _held_drafts(state, shape):
        prop = draft.property_dcid
        if prop is None or not unheld or draft.value_dcids:
            continue
        labels = held_value_labels(state, unheld)
        named.extend(
            (prop, value)
            for value in named_values(state, prop, unheld, labels, settled=settled.reply)
        )
    return tuple(named)


def _held_drafts(
    state: ResolveState, shape: ShapeDraft
) -> list[tuple[SlotBindingDraft, tuple[str, ...]]]:
    """Each reply or stray draft on a property `shape` declares, grounded on `shape`
    (`bind.grounded_drafts`), paired with values its taxonomy excludes: values grounding
    narrowed out of a set (`SlotBindingDraft.narrowed_out`), or all values of a draft that
    no taxonomy value can apply to (`measure_election.applies_value`), leaving the slot to the
    engine. These cases occur only where sets narrow during grounding (`bind.narrows_at`).
    Elsewhere, a population may lack a value without disproving it, so drafts stay as written
    and the alternate's walk decides."""
    declared = {slot.property_dcid for slot in shape.slot_keys if slot.property_dcid}
    drafted = {draft.property_dcid for draft in state.reply_drafts}
    taxonomy = (shape.slot_taxonomy or {}) if narrows_at(shape) == "grounding" else {}
    held: list[tuple[SlotBindingDraft, tuple[str, ...]]] = []
    for draft in grounded_drafts(
        [
            draft
            for draft in (
                *state.reply_drafts,
                *(d for d in state.stray_drafts if d.property_dcid not in drafted),
            )
            if draft.property_dcid in declared
        ],
        shape,
    ):
        options = taxonomy.get(f"{draft.axis}:{draft.property_dcid}")
        if (
            draft.kind in ("value", "set")
            and draft.value_dcids
            and options
            and not any(applies_value(v, o) for v in draft.value_dcids for o in options)
        ):
            held.append((left_to_the_engine(draft), tuple(draft.value_dcids)))
        else:
            held.append((draft, draft.narrowed_out))
    return held


def _alternate_binder(state: ResolveState, index: int) -> Callable[[ShapeDraft], PlacedRoles]:
    """The assignment of the query's places to the alternate at `index` is the one the status
    rule reads its data on (`state.alternate_place_roles`), so its walk, its Spec and the
    status plan (`_plan_status`) read one assignment. That assignment is made after the
    election (`_plan_alternates`), with the elected shape's axis and settled direction, a
    deliberate read of the elected reading, as a direction rival's places are the elected
    shape's. A debt total's recipient stays the recipient of a by-creditor alternate. A
    stand-in's replayed election makes a separate assignment, as a fresh election does. The region record
    is the one the part as it stood on entry to the election settles for the shape asked
    for (`ResolveState.pre_election`, `place_roles.placed_roles`), so nothing is written."""
    rival = state.direction_rivals.get(index)
    if rival is not None:
        return lambda _shape: PlacedRoles(rival)
    snapshot = _election_entry(state)
    assignment = state.alternate_place_roles.get(index)
    if assignment is None:
        # A reader outside the pass's phases settles before the part assigns its alternates'
        # places, since every plan is made after `_plan_alternates`.
        return lambda shape: placed_roles(snapshot, shape)
    return lambda shape: PlacedRoles(assignment, placed_roles(snapshot, shape).region_record)


def _walk_plan(
    state: ResolveState, index: int, shape: ShapeDraft, *, elected_has_data: bool
) -> _WalkPlan | None:
    """What the walk of the alternate at `index`, offered as `shape`, reads, or `None` when
    it has no bindings to walk under.

    A breakdown of the elected shape walks under its bindings
    (`ResolveState.breakdown_rivals`), and a registry twin of the elected reading, by the
    predicate that offers it through its twin members (`AlternateJudge.is_twin`,
    `_offered_shapes`), under those of the `StatVar` it is offered as, its identity
    (`alternate_representative`, under `elected_has_data`). Each judges the whole totals
    its places offer under those bindings (`_judged_assignment`).

    Any other alternate walks as its plan says (`alternate_plan`), which is offered whole
    (`AlternateJudge.offered`), and is dropped where its plan drops it."""
    if index in state.breakdown_rivals:
        bindings = list(state.breakdown_rivals[index])
        return _WalkPlan(shape, bindings, _judged_assignment(state, index, shape, bindings))
    if _guard_judge(state, elected_has_data=False).is_twin(state.capped_shapes[index]):
        rep_sv = alternate_representative(
            shape, elected_bindings=state.bindings, elected_has_data=elected_has_data
        )
        if rep_sv is None:
            return None
        bindings = standard_bindings_from_arcs(shape=shape, rep_sv_dcid=rep_sv)
        return _WalkPlan(shape, bindings, _judged_assignment(state, index, shape, bindings))
    plan = alternate_plan(state, index)
    if isinstance(plan, Drop):
        logger.info("alternate %r dropped: %s", shape.shape_id, plan.reason)
        return None
    return plan


def _judged_assignment(
    state: ResolveState, index: int, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> PlaceAssignment:
    """The assignment the alternate at `index`, offered as `shape` and walked under
    its `bindings`, is walked under: its places with the first whole total its shape
    offers on a side they leave unnamed (`place_roles.whole_total_candidates`) whose indicators
    those bindings, named and in canonical form under that total's role keys, stand
    (`candidates._served_alternate`, `place_roles.holds_whole_total`), else its places as
    bound (`state.alternate_place_roles`). A breakdown copy's bindings keep the elected
    shape's sampled claims, which select no statistical variables until the walk confirms them."""
    placed = state.alternate_place_roles[index]
    for whole in whole_total_candidates(state, state.capped_shapes[index], placed):
        served = _served_alternate(shape, whole.role_keys, bindings, scope=state.scope)
        if served is None:
            continue
        served_shape, served_bindings = served
        pinned = canonical_pin_bindings(served_shape, served_bindings, whole.role_keys)
        if holds_whole_total(state, served_shape, whole, without_sampled_claims(pinned)):
            return whole
    return placed


def _start_alternate_walks(
    state: ResolveState, shapes: Mapping[int, ShapeDraft], *, elected_has_data: bool
) -> None:
    """Start the walk of each of `shapes`, by capped-shape index and narrowed to the members
    it is offered through (`_offered_shapes`), under the bindings and the assignment it is
    walked under (`_walk_plan`), on `_WALK_POOL`, and keep each in `state.alternate_walks`
    under its `_walk_key`. A walk already kept is not started again. With no walks to run
    (`state.role_class_walks` is `None`) the election does not make any request, so nothing is
    started and `_walk` elects in place."""
    if state.role_class_walks is None:
        return
    for index, shape in _offered_shapes(state, shapes).items():
        plan = _walk_plan(state, index, shape, elected_has_data=elected_has_data)
        if plan is None:
            continue
        key = _walk_key(index, plan)
        if key in state.alternate_walks:
            continue
        state.alternate_walks[key] = _submit_walk(state, plan)


def _walk_args(state: ResolveState, plan: _WalkPlan) -> dict:
    return {
        "shape": plan.shape,
        "role_keys": plan.roles.role_keys,
        "bindings": plan.bindings,
        "graph": state.graph,
        "deadline": state.deadline,
        "role_class_walks": state.role_class_walks,
        "scope": state.scope,
        "text_recognized": plan.text_recognized,
        "grouped": plan.grouped,
        "measure_elected": plan.measure_elected,
        "defaulted": plan.defaulted,
    }


def _submit_walk(state: ResolveState, plan: _WalkPlan) -> Future:
    """Queue the walk `plan` names on `_WALK_POOL` (`walk_alternate`)."""
    return submit_with_context(_WALK_POOL, walk_alternate, **_walk_args(state, plan))


def _members_holding_bound_values(
    shape: ShapeDraft, bound_values: Mapping[str, list[str]]
) -> dict[str, dict]:
    """Return the members `shape` stands for (`shape_population_arcs`) that assert every
    property `bound_values` binds, at a bound value, with their arcs.

    A qualifier variant measures the elected quantity only when it keeps the elected
    bindings: nominal GDP beside inflation-adjusted GDP both include
    ``activitySource=GrossDomesticProduction``, and GNI at purchasing power parity includes
    another value. No bound value admits every member.
    """
    return {
        sv: arcs
        for sv, arcs in shape_population_arcs(shape).items()
        if all(read_constraints(arcs).get(prop) in values for prop, values in bound_values.items())
    }


def _stand_in_members(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> dict[str, dict]:
    """The members of the stand-in `shape` that keep the elected `bindings`, with their arcs:
    those asserting every property a binding the request named binds at a bound value
    (`_members_holding_bound_values`), and no value other than the one a value the request
    did not name binds (`sole_option_properties`). Such a value is the elected family's
    description of itself, so a member stating nothing on its property reads the same
    quantity another way: the IDS gross national income states its income as
    ``economicActivityType`` beside the Atlas method's ``activitySource=GrossNationalIncome``."""
    unnamed = sole_option_properties(bindings)
    asked = bound_values_from_bindings([b for b in bindings if b.property_dcid not in unnamed])
    sole = bound_values_from_bindings([b for b in bindings if b.property_dcid in unnamed])
    return {
        sv: arcs
        for sv, arcs in _members_holding_bound_values(shape, asked).items()
        if all(read_constraints(arcs).get(prop) in (None, *values) for prop, values in sole.items())
    }
