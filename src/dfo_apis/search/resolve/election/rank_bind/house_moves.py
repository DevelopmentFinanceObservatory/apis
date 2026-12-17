from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    grounded_drafts,
    slot_name,
    split_stray_bindings,
)
from dfo_apis.search.binding.binders.base import BindRequest, BindResult, PolicyContractError
from dfo_apis.search.binding.binders.code_pinned import code_pinned_bind
from dfo_apis.search.binding.binders.election import (
    held_on_move,
    holds_values_on_its_slots,
    reelect,
    still_unplaced,
)
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyName, PolicyPool
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevFailure
from dfo_apis.search.binding.binders.jev.menu import describe
from dfo_apis.search.binding.binders.jev.request import move_questions
from dfo_apis.search.binding.binders.part_log import elapsed_ms
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_vocabulary
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.interpretation import Interpretation
from dfo_apis.search.reading.matches.qualifier_lookup import QualifierSpan
from dfo_apis.search.resolve.election.admissibility import (
    judge_measure_and_roles,
    judge_pinned_parts,
)
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _HousePolicyStep,
    _match_query_qualifiers,
    _part_sources,
    _Seat,
    _ShapeRead,
    _slot_properties,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _dataset_candidates,
    _derived_house_shapes,
)
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import _shape_qualifiers
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _narrowed,
    _outside_unit_text,
    _QueryQualifiers,
    logger,
)
from dfo_apis.search.resolve.election.rank_bind.query_records import (
    _asks_unplaced_split,
    _elected_index,
    _elected_pool,
    _logged_verdicts,
)
from dfo_apis.search.resolve.grounding.availability import (
    SeriesReader,
    has_data_where_asked,
    series_at_places,
)
from dfo_apis.search.resolve.grounding.ground import _shape_with_taxonomy
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    Requirement,
    ValueRule,
    merge_lists,
    unapplied_departure,
    with_requirement,
)
from dfo_apis.search.resolve.places.decisions import PartyReadingWithdrawn
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
)
from dfo_apis.search.resolve.places.place_roles import (
    on_undirected_axis,
    without_open_axis_gaps,
)
from dfo_apis.search.resolve.readings.value_labels import draft_value_labels, named_values
from dfo_apis.search.retrieval.units.departures import qualifier_property
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    note_degraded_read,
    note_words_read,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeSystemDeclaration, StatVarRow


def _log_bind_decision(state: ResolveState, decision: BindResult | None) -> None:
    """One line per bind call, ``bind_decision`` and a JSON object: the part and pass, the
    binder, the menu's shape ids, the shape the binder chose (``chosen``), the one the house
    policies elect (``elected``) and the one the part answers with after the menu-rank
    tie-break (``answered``, `_elected_index`), each None when the reply elects none, the
    policy pool, the policies that narrowed, the reply's
    ratings as it wrote them (None on a refusal), the binder's scores
    (`BindResult.scores`, Jev's per-shape measure score among them), beside them the
    verdict rule 4 read on each name of measure nouns the variable contains, for each menu
    shape (``verdicts``, `_logged_verdicts`), the facts the policies read of
    each pool shape, the axis a place named without a direction is read on and the rule
    that settled it (`ResolveState.undirected`, None while it stays open), and whether the
    schema refused the reply (`decision` None)."""
    pool = decision.policy_pool if decision is not None else None
    choice = decision.policy_choice if decision is not None else None
    output = decision.output if decision is not None else None
    record = {
        "part": state.variable_index,
        "pass": state.pool,
        "binder": decision.binder if decision is not None else state.binder.name,
        "menu": [shape.shape_id for shape in state.capped_shapes],
        "chosen": pool.measuring[0] if pool is not None else None,
        "elected": choice.survivor if choice is not None else None,
        "answered": _elected_index(state) if choice is not None else None,
        "pool": list(pool.measuring) if pool is not None else [],
        "fired": list(choice.fired) if choice is not None else [],
        "ratings": [r.model_dump() for r in output.measuring] if output is not None else None,
        "scores": dict(decision.scores) if decision is not None else {},
        "verdicts": _logged_verdicts(state),
        "facts": [asdict(f) for f in choice.facts] if choice is not None else [],
        "undirected_axis": state.undirected_axis,
        "undirected_rule": state.undirected.rule if state.undirected is not None else None,
        "refused": decision is None,
    }
    logger.info("bind_decision %s", json.dumps(record, separators=(",", ":")))


async def _bind_on_code(
    state: ResolveState, request: BindRequest, *, policies: _HousePolicyStep
) -> tuple[BindResult, dict | None]:
    """`request` bound on its publisher code alone (`code_pinned.code_pinned_bind`), with no
    model call and so no usage. A code-pinned bind that raises before the house policies run
    (`policies`) is logged at ERROR and the part's binder answers `request`
    (`ResolveState.binder`), as `FallbackBinder.bind` answers a raising Jev call from its
    fallback. One that raises after they ran breaks the house-policy contract
    (`PolicyContractError`)."""
    try:
        return code_pinned_bind(request), None
    except Exception as exc:
        if policies.calls:
            raise PolicyContractError(
                "the code-pinned bind raised after the house policies ran"
            ) from exc
        logger.error(
            "code-pinned bind raised for %r; asking the binder", state.variable, exc_info=exc
        )
    return await state.binder.bind(request, llm=state.llm)


async def elect_reply(state: ResolveState, index: int) -> None:
    """Make the kept reply (`ResolveState.bind_result`) elect the menu shape at `index`.

    At the reply's index its drafts stand as the binder grounded them. At another, the
    drafts as the binder wrote them (`bind._UniversalBindOutput.drafted`) are grounded on
    that shape (`bind.grounded_drafts`), as a reply electing it is
    (`bind.ground_bind_output`). The drafts that bind a value on a property the shape has
    no slot for then leave the reply (`split_stray_bindings`, `ResolveState.stray_drafts`),
    and each value they draft is a requirement (`_stray_requirements`) that replaces the
    previous election's in the ledger, before any refusal of settlement can judge or name
    it. A reply that elects nothing drafts no stray, so it records none."""
    output = state.bind_result
    if index != output.chosen_shape_index:
        drafted = output.bindings if output.drafted is None else output.drafted
        output = output.model_copy(
            update={
                "chosen_shape_index": index,
                "bindings": grounded_drafts(list(drafted), state.capped_shapes[index]),
            }
        )
    output, stray = split_stray_bindings(output, state.capped_shapes)
    previous = state.stray_requirements
    state.bind_result = output
    state.stray_drafts = stray
    state.stray_requirements = await _stray_requirements(state, stray) if stray else ()
    requirements = tuple(r for r in state.requirements if r not in previous)
    for requirement in state.stray_requirements:
        requirements = with_requirement(requirements, requirement)
    state.requirements = requirements


def _write_menu(state: ResolveState, menu: Sequence[ShapeDraft]) -> None:
    """Seat `menu` on the part: the shapes the bind reads (`ResolveState.capped_shapes`)
    and the admissible readings. The menu the prune seats takes it (`_prune_and_rank`),
    and so does a menu with a shape seated after the binder's (`_take_seat`)."""
    state.capped_shapes = list(menu)
    state.interpretations = replace(
        state.interpretations,
        admissible=tuple(Interpretation(shape=shape) for shape in menu),
    )


def _read_bind_menu(
    state: ResolveState, menu: Sequence[ShapeDraft], *, series: SeriesReader | None
) -> list[_ShapeRead]:
    """Each shape of `menu`'s admitted qualifiers and ties (`_shape_qualifiers`), written
    to the part merged, and whether each has data where the part asks
    (`has_data_where_asked` over `series`), written as `ResolveState.menu_availability`,
    empty when the part names no place (`series` None). The bind reads its menu so
    (`_phase_bind`), and so does a menu with a shape seated after the binder's
    (`_take_seat`). Returns the reads in menu order."""
    reads = [_shape_qualifiers(state, shape) for shape in menu]
    state.admitted_qualifiers = merge_lists(matches for matches, _ties, _unheld in reads)
    state.admitted_ties = merge_lists(ties for _matches, ties, _unheld in reads)
    state.menu_availability = (
        []
        if series is None
        else [has_data_where_asked(state, shape, series=series) for shape in menu]
    )
    return reads


def _answer_on_basis_sibling(
    state: ResolveState,
    output: _UniversalBindOutput,
    step: _HousePolicyStep,
    seat: _Seat,
    *,
    series: SeriesReader | None,
) -> tuple[_UniversalBindOutput, _Seat]:
    """`output` answering on the basis sibling the house policies elected
    (`_HousePolicyStep.basis_move`), with the sibling's seat, when it still elects the menu
    shape the sibling joined beside, else `output` and `seat` as they are. The sibling
    takes a seat after the binder's menu (`_take_seat`), with its admitted qualifiers
    and availability, and the drafts move to it as a policy's move does
    (`election.reelect`), checked against the drafts the step judged it on. The binder
    judged no word on the sibling, so the stated-words read rates its words afresh
    (`phase_election._rated_words`, `StatedWordsRequest.on_bind_menu`). Raises
    `PolicyContractError` when the sibling does not have a value the phrase names."""
    move = step.basis_move
    assert move is not None
    if output.chosen_shape_index != move.source:
        return output, seat
    sibling = step.shape(move.sibling)
    known = step.sibling_reads.get(move.sibling)
    read = known[0] if known is not None else _shape_qualifiers(state, sibling)
    moved = _take_seat(
        state,
        output,
        sibling,
        read=read,
        source=move.source,
        fired=(),
        drafts=output.bindings,
        judged=(step.shape(move.pick), move.drafts),
        series=series,
    )
    return moved, _Seat(shape=sibling, index=moved.chosen_shape_index, read=read)


def _take_seat(
    state: ResolveState,
    output: _UniversalBindOutput,
    target: ShapeDraft,
    *,
    read: _ShapeRead,
    source: int,
    fired: Sequence[PolicyName],
    drafts: Sequence[SlotBindingDraft],
    judged: tuple[ShapeDraft, Sequence[SlotBindingDraft]] | None = None,
    reading: _MenuReading | None = None,
    series: SeriesReader | None,
) -> _UniversalBindOutput:
    """`output` answering on `target`, the one writer of every seat a house policy moves
    the election to after the binder's call: the basis sibling the policies elected
    (`_answer_on_basis_sibling`) and the house rule's dataset's shape
    (`_house_dataset_step`), in place of the shape at `source`.

    The election's drafts are first drafted onto `target`, at the seat it takes: its menu
    index, or the seat after the menu for a `target` off it. They come from the binder's
    answers that it keeps for every shape of its menu and `target` is on that
    menu (`BindResult.redraft`, Jev), with the phrases `target`'s qualifiers (`read`)
    place leaving `unplaced` (`election.still_unplaced`). Else `drafts` re-drafted onto it
    as a policy's move re-drafts them (`election.reelect`), checked against `judged`, the
    shape and drafts the move was judged on, where given. A move that breaks the contract
    raises there, before the part takes any of it.

    The part then takes the move. The part's texts read in `target`'s vocabulary
    (`reading`, `_write_menu_reading`) are written where given; a `target` off the menu
    takes the seat after it, and the menu with it is seated and read as the binder's was
    (`_write_menu`, `_read_bind_menu` over `series`), so every field the part keeps per
    menu shape covers it. The decision states the move: the seat in the pool with
    `source`'s election probability, elected, `source` set aside and the seat not, and
    `fired` after the policies that ran in the binder's call, so the rank after the
    election keeps it (`_elected_index`), and the seat leaves `also_plausible`.

    Raises `PolicyContractError` when `target` does not have a value the phrase names,
    with the part's menu, reading, availability and decision as they were."""
    pool, choice = _elected_pool(state)
    decision = state.bind_decision
    assert decision is not None
    menu = state.capped_shapes
    on_menu = next((i for i, shape in enumerate(menu) if shape is target), None)
    seat = len(menu) if on_menu is None else on_menu
    shapes = menu if on_menu is not None else [*menu, target]
    on_bind_menu = state.bind_menu_size is not None and seat < state.bind_menu_size
    redraft = decision.redraft if on_bind_menu else None
    if redraft is not None:
        moved = output.model_copy(
            update={
                "chosen_shape_index": seat,
                "bindings": list(redraft(seat)),
                "unplaced": still_unplaced(output.unplaced, read[0]),
            }
        )
    else:
        moved = reelect(
            output.model_copy(update={"bindings": list(drafts)}),
            PolicyChoice(survivor=seat, fired=(), dropped=frozenset(), facts=()),
            shapes,
            [read[0] if i == seat else () for i in range(len(shapes))],
            judged=judged,
        )
    if reading is not None:
        _write_menu_reading(state, reading)
    if on_menu is None:
        _write_menu(state, shapes)
        _read_bind_menu(state, state.capped_shapes, series=series)
    election = pool.election
    state.bind_decision = replace(
        decision,
        policy_pool=PolicyPool(
            measuring=pool.measuring if seat in pool.measuring else (*pool.measuring, seat),
            election=None if election is None else {**election, seat: election.get(source, 0.0)},
        ),
        policy_choice=replace(
            choice,
            survivor=seat,
            fired=tuple(dict.fromkeys((*choice.fired, *fired))),
            dropped=(choice.dropped | {source}) - {seat},
        ),
    )
    return moved.model_copy(
        update={
            "also_plausible": None
            if moved.also_plausible is None
            else [i for i in moved.also_plausible if i != seat]
        }
    )


def _standing(
    state: ResolveState,
    seat: _Seat,
    candidates: Sequence[ShapeDraft],
    bindings: Sequence[SlotBindingDraft],
    *,
    query_text: str | None,
) -> tuple[_HouseCandidate | None, _MenuReading | None]:
    """The first of `candidates`, shapes of the dataset the house rule names, that stands
    beside `seat`'s shape, read in its vocabulary (`_HouseCandidate`): one the prune
    keeps beside it (`_kept_beside`) that has what `bindings`, drafted on the election,
    take from the phrase on the slots it keys by (`election.holds_values_on_its_slots`),
    and that has data at the part's places under the bindings it would use
    (`_serves_moved_reading`), and the part's texts read in the
    candidates' vocabularies (`_menu_reading`). None for both when there are no
    candidates, and no candidate when none stands (`_house_dataset_step`).

    When the seat is known to lack data at the part's places and years, treat a negative
    result for a candidate as unknown (`_beside_the_seat`). So "ODA to Kenya in 2026",
    which neither the CRS nor DAC2a has published, moves to DAC2a as "aid to Kenya in 2026"
    elects it, and refuses on its year."""
    if not candidates:
        return None, None
    # The part reads its texts in the vocabularies of the shapes that may join its menu,
    # as the prune reads them for the menu it seats, and writes that reading only when one
    # takes a seat.
    reading = _menu_reading(state, candidates, query_text=query_text)
    at_places = _beside_the_seat(series_at_places(state), seat.shape)
    kept = {
        shape.shape_id
        for shape in _kept_beside(state, seat.shape, candidates, reading.query, at_places)
    }
    for shape in candidates:
        if shape.shape_id not in kept or not holds_values_on_its_slots(seat.shape, shape, bindings):
            continue
        candidate = _HouseCandidate.of(state, shape, reading.query)
        if _serves_moved_reading(at_places, seat.shape, candidate, bindings):
            return candidate, reading
    return None, reading


def _serves_moved_reading(
    at_places: SeriesReader,
    pick: ShapeDraft,
    candidate: _HouseCandidate,
    bindings: Sequence[SlotBindingDraft],
) -> bool:
    """Read coverage with the candidate's move bindings (`_moved_bindings`). If that
    coverage is unknown, reject the candidate only when its broader shape has data at the
    requested places. "ODA from France to Kenya" keeps the CRS where DAC2a has that pair
    only on an aid type other than the total ODA "ODA" binds."""
    bound = at_places(candidate.shape, bindings=_moved_bindings(pick, candidate, bindings))
    if bound is None:
        return at_places(candidate.shape) is not True
    return bound


def _moved_bindings(
    pick: ShapeDraft, candidate: _HouseCandidate, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """The values `candidate`'s shape answers with once the move takes it from `pick`:
    the drafts recorded for the move (`election.held_on_move`), and on each slot of the shape
    they leave open the codes its vocabulary reads in the part's words
    (`_HouseCandidate.read`), else the value the slot reads by default when open
    (`_open_default`), as the move's questions quote that reading
    (`_house_move_context`). A slot whose words tie between codes stays open. So "ODA"
    binds DAC2a's aid type 206, total ODA, and DAC2a's coverage at the places is read on
    that aid type alone."""
    added = candidate.shape
    held = held_on_move(pick, added, bindings)
    bound = {d.property_dcid for d in held if d.kind in ("value", "set")}
    matches, ties, _unheld = candidate.read
    tied = {row.code_system for tie in ties for row in tie.rows}
    index = get_index()
    read: list[SlotBindingDraft] = []
    for slot in added.slot_keys:
        prop = slot.property_dcid
        if prop is None or prop in bound or prop in tied:
            continue
        codes = list(dict.fromkeys(m.code_dcid for m in matches if m.code_system == prop))
        if not codes and (default := _open_default(index.declarations.get(prop))) is not None:
            codes = [default]
        if codes:
            read.append(
                SlotBindingDraft(
                    axis=slot.axis,
                    property_dcid=prop,
                    kind="value" if len(codes) == 1 else "set",
                    value_dcids=codes,
                )
            )
    return [*held, *read]


@dataclass(frozen=True, slots=True)
class _HouseCandidate:
    """The shape D of the dataset the house rule names for the part that stands beside the
    elected shape (`_house_dataset_step`), read once for every use the move makes of it:
    its admitted qualifiers and ties (`_shape_qualifiers`), which the questions' context
    (`_house_move_context`) and the move's re-drafting (`_take_seat`) read."""

    shape: ShapeDraft
    read: _ShapeRead

    @classmethod
    def of(cls, state: ResolveState, shape: ShapeDraft, query: _QueryQualifiers) -> _HouseCandidate:
        return cls(shape=shape, read=_shape_qualifiers(state, shape, query=query))


async def _derive_house_shapes(
    state: ResolveState, pick: ShapeDraft, rows: Sequence[StatVarRow]
) -> tuple[list[ShapeDraft], DegradedReads]:
    """The shapes and record of `_derived_house_shapes`, each shape stamped with the
    datasets the part may answer it from as candidacy stamps a menu shape
    (`_dataset_candidates`), with its taxonomy."""
    scope = state.scope
    shapes, lost = await _derived_house_shapes(state, pick, rows)
    # A derived shape of a dataset the part excludes leaves as the prune's exclusion
    # filter takes a recalled one.
    excludes = scope is not None and any(m.polarity == "exclude" for m in scope.mentions)
    applied = scope if scope is not None and (scope.named or excludes) else None
    derived = _dataset_candidates(shapes, applied)
    return [_shape_with_taxonomy(shape) for shape in derived], lost


def _beside_the_seat(at_places: SeriesReader, pick: ShapeDraft) -> SeriesReader:
    """Return `at_places`. If it confirms `pick` lacks data at the part's places and
    years, treat a negative result for a candidate there as unknown too."""
    if at_places(pick) is not False:
        return at_places

    def read(
        shape: ShapeDraft,
        assignment: PlaceAssignment | None = None,
        /,
        *,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> bool | None:
        return at_places(shape, assignment, bindings=bindings) or None

    return read


def _kept_beside(
    state: ResolveState,
    pick: ShapeDraft,
    beside: Sequence[ShapeDraft],
    query: _QueryQualifiers,
    at_places: SeriesReader,
) -> tuple[ShapeDraft, ...]:
    """The shapes of `beside`, the house rule's dataset's, in the menu's rank, that the
    prune's per-shape chain keeps beside `pick`. Keep shapes with data at the part's places
    where `at_places` can tell (`_beside_the_seat`). The chain is the prune's: the
    measure and role rules (`judge_measure_and_roles`), the codes the part pins in each
    shape's vocabulary (`judge_pinned_parts`, read from `query` where the prune read none),
    the open and undirected axes (`without_open_axis_gaps`, `on_undirected_axis`), then the
    family, party and unasked-axis rules, the rank and the collapse (`_narrowed`), reading
    `query`, the query read in their vocabularies (`_menu_reading`). The form rule and the
    score floor do not run: a derived shape states `pick`'s reading (`same_reading`), which
    fixes what the form rule reads, and includes `pick`'s score, and a menu shape passed
    both when the prune seated it (`_standing`)."""
    # The pinned codes are read in every vocabulary of [pick, *beside]: the part's
    # reading where the prune judged that vocabulary, `query`'s for the rest, so a code
    # the part names in D's vocabulary that D does not include refuses D as it refuses a menu
    # shape.
    judged = judge_pinned_parts(
        state,
        judge_measure_and_roles(state, [pick, *beside]),
        {**query.matches, **state.pinned_part_matches},
        state.named_measures,
        verdicts=state.measure_verdicts,
    )
    admitted = [i.shape for i in judged if i.admissible]
    try:
        narrowed = _narrowed(
            state, on_undirected_axis(state, without_open_axis_gaps(state, admitted)), query
        )
    except PartyReadingWithdrawn:
        return ()
    kept = {shape.shape_id for shape in narrowed.collapsed}
    return tuple(
        shape
        for shape in narrowed.ranked
        if shape is not pick and shape.shape_id in kept and at_places(shape) is not False
    )


@dataclass(frozen=True, slots=True)
class _MenuReading:
    """The part's texts read in the vocabularies of shapes that may join its menu that the
    part has not read them in (`_menu_reading`): the variable's spans and the query's
    matches and ties in each, and their assigned phrases. `query` has the part's
    matches and ties beside them, the query read in every vocabulary of the menu with
    those shapes."""

    spans_by_vocabulary: dict[frozenset[str], tuple[QualifierSpan, ...]]
    query: _QueryQualifiers


def _menu_reading(
    state: ResolveState, shapes: Sequence[ShapeDraft], *, query_text: str | None
) -> _MenuReading:
    """The part's texts read in each vocabulary of `shapes` it has not read them in, as the
    prune reads them for the menu it seats (`_part_sources`, `_match_query_qualifiers`).
    Each vocabulary reads the texts independently, so the vocabularies already read do not need any
    re-read. Nothing is written to the part (`_write_menu_reading`)."""
    unread = [
        vocabulary
        for vocabulary in dict.fromkeys(shape_vocabulary(shape) for shape in shapes)
        if vocabulary not in state.query_qualifier_matches
        or vocabulary not in state.variable_spans_by_vocabulary
    ]
    spans: dict[frozenset[str], tuple[QualifierSpan, ...]] = {}
    read = _QueryQualifiers(matches={}, ties={}, phrases=frozenset())
    if unread:
        sources = _part_sources(
            state,
            [shape for shape in shapes if shape_vocabulary(shape) in unread],
            query_text=query_text,
        )
        spans = {
            vocabulary: reading.spans
            for vocabulary, reading in sources.variable.by_vocabulary.items()
        }
        read = _match_query_qualifiers(sources, qualifiers=state.qualifiers, vocabularies=unread)
    return _MenuReading(
        spans_by_vocabulary=spans,
        query=_QueryQualifiers(
            matches={**state.query_qualifier_matches, **read.matches},
            ties={**state.query_qualifier_ties, **read.ties},
            phrases=read.phrases,
        ),
    )


def _write_menu_reading(state: ResolveState, reading: _MenuReading) -> None:
    """Write `reading` to the part beside what it read before: the variable's spans, the
    query's matches and ties in each vocabulary read, and their assigned phrases. Every map
    the part keeps by vocabulary then covers the shape that took a seat, so the refusals of
    an answer on it read its spans as they read a menu shape's (`_coverage_records`,
    `_query_records`)."""
    state.variable_spans_by_vocabulary = {
        **state.variable_spans_by_vocabulary,
        **reading.spans_by_vocabulary,
    }
    state.query_qualifier_matches = reading.query.matches
    state.query_qualifier_ties = reading.query.ties
    state.variable_matched_qualifier_phrases = (
        state.variable_matched_qualifier_phrases
        | _outside_unit_text(reading.query.phrases, state.unit_text)
    )


def _jev_of(state: ResolveState) -> JevBinder | None:
    """The Jev binder that answered the part's bind call, None when another binder did:
    Gemini, or Gemini as the fallback of a Jev call that failed."""
    binder = state.binder
    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    decision = state.bind_decision
    if not isinstance(jev, JevBinder) or decision is None or decision.binder != jev.name:
        return None
    return jev


def _house_move_slots(pick: ShapeDraft, added: ShapeDraft) -> tuple[tuple[str, str], ...]:
    """The slots `pick` keys by and `added`, a shape of another dataset, lacks, in
    `pick`'s slot order: each slot's property dcid and the noun a question names it by
    (`bind.slot_name`). The house move asks whether the query splits or narrows the
    measure by each (`_judge_move`), so "ODA to Kenya by sector" on the CRS asks it of the
    CRS purpose, which DAC2a cannot state."""
    held = _slot_properties(added)
    slots: dict[str, str] = {}
    for slot in pick.slot_keys:
        prop = slot.property_dcid
        if prop and slot.axis != "source" and prop not in held:
            slots.setdefault(prop, slot_name(slot))
    return tuple(slots.items())


def _open_default(declaration: CodeSystemDeclaration | None) -> str | None:
    """The code an open slot of `declaration`'s system reads with no word to trigger
    another: its default that fires on every open slot (`DeclaredDefault.when_open`), the
    last it tries. None for a system that declares none."""
    if declaration is None:
        return None
    return next((default.code for default in declaration.defaults if default.when_open), None)


def _house_move_context(candidate: _HouseCandidate) -> dict[str, str]:
    """What `candidate`'s shape, the house rule's dataset's, states of the part, as the
    questions on the slots the elected shape keys by and it lacks quote it
    (`_house_move_slots`, `jev_request.move_questions`): the shape as the bind quotes it
    (`jev_menu.describe`), and its reading of the part's words, the codes itself
    vocabulary reads in the query (`_HouseCandidate.read`) with the values its open slots
    read by default (`_open_default`). So "ODA" reads as aid type 206,
    total ODA, on DAC2a."""
    index = get_index()

    def label(dcid: str) -> str:
        row = index.code_by_dcid(dcid)
        return row.label if row is not None else dcid

    def named(prop: str | None, value_label: str) -> str:
        declaration = index.declarations.get(prop) if prop else None
        return f"{declaration.plain_name if declaration else prop} '{value_label}'"

    added = candidate.shape
    matches, _ties, _unheld = candidate.read
    defaults = [
        named(prop, label(default))
        for prop in _slot_properties(added)
        if (default := _open_default(index.declarations.get(prop))) is not None
    ]
    values = list(dict.fromkeys([*(named(m.code_system, m.label) for m in matches), *defaults]))
    return {
        "house_table": describe(added),
        "house_reading": ", ".join(values) if values else "no value",
    }


@dataclass(frozen=True, slots=True)
class _MoveJudgement:
    """The answers to the house move's questions (`_judge_move`): who answered (``jev`` or
    the decision model's name, None when no decision model is set, so nothing was asked),
    the yes probability by question id (``split|P``, ``narrow|P``), empty when the
    questions went unanswered, the call's wall time, the input tokens it billed and, for
    the decision model, its list cost, the failure's class, None on an answer, and whether
    a request went out (`sent`)."""

    judge: str | None
    nouls: dict[str, float]
    ms: int
    input_tokens: int | None = None
    usd: float | None = None
    error: str | None = None
    output_tokens: int = 0
    sent: bool = True

    def usage(self) -> dict[str, int] | None:
        """The call's token usage as the part's usage counts it (`ResolveState.var_usage`):
        Jev's tokens under ``jev_input_tokens`` and ``jev_output_tokens``, the decision
        model's under ``decision_input_tokens`` and ``decision_output_tokens``, apart from
        the Gemini counts, and a sent call that reported no tokens as one of
        `UNCOUNTED_CALLS`. None when no request went out: no decision model set, or a
        failure before sending (`sent`)."""
        if not self.sent:
            return None
        if self.input_tokens is None:
            return {UNCOUNTED_CALLS: 1}
        if self.judge == "jev":
            return {"jev_input_tokens": self.input_tokens, "jev_output_tokens": self.output_tokens}
        return {"decision_input_tokens": self.input_tokens, "decision_output_tokens": 0}

    def call(self) -> dict[str, object] | None:
        """The call's record on the ``house_dataset_seat`` line, None when no judge was
        asked."""
        if self.judge is None:
            return None
        record: dict[str, object] = {"judge": self.judge, "ms": self.ms}
        if self.error is not None:
            return {**record, "error": self.error}
        return {**record, "input_tokens": self.input_tokens, "usd": self.usd}


_UNASKED = _MoveJudgement(judge=None, nouls={}, ms=0, sent=False)
"""The questions with no judge to ask: a part Jev did not bind with no decision model set
(`SearchSettings.move_decision_model` empty). No request goes out and the move keeps S."""


_JEV_UNSENT = frozenset(
    {"breaker_open", "no_key", "invalid_request", "slot_wait", "too_large", "deadline"}
)
"""The Jev failure kinds raised before a request went out (`jev_client`, and
`JevBinder.judge` with too little time left), which bill and count nothing
(`_MoveJudgement.usage`)."""


MOVE_BELOW = 0.3
"""The house move stands when every answer to its questions is under this (`_move_verdict`)."""


MOVE_REFUSED = 0.7
"""An answer at or over this marks the elected table's reading as one the house table loses
(`_move_verdict`), a band the ``house_dataset_seat`` line logs."""


def _move_verdict(judged: _MoveJudgement | None) -> str:
    """The house rule's verdict on a move (`_judge_move`): ``move`` when no slot needs
    asking (`judged` None) and when every answer is under `MOVE_BELOW`, so the query
    neither splits nor narrows the measure by a slot the house rule's table lacks;
    ``refuse`` when an answer is at or over `MOVE_REFUSED`; else ``keep``, as when the
    questions went unanswered, their call failing or no decision model being set. Only
    ``move`` moves the part."""
    if judged is None:
        return "move"
    if not judged.nouls:
        return "keep"
    if all(p < MOVE_BELOW for p in judged.nouls.values()):
        return "move"
    return "refuse" if any(p >= MOVE_REFUSED for p in judged.nouls.values()) else "keep"


async def _judge_move(
    state: ResolveState,
    pick: ShapeDraft,
    candidate: _HouseCandidate,
    *,
    variable: str,
    query_text: str | None,
    jev: JevBinder | None,
) -> _MoveJudgement | None:
    """The answers to the ``split|P`` and ``narrow|P`` questions on each slot `pick` keys
    by and `candidate`'s shape lacks (`_house_move_slots`), the ``split|P`` ones only where
    the part asks a breakdown that shape cannot place (`_asks_unplaced_split`), asked
    alone over the bind's variable phrase `variable` and the query `query_text` with the
    house rule's table and its reading quoted in each question (`_house_move_context`,
    `jev_request.move_questions`): of Jev on a part Jev bound (`JevBinder.judge`), else of
    the decision model `SearchSettings.move_decision_model` (`gemini_decision.decide`),
    each within the time left before the part's deadline (`ResolveState.deadline`). A
    question asked over the query notes the text it read (`note_words_read`), so layer 2
    of the response cache stores nothing of the request where its key lacks that text.

    Three outcomes: None when no such slot exists, so nothing needs asking; the answers;
    or the questions unanswered (`_MoveJudgement.nouls` empty), which keeps S. They go
    unanswered when the call fails or too little time is left to send it, which logs a
    warning and marks the answer degraded (`note_degraded_read`), since another run with
    more time may move, and when no decision model is set on a part Jev did not bind,
    which sends nothing and marks nothing, since the setting is in the response cache key
    (`response_cache_keys`)."""
    slots = _house_move_slots(pick, candidate.shape)
    if not slots:
        return None
    model = settings().move_decision_model
    if jev is None and not model:
        return _UNASKED
    query = query_text
    asked: dict[str, str] = {"variable_phrase": variable}
    if query is not None:
        asked["query"] = query
        # The response cache keeps layer 2 only where its key has this text
        # (`degraded_reads.note_words_read`).
        note_words_read(query)
    questions = move_questions(
        slots,
        field="query" if query is not None else "variable_phrase",
        context=_house_move_context(candidate),
        splits=_asks_unplaced_split(state, pick, candidate.shape, query_text=query),
    )
    started = time.perf_counter()
    if jev is not None:
        try:
            nouls, call = await jev.judge(asked, questions, deadline=state.deadline)
        except JevFailure as exc:
            failure = _MoveJudgement(
                judge=jev.name,
                nouls={},
                ms=exc.call.ms,
                error=exc.kind,
                sent=exc.kind not in _JEV_UNSENT,
            )
        else:
            return _MoveJudgement(
                judge=jev.name,
                nouls=nouls,
                ms=call.ms,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens or 0,
            )
    else:
        try:
            answers = await decide(asked, questions, settings=settings(), deadline=state.deadline)
        except DecisionFailure as exc:
            failure = _MoveJudgement(
                judge=model, nouls={}, ms=elapsed_ms(started), error=exc.error, sent=exc.sent
            )
        else:
            return _MoveJudgement(
                judge=model,
                nouls=answers.nouls,
                ms=answers.ms,
                input_tokens=answers.input_tokens,
                usd=answers.cost_usd,
            )
    logger.warning(
        "part %r: the move questions on %s failed (%s)",
        state.variable,
        candidate.shape.shape_id,
        failure.error,
    )
    # The part keeps S without the answers the move asked for, so no cache stores it
    # (`note_degraded_read`).
    note_degraded_read("house move questions")
    return failure


async def _stray_requirements(
    state: ResolveState, stray: Sequence[SlotBindingDraft]
) -> tuple[Requirement, ...]:
    """One requirement per property `stray` binds values on: the values the bind drafted on
    properties the elected shape has no slot for (`split_stray_bindings`). A value the
    question does not name (`named_values`, read on the part's state) is a requirement of
    its that does not refuse (`Requirement.refuses`). An answer that leaves it
    unapplied stands and departs
    `measure_not_applied` under the value's name. The other values on one property are a
    set the request names (`ValueRule`), applied by membership: an
    answer that binds one of them, or every member of which has one, applies it, and the
    elected answer, which drops the draft, leaves it unmet unless every member has one.
    Its term is ``unbound`` with evidence ``"model"``, named by the values' labels joined
    by "and" (`draft_value_labels`).

    A set of two or more values adds one requirement per value (origin ``set_value``),
    named by its label: an answer that meets the set but whose selected members do not contain
    one value discloses that value, and neither refuses nor drops the answer for it
    (`requirements.judge`).

    The part's state has the qualifier matches the bind menu admits. It has the menu
    choices of the shape a settling installed (`phase_election._install_reply`), and on a
    first election none, since the bind elects before any shape settles."""
    values = list(
        dict.fromkeys(
            (draft.property_dcid, value)
            for draft in stray
            if draft.property_dcid is not None
            for value in draft.value_dcids
        )
    )
    labels = await draft_value_labels(state, [value for _prop, value in values])
    by_prop: dict[str, list[str]] = {}
    for prop, value in values:
        by_prop.setdefault(prop, []).append(value)
    requirements: list[Requirement] = []
    for prop, values_on in by_prop.items():
        named = named_values(state, prop, values_on, labels, settled=state)
        model = tuple(value for value in values_on if value not in named)
        requirements.extend(
            Requirement(
                term=ResolvedQualifier(
                    text=labels[value],
                    named=[GraphRef(ref=value, label=labels[value])],
                    slot=None,
                    disposition="unbound",
                    evidence="model",
                ),
                origin="stray",
                rule=ValueRule(values=frozenset({(prop, value)})),
                departure=unapplied_departure(
                    labels[value], asked=labels[value], property_dcid=prop
                ),
                refuses=False,
            )
            for value in model
        )
        drafted = [value for value in values_on if value not in model]
        if not drafted:
            continue
        named = [GraphRef(ref=value, label=labels[value]) for value in drafted]
        label = " and ".join(ref.label for ref in named)
        requirements.append(
            Requirement(
                term=ResolvedQualifier(
                    text=label,
                    named=named,
                    slot=None,
                    disposition="unbound",
                    evidence="model",
                ),
                origin="stray",
                rule=ValueRule(values=frozenset((prop, value) for value in drafted)),
                departure=unapplied_departure(
                    label, asked=label, property_dcid=qualifier_property(named)
                ),
            )
        )
        if len(named) > 1:
            # Each value of a set, which an answer meeting the set by membership may leave
            # out and then discloses (`requirements.judge`).
            requirements.extend(
                Requirement(
                    term=ResolvedQualifier(
                        text=ref.label,
                        named=[ref],
                        slot=None,
                        disposition="unbound",
                        evidence="model",
                    ),
                    origin="set_value",
                    rule=ValueRule(values=frozenset({(prop, ref.ref)})),
                    departure=unapplied_departure(
                        ref.label, asked=ref.label, property_dcid=qualifier_property([ref])
                    ),
                )
                for ref in named
            )
    return tuple(requirements)
