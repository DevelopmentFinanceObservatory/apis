"""Build and collapse the ``also_plausible`` candidate fan-out.

Each candidate includes its shape, bindings, materialised result and place context
(`_Candidate`). ``resolve_candidates`` returns ``None`` when no ambiguity survives.
Its sibling modules import helpers here, so it imports those modules locally
to avoid a cycle. Materialisation uses the shared retrieval interface.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.representative import shape_agreement_representative
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    elected_role_class_shape,
    shape_for_part,
    shape_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    PartNotServed,
    RoleKeys,
    entity_role_keys,
    named_scope,
    part_source,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    canonical_pin_bindings,
    sole_shared_value,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_NOTHING_TO_PROBE
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.vocab import (
    CandidateBasis,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.unit_text import BoundUnitRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.dispatch import (
    materialise,
)
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import unrealisable_bound_values
from dfo_apis.search.retrieval.materialise.standard import FacetBatch, facets_at_own_places
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import DegradedReads, recording_degraded_reads
from dfo_apis.search.runtime.errors import FamilyNotResolvableError, RoleSignatureError
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.vocabulary.errors import DatasetDisagreementError
from search.engine.region.decisions import PlaceSetNotAdmittedError, PlaceSetTooLargeError
from search.engine.region.materialise_step import Departed
from search.engine.region.named_source import with_named_source
from search.engine.region.phase_election import sampled_claims, without_sampled_claims
from search.engine.region.place_context import (
    PlaceContext,
    UnsettledPlace,
    settle_sets,
    settled_shape,
    unread_context,
    with_where,
)
from search.engine.region.reading import ElectedReads, ElectionFacts, ReadBinding, ReadingDecision
from search.engine.region.result import RegionResult
from search.engine.region.state import (
    ResolveState,
    taker_stat_vars,
)

logger = logging.getLogger(__name__)

_UNIT_CHECK_NOT_PROBED: tuple[SpecObservations, Warning | None] = (
    omitted_observations(
        OBSERVATIONS_NOTHING_TO_PROBE,
        "the observation preview was not fetched: this candidate carries no data to "
        "check the requested unit against.",
    ),
    None,
)
"""The preview a streamed bound-unit survivor states when it is a flagged-unavailable
carrier (`available_at_place is False`), which holds no data to read
(`candidate_collapse._assemble_definite`). It carries a real, omitted `SpecObservations`, the
form `_build_observations` returns."""


@dataclass(frozen=True)
class _Candidate:
    """One shape offered for the answer: its bindings, its materialised result, the place
    context it is grounded and read over (`PlaceContext.settled` on `mat`), what the
    mint states of the members its walk settled (`MembershipResolution.walked`), and why the
    status rule offers it beside the elected shape (`status_rule`), `None` for the elected
    shape itself and for a reading that rides on a refusal, and the records of the words its
    read leaves unread, its coverage records (`phase_election.judge_answer_coverage`), `None`
    for the elected shape, which reads the elected answer's (`requirements.judge`).

    `date_request` is the request its Spec states and its option coverage and related
    measures read: the part's, until candidate grounding settles a trailing span on the
    newest years its plan serves (`candidate_grounding._settled_trailing`), which also sets
    `stale_departure` when that newest year is stale (`trailing.stale_departure`).

    `reading` is the provider reading its read elected at the place it settled on
    (`reading.elect_at_read`), None where its identity counts no total with a bilateral
    source. A
    reading that names a composite was read within the composite's population, and the
    candidate's Spec is minted as that composite (`candidate_grounding._candidate_answer`).

    `text_recognized` and `grouped` are the properties an alternate binds as the query's
    text reads them (`_Alternate`) that still contain values, which its Spec marks as the
    elected Spec marks `ResolveState.text_recognized_properties` and
    `ResolveState.grouped_properties`. `measure_elected` and `defaulted` are the properties
    its settling's measure election forced and its declared and slot defaults bound
    (`_Alternate`), which its Spec marks as the elected Spec marks
    `ResolveState.measure_elected_properties` and `ResolveState.defaulted_properties`. The
    elected shape reads all four from the state and leaves them empty.

    `unit` is the part's constant-price request at the base year this candidate converts at,
    where that is another than the part's (`phase_shared.own_base_year`), else None. Each
    candidate settles its own, whatever the others take. `as_declared` marks a candidate whose
    series is declared in the unit the part asks for (`phase_shared.asks_for_declared_unit`): it
    answers as it is, and its Spec binds no unit."""

    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    mat: Materialised
    place: PlaceContext
    walked: WalkedMembers | None
    date_request: DateRequest | None
    basis: CandidateBasis | None = None
    uncovered: tuple[ResolvedQualifier, ...] | None = None
    stale_departure: Departed | None = None
    reading: ReadingDecision | None = field(kw_only=True)
    text_recognized: frozenset[str] = field(default=frozenset(), kw_only=True)
    grouped: frozenset[str] = field(default=frozenset(), kw_only=True)
    measure_elected: frozenset[str] = field(default=frozenset(), kw_only=True)
    defaulted: frozenset[str] = field(default=frozenset(), kw_only=True)
    unit: BoundUnitRequest | None = field(default=None, kw_only=True)
    as_declared: bool = field(default=False, kw_only=True)


def _prewarm_places(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: RoleKeys,
    members: Sequence[str],
    place: PlaceContext,
    presence: ConsultedPresence | None,
    named_place_dcids: Sequence[str],
    read_places: Sequence[str] = (),
) -> dict[str, tuple[str, ...]]:
    """The places a shape's facet prewarm reads each of `members` at: on a default scope,
    each member the presence read covers for `shape` under `bindings` and `role_keys`
    (`taker_stat_vars`), which the resolve reads at its scope, at that scope
    (`ConsultedPresence.warming_places`), else every member at
    `read_places`, the places the settling of the shape's place sets reads
    (`UnsettledPlace.read_places`), else at the shape's probe places, else at every named
    place. A warm decides nothing, so it notes no scope."""
    scoped = place.presence_for(presence)
    if scoped is not None:
        return scoped.warming_places(members, own=set(taker_stat_vars(shape, bindings, role_keys)))
    entities = tuple(read_places or place.probe_dcids or named_place_dcids)
    return dict.fromkeys(members, entities)


@dataclass(frozen=True)
class _Alternate:
    """An alternate ready to materialise: its shape narrowed to the role class its entities
    elect, its constraint bindings (`walk_alternate`), whether the mint's walk left its
    members unsettled (`MembershipAuthority.settled`), and what the mint states of the
    members it settled (`MembershipResolution.walked`).

    An alternate other than a registry twin or a breakdown of the elected shape takes the
    bindings the election's pipeline settles the reply on its shape
    (`phase_election.settle_shape`), so its identity is the one a question electing it
    mints. `text_recognized` and `grouped` are the properties that settling binds as the
    query's text reads them, with those that bound a sector concept's grouping;
    `measure_elected` those its measure election forced
    (`phase_election._SettledBindings.measure_forced`), and `defaulted` those its fired
    declared defaults and the shape's slot defaults bound, as a question electing the
    shape installs them (`phase_election._install_repaired`, `_install_settled`). A twin
    or a breakdown includes none."""

    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    unverified: bool = False
    walked: WalkedMembers | None = None
    text_recognized: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    measure_elected: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()


def alternate_representative(
    shape: ShapeDraft, *, elected_bindings: list[SlotBindingDraft], elected_has_data: bool
) -> str | None:
    """The `StatVar` a registry twin of the elected reading is offered as, whose constraint
    bindings are the twin's (`phase_place_materialise._walk_plan`), or `None` when it has
    none.

    The shape arrives narrowed to the members the alternate guard offers it through, those
    matching the elected reading first (`alternate_guard.offered_alternates`), so its first
    member reads as the elected quantity. With elected data, a standard twin needs a
    member matching the elected bound values or a bare member. A role-bearing shape uses
    its first member because its constraint axes describe flows, and so does any shape
    when the elected shape has no data."""
    if is_role_bearing(shape) or not elected_has_data:
        return next(iter(shape_population_arcs(shape)), None)
    elected_bound_values: dict[str, list[str]] = {
        b.property_dcid: list(b.value_dcids)
        for b in elected_bindings
        if b.property_dcid and b.kind in ("value", "set") and b.value_dcids
    }
    return shape_agreement_representative(shape, elected_bound_values)


def walk_alternate(
    shape: ShapeDraft,
    role_keys: RoleKeys,
    bindings: Sequence[SlotBindingDraft],
    *,
    graph: EngineGraphClient,
    deadline: float | None = None,
    role_class_walks: RoleClassWalks | None = None,
    scope: SourceScope | None = None,
    text_recognized: frozenset[str] = frozenset(),
    grouped: frozenset[str] = frozenset(),
    measure_elected: frozenset[str] = frozenset(),
    defaulted: frozenset[str] = frozenset(),
) -> _Alternate | None:
    """Narrow an alternate bound as `bindings` to the role class its entities elect, or
    return `None` when the mint refuses its identity, when no table the part may answer the
    alternate from has a row for those bindings (`measure_election.PartNotServed`), so an
    alternate is never served from a table outside the part's source scope or from a table
    of another family, or when no member of a role-bearing family it reads whole has the
    bindings together (`role_resolve.unrealisable_bound_values`). The alternate has no way
    to state the departure an unbinding would make. `text_recognized`, `grouped`,
    `measure_elected` and `defaulted` ride on the result (`_Alternate`).

    The alternate names the dataset its shape names (`with_named_source`), as the chosen
    shape does, so its identity is the one a question electing it mints. When the shape
    names none, the alternate names the dataset the part, under the source scope `scope`,
    is served from under those bindings and its role keys, where its unnamed identity would
    resolve to another at the mint (`part_source`), as the elected shape is named under the
    model's bindings. Its bindings on the invariants of the dataset its family elects take
    their canonical form as the chosen shape's do (`canonical_pin_bindings`), so its slots
    state what its canonical identity binds.

    ``role_keys`` are the keys the alternate's identity binds the query's places under
    and the axes it leaves open (`PlaceAssignment.role_keys`). They elect one role class
    among its members (``elected_role_class_shape``), settled by the mint's walk when
    ``role_class_walks`` is given, whether or not the alternate declares a flow role, as the
    elected shape's is. The walk reads each slot a recall sample alone claimed open, and the
    family it settles confirms the claim, which then binds, or refutes it, which leaves the
    slot open (`_judged_claims`). The election reads no place, so it runs before the places
    settle. An alternate whose members the walk does not settle is marked `unverified`, and
    its result includes ``membership_unverified``. A walk that meets role sets the election
    cannot order, or a member at fault, drops the alternate, as the mint refuses its
    identity. The walk can change the roles the shape declares, so the caller assigns the
    returned shape's places (`place_roles.bound_after_election`) and settles them after
    this call.
    """
    served = _served_alternate(shape, role_keys, bindings, scope=scope)
    if served is None:
        return None
    shape, served_bindings = served
    open_claims = without_sampled_claims(served_bindings)
    try:
        resolution = elected_role_class_shape(
            shape,
            shape_query(shape, open_claims, role_keys.bound, open_role_keys=role_keys.open),
            walks=role_class_walks,
            arcs_graph=graph,
            deadline=deadline,
        )
    except (RoleSignatureError, FamilyNotResolvableError):
        return None
    elected = resolution.value
    if (
        resolution.no_member
        and is_role_bearing(elected)
        and unrealisable_bound_values(
            elected,
            shape_query(elected, open_claims, role_keys.bound, open_role_keys=role_keys.open),
            open_claims,
        )
        is not None
    ):
        logger.info("alternate %r dropped: no member holds its bindings together", elected.shape_id)
        return None
    judged, walked = _judged_claims(elected, served_bindings, resolution.walked, role_keys)
    return _Alternate(
        elected,
        canonical_pin_bindings(elected, judged, role_keys),
        not resolution.authority.settled,
        walked,
        text_recognized=text_recognized,
        grouped=grouped,
        measure_elected=measure_elected,
        defaulted=defaulted,
    )


def _judged_claims(
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    walked: WalkedMembers | None,
    role_keys: RoleKeys,
) -> tuple[list[SlotBindingDraft], WalkedMembers | None]:
    """`bindings` with each claim a recall sample alone backs (`phase_election.sampled_claims`)
    judged on the family the walk settled (`shape`'s members), as the elected shape's are
    (`phase_place_materialise._judge_sampled_claims`). A claim every member asserts is
    confirmed. It binds with `sampled` false (`SlotBindingDraft.sampled`) and keys the walk
    to the query binding it (`WalkedMembers.binding`). Any other leaves its slot open. With
    no family settled (`walked` is None) every claim stands on its sample."""
    claims = sampled_claims(bindings)
    if not claims or walked is None:
        return bindings, walked
    constraints = [read_constraints(arcs) for arcs in (shape.sv_arc_facts or {}).values()]
    confirmed = {
        prop for prop, value in claims.items() if sole_shared_value(constraints, prop) == value
    }
    judged = without_values(
        [
            b.model_copy(update={"sampled": False}) if b.property_dcid in confirmed else b
            for b in bindings
        ],
        claims.keys() - confirmed,
    )
    if confirmed:
        query = shape_query(shape, judged, role_keys.bound, open_role_keys=role_keys.open)
        for prop in confirmed:
            walked = walked.binding(prop, query.slots[prop])
    return judged, walked


def _served_alternate(
    shape: ShapeDraft,
    role_keys: RoleKeys,
    bindings: Sequence[SlotBindingDraft],
    *,
    scope: SourceScope | None,
) -> tuple[ShapeDraft, list[SlotBindingDraft]] | None:
    """`shape` naming the dataset the part is served from under `bindings`
    (`part_source`), with those bindings naming it, or `None` when no table serves them
    (`measure_election.PartNotServed`)."""
    bindings = list(bindings)
    try:
        source = part_source(shape, bindings, lambda: role_keys, scope=scope)
    except PartNotServed:
        return None
    if source is not None and shape.named_dataset is None:
        shape = shape_for_part(shape, named_scope(source))
    return shape, with_named_source(bindings, shape)


class _AlternatesRead(NamedTuple):
    """What `_materialise_alt_shapes` read: the candidates with data and an
    `UnsupportedDraft` that blocks candidate collapse."""

    candidates: list[_Candidate]
    blocking: UnsupportedDraft | None
    # Each alternate's record of the scopes its reading consulted and the reads it lost,
    # in `alternates` order. The caller includes those of the readings its rule compared
    # (`degraded_reads.carry`).
    consulted: tuple[DegradedReads, ...]


def _materialise_alt_shapes(
    alternates: Sequence[_Alternate],
    *,
    identity_version: IdentityVersion,
    places: Sequence[PlaceContext | UnsettledPlace],
    presence: ConsultedPresence | None = None,
    named_place_dcids: Sequence[str],
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    date_request: DateRequest | None,
    deadline: float | None = None,
    coverage: CoverageSnapshot,
    selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    over_bound: list[_Alternate] | None = None,
) -> _AlternatesRead:
    """Materialise alternates (`walk_alternate`), each in its place context.

    Each read elects its provider reading first, at the place it tries, under the part's
    provider entries `selection`, `operations` and the member provenances its source
    mentions exclude (`excluded`), and reads the composite the reading names within its
    population, as the elected shape's read does (`reading.ElectedReads`). The alternates'
    elections share one set of scope facts (`reading.ElectionFacts`). The candidate includes
    the election of the place it settled on (`_Candidate.reading`), and a reading whose composite refuses its table read
    reads nothing, so the alternate is dropped as one without data.

    ``places`` has each alternate's places, in ``alternates`` order, for the shape the
    alternate contains. An alternate whose place sets are unsettled settles them on its
    read (`place_context.settle_sets`): its where slot, role entities and probe places come
    from the context it settles to, and each result includes that context settled on it. An
    alternate whose places exceed the bound on the places a Spec binds
    (`PlaceSetTooLargeError`) is dropped and appended to ``over_bound`` when one is given,
    so the caller can tell it from an alternate read and found empty. A context with no probe
    places has its cache warm read every named place (``named_place_dcids``), so no one
    place decides it. ``presence`` is the request's presence read, which a default-scoped
    shape's materialisation derives its scope from (`PlaceContext.presence_for`). Shapes
    without data are dropped, and so is one whose member the mint refuses because only a
    dataset the code index does not record for it publishes its observations
    (`DatasetDisagreementError`). An ``UnsupportedDraft`` blocks candidate collapse because
    the alternate is unevaluated. An alternate whose bindings no member contains together
    (`BoundValuesUnrealisable`) is dropped. Its bindings are those a question electing it
    binds (`phase_election.settle_shape`), and it has no way to state the departure an
    unbinding would make.

    Batched observation-facet requests warm the cache before the loop, avoiding up to
    ``max_candidates - 1`` sequential reads. A role-bearing shape resolves from coverage
    and is not warmed. Shapes probed over the same places share one
    batch, and every default-scoped shape joins one batch that reads each member at its
    scope (`_prewarm_places`, `facets_at_own_places`), in first-shape order. A shape whose
    read decides a place set is warmed at every place either reading binds
    (`UnsettledPlace.read_places`). Each batch reads the members its materialisation reads,
    those of the family the alternate's query elects (its bindings and role keys,
    `shape_query`), so its resolve hits the cache keyed by `StatVar`, entity, and date need.
    Each batch is capped at ``region_max_members``: index
    populations may span the full CRS vocabulary, while a recall-sourced shape contains
    only the members recall found. Materialisation is uncapped.
    """
    # Prewarm key: one for every default-scoped shape, else the probe places themselves.
    # Each batch maps its members to the places they are read at, the first shape's first.
    # What each alternate's reading consulted and lost, in its record.
    consulted = tuple(DegradedReads() for _ in alternates)
    readable: list[tuple[_Alternate, PlaceContext | UnsettledPlace, DegradedReads]] = []
    prewarms: dict[tuple[str, ...] | None, dict[str, tuple[str, ...]]] = {}
    for alternate, unsettled, record in zip(alternates, places, consulted, strict=True):
        shape = alternate.shape
        try:
            with recording_degraded_reads(into=record):
                place = unread_context(unsettled)
        except PlaceSetTooLargeError as exc:
            _drop_over_bound(alternate, exc, over_bound)
            continue
        except PlaceSetNotAdmittedError:
            logger.info(
                "shape %r admits no reading of a place set; dropped from the offer",
                alternate.shape.shape_id,
            )
            continue
        readable.append((alternate, unsettled, record))
        if is_role_bearing(shape):
            # It resolves from coverage (`graph_confirm_resolve`), so it reads no warmed facet.
            continue
        role_keys = entity_role_keys(place.roles.resolved_entities, open_axes=place.roles.open_axes)
        shape_members, _index_sourced = shape_member_facts(
            shape,
            shape_query(shape, alternate.bindings, role_keys.bound, open_role_keys=role_keys.open),
        )
        places_of = _prewarm_places(
            shape,
            alternate.bindings,
            role_keys,
            list(shape_members),
            place,
            presence,
            named_place_dcids,
            unsettled.read_places if isinstance(unsettled, UnsettledPlace) else (),
        )
        if not any(places_of.values()):
            continue
        key = None if place.default_scope is not None else next(iter(places_of.values()))
        batch = prewarms.setdefault(key, {})
        for sv, sv_places in places_of.items():
            batch.setdefault(sv, sv_places)
    for batch in prewarms.values():
        members = list(batch)[: settings().region_max_members]
        facets_at_own_places(
            graph, {sv: batch[sv] for sv in members}, needs_dates=(date_request is not None)
        )

    results: list[_Candidate] = []
    facts = ElectionFacts(
        identity_version=identity_version,
        coverage=coverage,
        operations=operations,
        excluded=excluded,
    )
    for alternate, unsettled, record in readable:
        with recording_degraded_reads(into=record):
            bindings = list(alternate.bindings)

            def read(
                read_at: PlaceContext,
                facet_batch: FacetBatch | None,
                read_binding: ReadBinding,
                alternate: _Alternate = alternate,
                bindings: list[SlotBindingDraft] = bindings,
            ) -> Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft:
                return materialise(
                    alternate.shape,
                    with_where(bindings, read_at),
                    read_binding.entities(alternate.shape, read_at),
                    identity_version=identity_version,
                    graph=graph,
                    sdmx=sdmx,
                    date_request=date_request,
                    deadline=deadline,
                    place_dcids=read_at.probe_places,
                    default_presence=read_at.presence_for(presence),
                    discover_scope=True,
                    open_axes=read_at.roles.open_axes,
                    coverage=coverage,
                    facet_batch=facet_batch,
                    within=read_binding.within,
                )

            reads = ElectedReads(
                alternate.shape,
                bindings,
                date_request=date_request,
                selection=selection,
                facts=facts,
                read=read,
            )
            try:
                place, result = settle_sets(unsettled, reads)
            except PlaceSetTooLargeError as exc:
                _drop_over_bound(alternate, exc, over_bound)
                continue
            except PlaceSetNotAdmittedError:
                logger.info(
                    "shape %r admits no reading of a place set; dropped from the offer",
                    alternate.shape.shape_id,
                )
                continue
            except DatasetDisagreementError:
                # The mint refuses this alternate's identity, so it is dropped as one whose walk
                # the mint refuses is. The elected answer stands.
                logger.warning(
                    "alternate %r dropped: a member's dataset disagrees with the code index",
                    alternate.shape.shape_id,
                    exc_info=True,
                )
                continue
            if isinstance(result, BoundValuesUnrealisable):
                # The bindings come from the request, as a question electing the alternate
                # binds them, and no member contains them together. An election would unbind
                # some and state the departure, but an alternate states none, so it is
                # dropped.
                logger.info(
                    "alternate %r dropped: no member holds its bindings together",
                    alternate.shape.shape_id,
                )
                continue
            if isinstance(result, UnsupportedDraft):
                return _AlternatesRead(results, result, consulted)
            if isinstance(result, Materialised) and result.has_data:
                if alternate.unverified:
                    result = dataclasses.replace(result, membership_unverified=True)
                held = {b.property_dcid for b in bindings if b.value_dcids}
                results.append(
                    _Candidate(
                        settled_shape(alternate.shape, result),
                        with_where(bindings, place),
                        result,
                        place.settled(result),
                        alternate.walked,
                        date_request,
                        reading=reads.settled(place),
                        text_recognized=alternate.text_recognized & held,
                        grouped=alternate.grouped & held,
                        measure_elected=alternate.measure_elected,
                        defaulted=alternate.defaulted,
                    )
                )
    return _AlternatesRead(results, None, consulted)


def _drop_over_bound(
    alternate: _Alternate, exc: PlaceSetTooLargeError, over_bound: list[_Alternate] | None
) -> None:
    """Log an alternate dropped for the bound on the places a Spec binds, and record it in
    `over_bound` when the caller keeps one."""
    logger.info(
        "shape %r binds %d places, over the bound of %d; dropped from the offer",
        alternate.shape.shape_id,
        exc.count,
        exc.bound,
    )
    if over_bound is not None:
        over_bound.append(alternate)


async def resolve_candidates(
    state: ResolveState, *, rate_cache: RateTableCache | None = None
) -> RegionResult | None:
    """Return a definite or candidates result when ambiguity yields data.

    Return ``None`` when a capped alternate blocks the path, when no alternate was
    evaluated, or when none survives beside an elected shape with data only outside the
    years read.
    ``rate_cache`` is passed to bound-unit probes and single-survivor
    observations. Its default is a no-op.
    """
    from search.engine.region.candidate_admission import admit_alternates
    from search.engine.region.candidate_collapse import assemble_candidates

    admission = await admit_alternates(state)
    if admission.blocked or not admission.evaluated:
        return None
    return await assemble_candidates(state, admission, rate_cache=rate_cache)
