"""Build and collapse the `also_plausible` candidate fan-out.

Sibling modules import helpers from here, so it imports them locally to avoid a cycle.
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
from dfo_apis.search.models.request import (
    Operation,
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


@dataclass(frozen=True)
class _Candidate:
    """One shape offered for the answer.

    `basis` is why the status rule offers it, None for the elected shape and a refusal's rider.
    `date_request` is the part's until grounding settles a trailing span. A `reading` naming a
    composite was read within its population, and the Spec is minted as that composite. The elected
    shape reads the binding-property sets from the state and leaves them empty. `unit` is set only
    where this candidate converts at another base year than the part's. `as_declared` answers as it
    is and binds no unit.
    """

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
    """The places each member is read at by a shape's facet prewarm. A warm decides nothing, so it
    notes no scope.
    """
    scoped = place.presence_for(presence)
    if scoped is not None:
        return scoped.warming_places(members, own=set(taker_stat_vars(shape, bindings, role_keys)))
    entities = tuple(read_places or place.probe_dcids or named_place_dcids)
    return dict.fromkeys(members, entities)


@dataclass(frozen=True)
class _Alternate:
    """An alternate ready to materialise.

    Except for a twin or a breakdown, it takes the bindings `settle_shape` gives, so its identity is
    the one a question electing it mints.
    """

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
    """The `StatVar` a registry twin is offered as, or None.

    With elected data a standard twin needs a member matching the elected bound values, or a bare
    one. Role-bearing shapes, and any shape when the election has no data, take the first member.
    """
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
    """Narrow an alternate to the role class its entities elect.

    None when the mint refuses its identity, no table the part may answer from has rows for the
    bindings (so it is never served outside the source scope), or no member has the bound values
    together, since an alternate cannot state an unbinding.

    The election reads no place, so it runs before places settle. It can change the shape's declared
    roles, so the caller assigns the returned shape's places and settles them afterwards.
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
    """`bindings` with each claim backed by a recall sample alone judged on the walked family. One
    every member asserts binds, any other leaves its slot open.
    """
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
    """`shape` and `bindings` naming the dataset the part is served from, or None when no table
    serves them.
    """
    bindings = list(bindings)
    try:
        source = part_source(shape, bindings, lambda: role_keys, scope=scope)
    except PartNotServed:
        return None
    if source is not None and shape.named_dataset is None:
        shape = shape_for_part(shape, named_scope(source))
    return shape, with_named_source(bindings, shape)


class _AlternatesRead(NamedTuple):
    candidates: list[_Candidate]
    blocking: UnsupportedDraft | None
    # Per alternate, in order. The caller carries those of the readings its rule compared.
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
    """Materialise alternates, each in its place context.

    Each read elects its provider reading first, as the elected shape's read does. An alternate is
    dropped when it has no data, its places exceed the bound (added to `over_bound`), the mint
    refuses it or no member has its bindings together. An `UnsupportedDraft` blocks candidate
    collapse, as the alternate is unevaluated.

    Batched facet reads warm the cache first, reading the same members materialisation reads so the
    resolve hits it. Each batch is capped at `region_max_members`, materialisation is not.
    """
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
                # The mint refuses this alternate's identity, so drop it. The elected answer stands.
                logger.warning(
                    "alternate %r dropped: a member's dataset disagrees with the code index",
                    alternate.shape.shape_id,
                    exc_info=True,
                )
                continue
            if isinstance(result, BoundValuesUnrealisable):
                # No member has the request's bindings together. An alternate cannot state an
                # unbinding, so drop it.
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

    None when a capped alternate blocks the path, no alternate was evaluated, or none survives
    beside an elected shape with data only outside the years read.
    """
    from search.engine.region.candidate_admission import admit_alternates
    from search.engine.region.candidate_collapse import assemble_candidates

    admission = await admit_alternates(state)
    if admission.blocked or not admission.evaluated:
        return None
    return await assemble_candidates(state, admission, rate_cache=rate_cache)
