"""Elect, before the table read, the provider reading of a part that binds a published total with a
bilateral source.

The total read at its bilateral destinations reads other rows than the table total, so the read
needs the choice up front, and the answer's scope applies that same choice. Totals bound on axes the
part leaves out are bound inside the read only, so the minted identity stays as requested. The
election uses the read window, which covers every range a trailing request can settle on.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from dfo_spec_kit.identity import IDENTITY_VERSION

from dfo_apis.search.families.identity_edit import TableRead, composite_table_identity, open_within
from dfo_apis.search.families.shape import entities_by_role, identity_shape_for
from dfo_apis.search.families.values.measure_election import bound_source
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import ROLE_SCOPE_DEFAULTED
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id, requested_window_member
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetValueRequest,
    IdentityWindow,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.reading.words.dates import read_window
from dfo_apis.search.retrieval.download import composite_facts
from dfo_apis.search.retrieval.materialise.results import NoDataDraft
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.axes.provider import counted_source
from dfo_apis.search.scope.axes.provider_options import Withheld
from dfo_apis.search.scope.edits import follows_latest_year
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.code_index.model.composites import CompositeNotServable, composite_ref
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import BILATERAL_SOURCES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    MemberQuery,
    SourceNotInFamily,
    canonical_identity,
    index_family,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.vocabulary.roles import role_key_axis
from search.engine.region.grounding import requested_window_from_date_request
from search.engine.region.scope_decision import (
    READ_WINDOW_NOT_COVERED,
    ProviderChoice,
    ScopeDecision,
    answer_scope_facts,
    build_part_scope,
    choose_provider,
    guarded_scope_decision,
    note_undecided,
    undecided_choice,
)
from search.engine.region.state import MintedComposite

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.models.terms.identity import IdentityUnitRequest
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_apis.search.retrieval.materialise.standard import FacetBatch
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis
    from search.engine.region.place_context import PlaceContext
    from search.engine.spec_build import AnswerIdentity

logger = logging.getLogger(__name__)

_ELECTION = "reading election"
_OPTION_NOT_COVERED = Withheld(why="option_not_covered")
_BILATERAL_CODE_SYSTEMS = frozenset(row.code_system for row in BILATERAL_SOURCES)

_REFUSALS: ContextVar[set[tuple[str | None, str | None, str | None]] | None] = ContextVar(
    "search_refused_composites", default=None
)
"""Composite refusals already reported in the bound resolution, as (ref, code, pointer). Threads
share the set, so `_refusals_lock` guards it.
"""

_refusals_lock = threading.Lock()


@contextmanager
def noting_refusals_once() -> Generator[None]:
    """Log and note each composite's refused table read once per region's resolution, however many
    reads elect it.
    """
    token = _REFUSALS.set(set())
    try:
        yield
    finally:
        _REFUSALS.reset(token)


def _first_refusal(composite: str | None, refusal: EngineInputError) -> bool:
    refused = _REFUSALS.get()
    if refused is None:
        return True
    with _refusals_lock:
        key = (composite, refusal.code, refusal.pointer)
        if key in refused:
            return False
        refused.add(key)
        return True


@dataclasses.dataclass(frozen=True)
class ReadingDecision:
    """The provider reading of a part, elected before its read."""

    choice: ProviderChoice
    table: TableRead | None
    # Population totals a component binds on flow axes the part neither names nor opens, by role
    # key. Only the read binds them.
    totals: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The composite refuses its table read, so the part answers no_data: the whole table's rows
    # would answer under the composite's label.
    refused: bool = False
    # The election raised and chose nothing, so the part reads the table.
    undecided: bool = False
    # The years the election read. None where it refused or raised.
    window: IdentityWindow | None = None
    # Every mint of the composite for this part shares these facts, so each component is read once.
    composite: BaseIdentity | None = None
    composite_facts: ScopeFacts | None = None


def composite_as_read(
    reading: ReadingDecision | None,
    *,
    identity_version: IdentityVersion,
    unit_request: IdentityUnitRequest | None,
    date_request: DateRequest | None,
    coverage: CoverageSnapshot,
) -> CompositeMint | None:
    """The composite a part answers as over `date_request`'s years, before its Spec is minted, for a
    conversion to check rows and years over.

    None without a unit request or a composite, or where the composite cannot serve the years asked,
    which the scope decision then refuses.
    """
    # Deferred: resubmit imports the answer phase, which imports this module.
    from search.engine.region.definition_read import composite_mint

    if unit_request is None or reading is None or reading.composite is None:
        return None
    document = reading.composite.model_dump(mode="json", exclude_none=True)
    unit = IdentityFacetValueRequest(request=unit_request)
    document["facets"] = {
        **(document.get("facets") or {}),
        "unit": unit.model_dump(mode="json", exclude_none=True),
    }
    if date_request is None or not date_request.latest:
        document["requested_window"] = requested_window_member(
            requested_window_from_date_request(date_request)
        )
    elif reading.composite.requested_window.kind == "latest" and not follows_latest_year(
        reading.composite, identity_version=identity_version
    ):
        return None
    composite = BaseIdentity.model_validate(document)
    try:
        mint = composite_mint(
            composite,
            identity_version=identity_version,
            coverage=coverage,
            facts=reading.composite_facts,
        )
    except CompositeNotServable:
        return None
    return (
        None
        if follows_latest_year(composite, identity_version=identity_version)
        and not mint.data_years()
        else mint
    )


class ElectionFacts:
    """Scope facts shared by all the elections of a part's reads, so family scans and coverage reads
    are memoised. Elections run one at a time.
    """

    def __init__(
        self,
        *,
        identity_version: IdentityVersion,
        coverage: CoverageSnapshot,
        operations: Sequence[Operation],
        excluded: frozenset[str],
    ) -> None:
        self.identity_version = identity_version
        self.coverage = coverage
        self._operations = tuple(operations)
        self._excluded = excluded
        self._held: dict[str | None, ScopeFacts] = {}

    def facts(self, index: CodeIndex, dataset: str | None) -> ScopeFacts:
        held = self._held.get(dataset)
        if held is None or held.index is not index:
            datasets = () if dataset is None else (dataset,)
            held = ScopeFacts(
                identity_version=self.identity_version,
                index=index,
                coverage=self.coverage,
                part=PartFacts(
                    operations=self._operations, datasets=datasets, excluded=self._excluded
                ),
            )
            self._held[dataset] = held
        return held


def elect_reading(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    place: PlaceContext,
    *,
    date_request: DateRequest | None,
    selection: ScopeState,
    facts: ElectionFacts,
) -> ReadingDecision | None:
    """The provider reading of the part at one settled `place`, over the years the read reads. None
    where the document counts no published total with a bilateral source.

    An election that raises anywhere is logged and returned as undecided, and the part reads the
    table as total ODA. A composite that refuses its table read is returned as refused, logged at
    ERROR and noted as a degraded read so no cache stores the answer.

    Raises `EngineInputError` (`request_invalid`) for a reversed window.
    """
    if not _declares_bilateral_code_system(shape):
        return None
    identity: BaseIdentity | None = None
    try:
        index = get_index()
        identity = _pre_read_identity(
            shape, bindings, place, date_request=date_request, index=index
        )
        if counted_source(identity, index) is None:
            return None
        scope_facts = facts.facts(index, _elected_dataset(identity, index))
        choice = choose_provider(identity, _snapshot(selection), scope_facts)
        decision = build_part_scope(identity, choice, spec_id=_ELECTION, facts=scope_facts)
        window = identity.requested_window
        if not decision.composite:
            return ReadingDecision(choice=choice, table=None, window=window)
        assert decision.scope is not None
        composite = decision.scope.compiled.identity
        try:
            table = composite_table_identity(
                composite, pointer="/input/identity", coverage=facts.coverage
            )
        except EngineInputError as exc:
            composite_id = identity_spec_id(composite)
            if _first_refusal(_composite_of(decision), exc):
                logger.error(
                    "reading election of %s: the composite refuses its table read (%s): %s",
                    composite_id,
                    exc.code,
                    exc,
                )
                note_degraded_read(_ELECTION)
            return ReadingDecision(
                choice=undecided_choice(
                    identity, selection=selection, facts=scope_facts, subject=_ELECTION
                ),
                table=None,
                refused=True,
            )
        return ReadingDecision(
            choice=choice,
            table=table,
            totals=_totals(identity, table),
            window=window,
            composite=composite,
            composite_facts=composite_facts(
                facts.coverage,
                identity_version=facts.identity_version,
                catalogue=current_conversion_catalogue(),
            ),
        )
    except Exception as exc:
        if identity is None and isinstance(exc, EngineInputError) and exc.code == "request_invalid":
            # A reversed window, refused while building the document.
            raise
        note_undecided(_ELECTION, exc)
        unchosen = ProviderChoice(
            states_scope=False, bilateral=None, withheld=None, selection=selection, provider=None
        )
        return ReadingDecision(choice=unchosen, table=None, undecided=True)


def _totals(identity: BaseIdentity, table: TableRead) -> dict[str, tuple[str, ...]]:
    asked = {role_key_axis(key) for key in identity.entities} | set(identity.open_roles or ())
    opened, _within = open_within(table.identity, table.populations)
    return {
        key: tuple(dcids)
        for key, dcids in opened.entities.items()
        if (axis := role_key_axis(key)) is not None and axis not in asked
    }


def elect_at_read(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    place: PlaceContext,
    *,
    date_request: DateRequest | None,
    selection: ScopeState,
    facts: ElectionFacts,
) -> ReadingDecision | None:
    """`elect_reading`, but a reversed window elects none, so the answer's mint refuses it with
    `request_invalid`.
    """
    try:
        return elect_reading(
            shape, bindings, place, date_request=date_request, selection=selection, facts=facts
        )
    except EngineInputError as exc:
        if exc.code != "request_invalid":
            raise
        return None


type Within = dict[RoleAxis, frozenset[str]] | None
"""The members each open axis of a read is discovered within (`ReadBinding.within`), None where it
discovers no axis within members."""


@dataclasses.dataclass(frozen=True)
class ReadBinding:
    """What a read of a part binds beyond its context. A composite read binds both, as a resubmit
    does. A table read binds neither, and the totals never enter the part's identity.
    """

    within: Within = None
    totals: Mapping[RoleAxis, tuple[str, ...]] = dataclasses.field(default_factory=dict)

    def places(self, axis: RoleAxis, dcids: Sequence[str]) -> list[str]:
        return [*dcids, *(dcid for dcid in self.totals.get(axis, ()) if dcid not in dcids)]

    def entities(self, shape: ShapeDraft, place: PlaceContext) -> dict[str, list[str]]:
        entities = place.roles.resolved_entities
        if not self.totals:
            return entities
        bound = {name: list(dcids) for name, dcids in entities.items()}
        for name, dcids in entities_by_role(shape=shape, by_axis=self.totals).items():
            held = bound.setdefault(name, [])
            held.extend(dcid for dcid in dcids if dcid not in held)
        return bound


def read_binding(reading: ReadingDecision | None) -> ReadBinding:
    if reading is None or reading.table is None:
        return ReadBinding()
    _opened, within = open_within(reading.table.identity, reading.table.populations)
    totals: dict[RoleAxis, tuple[str, ...]] = {}
    for key, dcids in reading.totals.items():
        axis = role_key_axis(key)
        assert axis is not None, f"{key!r} names no flow axis"
        totals[axis] = (*totals.get(axis, ()), *dcids)
    return ReadBinding(within=within, totals=totals)


def read_totals(reading: ReadingDecision | None) -> frozenset[tuple[str, str]]:
    if reading is None or reading.table is None:
        return frozenset()
    return frozenset((dcid, key) for key, dcids in reading.totals.items() for dcid in dcids)


def named_entity_data(
    entity_data: Sequence[tuple[EntityRoleKey, GraphRef, GraphRef | None]],
    reading: ReadingDecision | None,
) -> list[tuple[EntityRoleKey, GraphRef, GraphRef | None]]:
    """`entity_data` without the totals the read binds, so the identity names only what the request
    named.
    """
    totals = read_totals(reading)
    return [entity for entity in entity_data if (entity[1].ref, entity[0]) not in totals]


def roles_read(
    roles: Sequence[tuple[str, EntityRoleKey]], reading: ReadingDecision | None
) -> list[tuple[str, EntityRoleKey]]:
    """`roles` with each read total it omits, for the reading's Spec.

    A destination total goes before the first origin, as a resubmit of the composite lists
    destinations first. An origin total goes last.
    """
    listed = list(roles)
    for dcid, key in sorted(read_totals(reading)):
        axis = role_key_axis(key)
        assert axis is not None, f"total {dcid!r} binds {key!r}, no flow axis"
        if (dcid, axis) in listed:
            continue
        at = len(listed)
        if axis == "destination":
            at = next((i for i, (_dcid, role) in enumerate(listed) if role == "origin"), at)
        listed.insert(at, (dcid, axis))
    return listed


type WithinRead[T] = Callable[[PlaceContext, FacetBatch | None, ReadBinding], T]


class ElectedReads[T]:
    """Read `shape` at each place a place-set settlement tries, electing the provider reading first.

    Each election is keyed by the place's identity, so that identity is not reused while the
    settlement runs. `bindings` is read at each call, so a caller's edits between rounds apply.
    """

    def __init__(
        self,
        shape: ShapeDraft,
        bindings: Sequence[SlotBindingDraft],
        *,
        date_request: DateRequest | None,
        selection: ScopeState,
        facts: ElectionFacts,
        read: WithinRead[T],
    ) -> None:
        self._shape = shape
        self._bindings = bindings
        self._date_request = date_request
        self._selection = selection
        self._facts = facts
        self._read = read
        self._tried: dict[int, tuple[PlaceContext, ReadingDecision | None]] = {}

    def __call__(self, place: PlaceContext, facet_batch: FacetBatch | None) -> T | NoDataDraft:
        reading = elect_at_read(
            self._shape,
            self._bindings,
            place,
            date_request=self._date_request,
            selection=self._selection,
            facts=self._facts,
        )
        self._tried[id(place)] = (place, reading)
        if reading is not None and reading.refused:
            return NoDataDraft(reason="facet_not_available")
        return self._read(place, facet_batch, read_binding(reading))

    def settled(self, place: PlaceContext) -> ReadingDecision | None:
        return self._tried[id(place)][1]


@dataclasses.dataclass(frozen=True)
class ReadScope:
    """What `build_spec` mints a reading's Spec from, as `decide_read_scope` decides it.

    A None `decision` means the reading was read within a composite's population with no scope to
    label it, so every producer answers no_data `facet_not_available`.
    """

    answer: AnswerIdentity
    decision: ScopeDecision | None
    minted: MintedComposite | None

    def warnings(self, spec: Spec, stated: Sequence[Warning]) -> tuple[Warning, ...]:
        """The warnings shown beside a part's answer, stamped with `spec`'s spec_id. A composite's
        `role_scope_defaulted` warnings count the composite's parties.
        """
        scoped: list[Warning] = []
        if self.minted is not None:
            defaulted = [warning for warning in stated if warning.code == ROLE_SCOPE_DEFAULTED]
            scoped.extend(self.minted.mint.role_scope_warnings(defaulted, spec))
        if self.decision is not None:
            scoped.extend(self.decision.warnings)
        return tuple(warning.model_copy(update={"spec_id": spec.spec_id}) for warning in scoped)


def decide_read_scope(
    answer: AnswerIdentity,
    reading: ReadingDecision | None,
    *,
    identity_version: IdentityVersion,
    selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
    catalogue: Catalogue | None,
) -> ReadScope:
    """The scope of the reading `answer` names, and the composite its Spec is minted as.

    The scope applies the choice `reading` elected and chooses nothing, so the label matches the
    rows read. A decision that raises leaves a single table that states no scope. A read made within
    a composite's population fails closed: if no composite can be decided and minted, no table label
    stands over those rows, and `decision` is None.
    """
    # Deferred: resubmit imports the answer phase, which imports this module.
    from search.engine.region.definition_read import composite_mint

    identity = answer.identity
    minted: list[MintedComposite] = []

    def decide() -> ScopeDecision:
        facts = answer_scope_facts(
            identity_version=identity_version,
            entity_groups=answer.entity_groups,
            facets=answer.facets or {},
            sources=answer.resolved_sources,
            operations=operations,
            excluded=excluded,
            coverage=coverage,
        )
        if reading is None:
            choice = _unelected_choice(answer.spec_id, identity, selection=selection, facts=facts)
        elif reading.undecided:
            choice = undecided_choice(
                identity, selection=selection, facts=facts, subject=answer.spec_id
            )
        else:
            choice = reading.choice
        decision = build_part_scope(identity, choice, spec_id=answer.spec_id, facts=facts)
        if reading is not None:
            decision = _checked(decision, identity, reading, selection=selection, facts=facts)
        built = decision.scope
        if not decision.composite or built is None:
            return decision
        read = _read_identity(identity, reading)
        populations = (
            reading.table.populations if reading is not None and reading.table is not None else {}
        )
        with bound_catalogue(catalogue or current_catalogue()):
            mint = composite_mint(
                built.compiled.identity,
                identity_version=identity_version,
                coverage=coverage,
                read=read,
                read_populations=populations,
                facts=reading.composite_facts if reading is not None else None,
            )
        minted.append(MintedComposite(mint=mint, read=read, populations=populations))
        return dataclasses.replace(decision, spec_id=mint.spec_id)

    if reading is not None and reading.table is not None:
        try:
            decision = decide()
        except Exception as exc:
            return _unminted(answer, exc)
        if not decision.composite:
            return _unminted(answer, None)
        return ReadScope(answer=answer, decision=decision, minted=minted[-1])
    decision = guarded_scope_decision(
        answer.spec_id,
        decide,
        identity_version=identity_version,
        identity=identity,
        selection=selection,
        operations=operations,
        excluded=excluded,
        coverage=coverage,
    )
    return ReadScope(
        answer=answer, decision=decision, minted=minted[-1] if decision.composite else None
    )


def _unminted(answer: AnswerIdentity, exc: Exception | None) -> ReadScope:
    """The undecided scope of a read made within a composite's population that no scope mints.

    Logged at ERROR and noted as degraded, so no cache stores the answer. A flagged match that read
    nothing drops that note.
    """
    logger.error(
        "reading %s was elected within a composite's population, but %s, so it has no label",
        answer.spec_id,
        "its scope compiles no composite" if exc is None else "the composite could not be minted",
        exc_info=exc,
    )
    note_degraded_read("composite mint")
    return ReadScope(answer=answer, decision=None, minted=None)


def _read_identity(identity: BaseIdentity, reading: ReadingDecision | None) -> BaseIdentity:
    """`identity` with the read's totals, which is what a resubmit of the composite reads."""
    if reading is None or not reading.totals:
        return identity
    document = identity.model_dump(exclude_none=True)
    document["entities"] = {**identity.entities, **{k: list(v) for k, v in reading.totals.items()}}
    return BaseIdentity.model_validate(document)


def _unelected_choice(
    spec_id: str, identity: BaseIdentity, *, selection: ScopeState, facts: ScopeFacts
) -> ProviderChoice:
    """The choice `identity` makes when its read elected none. One that reads the bilateral default
    would mislabel the rows, so it is logged as a fault and the reading says total ODA.
    """
    choice = choose_provider(identity, selection, facts)
    if choice.bilateral is None:
        return choice
    logger.error(
        "reading %s reads its table with no reading elected, but the bilateral default reads "
        "it as %s; it reads total ODA and is not cached",
        spec_id,
        choice.bilateral,
    )
    note_degraded_read(_ELECTION)
    return undecided_choice(identity, selection=selection, facts=facts, subject=spec_id)


def _checked(
    decision: ScopeDecision,
    identity: BaseIdentity,
    reading: ReadingDecision,
    *,
    selection: ScopeState,
    facts: ScopeFacts,
) -> ScopeDecision:
    """Check the decision from the pre-read election against the scope decided over `identity`.

    A narrower settled range can read a composite where the read window kept the table; that is
    expected (`_window_explains`). Any other difference or a raising check is a fault, logged at
    ERROR and noted as degraded, and the reading keeps the label that matches the rows read. Refused
    and undecided readings are not checked.
    """
    if reading.refused or reading.undecided:
        return decision
    spec_id = decision.spec_id
    read_within = reading.table is not None
    try:
        choice = choose_provider(identity, selection, facts)
        # Where the identity chooses as the election did, its scope is `decision` by construction.
        checked = (
            decision
            if choice == reading.choice
            else build_part_scope(identity, choice, spec_id=spec_id, facts=facts)
        )
        elected, settled = _composite_of(decision), _composite_of(checked)
        if elected == settled and decision.composite == read_within:
            return decision
        explained = (
            elected is None
            and settled is not None
            and not read_within
            and _window_explains(identity, reading, selection=selection, facts=facts)
        )
    except Exception:
        logger.exception("reading check of %s raised; the answer is not cached", spec_id)
        note_degraded_read("reading check")
        return _as_read(decision, identity, read_within=read_within, selection=selection)
    if explained:
        logger.warning(
            "answer %s reads total ODA: the bilateral reading %s covers the range it settled "
            "on, not every year it read",
            spec_id,
            settled,
        )
        if reading.choice.withheld != _OPTION_NOT_COVERED:
            return decision
        unread = dataclasses.replace(reading.choice, withheld=Withheld(why=READ_WINDOW_NOT_COVERED))
        return build_part_scope(identity, unread, spec_id=spec_id, facts=facts)
    logger.error(
        "answer %s elected %s before its read%s, but its identity decides %s; it keeps the "
        "label of the rows it read and is not cached",
        spec_id,
        elected or "the table",
        " within the composite's population" if read_within else "",
        settled or "the table",
    )
    note_degraded_read(_ELECTION)
    return _as_read(decision, identity, read_within=read_within, selection=selection)


def _window_explains(
    identity: BaseIdentity, reading: ReadingDecision, *, selection: ScopeState, facts: ScopeFacts
) -> bool:
    if reading.window is None:
        return False
    read = identity.model_copy(update={"requested_window": reading.window})
    choice = choose_provider(read, selection, facts)
    if choice.withheld != reading.choice.withheld:
        return False
    return _composite_of(build_part_scope(read, choice, spec_id=_ELECTION, facts=facts)) is None


def _as_read(
    decision: ScopeDecision, identity: BaseIdentity, *, read_within: bool, selection: ScopeState
) -> ScopeDecision:
    """`decision` where its label matches the rows read. A composite label over rows read without
    the composite's population would state total ODA as the composite's, so read as the table.
    """
    if not decision.composite or read_within:
        return decision
    spec_id, facts = decision.spec_id, decision.facts
    choice = undecided_choice(identity, selection=selection, facts=facts, subject=spec_id)
    return build_part_scope(identity, choice, spec_id=spec_id, facts=facts)


def _composite_of(decision: ScopeDecision) -> str | None:
    if not decision.composite or decision.scope is None:
        return None
    return composite_ref(
        decision.scope.compiled.identity.model_dump(mode="json", include={"facets"})
    )


def _snapshot(selection: ScopeState) -> ScopeState:
    """A copy, so a record a binder writes after the election leaves the choice's selection as
    elected.
    """
    return dataclasses.replace(selection, records=dict(selection.records))


def _declares_bilateral_code_system(shape: ShapeDraft) -> bool:
    return any(slot.property_dcid in _BILATERAL_CODE_SYSTEMS for slot in shape.slot_keys)


def _pre_read_identity(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    place: PlaceContext,
    *,
    date_request: DateRequest | None,
    index: CodeIndex,
) -> BaseIdentity:
    """The dense query the legacy resolver needs before the answer is minted, in canonical form. It
    is not the answer identity: the later mint settles the window, which does not move the
    provider choice.
    """
    drafts = {binding.property_dcid: binding for binding in bindings if binding.property_dcid}
    slots = []
    for key in shape.slot_keys:
        if key.axis not in ("what", "how") or not key.property_dcid:
            continue
        binding = drafts.get(key.property_dcid)
        values = [] if binding is None else binding.value_dcids
        member: dict[str, object] = {"state": "unbound"}
        if binding is not None and binding.kind == "value" and values:
            member = {"state": "value", "ref": values[0]}
        elif binding is not None and binding.kind == "set" and len(values) >= 2:
            member = {"state": "set", "refs": sorted(values)}
        slots.append({"property": key.property_dcid, "binding": member})
    entities: dict[str, list[str]] = {}
    for dcid, key in place.roles.roles:
        held = entities.setdefault(key, [])
        if dcid not in held:
            held.append(dcid)
    document: dict[str, object] = {
        # A dense legacy member query, never the document Search hashes.
        "identity_version": IDENTITY_VERSION,
        "shape": identity_shape_for(
            pop_type_dcid=shape.pop_type_dcid,
            meas_prop_dcid=shape.meas_prop_dcid,
            stat_type_dcid=shape.stat_type_dcid,
            meas_qual_dcid=shape.meas_qual_dcid,
            meas_denom_dcid=shape.meas_denom_dcid,
            meas_denom_unresolved=shape.meas_denom_unresolved,
        ),
        "slots": sorted(slots, key=lambda slot: str(slot["property"])),
        "requested_window": _read_window(date_request),
    }
    if entities:
        document["entities"] = entities
    if place.roles.open_axes:
        document["open_roles"] = sorted(place.roles.open_axes)
    if dataset := bound_source(bindings) or shape.named_dataset:
        document["facets"] = {"provenance": {"state": "value", "ref": dataset}}
    return BaseIdentity.model_validate(canonical_identity(index, document))


def _read_window(date_request: DateRequest | None) -> dict:
    """A trailing span reads every range it can settle on."""
    if date_request is not None and date_request.trailing is not None:
        return requested_window_member(read_window(date_request))
    return requested_window_member(requested_window_from_date_request(date_request))


def _elected_dataset(identity: BaseIdentity, index: CodeIndex) -> str | None:
    try:
        family = index_family(
            index,
            MemberQuery(identity.model_dump(mode="json", exclude_none=True)).family_query(index),
        )
    except SourceNotInFamily:
        return None
    return family.provenance if family is not None else None
