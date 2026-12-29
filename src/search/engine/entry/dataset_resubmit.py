"""Re-resolve dataset parts through the shared region combiner.

Identity entries call `resolve_spec_resubmit` in worker threads, or take the region the
response cache's part memo stored for the same payload under the same engine options and
stamps (`PartMemoScope`). A hit binds its relaunch closures over this request's clients
(`promote_relaunch.bind_relaunches`). Candidate entries
promote each candidate under the same request semaphore. A placeholder that includes the
form of a refusal the reads decided resolves it again beside the parsed fan-out, in a
separate fan-out under a model that refuses every call, to the request deadline; one
that includes a choice refusal's form and facts builds it with no read. Any other builds a
stub `RegionResult` without graph or LLM calls (`placeholder_replay`). Parsed entries use
one shared fan-out. Only that entry kind calls the LLM, once per entry to bind it.

The request semaphore caps identity/candidate promotes, parsed variable legs and replay
legs together. Entity pre-resolution is one `resolver.resolve()` call for the parsed
entries and one per replayed form, outside that cap.

Promote tasks start before parsed fan-out, so both tracks use the deadline in
parallel. Candidate regions include the posted ordering override so the combiner
preserves candidate order.

The door emits no interpretation or per-leg progress events. Parsed fan-out
indices are local to its sub-list, so those events are drained to avoid labels
that mismatch `inp.entries`.

`EngineInputError` returns 4xx with pointers mapped to `/input/entries/{i}/...`.
Static validation of placeholder codes and candidate counts runs before tasks.
The lowest-index static error wins over resolution errors. Promote tasks all finish
before selection. The lowest-index `EngineInputError` beats infrastructure errors.
Otherwise the lowest-index exception propagates. Resolution outcomes remain 200 parts.

Timeouts and infrastructure errors fail the request with 504 or 5xx. Timeouts never
return placeholder no-data. On parsed-fan-out timeout, an already-completed promote
`EngineInputError` takes precedence. Pending promotes are ignored so the deadline
applies.

Identity and candidate promotes elect their members as the Datasets mint does. A member
walk whose first page truncates without proof reads the whole filtered set under a
deadline `resubmit_full_read_timeout_s` (90 s) from request start, and the promote's later
phases share it. The wait for promotes is bound by that deadline, since the promote's
reads end at `params.deadline` (45 s) unless its walk ran the full read. The trailing
stream runs to the latest `RegionResult.reads_deadline` among the parts, so it keeps the
request deadline unless a promote ran the full read. A composite entry's component reads run
to its region's `reads_deadline` too, so a composite whose walk ran the full read previews
its components past the request deadline.

An identity entry's part books the time `_served_entry` and `_as_composite` take under the
`served_entry` and `as_composite` steps of its `timing_by_step`, a buffered composite
preview's read under `composite_preview`, and the component-plan resolves that state every
composite's continuation and excluded runs under `composite_plans`, beside the steps
`resolve_spec_resubmit` books, so the part's total covers the scope compile and the
composite answer.

An identity entry that posts `scope_entries` compiles them over its identity
(`scope.build.build_part_scope`), resolves the identity they compile to, and includes the
scope on its definite part (`_compiled_scope`, `_served_scope`); one that asks for its
`whole` resolves and includes the whole's scope (`scope.whole.derive_whole`). A composite identity, posted
or compiled, resolves the identity its option was set on
(`identity_edit.composite_table_identity`) with no observation preview, mints its Spec as
the composite (`ResubmitIdentityPayload.composite`), and launches none of that table's
option or preview probes (`_as_composite`). The composite's preview reads each of its
components through the part memo (`composite_answer`), in a trailing task where the request
streams observations and inline where it embeds them. Before either, and on a request
reading no preview, each component's read plan resolves through the memo with no row read,
and the part states the continuation and excluded runs those plans serve
(`composite_answer.settled_composite`). A definite part read as its
identity states the `bilateral_reading_unavailable` warning a fresh answer of it states
(`_with_withheld_reading`). A posted identity, as a posted candidate, is read as a fresh
search of it would serve it (`resubmit_request.served_posted_identity`). A flow side it
leaves open binds its dataset's containing total, and an inclusive composite whose providers a fresh search would not offer
the inclusive scope answers its bilateral line, its scope reporting the inclusive scope
dropped as a included entry. A
posted one asking for the latest year reads the year its tables elect, as a compiled one does
(`scope.provider.elect_latest_window`).

A described dataset (`entry.describe.DescribeEntry`) takes the identity entry's promote with
none of a fresh search's choices. Its stored definition is read as stored
(`_described_entry`), with no words or origin, and its Spec is minted as that definition
(`ResubmitIdentityPayload.minted_as`). Its scope sets every axis to the option the
definition selects and compiles to the definition (`_described_scope`).

A part whose answer stands on less than a later request may read
(`RegionResult.degraded`) marks the `DoneEvent` `degraded_leg`, as the parsed door does.

An identity entry's part keeps the entry's origin while the identity it answers is one of
that origin's offers, the spec_ids the origin includes (`PartOrigin.offers`,
`sources.wire.keeps_origin`), as after a source click. Any other edit resets the part's
origin, including the excluded datasets, exclusions, measure kinds and latest window of
the `asked` the entry echoes (`_part_origin`). The decision mints nothing and is applied
after the part memo lookup, outside the memo's key. A definite part then reads its
question's record (`PartAsked.question`) back onto its region (`asked.restored_question`),
so it states the departures a question states, against the identity it now answers.

Four task-creation sites register trailing handles with the request scope, whose
`core.resolve_events` cleanup cancels and awaits unclaimed tasks on exit. Parsed
fan-out also cleans up produced tasks on infrastructure errors and before raising
its timeout. Successful handles are consumed by the trailing streamer.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import aclosing

from dfo_apis.search.families.identity_edit import (
    composite_table_identity,
    validate_edited_identity,
)
from dfo_apis.search.models.parts.asked import (
    AskedQuestion,
    AskedSet,
    PartAsked,
)
from dfo_apis.search.models.parts.envelope import (
    QueryEcho,
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import STATED_CHOICE_NOT_APPLIED
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    PartOrigin,
    ResubmitCandidatesEntry,
    ResubmitEntry,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.response import (
    Unsupported,
)
from dfo_apis.search.models.spec.scope import (
    Entry,
    PartScope,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.vocab import (
    ScopeAxis,
)
from dfo_apis.search.reading.matches.entity_checks import check_entity_count
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.units.departures import warning_key
from dfo_apis.search.runtime.budgets.concurrency import bounded_semaphore
from dfo_apis.search.runtime.budgets.deadline import await_bounded, cancel_trailing_tasks
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError, raise_if
from dfo_apis.search.scope.axes.basis import identity_basis_record
from dfo_apis.search.scope.axes.provider import elect_latest_window
from dfo_apis.search.scope.axes.region import region_groups, stored_region_groups
from dfo_apis.search.scope.build import build_part_scope, refusal_error
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.stored_scope import part_scope_facts, read_stored_scope
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.conversion.member_conversion import request_conversion_reader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.wire.named import cut
from search.engine.asked import (
    carried_asked,
    posted_stated_scope,
    refuse_inconsistent_populations,
    refuse_unworded_readings,
    restated_response_warnings,
    restated_warnings,
    restored_question,
)
from search.engine.codes import CODE_CATALOG
from search.engine.conjoin import assemble_region
from search.engine.enrichment import _launch_trailing_tasks, _stream_slot_options
from search.engine.entry.dataset_entries import (
    check_candidates_ceiling,
    resolve_candidates_entry,
    resolve_parsed_entries,
    spec_resubmit_input_for_identity,
)
from search.engine.entry.describe import DescribeEntry, DescribeInput
from search.engine.entry.multi import _stream_combined_regions
from search.engine.entry.params import EntryParams
from search.engine.entry.placeholder_replay import (
    CHOICE_REASONS,
    Replayed,
    choice_region,
    replayed_regions,
    replays_form,
    within_budget,
)
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import DoneEvent, DoneTelemetry, Event, LateDepartures
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.composite_answer import (
    ComponentReads,
    CompositeRelaunch,
    settled_composite,
)
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.region.promote_relaunch import bind_relaunches
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import confirmed_named_sets, served_posted_identity
from search.engine.region.result import (
    RegionResult,
    any_degraded,
    unserved_scope_refusal,
    with_runnable_operations,
)
from search.engine.region.scope_decision import (
    bilateral_withheld_warning,
    carries_withheld,
    scope_facts,
    stated_scope_warnings,
)
from search.engine.region.sentence_events import answer_events, response_sentence_events
from search.engine.region.state import EngineOptions
from search.engine.region.whole_totals import stating_wholes
from search.engine.response_cache_flow import PartMemoScope
from search.engine.sources.wire import keeps_origin, listed_sources
from search.scope.whole import WholeRefusal, derive_whole, whole_error

logger = logging.getLogger(__name__)


def full_read_deadline_for(deadline: float) -> float:
    """The monotonic deadline of a resubmit whose member walk runs the full read, for a
    request whose deadline is `deadline`: `resubmit_full_read_timeout_s` from request
    start where `deadline` is `request_timeout_s` from it."""
    return deadline + settings().resubmit_full_read_timeout_s - settings().request_timeout_s


@dataclasses.dataclass(frozen=True, slots=True)
class _Served:
    """An identity entry as a fresh search would serve it (`_served_entry`): the entry, the
    scope its scope entries compile to, the scope judging its record's stated entries where
    it posts none, the identity it answers, the origin it keeps and what it includes of its
    echoed `asked` where it is its origin (`_part_origin`). A described dataset
    (`_described_entry`) has no entry or origin, and the scope it has."""

    entry: ResubmitIdentityEntry | None
    scope: PartScope | None
    stated: PartScope | None
    identity: BaseIdentity
    origin: PartOrigin | None
    carried: PartAsked | None


@dataclasses.dataclass(frozen=True, slots=True)
class _Promoted:
    """An identity entry's promote: the entry as served (`_served_entry`), the table
    identity it read, the part memo key it stores under, the region, which the part memo
    cached when `stored`, the ms `_served_entry` took."""

    served: _Served
    read: BaseIdentity
    key: str | None
    region: RegionResult
    stored: bool
    served_entry_ms: int


def _served_entry(
    entry: ResubmitIdentityEntry,
    *,
    identity_version: IdentityVersion,
    index: int,
    coverage: CoverageSnapshot,
) -> _Served:
    """`entry` with its identity and scope entries as a fresh search of the identity would
    serve them (`resubmit_request.served_posted_identity`), so a no-op resubmit of a fresh
    answer answers the same Spec, with the scope its scope entries compile to
    (`_compiled_scope`), or its whole's where it asks for one, the identity it answers and
    the question record that identity keeps (`_part_origin`). Where it posts neither scope
    entries nor a whole, the scope its identity compiles to with no entry judges the stated
    entries that record holds (`_stated_entries`). No scope compiles a stated entry, so the
    identity the record is chosen for is the one the part answers with them."""
    posted = entry
    identity, entries = served_posted_identity(
        entry.identity,
        entry.scope_entries,
        identity_version=identity_version,
        excluded=frozenset(entry.excluded_sources),
        coverage=coverage,
    )
    if identity is not entry.identity:
        entry = entry.model_copy(update={"identity": identity, "scope_entries": entries})
    if entry.scope_entries is None and entry.whole is None:
        answered = elect_latest_window(
            entry.identity,
            ScopeFacts(identity_version=identity_version, index=get_index(), coverage=coverage),
        )
        origin, carried = _part_origin(posted, answered)
        stated = _stated_entries(origin, carried)
        return _Served(
            entry=entry,
            scope=None,
            stated=_stated_scope(
                entry, stated, identity_version=identity_version, coverage=coverage
            )
            if stated
            else None,
            identity=answered,
            origin=origin,
            carried=carried,
        )
    scope = _compiled_scope(
        entry, identity_version=identity_version, index=index, coverage=coverage
    )
    origin, carried = _part_origin(posted, scope.compiled.identity)
    if stated := _stated_entries(origin, carried):
        scope = _compiled_scope(
            entry, identity_version=identity_version, index=index, coverage=coverage, read=stated
        )
    return _Served(
        entry=entry,
        scope=scope,
        stated=None,
        identity=scope.compiled.identity,
        origin=origin,
        carried=carried,
    )


def _described_entry(
    entry: DescribeEntry, *, identity_version: IdentityVersion, coverage: CoverageSnapshot
) -> _Served:
    """A described dataset as stored: its definition answered with no fresh search's choice
    of containing total, bilateral line or latest window, with the scope it has
    (`_described_scope`) and no origin."""
    return _Served(
        entry=None,
        scope=_described_scope(
            entry.identity, identity_version=identity_version, coverage=coverage
        ),
        stated=None,
        identity=entry.identity,
        origin=None,
        carried=None,
    )


def _described_scope(
    identity: BaseIdentity, *, identity_version: IdentityVersion, coverage: CoverageSnapshot
) -> PartScope:
    """The scope of the stored definition `identity` as stored (`stored_scope` with no
    entry)."""
    built = stored_scope(identity, identity_version=identity_version, coverage=coverage)
    assert isinstance(built, PartScope), "a describe posts no entry to refuse"
    return built


def stored_scope(
    identity: BaseIdentity,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
    entries: Sequence[Entry] = (),
) -> PartScope | Refusal:
    """The scope of the stored definition `identity` under `entries`, or the refusal of an
    entry (`StoredScope.compile`)."""
    return read_stored_scope(
        identity, identity_version=identity_version, coverage=coverage
    ).compile(entries)


def _excluded_sources(entry: ResubmitIdentityEntry | None) -> frozenset[str]:
    """The sources `entry` excludes, none for a described dataset."""
    return frozenset() if entry is None else frozenset(entry.excluded_sources)


def _stated_scope(
    entry: ResubmitIdentityEntry,
    stated: tuple[Entry, ...],
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> PartScope:
    """The scope `entry`'s identity compiles to with no posted entry, with the basis record
    it reads, reporting each of `stated` it leaves out. It refuses nothing, as a fresh
    search's scope does not (`scope.build.build_part_scope` with `refuse` false), so a
    stated entry never refuses an entry that answers without it."""
    basis = identity_basis_record(entry.identity, get_index(), [])
    built = build_part_scope(
        base=entry.identity,
        entries=[],
        records={} if basis is None else {"measure_basis": basis},
        facts=_entry_scope_facts(entry, coverage, identity_version=identity_version),
        read=stated,
        refuse=False,
    )
    assert isinstance(built, PartScope)
    return built


def _stated_entries(origin: PartOrigin | None, carried: PartAsked | None) -> tuple[Entry, ...]:
    """The stated entries of the question record a part returns: its kept `origin`'s, else
    what it includes of its entry's echo (`_part_origin`)."""
    asked = origin.asked if origin is not None else carried
    return posted_stated_scope(None if asked is None else asked.question)


def _part_origin(
    entry: ResubmitIdentityEntry, answered: BaseIdentity
) -> tuple[PartOrigin | None, PartAsked | None]:
    """The origin `entry`'s part keeps, and what it includes of its echoed `asked` when it is
    its origin, given `answered`, the served identity it answers.

    The part keeps the entry's origin while its answer is one of that origin's offers
    (`sources.wire.keeps_origin`), as after a source click. An edit of intent, the date, a place, the measure, a breakdown or
    the unit, makes the part its origin, and so does an entry posting none. Such a part
    includes its entry's `asked`, else its origin's (`carried_asked`)."""
    origin = entry.origin
    if origin is not None and keeps_origin(origin, answered):
        return origin, None
    echo = entry.asked if entry.asked is not None or origin is None else origin.asked
    return None, None if echo is None else carried_asked(echo, entry.identity)


def _with_asked_warnings(
    region: RegionResult, *, origin: PartOrigin | None, carried: PartAsked | None
) -> RegionResult:
    """`region`, a rebuilt part, stating again the warnings its question's reading raised,
    recorded in its origin's `asked`, else in what it includes of its entry's echo, with no
    model call (`asked.restated_warnings`). Only a definite answer states them: a reading
    warning or an idle mention while it reads the measure they were raised on, and an
    organisation its question left out as a source under the roles of the dataset it now
    reads. A phrase of its question no part applied joins the region's unapplied warnings,
    which the response states once (`_response_warnings`)."""
    asked = origin.asked if origin is not None else carried
    if region.status != "definite" or asked is None:
        return region
    spec = region.specs[0]
    # A warning repeated by the door is stated once.
    warned = [w for w in restated_warnings(spec, asked) if w not in region.warnings]
    return dataclasses.replace(
        region,
        warnings=(*region.warnings, *warned),
        unapplied_qualifier_warnings=(
            *region.unapplied_qualifier_warnings,
            *restated_response_warnings(spec, asked),
        ),
    )


def _response_warnings(regions: list[RegionResult]) -> list[Warning]:
    """The response's warnings the rebuilt parts state again: each phrase of the question no
    part applied, which a part includes while it reads the measure it was raised on
    (`asked.restated_response_warnings`), once."""
    found: list[Warning] = []
    for warning in (w for r in regions for w in r.unapplied_qualifier_warnings):
        if warning not in found:
            found.append(warning)
    return found


def _entry_scope_facts(
    entry: ResubmitIdentityEntry, coverage: CoverageSnapshot, *, identity_version: IdentityVersion
) -> ScopeFacts:
    """The facts `entry`'s scope is built over (`_compiled_scope`): the code index,
    `coverage`, and its operations, groups, dataset and excluded sources."""
    # The comprehension widens the posted role keys to `str`, which `dict()` cannot.
    groups: dict[str, EntityGroup] = {  # noqa: C416
        role: group for role, group in (entry.entity_groups or {}).items()
    }
    return part_scope_facts(
        entry.identity,
        coverage,
        identity_version=identity_version,
        operations=tuple(entry.operations),
        groups=groups,
        excluded=frozenset(entry.excluded_sources),
    )


def _compiled_scope(
    entry: ResubmitIdentityEntry,
    *,
    identity_version: IdentityVersion,
    index: int,
    coverage: CoverageSnapshot,
    read: tuple[Entry, ...] = (),
) -> PartScope:
    """The scope `entry`'s scope entries compile to over its identity, with the basis record
    the identity reads (`basis.identity_basis_record`), or the scope of its whole
    (`scope.whole.derive_whole`) where it asks for one. `read` are the stated entries its
    question record holds: none compiles, and each the scope leaves out is reported in
    `dropped_entries` as `stated_choice_not_applied`, as on the fresh search that stated it.
    Raises the compile's refusal as a 422 error pointed at the scope entry it refuses, and
    the whole's at `whole`."""
    posted = entry.scope_entries or []
    basis = identity_basis_record(entry.identity, get_index(), posted)
    records: dict[ScopeAxis, AxisRecord] = {} if basis is None else {"measure_basis": basis}
    facts = _entry_scope_facts(entry, coverage, identity_version=identity_version)
    built = build_part_scope(
        base=entry.identity, entries=posted, records=records, facts=facts, read=read
    )
    if isinstance(built, Refusal):
        raise refusal_error(built, pointer=f"/input/entries/{index}/scope_entries/{built.entry}")
    if entry.whole is None:
        return built
    whole = derive_whole(built, entry.whole, records=records, facts=facts)
    if isinstance(whole, WholeRefusal):
        raise whole_error(whole, pointer=f"/input/entries/{index}/whole")
    return whole


def _as_composite(
    region: RegionResult, identity: BaseIdentity, *, reads: ComponentReads
) -> RegionResult:
    """`region`, whose Spec `resolve_spec_resubmit` minted as composite `identity`
    (`ResubmitIdentityPayload.composite`), including the closure that reads the composite's
    preview per component over `reads` (`composite_answer.CompositeRelaunch`), which
    `_launch_trailing_tasks` launches once every promote has returned, or
    `composite_answer.settled_composite` reads inline. The slot-options, place-options and
    preview probes of the table identity it read are dropped, so none launches and no table
    option event streams under the composite's spec_id. The closure reads the composite's
    identity alone, so a region cached by the part memo answers with one too."""
    assert region.spec.definition.identity == identity, "the resubmit minted another Spec"
    return dataclasses.replace(
        region,
        slot_options_task=None,
        slot_options_relaunch=None,
        place_options_task=None,
        place_options_relaunch=None,
        observations_task=None,
        observations_relaunch=CompositeRelaunch(spec=region.spec, reads=reads),
    )


def _with_withheld_reading(
    region: RegionResult,
    entry: ResubmitIdentityEntry | None,
    scope: PartScope | None,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> RegionResult:
    """`region`, a definite answer read as its identity, including the
    `bilateral_reading_unavailable` warning a fresh answer of that identity includes where
    the bilateral default reaches it and cannot apply on a part with no provider axis
    (`scope_decision.bilateral_withheld_warning`), read over the facts its Spec states and
    the entries its scope applied (the posted ones, or its whole's), so a provider entry
    asking for total ODA raises none. A described dataset (`entry` None) applies no entry."""
    spec = region.spec
    posted = () if entry is None else (entry.scope_entries or ())
    warning = bilateral_withheld_warning(
        spec.spec_id,
        spec.definition.identity,
        selection=ScopeState(entries=tuple(posted if scope is None else scope.entries)),
        facts=scope_facts(
            spec,
            identity_version=identity_version,
            operations=() if entry is None else entry.operations,
            excluded=_excluded_sources(entry),
            coverage=coverage,
        ),
    )
    if warning is None or warning_key(warning) in set(map(warning_key, region.warnings)):
        return region
    return dataclasses.replace(region, warnings=(*region.warnings, warning))


def _served_scope(
    scope: PartScope | None, region: RegionResult, *, stated: PartScope | None = None
) -> PartScope | None:
    """`scope`, for a region answering a Spec; None when it answers none. A part posting no
    scope entry states `stated`, the scope judging its record's stated entries
    (`_served_entry`), only where it leaves one of them out and compiles the Spec the region
    answers, so the part carries each such entry's row, as the fresh search that stated it
    did (`scope_decision.answer_scope`), and otherwise states no scope, as a replayed part
    does."""
    if region.status != "definite":
        return None
    if scope is not None or stated is None:
        return scope
    if not _stated_rows(stated):
        return None
    if identity_spec_id(stated.compiled.identity) != region.spec.spec_id:
        return None
    return stated


def _stated_rows(scope: PartScope) -> bool:
    """Whether `scope` leaves out an entry a question's words stated."""
    return any(d.code == STATED_CHOICE_NOT_APPLIED for d in scope.dropped_entries)


def _with_stated_warnings(
    region: RegionResult,
    entry: ResubmitIdentityEntry,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> RegionResult:
    """`region`, a definite rebuilt part, stating `stated_choice_not_applied` for each stated
    entry of its question record the scope it attaches still leaves out, built as a fresh
    search builds them (`scope_decision.stated_scope_warnings`). A switch to the stated
    option leaves its entry on an axis another entry settles (`entry_on_axis`), and a part
    that now serves it has no row, so neither warns. A warning the region already states is
    stated once."""
    spec_id = region.spec.spec_id
    warnings = stated_scope_warnings(
        spec_id,
        region.scope_choices,
        facts=_entry_scope_facts(entry, coverage, identity_version=identity_version),
        withheld=carries_withheld(spec_id, region.warnings),
    )
    keys = set(map(warning_key, region.warnings))
    added = tuple(w for w in warnings if warning_key(w) not in keys)
    return dataclasses.replace(region, warnings=(*region.warnings, *added)) if added else region


def _rewrite_pointer(exc: EngineInputError, index: int) -> EngineInputError:
    """Map a promote refusal to this entry's `/input/entries/{index}/...` pointer.

    Pointer-less or unrecognised pointers pass through unchanged.
    """
    pointer = exc.pointer
    if pointer is None or not pointer.startswith("/input"):
        return exc
    new_pointer = f"/input/entries/{index}" + pointer.removeprefix("/input")
    return EngineInputError(
        str(exc),
        code=exc.code,
        status=exc.status,
        pointer=new_pointer,
        alternatives=exc.alternatives,
    )


def _posted_identities(inp: DatasetResubmitInput) -> Iterator[tuple[str, BaseIdentity]]:
    """Each identity `inp` posts with its pointer: an entry's own, its candidates' and its
    origin's."""
    for index, entry in enumerate(inp.entries):
        at = f"/input/entries/{index}"
        if isinstance(entry, ResubmitIdentityEntry):
            yield f"{at}/identity", entry.identity
        elif isinstance(entry, ResubmitCandidatesEntry):
            for k, candidate in enumerate(entry.candidates):
                yield f"{at}/candidates/{k}/identity", candidate.identity
        if (
            isinstance(entry, ResubmitIdentityEntry | ResubmitPlaceholderEntry)
            and entry.origin is not None
        ):
            yield f"{at}/origin/identity", entry.origin.identity


def validate_posted_identities(inp: DatasetResubmitInput) -> None:
    """Refuse a malformed version 2 identity anywhere in `inp` before anything serialises it
    (`identity_edit.validate_edited_identity`). Writing one as JSON writes its public
    definition (`models.terms.identity.WireIdentity`), which a malformed one does not have.

    Raises:
        EngineInputError: what `validate_edited_identity` raises, at the identity's pointer.
    """
    for pointer, identity in _posted_identities(inp):
        if identity.identity_version == 2:
            validate_edited_identity(identity, pointer=pointer)


def _first_completed_refusal(
    promote_tasks: dict[int, asyncio.Task[RegionResult]],
) -> EngineInputError | None:
    """Return the lowest-index completed input refusal, or `None`.

    Used on parsed timeout. Only completed promotes are considered.
    `Task.exception()` raises `CancelledError` for a cancelled task.
    """
    refusals = {
        i: exc
        for i, t in promote_tasks.items()
        if t.done() and not t.cancelled() and isinstance(exc := t.exception(), EngineInputError)
    }
    if not refusals:
        return None
    return refusals[min(refusals)]


async def _end_tasks(tasks: Sequence[asyncio.Task[RegionResult] | asyncio.Task[Replayed]]) -> None:
    """Cancel each of `tasks` still running and wait for them all."""
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def _select_promote_outcome(
    promote_tasks: dict[int, asyncio.Task[RegionResult]],
) -> list[RegionResult]:
    """Select completed promote outcomes in entry order.

    The lowest-index `EngineInputError` wins. Otherwise the lowest-index exception
    propagates. With no failures, return results in entry order. Call after all
    tasks finish so reading `Task.exception()` cannot block.
    """
    raise_if(_first_completed_refusal(promote_tasks))
    for i in sorted(promote_tasks):
        if not promote_tasks[i].cancelled() and promote_tasks[i].exception() is not None:
            promote_tasks[i].result()
    return [promote_tasks[i].result() for i in promote_tasks]


def _unsupported_detail(code: str, *, index: int) -> str:
    """Return registry detail for a posted code. Refuse unknown codes as `request_invalid`."""
    entry = CODE_CATALOG.get(code)
    if entry is None:
        message = f"{cut(code)!r} is not a code this deployment's registry recognises"
        raise EngineInputError(
            message,
            code="request_invalid",
            pointer=f"/input/entries/{index}/code",
        )
    return entry[1]


def _check_variable_text(entry: ResubmitEntry, *, index: int) -> None:
    """Refuse `request_invalid` for an identity, candidates or placeholder entry whose
    `variable_text` is longer than a query may be (`max_query_chars`), the most text a part
    the engine answers includes, so every entry a part includes posts back."""
    if isinstance(entry, ResubmitParsedEntry):
        return
    if len(entry.variable_text) > (cap := settings().max_query_chars):
        raise EngineInputError(
            f"entry {index} posts a variable_text of {len(entry.variable_text)} characters, "
            f"above this deployment's ceiling of {cap}",
            code="request_invalid",
            pointer=f"/input/entries/{index}/variable_text",
        )


type _QuestionEdit = Callable[[str, AskedQuestion], AskedQuestion]


def _with_question(asked: PartAsked | None, pointer: str, edit: _QuestionEdit) -> PartAsked | None:
    """`asked` with its question record (`PartAsked.question`) as `edit` returns it, given the
    record's JSON pointer, `asked` itself where it records none."""
    if asked is None or asked.question is None:
        return asked
    return asked.model_copy(update={"question": edit(f"{pointer}/question", asked.question)})


def _with_origin_question(
    origin: PartOrigin | None, pointer: str, edit: _QuestionEdit
) -> PartOrigin | None:
    """`origin` with its `asked` question record as `edit` returns it (`_with_question`)."""
    if origin is None:
        return None
    return origin.model_copy(
        update={"asked": _with_question(origin.asked, f"{pointer}/asked", edit)}
    )


def _with_questions(entry: ResubmitEntry, index: int, edit: _QuestionEdit) -> ResubmitEntry:
    """`entry` with each question record it posts, in its `asked`, its origin's or its
    candidates', as `edit` returns it, given the record's JSON pointer."""
    at = f"/input/entries/{index}"
    if isinstance(entry, ResubmitIdentityEntry):
        return entry.model_copy(
            update={
                "asked": _with_question(entry.asked, f"{at}/asked", edit),
                "origin": _with_origin_question(entry.origin, f"{at}/origin", edit),
            }
        )
    if isinstance(entry, ResubmitCandidatesEntry):
        candidates = [
            candidate.model_copy(
                update={
                    "asked": _with_question(candidate.asked, f"{at}/candidates/{k}/asked", edit)
                }
            )
            for k, candidate in enumerate(entry.candidates)
        ]
        return entry.model_copy(update={"candidates": candidates})
    if isinstance(entry, ResubmitPlaceholderEntry):
        return entry.model_copy(
            update={"origin": _with_origin_question(entry.origin, f"{at}/origin", edit)}
        )
    return entry


def _posted_sets(inp: DatasetResubmitInput) -> list[AskedSet]:
    """Every set the question records of `inp` name, in entry order, each record refused
    first where the code index cannot place its whole populations on one flow side
    (`asked.refuse_inconsistent_populations`) or it states a reading under a label it has
    no words for (`asked.refuse_unworded_readings`). It reads nothing, so it runs on the loop.

    Raises:
        EngineInputError: request_invalid, 422, for an inconsistent population or reading.
    """
    posted: list[AskedSet] = []

    def collect(pointer: str, question: AskedQuestion) -> AskedQuestion:
        refuse_inconsistent_populations(question, pointer=pointer)
        refuse_unworded_readings(question, pointer=pointer)
        posted.extend(question.named_sets)
        return question

    for i, entry in enumerate(inp.entries):
        _with_questions(entry, i, collect)
    return posted


def _with_confirmed_sets(
    inp: DatasetResubmitInput,
    posted: list[AskedSet],
    *,
    graph: EngineGraphClient,
    deadline: float | None,
) -> tuple[DatasetResubmitInput, set[int]]:
    """`inp` with each of its recorded sets, `posted` in entry order (`_posted_sets`), as the
    graph or the membership registry confirms it, and any other dropped
    (`resubmit_request.confirmed_named_sets`), in one read for the whole request."""
    # Confirmation precedes per-region read records. Mark each affected entry
    # when a membership read fails so both buffered and streamed answers report it.
    cut_members: set[str] = set()
    degraded: set[int] = set()
    confirmed = iter(
        confirmed_named_sets(posted, graph=graph, deadline=deadline, cut_members=cut_members)
    )

    def keep_confirmed(_pointer: str, question: AskedQuestion) -> AskedQuestion:
        if any(item.group.ref in cut_members for item in question.named_sets):
            degraded.add(index)
        kept = [held for _ in question.named_sets if (held := next(confirmed)) is not None]
        return question.model_copy(update={"named_sets": kept})

    entries = []
    for index, entry in enumerate(inp.entries):
        entries.append(_with_questions(entry, index, keep_confirmed))
    return inp.model_copy(update={"entries": entries}), degraded


def _placeholder_region(entry: ResubmitPlaceholderEntry, index: int) -> RegionResult:
    """Build a no-data or unsupported region from the entry's warnings and restatement.
    Build this without graph or LLM calls, leaving entity refs unread (`RegionResult.refs_unread`)."""
    warnings = tuple(entry.warnings)
    if entry.status == "no_data":
        assert entry.reason is not None, (
            "ResubmitPlaceholderEntry's own validator requires reason when status is no_data"
        )
        return RegionResult(
            variable_text=entry.variable_text,
            status="no_data",
            specs=(),
            no_data_reason=entry.reason,
            warnings=warnings,
            timing_by_step={},
            earliest_index=index,
            separate=entry.separate,
            origin=entry.origin,
            excluded_sources=frozenset(entry.excluded_sources),
            restatement=entry.restatement,
            refs_unread=True,
        )
    assert entry.code is not None, (
        "ResubmitPlaceholderEntry's own validator requires code when status is unsupported"
    )
    return RegionResult(
        variable_text=entry.variable_text,
        status="unsupported",
        specs=(),
        no_data_reason=None,
        warnings=warnings,
        timing_by_step={},
        earliest_index=index,
        separate=entry.separate,
        restatement=entry.restatement,
        refs_unread=True,
        unsupported=Unsupported(
            code=entry.code,
            pointer="",
            detail=_unsupported_detail(entry.code, index=index),
            definition={},
        ),
    )


async def handle(
    inp: DatasetResubmitInput | DescribeInput,
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    memo: PartMemoScope | None = None,
) -> AsyncGenerator[Event]:
    # Validate placeholder codes, choice forms and candidate counts before creating tasks.
    # These static errors precede resolution failures and point to their entry. A choice
    # placeholder restates its refusal from its posted facts with no read, or its stub where
    # current facts do not support it (`placeholder_replay.choice_region`).
    choices: dict[int, RegionResult | None] = {}
    entries: list[ResubmitEntry | DescribeEntry] = (
        [inp.entry] if isinstance(inp, DescribeInput) else list(inp.entries)
    )
    for i, entry in enumerate(entries):
        if isinstance(entry, DescribeEntry):
            continue
        _check_variable_text(entry, index=i)
        if (
            isinstance(entry, ResubmitPlaceholderEntry)
            and entry.form is not None
            and entry.reason in CHOICE_REASONS
        ):
            choices[i] = choice_region(entry, i)
        elif isinstance(entry, ResubmitPlaceholderEntry) and entry.status == "unsupported":
            assert entry.code is not None, (
                "ResubmitPlaceholderEntry's own validator requires code when status is unsupported"
            )
            _unsupported_detail(entry.code, index=i)
        elif isinstance(entry, ResubmitCandidatesEntry):
            check_candidates_ceiling(entry, index=i)
    # Question records refuse before any task starts, and their sets are confirmed once.
    degraded_sets: set[int] = set()
    if isinstance(inp, DatasetResubmitInput) and (posted_sets := _posted_sets(inp)):
        inp, degraded_sets = await asyncio.to_thread(
            _with_confirmed_sets, inp, posted_sets, graph=graph, deadline=params.deadline
        )
        entries = list(inp.entries)
    # A choice region includes its entry's origin as the confirmed sets left it.
    for i, region in choices.items():
        entry = entries[i]
        if region is not None and isinstance(entry, ResubmitPlaceholderEntry):
            choices[i] = dataclasses.replace(region, origin=entry.origin)
    # Parsed entries share one resolver call (`dataset_entries.resolve_parsed_entries`). A
    # placeholder's replayed form counts towards its budget instead, which restates a
    # form past it as a stub rather than refusing (`placeholder_replay.within_budget`).
    check_entity_count(
        [entry.part for entry in entries if isinstance(entry, ResubmitParsedEntry)],
        pointer="/input/entries",
    )

    # One request-scoped semaphore bounds promotes and parsed fan-out together.
    sem = bounded_semaphore()
    full_read_deadline = full_read_deadline_for(params.deadline)

    options = EngineOptions(
        include_option_coverage=params.include_option_coverage,
        stream_slot_options=params.stream_option_coverage,
        include_observations=params.include_observations,
        stream_observations=params.stream_observations,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        deadline=params.deadline,
    )

    component_reads = ComponentReads(
        identity_version=params.identity_version,
        graph=graph,
        sdmx=sdmx,
        coverage=params.coverage,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=params.deadline,
        catalogue=current_catalogue(),
        memo=memo,
    )

    def _promote(index: int, entry: ResubmitIdentityEntry | DescribeEntry) -> _Promoted:
        """`entry` promoted in one worker thread. The steps are a posted identity read as a fresh search
        would serve it and its scope compiled (`_served_entry`), both of which read coverage
        and scan families, or a described dataset as stored (`_described_entry`). Then it takes the part
        memo's region for its payload or runs a fresh `resolve_spec_resubmit`."""
        started = now_ms()
        served = (
            _described_entry(
                entry, identity_version=params.identity_version, coverage=params.coverage
            )
            if isinstance(entry, DescribeEntry)
            else _served_entry(
                entry,
                identity_version=params.identity_version,
                index=index,
                coverage=params.coverage,
            )
        )
        served_entry_ms = now_ms() - started
        posted, scope, identity = served.entry, served.scope, served.identity
        table = composite_table_identity(
            identity, pointer=f"/input/entries/{index}/identity", coverage=params.coverage
        )
        read = table.identity
        # A composite's preview reads its components (`_as_composite`), so the table identity
        # it is resolved for reads none.
        read_options = (
            options
            if read is identity
            else dataclasses.replace(options, include_observations=False, stream_observations=False)
        )
        # A compiled scope may switch the region's reading, so its groups are restated.
        groups = (
            stored_region_groups(read, index=get_index())
            if posted is None
            else posted.entity_groups
            if scope is None or posted.entity_groups is None
            else region_groups(posted.entity_groups, read, index=get_index())
        )
        # A composite is minted as itself, so the part memo keys it apart from its table. A
        # described dataset is minted as its stored definition.
        payload = (
            spec_resubmit_input_for_identity(posted)
            if posted is not None and scope is None and read is identity
            else ResubmitIdentityPayload(
                identity=read,
                entity_groups=groups,
                populations=dict(table.populations),
                composite=None if read is identity else identity,
                minted_as=identity if posted is None and read is identity else None,
                stored=posted is None,
            )
        )
        # The memo keys the payload alone, so the origin is decided outside it.
        key = memo.key(payload, read_options) if memo is not None and memo.active else None
        stored = memo.lookup(key) if memo is not None and key is not None else None
        if stored is not None:
            return _Promoted(
                served=served,
                read=read,
                key=None,
                region=stored,
                stored=True,
                served_entry_ms=served_entry_ms,
            )
        try:
            region = resolve_spec_resubmit(
                identity_version=params.identity_version,
                inp=payload,
                graph=graph,
                sdmx=sdmx,
                coverage=params.coverage,
                options=read_options,
                full_read_deadline=full_read_deadline,
            )
        except EngineInputError as exc:
            raise _rewrite_pointer(exc, index) from exc
        return _Promoted(
            served=served,
            read=read,
            key=key,
            region=region,
            stored=False,
            served_entry_ms=served_entry_ms,
        )

    async def _resolve_one(
        index: int, entry: ResubmitIdentityEntry | DescribeEntry
    ) -> RegionResult:
        # A composite its components cannot serve refuses before its scope compiles.
        composite_table_identity(
            entry.identity, pointer=f"/input/entries/{index}/identity", coverage=params.coverage
        )
        async with sem:
            promoted = await asyncio.to_thread(_promote, index, entry)
        if promoted.stored:
            region = _memo_hit(promoted.region)
        else:
            region = promoted.region
            # Stored before any trailing task launches, without its closures.
            if memo is not None and promoted.key is not None:
                memo.store(promoted.key, region)
        served = promoted.served
        scope, origin, carried = served.scope, served.origin, served.carried
        # The entry as posted, none for a described dataset.
        posted = entry if isinstance(entry, ResubmitIdentityEntry) else None
        steps = {"served_entry": promoted.served_entry_ms}
        if promoted.read is served.identity and region.status == "definite":
            # It reads coverage and scans families, so it runs off the event loop. The memo
            # stores the region without it, since the posted scope entries decide it.
            region = await asyncio.to_thread(
                _with_withheld_reading,
                region,
                posted,
                scope,
                coverage=params.coverage,
                identity_version=params.identity_version,
            )
        composite = promoted.read is not served.identity and region.status == "definite"
        if composite:
            started = now_ms()
            # The components read to the deadline the entry's reads ran to, the
            # full-read bound where its member walk ran the full read.
            reads = (
                component_reads
                if region.reads_deadline is None
                else dataclasses.replace(component_reads, deadline=region.reads_deadline)
            )
            region = _as_composite(region, served.identity, reads=reads)
            steps["as_composite"] = now_ms() - started
        answered = dataclasses.replace(
            region,
            timing_by_step={**region.timing_by_step, **steps},
            assumption_echo=(
                None if posted is None or posted.assumptions is None else tuple(posted.assumptions)
            ),
            origin=origin,
            carried_asked=carried,
            posted_entry=posted,
            variable_text=None if posted is None else posted.variable_text,
            earliest_index=index,
            separate=posted is not None and posted.separate,
            scope_choices=_served_scope(scope, region, stated=served.stated),
            excluded_sources=_excluded_sources(posted),
            posted_identity=True,
        )
        # After the memo lookup, since the memo keys the payload, which has no exclusion.
        answered = _with_asked_warnings(answered, origin=origin, carried=carried)
        if answered.scope_choices is not None and _stated_rows(answered.scope_choices):
            # After the memo lookup, since the memo keys the payload, which has no stated
            # entry. It reads coverage, so it runs off the event loop.
            assert posted is not None, "a described dataset states no scope entry"
            answered = await asyncio.to_thread(
                _with_stated_warnings,
                answered,
                posted,
                coverage=params.coverage,
                identity_version=params.identity_version,
            )
        # The official providers its dataset reads, then the question's words for the part's
        # departures, read against the rebuilt answer.
        answered = stating_wholes(answered, params.coverage.index, {})
        answered = restored_question(
            answered,
            origin.asked if origin is not None else carried,
            compare=origin is None,
        )
        # Refused before a composite's components are read.
        if (refused := unserved_scope_refusal(answered)) is not None:
            await cancel_trailing_tasks([answered])
            return refused
        if composite:
            # Streamed, its closure launches with the other trailing tasks
            # (`_launch_trailing_tasks`).
            return await settled_composite(
                answered,
                stream=params.stream_observations,
                embed=params.include_observations,
                plans_semaphore=sem,
                preview_semaphore=sem,
            )
        return answered

    def _memo_hit(stored: RegionResult) -> RegionResult:
        """Return `stored` with this request's relaunch closures, built over its conversion
        memo as `resolve_spec_resubmit` builds them, and the lookup as its only timing step.
        A hit runs no member walk, so its trailing reads run to this request's deadline."""
        started = now_ms()
        hit_options = (
            dataclasses.replace(
                options, materialise_graph=request_conversion_reader(materialise_graph)
            )
            if materialise_graph is not None
            else options
        )
        region = bind_relaunches(
            stored,
            identity_version=params.identity_version,
            graph=graph,
            sdmx=sdmx,
            coverage=params.coverage,
            options=hit_options,
        )
        return dataclasses.replace(
            region,
            timing_by_step={"response_cache_part_memo": now_ms() - started},
            reads_deadline=params.deadline,
        )

    # Start identity and candidate promotes before parsed fan-out. Placeholders
    # build regions inline and do not create promote tasks.
    promote_tasks: dict[int, asyncio.Task[RegionResult]] = {}
    for i, entry in enumerate(entries):
        if isinstance(entry, ResubmitIdentityEntry | DescribeEntry):
            promote_tasks[i] = asyncio.create_task(_resolve_one(i, entry))
        elif isinstance(entry, ResubmitCandidatesEntry):
            promote_tasks[i] = asyncio.create_task(
                resolve_candidates_entry(
                    i,
                    entry,
                    identity_version=params.identity_version,
                    graph=graph,
                    sdmx=sdmx,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=rate_cache,
                    population_memo=population_memo,
                    place_options_pool=place_options_pool,
                    deadline=params.deadline,
                    full_read_deadline=full_read_deadline,
                    sem=sem,
                    coverage=params.coverage,
                )
            )

    parsed_entries = [
        (i, entry) for i, entry in enumerate(entries) if isinstance(entry, ResubmitParsedEntry)
    ]

    async def _gather_all() -> list[RegionResult]:
        """Wait for every promote before selecting an outcome by entry index."""
        await asyncio.gather(*promote_tasks.values(), return_exceptions=True)
        return _select_promote_outcome(promote_tasks)

    # A placeholder whose form the reads decided resolves it again beside the parsed
    # fan-out, under a model that refuses every call (`placeholder_replay.replayed_regions`).
    replays = within_budget(
        [
            (i, entry)
            for i, entry in enumerate(entries)
            if isinstance(entry, ResubmitPlaceholderEntry) and replays_form(entry)
        ]
    )
    replay_task = (
        asyncio.create_task(
            replayed_regions(
                replays,
                identity_version=params.identity_version,
                graph=graph,
                resolver=resolver,
                admission=admission,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                pac=params.pac,
                deadline=params.deadline,
                coverage=params.coverage,
            )
        )
        if replays
        else None
    )

    parsed_regions_by_index: dict[int, RegionResult] = {}
    replayed = Replayed(regions={}, lost=frozenset())
    try:
        try:
            # Parsed entries share one fan-out. Promote tasks keep running.
            if parsed_entries:
                parsed_regions_by_index = await resolve_parsed_entries(
                    parsed_entries,
                    identity_version=params.identity_version,
                    graph=graph,
                    resolver=resolver,
                    admission=admission,
                    llm=llm,
                    binder=params.binder,
                    sdmx=sdmx,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=rate_cache,
                    population_memo=population_memo,
                    place_options_pool=place_options_pool,
                    pac=params.pac,
                    deadline=params.deadline,
                    include_option_coverage=params.include_option_coverage,
                    stream_slot_options=params.stream_option_coverage,
                    include_observations=params.include_observations,
                    stream_observations=params.stream_observations,
                    coverage=params.coverage,
                )
        except TimeoutError:
            # An already-completed promote refusal takes precedence. Pending
            # promotes remain unconsulted so the parsed deadline applies.
            refusal = _first_completed_refusal(promote_tasks)
            if refusal is not None:
                try:
                    raise refusal from None
                finally:
                    del refusal
            raise

        # Timeout fails the request instead of replacing a resolved part with no-data. A
        # promote that ran no full read ends by its reads' deadline, `params.deadline`.
        resolved = (
            await await_bounded(_gather_all(), deadline=full_read_deadline) if promote_tasks else []
        )
        if replay_task is not None:
            replayed = await replay_task
        resolved_by_index = dict(zip(promote_tasks.keys(), resolved, strict=True))
    finally:
        await _end_tasks([*promote_tasks.values(), *([replay_task] if replay_task else [])])
        # A refused task holds its error, whose traceback refers to this frame.
        promote_tasks.clear()
        del replay_task

    regions: list[RegionResult] = []
    for i, entry in enumerate(entries):
        if isinstance(entry, ResubmitPlaceholderEntry):
            region = replayed.regions.get(i) or choices.get(i) or _placeholder_region(entry, i)
            if i in replayed.lost:
                # A stub that stands on a failed read is not what a later read may give.
                region = dataclasses.replace(region, degraded=True)
        elif isinstance(entry, ResubmitParsedEntry):
            region = parsed_regions_by_index[i]
        else:
            region = resolved_by_index[i]
        # Every entry kind echoes onto the part it rebuilds the operations its data can run:
        # a parsed entry those its part reads as, as the parsed door reads them
        # (`parsed.interpret_parts`), which its fan-out leg already has, and any other
        # entry its posted ones.
        operations = (
            ()
            if isinstance(entry, DescribeEntry)
            else region.operations
            if isinstance(entry, ResubmitParsedEntry)
            else entry.operations
        )
        if i in degraded_sets:
            region = dataclasses.replace(region, degraded=True)
        regions.append(with_runnable_operations(region, operations))

    # Resubmit closures create tasks on the event loop. Placeholders have none.
    regions = [
        _launch_trailing_tasks(
            region,
            launch_slot_options=params.stream_option_coverage,
            launch_observations=params.stream_observations,
        )
        for region in regions
    ]

    trailing_deadline = max(
        [params.deadline, *(r.reads_deadline for r in regions if r.reads_deadline is not None)]
    )
    degraded_leg = any_degraded(regions)

    # Candidate regions include the posted ordering override for the combiner.
    echo = QueryEcho(
        entry_path="dataset_resubmit",
        raw_query=inp.raw_query,
        normalized_query=None,
        extract_skipped=True,
    )

    if len(regions) == 1:
        region = regions[0]
        total_usage = region.llm_usage
        response = assemble_region(
            region,
            query="",
            extra_warnings=_response_warnings(regions),
            start_ms=start_ms,
            engine_build=build_commit(),
            max_candidates=params.max_candidates,
            include_observations=params.include_observations,
            include_skills=params.include_skills,
            skills_index=params.skills_index,
            llm_usage=total_usage,
            echo=echo,
        )
        response = await listed_sources(
            response,
            [region],
            identity_version=params.identity_version,
            coverage=params.coverage,
            deadline=trailing_deadline,
        )
        if not params.stream_option_coverage and not params.stream_observations:
            for ev in response_sentence_events(response):
                yield ev
            for ev in _terminal_events(
                response, start_ms=start_ms, degraded_leg=degraded_leg, llm_usage=total_usage
            ):
                yield ev
            return
        for event in answer_events(response):
            yield event
        slot_options_warnings: list[Warning] = []
        late_departures: list[LateDepartures] = []
        async with aclosing(
            _stream_slot_options(
                [region],
                identity_version=params.identity_version,
                deadline=trailing_deadline,
                warnings_out=slot_options_warnings,
                late_departures_out=late_departures,
                # This door stores no response bundle, so its trailing losses do not need any report.
                incomplete_out=[],
                response=response,
                answered=[region],
                coverage=params.coverage,
            )
        ) as events:
            async for ev in events:
                yield ev
        yield DoneEvent(
            elapsed_ms=now_ms() - start_ms,
            timed_out=False,
            degraded_leg=degraded_leg,
            trace_id=get_trace_id(),
            telemetry=DoneTelemetry(llm_usage=total_usage),
            warnings=slot_options_warnings,
            late_departures=late_departures,
        )
        return

    async with aclosing(
        _stream_combined_regions(
            regions,
            initial_llm_usage=None,
            query="",
            extra_warnings=_response_warnings(regions),
            echo=echo,
            timed_out=False,
            graph=graph,
            start_ms=start_ms,
            params=dataclasses.replace(params, deadline=trailing_deadline),
            preview_reads=component_reads,
        )
    ) as events:
        async for event in events:
            yield event
    return
