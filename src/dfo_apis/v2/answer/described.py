"""The described part of a stored dataset, shared by the routes that read one.

`described_part` looks the dataset up (`known.known_definition`, which reads the registry and
then a definition row an answer stored, and writes nothing). It runs `describe_resolution`
over its definition, the engine's describe entry. That entry reads the stored identity as stored at
either identity version and calls no model. With `coverage` it asks the engine for option
coverage (`include_option_coverage`), the probes that give every constraint-slot option its
rows and parent and every entity option its coverage. Without it the part lists no slot menu. With
`answer` it asks for the reads a route 4 answer shows, observations and skills.

Parts are cached per instance in `DescribedParts`. The key has the generation stamp the request
binds, the content key of the release it binds (`served_content_key`), the current year, the dataset id, its definition's digest and the
coverage and answer flags. The release's code index and coverage decide every option's availability.
An entry built with coverage or answer reads also serves an ask without them. A part built from a
cut read (`DescribedPart.cut`) is returned uncached, and a request that sets `skip_cache` neither reads nor writes the cache. The lookup runs before
the cache, so a moved or quarantined id is refused before the cache is read.

A visitor who opens several pickers on one dataset costs at most two describes. Where the code
index decides the dataset's members (`index_decides_membership`), the index counts the slot
options, so the first ask takes option coverage whatever it needs and its entry serves every
picker. Any other dataset's slot menus take reads of the graph that last seconds. There an ask
without coverage leaves them out, and the first constraint slot opened after it costs a second
describe.

Requests that ask for the same entry at once share one describe, a task apart from all of them
(`DescribedParts.run_or_join`). It runs under the budget and the deadline of the request that
starts it, and each request waits for it until its own deadline. Every request waiting gets what
it ends with: the part, also a cut one the cache does not keep, or the error. A request joins only
in the first `JOIN_S` seconds of that budget, so it gives up at most that much reading time, and a
later one starts a run of its own.

The describe reads the stored definition's definition plan
(`stores.specs.definition_plan.definition_plan`), the plan a build of it reads. Its family and
composite datasets limit the engine's reads
(`search.engine.region.definition_request.posted_definition_plan`). A plan that leaves party
totals out has the engine leave the group totals of the open party roles out of the groups
the preview reads, before it ranks or counts them
(`search.engine.region.observations.party_totals`). The preview and its counts then read only
cells a built version of the dataset keeps.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from cachetools import TLRUCache
from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.families.values.measure_election import index_decides_membership
from dfo_apis.search.models.parts.envelope import Menu
from dfo_apis.search.models.response import DefinitePart, NoDataPart, Part, Resolution
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.answer.identity_entry import (
    NotDescribable,
    PinnedVariable,
    base_definition,
    describe_entry,
    is_derived,
)
from dfo_apis.v2.known import (
    DefinitionQuarantined,
    KnownDefinition,
    dataset_unknown,
    known_definition,
)
from dfo_apis.v2.naming import Named
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from dfo_data_tools.platform.runtime.executor import hold_thread
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, until_deadline
from search.engine.core import RequestBudget, request_budget
from search.engine.deps import SearchDeps
from search.engine.response_cache_keys import is_storable

CACHE_ENTRIES = 256
"""Entries one instance keeps. A described part with option coverage is tens of kilobytes of
models, so 256 entries hold a few megabytes: every dataset a busy minute of picker opens
touches, well under an instance's memory."""


@dataclass(frozen=True, slots=True)
class DescribedPart:
    """One dataset's described part, with the one-part `resolution` it came from, which an
    answer projects, and the public `definition` it describes. `coverage` is true when the
    engine ran the option coverage probes for it, `answer` when it read the observations and
    skills a route 4 answer shows, and `cut` when a read behind it was cut or failed. A cut
    part may lack options or counts a complete read would give. `cut_menus` has the only menus
    the lost reads fill, None when one may touch more of the part. `definition` is the identity
    version 2 public definition an edit of the dataset applies to, `None` for a spec1
    definition the importer reads (`identity_entry.base_definition`). `identity` is the stored
    identity as the engine reads it (`identity_entry.describe_entry`)."""

    dataset_id: str
    resolution: Resolution
    coverage: bool
    answer: bool
    cut: bool
    definition: Mapping[str, Any] | None
    identity: BaseIdentity
    cut_menus: frozenset[Menu] | None = None

    @property
    def part(self) -> Part:
        (part,) = self.resolution.parts
        return part

    def cuts(self, menu: Menu) -> bool:
        """Whether a cut or failed read may leave `menu` incomplete."""
        return self.cut and (self.cut_menus is None or menu in self.cut_menus)


class DefinitionWithheld(ProblemError):
    """`not_found` for a quarantined definition, one of two definitions that hash to the
    same id."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__("not_found", detail=f"The definition of {dataset_id} is withheld.")
        self.dataset_id = dataset_id


type NotDescribedKind = Literal["derived", "pinned", "engine"]


class NotDescribed(Exception):
    """A stored dataset `describe` cannot state, with the `kind` that stops it: a derived
    definition, one that names one variable (`pinned`), or one the engine refuses outright
    (`engine`, `cause` the `IdentityError` or `EngineInputError`)."""

    def __init__(self, dataset_id: str, kind: NotDescribedKind, cause: Exception) -> None:
        super().__init__(f"{dataset_id} cannot be described ({kind})")
        self.dataset_id = dataset_id
        self.kind: NotDescribedKind = kind
        self.cause = cause


type _Key = tuple[str, str, int, str, str, bool, bool]

_SERVING_FLAGS = ((True, True), (True, False), (False, True), (False, False))
"""The coverage and answer flags of the entries `DescribedParts.lookup` tries, fullest first."""


def _asked(stamp: str, stored: StoredDefinition, *, release: str) -> tuple[str, str, int, str, str]:
    """A key without its flags. The latest year a part states is read against the current one."""
    return (stamp, release, current_year(), stored.spec_id, stored.identity_digest)


class DescribedParts:
    """The described parts one instance keeps, at most `maxsize`, for the lifetime their
    generation stamps give (`ttu_from_stamp_key`)."""

    def __init__(self, *, maxsize: int = CACHE_ENTRIES) -> None:
        self._entries: TLRUCache[_Key, DescribedPart] = TLRUCache(
            maxsize=maxsize, ttu=ttu_from_stamp_key
        )
        self._lock = threading.Lock()
        self._running: dict[_Key, tuple[asyncio.Task[DescribedPart], float]] = {}

    def lookup(
        self,
        stamp: str,
        stored: StoredDefinition,
        *,
        release: str,
        coverage: bool,
        answer: bool = False,
        menus: bool = True,
    ) -> DescribedPart | None:
        """The kept part for the ask under `stamp` and the release content key `release`: the
        fullest entry that has all the ask reads. An entry read for an answer without coverage
        lacks the unit and method menus (`describe_resolution`), so it serves no other ask with
        `menus`."""
        key = _asked(stamp, stored, release=release)
        with self._lock:
            for flags in _SERVING_FLAGS:
                if (
                    flags[0] >= coverage
                    and flags[1] >= answer
                    and (flags != (False, True) or answer or not menus)
                    and (found := self._entries.get((*key, *flags)))
                ):
                    return found
        return None

    def keep(
        self, stamp: str, stored: StoredDefinition, described: DescribedPart, *, release: str
    ) -> None:
        """Keep `described`, the part of `stored`, under `stamp` and the release content key
        `release`, unless a read behind it was cut."""
        if described.cut:
            return
        key = (*_asked(stamp, stored, release=release), described.coverage, described.answer)
        with self._lock:
            self._entries[key] = described

    async def run_or_join(
        self,
        key: _Key,
        run: Callable[[], Coroutine[Any, Any, DescribedPart]],
        *,
        joinable_until: float,
    ) -> DescribedPart:
        """What the describe of `key` ends with: the one running on this event loop, or `run`
        started now, which later requests join until `joinable_until`, a `time.monotonic`
        instant. The run is a task of its own, so a request that is cancelled or reaches its
        deadline leaves only its wait, and `run` binds its own deadline. A route 4 answer that
        starts it keeps its permit until it ends (`executor.hold_thread`)."""
        task, until = self._running.get(key, (None, 0.0))
        if task is None or time.monotonic() >= until:
            task = asyncio.create_task(run())
            self._running[key] = (task, joinable_until)
            hold_thread(task)
            task.add_done_callback(functools.partial(self._ended, key))
        return await asyncio.shield(task)

    def _ended(self, key: _Key, task: asyncio.Task[DescribedPart]) -> None:
        """Forget the run of `key` unless a later one replaced it, and read its error, which no
        request may be waiting for."""
        if self._running.get(key, (None, 0.0))[0] is task:
            del self._running[key]
        if not task.cancelled():
            task.exception()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


JOIN_S = 10.0
"""How far into its budget a describe still takes requests that ask for the same entry. Longer
than the describe of a broad dataset, about 4 seconds on a server with one CPU."""

PARTS = DescribedParts()
"""This instance's described parts, which every route reading one shares."""


async def described_part(
    dataset_id: str,
    *,
    coverage: bool,
    deps: SearchDeps,
    store: DatasetStore,
    answer: bool = False,
    menus: bool = True,
    skip_cache: bool = False,
    parts: DescribedParts = PARTS,
    named: Named | None = None,
    budget: RequestBudget | None = None,
) -> DescribedPart:
    """The described part of the stored dataset `dataset_id`, from `parts` when kept there.

    Call inside `bound_search_deps`, whose generation stamp and bound release key the entry.
    The stored definition is read in a short transaction on `store` that closes before the
    engine runs, so the run does not take a pool connection. It closes before `parts` too, so a moved or
    quarantined id is refused before the cache is read. `named` keeps the stored definition,
    which route 4 writes as the dataset's definition row before it names the id, a refusal's
    links included. `answer` asks for the observations and skills a route 4 answer shows.
    `menus` false says the caller lists no option menu, so any kept part serves it.
    `skip_cache` is the request's cache policy: with it the describe neither reads nor
    writes `parts` and shares no run. A describe runs under `budget`, the caller's request
    budget, or a new one when omitted, or under that of the request whose run it joins. The
    stored definition's connection borrow ends by `budget`'s hard deadline, or by the bound
    request deadline when that comes first.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
        ProblemError: `dataset_unknown` when neither the registry nor a definition row that
            hashes to the id records the dataset, or the registry has no readable definition
            of it, and `not_found` when its definition is quarantined (`DefinitionWithheld`).
        NotDescribed: the definition cannot be described: a derived definition, one that
            names one variable, or one the engine refuses outright.
        TimeoutError: the describe, or a read it needs whole, reached its deadline.
        MintedQueryMismatch: the engine read another member query than the stored
            definition's, an internal error naming the dataset.
    """
    deadline = None if budget is None else budget.hard
    stored = await asyncio.to_thread(_stored_definition, store, dataset_id, deadline=deadline)
    if named is not None:
        named.put_stored(stored)
    stamp = deps.generation.stamp().key
    release = served_content_key()
    if not skip_cache:
        kept = parts.lookup(
            stamp, stored, release=release, coverage=coverage, answer=answer, menus=menus
        )
        if kept is not None:
            return kept
    try:
        definition = base_definition(stored)
        identity = describe_entry(stored).identity
        # The index counts these slot options, so one describe serves every picker.
        coverage = coverage or (not answer and index_decides_membership(identity))
    except (NotDescribable, IdentityError, EngineInputError) as exc:
        raise NotDescribed(dataset_id, _not_described_kind(stored, exc), exc) from exc

    async def run(budget: RequestBudget | None) -> DescribedPart:
        try:
            resolution = await describe_resolution(
                stored,
                context=deps,
                option_coverage=coverage,
                answer=answer,
                budget=budget,
            )
        except (NotDescribable, IdentityError, EngineInputError) as exc:
            raise NotDescribed(dataset_id, _not_described_kind(stored, exc), exc) from exc
        cut = _cut(resolution)
        described = DescribedPart(
            dataset_id=dataset_id,
            resolution=resolution,
            coverage=coverage,
            answer=answer,
            cut=cut,
            definition=definition,
            identity=identity,
            cut_menus=_cut_menus(resolution) if cut else None,
        )
        if not skip_cache:
            parts.keep(stamp, stored, described, release=release)
        return described

    if skip_cache:
        return await run(budget)
    shared = budget or request_budget(kind="dataset_resubmit")

    ends = bounded_deadline(shared.hard) or shared.hard

    async def shared_run() -> DescribedPart:
        async with until_deadline(ends):
            return await run(shared)

    key = (*_asked(stamp, stored, release=release), coverage, answer)
    joinable_until = min(shared.soft, ends) - settings().request_timeout_s + JOIN_S
    return await parts.run_or_join(key, shared_run, joinable_until=joinable_until)


@dataclass(frozen=True, slots=True)
class DescribedIdentity:
    """One dataset's stored identity as the engine reads it, and the public `definition` an
    edit of it applies to, read with no engine run (`described_identity`)."""

    dataset_id: str
    definition: Mapping[str, Any] | None
    identity: BaseIdentity


async def described_identity(dataset_id: str, *, store: DatasetStore) -> DescribedIdentity:
    """The stored identity and public definition of the dataset `dataset_id`, looked up as
    `described_part` looks it up. It serves a read without a described part, such as route 7's
    entity roles, whose options the options door computes from the identity. Its connection
    borrow ends by the bound request deadline.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
        ProblemError: as `described_part` raises for the lookup.
        NotDescribed: a derived definition, one that names one variable, or one this process's
            identity model refuses.
    """
    stored = await asyncio.to_thread(_stored_definition, store, dataset_id)
    try:
        return DescribedIdentity(
            dataset_id=dataset_id,
            definition=base_definition(stored),
            identity=describe_entry(stored).identity,
        )
    except (NotDescribable, IdentityError) as exc:
        raise NotDescribed(dataset_id, _not_described_kind(stored, exc), exc) from exc


def _stored_definition(
    store: DatasetStore, dataset_id: str, *, deadline: float | None = None
) -> StoredDefinition:
    """The stored definition of `dataset_id`, read in one transaction whose connection borrow
    ends by `deadline`, a `time.monotonic` instant, or by the bound request deadline when that
    comes first (`request_deadline.bounded_deadline`)."""
    try:
        with store.transaction(deadline=bounded_deadline(deadline)) as tx:
            known: KnownDefinition = known_definition(tx, dataset_id)
    except DefinitionQuarantined as exc:
        raise DefinitionWithheld(dataset_id) from exc
    if known.stored is None:
        raise dataset_unknown(dataset_id)
    return known.stored


def _not_described_kind(stored: StoredDefinition, cause: Exception) -> NotDescribedKind:
    """The kind of the stored definition `describe` refused with `cause`: derived, a
    definition that names one variable, or another base definition the engine refuses."""
    if isinstance(cause, PinnedVariable):
        return "pinned"
    return "derived" if is_derived(stored.identity) else "engine"


def _cut(resolution: Resolution) -> bool:
    """Whether a read behind `resolution` was cut: the run timed out, or a warning marks a
    read that failed or ran past its deadline, by the rule the response cache applies
    (`is_storable`). A UN refusal counts as cut whatever the catalogue build refused. So does
    a part whose place check did not settle, which no warning marks (`_unsettled`)."""
    return any(map(_unsettled, resolution.parts)) or not is_storable(
        resolution,
        timed_out=bool(resolution.diagnostics.timed_out),
        degraded_leg=False,
        refused_at_build=frozenset(),
        skills_index_incomplete=False,
    )


def _cut_menus(resolution: Resolution) -> frozenset[Menu] | None:
    """The menus the lost reads behind `resolution` fill (`Warning.lost_menu`), None when it
    is cut without them too."""
    holders = (resolution.diagnostics, *resolution.parts)
    rest = [
        h.model_copy(update={"warnings": [w for w in h.warnings if w.lost_menu is None]})
        for h in holders
    ]
    if _cut(resolution.model_copy(update={"diagnostics": rest[0], "parts": rest[1:]})):
        return None
    return frozenset(w.lost_menu for h in holders for w in h.warnings if w.lost_menu is not None)


def _unsettled(part: Part) -> bool:
    """Whether `part` stands on a lost read (`search_unfinished`) or on the countries fallback
    one request took (`ResolvedScope.unsettled`)."""
    if isinstance(part, NoDataPart):
        spec = part.no_data.flagged_match
        unfinished = part.no_data.search_unfinished
    else:
        spec = part.spec if isinstance(part, DefinitePart) else None
        unfinished = isinstance(part, DefinitePart) and part.search_unfinished
    scope = spec.resolved.scope if spec is not None else None
    return unfinished or (scope is not None and scope.unsettled)
