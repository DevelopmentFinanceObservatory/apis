"""The described part of a stored dataset, shared by the routes that read one.

The describe reads the stored identity and calls no model. Parts are cached per instance
(`DescribedParts`), and requests asking for the same entry at once share one describe. It reads the
stored definition's definition plan, as a build does, so that the preview and its counts read only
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
"""At option coverage a part is tens of kilobytes of models, so 256 entries are a few megabytes."""


@dataclass(frozen=True, slots=True)
class DescribedPart:
    """One dataset's described part, the one-part `resolution` an answer projects, and its
    `definition`.

    `definition` is `None` for a spec1 definition the importer reads. `cut` is true when a read
    behind the part was cut or failed, so it may lack options or counts. `cut_menus` names the only
    menus the lost reads fill, and is None when they may touch more.
    """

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
        return self.cut and (self.cut_menus is None or menu in self.cut_menus)


class DefinitionWithheld(ProblemError):
    """`not_found` for a quarantined definition, one of two definitions that hash to the same id."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__("not_found", detail=f"The definition of {dataset_id} is withheld.")
        self.dataset_id = dataset_id


type NotDescribedKind = Literal["derived", "pinned", "engine"]


class NotDescribed(Exception):
    """A stored dataset `describe` cannot state, with the `kind` that stops it."""

    def __init__(self, dataset_id: str, kind: NotDescribedKind, cause: Exception) -> None:
        super().__init__(f"{dataset_id} cannot be described ({kind})")
        self.dataset_id = dataset_id
        self.kind: NotDescribedKind = kind
        self.cause = cause


type _Key = tuple[str, str, int, str, str, bool, bool]

_SERVING_FLAGS = ((True, True), (True, False), (False, True), (False, False))


def _asked(stamp: str, stored: StoredDefinition, *, release: str) -> tuple[str, str, int, str, str]:
    return (stamp, release, current_year(), stored.spec_id, stored.identity_digest)


class DescribedParts:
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
        """The fullest kept entry that has all the ask reads.

        An entry read for an answer without coverage lacks the unit and method menus, so it serves
        no other ask with `menus`.
        """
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
        """What the describe of `key` ends with: the running one, or `run` started now.

        The run is a separate task, so a cancelled or timed-out request leaves only its wait, and
        `run` binds its deadline. A route 4 answer that starts it keeps its permit until it ends
        (`executor.hold_thread`).
        """
        task, until = self._running.get(key, (None, 0.0))
        if task is None or time.monotonic() >= until:
            task = asyncio.create_task(run())
            self._running[key] = (task, joinable_until)
            hold_thread(task)
            task.add_done_callback(functools.partial(self._ended, key))
        return await asyncio.shield(task)

    def _ended(self, key: _Key, task: asyncio.Task[DescribedPart]) -> None:
        """Also reads the task's error, which no request may be waiting for."""
        if self._running.get(key, (None, 0.0))[0] is task:
            del self._running[key]
        if not task.cancelled():
            task.exception()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


JOIN_S = 10.0
"""A request joins a describe only this far into its budget, so that it gives up little reading
time. Longer than a broad dataset's describe, about 4 s on one CPU.
"""

PARTS = DescribedParts()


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

    Call inside `bound_search_deps`. The lookup runs before the cache read, so that a moved or
    quarantined id is refused, and its transaction closes before the engine runs. `named` keeps the
    stored definition, which route 4 writes before it names the id.

    Raises `DatasetMoved`, `ProblemError` (`dataset_unknown`, or `not_found` for a quarantined
    definition), `NotDescribed`, `TimeoutError` and `MintedQueryMismatch` (the engine read another
    member query than the stored definition's).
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
    dataset_id: str
    definition: Mapping[str, Any] | None
    identity: BaseIdentity


async def described_identity(dataset_id: str, *, store: DatasetStore) -> DescribedIdentity:
    """The stored identity and public definition of `dataset_id`, without an engine run.

    Raises `DatasetMoved`, `ProblemError` as `described_part` does for the lookup, and
    `NotDescribed`.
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
    try:
        with store.transaction(deadline=bounded_deadline(deadline)) as tx:
            known: KnownDefinition = known_definition(tx, dataset_id)
    except DefinitionQuarantined as exc:
        raise DefinitionWithheld(dataset_id) from exc
    if known.stored is None:
        raise dataset_unknown(dataset_id)
    return known.stored


def _not_described_kind(stored: StoredDefinition, cause: Exception) -> NotDescribedKind:
    if isinstance(cause, PinnedVariable):
        return "pinned"
    return "derived" if is_derived(stored.identity) else "engine"


def _cut(resolution: Resolution) -> bool:
    """Whether a read behind `resolution` was cut, so the part must not be cached.

    A UN refusal counts as cut whatever the catalogue build refused, and so does a part whose place
    check did not settle, which no warning marks.
    """
    return any(map(_unsettled, resolution.parts)) or not is_storable(
        resolution,
        timed_out=bool(resolution.diagnostics.timed_out),
        degraded_leg=False,
        refused_at_build=frozenset(),
        skills_index_incomplete=False,
    )


def _cut_menus(resolution: Resolution) -> frozenset[Menu] | None:
    holders = (resolution.diagnostics, *resolution.parts)
    rest = [
        h.model_copy(update={"warnings": [w for w in h.warnings if w.lost_menu is None]})
        for h in holders
    ]
    if _cut(resolution.model_copy(update={"diagnostics": rest[0], "parts": rest[1:]})):
        return None
    return frozenset(w.lost_menu for h in holders for w in h.warnings if w.lost_menu is not None)


def _unsettled(part: Part) -> bool:
    if isinstance(part, NoDataPart):
        spec = part.no_data.flagged_match
        unfinished = part.no_data.search_unfinished
    else:
        spec = part.spec if isinstance(part, DefinitePart) else None
        unfinished = isinstance(part, DefinitePart) and part.search_unfinished
    scope = spec.resolved.scope if spec is not None else None
    return unfinished or (scope is not None and scope.unsettled)
