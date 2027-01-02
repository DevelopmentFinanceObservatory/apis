"""The catalogue version bound to the current request, so one request reads one version.

Context variables do not cross `ThreadPoolExecutor.submit`, so work handed to a pool receives the
catalogue as an argument or runs under a copied context.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.binding.release import served_origin_key

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold

BOUND: ContextVar[Catalogue | None] = ContextVar("origin_catalogue", default=None)


class CatalogueNotBound(RuntimeError):
    """Admission was asked for with no catalogue bound to the current context."""


def bind_catalogue(catalogue: Catalogue) -> Token[Catalogue | None]:
    return BOUND.set(catalogue)


def unbind_catalogue(token: Token[Catalogue | None]) -> None:
    BOUND.reset(token)


@contextmanager
def bound_catalogue(catalogue: Catalogue) -> Generator[Catalogue]:
    token = BOUND.set(catalogue)
    try:
        yield catalogue
    finally:
        BOUND.reset(token)


def scoped_reads(allowed: frozenset[str] | None) -> AbstractContextManager[object]:
    """Narrows the bound catalogue to the provenances `allowed`, before DFO precedence. Binds
    nothing when `allowed` is `None`.
    """
    if allowed is None:
        return nullcontext()
    return bound_catalogue(current_catalogue().scoped(allowed))


def pinned_reads(allowed: frozenset[str] | None) -> AbstractContextManager[object]:
    """Binds the bound catalogue with its source scope replaced by `allowed` (no scope when `None`),
    whatever an outer `scoped_reads` narrowed it to, and with no unit filter, so a read admits
    what a Datasets mint pinning `allowed` admits. With `allowed` set and no catalogue bound it
    raises `CatalogueNotBound`.
    """
    if allowed is None and BOUND.get() is None:
        return nullcontext()
    catalogue = current_catalogue().unscoped()
    return bound_catalogue(catalogue if allowed is None else catalogue.scoped(allowed))


@contextmanager
def unit_held_reads(hold: UnitHold | None) -> Generator[UnitEmptied | None]:
    """Binds a catalogue filtered by the unit `hold` and yields the record of (`StatVar`, entity)
    pairs the filter empties. A `scoped_reads` inside keeps the filter. A `pinned_reads` or
    `unit_lifted_reads` inside drops it. Yields `None` when `hold` is `None`.
    """
    if hold is None:
        yield None
        return
    record = UnitEmptied()
    record_token = _UNIT_EMPTIED.set(record)
    try:
        with bound_catalogue(current_catalogue().holding_unit(hold)):
            yield record
    finally:
        _UNIT_EMPTIED.reset(record_token)


def unit_lifted_reads() -> AbstractContextManager[object]:
    """Drops the unit filter and keeps the source scope, so a read sees every unit the scope admits,
    as the unit menu needs.
    """
    catalogue = BOUND.get()
    if catalogue is None or catalogue.unit_hold is None:
        return nullcontext()
    return bound_catalogue(catalogue.holding_unit(None))


def current_catalogue() -> Catalogue:
    catalogue = BOUND.get()
    if catalogue is None:
        raise CatalogueNotBound(
            "no origin catalogue is bound to this context; bind one at request entry, or "
            "run pooled work under contextvars.copy_context()"
        )
    return catalogue


def current_build_id(*, default: Callable[[], str]) -> str:
    catalogue = BOUND.get()
    return default() if catalogue is None else catalogue.build_id


def current_words_build() -> str:
    """The catalogue build id and the bound release's id, which answers the DFO variables' names and
    types, so words read under one release are read again under the next. Raises
    `CatalogueNotBound` or `ReleaseNotBound` when either is unbound.
    """
    return f"{current_catalogue().build_id}@{served_origin_key()}"


def current_source_scope() -> frozenset[str] | None:
    catalogue = BOUND.get()
    return None if catalogue is None else catalogue.scope


def current_unit_hold() -> UnitHold | None:
    catalogue = BOUND.get()
    return None if catalogue is None else catalogue.unit_hold


def current_unit_hold_key() -> str | None:
    """A memo keyed on the source scope must key on this too."""
    hold = current_unit_hold()
    return None if hold is None else hold.key


class UnitEmptied:
    """The (`StatVar`, entity) pairs whose facets provenance admission kept and the unit filter then
    left with none. Reads on worker threads under a copied context add to the same record.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pairs: dict[tuple[str, str], None] = {}

    def add(self, stat_var: str, entity: str) -> None:
        with self._lock:
            self._pairs[stat_var, entity] = None

    def pairs(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._pairs)

    def entities(self, stat_vars: Iterable[str]) -> frozenset[str]:
        wanted = set(stat_vars)
        with self._lock:
            return frozenset(entity for stat_var, entity in self._pairs if stat_var in wanted)


_UNIT_EMPTIED: ContextVar[UnitEmptied | None] = ContextVar(
    "origin_catalogue_unit_emptied", default=None
)


def note_unit_emptied(stat_var: str, entity: str) -> None:
    record = _UNIT_EMPTIED.get()
    if record is not None:
        record.add(stat_var, entity)


def unit_emptied_record() -> UnitEmptied | None:
    return _UNIT_EMPTIED.get()


@dataclass(frozen=True, slots=True)
class UnReadFailure:
    """A UN observation read that failed inside a read also naming our variables, which served its
    other part.
    """

    variables: tuple[str, ...]
    places: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class UnUnserved:
    places: tuple[str, ...] = ()
    failures: tuple[UnReadFailure, ...] = ()


class UnBlockedPlaces:
    """The places UN observation reads named that the UN front door refuses, and the reads that
    failed while the rest of their read served. Reads on worker threads under a copied context
    add to the same record.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._places: dict[str, None] = {}
        self._failures: list[UnReadFailure] = []

    def add(self, places: Iterable[str]) -> None:
        with self._lock:
            self._places.update(dict.fromkeys(places))

    def add_failure(self, failure: UnReadFailure) -> None:
        with self._lock:
            self._failures.append(failure)

    def places(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._places)

    def failures(self) -> tuple[UnReadFailure, ...]:
        with self._lock:
            return tuple(self._failures)

    def snapshot(self) -> UnUnserved:
        with self._lock:
            return UnUnserved(places=tuple(self._places), failures=tuple(self._failures))

    def merge(self, unserved: UnUnserved) -> None:
        with self._lock:
            self._places.update(dict.fromkeys(unserved.places))
            self._failures.extend(
                failure for failure in unserved.failures if failure not in self._failures
            )


_UN_BLOCKED: ContextVar[UnBlockedPlaces | None] = ContextVar(
    "origin_catalogue_un_blocked_places", default=None
)


@contextmanager
def recording_un_blocked_places() -> Generator[UnBlockedPlaces]:
    record = UnBlockedPlaces()
    token = _UN_BLOCKED.set(record)
    try:
        yield record
    finally:
        _UN_BLOCKED.reset(token)


def un_unavailability_record() -> UnBlockedPlaces | None:
    return _UN_BLOCKED.get()


def record_un_read_failure(
    exc: BaseException,
    *,
    variables: Iterable[str],
    places: Iterable[str],
    alongside_ours: bool,
) -> bool:
    """Records a failed UN observation read so the caller can read the UN part as empty and still
    serve our variables. Returns `False`, and the caller must raise, when no record is bound or
    nothing of ours was read alongside (`alongside_ours`).
    """
    record = _UN_BLOCKED.get()
    if not alongside_ours or record is None:
        return False
    record.add_failure(
        UnReadFailure(variables=tuple(variables), places=tuple(places), detail=str(exc))
    )
    return True


def note_un_blocked_places(places: Iterable[str]) -> None:
    """Nothing records outside `recording_un_blocked_places`, because only a caller that reports
    refused places binds a record.
    """
    record = _UN_BLOCKED.get()
    if record is not None:
        record.add(places)


def note_un_unserved(unserved: UnUnserved) -> None:
    record = _UN_BLOCKED.get()
    if record is not None:
        record.merge(unserved)


__all__ = [
    "CatalogueNotBound",
    "UnBlockedPlaces",
    "UnReadFailure",
    "UnUnserved",
    "UnitEmptied",
    "bind_catalogue",
    "bound_catalogue",
    "current_build_id",
    "current_catalogue",
    "current_source_scope",
    "current_unit_hold",
    "current_unit_hold_key",
    "current_words_build",
    "note_un_blocked_places",
    "note_un_unserved",
    "note_unit_emptied",
    "recording_un_blocked_places",
    "un_unavailability_record",
    "unbind_catalogue",
    "unit_emptied_record",
    "unit_held_reads",
    "unit_lifted_reads",
]
