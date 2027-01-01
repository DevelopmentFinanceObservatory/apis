"""Builds the base variable table, withheld variable set and topic table from the graph.

No arc leads from a provenance to its variables, so two passes over observations at scan places find
them: pass 1 lists each place's variables, pass 2 reads their facets. A variable with facets only
under other non-DFO provenances is withheld. Topics are walked as search walks them, with admission
applied at load.

Cloud Run answers a response over 32 MiB with an empty 500, so batches split on a 5xx, timeout or
byte cap down to one item. A read that still fails raises `EnumerationError` and nothing is
published.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Final, Protocol

from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.observations import whole_observations
from dfo_data_tools.datacommons.graph.wire.records import (
    SubjectPage,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseTables,
    BaseVariable,
    ProvenanceRow,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.origin_catalogue.tables.registry import Registry
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import (
    TOPIC_EXPAND_MAX_DEPTH,
    ArcsReader,
    walk_topics,
)
from dfo_data_tools.platform.publication.jobs import emit

OBSERVATION_PATH: Final[str] = "/v2/observation"

RESPONSE_CAP_BYTES: Final[int] = 32 * 1024 * 1024
"""A larger response arrives as an empty 500."""

AGGREGATE_PLACE_TYPES: Final[tuple[str, ...]] = (
    "Continent",
    "UNGeoRegion",
    "ContinentalUnion",
    "GeoRegion",
)
_EARTH: Final[str] = "Earth"
MAX_SUBJECTS: Final[int] = 100_000
"""A listing longer than this fails the build."""


class EnumerationError(Exception):
    """A graph read failed, a listing was truncated, or the build deadline passed."""


class EnumerationGraph(ArcsReader, Protocol):
    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]: ...

    def node_subjects(
        self, dcid: str, *, property: str, max_results: int, deadline: float | None = None
    ) -> SubjectPage: ...

    def post_capped_bytes(
        self, path: str, payload: dict, *, max_bytes: int | None, deadline: float | None = None
    ) -> dict: ...


@dataclass(frozen=True, slots=True)
class EnumerationSettings:
    """`concurrency` bounds requests in flight per pass. The per-request sizes keep responses under
    Cloud Run's limit. `retry_backoff_seconds[i]` follows attempt `i + 1`.
    """

    concurrency: int = 16
    places_per_request: int = 10
    variables_per_request: int = 5_000
    max_attempts: int = 3
    retry_backoff_seconds: tuple[float, ...] = (1.0, 4.0)
    topic_max_depth: int = TOPIC_EXPAND_MAX_DEPTH

    def __post_init__(self) -> None:
        for name in (
            "concurrency",
            "places_per_request",
            "variables_per_request",
            "max_attempts",
            "topic_max_depth",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)!r}")
        if not self.retry_backoff_seconds or min(self.retry_backoff_seconds) < 0:
            raise ValueError(
                f"retry_backoff_seconds must be non-empty and non-negative, got "
                f"{self.retry_backoff_seconds!r}"
            )


@dataclass(frozen=True, slots=True)
class PassStats:
    requests: int
    splits: int
    pairs: int
    seconds: float


@dataclass(frozen=True, slots=True)
class EnumerationStats:
    """`candidate_places` were read in pass 1 and `scan_places` survived it."""

    candidate_places: int
    scan_places: int
    base_variables: int
    withheld_variables: int
    topics: int
    pass1: PassStats
    pass2: PassStats
    topic_roots: int
    topic_seconds: float


def build_base_tables(
    *,
    graph: EnumerationGraph,
    registry: Registry,
    admitted_base_provenances: Mapping[str, ProvenanceRow],
    dfo_provenances: frozenset[str],
    settings: EnumerationSettings | None = None,
    deadline: float | None = None,
) -> BaseTables:
    """Warns on `series_exclusions` pairs no scan place has data for, since a misspelt id excludes
    nothing.

    DFO's facets neither admit nor withhold a variable. `deadline` is absolute `time.monotonic()`.
    Raises `EnumerationError`, and `ValueError` for an empty or non-base provenance set.
    """
    run = _Run(graph=graph, settings=settings or EnumerationSettings(), deadline=deadline)
    admitted = _admitted_ids(admitted_base_provenances)
    candidates, always = _candidate_places(run, registry)

    started = time.monotonic()
    variables_at = run.pass1(candidates)
    pass1 = run.close_pass(started, pairs=sum(len(v) for v in variables_at.values()))
    scan_places = tuple(p for p in candidates if p in always or variables_at.get(p))

    started = time.monotonic()
    excluded = registry.excluded_series()
    base_variables, provenance_places, withheld_variables, excluded_held = run.pass2(
        scan_places,
        variables_at,
        admitted=admitted,
        dfo=dfo_provenances,
        excluded=excluded,
    )
    pass2 = run.close_pass(started, pairs=sum(len(variables_at.get(p, ())) for p in scan_places))
    del variables_at

    started = time.monotonic()
    roots, topics = _topic_table(run)
    stats = EnumerationStats(
        candidate_places=len(candidates),
        scan_places=len(scan_places),
        base_variables=len(base_variables),
        withheld_variables=len(withheld_variables),
        topics=len(topics),
        pass1=pass1,
        pass2=pass2,
        topic_roots=roots,
        topic_seconds=time.monotonic() - started,
    )
    emit("origin_catalogue_enumerated", **asdict(stats))
    not_held = {
        (variable, provenance) for variable, held in excluded.items() for provenance in held
    } - excluded_held
    if not_held:
        emit(
            "origin_catalogue_excluded_series_not_held",
            severity="WARNING",
            series=[
                {"series": variable, "provenance": provenance}
                for variable, provenance in sorted(not_held)
            ],
        )
    return BaseTables(
        base_variables=base_variables,
        provenance_places=provenance_places,
        withheld_variables=withheld_variables,
        topics=topics,
        scan_places=scan_places,
        scan_levels=registry.scan_levels(),
    )


def _admitted_ids(provenances: Mapping[str, ProvenanceRow]) -> frozenset[str]:
    """Refuses an empty set, which would withhold every variable with data, and a non-base row."""
    if not provenances:
        raise ValueError("no admitted base provenances; pass 2 would withhold every variable")
    for provenance_id, row in provenances.items():
        if row.data_commons != BASE:
            raise ValueError(f"provenance {provenance_id!r} is {row.data_commons.id}, not base")
    return frozenset(provenances)


def _candidate_places(run: _Run, registry: Registry) -> tuple[tuple[str, ...], frozenset[str]]:
    """In bit order: Earth, countries, then the rest by dcid, plus the places kept whatever pass 1
    finds.
    """
    countries = run.child_places(_EARTH, "Country")
    always = frozenset({_EARTH, *countries})
    others: set[str] = set()
    for place_type in AGGREGATE_PLACE_TYPES:
        others.update(run.places_of_type(place_type))
    levels = {level for entry in registry.base if (level := entry.scan_level) is not None}
    for level in sorted(levels, key=lambda lv: (lv.place_type, lv.within or "")):
        if level.within is None:
            others.update(run.places_of_type(level.place_type))
        else:
            others.update(run.child_places(level.within, level.place_type))
    ordered = (_EARTH, *sorted(set(countries) - {_EARTH}), *sorted(others - always))
    return ordered, always


def _topic_table(run: _Run) -> tuple[int, dict[str, tuple[str, ...]]]:
    roots = sorted(set(run.places_of_type("Topic")))
    run.check_deadline()
    try:
        walked = walk_topics(
            roots,
            graph=run.graph,
            max_depth=run.settings.topic_max_depth,
            max_members=None,
        )
    except GraphReadError as exc:
        raise EnumerationError(f"topic walk failed: {exc}") from exc
    run.check_deadline()
    return len(roots), {topic: tuple(leaves) for topic, leaves in walked.items() if leaves}


type _Facets = tuple[set[str], bool, set[str]]
"""One variable's facets at one place: admitted provenances less excluded ones, whether any is under
another non-DFO provenance, and the excluded ones.
"""


class _SplitBatch(Exception):
    """A multi-item read failed in a way a smaller read may not."""


@dataclass
class _Run:
    graph: EnumerationGraph
    settings: EnumerationSettings
    deadline: float | None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _requests: int = 0
    _splits: int = 0

    def check_deadline(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise EnumerationError("the catalogue build passed its deadline")

    def close_pass(self, started: float, *, pairs: int) -> PassStats:
        with self._lock:
            stats = PassStats(
                requests=self._requests,
                splits=self._splits,
                pairs=pairs,
                seconds=time.monotonic() - started,
            )
            self._requests = self._splits = 0
        return stats

    def child_places(self, parent: str, place_type: str) -> list[str]:
        try:
            return self.graph.child_places_batch([parent], place_type, deadline=self.deadline)[
                parent
            ]
        except GraphReadError as exc:
            raise EnumerationError(f"listing {place_type} in {parent!r} failed: {exc}") from exc

    def places_of_type(self, place_type: str) -> tuple[str, ...]:
        try:
            page = self.graph.node_subjects(
                place_type, property="typeOf", max_results=MAX_SUBJECTS, deadline=self.deadline
            )
        except GraphReadError as exc:
            raise EnumerationError(f"listing {place_type!r} instances failed: {exc}") from exc
        if page.truncated:
            raise EnumerationError(f"{place_type!r} has more than {MAX_SUBJECTS} instances")
        return page.dcids

    def pass1(self, places: Sequence[str]) -> dict[str, list[str]]:
        """Strings are shared across places."""
        canonical: dict[str, str] = {}
        variables_at: dict[str, list[str]] = {}
        groups = _chunks(places, self.settings.places_per_request)
        for reads in self._run_all(groups, lambda group: self._split_reads(group, self._pass1)):
            for found in reads:
                for place, variables in found.items():
                    variables_at[place] = sorted(canonical.setdefault(v, v) for v in variables)
        return variables_at

    def _pass1(self, places: Sequence[str]) -> dict[str, list[str]]:
        body = self._read(
            {"select": ["variable", "entity"], "entity": {"dcids": list(places)}},
            splittable=len(places) > 1,
        )
        found: dict[str, list[str]] = {place: [] for place in places}
        for variable, entry in body["byVariable"].items():
            for place in entry.get("byEntity", {}):
                if place in found:
                    found[place].append(variable)
        return found

    def pass2(
        self,
        scan_places: Sequence[str],
        variables_at: Mapping[str, Sequence[str]],
        *,
        admitted: frozenset[str],
        dfo: frozenset[str],
        excluded: Mapping[str, frozenset[str]],
    ) -> tuple[dict[str, BaseVariable], dict[str, int], frozenset[str], frozenset[tuple[str, str]]]:
        size = self.settings.variables_per_request
        tasks = [
            (bit, place, variables[i : i + size])
            for bit, place in enumerate(scan_places)
            if (variables := variables_at.get(place))
            for i in range(0, len(variables), size)
        ]
        provenances: dict[str, set[str]] = {}
        places: dict[str, int] = {}
        provenance_places: dict[str, int] = {}
        unadmitted: set[str] = set()
        excluded_held: set[tuple[str, str]] = set()

        def read(task: tuple[int, str, Sequence[str]]) -> tuple[int, dict[str, _Facets]]:
            bit, place, variables = task
            merged: dict[str, _Facets] = {}
            for found in self._split_reads(
                variables,
                lambda chunk: self._pass2(
                    place, chunk, admitted=admitted, dfo=dfo, excluded=excluded
                ),
            ):
                merged.update(found)
            return bit, merged

        for bit, found in self._run_all(tasks, read):
            for variable, (held, other, refused) in found.items():
                excluded_held.update((variable, provenance) for provenance in refused)
                if other:
                    unadmitted.add(variable)
                if held:
                    provenances.setdefault(variable, set()).update(held)
                    places[variable] = places.get(variable, 0) | (1 << bit)
                    for provenance in held:
                        provenance_places[provenance] = provenance_places.get(provenance, 0) | (
                            1 << bit
                        )
        canonical_lists: dict[tuple[str, ...], tuple[str, ...]] = {}
        table = {
            variable: BaseVariable(
                provenances=canonical_lists.setdefault(key := tuple(sorted(held)), key),
                places=places[variable],
            )
            for variable, held in sorted(provenances.items())
        }
        return (
            table,
            dict(sorted(provenance_places.items())),
            frozenset(unadmitted.difference(table)),
            frozenset(excluded_held),
        )

    def _pass2(
        self,
        place: str,
        variables: Sequence[str],
        *,
        admitted: frozenset[str],
        dfo: frozenset[str],
        excluded: Mapping[str, frozenset[str]],
    ) -> dict[str, _Facets]:
        body = self._read(
            {
                "select": ["variable", "entity", "facet"],
                "variable": {"dcids": list(variables)},
                "entity": {"dcids": [place]},
            },
            splittable=len(variables) > 1,
        )
        facets = body.get("facets", {})
        found: dict[str, _Facets] = {}
        for variable, entry in body["byVariable"].items():
            ordered = entry.get("byEntity", {}).get(place, {}).get("orderedFacets", [])
            present = {
                provenance
                for block in ordered
                if (provenance := facets.get(block.get("facetId"), {}).get("provenanceId"))
            }
            if present:
                refused = present & excluded.get(variable, frozenset())
                held = (present & admitted) - refused
                found[variable] = (held, not present <= held | dfo, refused)
        return found

    def _split_reads[T](self, items: Sequence[str], read: Callable[[Sequence[str]], T]) -> list[T]:
        try:
            return [read(items)]
        except _SplitBatch:
            with self._lock:
                self._splits += 1
            mid = len(items) // 2
            return self._split_reads(items[:mid], read) + self._split_reads(items[mid:], read)

    def _read(self, payload: dict, *, splittable: bool) -> dict:
        """A 5xx, timeout or byte cap on a splittable read raises `_SplitBatch`, as a smaller read
        may succeed. Transport errors, malformed replies, 429s and a single item's 5xx or timeout
        are retried. Anything else, or no attempts left, raises `EnumerationError`.
        """
        backoff = self.settings.retry_backoff_seconds
        attempt = 0
        while True:
            attempt += 1
            self.check_deadline()
            with self._lock:
                self._requests += 1
            try:
                body = self.graph.post_capped_bytes(
                    OBSERVATION_PATH, payload, max_bytes=RESPONSE_CAP_BYTES, deadline=self.deadline
                )
                variables = payload.get("variable", {}).get("dcids", ())
                return whole_observations(body, variables, error=GraphReadError)
            except GraphCapExceededError as exc:
                if splittable:
                    raise _SplitBatch from exc
                raise EnumerationError(f"one item's observation read exceeds {exc}") from exc
            except GraphReadError as exc:
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    raise EnumerationError("the catalogue build passed its deadline") from exc
                status = exc.upstream_status
                server_error = status is not None and status >= 500
                timed_out = isinstance(exc, GraphDeadlineExceededError)
                if (server_error or timed_out) and splittable:
                    raise _SplitBatch from exc
                if not (status is None or server_error or status == 429):
                    raise EnumerationError(f"observation read refused: {exc}") from exc
                if attempt >= self.settings.max_attempts:
                    raise EnumerationError(
                        f"observation read failed {attempt} times: {exc}"
                    ) from exc
                pause = backoff[min(attempt - 1, len(backoff) - 1)]
                if self.deadline is not None and time.monotonic() + pause >= self.deadline:
                    raise EnumerationError("the catalogue build passed its deadline") from exc
                time.sleep(pause)

    def _run_all[T, R](self, tasks: Sequence[T], fn: Callable[[T], R]) -> Iterator[R]:
        """The first failure cancels what has not started and is raised once running tasks end."""
        executor = ThreadPoolExecutor(max_workers=self.settings.concurrency)
        try:
            for future in as_completed([executor.submit(fn, task) for task in tasks]):
                yield future.result()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)


def _chunks(items: Sequence[str], size: int) -> list[Sequence[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


__all__ = [
    "AGGREGATE_PLACE_TYPES",
    "OBSERVATION_PATH",
    "RESPONSE_CAP_BYTES",
    "EnumerationError",
    "EnumerationGraph",
    "EnumerationSettings",
    "EnumerationStats",
    "PassStats",
    "build_base_tables",
]
