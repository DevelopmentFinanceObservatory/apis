"""Each variable's facets at its default place scope, and the default a request naming nothing gets.

A profile is read the way a mint that binds no place, years or facet reads, so a card that reports
it cannot disagree with that mint. A variable that cannot be profiled is never cached.
"""

from __future__ import annotations

import contextvars
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import BrokenExecutor, CancelledError, Executor
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, Protocol

from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.sdmx.errors import SdmxClientError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.source_facts.member_folds import dataset_policies
from dfo_data_tools.materialise.facets.candidates import (
    FACET_AXES,
    BreadthUnread,
    MemberProbe,
    PlaceAdmission,
    SeriesCounts,
    coverage_probe,
    read_as_datasets,
)
from dfo_data_tools.materialise.facets.facets import (
    subject_probe,
)
from dfo_data_tools.materialise.facets.group_facets import group_served
from dfo_data_tools.materialise.reads.default_presence import (
    MAX_EVERY_PLACE,
    read_default_presence,
)
from dfo_data_tools.materialise.reads.place_scope import (
    AvailabilityReader,
    PresenceReader,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache

if TYPE_CHECKING:
    # Keep coverage annotation-only. Importing its modules adds NumPy to the pure install.
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)

_STAT_VAR_REF_PREFIX = "dcid:"

FLIGHT_TIMEOUT_S = 5.0
"""Queue time included."""

MAX_BYTES = 2 * 1024 * 1024
PAIRS_PER_READ = 1_000
"""Keeps one facet read well under `MAX_BYTES`, even for the widest default scopes."""

CHUNK_READS = -(-MAX_EVERY_PLACE // PAIRS_PER_READ)
"""One flight's reads run side by side, so `FLIGHT_TIMEOUT_S` covers about one read's latency."""

PROFILE_CACHE_MAXSIZE = 64
"""Bounds memory: an entry grows with its facets times its places."""


_TIMEOUTS = (TimeoutError, GraphDeadlineExceededError)
_FAILURES = (
    GraphReadError,
    GraphCapExceededError,
    SdmxClientError,
    BrokenExecutor,
    CancelledError,
)


class ProfileGraphReader(PresenceReader, Protocol):
    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None: ...

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]: ...


@dataclass(frozen=True, slots=True)
class FacetProfile:
    """One variable's facets where a request naming nothing reads it.

    `breadth` counts the places, or provider and recipient pairs, with a point in any year.
    `places_by_facet` is empty for a role-bearing variable. `countries_fallback` is true when the
    scope is countries only because availability failed or listed too many places.
    """

    stat_var: str
    candidates: tuple[Facet, ...]
    breadth: Mapping[str, int]
    default: tuple[Facet, ...]
    places_by_facet: Mapping[str, frozenset[str]]
    places: tuple[str, ...] = ()
    countries_fallback: bool = False


class ProfileGap(StrEnum):
    """Why a variable has no profile. Leave this outcome uncached and try again on
    the next read."""

    TIMEOUT = "timeout"
    FAILED = "failed"
    """A later read can answer."""
    DEFECT = "defect"
    """A later read meets it again."""
    UNSETTLED_SCOPE = "unsettled_scope"
    """The scope fell back to countries for that read only."""


@dataclass(frozen=True, slots=True)
class ProfileUnavailable:
    stat_var: str
    gap: ProfileGap


type ProfileOutcome = FacetProfile | ProfileUnavailable


def read_facet_profiles(
    stat_vars: Iterable[str],
    *,
    graph: ProfileGraphReader,
    availability: AvailabilityReader,
    coverage: CoverageIndex,
    max_bytes: int,
    deadline: float | None,
    reads: Executor | None = None,
) -> dict[str, ProfileOutcome]:
    """Each of `stat_vars`' outcome, keyed by bare dcid, read under the bound catalogue.

    A variable whose scope is unsettled or whose probe or election fails is unavailable alone.
    Errors of the reads shared by subject-only variables propagate.
    """
    bare = list(dict.fromkeys(sv.removeprefix(_STAT_VAR_REF_PREFIX) for sv in stat_vars))
    outcomes: dict[str, ProfileOutcome] = {
        sv: _isolated(
            sv,
            lambda sv=sv: coverage_probe(stat_var=sv, bound={}, coverage=coverage),
            graph=graph,
        )
        for sv in bare
        if sv in coverage.role_names
    }
    subject_only = [sv for sv in bare if sv not in outcomes]
    if not subject_only:
        return outcomes

    presence = read_default_presence(
        graph=graph,
        availability=availability,
        stat_vars=subject_only,
        consulted=subject_only,
        deadline=deadline,
        settle=True,
    )
    settled = [sv for sv in subject_only if sv not in presence.unsettled]
    outcomes.update(
        (sv, ProfileUnavailable(stat_var=sv, gap=ProfileGap.UNSETTLED_SCOPE))
        for sv in subject_only
        if sv in presence.unsettled
    )
    by_stat_var = _read_facets(
        settled,
        presence.facet_entities(settled),
        graph=graph,
        max_bytes=max_bytes,
        deadline=deadline,
        reads=reads,
    )
    for sv in settled:
        scope = presence.scope(sv)
        outcomes[sv] = _isolated(
            sv,
            lambda sv=sv, scope=scope: subject_probe(by_stat_var.get(sv, {}), scope.places),
            graph=graph,
            places=scope.places,
            countries_fallback=not scope.every_place,
        )
    return outcomes


def _read_facets(
    stat_vars: Sequence[str],
    places: Sequence[str],
    *,
    graph: ProfileGraphReader,
    max_bytes: int,
    deadline: float | None,
    reads: Executor | None,
) -> dict[str, dict[str, list[Facet]]]:
    """Chunked facet reads. A chunk past the byte cap is read again in halves, places first, so only
    one variable at one place past `max_bytes` raises `GraphCapExceededError`.
    """
    if not stat_vars or not places:
        return {}
    size = max(1, PAIRS_PER_READ // len(stat_vars))
    chunks = [places[start : start + size] for start in range(0, len(places), size)]
    read = partial(_read_chunk, stat_vars, graph=graph, max_bytes=max_bytes, deadline=deadline)
    by_stat_var: dict[str, dict[str, list[Facet]]] = {}
    if reads is None or len(chunks) == 1:
        for chunk in chunks:
            _merge_facets(by_stat_var, read(chunk))
        return by_stat_var
    futures = [submit_with_context(reads, read, chunk) for chunk in chunks]
    try:
        for future in futures:
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            _merge_facets(by_stat_var, future.result(timeout=wait))
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    return by_stat_var


def _read_chunk(
    stat_vars: Sequence[str],
    places: Sequence[str],
    *,
    graph: ProfileGraphReader,
    max_bytes: int,
    deadline: float | None,
) -> dict[str, dict[str, list[Facet]]]:
    try:
        return graph.observation_facets_batch_many(
            stat_vars=stat_vars, entities=places, deadline=deadline, max_bytes=max_bytes
        )
    except GraphCapExceededError:
        if len(places) == 1 and len(stat_vars) == 1:
            raise
    logger.warning(
        "facet profile read of %d variables at %d places passed the byte cap; reading halves",
        len(stat_vars),
        len(places),
    )
    found: dict[str, dict[str, list[Facet]]] = {}
    read = partial(_read_chunk, graph=graph, max_bytes=max_bytes, deadline=deadline)
    if len(places) > 1:
        half = len(places) // 2
        _merge_facets(found, read(stat_vars, places[:half]))
        _merge_facets(found, read(stat_vars, places[half:]))
    else:
        half = len(stat_vars) // 2
        _merge_facets(found, read(stat_vars[:half], places))
        _merge_facets(found, read(stat_vars[half:], places))
    return found


def _merge_facets(
    into: dict[str, dict[str, list[Facet]]], read: Mapping[str, Mapping[str, list[Facet]]]
) -> None:
    for stat_var, by_place in read.items():
        into.setdefault(stat_var, {}).update(by_place)


def _isolated(
    stat_var: str,
    probe: Callable[[], MemberProbe],
    *,
    graph: ProfileGraphReader,
    places: tuple[str, ...] = (),
    countries_fallback: bool = False,
) -> ProfileOutcome:
    """Keeps one variable's fault from failing its siblings."""
    try:
        return stat_var_profile(
            stat_var,
            probe(),
            policies=dataset_policies(
                {
                    axis: graph.default_facet_policy(stat_var=stat_var, axis=axis)
                    for axis in FACET_AXES
                }
            ),
            places=places,
            countries_fallback=countries_fallback,
        )
    except _TIMEOUTS:
        logger.warning("facet profile of %s timed out", stat_var, exc_info=True)
        return ProfileUnavailable(stat_var=stat_var, gap=ProfileGap.TIMEOUT)
    except _FAILURES:
        logger.warning("facet profile of %s failed to read", stat_var, exc_info=True)
        return ProfileUnavailable(stat_var=stat_var, gap=ProfileGap.FAILED)
    except Exception:
        logger.exception("facet profile of %s raised a defect", stat_var)
        return ProfileUnavailable(stat_var=stat_var, gap=ProfileGap.DEFECT)


def stat_var_profile(
    stat_var: str,
    probe: MemberProbe,
    *,
    policies: Mapping[str, FacetDefaultPolicy | None],
    places: tuple[str, ...] = (),
    countries_fallback: bool = False,
) -> FacetProfile:
    probe = replace(probe, candidates=tuple(read_as_datasets(probe.candidates)))
    breadth = probe.breadth_in(None) or {}
    admission = probe.admission
    return FacetProfile(
        stat_var=stat_var,
        candidates=probe.candidates,
        breadth=dict(breadth),
        default=group_served({stat_var: probe}, window=None, policies=policies)[stat_var],
        places_by_facet=admission.places_by_facet if isinstance(admission, PlaceAdmission) else {},
        places=places,
        countries_fallback=countries_fallback,
    )


class ProfileKey(NamedTuple):
    """The cache adds the graph generation."""

    stat_var: str
    catalogue_build: str
    coverage_key: str
    source_scope: frozenset[str] | None
    unit_hold: str | None = None


class FacetProfileCache:
    """Profiles behind a single-flight cache.

    No caller may run on `executor`. Only flights submit to `reads`, so it bounds the facet reads of
    every flight together.
    """

    def __init__(
        self,
        *,
        graph: ProfileGraphReader,
        availability: AvailabilityReader,
        executor: Executor,
        reads: Executor,
        generation: GenerationProvider,
        flight_timeout_s: float,
        maxsize: int,
        max_bytes: int,
    ) -> None:
        self._graph = graph
        self._availability = availability
        self._max_bytes = max_bytes
        self._reads = reads
        self._cache: SingleFlightCache[ProfileKey, ProfileOutcome] = SingleFlightCache(
            maxsize=maxsize,
            flight_timeout_s=flight_timeout_s,
            executor=executor,
            generation=generation,
        )

    def profiles(
        self,
        stat_vars: Iterable[str],
        *,
        catalogue: Catalogue,
        coverage: CoverageSnapshot,
        deadline: float | None,
    ) -> dict[str, ProfileOutcome]:
        """Each variable's cached profile, else a read in a flight shared with callers of the same
        key.

        A variable without a profile is `ProfileUnavailable` and not stored. Other flight errors
        propagate. Raises `ReleaseNotBound` with no release bound.
        """
        keys, fetch = self._flight(stat_vars, catalogue=catalogue, coverage=coverage)
        found = self._cache.get_or_fetch_many(
            keys,
            fetch,
            deadline=deadline,
            is_cacheable=_is_profile,
            flight_per_key=True,
            on_error=_failed,
        )
        return {key.stat_var: found[key] for key in keys}

    async def aprofiles(
        self,
        stat_vars: Iterable[str],
        *,
        catalogue: Catalogue,
        coverage: CoverageSnapshot,
        deadline: float | None,
    ) -> dict[str, ProfileOutcome]:
        keys, fetch = self._flight(stat_vars, catalogue=catalogue, coverage=coverage)
        found = await self._cache.aget_or_fetch_many(
            keys,
            fetch,
            deadline=deadline,
            is_cacheable=_is_profile,
            flight_per_key=True,
            on_error=_failed,
        )
        return {key.stat_var: found[key] for key in keys}

    def _flight(
        self, stat_vars: Iterable[str], *, catalogue: Catalogue, coverage: CoverageSnapshot
    ) -> tuple[
        list[ProfileKey], Callable[[list[ProfileKey], float], dict[ProfileKey, ProfileOutcome]]
    ]:
        keys = [
            ProfileKey(
                stat_var=sv,
                catalogue_build=catalogue.build_id,
                coverage_key=coverage.cache_key,
                source_scope=catalogue.scope,
                unit_hold=None if catalogue.unit_hold is None else catalogue.unit_hold.key,
            )
            for sv in dict.fromkeys(sv.removeprefix(_STAT_VAR_REF_PREFIX) for sv in stat_vars)
        ]
        release = current_release()

        def fetch(
            missing: list[ProfileKey], flight_deadline: float
        ) -> dict[ProfileKey, ProfileOutcome]:
            # The flight serves every caller, so it runs in an empty context: it writes into no
            # request's records, and a failed UN part fails the flight rather than reading as empty.
            def read() -> dict[str, ProfileOutcome]:
                with (
                    bound_catalogue(catalogue),
                    bound_release(release),
                    request_deadline(flight_deadline),
                ):
                    return read_facet_profiles(
                        [key.stat_var for key in missing],
                        graph=self._graph,
                        availability=self._availability,
                        coverage=coverage.index,
                        max_bytes=self._max_bytes,
                        deadline=flight_deadline,
                        reads=self._reads,
                    )

            outcomes = contextvars.Context().run(read)
            return {key: outcomes[key.stat_var] for key in missing}

        return keys, fetch


def _failed(key: ProfileKey, exc: Exception) -> ProfileOutcome:
    """Any error other than a timeout or a failed read is raised."""
    if isinstance(exc, _TIMEOUTS):
        return ProfileUnavailable(stat_var=key.stat_var, gap=ProfileGap.TIMEOUT)
    if not isinstance(exc, _FAILURES):
        raise exc
    logger.warning("facet profile read failed for %s", key.stat_var, exc_info=exc)
    return ProfileUnavailable(stat_var=key.stat_var, gap=ProfileGap.FAILED)


def _is_profile(outcome: ProfileOutcome) -> bool:
    return isinstance(outcome, FacetProfile)


@dataclass(frozen=True, slots=True)
class ProfileBreadth:
    """A `VariableBreadthReader` over the profile cache, so a single-place tie breaks on it."""

    profiles: FacetProfileCache
    coverage: Callable[[], CoverageSnapshot]

    def __call__(
        self, stat_vars: Sequence[str], *, deadline: float | None
    ) -> dict[str, Mapping[str, int] | BreadthUnread]:
        coverage = self.coverage()
        outcomes = self.profiles.profiles(
            stat_vars, catalogue=current_catalogue(), coverage=coverage, deadline=deadline
        )
        found: dict[str, Mapping[str, int] | BreadthUnread] = {}
        unavailable: dict[str, str] = {}
        for stat_var, outcome in outcomes.items():
            if isinstance(outcome, FacetProfile):
                found[stat_var] = profile_breadth(outcome, coverage=coverage.index)
            elif outcome.gap is ProfileGap.DEFECT:
                found[stat_var] = BreadthUnread.DEFECT
            else:
                unavailable[stat_var] = outcome.gap.value
        if unavailable:
            logger.warning("no whole-variable breadth for %s", unavailable)
        return found


def profile_breadth(profile: FacetProfile, *, coverage: CoverageIndex) -> SeriesCounts:
    """Unions are counted only when a ranking joins facets."""

    def union_of(facet_ids: frozenset[str]) -> int:
        if profile.stat_var in coverage.role_names:
            return coverage.union_series_count(variable=profile.stat_var, facet_ids=facet_ids)
        places = profile.places_by_facet
        return len(frozenset().union(*(places.get(f, frozenset()) for f in facet_ids)))

    return SeriesCounts(counts=profile.breadth, union_of=union_of)
