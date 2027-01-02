"""Bounded, generation-keyed single-flight cache for `role_series`.

Shared reads run under a separate deadline, the longest hard cap of any request using the cache, so
a request near its cap never cuts a value others reuse. This module must not import `search.eval`.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.retrieval.clients.sdmx import (
    EngineSdmxClient,
    RoleTimePeriod,
    RoleTuple,
    validate_role_series_params,
)
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.query import EntityFilter
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache

# Matches the deadline wording in `dfo_data_tools.datacommons.sdmx.client`, so a waiter raises the
# same `TimeoutError` as an uncached read.
_WAITER_DEADLINE_EXCEEDED_DETAIL = "the SDMX read exceeded its absolute caller deadline"

_SERIES_FLIGHT_WORKERS: Final[int] = 32
"""Process-wide. Upstream concurrency is bounded inside each read."""

_SERIES_FLIGHTS: Final = ThreadPoolExecutor(
    max_workers=_SERIES_FLIGHT_WORKERS, thread_name_prefix="sdmx-series"
)
"""No caller of the cache may run on this pool."""

# Role filters are sets, so the key ignores order.
_EntitiesKey = tuple[tuple[str, tuple[str, ...]], ...]

# None keys full history separately.
_TimePeriodKey = tuple[str, ...] | str | None

_SeriesKey = tuple[str, _EntitiesKey, str, _TimePeriodKey, int | None, int | None]


def _entities_key(entities: Mapping[str, Sequence[str]]) -> _EntitiesKey:
    return tuple(sorted((role, tuple(sorted(set(dcids)))) for role, dcids in entities.items()))


def _time_period_key(time_period: RoleTimePeriod) -> _TimePeriodKey:
    if time_period is None or isinstance(time_period, str):
        return time_period
    return tuple(sorted(set(time_period)))


class CachingSdmxClient:
    def __init__(
        self,
        inner: EngineSdmxClient,
        *,
        maxsize: int | None = None,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        _maxsize = config.settings().sdmx_facet_cache_size if maxsize is None else maxsize
        self._series_cache: SingleFlightCache[_SeriesKey, dict[RoleTuple, list[Facet]]] = (
            SingleFlightCache(
                maxsize=_maxsize,
                flight_timeout_s=(
                    config.settings().resubmit_full_read_timeout_s
                    + config.settings().finalise_grace_s
                ),
                executor=_SERIES_FLIGHTS,
                generation=generation,
                clock=clock,
                timeout_message=_WAITER_DEADLINE_EXCEEDED_DETAIL,
            )
        )

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()

    def source_key(self) -> str:
        return self._inner.source_key()

    def stats(self) -> Mapping[str, int]:
        return self._series_cache.stats()

    def clear(self) -> None:
        self._series_cache.clear()

    def role_series(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, Sequence[str]],
        facet_ids: AbstractSet[str],
        time_period: RoleTimePeriod = None,
        max_rows: int,
        max_bytes: int,
        deadline: float | None = None,
    ) -> dict[str, dict[RoleTuple, list[Facet]]]:
        """Cache each variable and facet cell, batching compatible misses.

        Empty cells are cached. Parameters are validated before lookup, so `ValueError` is raised
        under every cache setting. `deadline` bounds this caller's wait while shared reads continue.
        """
        validate_role_series_params(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
        )
        if not self._series_cache.enabled:
            return self._inner.role_series(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                max_rows=max_rows,
                max_bytes=max_bytes,
                deadline=deadline,
            )
        entities_key = _entities_key(entities)
        time_key = _time_period_key(time_period)
        sorted_facet_ids = sorted(facet_ids)
        keys: list[_SeriesKey] = [
            (variable, entities_key, facet_id, time_key, max_rows, max_bytes)
            for facet_id in sorted_facet_ids
            for variable in variables
        ]

        def fetch(
            missing_keys: list[_SeriesKey], flight_deadline: float
        ) -> dict[_SeriesKey, dict[RoleTuple, list[Facet]]]:
            missing_variables_by_facet: dict[str, list[str]] = {}
            for variable, _entities, facet_id, _time, _max_rows, _max_bytes in missing_keys:
                missing_variables_by_facet.setdefault(facet_id, []).append(variable)

            groups: dict[tuple[str, ...], list[str]] = {}
            for facet_id, missing_variables in missing_variables_by_facet.items():
                groups.setdefault(tuple(missing_variables), []).append(facet_id)

            resolved: dict[_SeriesKey, dict[RoleTuple, list[Facet]]] = {}
            for missing_variables, group_facet_ids in groups.items():
                group_facet_id_set = set(group_facet_ids)
                result = self._inner.role_series(
                    variables=list(missing_variables),
                    entities=entities,
                    facet_ids=group_facet_id_set,
                    time_period=time_period,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    deadline=flight_deadline,
                )
                by_variable_facet: dict[tuple[str, str], dict[RoleTuple, list[Facet]]] = {}
                for variable, role_groups in result.items():
                    for role_tuple, facets in role_groups.items():
                        for facet in facets:
                            if facet.facet_id not in group_facet_id_set:
                                raise GraphInfraError(
                                    f"role_series requested facet_ids "
                                    f"{sorted(group_facet_id_set)!r} for variable "
                                    f"{variable!r} but the wire returned facet_id "
                                    f"{facet.facet_id!r}, outside that request; its "
                                    "facet attribution is not authoritative"
                                )
                            cell = by_variable_facet.setdefault((variable, facet.facet_id), {})
                            cell.setdefault(role_tuple, []).append(facet)
                for variable in missing_variables:
                    for facet_id in group_facet_ids:
                        key = (variable, entities_key, facet_id, time_key, max_rows, max_bytes)
                        resolved[key] = by_variable_facet.get((variable, facet_id), {})
            return resolved

        resolved = self._series_cache.get_or_fetch_many(
            keys, fetch, deadline=deadline, copy_result=copy.deepcopy
        )
        merged: dict[str, dict[RoleTuple, list[Facet]]] = {}
        for facet_id in sorted_facet_ids:
            for variable in variables:
                key = (variable, entities_key, facet_id, time_key, max_rows, max_bytes)
                role_groups = resolved[key]
                if not role_groups:
                    continue
                variable_entry = merged.setdefault(variable, {})
                for role_tuple, facets in role_groups.items():
                    variable_entry.setdefault(role_tuple, []).extend(facets)

        return merged

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        time_period: str | Sequence[str] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]:
        return self._inner.availability_values(
            variables=variables,
            component=component,
            filters=filters,
            time_period=time_period,
            max_values=max_values,
            max_bytes=max_bytes,
            deadline=deadline,
            read_seconds=read_seconds,
        )

    def subject_observations(
        self,
        *,
        variables: Sequence[str],
        places: Sequence[str],
        facet_ids: Sequence[str] | None = None,
        latest_only: bool = True,
        max_rows: int | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[SdmxObservation]]]:
        return self._inner.subject_observations(
            variables=variables,
            places=places,
            facet_ids=facet_ids,
            latest_only=latest_only,
            max_rows=max_rows,
            max_bytes=max_bytes,
        )
