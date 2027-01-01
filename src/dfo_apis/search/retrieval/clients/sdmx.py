"""SDMX observation and availability clients for Search.

Invalid role parameters raise `ValueError` before HTTP or cache access. Undeclared filters raise
`RoleNotDeclaredError`, incompatible variables and role ceilings `RoleSignatureError`, transport and
response errors `GraphInfraError`, while `SdmxQueryError` and `SdmxCapExceededError` propagate. This
module must not import `search.eval`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import httpx

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.runtime.errors import GraphInfraError, RoleNotDeclaredError, RoleSignatureError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import (
    SdmxClient,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxContainmentFilterError,
    SdmxHttpError,
    SdmxIncompatibleVariablesError,
    SdmxMissingFilterError,
    SdmxResponseError,
    SdmxRoleCeilingError,
    SdmxTransportError,
    SdmxUnsupportedFilterError,
)

# The shared query builders keep URL estimates matching the wire.
from dfo_data_tools.datacommons.sdmx.query import (
    Among,
    ContainedIn,
    EntityFilter,
    entity_params,
    or_list,
    pack_variable_chunks,
    place_slices,
    time_period_param,
)
from dfo_data_tools.datacommons.sdmx.results import (
    SdmxObservation,
)
from dfo_data_tools.datacommons.sdmx.slots import (
    ClaimedSlots,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO, UN_ID_PREFIX
from dfo_data_tools.materialise.reads.place_scope import AWAITED_RESERVE
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

# Sorted (role, dcid) pairs, as `role_series` keys its result and `RolePairs.head` yields.
RoleTuple = tuple[tuple[str, str], ...]


class RolePairs(Protocol):
    """Ordered role tuples and totals without materialising the population."""

    def head(
        self,
        limit: int,
        *,
        first_year: int | None,
        last_year: int | None,
        with_data: bool = False,
    ) -> list[tuple[RoleTuple, int]]:
        """The first `limit` tuples in RoleTuple order. A tuple with no observations keeps its place
        with count 0 unless `with_data` skips it before the cut.
        """
        ...

    def n_obs(self, *, first_year: int | None, last_year: int | None) -> int: ...

    def n_with_data(self, *, first_year: int | None, last_year: int | None) -> int: ...

    def max_n_obs(self, *, first_year: int | None, last_year: int | None) -> int: ...

    def year_span(
        self, *, first_year: int | None, last_year: int | None
    ) -> tuple[int, int] | None: ...

    def year_counts(
        self, *, first_year: int | None, last_year: int | None
    ) -> list[tuple[RoleTuple, tuple[tuple[int, int], ...]]]: ...

    def members_with_data(
        self, *, first_year: int | None, last_year: int | None, role: str | None = None
    ) -> frozenset[str]:
        """`role` None reads the candidate's member role."""
        ...

    def excluding(self, *, role: str, dcids: frozenset[str]) -> RolePairs: ...


@dataclass
class RoleFacetCandidate:
    """Summary for one facet id across all role tuples it covers, without values or real counts.

    Metadata is shared by every tuple because the coverage view keys it by facet id. Its
    provenance-axis value is the provenance's dataset.
    """

    facet_id: str
    members_by_role: Mapping[str, frozenset[str]]
    pair_count: int
    latest_date: str | None
    pairs: RolePairs
    provenance_id: str | None = None
    measurement_method: str | None = None
    unit: str | None = None
    scaling_factor: str | None = None
    observation_period: str | None = None


RoleFacetIndex = dict[str, list[RoleFacetCandidate]]


type RoleTimePeriod = Sequence[str] | Literal["LATEST"] | None
"""Exact periods, `LATEST` for each series' latest point, or None for full history."""


def _validate_role_time_period(*, method: str, time_period: RoleTimePeriod) -> None:
    """Reject bare strings other than `LATEST`, which satisfy `Sequence[str]`."""
    if isinstance(time_period, (str, bytes)) and time_period != "LATEST":
        raise ValueError(
            f"{method} time_period got a bare string/bytes ({time_period!r}); "
            'pass a sequence of explicit period strings, "LATEST", or None'
        )


def _validate_role_variables(*, method: str, variables: Sequence[str]) -> None:
    """Reject bare-string, empty or repeated variable lists, which can behave differently with
    caching.
    """
    if isinstance(variables, (str, bytes)):
        raise ValueError(
            f"{method} variables got a bare string/bytes ({variables!r}); "
            "pass a sequence of variable dcids"
        )
    if not variables:
        raise ValueError(
            f"{method} requires at least one variable; an empty variable list "
            "has no answer to cache or to read"
        )
    seen: set[str] = set()
    for variable in variables:
        if variable in seen:
            raise ValueError(
                f"{method} variables repeats {variable!r} "
                f"({variables.count(variable)} times); a variable must appear "
                "at most once per request"
            )
        seen.add(variable)


def validate_role_series_params(
    *,
    variables: Sequence[str],
    entities: Mapping[str, Sequence[str]],
    facet_ids: AbstractSet[str],
    time_period: RoleTimePeriod,
) -> None:
    """Shared `role_series` validation. Entities must name at least one role with a dcid, because
    the mixer rejects a data request without an entity filter.
    """
    if not facet_ids:
        raise ValueError("role_series requires a non-empty facet_ids set")
    if not entities:
        raise ValueError(
            "role_series requires at least one entity filter; the mixer rejects a "
            "data request without one"
        )
    empty_roles = sorted(role for role, dcids in entities.items() if not dcids)
    if empty_roles:
        raise ValueError(
            f"role_series entities map {empty_roles} to no dcids; omit a role to leave "
            "it unfiltered"
        )
    _validate_role_variables(method="role_series", variables=variables)
    _validate_role_time_period(method="role_series", time_period=time_period)


class UpstreamVariableRoutedToSdmx(RuntimeError):
    """The mixer answers a variable it does not serve with an empty result that reads as no data, so
    every search SDMX entry point refuses it.
    """


def assert_no_un_variables(*, method: str, variables: Sequence[str]) -> None:
    un = [variable for variable in variables if variable.startswith(UN_ID_PREFIX)]
    if un:
        raise UpstreamVariableRoutedToSdmx(
            f"{method} was asked for UN System Data Commons variables {un!r}; they are read "
            "through the origin graph client"
        )


def assert_dfo_role_variables(variables: Sequence[str]) -> None:
    """Refuse variables the bound catalogue places upstream."""
    catalogue = current_catalogue()
    upstream = [
        variable
        for variable in variables
        if variable.startswith(UN_ID_PREFIX)
        or (
            catalogue.base_places(variable) is not None
            and DFO not in catalogue.data_commons(variable)
        )
    ]
    if upstream:
        raise UpstreamVariableRoutedToSdmx(
            f"role_series was asked for upstream variables {upstream!r}; SDMX serves DFO's "
            "role-bearing variables only"
        )


def official_role_series(
    series: Mapping[str, Mapping[tuple[tuple[str, str], ...], Sequence[Facet]]],
) -> dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]]:
    """Drop facets of providers a variable excludes, since it counts official finance alone, as a
    mint's ingestion does. A tuple left with none goes.
    """
    index = get_index()
    exclusions = index.official_exclusions
    kept: dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]] = {}
    for variable, groups in series.items():
        by_roles = kept.setdefault(variable, {})
        for role_tuple, facets in groups.items():
            donor = next(
                (dcid for role, dcid in role_tuple if axis_for_role(role) == "origin"), None
            )
            held = [
                facet
                for facet in facets
                if donor is None
                or facet.provenance_id is None
                or donor
                not in exclusions.get((variable, index.dataset_of(facet.provenance_id)), ())
            ]
            if held:
                by_roles[role_tuple] = held
    return kept


@runtime_checkable
class EngineSdmxClient(Protocol):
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
    ) -> dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]]:
        """Fetch Facets as `{variable: {role_tuple: [Facet]}}`.

        Unbound roles are omitted from `entities`. Row and byte caps apply per request, and
        `SdmxCapExceededError` propagates, so a caller wanting partial results catches it. A
        returned facet outside the request raises `GraphInfraError`.
        """
        ...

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
        """Available dcids for an entity role or SDMX component.

        Only exact periods are served: `LATEST` and ranges raise `RoleNotDeclaredError`. Caps raise
        `SdmxCapExceededError` and deadline or `read_seconds` expiry `TimeoutError`.
        """
        ...

    def source_key(self) -> str: ...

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
        """Subject-axis observations as `{variable: {entity: [SdmxObservation]}}`. A row with no
        `observationAbout` raises `GraphInfraError`.
        """
        ...


@contextlib.contextmanager
def _translate_sdmx_errors():
    """Catch role-specific errors before the generic `SdmxHttpError` base."""
    try:
        yield
    except (SdmxMissingFilterError, SdmxUnsupportedFilterError) as exc:
        raise RoleNotDeclaredError(str(exc)) from exc
    except (SdmxIncompatibleVariablesError, SdmxRoleCeilingError) as exc:
        raise RoleSignatureError(str(exc)) from exc
    except (
        SdmxTransportError,
        SdmxResponseError,
        SdmxContainmentFilterError,
        SdmxHttpError,
    ) as exc:
        raise GraphInfraError(
            str(exc), upstream_status=getattr(exc, "upstream_status", None)
        ) from exc


def _check_facet_consistency(facet_id: str | None, rows: list[SdmxObservation]) -> None:
    for field_name in ("unit", "measurement_method", "provenance", "scaling_factor"):
        values = {getattr(row, field_name) for row in rows}
        if len(values) > 1:
            raise GraphInfraError(
                f"SDMX rows sharing facet_id {facet_id!r} disagree on "
                f"{field_name!r}: {sorted(v for v in values if v is not None)!r}"
            )


def facets_from_sdmx_rows(rows: Sequence[SdmxObservation]) -> list[Facet]:
    """Group homogeneous rows into one `Facet` per facet id. Rows without a period are skipped from
    dates and values, while `obs_count` includes every row.
    """
    by_facet: dict[str | None, list[SdmxObservation]] = {}
    for row in rows:
        by_facet.setdefault(row.facet_id, []).append(row)

    facets: list[Facet] = []
    for facet_id, group in by_facet.items():
        _check_facet_consistency(facet_id, group)
        sorted_group = sorted(group, key=lambda r: r.time_period or "")
        dates: list[str] = []
        values: list[float | None] = []
        for row in sorted_group:
            if not row.time_period:
                continue
            dates.append(row.time_period)
            values.append(row.value_as_float())
        facets.append(
            Facet(
                earliest_date=dates[0] if dates else None,
                latest_date=dates[-1] if dates else None,
                obs_count=len(group),
                dates=tuple(dates),
                values=tuple(values),
                provenance_id=group[0].provenance,
                measurement_method=group[0].measurement_method,
                unit=group[0].unit,
                scaling_factor=group[0].scaling_factor,
                facet_id=facet_id,
            )
        )
    return facets


def split_facet_ids_for_request(
    facet_ids: AbstractSet[str],
    *,
    variables: Sequence[str],
    entities: Mapping[str, Sequence[str]],
    time_period: RoleTimePeriod,
    budget: int,
) -> list[tuple[str, ...]]:
    """Pack sorted facet ids into the fewest requests that fit `budget`.

    `SdmxClient.data` chunks variables separately, so multi-id chunks reserve the larger of
    the longest variable and half the headroom. Sorting makes chunks deterministic.
    """
    fixed_params: dict[str, str] = dict(entity_params(entities))
    if time_period is not None:
        fixed_params["c[TIME_PERIOD]"] = time_period_param(time_period)
    fixed_len = len(str(httpx.QueryParams(fixed_params)))
    headroom = budget - fixed_len

    def _single_variable_len(variable: str) -> int:
        params = {"c[variableMeasured]": or_list("variableMeasured", [variable])}
        return len(str(httpx.QueryParams(params)))

    longest_variable = max(variables, key=_single_variable_len, default=None)
    longest_variable_len = (
        _single_variable_len(longest_variable) if longest_variable is not None else 0
    )
    reservation = max(longest_variable_len, headroom // 2)
    extra = reservation - longest_variable_len

    def _joint_len(chunk: Sequence[str]) -> int:
        params: dict[str, str] = {"c[facetId]": or_list("facetId", chunk)}
        if longest_variable is not None:
            params["c[variableMeasured]"] = or_list("variableMeasured", [longest_variable])
        params.update(fixed_params)
        return len(str(httpx.QueryParams(params)))

    def _query_len(chunk: Sequence[str]) -> int:
        length = _joint_len(chunk)
        if len(chunk) > 1:
            length += extra
        return length

    return pack_variable_chunks(
        sorted(facet_ids),
        budget=budget,
        query_len=_query_len,
        label="facet id",
    )


def total_slots(total: int, chunk: int) -> ClaimedSlots:
    """GET slots for a cap of `total` GETs in flight, where `chunk` is the width of one chunked
    call.

    The reserve is for claimed GETs a caller waits on. Ordinary slots never fall below `chunk`, and
    claims nobody waits on are held further back.
    """
    reserve = min(AWAITED_RESERVE, total - chunk, (total - 1) // 2)
    return ClaimedSlots(total - reserve, reserve=reserve)


SDMX_TOTAL_SEMAPHORE = total_slots(
    config.settings().sdmx_total_concurrency,
    config.settings().sdmx_chunk_concurrency,
)
"""Process-wide SDMX GET limit shared by both `SdmxClient` instances.
`SEARCH_SDMX_TOTAL_CONCURRENCY` counts every GET in flight, the reserve included.
"""


class LiveSdmxClient:
    def __init__(
        self,
        *,
        base: str | None = None,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        _base = (base or config.settings().graph_base).rstrip("/")
        _timeout = timeout if timeout is not None else config.settings().graph_timeout_s
        self._client = SdmxClient(
            base_url=f"{_base}/core/api",
            # Read through the module so the value resolves at construction, after env loading.
            token=config.settings().graph_token or None,
            timeout=_timeout,
            transport=transport,
            chunk_concurrency=config.settings().sdmx_chunk_concurrency,
            total_concurrency=SDMX_TOTAL_SEMAPHORE,
        )

    def close(self) -> None:
        self._client.close()

    def source_key(self) -> str:
        return self._client.source_key()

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
    ) -> dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]]:
        """Fetch Facets by facet id and optional exact periods, the mixer's only time filter. An
        unrequested `facet_id` raises `GraphInfraError`, and an upstream variable raises
        `UpstreamVariableRoutedToSdmx`.
        """
        validate_role_series_params(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
        )
        assert_dfo_role_variables(variables)
        entities_arg = {role: list(dcids) for role, dcids in entities.items()}
        chunks = split_facet_ids_for_request(
            facet_ids,
            variables=variables,
            entities=entities_arg,
            time_period=time_period,
            budget=self._client.url_budget_bytes,
        )

        by_variable: dict[str, dict[tuple[tuple[str, str], ...], list[SdmxObservation]]] = {}
        for chunk in chunks:
            chunk_ids = set(chunk)
            with _translate_sdmx_errors():
                result = self._client.data(
                    variables=list(variables),
                    entities=entities_arg,
                    facet_ids=list(chunk),
                    time_period=(
                        time_period
                        if time_period is None or time_period == "LATEST"
                        else list(time_period)
                    ),
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    deadline=deadline,
                )

            dropped = 0
            for row in result.rows:
                if row.facet_id not in chunk_ids:
                    dropped += 1
                    continue
                role_tuple = tuple(sorted(row.role_values.items()))
                by_variable.setdefault(row.variable, {}).setdefault(role_tuple, []).append(row)
            if dropped:
                raise GraphInfraError(
                    f"role_series requested facet_ids {sorted(chunk_ids)!r} but "
                    f"the wire returned {dropped} row(s) under a different "
                    "facet_id; its c[facetId] filter is not authoritative"
                )

        return {
            variable: {
                role_tuple: facets_from_sdmx_rows(rows) for role_tuple, rows in role_groups.items()
            }
            for variable, role_groups in by_variable.items()
        }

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
        """Distinct component values. `read_seconds` counts from when the read has its GET slot."""
        assert_no_un_variables(method="availability_values", variables=variables)
        filters_arg = (
            {
                role: filt if isinstance(filt, ContainedIn | Among) else list(filt)
                for role, filt in filters.items()
            }
            if filters
            else None
        )
        if time_period is None or isinstance(time_period, str):
            time_period_arg = time_period
        else:
            time_period_arg = list(time_period)
        with _translate_sdmx_errors():
            result = self._client.availability(
                variables=list(variables),
                component=component,
                filters=filters_arg,
                time_period=time_period_arg,
                max_values=max_values,
                max_bytes=max_bytes,
                deadline=deadline,
                read_seconds=read_seconds,
            )
        return list(result.components.get(component, ()))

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
        """Subject scope reads in URL-budget slices. `max_rows` bounds all slices together and
        `max_bytes` each body.
        """
        assert_no_un_variables(method="subject_observations", variables=variables)
        time_period: Literal["LATEST"] | None = "LATEST" if latest_only else None
        rows: list[SdmxObservation] = []
        with _translate_sdmx_errors():
            for place_slice in place_slices(
                variables,
                role="observationAbout",
                places=places,
                facet_ids=facet_ids,
                time_period=time_period,
                url_budget_bytes=self._client.url_budget_bytes,
            ):
                result = self._client.data(
                    variables=list(variables),
                    entities={"observationAbout": list(place_slice)},
                    facet_ids=list(facet_ids) if facet_ids else None,
                    time_period=time_period,
                    max_rows=None if max_rows is None else max(max_rows - len(rows), 0),
                    max_bytes=max_bytes,
                )
                rows.extend(result.rows)
        by_variable: dict[str, dict[str, list[SdmxObservation]]] = {}
        for row in rows:
            entity = row.role_values.get("observationAbout")
            if entity is None:
                raise GraphInfraError(
                    f"an SDMX subject row for {row.variable!r} carries no observationAbout"
                )
            by_variable.setdefault(row.variable, {}).setdefault(entity, []).append(row)
        return by_variable
