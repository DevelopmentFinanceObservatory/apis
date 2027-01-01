"""Fixture-backed `EngineSdmxClient`. `stub_keys` marks one-point `LATEST` placeholders with no
history, and a read of that history raises `StubSeriesReadError`.
"""

from __future__ import annotations

import functools
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace
from pathlib import Path
from typing import Any

from dfo_apis.search.retrieval.clients.sdmx import (
    RoleTimePeriod,
    assert_no_un_variables,
    validate_role_series_params,
)
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.query import ContainedIn, EntityFilter
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from tests.data_tools.materialise._scope_availability import ScopeAvailability

_ObsResult = dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]]

_FIXTURES_DIR = Path(__file__).resolve().parents[3] / "fixtures"


def _load_json(name: str) -> dict:
    with open(_FIXTURES_DIR / name) as f:
        return json.load(f)


def facet_from_dict(raw: dict) -> Facet:
    return Facet(
        earliest_date=raw.get("earliestDate"),
        latest_date=raw.get("latestDate"),
        obs_count=raw.get("obsCount", 0),
        dates=tuple(
            raw.get("dates", [o["date"] for o in raw.get("observations", []) if o.get("date")])
        ),
        values=tuple(
            raw.get(
                "values", [o.get("value") for o in raw.get("observations", []) if o.get("date")]
            )
        ),
        provenance_id=raw.get("provenanceId"),
        measurement_method=raw.get("measurementMethod"),
        unit=raw.get("unit"),
        scaling_factor=raw.get("scalingFactor"),
        facet_id=raw.get("facetId"),
    )


def parse_role_tuple(role_tuple_text: str) -> tuple[tuple[str, str], ...]:
    if not role_tuple_text:
        return ()
    pairs = (segment.split("=", 1) for segment in role_tuple_text.split(","))
    return tuple(sorted((role, dcid) for role, dcid in pairs))


_StubKey = tuple[str, tuple[tuple[str, str], ...], str]  # (variable, role_tuple, facet_id)


@functools.cache
def _load_observations_fixture() -> tuple[
    dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]], set[_StubKey]
]:
    """Loaded once per process. Clients copy the outer mappings; the facet lists are shared and only
    read.
    """
    raw = _load_json("sdmx_obs.json")
    result: dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]] = {}
    stub_keys: set[_StubKey] = set()
    for key, facet_dicts in raw.items():
        if key == "_comment":
            continue
        variable, role_tuple_text = key.split("|", 1)
        role_tuple = parse_role_tuple(role_tuple_text)
        result.setdefault(variable, {})[role_tuple] = [facet_from_dict(f) for f in facet_dicts]
        for facet_dict in facet_dicts:
            if facet_dict.get("stub") and facet_dict.get("facetId"):
                stub_keys.add((variable, role_tuple, facet_dict["facetId"]))
    return result, stub_keys


class StubSeriesReadError(RuntimeError):
    """`role_series` read a one-point `LATEST` placeholder that has no history."""


def _load_availability_fixture() -> dict[str, list[str]]:
    raw = _load_json("sdmx_availability.json")
    return {k: list(v) for k, v in raw.items() if k != "_comment"}


def _availability_key(
    component: str,
    variables: Sequence[str],
    filters: Mapping[str, EntityFilter] | None,
    time_period: str | Sequence[str] | None = None,
) -> str:
    """Build the fixture key. Keep this format in sync with `record.py`."""
    key = f"{component}|variables={','.join(sorted(set(variables)))}"
    if filters:
        parts = ";".join(f"{role}={filter_text(filt)}" for role, filt in sorted(filters.items()))
        key = f"{key}|{parts}"
    if time_period is not None:
        period_text = time_period if isinstance(time_period, str) else ",".join(time_period)
        key = f"{key}@time_period={period_text}"
    return key


def scope_availability_of(obs: Mapping[str, Sequence[object]]) -> ScopeAvailability:
    """Live, availability and the graph name the same places."""
    pairs = []
    for key, facets in obs.items():
        variable, _, place = key.partition("|")
        if place and facets:
            pairs.append((variable, place))
    return ScopeAvailability(data=pairs)


@functools.cache
def _recorded_scope_pairs() -> tuple[tuple[str, str], ...]:
    return tuple(scope_availability_of(_load_json("graph_obs.json")).pairs)


def recorded_scope_availability() -> ScopeAvailability:
    """Each call returns a fresh reader, so no test shares another's read log."""
    return ScopeAvailability(data=_recorded_scope_pairs())


def filter_text(filt: EntityFilter) -> str:
    if isinstance(filt, ContainedIn):
        return f"containedIn:{filt.parent}/{filt.child_type}"
    return ",".join(filt)


def _narrow_facet(facet: Facet, time_period: RoleTimePeriod) -> Facet:
    if time_period is None:
        return facet
    if time_period == "LATEST":
        periods = {max(facet.dates)} if facet.dates else set()
    else:
        periods = set(time_period)
    pairs = [
        (date, value)
        for date, value in zip(facet.dates, facet.values, strict=True)
        if date in periods
    ]
    dates = [date for date, _ in pairs]
    values = [value for _, value in pairs]
    return replace(
        facet,
        dates=dates,
        values=values,
        obs_count=len(dates),
        earliest_date=dates[0] if dates else None,
        latest_date=dates[-1] if dates else None,
    )


def plan_observations(plan: BulkPlan) -> _ObsResult:
    observations: _ObsResult = {}
    for sv in plan.served_members:
        for candidate in plan.served_candidates(sv):
            for role_tuple, by_year in candidate.pairs.year_counts(first_year=None, last_year=None):
                dates = tuple(str(year) for year, _n_obs in by_year)
                observations.setdefault(sv, {}).setdefault(role_tuple, []).append(
                    Facet(
                        facet_id=candidate.facet_id,
                        provenance_id=candidate.provenance_id,
                        obs_count=len(dates),
                        earliest_date=dates[0],
                        latest_date=dates[-1],
                        dates=dates,
                        values=tuple(1.0 for _date in dates),
                    )
                )
    return observations


_RaiseSpec = BaseException | Callable[[int], BaseException | None] | None

_AvailabilityRaiseSpec = BaseException | Callable[[str], BaseException | None] | None


def _maybe_raise(spec: _RaiseSpec, call_index: int) -> None:
    if spec is None:
        return
    exc = spec if isinstance(spec, BaseException) else spec(call_index)
    if exc is not None:
        raise exc


def _maybe_raise_for_component(spec: _AvailabilityRaiseSpec, component: str) -> None:
    if spec is None:
        return
    exc = spec if isinstance(spec, BaseException) else spec(component)
    if exc is not None:
        raise exc


def _role_tuple_matches(
    role_tuple: tuple[tuple[str, str], ...], entities: Mapping[str, Sequence[str]]
) -> bool:
    role_map = dict(role_tuple)
    return all(role_map.get(role) in values for role, values in entities.items())


class FakeSdmxClient:
    def __init__(
        self,
        *,
        observations: Mapping[str, dict[tuple[tuple[str, str], ...], list[Facet]]] | None = None,
        availability: Mapping[str, Sequence[str]] | None = None,
        subject_observations: Mapping[str, dict[str, list[SdmxObservation]]] | None = None,
        stub_keys: set[_StubKey] | None = None,
        raise_series: _RaiseSpec = None,
        raise_availability: _AvailabilityRaiseSpec = None,
        raise_subject_observations: _RaiseSpec = None,
        scope_availability: ScopeAvailability | None = None,
    ) -> None:
        self._scope_availability = (
            scope_availability if scope_availability is not None else recorded_scope_availability()
        )
        if observations is not None:
            self._observations = dict(observations)
            self._stub_keys = set(stub_keys) if stub_keys is not None else set()
        else:
            loaded_observations, loaded_stub_keys = _load_observations_fixture()
            self._observations = {
                variable: dict(by_roles) for variable, by_roles in loaded_observations.items()
            }
            self._stub_keys = set(stub_keys) if stub_keys is not None else set(loaded_stub_keys)
        self._availability = {
            k: list(v)
            for k, v in (
                availability if availability is not None else _load_availability_fixture()
            ).items()
        }
        self._subject_observations = (
            {k: dict(v) for k, v in subject_observations.items()}
            if subject_observations is not None
            else {}
        )
        self._raise_series = raise_series
        self._raise_availability = raise_availability
        self._raise_subject_observations = raise_subject_observations
        self.series_calls: list[dict[str, Any]] = []
        self.availability_calls: list[dict[str, Any]] = []
        self.subject_observations_calls: list[dict[str, Any]] = []
        self._calls_lock = threading.Lock()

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
    ) -> _ObsResult:
        validate_role_series_params(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
        )
        assert_no_un_variables(method="role_series", variables=variables)
        with self._calls_lock:
            call_index = len(self.series_calls)
            self.series_calls.append(
                {
                    "variables": list(variables),
                    "entities": {k: list(v) for k, v in entities.items()},
                    "facet_ids": set(facet_ids),
                    "time_period": (
                        time_period
                        if time_period is None or time_period == "LATEST"
                        else list(time_period)
                    ),
                    "max_rows": max_rows,
                    "max_bytes": max_bytes,
                    "deadline": deadline,
                }
            )
        _maybe_raise(self._raise_series, call_index)
        result: _ObsResult = {}
        for v in variables:
            if v not in self._observations:
                continue
            role_groups: dict[tuple[tuple[str, str], ...], list[Facet]] = {}
            for role_tuple, facets in self._observations[v].items():
                if not _role_tuple_matches(role_tuple, entities):
                    continue
                matching = [f for f in facets if f.facet_id in facet_ids]
                for f in matching:
                    if (v, role_tuple, f.facet_id) in self._stub_keys:
                        raise StubSeriesReadError(
                            f"role_series read a stub row for variable {v!r}, "
                            f"role_tuple {role_tuple!r}, facet_id {f.facet_id!r}: this "
                            "fixture entry is a one-point LATEST-read placeholder with no "
                            "recorded observation history; re-record it via "
                            "tests/fixtures/record.py"
                        )
                narrowed = [_narrow_facet(f, time_period) for f in matching]
                if narrowed:
                    role_groups[role_tuple] = narrowed
            if role_groups:
                result[v] = role_groups
        return result

    def source_key(self) -> str:
        return "fake-availability"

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
        assert_no_un_variables(method="availability_values", variables=variables)
        with self._calls_lock:
            self.availability_calls.append(
                {
                    "variables": list(variables),
                    "component": component,
                    "filters": (
                        {
                            k: v if isinstance(v, ContainedIn) else list(v)
                            for k, v in filters.items()
                        }
                        if filters
                        else None
                    ),
                    "time_period": (
                        time_period
                        if time_period is None or isinstance(time_period, str)
                        else list(time_period)
                    ),
                    "max_values": max_values,
                    "max_bytes": max_bytes,
                    "deadline": deadline,
                }
            )
        _maybe_raise_for_component(self._raise_availability, component)
        key = _availability_key(component, variables, filters, time_period)
        if key in self._availability:
            return list(self._availability[key])
        if component == "observationAbout" and not filters and time_period is None:
            return self._scope_availability.availability_values(
                variables=variables,
                component=component,
                max_values=max_values,
                max_bytes=max_bytes,
                deadline=deadline,
                read_seconds=read_seconds,
            )
        return []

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
        assert_no_un_variables(method="subject_observations", variables=variables)
        with self._calls_lock:
            call_index = len(self.subject_observations_calls)
            self.subject_observations_calls.append(
                {
                    "variables": list(variables),
                    "places": list(places),
                    "facet_ids": list(facet_ids) if facet_ids else None,
                    "latest_only": latest_only,
                    "max_rows": max_rows,
                    "max_bytes": max_bytes,
                }
            )
        _maybe_raise(self._raise_subject_observations, call_index)
        named = set(places)
        wanted = set(facet_ids) if facet_ids else None
        return {
            v: {
                entity: [
                    r for r in rows if wanted is None or r.facet_id is None or r.facet_id in wanted
                ]
                for entity, rows in self._subject_observations[v].items()
                if entity in named
            }
            for v in variables
            if v in self._subject_observations
        }


class CountingSdmxClient(FakeSdmxClient):
    """Records the rows each `role_series` call returned. Calls in flight together must name
    different variables, which is how a request finds its own record.
    """

    def role_series(self, **read: Any) -> _ObsResult:
        rows = super().role_series(**read)
        (call,) = (
            call
            for call in self.series_calls
            if call["variables"] == list(read["variables"]) and "rows" not in call
        )
        call["rows"] = sum(
            len(facet.dates)
            for by_tuple in rows.values()
            for facets in by_tuple.values()
            for facet in facets
        )
        return rows
