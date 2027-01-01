from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import httpx
import pydantic

from dfo_data_tools.datacommons.sdmx.errors import SdmxQueryError, SdmxUnsupportedFilterError

# The mixer returns 501 for these `/availability` range operators.
_TIME_PERIOD_OPERATOR_PREFIXES = ("ge:", "le:", "gt:", "lt:", "ne:")


# The proxy returns HTTP 414 above roughly 8 KiB. This covers query parameters alone.
DEFAULT_URL_BUDGET_BYTES = 7_800


DEFAULT_PLANNING_LANES = 1
"""No lane split: only the URL byte budget sets chunk sizes."""


@pydantic.dataclasses.dataclass(frozen=True)
class ContainedIn:
    """`child_type` entities contained in `parent`."""

    parent: str
    child_type: str


@pydantic.dataclasses.dataclass(frozen=True)
class Among:
    """The entities in `members`, a population bound in place of names a caller gave.

    A reader of rows reads `members`; a reader of the names asked for reads the role as open.
    """

    members: tuple[str, ...]
    side: str


type EntityFilter = Sequence[str] | ContainedIn | Among


def plan_request_chunks(
    variables: Sequence[str],
    *,
    entities: Mapping[str, EntityFilter],
    facet_ids: Sequence[str] | None = None,
    time_period: Literal["LATEST"] | Sequence[str] | None = None,
    url_budget_bytes: int = DEFAULT_URL_BUDGET_BYTES,
    lanes: int = DEFAULT_PLANNING_LANES,
) -> list[tuple[str, ...]]:
    """Split variables into `lanes` groups, then pack each by URL byte budget.

    The coverage estimator must pass its dispatch lane count, to share the client's plan.
    """
    target = max(1, math.ceil(len(variables) / lanes))
    grouped: list[tuple[str, ...]] = [
        tuple(variables[i : i + target]) for i in range(0, len(variables), target)
    ]
    fixed_params = entity_params(entities)
    if facet_ids:
        fixed_params["c[facetId]"] = or_list("facetId", facet_ids)
    if time_period is not None:
        fixed_params["c[TIME_PERIOD]"] = time_period_param(time_period)

    def _query_len(chunk: Sequence[str]) -> int:
        params = {"c[variableMeasured]": or_list("variableMeasured", chunk), **fixed_params}
        return len(str(httpx.QueryParams(params)))

    chunks: list[tuple[str, ...]] = []
    for group in grouped:
        chunks.extend(pack_variable_chunks(group, budget=url_budget_bytes, query_len=_query_len))
    return chunks


def place_slices(
    variables: Sequence[str],
    *,
    role: str,
    places: Sequence[str],
    facet_ids: Sequence[str] | None = None,
    time_period: Literal["LATEST"] | Sequence[str] | None = None,
    url_budget_bytes: int = DEFAULT_URL_BUDGET_BYTES,
) -> list[tuple[str, ...]]:
    """Split `places` so a `/data` request naming one slice and the longest variable fits the
    budget.

    Raises:
        SdmxQueryError: a place cannot fit beside one variable.
    """
    longest = max(variables, key=len)
    fixed_params = {"c[variableMeasured]": or_list("variableMeasured", [longest])}
    if facet_ids:
        fixed_params["c[facetId]"] = or_list("facetId", facet_ids)
    if time_period is not None:
        fixed_params["c[TIME_PERIOD]"] = time_period_param(time_period)

    def _query_len(chunk: Sequence[str]) -> int:
        params = {**fixed_params, **entity_params({role: chunk})}
        return len(str(httpx.QueryParams(params)))

    return pack_variable_chunks(
        places, budget=url_budget_bytes, query_len=_query_len, label="place"
    )


def pack_variable_chunks(
    variables: Sequence[str],
    *,
    budget: int,
    query_len: Callable[[Sequence[str]], int],
    label: str = "variable",
) -> list[tuple[str, ...]]:
    """Greedily pack items in order against the encoded query budget.

    Raises:
        SdmxQueryError: one item is over the budget.
    """
    chunks: list[tuple[str, ...]] = []
    current: list[str] = []
    for variable in variables:
        if query_len([*current, variable]) <= budget:
            current.append(variable)
            continue
        if current:
            chunks.append(tuple(current))
        current = [variable]
        if query_len(current) > budget:
            raise SdmxQueryError(
                f"SDMX {label} {variable!r} alone exceeds the URL budget of "
                f"{budget} bytes once the request's other fixed params are "
                "included; no single request can carry it"
            )
    if current:
        chunks.append(tuple(current))
    return chunks


def plan_variable_chunks(
    variables: Sequence[str],
    *,
    entities: Mapping[str, EntityFilter],
    facet_ids: Sequence[str] | None,
    time_period: Literal["LATEST"] | Sequence[str] | None,
    url_budget_bytes: int,
) -> list[tuple[str, ...]]:
    """Pack variables by encoded query-string cost, preserving order."""
    if not variables:
        raise SdmxQueryError("data() requires at least one variable")
    # Check before chunking, which would split a bare string character by character.
    _reject_bare_string(variables, label="variables")
    _reject_duplicate_variables(variables)
    if not entities:
        raise SdmxQueryError(
            "data() requires at least one entity filter; the mixer rejects a data request with none"
        )
    return plan_request_chunks(
        variables,
        entities=entities,
        facet_ids=facet_ids,
        time_period=time_period,
        url_budget_bytes=url_budget_bytes,
        lanes=1,
    )


def plan_availability_chunks(
    variables: Sequence[str],
    *,
    filters: Mapping[str, EntityFilter] | None,
    time_period: str | Sequence[str] | None,
    url_budget_bytes: int,
) -> list[tuple[str, ...]]:
    """Pack `/availability` variables against the URL budget."""
    # Check before packing, which would split a bare string character by character.
    _reject_bare_string(variables, label="variables")
    _reject_duplicate_variables(variables)
    fixed_params: dict[str, str] = {}
    if filters:
        fixed_params.update(entity_params(filters))
    if time_period is not None:
        fixed_params["c[TIME_PERIOD]"] = availability_time_period_param(time_period)

    def _query_len(chunk: Sequence[str]) -> int:
        params = {
            "c[variableMeasured]": or_list("variableMeasured", chunk),
            **fixed_params,
        }
        return len(str(httpx.QueryParams(params)))

    return pack_variable_chunks(variables, budget=url_budget_bytes, query_len=_query_len)


def entity_params(entities: Mapping[str, EntityFilter]) -> dict[str, str]:
    params: dict[str, str] = {}
    for role, filt in entities.items():
        validate_component_id(role, what="entity role")
        if isinstance(filt, ContainedIn):
            _check_filter_value(role, filt.parent)
            _check_filter_value(role, filt.child_type)
            params[f"c[{role}.containedInPlace+]"] = filt.parent
            params[f"c[{role}.typeOf]"] = filt.child_type
        else:
            refs = filt.members if isinstance(filt, Among) else filt
            if not refs:
                raise SdmxQueryError(f"entity role {role!r} has no values")
            params[f"c[{role}]"] = or_list(role, refs)
    return params


def or_list(label: str, values: Sequence[str]) -> str:
    _reject_bare_string(values, label=label)
    for value in values:
        _check_filter_value(label, value)
    return ",".join(values)


def time_period_param(time_period: Literal["LATEST"] | Sequence[str]) -> str:
    """Render `LATEST` or a period OR-list as `c[TIME_PERIOD]`."""
    if isinstance(time_period, str):
        if time_period != "LATEST":
            raise SdmxQueryError(
                f"time_period string value must be exactly 'LATEST', got {time_period!r}; "
                "pass a sequence of explicit period strings for anything else"
            )
        return time_period
    _reject_bare_string(time_period, label="time_period")
    if not time_period:
        raise SdmxQueryError("time_period sequence must not be empty")
    for value in time_period:
        if value == "LATEST":
            raise SdmxQueryError(
                "time_period sequence must not contain 'LATEST'; pass the literal "
                "string 'LATEST' alone instead of mixing it into a sequence"
            )
        _check_filter_value("TIME_PERIOD", value)
    return ",".join(time_period)


def availability_time_period_param(time_period: str | Sequence[str]) -> str:
    """Render exact periods as `c[TIME_PERIOD]`, deduplicated."""
    if isinstance(time_period, str):
        _check_availability_time_period_value(time_period)
        return time_period
    _reject_bare_string(time_period, label="time_period")
    if not time_period:
        raise SdmxUnsupportedFilterError(
            "SDMX availability time_period sequence must not be empty; pass "
            "an exact period string, a non-empty sequence of period "
            "strings, or omit time_period entirely for an unfiltered read",
            upstream_status=None,
        )
    deduped: list[str] = []
    seen: set[str] = set()
    for value in time_period:
        _check_availability_time_period_value(value)
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return ",".join(deduped)


def _check_availability_time_period_value(value: str) -> None:
    if not value.strip():
        raise SdmxUnsupportedFilterError(
            f"SDMX availability time_period value {value!r} must not be "
            "empty or whitespace-only; pass an exact period string, a "
            "non-empty sequence of period strings, or omit time_period "
            "entirely for an unfiltered read",
            upstream_status=None,
        )
    if value == "LATEST":
        raise SdmxUnsupportedFilterError(
            "SDMX availability time_period does not support the literal "
            "'LATEST' -- live-verified: the mixer returns 400 and requires "
            "explicit dates; pass an exact period string or a sequence of "
            "them instead",
            upstream_status=None,
        )
    if value.startswith(_TIME_PERIOD_OPERATOR_PREFIXES):
        raise SdmxUnsupportedFilterError(
            f"SDMX availability time_period value {value!r} uses a "
            "range-operator prefix -- live-verified: the mixer returns 501 "
            "for range operators on /availability; pass an exact period, "
            "or an OR-list of exact periods, instead",
            upstream_status=None,
        )
    _check_filter_value("TIME_PERIOD", value)


def _reject_bare_string(values: object, *, label: str) -> None:
    """A string satisfies `Sequence[str]` but would be joined character by character."""
    if isinstance(values, (str, bytes)):
        raise SdmxQueryError(
            f"{label!r} got a bare string/bytes ({values!r}); "
            "pass a list of strings, not a bare string"
        )


def _reject_duplicate_variables(variables: Sequence[str]) -> None:
    """The mixer collapses duplicates within a chunk, but across chunks the rows are fetched twice."""
    seen: set[str] = set()
    for variable in variables:
        if variable in seen:
            raise SdmxQueryError(
                f"variables repeats {variable!r} ({variables.count(variable)} times); "
                "a variable must appear at most once per request"
            )
        seen.add(variable)


def _check_filter_value(label: str, value: str) -> None:
    if "+" in value:
        raise SdmxQueryError(
            f"SDMX filter value for {label!r} contains '+': {value!r}; the mixer "
            "parses '+' as an (unimplemented) AND-filter separator"
        )
    if "," in value:
        raise SdmxQueryError(
            f"SDMX filter value for {label!r} contains ',': {value!r}; this client "
            "uses ',' to join OR-list values, so a raw value can't contain one"
        )


def validate_component_id(component_id: str, *, what: str) -> None:
    if not component_id or not all(ch.isalnum() or ch == "_" for ch in component_id):
        raise SdmxQueryError(f"invalid SDMX {what}: {component_id!r}")
