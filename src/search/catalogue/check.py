"""Checks an example against the search engine.

A run passes only when the answer is one definite part for the example's `StatVar` and that place
alone, its preview has points reporting on it in that role, and it does not depart from the sentence
in a way that changes what it shows. A run that failed in the engine is tried once more, since that
says nothing about the example. An input refusal fails at once, being deterministic.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

from dfo_apis.search.models.parts.refusing_departures import REFUSING_DEPARTURES
from dfo_apis.search.models.request import (
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.terms.vocab import (
    DepartureCode,
    EntityRoleKey,
    ObservationsOmissionReason,
)
from dfo_data_tools.indexes.series_coverage.coverage_types import COVERAGE_ROLE_AXES, Role
from search.catalogue.examples import Example

ROLE_KEYS: Final[Mapping[Role | None, EntityRoleKey]] = {
    None: "observationAbout",
    **COVERAGE_ROLE_AXES,
}
"""An example with no role names the place its data is about."""

TEST_PLACES: Final[tuple[str, ...]] = ("country/TUV", "country/GEO")
"""A small country and one whose name is ambiguous."""

type Resolve = Callable[[ResolveRequest], Awaitable[ResolveResponse]]
type RunFailure = Literal[
    "engine_error",
    "engine_refused",
    "timed_out",
    "place_unnamed",
    "not_a_resolution",
    "multiple_parts",
    "no_definite_part",
    "stat_var_not_elected",
    "scope_mismatch",
    "departed",
    "preview_failed",
    "preview_empty",
    "preview_scope_mismatch",
]


DATA_DESCRIBING_DEPARTURES: Final[frozenset[DepartureCode]] = frozenset(
    {
        "modelled_values",
        "group_read_as_members",
        "whole_total_read",
        "whole_total_unpublished",
        "official_donors_read",
        "direction_inferred",
        "organisation_read_as_party",
        "scope_limited",
        "core_contribution_read",
        "dataset_defaulted",
        "codes_summed",
    }
)
"""Departures that describe the data shown without changing what was asked, so an example may have
them.
"""

INFRA_FAILURES: Final[frozenset[RunFailure]] = frozenset(
    {"engine_error", "timed_out", "preview_failed"}
)
EMPTY_PREVIEW_REASONS: Final[frozenset[ObservationsOmissionReason]] = frozenset(
    {
        "observations_no_points",
        "observations_nothing_to_probe",
        "observations_no_matching_source",
        "observations_no_dispatchable_facet",
        "observations_windowed_scope_unsupported",
        "observations_converted_scope_unsupported",
        "observations_preview_too_large",
        "observations_withdrawn",
    }
)
"""Omission reasons that mean the same empty preview on every try. Every other reason, new ones
included, is a failed read: taking a failed read for an empty preview would drop the line without
a retry and could record a refusal that blocks the next builds.
"""


@dataclass(frozen=True, slots=True)
class FailedRun:
    place: str
    text: str | None
    reason: RunFailure
    stat_vars: tuple[str, ...] = ()
    detail: str | None = None


def check_places(example: Example, places_with_data: frozenset[str]) -> tuple[str, ...]:
    tests = (place for place in TEST_PLACES if place in places_with_data)
    return tuple(dict.fromkeys((example.place, *tests)))


async def check_example(
    example: Example, *, places: tuple[str, ...], names: Mapping[str, str], resolve: Resolve
) -> list[FailedRun]:
    """The failed runs in `places` order, empty when the example passes."""
    results = await asyncio.gather(
        *(_run(example, place=place, names=names, resolve=resolve) for place in places)
    )
    return [failure for failure in results if failure is not None]


async def _run(
    example: Example, *, place: str, names: Mapping[str, str], resolve: Resolve
) -> FailedRun | None:
    name = names.get(place)
    if name is None:
        return FailedRun(place=place, text=None, reason="place_unnamed")
    text = example.text(name)
    request = ResolveRequest.model_validate(
        {
            "input": {"kind": "raw_text", "query": text},
            "response_options": {"include_observations": True},
        }
    )
    failure = await _attempt(example, place=place, text=text, request=request, resolve=resolve)
    if failure is not None and failure.reason in INFRA_FAILURES:
        failure = await _attempt(example, place=place, text=text, request=request, resolve=resolve)
    return failure


async def _attempt(
    example: Example, *, place: str, text: str, request: ResolveRequest, resolve: Resolve
) -> FailedRun | None:
    try:
        response = await resolve(request)
    except Exception as exc:
        # The engine's imports are heavy, and a resolve that raised has loaded them.
        from dfo_apis.search.runtime.errors import EngineInputError

        if isinstance(exc, EngineInputError):
            return FailedRun(
                place=place, text=text, reason="engine_refused", detail=exc.code or repr(exc)
            )
        return FailedRun(place=place, text=text, reason="engine_error", detail=repr(exc))
    if response.diagnostics.timed_out:
        return FailedRun(place=place, text=text, reason="timed_out")
    reason, stat_vars, detail = judge(
        response, stat_var=example.stat_var, place=place, role=ROLE_KEYS[example.role]
    )
    if reason is None:
        return None
    return FailedRun(place=place, text=text, reason=reason, stat_vars=stat_vars, detail=detail)


def judge(
    response: ResolveResponse, *, stat_var: str, place: str, role: EntityRoleKey
) -> tuple[RunFailure | None, tuple[str, ...], str | None]:
    """Why `response` fails the check, or None, with the `StatVar`s its definite parts resolved and
    a detail for a `departed` failure.
    """
    if not isinstance(response, Resolution):
        return "not_a_resolution", (), None
    definite = [part for part in response.parts if isinstance(part, DefinitePart)]
    elected = tuple(
        dict.fromkeys(sv.ref.ref for part in definite for sv in part.spec.resolved.members)
    )
    if len(response.parts) > 1:
        return "multiple_parts", elected, None
    if not definite:
        return "no_definite_part", elected, None
    if stat_var not in elected:
        return "stat_var_not_elected", elected, None
    resolved = definite[0].spec.resolved
    if {entity.ref for entity in resolved.entities if entity.role == role} != {place}:
        return "scope_mismatch", elected, None
    departed = dict.fromkeys(
        departure.code
        for departure in definite[0].departures
        if departure.code in REFUSING_DEPARTURES
    )
    if departed:
        return "departed", elected, ", ".join(departed)
    return _preview_failure(resolved.observations, place=place, role=role), elected, None


def _preview_failure(
    observations: SpecObservations | None, *, place: str, role: EntityRoleKey
) -> RunFailure | None:
    if observations is None:
        return "preview_empty"
    if observations.omitted is not None:
        if observations.omitted.reason in EMPTY_PREVIEW_REASONS:
            return "preview_empty"
        return "preview_failed"
    shown = [series for series in observations.series if series.points]
    if not shown:
        return "preview_empty"
    if not all(
        any(entity.role == role and entity.ref == place for entity in series.entities)
        for series in shown
    ):
        return "preview_scope_mismatch"
    return None


__all__ = [
    "DATA_DESCRIBING_DEPARTURES",
    "EMPTY_PREVIEW_REASONS",
    "INFRA_FAILURES",
    "ROLE_KEYS",
    "TEST_PLACES",
    "FailedRun",
    "Resolve",
    "RunFailure",
    "check_example",
    "check_places",
    "judge",
]
