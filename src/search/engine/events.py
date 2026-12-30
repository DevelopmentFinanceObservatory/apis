"""The events one resolve yields (`core.resolve_events`): what it read of the question before
its parts run, then its response and its health.

The module is under `search.engine` because `ExtractedDate` is engine-specific and the
engine package requires the `engine` extra.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.search.models.response import (
    ResolveResponse,
    StudioRoute,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate


class InterpretationEvent(BaseModel):
    """The query's reading; fires once, right after the extract step succeeds.

    It carries the request's door-time reading, before any part's recall."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["interpretation"] = "interpretation"
    variables: list[str]
    entities: list[str]
    dates: list[ExtractedDate]
    expected_results: int = Field(
        description="== len(variables) after the SEARCH_MAX_VARIABLES clamp"
    )
    part_texts: list[str] = Field(
        exclude=True,
        description=(
            "the text each part answers, in order, which the part's `variable_text` echoes;"
            " `variables` may add qualifier phrases to it. A dump leaves it out."
        ),
    )


class RouteEvent(BaseModel):
    """The router's offer to send the question to Studio (`StudioRoute`, mode 'offer').

    Fires at most once, on a raw_text request that set `studio_routing`, after the extract
    step and before the interpretation, and the run goes on to its answer, whose response
    carries the same route. A layer-1 cache hit on such an answer yields it before
    the response. An 'auto' route does not yield the event, since the response it ends with
    has it.
    `probability` is the router's probability when one exists. A route read by the parser
    service or its fallback (`parsed.studio_route`) states none."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["route"] = "route"
    target: Literal["studio"] = "studio"
    mode: Literal["offer"] = "offer"
    probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "the router's probability that the question belongs in Studio, omitted when the "
            "route states none, as a route read by the parser service does"
        ),
    )
    trace_id: str = Field(
        description="the request's trace id, the one its response states as diagnostics.trace_id"
    )

    @classmethod
    def of(cls, route: StudioRoute, *, trace_id: str) -> RouteEvent:
        """The event announcing the offer `route` of the request traced as `trace_id`.

        Raises:
            ValueError: `route` is not an offer.
        """
        if route.mode != "offer":
            raise ValueError(f"not an offer: {route!r}")
        return cls(probability=route.probability, trace_id=trace_id)


class ResponseEvent(BaseModel):
    """The full ResolveResponse — the answer the run ends with."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["response"] = "response"
    response: ResolveResponse


class DoneEvent(BaseModel):
    """The run's health, after its response."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["done"] = "done"
    timed_out: bool = Field(
        default=False, description="the soft deadline cut a part, which the response states"
    )
    degraded_leg: bool = Field(
        description="a leg of the answer stands on less than a later request may read"
    )


Event = InterpretationEvent | RouteEvent | ResponseEvent | DoneEvent
