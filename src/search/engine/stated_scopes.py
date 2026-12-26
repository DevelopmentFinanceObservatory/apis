"""Read the scope of each text in a batch without a graph or model call."""

from __future__ import annotations

from pydantic import ValidationError

from dfo_apis.search.models.spec.scope import TextOrigin
from dfo_apis.search.models.stated_scope import (
    StatedScopeEntry,
    StatedScopeReading,
    StatedScopeRequest,
    StatedScopeResponse,
)
from dfo_apis.search.reading.matches.stated_scope import read_stated_scope
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError


def read_scopes(body: StatedScopeRequest) -> StatedScopeResponse:
    limit = settings().max_query_chars
    for i, text in enumerate(body.texts):
        if len(text) > limit:
            raise EngineInputError(
                f"A text exceeds this deployment's {limit}-character limit.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            )
    readings = []
    for i, text in enumerate(body.texts):
        try:
            stated = read_stated_scope(normalise_query(text))
        except ValidationError as error:
            # A scope phrase longer than an origin can quote (one unbroken word beside a cue).
            raise EngineInputError(
                "A text names a scope phrase too long to quote.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            ) from error
        readings.append(
            StatedScopeReading(
                entries=[
                    StatedScopeEntry(axis=e.axis, option_id=e.option_id, origin=e.origin)
                    for e in stated.entries
                    if isinstance(e.origin, TextOrigin)
                ],
                total=stated.total,
                mentions=list(stated.mentions),
                sums_providers=stated.sums_providers,
                named_years=list(stated.named_years),
                projection=stated.projection,
            )
        )
    return StatedScopeResponse(readings=readings)
