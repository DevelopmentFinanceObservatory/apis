"""Scripted raw_text readings: a `Target` on the parser contract, served to the Gemini
fallback (`parser_fallback.read_with_gemini`) in place of a recorded one.

Every raw_text query reads through the parser contract. With no parser service configured,
as in tests, the fallback asks the LLM for a `Target`, so a test scripts the reading by
answering that schema (`ReadingLLM`) and leaves the rest to the recorded bank or its own
answers. Where the test cannot hand the request its LLM, as through the app,
`patch_reading` answers the fallback's read itself.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import FallbackRead, fallback_reader
from dfo_apis.search.runtime.config import settings
from search.engine.entry.interpreted import ReaderContext
from tests.fixtures import FakeLLM

_NO_USAGE = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


def target(
    kind: str = "resolution",
    *,
    measures: Sequence[str | Mapping[str, Any]] = (),
    entities: Sequence[str | Mapping[str, Any]] = (),
    **top: Any,
) -> dict[str, Any]:
    """A reading of `kind`: one part per measure, a bare string naming the part's measure,
    and the request-wide entities, a bare string naming the entity's text. `top` adds
    other top-level fields (`dates`, `analysis`)."""
    return {
        "kind": kind,
        "parts": [{"measure": m} if isinstance(m, str) else dict(m) for m in measures],
        "entities": [{"text": e} if isinstance(e, str) else dict(e) for e in entities],
        **top,
    }


def entity(text: str, role: str | None = None, *, excluded: bool = False) -> dict[str, Any]:
    """A `TargetEntity` naming `text`, on the `role` side of a flow (origin or
    destination). A part lists the axes it asks member by member in its own `members`."""
    out: dict[str, Any] = {"text": text}
    if role is not None:
        out["role"] = role
    if excluded:
        out["excluded"] = True
    return out


def date(
    kind: str, start: str | None = None, end: str | None = None, *, years: int | None = None
) -> dict[str, Any]:
    """A `TargetDate` of `kind`: a point names its year as `start`."""
    fields = {"start": start, "end": end, "years": years}
    return {"kind": kind, **{name: value for name, value in fields.items() if value is not None}}


HEALTH_ODA = {
    "kind": "resolution",
    "parts": [{"measure": "health ODA grants"}],
    "entities": [
        {"text": "USA", "role": "origin"},
        {"text": "Ethiopia", "role": "destination"},
    ],
}
"""The reading of "health ODA grants from USA to Ethiopia", the data-bearing query of the
offline fixtures."""

COMMON_READINGS: dict[str, dict[str, Any]] = {
    "health ODA grants from USA to Ethiopia": HEALTH_ODA,
    "health ODA grants to Ethiopia": target(
        measures=["health ODA grants"], entities=[entity("Ethiopia", "destination")]
    ),
    "fertility rate in Kenya": target(measures=["fertility rate"], entities=["Kenya"]),
    "total population India": target(measures=["total population"], entities=["India"]),
    "teacher count in Nauru": target(measures=["teacher count"], entities=["Nauru"]),
    "population of Kenya": target(measures=["population"], entities=["Kenya"]),
    "population and GDP in Brazil": target(measures=["population", "GDP"], entities=["Brazil"]),
}
"""Readings of the queries the door tests post most, which `script_readings` answers for
the tests that take the `common_readings` fixture."""


def query_of(prompt: str) -> str:
    """The query a fallback message (`parser_contract.fallback_message`) asks about."""
    start = prompt.index('"')
    query, _end = json.JSONDecoder().raw_decode(prompt[start:])
    return query


class ReadingLLM(FakeLLM):
    """Answers the contract prompt with `reading`, one reading for every query or one per
    query by its text, and every other schema from `responses`, else the recorded bank.

    `schemas` lists the name of each schema asked for, in order, and `queries` each query
    the fallback read."""

    def __init__(
        self,
        reading: Mapping[str, Any] | Mapping[str, Mapping[str, Any]],
        *,
        per_query: bool = False,
        responses: dict | None = None,
    ) -> None:
        super().__init__(responses)
        self._reading = reading
        self._per_query = per_query
        self.schemas: list[str] = []
        self.queries: list[str] = []

    def reading_of(self, query: str) -> Mapping[str, Any]:
        """The reading `query` gets."""
        if self._per_query:
            return self._reading[query]  # type: ignore[return-value]  # a per-query map
        return self._reading

    async def generate_structured(self, *, prompt: str, system: str, schema):
        self.schemas.append(schema.__name__)
        if schema is Target:
            query = query_of(prompt)
            self.queries.append(query)
            return Target.model_validate(self.reading_of(query)), dict(_NO_USAGE)
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


READ_WITH_GEMINI = "search.engine.entry.parser_read.read_with_gemini"
"""Where raw_text calls the fallback, the target `fallback_read` replaces."""


def fallback_read(
    reading: Mapping[str, Any] | Callable[[str], Awaitable[Mapping[str, Any]]],
    *,
    queries: list[str] | None = None,
) -> Callable[..., Awaitable[FallbackRead]]:
    """A stand-in for `read_with_gemini` answering every query with `reading`, or with what
    `reading` awaits for the query, at no usage. It appends each query it reads to
    `queries`."""

    async def read(query: str, *, year: int, llm: object) -> FallbackRead:
        if queries is not None:
            queries.append(query)
        answer = await reading(query) if callable(reading) else reading
        reader = fallback_reader(settings().parser_fallback_model)
        return FallbackRead(target=Target.model_validate(answer), reader=reader, usage=None)

    return read


def patch_reading(
    monkeypatch: pytest.MonkeyPatch,
    reading: Mapping[str, Any] | Callable[[str], Awaitable[Mapping[str, Any]]],
) -> list[str]:
    """Answer every fallback read with `reading` (`fallback_read`). Returns the queries
    read, in order."""
    queries: list[str] = []
    monkeypatch.setattr(READ_WITH_GEMINI, fallback_read(reading, queries=queries))
    return queries


def script_readings(
    monkeypatch: pytest.MonkeyPatch, readings: Mapping[str, Mapping[str, Any]]
) -> None:
    """Answer the fallback read of each query in `readings` with its reading, and read any
    other query through the real fallback on the request's LLM."""
    from search.engine.entry import parser_read

    real = parser_read.read_with_gemini

    async def read(query: str, *, year: int, llm: Any) -> FallbackRead:
        if query in readings:
            return await fallback_read(readings[query])(query, year=year, llm=llm)
        return await real(query, year=year, llm=llm)

    monkeypatch.setattr(READ_WITH_GEMINI, read)


def reader_of(query: str | None) -> ReaderContext | None:
    """The parser service as the reader of `query`, None for a client's post."""
    return None if query is None else ReaderContext(query=query, reader="parser")
