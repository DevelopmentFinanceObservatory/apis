"""The parsed door over parts whose answers are read from identities, so a test merges the
answers of chosen definitions: each part of the request is answered by a describe of its
identity, and the door combines them as it combines any parts."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from dfo_apis.search.models.request import (
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from search.engine.entry import described_dataset
from search.engine.entry.describe import DescribeEntry, DescribeInput
from search.engine.entry.params import EntryParams
from search.engine.events import Event
from search.engine.region.result import RegionResult
from tests.apis.search.support._harness import (
    FAKE_GRAPH,
    member_walk_reader,
    offline_events,
    offline_resolve,
)
from tests.fixtures import FakeGraph


class _Answered(Exception):
    """Ends a describe at its answer's region, before the region becomes a response."""

    def __init__(self, region: RegionResult) -> None:
        self.region = region


def _answered(region: RegionResult, **_assembly: Any) -> None:
    raise _Answered(region)


async def _region(identity: BaseIdentity, given: dict[str, Any]) -> RegionResult:
    """The region a describe of `identity` answers over the clients and options of `given`,
    the arguments of a leg (`pipeline.resolve_variable`)."""
    options = given["options"]
    events: AsyncGenerator[Event] = described_dataset.handle(
        DescribeInput(entry=DescribeEntry(identity_spec_id(identity), identity)),
        graph=given["graph"],
        sdmx=given["sdmx"],
        materialise_graph=options.materialise_graph,
        materialise_sdmx=options.materialise_sdmx,
        rate_cache=options.rate_cache,
        start_ms=0,
        params=EntryParams(
            identity_version=given["identity_version"],
            deadline=options.deadline or time.monotonic() + 30,
            max_candidates=5,
            pac=given["pac"],
            include_option_coverage=options.include_option_coverage,
            include_observations=options.include_observations,
            include_skills=False,
            skills_index=None,
            coverage=given["coverage"],
            binder=given["binder"],
        ),
    )
    try:
        async for _event in events:
            pass
    except _Answered as answered:
        return answered.region
    raise AssertionError("the describe answered no region")


@contextmanager
def _identity_parts(
    identities: Sequence[BaseIdentity], separate: Sequence[bool], options: ResolveOptions | None
) -> Iterator[ResolveRequest]:
    """A parsed request of one part per identity, each answered as a describe of it."""
    texts = [f"measure {chr(ord('a') + at)}" for at in range(len(identities))]
    by_text = dict(zip(texts, zip(identities, separate, strict=True), strict=True))

    async def leg(variable: str, **given: Any) -> RegionResult:
        identity, _separate = by_text[variable]
        return await _region(identity, given)

    parts = [ParsedPart(variable_text=text, separate=by_text[text][1]) for text in texts]
    with (
        patch("search.engine.fanout.resolve_variable", leg),
        patch.object(described_dataset, "assemble_region", _answered),
    ):
        yield ResolveRequest(input=ParsedInput(parts=parts), response_options=options)


def answered_together(
    identities: Sequence[BaseIdentity],
    options: ResolveOptions | None = None,
    *,
    separate: Sequence[bool] = (),
    **offline: Any,
) -> ResolveResponse:
    """The parsed door's answer to one part per identity, under the `offline_resolve`
    arguments `offline`. A part `separate` marks is compared with the others."""
    marks = separate or [False] * len(identities)
    with _identity_parts(identities, marks, options) as request:
        return offline_resolve(request, **_walked(offline))


def events_together(
    identities: Sequence[BaseIdentity], options: ResolveOptions | None = None, **offline: Any
) -> list[Event]:
    """Every event of `answered_together`'s request, under the `offline_events` arguments
    `offline`."""
    with _identity_parts(identities, [False] * len(identities), options) as request:
        return offline_events(request, **_walked(offline))


def _walked(offline: dict[str, Any]) -> dict[str, Any]:
    """`offline`, naming the mint's member enumeration over a fixture graph
    (`member_walk_reader`) where it names no `materialise_graph`, as `offline_resolve` does for
    a describe."""
    graph = offline.get("graph") or FAKE_GRAPH
    if offline.get("materialise_graph") is None and isinstance(graph, FakeGraph):
        return {**offline, "materialise_graph": member_walk_reader(graph)}
    return offline
