"""Read every reading of an ambiguous name as a separate question, so the v2 answer offers the
readings that answer as candidates.

An `entity_ambiguous` part has one ready one-part parsed request per reading
(`NoData.options`, grouped by `entity_choice`). `expand_candidates` runs a part's readings
concurrently through `run`, in resolver order and at most the candidate cap of the part, and
stops at the deadline. A reading that comes back definite becomes a candidate naming its
dataset (`projection.project`). A refused reading is dropped. A part with no definite
reading stays `no_data`, and its re-asks stay its alternatives.

Two ambiguous names in one part multiply. An option settles one name and asks the other
again with the first pick kept, so a first-name reading runs, and the re-asks it returns run
in turn. The readings are ordered by the first name's choice, then the second's, and the
same cap cuts the product.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import cast

from dfo_apis.search.models.doors.outcomes import NoDataOption
from dfo_apis.search.models.doors.request import ParsedInput
from dfo_apis.search.models.doors.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
    ResolveResponse,
)
from dfo_apis.v2.answer.candidates import Expanded, PartReadings
from dfo_apis.v2.answer.projection import MAX_CANDIDATES, MAX_CANDIDATES_ALONE
from search.engine.withheld_figures import withhold, withhold_part
from search.engine.withheld_options import Picks

logger = logging.getLogger(__name__)

type Run = Callable[[ParsedInput], Awaitable[ResolveResponse]]
"""Resolves one ready parsed request with the asking request's options and dependencies,
and returns its buffered response."""

type Position = tuple[int, ...]
"""A reading's place in the product of the part's names: its choice for each name."""


@dataclass(slots=True)
class _Sink:
    """What a part's runs found: the definite readings by position, and whether a run
    failed."""

    definite: dict[Position, DefinitePart] = field(default_factory=dict)
    failed: bool = False


async def expand_candidates(response: ResolveResponse, *, run: Run, deadline: float) -> Expanded:
    """`response` with the readings of every `entity_ambiguous` part, read by `run` before
    `deadline` (a `time.monotonic()` value). Runs unfinished at the deadline are cancelled,
    and every part with a run cut there is marked partial."""
    if not isinstance(response, Resolution):
        return Expanded(response=response)
    cap = MAX_CANDIDATES_ALONE if len(response.parts) == 1 else MAX_CANDIDATES
    sinks: dict[int, _Sink] = {}
    totals: dict[int, int] = {}
    tasks: dict[int, asyncio.Task[None]] = {}
    for index, part in enumerate(response.parts):
        groups = _ambiguous_groups(part)
        if not groups:
            continue
        sinks[index] = _Sink()
        totals[index] = math.prod(len(g) for g in groups)
        tasks[index] = asyncio.create_task(_read(groups, (), cap, run, sinks[index]))
    if not tasks:
        return Expanded(response=response)
    pending: set[asyncio.Task[None]] = set(tasks.values())
    try:
        _, pending = await asyncio.wait(tasks.values(), timeout=max(deadline - time.monotonic(), 0))
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    readings = {
        index: PartReadings(
            definite=tuple(sink.definite[k] for k in sorted(sink.definite)),
            total=totals[index],
            partial=tasks[index] in pending or sink.failed,
        )
        for index, sink in sinks.items()
    }
    return Expanded(response=response, readings=readings)


def _ambiguous_groups(part: object) -> list[list[NoDataOption]]:
    """The re-asks of an `entity_ambiguous` part, one list per ambiguous name in query
    order, in resolver order. Empty for every other part."""
    if not isinstance(part, NoDataPart) or part.no_data.reason != "entity_ambiguous":
        return []
    groups: dict[int, list[NoDataOption]] = {}
    for option in part.no_data.options:
        if option.entity_choice is not None:
            groups.setdefault(option.entity_choice, []).append(option)
    return [groups[k] for k in sorted(groups)]


async def _read(
    groups: Sequence[Sequence[NoDataOption]],
    prefix: Position,
    budget: int,
    run: Run,
    sink: _Sink,
) -> None:
    """Read the first name's choices concurrently, with as many of the later names'
    readings as `budget` leaves it, in product order."""
    first, rest = groups[0], groups[1:]
    per_choice = math.prod(len(g) for g in rest)
    reads = []
    for i, option in enumerate(first):
        share = min(per_choice, budget - i * per_choice)
        if share <= 0:
            break
        reads.append(_read_one(option, rest, (*prefix, i), share, run, sink))
    await asyncio.gather(*reads)


async def _read_one(
    option: NoDataOption,
    rest: Sequence[Sequence[NoDataOption]],
    position: Position,
    budget: int,
    run: Run,
    sink: _Sink,
) -> None:
    """Run one re-ask. A definite answer is a reading. An answer that asks a later name
    again reads that name's choices in turn. Any other answer is a refused reading."""
    try:
        response = await run(option.data_query)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("a reading of an ambiguous name failed: %s", option.label)
        sink.failed = True
        return
    if not isinstance(response, Resolution) or len(response.parts) != 1:
        return
    (part,) = response.parts
    if isinstance(part, DefinitePart):
        sink.definite[position] = part
        return
    if rest and (later := _ambiguous_groups(part)):
        await _read(later, position, budget, run, sink)


def withheld(expanded: Expanded, withdrawn: frozenset[str] | None) -> Expanded:
    """`expanded` without the figures of the datasets `withdrawn`, or of every dataset when it
    is None (`search.engine.withheld_figures.withhold`), its readings included."""
    with Picks() as picks:
        return Expanded(
            withhold(expanded.response, withdrawn, picks).shown,
            {
                index: replace(
                    readings,
                    definite=tuple(
                        cast("DefinitePart", withhold_part(part, withdrawn, picks).shown)
                        for part in readings.definite
                    ),
                )
                for index, readings in expanded.readings.items()
            },
        )
