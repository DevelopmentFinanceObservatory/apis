"""Read every reading of an ambiguous name as a separate question, so the v2 answer offers the
readings that answer as candidates.

An `entity_ambiguous` part has one ready one-part parsed request per reading
(`NoData.options`, grouped by `entity_choice`). `expand_candidates` runs a part's readings
concurrently through `run`, in resolver order and at most the candidate cap of the part, and
stops at the deadline. A reading that comes back definite becomes a candidate naming its
dataset (`projection.project`). A refused reading is dropped. A part with no definite
reading stays `no_data`, and its re-asks stay its alternatives.

A part refused on a name that can mean several sectors (`sector_choices.sector_readings`) is read
the same way, one question per combination of meanings, and its sentence says what the name can
mean. Where one meaning answered and no other has figures, the part is that answer, and a
departure names the others. Where every one was refused, the part is the refusal of the first.
Where none answered and one did not finish, the part offers the meanings as re-asks.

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

from dfo_apis.search.models.outcomes import NoDataOption
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.request import ParsedInput
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.terms.grammar import SentenceToken
from dfo_apis.search.models.terms.vocab import DEPARTURE_ORDER
from dfo_apis.search.render.parts.envelope import compose_envelope_sentence, part_sentence_plan
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.render.tokens import sentence_from_plan
from dfo_apis.v2.answer.candidates import Expanded, PartReadings
from dfo_apis.v2.answer.projection import MAX_CANDIDATES, MAX_CANDIDATES_ALONE
from search.engine.sector_choices import NamedChoice, sector_readings
from search.engine.withheld_figures import Rows, renderable, uncompared, withhold, withhold_part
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
    failed, and the refused readings."""

    definite: dict[Position, DefinitePart] = field(default_factory=dict)
    refused: dict[Position, NoDataPart] = field(default_factory=dict)
    failed: bool = False


async def expand_candidates(response: ResolveResponse, *, run: Run, deadline: float) -> Expanded:
    """`response` with the readings of every part an ambiguous name refused, read by `run` before
    `deadline` (a `time.monotonic()` value). Runs unfinished at the deadline are cancelled,
    and every part with a run cut there is marked partial."""
    if not isinstance(response, Resolution):
        return Expanded(response=response)
    cap = MAX_CANDIDATES_ALONE if len(response.parts) == 1 else MAX_CANDIDATES
    sinks: dict[int, _Sink] = {}
    totals: dict[int, int] = {}
    tasks: dict[int, asyncio.Task[None]] = {}
    sectors: dict[int, _Sectors] = {}
    for index, part in enumerate(response.parts):
        groups = _ambiguous_groups(part)
        if named := _sectors(part):
            sectors[index] = named
            groups = [named.options]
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
    if not sectors:
        return Expanded(response=response, readings=readings)
    parts = list(response.parts)
    for index, named in sectors.items():
        parts[index], readings[index] = named.settled(sinks[index], readings[index])
    plan = _answer_plan(parts)
    sentence = sentence_from_plan(plan) if plan else None
    update = {"parts": parts, "rendered_sentence": sentence, "sentence_plan": plan}
    return Expanded(response=response.model_copy(update=update), readings=readings)


def _answer_plan(parts: list[Part]) -> list[SentenceToken] | None:
    """The sentence over `parts`. A definite reading can come from the response cache, whose Specs
    lack what the renderer reads (`renderable`), so a lone one keeps its own sentence."""
    if len(parts) == 1 and isinstance(part := parts[0], DefinitePart):
        return part_sentence_plan(
            part.spec.resolved.sentence_plan or (),
            [departure.text for departure in part.departures],
            [assumption.text for assumption in part.assumptions],
        )
    composed = compose_envelope_sentence(
        [
            part.model_copy(update={"spec": renderable(part.spec)})
            if isinstance(part, DefinitePart)
            else part
            for part in parts
        ]
    )
    return composed[1] if composed else None


@dataclass(frozen=True, slots=True)
class _Sectors:
    """A part refused on names that can mean several sectors, and one re-ask per combination of
    their meanings."""

    part: NoDataPart
    named: tuple[NamedChoice, ...]
    options: list[NoDataOption]

    def settled(self, sink: _Sink, readings: PartReadings) -> tuple[Part, PartReadings]:
        """The part the readings `sink` holds leave, with the readings to offer beside it."""
        refused = sink.refused
        cut = any(part.no_data.reason == "timed_out" for part in refused.values())
        readings = replace(readings, partial=readings.partial or cut)
        every = not readings.partial and len(sink.definite) + len(refused) == len(self.options)
        empty = all(part.no_data.reason in _WITHOUT_FIGURES for part in refused.values())
        names = join_labels([f'"{name.text}"' for name in self.named])
        labels = [option.label for option in self.options]
        if every and empty and len(sink.definite) == 1:
            (((position,), part),) = sink.definite.items()
            others = labels[:position] + labels[position + 1 :]
            departure = Departure(
                code="measure_not_applied",
                asked=names.replace('"', ""),
                shown=labels[position].replace('"', ""),
                text=(
                    f"Here {names} means {labels[position]}. It can also mean "
                    f"{_either(others)}, but Search found no figures for this question "
                    f"under {'that sector' if len(others) == 1 else 'those sectors'}."
                ),
            )
            order = DEPARTURE_ORDER.index
            departures = sorted([*part.departures, departure], key=lambda d: order(d.code))
            update = {"departures": departures, "variable_text": self.part.variable_text}
            return part.model_copy(update=update), replace(readings, definite=())
        if every and not sink.definite:
            found = "found no figures for" if empty else "could not answer"
            text = (
                f"{names} can mean {_either(labels)}. Search {found} this question "
                f"under {'either' if len(labels) == 2 else 'any'} of them."
            )
            return self._stating(text, refused[min(refused)]), readings
        meanings = [
            f'"{name.text}" can mean {_COUNTS[len(name.choice.readings)]}' for name in self.named
        ]
        # The candidates apply the name, so no departure says that it was left out.
        part = self.part
        if sink.definite:
            bound = part.no_data.model_copy(update={"unbound_qualifiers": []})
            stated = [
                d for d in part.departures if not any(n.text in (d.asked or "") for n in self.named)
            ]
            part = part.model_copy(update={"no_data": bound, "departures": stated})
        else:
            offered = part.no_data.model_copy(update={"options": self.options})
            part = part.model_copy(update={"no_data": offered})
        return self._stating(f"{join_labels(meanings)}.", part), readings

    def _stating(self, text: str, part: NoDataPart) -> NoDataPart:
        plan = [SentenceToken(kind="text", text=text)]
        update = {"rendered_sentence": text, "sentence_plan": plan}
        return part.model_copy(update={**update, "variable_text": self.part.variable_text})


_WITHOUT_FIGURES = ("no_observations", "variable_not_resolved")
"""The reasons of a sector no figures are held for: none at all, or none for the place or years."""

_COUNTS = {1: "one sector", 2: "two sectors", 3: "three sectors"}


def _either(labels: list[str]) -> str:
    """`labels` as alternatives: "a", "a or b", "a, b, or c"."""
    if len(labels) < 3:
        return " or ".join(labels)
    return f"{', '.join(labels[:-1])}, or {labels[-1]}"


def _sectors(part: Part) -> _Sectors | None:
    """The names of several sectors `part` was refused on, None for every other part."""
    if not isinstance(part, NoDataPart) or part.no_data.reason != "qualifier_not_bound":
        return None
    named, asked = sector_readings(part.restatement) if part.restatement else ((), [])
    options = [
        NoDataOption(
            mentions=[name.text for name in named],
            label=label,
            data_query=ParsedInput(parts=[reading]),
        )
        for label, reading in asked
    ]
    return _Sectors(part, named, options) if options else None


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
    elif isinstance(part, NoDataPart):
        sink.refused[position] = part


def withheld(
    expanded: Expanded,
    withdrawn: frozenset[str] | None,
    *,
    rows: Rows = frozenset(),
    compared: Sequence[str] = (),
) -> Expanded:
    """`expanded` without the figures of the datasets `withdrawn` and of those that preview one of
    `rows`, or of every dataset when `withdrawn` is None (`search.engine.withheld_figures.withhold`), its
    readings included. `compared` is the variables it read its previews for (`uncompared`)."""
    answered = expanded.response.parts if isinstance(expanded.response, Resolution) else ()
    definite = [part for readings in expanded.readings.values() for part in readings.definite]
    previews = uncompared([*answered, *definite], rows, compared)
    with Picks() as picks:
        return Expanded(
            withhold(expanded.response, withdrawn, picks, rows=rows, previews=previews).shown,
            {
                index: replace(
                    readings,
                    definite=tuple(
                        cast(
                            "DefinitePart",
                            withhold_part(
                                part, withdrawn, picks, rows=rows, previews=previews
                            ).shown,
                        )
                        for part in readings.definite
                    ),
                )
                for index, readings in expanded.readings.items()
            },
        )
