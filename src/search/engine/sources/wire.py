"""The sources a part lists on the wire (`DefinitePart.sources`, `NoDataPart.sources`).

Each part's rows mint from its origin (`mint.mint_sources`), and a definite part adds the
other publishers of its own StatVars: those its origin's Spec listed in its provenance
`facet_options` (`PartOrigin.publishers`), then its own Spec's. A row's request posts every
part of the response, so the rows are built once every part is: the entry doors list them
on the assembled response, off the event loop (`response_with_sources`), with this part as
the row's identity entry, carrying the origin, and every other part as the entry that keeps
its answer. A part's offered equivalent rows are also listed in the deprecated
`dataset_options` shape (`models.response.dataset_options`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from pydantic import ValidationError

from code_index.shared import get_index
from search.engine.asked import part_asked
from search.engine.envelope import now_ms, with_step_timing
from search.engine.spec_id import identity_spec_id
from search.models import (
    _PARSED_MAX_RAW_QUERY_CHARS,
    BaseIdentity,
    DatasetResubmitInput,
    DefinitePart,
    EntityGroup,
    EntityRoleKey,
    IdentityBindingValue,
    NoDataPart,
    OriginPublisher,
    Part,
    PartOrigin,
    PartSource,
    PartSourceYears,
    QueryEcho,
    Resolution,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitEntry,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
    Spec,
)
from search.models.response import dataset_options
from search.scope.composite import composite_exclusions
from series_coverage.shared import CoverageSnapshot

from .mint import GreyedSource, MintedSource, mint_sources

if TYPE_CHECKING:
    from search.engine.region import RegionResult

logger = logging.getLogger(__name__)

SOURCES_STEP = "sources"
"""The `timing_ms.by_step` key booking the time a response's sources took to mint."""

DEFAULT_KEY = "default"
"""The `key` of a part's default row (`_default_row`)."""

DEFAULT_LABEL = "Default source"
"""The `label` of a part's default row."""


def response_with_sources(
    response: Resolution, regions: Sequence[RegionResult], *, coverage: CoverageSnapshot
) -> Resolution:
    """`response` with each part's `sources` (`with_sources`), read from what its region in
    `regions`, given in part order, gives (`part_reading`), and the time the mint took
    booked under `sources` in `diagnostics.timing_ms.by_step`. Reads coverage and scans the
    code index's rows, so callers run it off the event loop."""
    started = now_ms()
    readings = [
        part_reading(region, part) for region, part in zip(regions, response.parts, strict=True)
    ]
    parts = with_sources(
        list(response.parts), readings, echo=response.query_echo, coverage=coverage
    )
    listed = response.model_copy(update={"parts": parts})
    return with_step_timing(listed, SOURCES_STEP, now_ms() - started)


@dataclass(frozen=True, slots=True)
class PartReading:
    """The answers a part's rows read. `origin` is the first answer its rows mint from, None
    for a part that lists none. `current` is a definite part's own answer as this response
    gives it, before any same-shape merge: its region's own Spec's identity and groups, its
    assumptions, `asked` and the publishers its Spec lists. A row of a part this one folded
    into posts it, beside its origin, so the part keeps its answer and its menu, and
    `answered` is that Spec's spec_id, the one a minted row of the answer states. Both None
    for every other part. `excluded` are the provenances the part's source mentions exclude
    that a composite reads as a component table (`DefinitePart.excluded_sources`,
    `composite.composite_exclusions`), which every request of its rows echoes."""

    origin: PartOrigin | None
    current: PartOrigin | None = None
    answered: str | None = None
    excluded: frozenset[str] = frozenset()


def part_reading(region: RegionResult, part: Part) -> PartReading:
    """What `part`'s rows read (`PartReading`). Its origin is the one a dataset_resubmit
    identity entry switched it from (`Part.origin`); else a definite part's own answer,
    read from its region's own Spec, since a same-shape merge gives the part the merged
    one; else a no_observations refusal's flagged series, with the part's assumptions and
    what its request asked of its measure and window (`asked.part_asked`), so an open role
    the refusal filled reads as filled (`mint._asked_open_roles`). None for every other
    part."""
    current, answered = _current(region, part)
    excluded = (
        frozenset(part.excluded_sources)
        if isinstance(part, DefinitePart)
        else frozenset(composite_exclusions(region.excluded_sources, get_index()))
    )
    if part.origin is not None:
        return PartReading(
            origin=part.origin, current=current, answered=answered, excluded=excluded
        )
    if isinstance(part, DefinitePart):
        return PartReading(origin=current, current=current, answered=answered, excluded=excluded)
    if (
        not isinstance(part, NoDataPart)
        or part.no_data.reason != "no_observations"
        or (flagged := part.no_data.flagged_match) is None
    ):
        return PartReading(origin=None)
    return PartReading(
        excluded=excluded,
        origin=PartOrigin(
            identity=flagged.definition.identity,
            entity_groups=_entity_groups(flagged),
            assumptions=part.assumptions,
            asked=part_asked(
                flagged,
                named=region.named_measure,
                posted=region.posted_identity,
                origin=None,
                excluded=region.excluded_sources,
            ),
        ),
    )


def _current(region: RegionResult, part: Part) -> tuple[PartOrigin | None, str | None]:
    """A definite part's own answer before any same-shape merge, its region's own Spec
    (`PartReading.current`), and that Spec's spec_id; both None for any other part and one
    that states no `asked`."""
    if not isinstance(part, DefinitePart) or part.asked is None:
        return None, None
    spec = region.specs[0] if region.specs else part.spec
    current = PartOrigin(
        identity=spec.definition.identity,
        entity_groups=_entity_groups(spec),
        assumptions=part.assumptions,
        asked=part.asked,
        publishers=_publishers(part.spec),
    )
    return current, spec.spec_id


def _publishers(spec: Spec) -> list[OriginPublisher]:
    """The publishers `spec`'s provenance facet options list, in their order."""
    return [
        OriginPublisher(ref=ref.ref, label=ref.label)
        for options in spec.resolved.facet_options
        if options.axis == "provenance"
        for option in options.options
        if (ref := option.value.ref) is not None
    ]


def with_sources(
    parts: list[Part],
    readings: Sequence[PartReading],
    *,
    echo: QueryEcho,
    coverage: CoverageSnapshot,
) -> list[Part]:
    """`parts` with each definite or no_data part's `sources`, minted from its reading in
    `readings`, given in part order, against `coverage`, the request's snapshot
    (`sources_of`), and its offered equivalent rows as its deprecated `dataset_options`.
    Both are set on every such part, [] where it lists none, so no part keeps rows whose
    requests were built beside another response's parts."""
    built: list[Part] = []
    for index, part in enumerate(parts):
        if not isinstance(part, DefinitePart | NoDataPart):
            built.append(part)
            continue
        rows = sources_of(parts, readings, index, echo=echo, coverage=coverage)
        listed = {"sources": rows, "dataset_options": dataset_options(rows)}
        built.append(part.model_copy(update=listed))
    return built


def sources_of(
    parts: Sequence[Part],
    readings: Sequence[PartReading],
    index: int,
    *,
    echo: QueryEcho,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    """The `sources` of the part at `index` among `parts`, minted from its origin in
    `readings` against `coverage`, with each request echoing `echo`'s query (`_sources`). A
    trailing provenance facet_options event rebuilds a part's list through it once the
    part's Spec holds those options (`enrichment._with_part_sources`)."""
    if len(readings) != len(parts):
        raise ValueError(f"{len(readings)} readings for {len(parts)} parts")
    raw_query = echo.raw_query
    if raw_query is not None and len(raw_query) > _PARSED_MAX_RAW_QUERY_CHARS:
        raw_query = None
    part, origin = parts[index], readings[index].origin
    if not isinstance(part, DefinitePart | NoDataPart) or origin is None:
        return []
    try:
        return _sources(parts, readings, index, raw_query=raw_query, coverage=coverage)
    except ValidationError as exc:
        logger.warning(
            "the sources of part %d (origin %s) were dropped: %s",
            index,
            identity_spec_id(origin.identity),
            exc,
        )
        return []


def _sources(
    parts: Sequence[Part],
    readings: Sequence[PartReading],
    index: int,
    *,
    raw_query: str | None,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    """The rows of the part at `index`, a definite or no_data part with an origin: its
    origin's minted rows, then the other publishers of its StatVars that no minted row
    names (`_same_series`).

    Empty where a part sharing its spec_id has no entry of its own (`_sibling_entry`), or
    where the mint fails as a whole, which is logged. A request breaking the door's bounds,
    this part's or another part's entry, raises `ValidationError`."""
    part = cast("DefinitePart | NoDataPart", parts[index])
    origin = cast("PartOrigin", readings[index].origin)
    siblings = {
        other: _sibling_entry(parts, readings, index, other)
        for other in range(len(parts))
        if other != index
    }
    if any(entry is None for entry in siblings.values()):
        return []
    try:
        minted = mint_sources(
            origin,
            variable_text=part.variable_text or "",
            operations=part.operations,
            excluded=readings[index].excluded,
            coverage=coverage,
        )
    except Exception:
        logger.exception(
            "the sources of part %d (origin %s) failed to mint",
            index,
            identity_spec_id(origin.identity),
        )
        return []

    def request(entry: ResubmitIdentityEntry) -> DatasetResubmitInput:
        entries = [
            entry.model_copy(update={"separate": part.separate})
            if position == index
            else cast("ResubmitEntry", siblings[position])
            for position in range(len(parts))
        ]
        return DatasetResubmitInput(entries=entries, raw_query=raw_query)

    reading = readings[index]
    answered = _answered_spec_id(part, reading)
    rows = [_minted_row(row, part, answered, request=request) for row in minted]
    if isinstance(part, DefinitePart):
        rows.extend(
            _same_series(
                part,
                reading,
                {row.key for row in rows},
                mark_current=not any(row.current for row in rows),
                request=request,
            )
        )
        if (default := _default_row(part, readings[index], request=request)) is not None:
            rows.insert(0, default)
    return rows


type _Request = Callable[[ResubmitIdentityEntry], DatasetResubmitInput]
"""The complete input posting one identity entry for the part beside its siblings'."""


def _default_row(
    part: DefinitePart, reading: PartReading, *, request: _Request
) -> PartSource | None:
    """The row returning `part` from a same_series switch to the publisher its origin's
    election reads (`_same_series_pin`): the origin's identity with no provenance pin,
    carrying the origin, so the publishers' election picks again. None for any other part.
    A part whose question named a dataset lists no default row: its equivalent rows offer
    every other dataset of its quantity, each as a minted identity."""
    origin = _same_series_pin(part, reading)
    if origin is None:
        return None
    entry = ResubmitIdentityEntry(
        variable_text=part.variable_text or "",
        identity=_unpinned(origin.identity),
        entity_groups=dict(origin.entity_groups) if origin.entity_groups else None,
        operations=list(part.operations),
        assumptions=list(origin.assumptions),
        origin=origin,
        excluded_sources=sorted(reading.excluded),
    )
    return PartSource(
        key=DEFAULT_KEY,
        label=DEFAULT_LABEL,
        kind="default",
        current=False,
        status="offered",
        request=request(entry),
    )


def _same_series_pin(part: DefinitePart, reading: PartReading) -> PartOrigin | None:
    """`part`'s origin where a same_series row switched it: its own answer
    (`PartReading.current`) is its origin's identity with a provenance pinned that the
    origin's does not hold. None otherwise."""
    origin, current = reading.origin, reading.current
    if part.origin is None or origin is None or current is None:
        return None
    pinned = (current.identity.facets or {}).get("provenance")
    if pinned is None or pinned == (origin.identity.facets or {}).get("provenance"):
        return None
    return origin if _unpinned(current.identity) == _unpinned(origin.identity) else None


def _unpinned(identity: BaseIdentity) -> BaseIdentity:
    """`identity` with no provenance facet."""
    facets = {
        axis: binding for axis, binding in (identity.facets or {}).items() if axis != "provenance"
    }
    return identity.model_copy(update={"facets": facets or None})


def _answered_spec_id(part: DefinitePart | NoDataPart, reading: PartReading) -> str | None:
    """The spec_id of the series `part` answers: its own answer's before any same-shape
    merge (`PartReading.answered`), which a minted row states, else its Spec's, or on a
    no_data part the flagged series', None where it has none."""
    if reading.answered is not None:
        return reading.answered
    if isinstance(part, DefinitePart):
        return part.spec.spec_id
    flagged = part.no_data.flagged_match
    return None if flagged is None else flagged.spec_id


def _minted_row(
    row: MintedSource, part: DefinitePart | NoDataPart, answered: str | None, *, request: _Request
) -> PartSource:
    """The wire row of a minted row. An offer is current when it is the origin's own row of a
    part that is its own origin, or, on a part a switch rebuilt, when it answers the part's
    series (`answered`). A current or greyed row posts nothing."""
    label = get_index().datasets[row.dataset].label
    if isinstance(row, GreyedSource):
        return PartSource(
            key=row.dataset,
            label=label,
            kind="equivalent",
            current=False,
            status="greyed",
            reason=row.reason,
            caveats=list(row.caveats),
        )
    current = row.origin if part.origin is None else row.spec_id == answered
    return PartSource(
        key=row.dataset,
        label=label,
        kind="equivalent",
        current=current,
        status="offered",
        measure_label=row.measure_label,
        measure_differs=row.measure_differs,
        years=None if row.years is None else PartSourceYears(first=row.years[0], last=row.years[1]),
        series=row.series,
        caveats=list(row.caveats),
        request=None if current else request(row.entry),
    )


def _same_series(
    part: DefinitePart,
    reading: PartReading,
    named: set[str],
    *,
    mark_current: bool,
    request: _Request,
) -> list[PartSource]:
    """One row per publisher of `part`'s StatVars whose dataset (`CodeIndex.dataset_of`)
    `named`, the minted rows' keys, leaves out, so a member publisher of a minted dataset
    adds none: those the part's origin's Spec listed in its provenance facet options
    (`PartOrigin.publishers`), then any other the part's own Spec lists
    (`ResolvedSpec.facet_options`). A switch to one publisher pins the provenance, which
    narrows the Spec's own options to it, so the origin's keep the others listed. Its
    request posts the part's own answer before any same-shape merge
    (`PartReading.current`), else its Spec's, with that provenance pinned
    (`identity.facets`), carrying the origin. Where `mark_current`, no minted row being
    current, the row on the answer's own provenance is current and posts nothing."""
    origin = cast("PartOrigin", reading.origin)
    spec = part.spec
    shown = spec.resolved.facets.get("provenance")
    current = reading.current
    identity = spec.definition.identity if current is None else current.identity
    groups = _entity_groups(spec) if current is None else current.entity_groups
    assumptions = part.assumptions if current is None else current.assumptions
    index = get_index()
    rows: list[PartSource] = []
    for publisher in [*origin.publishers, *_publishers(spec)]:
        ref = publisher.ref
        if ref in named or index.dataset_of(ref) in named:
            continue
        named.add(ref)
        here = mark_current and shown is not None and shown.ref == ref
        entry = ResubmitIdentityEntry(
            variable_text=part.variable_text or "",
            identity=_pinned(identity, ref),
            entity_groups=dict(groups) if groups else None,
            operations=list(part.operations),
            assumptions=list(assumptions),
            origin=origin,
            excluded_sources=sorted(reading.excluded),
        )
        rows.append(
            PartSource(
                key=ref,
                label=publisher.label,
                kind="same_series",
                current=here,
                status="offered",
                measure_label=spec.resolved.measure_label,
                request=None if here else request(entry),
            )
        )
    return rows


def _pinned(identity: BaseIdentity, provenance: str) -> BaseIdentity:
    """`identity` with its provenance facet bound to `provenance`."""
    facets = {**(identity.facets or {}), "provenance": IdentityBindingValue(ref=provenance)}
    return identity.model_copy(update={"facets": facets})


def _entity_groups(spec: Spec) -> dict[EntityRoleKey, EntityGroup] | None:
    """The groups `spec`'s roles were asked for as, posted beside its identity. Its keys
    are the role keys of the identity's entities, and the entry validates them."""
    return cast("dict[EntityRoleKey, EntityGroup] | None", spec.resolved.entity_groups)


def _sibling_entry(
    parts: Sequence[Part], readings: Sequence[PartReading], index: int, other: int
) -> ResubmitEntry | None:
    """The entry the part at `other` posts beside a row of the part at `index`, or None
    when it has none to post.

    A definite part posts its identity with its groups, operations, assumptions, excluded
    sources and origin, the one it carries or else its own in `readings`, which keeps its answer and
    the menu its first answer lists. One sharing the row's part's spec_id folded into it,
    so its identity is the merged one and answers for that part's places too: it posts its
    own answer before the merge (`PartReading.current`) with the same origin, else a parsed
    entry of its restatement, and None without either. A candidates part
    posts its candidate set. A no_data or unsupported part posts a parsed entry of its
    restatement, which keeps its refusal's detail, and a placeholder without one, a no_data
    placeholder carrying the part's origin and excluded sources so the part it restates
    lists its sources again, built beside the response the row answers. Every
    identity, candidates and placeholder entry carries the part's operations and
    `separate` flag."""
    part, sibling = parts[index], parts[other]
    variable_text = sibling.variable_text or ""
    operations = list(sibling.operations)
    if sibling.status == "definite":
        reading = readings[other]
        origin = sibling.origin or reading.origin
        folded = part.status == "definite" and sibling.spec.spec_id == part.spec.spec_id
        if not folded:
            return ResubmitIdentityEntry(
                variable_text=variable_text,
                identity=sibling.spec.definition.identity,
                entity_groups=_entity_groups(sibling.spec),
                separate=sibling.separate,
                operations=operations,
                assumptions=list(sibling.assumptions),
                origin=origin,
                excluded_sources=list(sibling.excluded_sources),
            )
        if (current := reading.current) is not None:
            return ResubmitIdentityEntry(
                variable_text=variable_text,
                identity=current.identity,
                entity_groups=current.entity_groups,
                separate=sibling.separate,
                operations=operations,
                assumptions=list(current.assumptions),
                origin=origin,
                excluded_sources=list(sibling.excluded_sources),
            )
        return (
            None if sibling.restatement is None else ResubmitParsedEntry(part=sibling.restatement)
        )
    if sibling.status == "candidates":
        return ResubmitCandidatesEntry(
            variable_text=variable_text,
            ordering=sibling.candidates.ordering,
            truncated=sibling.candidates.truncated,
            candidates=[
                ResubmitCandidate(
                    identity=spec.definition.identity,
                    entity_groups=_entity_groups(spec),
                    assumptions=sibling.reading_assumptions.get(spec.spec_id),
                )
                for spec in sibling.candidates.specs
            ],
            separate=sibling.separate,
            operations=operations,
        )
    if sibling.restatement is not None:
        return ResubmitParsedEntry(part=sibling.restatement)
    if sibling.status == "no_data":
        return ResubmitPlaceholderEntry(
            variable_text=variable_text,
            status="no_data",
            reason=sibling.no_data.reason,
            separate=sibling.separate,
            operations=operations,
            origin=sibling.origin or readings[other].origin,
            excluded_sources=sorted(readings[other].excluded),
        )
    return ResubmitPlaceholderEntry(
        variable_text=variable_text,
        status="unsupported",
        code=sibling.unsupported.code,
        separate=sibling.separate,
        operations=operations,
    )
