"""The sources a part lists: rows minted from its answer and the other publishers of its variables."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from dfo_apis.search.models.parts.asked import PartAsked
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Part,
    PartSource,
    PartSourceYears,
    Resolution,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityWindowLatest,
)
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.runtime.budgets.deadline import await_read
from dfo_apis.search.scope.composite import composite_exclusions
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.asked import part_asked
from search.engine.envelope import now_ms, with_step_timing

from .mint import GreyedSource, MintedSource, PartOrigin, mint_sources

if TYPE_CHECKING:
    from search.engine.region.result import RegionResult

logger = logging.getLogger(__name__)

SOURCES_STEP = "sources"


def response_with_sources(
    response: Resolution,
    regions: Sequence[RegionResult],
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> Resolution:
    """Reads coverage and scans the code index's rows, so callers run it off the event loop."""
    started = now_ms()
    readings = part_readings(regions, response.parts)
    parts = with_sources(
        list(response.parts),
        readings,
        identity_version=identity_version,
        coverage=coverage,
    )
    listed = response.model_copy(update={"parts": parts})
    return with_step_timing(listed, SOURCES_STEP, now_ms() - started)


@dataclass(frozen=True, slots=True)
class PartReading:
    """What a part's rows read. `origin` is None for a part that lists none."""

    origin: PartOrigin | None
    excluded: frozenset[str] = frozenset()
    publishers: tuple[GraphRef, ...] = ()


async def listed_sources(
    response: Resolution,
    regions: Sequence[RegionResult],
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
    deadline: float,
    timed_out: bool = False,
) -> Resolution:
    """`response_with_sources` off the event loop, bounded by the request's monotonic `deadline`.

    A timed-out or late run returns `response` unchanged, since no work runs past the deadline.
    """
    if timed_out or time.monotonic() >= deadline:
        return response
    try:
        return await await_read(
            lambda: response_with_sources(
                response,
                regions,
                coverage=coverage,
                identity_version=identity_version,
            ),
            deadline=deadline,
        )
    except TimeoutError:
        logger.warning("the sources of %d part(s) ran past the deadline", len(response.parts))
        return response


def part_readings(regions: Sequence[RegionResult], parts: Sequence[Part]) -> list[PartReading]:
    """A part whose reading raises is logged and lists no sources."""
    readings: list[PartReading] = []
    for index, (region, part) in enumerate(zip(regions, parts, strict=True)):
        try:
            readings.append(part_reading(region, part))
        except Exception:
            logger.exception("the reading of part %d failed; it lists no sources", index)
            readings.append(PartReading(origin=None))
    return readings


def part_reading(region: RegionResult, part: Part) -> PartReading:
    """What `part`'s rows read. `region` is the part's region before any same-shape merge.

    Only a definite part with `asked` and a `no_observations` refusal have an origin.
    """
    return PartReading(
        origin=_origin(region, part),
        excluded=_excluded(region, part),
        publishers=_publishers(part.spec) if isinstance(part, DefinitePart) else (),
    )


def _publishers(spec: Spec) -> tuple[GraphRef, ...]:
    return tuple(
        option.value.ref
        for options in spec.resolved.facet_options
        if options.axis == "provenance"
        for option in options.options
        if option.value.ref is not None
    )


def _excluded(region: RegionResult, part: Part) -> frozenset[str]:
    if isinstance(part, DefinitePart):
        return frozenset(part.excluded_sources)
    return frozenset(composite_exclusions(region.excluded_sources, get_index()))


def _origin(region: RegionResult, part: Part) -> PartOrigin | None:
    if isinstance(part, DefinitePart):
        if part.asked is None:
            return None
        spec = region.spec
        return PartOrigin(
            identity=spec.definition.identity,
            entity_groups=_entity_groups(spec),
            assumptions=part.assumptions,
            asked=part.asked,
        )
    if (
        not isinstance(part, NoDataPart)
        or part.no_data.reason != "no_observations"
        or (flagged := part.no_data.flagged_match) is None
    ):
        return None
    return PartOrigin(
        identity=flagged.definition.identity,
        entity_groups=_entity_groups(flagged),
        assumptions=part.assumptions,
        asked=part_asked(
            flagged,
            named=region.named_measure,
            posted=region.posted_identity,
            excluded=region.excluded_sources,
        ),
    )


def _asked_identity(identity: BaseIdentity, asked: PartAsked | None) -> BaseIdentity:
    """Restore a `latest` window where the question asked for the latest year and a provider
    composite elected a single year.
    """
    window = identity.requested_window
    if asked is None or asked.window != "latest" or window.kind != "range":
        return identity
    return identity.model_copy(
        update={"requested_window": IdentityWindowLatest(include=window.include)}
    )


def with_sources(
    parts: list[Part],
    readings: Sequence[PartReading],
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> list[Part]:
    built: list[Part] = []
    for index, part in enumerate(parts):
        if not isinstance(part, DefinitePart | NoDataPart):
            built.append(part)
            continue
        rows = sources_of(
            parts, readings, index, identity_version=identity_version, coverage=coverage
        )
        built.append(part.model_copy(update={"sources": rows}))
    return built


def sources_of(
    parts: Sequence[Part],
    readings: Sequence[PartReading],
    index: int,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    """Any exception while listing is logged and the part lists none, so the answer stands."""
    if len(readings) != len(parts):
        raise ValueError(f"{len(readings)} readings for {len(parts)} parts")
    part, reading = parts[index], readings[index]
    origin = reading.origin
    if not isinstance(part, DefinitePart | NoDataPart) or origin is None:
        return []
    try:
        return _sources(
            part,
            origin,
            reading,
            coverage=coverage,
            identity_version=identity_version,
        )
    except Exception:
        logger.exception(
            "the sources of part %d (origin %s) were dropped",
            index,
            identity_spec_id(origin.identity),
        )
        return []


def _sources(
    part: DefinitePart | NoDataPart,
    origin: PartOrigin,
    reading: PartReading,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    minted = mint_sources(
        origin, identity_version=identity_version, excluded=reading.excluded, coverage=coverage
    )
    rows = [_minted_row(row) for row in minted]
    if isinstance(part, DefinitePart):
        rows.extend(
            _same_series(
                part,
                origin,
                reading.publishers,
                {row.key for row in rows},
                mark_current=not any(row.current for row in rows),
            )
        )
    return rows


def _minted_row(row: MintedSource) -> PartSource:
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
    return PartSource(
        key=row.dataset,
        label=label,
        kind="equivalent",
        current=row.origin,
        status="offered",
        measure_label=row.measure_label,
        measure_differs=row.measure_differs,
        years=None if row.years is None else PartSourceYears(first=row.years[0], last=row.years[1]),
        series=row.series,
        caveats=list(row.caveats),
        identity=row.identity,
        spec_id=row.spec_id,
        served=row.served,
    )


def _same_series(
    part: DefinitePart,
    origin: PartOrigin,
    publishers: Sequence[GraphRef],
    named: set[str],
    *,
    mark_current: bool,
) -> list[PartSource]:
    """With `mark_current`, the row on the answer's provenance is current."""
    spec = part.spec
    shown = spec.resolved.facets.get("provenance")
    answered = (
        _asked_identity(origin.identity, origin.asked) if part.variable_text else origin.identity
    )
    index = get_index()
    rows: list[PartSource] = []
    for publisher in publishers:
        ref = publisher.ref
        if ref in named or index.dataset_of(ref) in named:
            continue
        named.add(ref)
        rows.append(
            PartSource(
                key=ref,
                label=publisher.label,
                kind="same_series",
                current=mark_current and shown is not None and shown.ref == ref,
                status="offered",
                measure_label=spec.resolved.measure_label,
                identity=_pinned(answered, ref),
            )
        )
    return rows


def _pinned(identity: BaseIdentity, provenance: str) -> BaseIdentity:
    facets = {**(identity.facets or {}), "provenance": IdentityBindingValue(ref=provenance)}
    return identity.model_copy(update={"facets": facets})


def _entity_groups(spec: Spec) -> dict[EntityRoleKey, EntityGroup] | None:
    return cast("dict[EntityRoleKey, EntityGroup] | None", spec.resolved.entity_groups)
