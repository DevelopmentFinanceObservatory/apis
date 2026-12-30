"""The sources a part lists (`DefinitePart.sources`, `NoDataPart.sources`).

Each part's rows mint from its answer (`mint.mint_sources`), and a definite part adds the
other publishers of its statistical variables, those its Spec lists in its provenance
`facet_options`. The entry doors list them on the assembled response, off the event loop
(`response_with_sources`). A row states the identity a switch to it reads
(`PartSource.identity`), from which the public answer builds the edit.
"""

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
"""The `timing_ms.by_step` key booking the time a response's sources took to mint."""


def response_with_sources(
    response: Resolution,
    regions: Sequence[RegionResult],
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> Resolution:
    """`response` with each part's `sources` (`with_sources`), read from what its region in
    `regions`, given in part order, gives (`part_reading`), and the time the mint took
    booked under `sources` in `diagnostics.timing_ms.by_step`. Reads coverage and scans the
    code index's rows, so callers run it off the event loop."""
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
    """What a part's rows read, built once per response from the part and its region
    (`part_reading`).

    `origin` is the answer its rows mint from, None for a part that lists none. `excluded` are
    the provenances the part's source mentions exclude that a composite reads as a component
    table (`DefinitePart.excluded_sources`, `composite.composite_exclusions`). `publishers`
    are those a definite part's region's Spec lists, then those its answer's Spec lists, which
    differ where a same-shape merge built the answer (`_publishers`)."""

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
    """`response` with its sources (`response_with_sources`), listed off the event loop and
    bounded by `deadline`, the request's monotonic deadline. A run that timed out, a
    deadline already passed and a listing still running at the deadline leave `response`
    unchanged, its parts listing none, since no work runs past the request's deadline."""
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
    """Each of `parts`' readings (`part_reading`), from its region in `regions`, both in part
    order. A part whose reading raises is logged with its index and lists no sources."""
    readings: list[PartReading] = []
    for index, (region, part) in enumerate(zip(regions, parts, strict=True)):
        try:
            readings.append(part_reading(region, part))
        except Exception:
            logger.exception("the reading of part %d failed; it lists no sources", index)
            readings.append(PartReading(origin=None))
    return readings


def part_reading(region: RegionResult, part: Part) -> PartReading:
    """What `part`'s rows read (`PartReading`), from `part` and `region`, the part's region
    before any same-shape merge.

    Its origin is a definite part's answer, its region's Spec, since a merge gives the part
    the merged one, or a `no_observations` refusal's flagged spec, with the part's assumptions
    and what its request specified (`asked.part_asked`), so an open role the refusal filled
    reads as filled (`mint._asked_open_roles`). None for every other part and for a definite
    one that states no `asked`."""
    publishers = (
        (*_publishers(region.spec), *_publishers(part.spec))
        if isinstance(part, DefinitePart)
        else ()
    )
    return PartReading(
        origin=_origin(region, part), excluded=_excluded(region, part), publishers=publishers
    )


def _publishers(spec: Spec) -> tuple[GraphRef, ...]:
    """The publishers `spec`'s provenance facet options list, in their order."""
    return tuple(
        option.value.ref
        for options in spec.resolved.facet_options
        if options.axis == "provenance"
        for option in options.options
        if option.value.ref is not None
    )


def _excluded(region: RegionResult, part: Part) -> frozenset[str]:
    """The provenances `part`'s source mentions exclude that a composite reads as a
    component table (`DefinitePart.excluded_sources`, `composite.composite_exclusions`)."""
    if isinstance(part, DefinitePart):
        return frozenset(part.excluded_sources)
    return frozenset(composite_exclusions(region.excluded_sources, get_index()))


def _origin(region: RegionResult, part: Part) -> PartOrigin | None:
    """The answer `part`'s rows mint from (`part_reading`)."""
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
    """`identity` with the window its question asked for: a latest window where it asked for
    the latest year and the identity has the one year a provider composite elected
    (`scope.provider.elect_latest_window`). Else `identity` itself."""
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
    """`parts` with each definite or no_data part's `sources`, minted from its reading in
    `readings`, given in part order, against `coverage`, the request's snapshot
    (`sources_of`). Set on every such part, [] where it lists none."""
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
    """The `sources` of the part at `index` among `parts`, minted from its origin in
    `readings` against `coverage` (`_sources`). Any exception while listing is logged with the
    part's index and its origin's spec_id, and the part lists none; the answer stands."""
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
    """The rows of `part`, whose answer is `origin`: the minted rows, then the other publishers
    of its statistical variables that no minted row names (`_same_series`)."""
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
    """The wire row of a minted row. The origin's row is the current one. An offer has its
    minted identity (`PartSource.identity`) with the id and the identity of the Spec it
    answers."""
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
    """One row per publisher in `publishers` of `part`'s statistical variables
    (`PartReading.publishers`) whose dataset (`CodeIndex.dataset_of`) `named`, the minted rows' keys, leaves out, so a member publisher of a minted dataset adds
    none. Each has the identity the part's question asked for (`_asked_identity`), or, on a part
    with no words, a described dataset, the stored definition, with that provenance pinned.
    Where `mark_current`, no minted row being current, the row on the answer's provenance is
    current."""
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
    """`identity` with its provenance facet bound to `provenance`."""
    facets = {**(identity.facets or {}), "provenance": IdentityBindingValue(ref=provenance)}
    return identity.model_copy(update={"facets": facets})


def _entity_groups(spec: Spec) -> dict[EntityRoleKey, EntityGroup] | None:
    """The groups `spec`'s roles were asked for as, by the role keys of the identity's
    entities."""
    return cast("dict[EntityRoleKey, EntityGroup] | None", spec.resolved.entity_groups)
