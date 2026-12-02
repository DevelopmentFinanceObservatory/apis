"""The sources a part lists on the wire (`DefinitePart.sources`, `NoDataPart.sources`).

Each part's rows mint from its origin (`mint.mint_sources`), and a definite part's Spec adds
the other publishers of its own StatVars (its provenance `facet_options`). A row's request
posts every part of the response, so the rows are built once every part is: the entry
doors list them on the assembled response, off the event loop (`response_with_sources`),
with this part as the row's identity entry, carrying the origin, and every other part as
the entry that keeps its answer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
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
from series_coverage.shared import CoverageSnapshot

from .mint import GreyedSource, MintedSource, mint_sources

if TYPE_CHECKING:
    from search.engine.region import RegionResult

logger = logging.getLogger(__name__)

SOURCES_STEP = "sources"
"""The `timing_ms.by_step` key booking the time a response's sources took to mint."""


def response_with_sources(
    response: Resolution, regions: Sequence[RegionResult], *, coverage: CoverageSnapshot
) -> Resolution:
    """`response` with each part's `sources` (`with_sources`), minted from the origin its
    region in `regions`, given in part order, gives (`sources_origin`), and the time the
    mint took booked under `sources` in `diagnostics.timing_ms.by_step`. Reads coverage
    and scans the code index's rows, so callers run it off the event loop."""
    started = now_ms()
    origins = [
        sources_origin(region, part) for region, part in zip(regions, response.parts, strict=True)
    ]
    parts = with_sources(list(response.parts), origins, echo=response.query_echo, coverage=coverage)
    listed = response.model_copy(update={"parts": parts})
    return with_step_timing(listed, SOURCES_STEP, now_ms() - started)


def sources_origin(region: RegionResult, part: Part) -> PartOrigin | None:
    """The first answer `part`'s sources mint from: the origin a dataset_resubmit identity
    entry switched it from (`Part.origin`); a definite part's own answer, read from its
    region's own Spec, since a same-shape merge gives the part the merged one; or a
    no_observations refusal's flagged series, with what its request asked of its measure
    and window (`asked.part_asked`). None for every other part."""
    if part.origin is not None:
        return part.origin
    if isinstance(part, DefinitePart):
        if part.asked is None:
            return None
        spec = region.specs[0] if region.specs else part.spec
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
        asked=part_asked(
            flagged, named=region.named_measure, posted=region.posted_identity, origin=None
        ),
    )


def with_sources(
    parts: list[Part],
    origins: Sequence[PartOrigin | None],
    *,
    echo: QueryEcho,
    coverage: CoverageSnapshot,
) -> list[Part]:
    """`parts` with each definite or no_data part's `sources`, minted from its origin in
    `origins`, given in part order, against `coverage`, the request's snapshot (`_sources`).
    A part with no rows passes through unchanged."""
    built: list[Part] = []
    for index, part in enumerate(parts):
        rows = sources_of(parts, origins, index, echo=echo, coverage=coverage)
        built.append(part.model_copy(update={"sources": rows}) if rows else part)
    return built


def sources_of(
    parts: Sequence[Part],
    origins: Sequence[PartOrigin | None],
    index: int,
    *,
    echo: QueryEcho,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    """The `sources` of the part at `index` among `parts`, minted from its origin in
    `origins` against `coverage`, with each request echoing `echo`'s query (`_sources`). A
    trailing provenance facet_options event rebuilds a part's list through it once the
    part's Spec holds those options (`enrichment._with_part_sources`)."""
    if len(origins) != len(parts):
        raise ValueError(f"{len(origins)} origins for {len(parts)} parts")
    raw_query = echo.raw_query
    if raw_query is not None and len(raw_query) > _PARSED_MAX_RAW_QUERY_CHARS:
        raw_query = None
    part, origin = parts[index], origins[index]
    if not isinstance(part, DefinitePart | NoDataPart) or origin is None:
        return []
    try:
        return _sources(parts, origins, index, raw_query=raw_query, coverage=coverage)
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
    origins: Sequence[PartOrigin | None],
    index: int,
    *,
    raw_query: str | None,
    coverage: CoverageSnapshot,
) -> list[PartSource]:
    """The rows of the part at `index`, a definite or no_data part with an origin: its
    origin's minted rows, then its Spec's other publishers that no minted row names
    (`_same_series`).

    Empty where a part sharing its spec_id has no entry of its own (`_sibling_entry`), or
    where the mint fails as a whole, which is logged. A request breaking the door's bounds,
    this part's or another part's entry, raises `ValidationError`."""
    part = cast("DefinitePart | NoDataPart", parts[index])
    origin = cast("PartOrigin", origins[index])
    siblings = {
        other: _sibling_entry(parts, origins, index, other)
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

    answered = _answered_spec_id(part)
    rows = [_minted_row(row, part, answered, request=request) for row in minted]
    if isinstance(part, DefinitePart):
        rows.extend(
            _same_series(
                part,
                origin,
                {row.key for row in rows},
                current=not any(row.current for row in rows),
                request=request,
            )
        )
    return rows


type _Request = Callable[[ResubmitIdentityEntry], DatasetResubmitInput]
"""The complete input posting one identity entry for the part beside its siblings'."""


def _answered_spec_id(part: DefinitePart | NoDataPart) -> str | None:
    """The spec_id of the series `part` answers: its Spec's, or on a no_data part the
    flagged series', None where it has none."""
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
    origin: PartOrigin,
    named: set[str],
    *,
    current: bool,
    request: _Request,
) -> list[PartSource]:
    """One row per publisher of `part`'s StatVars its Spec's provenance facet options list
    (`ResolvedSpec.facet_options`) whose dataset (`CodeIndex.dataset_of`) `named`, the
    minted rows' keys, leaves out, so a member publisher of a minted dataset adds none. Its
    request posts the answer's identity with that provenance pinned (`identity.facets`),
    carrying `origin`. The identity is the origin's own on a part that is its own origin,
    whose Spec can be a same-shape merge's, and the part's otherwise. Where `current`, no minted row being
    current, the row on the answer's own provenance is current and posts nothing."""
    spec = part.spec
    shown = spec.resolved.facets.get("provenance")
    own = part.origin is None
    identity = origin.identity if own else spec.definition.identity
    groups = origin.entity_groups if own else _entity_groups(spec)
    assumptions = origin.assumptions if own else part.assumptions
    index = get_index()
    rows: list[PartSource] = []
    for options in spec.resolved.facet_options:
        if options.axis != "provenance":
            continue
        for option in options.options:
            ref = option.value.ref
            if ref is None or ref.ref in named or index.dataset_of(ref.ref) in named:
                continue
            named.add(ref.ref)
            here = current and shown is not None and shown.ref == ref.ref
            entry = ResubmitIdentityEntry(
                variable_text=part.variable_text or "",
                identity=_pinned(identity, ref.ref),
                entity_groups=dict(groups) if groups else None,
                operations=list(part.operations),
                assumptions=list(assumptions),
                origin=origin,
            )
            rows.append(
                PartSource(
                    key=ref.ref,
                    label=ref.label,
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
    parts: Sequence[Part], origins: Sequence[PartOrigin | None], index: int, other: int
) -> ResubmitEntry | None:
    """The entry the part at `other` posts beside a row of the part at `index`, or None
    when it has none to post.

    A definite part posts its identity with its groups, operations, assumptions and
    origin, the one it carries or else its own in `origins`, which keeps its answer and
    the menu its first answer lists. One sharing the row's part's spec_id folded into it,
    so its identity is the merged one and answers for that part's places too: it posts the
    identity it was asked for before the merge, its origin in `origins`, where it is its own
    origin, else a parsed entry of its restatement, and None without one. A candidates part
    posts its candidate set. A no_data or unsupported part posts a parsed entry of its
    restatement, which keeps its refusal's detail, and a placeholder without one. Every
    identity, candidates and placeholder entry carries the part's operations and
    `separate` flag."""
    part, sibling = parts[index], parts[other]
    variable_text = sibling.variable_text or ""
    operations = list(sibling.operations)
    if sibling.status == "definite":
        folded = part.status == "definite" and sibling.spec.spec_id == part.spec.spec_id
        if not folded:
            return ResubmitIdentityEntry(
                variable_text=variable_text,
                identity=sibling.spec.definition.identity,
                entity_groups=_entity_groups(sibling.spec),
                separate=sibling.separate,
                operations=operations,
                assumptions=list(sibling.assumptions),
                origin=sibling.origin or origins[other],
            )
        own = origins[other]
        if sibling.origin is None and own is not None:
            return ResubmitIdentityEntry(
                variable_text=variable_text,
                identity=own.identity,
                entity_groups=own.entity_groups,
                separate=sibling.separate,
                operations=operations,
                assumptions=list(own.assumptions),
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
        )
    return ResubmitPlaceholderEntry(
        variable_text=variable_text,
        status="unsupported",
        code=sibling.unsupported.code,
        separate=sibling.separate,
        operations=operations,
    )
