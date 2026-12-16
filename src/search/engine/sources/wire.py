"""The sources a part lists on the wire (`DefinitePart.sources`, `NoDataPart.sources`).

Each part's rows mint from its origin (`mint.mint_sources`), and a definite part adds the
other publishers of its statistical variables: those its origin's Spec listed in its provenance
`facet_options` (`PartOrigin.publishers`), then its Spec's. A row's request posts every
part of the response, so the rows are built once every part is: the entry doors list them
on the assembled response, off the event loop (`response_with_sources`), with this part as
the row's identity entry, including the origin, and every other part as the entry that
reproduces it as it stands, built at assembly from the part and its region before any
same-shape merge and attached to the part (`Part.entry`, `with_entry`). Each row's request
includes the origin with the spec_ids its rows answer (`PartOrigin.offers`,
`mint.with_offers`), from which the dataset_resubmit door reads whether an edited entry's
answer is still one of its origin's offers with no mint (`keeps_origin`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

from dfo_apis.search.models.doors.request import (
    MAX_PLACEHOLDER_WARNINGS,
    PARSED_MAX_RAW_QUERY_CHARS,
    DatasetResubmitInput,
    OriginPublisher,
    ParsedPart,
    PartOrigin,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitEntry,
    ResubmitIdentityEntry,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.doors.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    PartSource,
    PartSourceYears,
    Resolution,
    UnsupportedPart,
)
from dfo_apis.search.models.parts.asked import (
    PartAsked,
)
from dfo_apis.search.models.parts.envelope import (
    QueryEcho,
    Warning,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityWindowLatest,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.scope.composite import composite_exclusions
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.asked import QuestionInputs, note_left_out, part_asked
from search.engine.definition_rows import definition_rows_enabled
from search.engine.envelope import now_ms, with_step_timing

from .mint import GreyedSource, MintedSource, mint_sources, with_offers

if TYPE_CHECKING:
    from search.engine.region.result import RegionResult

logger = logging.getLogger(__name__)

SOURCES_STEP = "sources"
"""The `timing_ms.by_step` key booking the time a response's sources took to mint."""

DEFAULT_KEY = "default"
"""The `key` of a part's default row (`_default_row`)."""

DEFAULT_LABEL = "Default source"
"""The `label` of a part's default row whose origin pins no provenance."""

ORIGINAL_SOURCES_LABEL = "Original sources"
"""The `label` of a part's default row whose origin pins a set of provenances."""


def response_with_sources(
    response: Resolution, regions: Sequence[RegionResult], *, coverage: CoverageSnapshot
) -> Resolution:
    """`response` with each part's `sources` (`with_sources`), read from what its region in
    `regions`, given in part order, gives (`part_reading`), and the time the mint took
    booked under `sources` in `diagnostics.timing_ms.by_step`. Reads coverage and scans the
    code index's rows, so callers run it off the event loop."""
    started = now_ms()
    readings = part_readings(regions, response.parts)
    parts = list(response.parts)
    if definition_rows_enabled():
        parts = rederived_origins(parts, regions, readings, coverage=coverage)
        readings = part_readings(regions, parts)
    parts = with_sources(parts, readings, echo=response.query_echo, coverage=coverage)
    listed = response.model_copy(update={"parts": parts})
    return with_step_timing(listed, SOURCES_STEP, now_ms() - started)


@dataclass(frozen=True, slots=True)
class PartReading:
    """What a part's rows read, built once per response from the part and its region
    (`part_reading`).

    `origin` is the first answer its rows mint from, None for a part that lists none.
    `entry` is the dataset_resubmit entry that reproduces the part as it stands
    (`_part_entry`), which every other part's rows post verbatim, None where the door's
    bounds refuse it. `answered` is the spec_id of a definite part's answer before any
    same-shape merge, the one a minted row of the answer states. `excluded` are the
    provenances the part's source mentions exclude that a composite reads as a component
    table (`DefinitePart.excluded_sources`, `composite.composite_exclusions`), which every
    request of its rows echoes."""

    origin: PartOrigin | None
    entry: ResubmitEntry | None
    answered: str | None = None
    excluded: frozenset[str] = frozenset()


async def listed_sources(
    response: Resolution,
    regions: Sequence[RegionResult],
    *,
    coverage: CoverageSnapshot,
    deadline: float,
    timed_out: bool = False,
) -> Resolution:
    """`response` with its sources (`response_with_sources`), listed off the event loop and
    bounded by `deadline`, the request's monotonic deadline. A run that timed out, a
    deadline already passed and a listing still running at the deadline leave `response`
    unchanged, its parts listing none, since no work runs past the request's deadline."""
    if timed_out or time.monotonic() >= deadline:
        return _without_offers(response, regions)
    try:
        return await await_bounded(
            asyncio.to_thread(response_with_sources, response, regions, coverage=coverage),
            deadline=deadline,
        )
    except TimeoutError:
        logger.warning("the sources of %d part(s) ran past the deadline", len(response.parts))
        return _without_offers(response, regions)


def _without_offers(response: Resolution, regions: Sequence[RegionResult]) -> Resolution:
    """`response` as it is, or with definition rows on, with the offers of each part's origin
    cleared, and its entry built again from it: a part that lists no sources minted none, so
    no posted id is an offer this run has a definition for."""
    if not definition_rows_enabled() or len(regions) != len(response.parts):
        return response
    parts = [
        _with_origin(part, region, part.origin.model_copy(update={"offers": []}))
        if isinstance(part, DefinitePart | NoDataPart) and part.origin is not None
        else part
        for part, region in zip(response.parts, regions, strict=True)
    ]
    return response.model_copy(update={"parts": parts})


def _with_origin[P: Part](part: P, region: RegionResult, origin: PartOrigin) -> P:
    """`part` with `origin`, and the entry that reproduces it built again from it."""
    return with_entry(part.model_copy(update={"origin": origin}), region)


def rederived_origins(
    parts: Sequence[Part],
    regions: Sequence[RegionResult],
    readings: Sequence[PartReading],
    *,
    coverage: CoverageSnapshot,
) -> list[Part]:
    """`parts` with each posted origin's offers read again from this run's mint
    (`mint.with_offers`), so no posted id flows into the answer: the ids the origin's rows
    mint, each of which has a definition, and each such part's entry built again from it. An
    origin whose rows fail to mint offers none."""
    rederived: list[Part] = []
    for part, region, reading in zip(parts, regions, readings, strict=True):
        origin = part.origin if isinstance(part, DefinitePart | NoDataPart) else None
        if origin is None:
            rederived.append(part)
            continue
        try:
            rows = mint_sources(
                origin,
                variable_text=part.variable_text or "",
                operations=part.operations,
                excluded=reading.excluded,
                coverage=coverage,
            )
            offering = with_offers(origin, rows)
        except Exception:
            logger.exception(
                "the offers of origin %s failed to mint", identity_spec_id(origin.identity)
            )
            offering = origin.model_copy(update={"offers": []})
        rederived.append(_with_origin(part, region, offering))
    return rederived


def part_readings(regions: Sequence[RegionResult], parts: Sequence[Part]) -> list[PartReading]:
    """Each of `parts`' readings (`part_reading`), from its region in `regions`, both in part
    order. A part whose reading raises is logged with its index and reads as nothing: it
    does not list any sources, and no other part can post it, so they list none either."""
    readings: list[PartReading] = []
    for index, (region, part) in enumerate(zip(regions, parts, strict=True)):
        try:
            readings.append(part_reading(region, part))
        except Exception:
            logger.exception("the reading of part %d failed; it lists no sources", index)
            readings.append(PartReading(origin=None, entry=None))
    return readings


def part_reading(region: RegionResult, part: Part) -> PartReading:
    """What `part`'s rows read (`PartReading`), from `part`, including its entry
    (`Part.entry`, `with_entry`), and `region`, the part's region before any same-shape
    merge.

    Its origin is the one a dataset_resubmit identity entry switched it from
    (`Part.origin`); else a definite part's answer, its region's Spec, since a merge
    gives the part the merged one; else a `no_observations` refusal's flagged spec, with the
    part's assumptions and what its request specified (`asked.part_asked`), so an open role the
    refusal filled reads as filled (`mint._asked_open_roles`). None for every other part.

    An origin that fails to build, or that the request bounds refuse, such as more than 500
    publishers, is logged and left out, so the part does not list any sources and its entry posts no
    origin, which rebuilds the part as its origin, as it is here."""
    excluded = _excluded(region, part)
    origin = part.origin or _guarded(lambda: _own_origin(region, part), what="origin", part=part)
    answered = region.spec.spec_id if isinstance(part, DefinitePart) else None
    return PartReading(
        origin=origin,
        entry=part.entry,
        answered=answered,
        excluded=excluded,
    )


def with_entry[P: Part](part: P, region: RegionResult | None) -> P:
    """`part` including the dataset_resubmit entry that reproduces it (`Part.entry`), built
    from `part` and `region`, the part's region before any same-shape merge, at
    assembly, so no deadline on the sources a response lists leaves a part without one.
    `region` is None only for a no_data or unsupported part a door builds with no region,
    whose placeholder posts no origin and no exclusions.

    A definite part posts the origin it includes and none where it is its origin: the
    door rebuilds a part posting none as its origin, reading what it asked from the
    entry's `asked`, and its rows build its origin again (`part_reading`). A no_data part
    posts its origin, a `no_observations` refusal's flagged spec, because the rebuilt placeholder lacks
    an answer spec from which to list sources. A part with no variable_text, an
    empty query's, has no entry, and one whose entry fails is logged and has none."""
    if not part.variable_text:
        return part.model_copy(update={"entry": None})
    excluded = frozenset() if region is None else _excluded(region, part)
    origin = part.origin
    if origin is None and region is not None and isinstance(part, NoDataPart):
        origin = _guarded(lambda: _own_origin(region, part), what="origin", part=part)
    entry = _guarded(
        lambda: _part_entry(region, part, origin=origin, excluded=excluded),
        what="entry",
        part=part,
    )
    if not isinstance(part, CandidatesPart) or entry is None:
        return part.model_copy(update={"entry": entry})
    picks = _guarded(
        lambda: _reading_entries(region, part, excluded=excluded), what="pick entries", part=part
    )
    return part.model_copy(update={"entry": entry, "reading_entries": picks or {}})


def _reading_asked(region: RegionResult | None, spec: Spec) -> PartAsked | None:
    """What a candidates part's question asked of the reading answering with `spec`
    (`asked.part_asked`): read from the question, or kept from the candidate's echo on a
    set a dataset_resubmit candidates entry rebuilt (`RegionResult.reading_carried_asked`).
    None with no region."""
    if region is None:
        return None
    return part_asked(
        spec,
        named=region.named_measure,
        posted=region.posted_identity,
        origin=None,
        excluded=region.excluded_sources,
        carried=region.reading_carried_asked.get(spec.spec_id),
        organisations=region.asked_exclusions,
        idle=region.idle_exclusions,
        warnings=region.warnings,
        question=QuestionInputs.of(region),
        noted_stated=region.noted_warnings,
    )


def _reading_entries(
    region: RegionResult | None, part: CandidatesPart, *, excluded: frozenset[str]
) -> dict[str, ResubmitIdentityEntry]:
    """The identity entry that picks each reading `part` shows, keyed by its spec_id
    (`CandidatesPart.reading_entries`): its identity in the window its question asked for
    (`_asked_identity`), its groups and `reading_assumptions`, the part's operations, its
    `separate` flag and `excluded`, and what the question asked of it (`_reading_asked`)."""
    picks: dict[str, ResubmitIdentityEntry] = {}
    for spec in part.candidates.specs:
        asked = _reading_asked(region, spec)
        picks[spec.spec_id] = ResubmitIdentityEntry(
            variable_text=part.variable_text or "",
            identity=_asked_identity(spec.definition.identity, asked),
            entity_groups=_entity_groups(spec),
            separate=part.separate,
            operations=list(part.operations),
            assumptions=part.reading_assumptions.get(spec.spec_id),
            asked=asked,
            excluded_sources=sorted(excluded),
        )
    return picks


def _excluded(region: RegionResult, part: Part) -> frozenset[str]:
    """The provenances `part`'s source mentions exclude that a composite reads as a
    component table (`DefinitePart.excluded_sources`, `composite.composite_exclusions`),
    which its entry and every request of its rows echo."""
    if isinstance(part, DefinitePart):
        return frozenset(part.excluded_sources)
    return frozenset(composite_exclusions(region.excluded_sources, get_index()))


def _guarded[T](build: Callable[[], T | None], *, what: str, part: Part) -> T | None:
    """What `build` returns, or None, logged, where it raises: the request bounds refuse
    it, or it fails."""
    try:
        return build()
    except Exception:
        logger.exception("the %s of part %r is left out", what, part.variable_text)
        return None


def _own_origin(region: RegionResult, part: Part) -> PartOrigin | None:
    """`part`'s answer as an origin: a definite part's region's Spec, with its groups,
    assumptions, `asked` and the publishers its Spec lists; a `no_observations` refusal's
    flagged spec. None for every other part and a definite one that states no `asked`."""
    if isinstance(part, DefinitePart):
        if part.asked is None:
            return None
        spec = region.spec
        return PartOrigin(
            identity=spec.definition.identity,
            entity_groups=_entity_groups(spec),
            assumptions=part.assumptions,
            asked=part.asked,
            publishers=_publishers(part.spec),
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
            origin=None,
            excluded=region.excluded_sources,
        ),
    )


def _part_entry(
    region: RegionResult | None,
    part: Part,
    *,
    origin: PartOrigin | None,
    excluded: frozenset[str],
) -> ResubmitEntry:
    """The dataset_resubmit entry that reproduces `part` as it stands, with no model call.

    Every entry includes the part's operations and `separate` flag.
    A definite part posts its region's Spec, its answer before any same-shape merge.
    That Spec's window is the one its question asked for (`_asked_identity`).
    The definite entry includes the Spec's groups, the part's assumptions, `asked`, `origin`
    and `excluded`, so the door merges it again as it merged it here.
    A candidates part posts each reading it shows with its groups, `reading_assumptions` and
    `excluded`.
    A no_data part a dataset_resubmit identity entry answered posts that entry again, with
    the origin the part includes, so an edit that answers no data stays editable
    (`RegionResult.posted_entry`).
    Any other no_data or unsupported part posts a placeholder of its reason or code, its
    restatement and its warnings. A no_data one also includes `origin` and `excluded`.
    A no_data placeholder includes the part's form (`_placeholder_form`) where the door can
    rebuild the refusal from it with no model call, so its choices stay open beside a
    sibling's choice or source. Without one the door restates the part as a stub."""
    variable_text = part.variable_text or ""
    operations = list(part.operations)
    if isinstance(part, DefinitePart):
        spec = part.spec if region is None else region.spec
        return ResubmitIdentityEntry(
            variable_text=variable_text,
            identity=_asked_identity(spec.definition.identity, part.asked),
            entity_groups=_entity_groups(spec),
            separate=part.separate,
            operations=operations,
            assumptions=list(part.assumptions),
            origin=origin,
            asked=part.asked,
            excluded_sources=sorted(excluded),
        )
    if isinstance(part, CandidatesPart):
        return ResubmitCandidatesEntry(
            variable_text=variable_text,
            ordering=part.candidates.ordering,
            truncated=part.candidates.truncated,
            candidates=[
                ResubmitCandidate(
                    identity=_asked_identity(spec.definition.identity, asked),
                    entity_groups=_entity_groups(spec),
                    assumptions=part.reading_assumptions.get(spec.spec_id),
                    asked=asked,
                )
                for spec in part.candidates.specs
                for asked in [_reading_asked(region, spec)]
            ],
            excluded_sources=sorted(excluded),
            separate=part.separate,
            operations=operations,
        )
    if isinstance(part, NoDataPart) and region is not None and region.posted_entry is not None:
        return region.posted_entry.model_copy(
            update={
                "variable_text": variable_text,
                "separate": part.separate,
                "operations": operations,
                "origin": part.origin,
                "excluded_sources": sorted(excluded),
            }
        )
    warnings = _placeholder_warnings(part)
    if isinstance(part, NoDataPart):
        return ResubmitPlaceholderEntry(
            variable_text=variable_text,
            status="no_data",
            reason=part.no_data.reason,
            separate=part.separate,
            operations=operations,
            origin=origin,
            excluded_sources=sorted(excluded),
            warnings=warnings,
            restatement=part.restatement,
            **_placeholder_form(region, part),
        )
    unsupported = cast("UnsupportedPart", part)
    return ResubmitPlaceholderEntry(
        variable_text=variable_text,
        status="unsupported",
        code=unsupported.unsupported.code,
        separate=part.separate,
        operations=operations,
        warnings=warnings,
        restatement=part.restatement,
    )


class _PlaceholderForm(TypedDict, total=False):
    """The form and choice facts a no_data placeholder carries (`_placeholder_form`)."""

    form: ParsedPart
    bound_roles: list[EntityRoleKey]
    direction_readings: list[dict[str, RoleAxis]]
    untold_groups: list[list[str]]


def _placeholder_form(region: RegionResult | None, part: NoDataPart) -> _PlaceholderForm:
    """The form a no_data `part`'s placeholder includes, with the choice facts its refusal
    was decided on, so the door rebuilds the refusal with no model call.

    The form is the region's parsed form as its options read it (`conjoin.asked_form`).
    A refusal the pass returned before any binder call (`RegionResult.binder_awaited`)
    includes the form alone, which the door resolves again from the same reads.
    A `unit_not_resolved` refusal that offers currencies includes the roles its places were
    bound on (`RegionResult.unit_bound_roles`).
    A `role_not_resolved` refusal that offers readings includes them and its untold places,
    unless two untold places are written alike, which only the graph's labels tell apart.
    Every other part includes none and is restated as a stub. A part that offers choices
    and has no form loses them on a sibling's click, which is logged."""
    # The sources module is imported by the region package, which the assembly imports.
    from search.engine.conjoin import asked_form

    form = None if region is None else asked_form(region)
    reason = part.no_data.reason
    facts: _PlaceholderForm = {}
    if region is None or form is None:
        pass
    elif reason == "unit_not_resolved" and part.no_data.options:
        facts = {"form": form, "bound_roles": sorted(region.unit_bound_roles)}
    elif reason == "role_not_resolved" and part.no_data.options and not _alike(region):
        facts = {
            "form": form,
            "direction_readings": [dict(reading) for reading in region.role_assignments],
            "untold_groups": [list(group) for group in region.untold_groups],
        }
    elif not region.binder_awaited:
        facts = {"form": form}
    if part.no_data.options and "form" not in facts:
        logger.warning(
            "a %s part offering %d choices posts a stub placeholder, so a sibling's click "
            "drops its choices",
            reason,
            len(part.no_data.options),
        )
    return facts


def _alike(region: RegionResult) -> bool:
    """Whether two untold places of a `role_not_resolved` refusal are written alike, so its
    options tell them apart by the graph's labels (`conjoin._untold_place_words`)."""
    named = [
        tuple(dict.fromkeys(region.words_of(name) for name in group))
        for group in region.untold_groups
    ]
    return len(set(named)) < len(named)


def _placeholder_warnings(part: Part) -> list[Warning]:
    """The warnings a placeholder entry restating `part` includes: the first
    `MAX_PLACEHOLDER_WARNINGS` of them, with any left out logged once per request
    (`asked.note_left_out`), because the rebuilt part omits them."""
    warnings = list(part.warnings)
    note_left_out("placeholder entry", "warnings", len(warnings) - MAX_PLACEHOLDER_WARNINGS)
    return warnings[:MAX_PLACEHOLDER_WARNINGS]


def _asked_identity(identity: BaseIdentity, asked: PartAsked | None) -> BaseIdentity:
    """`identity` with the window its question asked for: a latest window where it asked for
    the latest year and the identity has the one year a provider composite elected
    (`scope.provider.elect_latest_window`), so an edit of the entry, a place among them, is
    served the latest year of what it then asks. Else `identity` itself."""
    window = identity.requested_window
    if asked is None or asked.window != "latest" or window.kind != "range":
        return identity
    return identity.model_copy(
        update={"requested_window": IdentityWindowLatest(include=window.include)}
    )


def _origin_entry_identity(origin: PartOrigin) -> BaseIdentity:
    """`origin`'s identity as its part's entry posts it (`_asked_identity`), for comparison
    with a part's entry."""
    return _asked_identity(origin.identity, origin.asked)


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
    (`sources_of`). Set on every such part, [] where it lists none, so no part keeps rows
    whose requests were built beside another response's parts."""
    built: list[Part] = []
    for index, part in enumerate(parts):
        if not isinstance(part, DefinitePart | NoDataPart):
            built.append(part)
            continue
        rows = sources_of(parts, readings, index, echo=echo, coverage=coverage)
        built.append(part.model_copy(update={"sources": rows}))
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
    part's Spec has those options (`enrichment._with_part_sources`). Any exception while
    listing, a request breaking the door's bounds included, is logged with the part's index
    and its origin's spec_id, and the part lists none; the answer stands."""
    if len(readings) != len(parts):
        raise ValueError(f"{len(readings)} readings for {len(parts)} parts")
    raw_query = echo.raw_query
    if raw_query is not None and len(raw_query) > PARSED_MAX_RAW_QUERY_CHARS:
        raw_query = None
    part, origin = parts[index], readings[index].origin
    if not isinstance(part, DefinitePart | NoDataPart) or origin is None:
        return []
    try:
        return _sources(parts, readings, index, raw_query=raw_query, coverage=coverage)
    except Exception:
        logger.exception(
            "the sources of part %d (origin %s) were dropped",
            index,
            identity_spec_id(origin.identity),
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
    origin's minted rows, then the other publishers of its statistical variables that no minted row
    names (`_same_series`). A row's request posts the row's entry for this part and every
    other part's entry (`PartReading.entry`) verbatim.

    Empty where another part has no entry, or where the mint fails as a whole, which is
    logged. A request breaking the door's bounds raises `ValidationError`, which the caller
    logs (`sources_of`)."""
    part = cast("DefinitePart | NoDataPart", parts[index])
    reading = readings[index]
    origin = cast("PartOrigin", reading.origin)
    others = {position: other.entry for position, other in enumerate(readings) if position != index}
    if any(entry is None for entry in others.values()):
        return []
    inputs = {
        "variable_text": part.variable_text or "",
        "operations": part.operations,
        "excluded": reading.excluded,
    }
    try:
        minted = mint_sources(origin, **inputs, coverage=coverage)
    except Exception:
        logger.exception(
            "the sources of part %d (origin %s) failed to mint",
            index,
            identity_spec_id(origin.identity),
        )
        return []

    # The minted rows' entries include the origin with their offers (`mint.with_offers`).
    # the same_series and default rows post it alike.
    offering = with_offers(origin, minted)

    def request(entry: ResubmitIdentityEntry) -> DatasetResubmitInput:
        update: dict[str, object] = {"separate": part.separate}
        if entry.origin is origin or entry.origin == origin:
            update["origin"] = offering
        entries = [
            entry.model_copy(update=update)
            if position == index
            else cast("ResubmitEntry", others[position])
            for position in range(len(parts))
        ]
        return DatasetResubmitInput(entries=entries, raw_query=raw_query)

    answered = _answered_spec_id(part, reading)
    rows = [_minted_row(row, part, answered, request=request) for row in minted]
    own = reading.entry
    if isinstance(part, DefinitePart) and isinstance(own, ResubmitIdentityEntry):
        rows.extend(
            _same_series(
                part,
                reading,
                own,
                {row.key for row in rows},
                mark_current=not any(row.current for row in rows),
                request=request,
            )
        )
    if isinstance(own, ResubmitIdentityEntry):
        default = _default_row(part, reading, own, request=request)
        if default is not None and not any(_posts_origin(row, index, origin) for row in rows):
            rows.insert(0, default)
    return rows


def _posts_origin(row: PartSource, index: int, origin: PartOrigin) -> bool:
    """Whether `row`'s request posts, for the part at `index`, `origin`'s identity exactly,
    the request the part's default row posts (`_default_row`)."""
    entry = None if row.request is None else row.request.entries[index]
    return isinstance(entry, ResubmitIdentityEntry) and entry.identity == origin.identity


type _Request = Callable[[ResubmitIdentityEntry], DatasetResubmitInput]
"""The complete input posting one identity entry for the part beside the others'."""


def _default_row(
    part: DefinitePart | NoDataPart,
    reading: PartReading,
    own: ResubmitIdentityEntry,
    *,
    request: _Request,
) -> PartSource | None:
    """The row returning `part`, whose answer a switch moved off its origin's identity, to
    that identity exactly, including the origin: with no provenance pin, the publishers'
    election picks again; with a pin, the pin comes back, so a dataset the question named
    stays named. None for a part that is its origin or answers its origin's identity.
    The caller leaves it out where another row posts the same identity, as the origin
    minted row does and a same_series row on the one ref the origin pins does
    (`_posts_origin`)."""
    origin = reading.origin
    if part.origin is None or origin is None or own.identity == _origin_entry_identity(origin):
        return None
    entry = ResubmitIdentityEntry(
        variable_text=part.variable_text or "",
        identity=origin.identity,
        entity_groups=dict(origin.entity_groups) if origin.entity_groups else None,
        operations=list(part.operations),
        assumptions=list(origin.assumptions),
        origin=origin,
        excluded_sources=sorted(reading.excluded),
    )
    return PartSource(
        key=DEFAULT_KEY,
        label=_default_label(origin),
        kind="default",
        current=False,
        status="offered",
        request=request(entry),
    )


def _default_label(origin: PartOrigin) -> str:
    """The label of a part's default row: "Default source" for an origin pinning no
    provenance; for one pinning one ref, the label of the declared dataset it belongs to
    (`CodeIndex.dataset_of`), a provider composite's that of the dataset its first
    component reads (`composites.provenance_datasets`), else the name its Spec listed it
    by (`origin.publishers`); and "Original sources" for one pinning a set, or a ref none
    of these name."""
    pinned = (origin.identity.facets or {}).get("provenance")
    if pinned is None:
        return DEFAULT_LABEL
    if not isinstance(pinned, IdentityBindingValue):
        return ORIGINAL_SOURCES_LABEL
    index = get_index()
    for ref in provenance_datasets(pinned.ref):
        if (dataset := index.datasets.get(index.dataset_of(ref))) is not None:
            return dataset.label
    listed = {publisher.ref: publisher.label for publisher in origin.publishers}
    return listed.get(pinned.ref, ORIGINAL_SOURCES_LABEL)


def keeps_origin(origin: PartOrigin, identity: BaseIdentity) -> bool:
    """Whether `identity`, the served identity a dataset_resubmit identity entry answers, is
    one of `origin`'s sources, so the part keeps `origin`: as it stands or with no provenance
    pin, it has the spec_id of the origin's identity, as is or with no provenance pin, or one
    of the origin's offers (`PartOrigin.offers`), the spec_ids its listed rows answer, a row
    greyed since it was listed included. A provider composite is a provenance pin a row
    itself posts, and a same_series switch pins one on a row's identity. A source click
    passes; an edit of the date, a place, the measure, a breakdown or the unit leaves every
    offer. Nothing is minted, so the decision reads only what the request posts."""
    answered = {identity_spec_id(identity), identity_spec_id(_unpinned(identity))}
    own = {identity_spec_id(origin.identity), identity_spec_id(_unpinned(origin.identity))}
    return not answered.isdisjoint(own | set(origin.offers))


def _unpinned(identity: BaseIdentity) -> BaseIdentity:
    """`identity` with no provenance facet."""
    facets = {
        axis: binding for axis, binding in (identity.facets or {}).items() if axis != "provenance"
    }
    return identity.model_copy(update={"facets": facets or None})


def _answered_spec_id(part: DefinitePart | NoDataPart, reading: PartReading) -> str | None:
    """The id of the spec `part` answered before a same-shape merge
    (`PartReading.answered`). For a no-data part without that id, return the flagged
    spec's id if present."""
    if reading.answered is not None or isinstance(part, DefinitePart):
        return reading.answered
    flagged = part.no_data.flagged_match
    return None if flagged is None else flagged.spec_id


def _minted_row(
    row: MintedSource, part: DefinitePart | NoDataPart, answered: str | None, *, request: _Request
) -> PartSource:
    """The wire row of a minted row. An offer is current when it is the origin's row of a
    part that is its origin, or, on a part a switch rebuilt, when it matches the answer's spec id (`answered`). A current or greyed row posts nothing."""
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
    own: ResubmitIdentityEntry,
    named: set[str],
    *,
    mark_current: bool,
    request: _Request,
) -> list[PartSource]:
    """One row per publisher of `part`'s statistical variables whose dataset (`CodeIndex.dataset_of`)
    `named`, the minted rows' keys, leaves out, so a member publisher of a minted dataset
    adds none: those the part's origin's Spec listed in its provenance facet options
    (`PartOrigin.publishers`), where the part's answer is the origin's identity less a
    provenance pin, then any other the part's Spec lists (`ResolvedSpec.facet_options`).
    A switch to one publisher pins the provenance, which narrows the Spec's options to
    it, so the origin's keep the others listed; after a switch to another dataset the
    origin's publishers publish other statistical variables and are left out. Its request posts the
    part's entry (`PartReading.entry`) with that provenance pinned (`identity.facets`),
    including the origin the rows read, which a part that is its origin leaves off its entry.
    Where `mark_current`, no minted row being current, the row on the answer's
    provenance is current and posts nothing."""
    origin = cast("PartOrigin", reading.origin)
    spec = part.spec
    shown = spec.resolved.facets.get("provenance")
    same = _unpinned(own.identity) == _unpinned(_origin_entry_identity(origin))
    carried = origin.publishers if same else []
    index = get_index()
    rows: list[PartSource] = []
    for publisher in [*carried, *_publishers(spec)]:
        ref = publisher.ref
        if ref in named or index.dataset_of(ref) in named:
            continue
        named.add(ref)
        here = mark_current and shown is not None and shown.ref == ref
        entry = own.model_copy(update={"identity": _pinned(own.identity, ref), "origin": origin})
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
