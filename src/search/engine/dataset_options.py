"""The requests a part's dataset options post (`DefinitePart.dataset_options`,
`NoDataPart.dataset_options`).

A region offers the datasets the code index declares equivalent to its answer's
(`RegionResult.dataset_offers`). Each option's request needs every finished part of the
response, so `envelope.make_response`, the one constructor that holds them all, builds it
here. The request asks the offering part again as a parsed entry naming the dataset, and
posts every other part as the entry that keeps its answer or restates it, so a client posts
it unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from pydantic import ValidationError

from search.models import (
    _PARSED_MAX_RAW_QUERY_CHARS,
    DatasetOption,
    DatasetResubmitInput,
    EntityGroup,
    EntityRoleKey,
    GraphRef,
    ParsedPart,
    Part,
    QueryEcho,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitEntry,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
    SourceMention,
    Spec,
)

if TYPE_CHECKING:
    from search.engine.region.result import DatasetOffer

logger = logging.getLogger(__name__)


def dataset_mention(offer: DatasetOffer) -> SourceMention:
    """The included source that names `offer`'s dataset, with the dataset's label and ref."""
    return SourceMention(text=offer.dataset_label, ref=offer.dataset, polarity="include")


def _entity_groups(spec: Spec) -> dict[EntityRoleKey, EntityGroup] | None:
    """The groups `spec`'s roles were asked for as, posted beside its identity. Its keys
    are the role keys of the identity's entities; the entry validates them."""
    return cast("dict[EntityRoleKey, EntityGroup] | None", spec.resolved.entity_groups)


def kept_entry(part: Part) -> ResubmitEntry:
    """The dataset_resubmit entry that keeps `part`'s answer as it stands: a definite part's
    identity with its entity groups, operations, assumptions and excluded sources; a candidates part's set,
    each reading with its own assumptions; a placeholder restating a no_data reason or an
    unsupported code. Every entry carries the part's operations and `separate` flag.
    Raises `ValidationError` when the part's echo breaks an entry's bounds."""
    variable_text = part.variable_text or ""
    operations = list(part.operations)
    if part.status == "definite":
        spec = part.spec
        return ResubmitIdentityEntry(
            variable_text=variable_text,
            identity=spec.definition.identity,
            entity_groups=_entity_groups(spec),
            separate=part.separate,
            operations=operations,
            assumptions=list(part.assumptions),
            excluded_sources=list(part.excluded_sources),
        )
    if part.status == "candidates":
        candidates = part.candidates
        return ResubmitCandidatesEntry(
            variable_text=variable_text,
            ordering=candidates.ordering,
            truncated=candidates.truncated,
            candidates=[
                ResubmitCandidate(
                    identity=spec.definition.identity,
                    entity_groups=_entity_groups(spec),
                    assumptions=part.reading_assumptions.get(spec.spec_id),
                )
                for spec in candidates.specs
            ],
            separate=part.separate,
            operations=operations,
        )
    if part.status == "no_data":
        return ResubmitPlaceholderEntry(
            variable_text=variable_text,
            status="no_data",
            reason=part.no_data.reason,
            separate=part.separate,
            operations=operations,
        )
    return ResubmitPlaceholderEntry(
        variable_text=variable_text,
        status="unsupported",
        code=part.unsupported.code,
        separate=part.separate,
        operations=operations,
    )


def _asked_within(restatement: ParsedPart, offer: DatasetOffer) -> ParsedPart:
    """`restatement` with a source naming `offer`'s dataset added. Raises
    `ValidationError` when the added source breaks the part's bounds."""
    posted = restatement.model_dump()
    posted["sources"] = [*posted["sources"], dataset_mention(offer).model_dump()]
    return ParsedPart.model_validate(posted)


def _raw_query(echo: QueryEcho) -> str | None:
    """The query text the request echoes, when it fits a dataset_resubmit's `raw_query`."""
    query = echo.raw_query
    return query if query and len(query) <= _PARSED_MAX_RAW_QUERY_CHARS else None


def _sibling_entry(part: Part, other: Part) -> ResubmitEntry | None:
    """The entry `other`, a sibling of the offering `part`, posts beside it, or `None` when
    it has none to post. A definite sibling sharing `part`'s spec_id folded into it, so its
    identity is the merged one and answers for `part`'s places too: it posts as a parsed
    entry of its own restatement, and has no entry without one. A no_data or unsupported
    sibling posts as a parsed entry of its restatement, which keeps its refusal's detail,
    and as a placeholder without one. Any other sibling posts the entry that keeps its
    answer (`kept_entry`)."""
    folded = (
        other.status == "definite"
        and part.status == "definite"
        and other.spec.spec_id == part.spec.spec_id
    )
    if folded or other.status in ("no_data", "unsupported"):
        if other.restatement is not None:
            return ResubmitParsedEntry(part=other.restatement)
        if folded:
            return None
    return kept_entry(other)


def _options(
    parts: Sequence[Part], index: int, offers: Sequence[DatasetOffer], *, raw_query: str | None
) -> list[DatasetOption]:
    """The options of the part at `index`, one per offer, or none when the part is neither
    definite nor `no_data`, carries no restatement, a folded sibling carries none
    (`_sibling_entry`), or a request breaks the door's bounds, which is logged."""
    part = parts[index]
    if not offers or part.status not in ("definite", "no_data") or part.restatement is None:
        return []
    try:
        siblings = [
            None if i == index else _sibling_entry(part, other) for i, other in enumerate(parts)
        ]
        if any(entry is None for i, entry in enumerate(siblings) if i != index):
            return []
        options = []
        for offer in offers:
            entries = [
                ResubmitParsedEntry(part=_asked_within(part.restatement, offer))
                if entry is None
                else entry
                for entry in siblings
            ]
            options.append(
                DatasetOption(
                    dataset=GraphRef(ref=offer.dataset, label=offer.dataset_label),
                    measure_label=offer.measure_label,
                    measure_differs=offer.measure_differs,
                    years=list(offer.years),
                    input=DatasetResubmitInput(entries=entries, raw_query=raw_query),
                )
            )
    except ValidationError as exc:
        logger.warning(
            "the dataset options of part %d on %s were dropped: %s",
            index,
            [offer.dataset for offer in offers],
            exc,
        )
        return []
    return options


def with_dataset_options(
    parts: list[Part], offers: Sequence[Sequence[DatasetOffer]], *, echo: QueryEcho
) -> list[Part]:
    """`parts` with each definite or no_data part's `dataset_options` built from its
    region's `offers`, given in part order. A part with no options passes through
    unchanged."""
    if not any(offers):
        return parts
    if len(offers) != len(parts):
        raise ValueError(f"{len(offers)} offer lists for {len(parts)} parts")
    raw_query = _raw_query(echo)
    built: list[Part] = []
    for index, part in enumerate(parts):
        options = _options(parts, index, offers[index], raw_query=raw_query)
        built.append(part.model_copy(update={"dataset_options": options}) if options else part)
    return built
