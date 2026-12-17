"""The parsed door's synchronous checks of one part's entities, and what its leg reads of
them. The parsed door runs them on every posted part, and an entity choice
(`conjoin._option`) runs them on every option it offers, so an option the door would
refuse is not offered."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import NoReturn

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.surface_resolution import is_surface
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text


def _member_entities_for_part(part: ParsedPart, *, pointer_prefix: str) -> frozenset[str]:
    """The identities of the entities any row of the part asks for as their members
    (`ParsedEntity.members`).

    One part names a set once on each flow end its rows' `role_text` gives, so an entity
    posted with both values on one end, or with both values and a row on no end, raises
    `request_invalid` at the part's entities. An entity can be asked for as its members on
    one end and as a whole on the other.
    """
    asked: dict[str, dict[RoleAxis | None, bool]] = {}
    for entity in part.entities or ():
        ends = asked.setdefault(entity.identity, {})
        members = bool(entity.members)
        if ends.setdefault(role_axis_for_text(entity.role_text), members) != members:
            _refuse_both_readings(entity.identity, pointer_prefix=pointer_prefix)
    for identity, ends in asked.items():
        if None in ends and len(set(ends.values())) > 1:
            _refuse_both_readings(identity, pointer_prefix=pointer_prefix)
    return frozenset(identity for identity, ends in asked.items() if any(ends.values()))


def _whole_entities_for_part(part: ParsedPart) -> frozenset[str]:
    """The identities of the entities the part states are read whole: a row posts
    `ParsedEntity.members` false and none posts it true. A row that leaves `members` out
    states nothing, so an identity no row posts a value for is in neither this set nor the
    members one, and its words decide."""
    stated: dict[str, bool] = {}
    for entity in part.entities or ():
        if entity.members is not None:
            stated[entity.identity] = stated.get(entity.identity, False) or entity.members
    return frozenset(identity for identity, asked in stated.items() if not asked)


def _refuse_both_readings(identity: str, *, pointer_prefix: str) -> NoReturn:
    """Raise `request_invalid` at the part's entities for `identity` posted with both
    `members` values on one end."""
    detail = (
        f"part posts entity {identity!r} with members both true and false on one end; one "
        "entity names one set on each end of a single part, as its members or as a whole"
    )
    raise EngineInputError(detail, code="request_invalid", pointer=f"{pointer_prefix}/entities")


def _check_no_name_is_a_pin(part: ParsedPart, *, pointer_prefix: str) -> None:
    """Refuse an unpinned row whose identity, its name or its text, is a dcid another row of
    the part pins, since the two would bind as one entity: `request_invalid` at the
    unpinned row."""
    entities = part.entities or ()
    pinned = {entity.dcid for entity in entities if entity.dcid is not None}
    for index, entity in enumerate(entities):
        if entity.dcid is None and entity.identity in pinned:
            detail = (
                f"part posts entity {entity.identity!r} unpinned beside a row pinning the "
                "dcid it names; a name or text that is a pinned dcid of the part is invalid"
            )
            raise EngineInputError(
                detail,
                code="request_invalid",
                pointer=f"{pointer_prefix}/entities/{index}",
            )


def _entity_surfaces_for_part(part: ParsedPart, *, pointer_prefix: str) -> dict[str, str]:
    """Each unpinned entity's identity mapped to its text, where the text names it in other
    words (`surface_resolution.is_surface`): the words its resolution reads beside the
    name.

    A pinned row resolves nothing, so its text is display only and stays out. An unpinned
    entity resolves through one text, so one posted under two texts that are not the same
    words once normalised (`qualifier_lookup.normalize`) raises `request_invalid` at the
    part's entities.
    """
    texts: dict[str, str] = {}
    for entity in part.entities or ():
        if entity.dcid is not None:
            continue
        text = texts.setdefault(entity.identity, entity.text)
        if normalize(text) != normalize(entity.text):
            detail = (
                f"part posts entity {entity.identity!r} under two texts; one entity resolves "
                "through one text within a single part"
            )
            raise EngineInputError(
                detail,
                code="request_invalid",
                pointer=f"{pointer_prefix}/entities",
            )
    return _resolution_surfaces(part)


def _resolution_surfaces(part: ParsedPart) -> dict[str, str]:
    """Each unpinned entity's identity mapped to the first text the part posts it under,
    where that text names it in other words (`surface_resolution.is_surface`)."""
    texts: dict[str, str] = {}
    for entity in part.entities or ():
        if entity.dcid is None:
            texts.setdefault(entity.identity, entity.text)
    return {identity: text for identity, text in texts.items() if is_surface(text, identity)}


def resolver_names(
    parts: Sequence[ParsedPart],
    *,
    pinned: Sequence[Collection[str]],
    surfaces: Sequence[Mapping[str, str]],
) -> list[tuple[str, str | None]]:
    """The distinct names the request's one resolver call reads, in first-seen order: each
    entity identity a part leaves out of its `pinned` identities, with the part's surface
    for it from `surfaces`, or `None` (`entry.parsed.per_part_pre_resolved`)."""
    return list(
        dict.fromkeys(
            (entity.identity, part_surfaces.get(entity.identity))
            for part, part_pins, part_surfaces in zip(parts, pinned, surfaces, strict=True)
            for entity in part.entities or ()
            if entity.identity not in part_pins
        )
    )


def entity_count(parts: Sequence[ParsedPart]) -> int:
    """The distinct entities the parts post, as `max_entities` counts them: each dcid
    pinned anywhere, which `entry.parsed.confirm_part_pins` reads from the graph, and each
    name the resolver reads (`resolver_names`). It reads the posted rows alone."""
    pinned = [
        {entity.identity for entity in part.entities or () if entity.dcid is not None}
        for part in parts
    ]
    names = resolver_names(
        parts, pinned=pinned, surfaces=[_resolution_surfaces(part) for part in parts]
    )
    return len(set().union(*pinned)) + len(names)


def check_entity_count(parts: Sequence[ParsedPart], *, pointer: str) -> None:
    """Refuse `request_invalid` at `pointer` when the parts post more than `max_entities`
    distinct entities (`entity_count`), the bound the raw-text door's extraction keeps. It
    reads the posted rows alone, so it runs before any pin is confirmed or name resolved."""
    count = entity_count(parts)
    cap = settings().max_entities
    if count > cap:
        raise EngineInputError(
            f"the parts name {count} distinct entities; a request resolves at most {cap} "
            "(caps.max_entities), counting each pinned dcid once and each name once per "
            "text it is resolved through",
            code="request_invalid",
            pointer=pointer,
        )


def _entity_words_for_part(part: ParsedPart) -> dict[str, str]:
    """Each entity's identity mapped to the request's words for it, where they differ:
    the text of the first row with that identity. Bind masks them in the variable phrase
    (`ResolveState.entity_texts`) and refusals quote them (`RegionResult.entity_words`)."""
    words: dict[str, str] = {}
    for entity in part.entities or ():
        words.setdefault(entity.identity, entity.text)
    return {identity: text for identity, text in words.items() if identity != text}


@dataclasses.dataclass(frozen=True, slots=True)
class PartEntities:
    """What one part's entities hand its fan-out leg beside their identities."""

    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    surfaces: dict[str, str]
    words: dict[str, str]


def part_entities(part: ParsedPart, *, pointer_prefix: str) -> PartEntities:
    """Check one part's entities as the parsed door does and read what its leg needs of
    them: the identities asked for as members (`_member_entities_for_part`), those stated
    to be read whole (`_whole_entities_for_part`), the texts
    resolution reads (`_entity_surfaces_for_part`), and the request's words for each
    (`_entity_words_for_part`).

    Raises `EngineInputError` with `request_invalid` at `pointer_prefix` for entities the
    door refuses, an unpinned row whose identity another row pins among them
    (`_check_no_name_is_a_pin`), so a caller building a part checks it as the door would.
    """
    _check_no_name_is_a_pin(part, pointer_prefix=pointer_prefix)
    return PartEntities(
        member_entities=_member_entities_for_part(part, pointer_prefix=pointer_prefix),
        whole_entities=_whole_entities_for_part(part),
        surfaces=_entity_surfaces_for_part(part, pointer_prefix=pointer_prefix),
        words=_entity_words_for_part(part),
    )
