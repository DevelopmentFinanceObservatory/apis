"""The parsed door's checks of one part's entities. An entity choice runs them on every option, so
no option is offered that the door would refuse.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import NoReturn

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.surface_resolution import is_surface
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text


def _member_entities_for_part(part: ParsedPart, *, pointer_prefix: str) -> frozenset[str]:
    """The entities a part asks for as their members.

    An entity posted with both `members` values on one flow end raises `request_invalid`; opposite
    values on different ends are allowed.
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
    """A row that leaves `members` out states nothing, so its words decide."""
    stated: dict[str, bool] = {}
    for entity in part.entities or ():
        if entity.members is not None:
            stated[entity.identity] = stated.get(entity.identity, False) or entity.members
    return frozenset(identity for identity, asked in stated.items() if not asked)


def _refuse_both_readings(identity: str, *, pointer_prefix: str) -> NoReturn:
    detail = (
        f"part posts entity {identity!r} with members both true and false on one end; one "
        "entity names one set on each end of a single part, as its members or as a whole"
    )
    raise EngineInputError(detail, code="request_invalid", pointer=f"{pointer_prefix}/entities")


def _check_no_name_is_a_pin(part: ParsedPart, *, pointer_prefix: str) -> None:
    """A name equal to another row's pinned dcid would bind the two as one, so refuse it."""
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
    """Each unpinned entity whose text names it in other words, mapped to that text.

    One entity under two different texts raises `request_invalid`, since it resolves through one.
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
    """The distinct unpinned names the one resolver call reads, in first-seen order."""
    return list(
        dict.fromkeys(
            (entity.identity, part_surfaces.get(entity.identity))
            for part, part_pins, part_surfaces in zip(parts, pinned, surfaces, strict=True)
            for entity in part.entities or ()
            if entity.identity not in part_pins
        )
    )


def entity_count(parts: Sequence[ParsedPart]) -> int:
    """Distinct entities as `max_entities` counts them, from the posted rows alone."""
    pinned = [
        {entity.identity for entity in part.entities or () if entity.dcid is not None}
        for part in parts
    ]
    names = resolver_names(
        parts, pinned=pinned, surfaces=[_resolution_surfaces(part) for part in parts]
    )
    return len(set().union(*pinned)) + len(names)


def check_entity_count(parts: Sequence[ParsedPart], *, pointer: str) -> None:
    """Runs on the posted rows, so before any pin is confirmed or name resolved."""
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
    """Each entity's words, masked in the variable phrase at bind and quoted in refusals."""
    words: dict[str, str] = {}
    for entity in part.entities or ():
        words.setdefault(entity.identity, entity.text)
    return {identity: text for identity, text in words.items() if identity != text}


@dataclasses.dataclass(frozen=True, slots=True)
class PartEntities:
    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    surfaces: dict[str, str]
    words: dict[str, str]


def part_entities(part: ParsedPart, *, pointer_prefix: str) -> PartEntities:
    """Check one part's entities as the parsed door does.

    Raises `EngineInputError` (`request_invalid`), so a caller building a part checks it the same
    way.
    """
    _check_no_name_is_a_pin(part, pointer_prefix=pointer_prefix)
    return PartEntities(
        member_entities=_member_entities_for_part(part, pointer_prefix=pointer_prefix),
        whole_entities=_whole_entities_for_part(part),
        surfaces=_entity_surfaces_for_part(part, pointer_prefix=pointer_prefix),
        words=_entity_words_for_part(part),
    )
