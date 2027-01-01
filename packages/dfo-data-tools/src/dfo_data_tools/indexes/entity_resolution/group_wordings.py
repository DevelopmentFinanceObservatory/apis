"""Query aliases for the common wordings of a group's or region's name, such as "G7 countries".

A group's wordings share one reading (members or the group itself), taken from the curated rows. A
name counts only when its group tops past the listed-name gate ("AU" tops on Australia). A generated
text is dropped when another entity lists it, two groups generate it, or the curated
`query_aliases.json`, which is authoritative, has it. A region's wordings read as its members, and a
group's text wins over a region's.

Build on the thread that opened the resolver, since resolvekit's stores are thread-affine.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from resolvekit import ResolutionContext, ResolutionStatus

from dfo_data_tools.indexes.entity_resolution.gate import filter_listed_candidates
from dfo_data_tools.indexes.entity_resolution.pack import pack
from dfo_data_tools.indexes.entity_resolution.types import ADMITTED_TYPES

if TYPE_CHECKING:
    from resolvekit import Resolver

    from dfo_data_tools.indexes.entity_resolution.pack.groups import GroupRegistry
    from dfo_data_tools.indexes.entity_resolution.pack.pack import AliasIndex

logger = logging.getLogger(__name__)

WORDINGS: tuple[str, ...] = (
    "{} countries",
    "{} members",
    "{} member countries",
    "{} member states",
    "{} nations",
    "{} economies",
    "{} donors",
    "{} donor countries",
    "{} creditors",
    "{} lenders",
    "all {} countries",
    "all {} members",
    "members of the {}",
    "members of {}",
    "member states of the {}",
    "member countries of the {}",
    "countries in the {}",
    "countries in {}",
    "{} countries and territories",
    "countries and territories in the {}",
    "countries and territories in {}",
)
_SET_NOUNS = frozenset(
    {
        "countries",
        "members",
        "states",
        "nations",
        "economies",
        "donors",
        "creditors",
        "lenders",
        "entities",
        "agencies",
        "providers",
        "regions",
    }
)
_TRAILING_TOTAL_RE = re.compile(r",\s*total\s*$", re.IGNORECASE)
_TRAILING_QUALIFIER_RE = re.compile(r"[(\[][^)\]]*[)\]]\s*$")

SkipReason = Literal["curated", "listed", "shared", "self_listed", "error"]
UnnamedReason = Literal["gate", "set_noun", "qualifier"]

_READING_FORMS = ("{} countries", "{} members", "{} member states")

_ADJECTIVE_OVERRIDES: Mapping[str, str | None] = {
    "caribbean": "Caribbean",
    "middle east": "Middle Eastern",
    # "American" names the United States and "Micronesian" the Federated States first.
    "americas": None,
    "micronesia": None,
    "oceania": None,
}


def region_adjective(name: str) -> str | None:
    """The adjective of a continent or subregion's English `name`, or `None`. A name joining two
    places has none.
    """
    words = name.split()
    if words and words[0].casefold() == "the":
        words = words[1:]
    key = " ".join(words).casefold()
    if key in _ADJECTIVE_OVERRIDES:
        return _ADJECTIVE_OVERRIDES[key]
    if not words or "and" in key.split() or "&" in key:
        return None
    last = words[-1]
    if last.endswith("a"):
        adjective = f"{last}n"
    elif last.endswith("pe"):
        adjective = f"{last}an"
    else:
        return None
    return " ".join([*words[:-1], adjective])


def adjective_wordings() -> tuple[str, ...]:
    return tuple(
        wording
        for wording in WORDINGS
        if wording.split()[0] in ("{}", "all") and "member" not in wording
    )


class EntityResolutionError(Exception):
    """Resolvekit returned `ResolutionStatus.ERROR` for one text in a batch."""


@dataclass(frozen=True, slots=True)
class QueryAlias:
    """`members` is true when the text names the members of the set, each as its place."""

    name: str
    members: bool = False


def load_query_aliases() -> dict[str, QueryAlias]:
    rows = json.loads(pack.query_aliases_path().read_text(encoding="utf-8"))
    return {key: QueryAlias(**row) for key, row in rows.items()}


@dataclass(frozen=True, slots=True)
class Skipped:
    """A generated text left out of the table: `self_listed` when only its group lists it and the
    group does not read as members.
    """

    text: str
    group: str
    reason: SkipReason
    owners: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Unnamed:
    group: str
    name: str
    reason: UnnamedReason


@dataclass(frozen=True, slots=True)
class Wording:
    name: str
    group: str
    members: bool


@dataclass(frozen=True, slots=True)
class GroupWordings:
    """`conflicts` maps a group whose curated rows disagree to their keys. It reads as itself."""

    aliases: Mapping[str, Wording]
    skipped: tuple[Skipped, ...]
    unnamed: tuple[Unnamed, ...]
    conflicts: Mapping[str, tuple[str, ...]]


def normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def listed_ids(
    resolver: Resolver, alias_index: AliasIndex, text: str, context: ResolutionContext
) -> list[str]:
    result = resolver.resolve(text, as_result=True, context=context, include_entity=True)
    if result.status == ResolutionStatus.ERROR:
        raise EntityResolutionError(f"resolvekit reported an internal error resolving {text!r}")
    candidates = alias_index.with_owners(result.candidates, text)
    return [
        candidate.entity_id for candidate, _ in filter_listed_candidates(resolver, text, candidates)
    ]


def entity_names(resolver: Resolver, entity_id: str) -> Iterable[str]:
    record = resolver.entity(entity_id)
    if record is None:
        return ()
    return dict.fromkeys([record.canonical_name, *(name.value for name in record.names)])


def english_names(resolver: Resolver, entity_id: str) -> Iterable[str]:
    record = resolver.entity(entity_id)
    if record is None:
        return ()
    return dict.fromkeys(
        [record.canonical_name, *(name.value for name in record.names if name.lang == "en")]
    )


def _unworded_reason(name: str) -> UnnamedReason | None:
    words = re.findall(r"\w+", name.casefold())
    if not words or words[-1] in _SET_NOUNS:
        return "set_noun"
    if _TRAILING_TOTAL_RE.search(name) or _TRAILING_QUALIFIER_RE.search(name):
        return "qualifier"
    return None


def _group_reading(
    resolver: Resolver,
    alias_index: AliasIndex,
    context: ResolutionContext,
    *,
    group: str,
    names: Iterable[str],
    curated: Mapping[str, QueryAlias],
) -> tuple[bool, tuple[str, ...]]:
    """The reading all of `group`'s wordings share, and the curated keys that disagree."""
    rows: dict[str, QueryAlias] = {}
    for name in names:
        for form in _READING_FORMS:
            key = normalize_key(form.format(name))
            row = curated.get(key)
            if row is None or key in rows:
                continue
            listed = listed_ids(resolver, alias_index, row.name, context)
            if listed and listed[0] == group:
                rows[key] = row
    readings = {row.members for row in rows.values()}
    if len(readings) > 1:
        return False, tuple(sorted(rows))
    return readings == {True}, ()


def _worded_names(
    resolver: Resolver,
    alias_index: AliasIndex,
    context: ResolutionContext,
    *,
    entity_id: str,
    names: Iterable[str],
    unnamed: list[Unnamed],
) -> list[str]:
    worded: list[str] = []
    for name in names:
        reason = _unworded_reason(name)
        if reason is None:
            listed = listed_ids(resolver, alias_index, name, context)
            if not listed or listed[0] != entity_id:
                reason = "gate"
        if reason is None:
            worded.append(name)
        else:
            unnamed.append(Unnamed(group=entity_id, name=name, reason=reason))
    return worded


def _region_wordings(
    resolver: Resolver,
    alias_index: AliasIndex,
    context: ResolutionContext,
    *,
    regions: Iterable[str],
    unnamed: list[Unnamed],
) -> dict[str, dict[str, Wording]]:
    generated: dict[str, dict[str, Wording]] = {}
    for region in regions:
        names = tuple(english_names(resolver, region))
        for name in _worded_names(
            resolver, alias_index, context, entity_id=region, names=names, unnamed=unnamed
        ):
            wording = Wording(name=name, group=region, members=True)
            adjective = region_adjective(name)
            texts = [form.format(name) for form in WORDINGS]
            if adjective is not None:
                texts += [form.format(adjective) for form in adjective_wordings()]
            for text in texts:
                generated.setdefault(normalize_key(text), {}).setdefault(region, wording)
    return generated


def build_group_wordings(
    resolver: Resolver,
    alias_index: AliasIndex,
    groups: GroupRegistry,
    *,
    curated: Mapping[str, QueryAlias],
    regions: Iterable[str] = (),
) -> GroupWordings:
    """Curated aliases win over generated text and give a group's its reading. A text a group
    generates stays the group's.
    """
    context = ResolutionContext(entity_types=ADMITTED_TYPES)
    generated: dict[str, dict[str, Wording]] = {}
    unnamed: list[Unnamed] = []
    conflicts: dict[str, tuple[str, ...]] = {}
    for group in groups:
        names = tuple(entity_names(resolver, group.entity_id))
        worded = _worded_names(
            resolver, alias_index, context, entity_id=group.entity_id, names=names, unnamed=unnamed
        )
        if not worded:
            continue
        members, disagreeing = _group_reading(
            resolver,
            alias_index,
            context,
            group=group.entity_id,
            names=names,
            curated=curated,
        )
        if disagreeing:
            conflicts[group.entity_id] = disagreeing
            logger.warning(
                "group %s: curated readings disagree (%s); its wordings read as the group",
                group.entity_id,
                ", ".join(disagreeing),
            )
        for name in worded:
            for wording in WORDINGS:
                owners = generated.setdefault(normalize_key(wording.format(name)), {})
                owners.setdefault(
                    group.entity_id,
                    Wording(name=name, group=group.entity_id, members=members),
                )
    region_texts = _region_wordings(
        resolver, alias_index, context, regions=regions, unnamed=unnamed
    )
    for text, owners in region_texts.items():
        generated.setdefault(text, owners)

    aliases: dict[str, Wording] = {}
    skipped: list[Skipped] = []
    for text, owners in sorted(generated.items()):
        if len(owners) > 1:
            skipped.extend(
                Skipped(text=text, group=group, reason="shared", owners=tuple(sorted(owners)))
                for group in sorted(owners)
            )
            continue
        ((group, wording),) = owners.items()
        if text in curated:
            skipped.append(Skipped(text=text, group=group, reason="curated"))
            continue
        try:
            listed = listed_ids(resolver, alias_index, text, context)
        except EntityResolutionError:
            logger.warning("resolvekit reported an error on generated text %r; skipped", text)
            skipped.append(Skipped(text=text, group=group, reason="error"))
            continue
        if not listed:
            aliases[text] = wording
        elif set(listed) != {group}:
            skipped.append(Skipped(text=text, group=group, reason="listed", owners=tuple(listed)))
        elif wording.members:
            aliases[text] = wording
        else:
            skipped.append(Skipped(text=text, group=group, reason="self_listed"))
    return GroupWordings(
        aliases=aliases,
        skipped=tuple(skipped),
        unnamed=tuple(unnamed),
        conflicts=conflicts,
    )
