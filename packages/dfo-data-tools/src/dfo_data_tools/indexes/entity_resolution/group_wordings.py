"""Query aliases for the common wordings of a group's name, generated from its names.

Each group the registry has gets one alias per name the resolver lists for it (canonical name,
aliases and abbreviations) and per wording in `WORDINGS`: "G7 countries", "members of the G7",
"all G-7 countries" and the like. An alias maps its text to the name it was built from, so a
wording resolves to the group whose name it contains.

A group's wordings share one reading, whichever of its names they use. It comes from the
curated query aliases "<name> countries", "<name> members" and "<name> member states" that
resolve to the group under any of its names: members (the members of a set, as "G20 countries"
reads) when those rows all read members, and the group itself, as its bare name reads, when they
all read the group or none exists. A group whose curated rows disagree reads as the group itself
and is listed in `GroupWordings.conflicts`.

A name is used only when its group is the top candidate past the listed-name gate. "AU" tops on
Australia, so no wording has it. A name that already ends in a set noun ("DAC countries"),
includes a ", Total" suffix or ends in a bracketed qualifier ("Africa (DAC)") is not worded and
is recorded in `unnamed` with its reason. A generated text is dropped, and recorded in `skipped`,
when another entity lists it as a name or alias, when two groups generate it, when a curated
query alias already has it (`query_aliases.json` is authoritative), when resolvekit
reports an error on it, or when only its group lists it and the group reads as itself (the
text resolves as the group already). A text only its group lists is kept as an alias when
the group reads as members, so the reading applies.

Each continent and UN subregion gets the same wordings of its English names, and its adjective
(`region_adjective`) takes the wordings that put a noun after the name (`adjective_wordings`):
"African countries", "countries in Africa", "Latin American economies". A region's wordings
read as its members. A text a group generates stays the group's, and the region does not
generate it.

Build on the thread that opened the resolver, since resolvekit's stores are thread-affine."""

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
"""The wordings each group name is put in; `{}` stands for the name."""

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
    # The suffix rule builds no adjective from a name that is one already, or from "East".
    "caribbean": "Caribbean",
    "middle east": "Middle Eastern",
    # Each of these adjectives names something else first: "American" the United States,
    # "Micronesian" the Federated States of Micronesia. "Oceanian" is rare enough that no
    # query is known to use it.
    "americas": None,
    "micronesia": None,
    "oceania": None,
}
"""The adjectives `region_adjective` takes from this table, by name casefolded and without a
leading "the"; None where the region takes none."""


def region_adjective(name: str) -> str | None:
    """The adjective of a continent or subregion's English `name`, or None where it has none.

    `_ADJECTIVE_OVERRIDES` decides first. A name joining two places ("Latin America and the
    Caribbean") has none. Otherwise the last word takes the suffix: "-a" adds "n" ("Sub-Saharan
    Africa" is "Sub-Saharan African"), "-pe" adds "an" ("Eastern Europe" is "Eastern
    European"), and any other ending has none ("Dark Continent")."""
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
    """The wordings of `WORDINGS` that put a noun after the name, less the member ones, which
    a region's adjective takes: "{} countries" gives "African countries", and "members of
    {}" gives nothing."""
    return tuple(
        wording
        for wording in WORDINGS
        if wording.split()[0] in ("{}", "all") and "member" not in wording
    )


class EntityResolutionError(Exception):
    """Internal resolvekit failure for one text in a batch.

    Raised when resolvekit returns `ResolutionStatus.ERROR`."""


@dataclass(frozen=True, slots=True)
class QueryAlias:
    """The pack name a query text resolves as. `members` is true when the text names the
    members of the set that name resolves to, each as its place."""

    name: str
    members: bool = False


def load_query_aliases() -> dict[str, QueryAlias]:
    """The curated query aliases (`query_aliases.json`), keyed by `normalize_key`."""
    rows = json.loads(pack.query_aliases_path().read_text(encoding="utf-8"))
    return {key: QueryAlias(**row) for key, row in rows.items()}


@dataclass(frozen=True, slots=True)
class Skipped:
    """A generated text left out of the table: `curated` when `query_aliases.json` has it,
    `listed` when an entity lists it as a name or alias (`owners` names them), `shared` when
    two groups generate it (`owners` names the groups), `self_listed` when only its group lists
    it and the group does not read as members, `error` when resolvekit reported an error on it."""

    text: str
    group: str
    reason: SkipReason
    owners: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Unnamed:
    """A group name left out of the wordings: `gate` when the name does not resolve to its
    group alone, `set_noun` when it ends in a set noun, `qualifier` when it includes a ", Total"
    suffix or a bracketed qualifier."""

    group: str
    name: str
    reason: UnnamedReason


@dataclass(frozen=True, slots=True)
class Wording:
    """What a generated text resolves as: the `name` it was built from, the entity id of its
    group or region (`group`), and whether it reads as that set's members."""

    name: str
    group: str
    members: bool


@dataclass(frozen=True, slots=True)
class GroupWordings:
    """`aliases` maps each normalised generated text to the `Wording` it resolves as.
    `unnamed` lists the names left out, each with its reason. `conflicts` maps a group whose
    curated rows disagree to those rows' keys. It reads as itself."""

    aliases: Mapping[str, Wording]
    skipped: tuple[Skipped, ...]
    unnamed: tuple[Unnamed, ...]
    conflicts: Mapping[str, tuple[str, ...]]


def normalize_key(text: str) -> str:
    """The key a query alias is stored and looked up under: casefolded, whitespace collapsed."""
    return re.sub(r"\s+", " ", text.casefold()).strip()


def listed_ids(
    resolver: Resolver, alias_index: AliasIndex, text: str, context: ResolutionContext
) -> list[str]:
    """The entity ids that list `text`, ordered as the resolver ranks its survivors."""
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
    """The canonical name and the English names the resolver lists for `entity_id`."""
    record = resolver.entity(entity_id)
    if record is None:
        return ()
    return dict.fromkeys(
        [record.canonical_name, *(name.value for name in record.names if name.lang == "en")]
    )


def _unworded_reason(name: str) -> UnnamedReason | None:
    """Why `name` cannot take a wording, or None when it can: it already ends in a set noun, a
    ", Total" suffix or a bracketed qualifier."""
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
    """The reading all of `group`'s wordings share, and the curated keys that disagree.

    Reads every curated "<name> countries", "<name> members" and "<name> member states" row,
    for any of the group's `names`, that resolves to `group`. Returns `(True, ())` when they all
    read members, `(False, ())` when they all read the group or none exists, and
    `(False, keys)` when they disagree."""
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
    """Those of `names` that take a wording: the top candidate past the listed-name gate is
    `entity_id`, and the name lacks any set noun or qualifier (`_unworded_reason`). Each
    other name goes to `unnamed` with its reason."""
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
    """The texts each region in `regions` generates, by normalised text and then region: each
    `WORDINGS` wording of each English name that takes one (`_worded_names`), and each
    `adjective_wordings` wording of that name's adjective (`region_adjective`), all read as
    the region's members."""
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
    """Generate the wording aliases of every group in `groups` and every continent and
    subregion in `regions`, by resolvekit entity id.

    `curated` has the curated query aliases by normalised key. They win over a generated
    text and give a group's generated text its reading. A text a group generates is the
    group's alone, whichever region generates it too."""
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
