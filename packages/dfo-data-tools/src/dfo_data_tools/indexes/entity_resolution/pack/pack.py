"""The `dfo_graph` resolvekit pack, built from the release's entity records and the curated aliases,
and name reads over the same records.
"""

from __future__ import annotations

import functools
import importlib.resources
import json
import os
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.binding.release import current_views
from dfo_data_tools.indexes.entity_resolution.pack.entities import EntityRecord, ReleaseEntities

if TYPE_CHECKING:
    from resolvekit.core.model.result import CandidateSummary

MODULE_ID = "dfo_graph"
"""Flat, because resolvekit's namespace pattern allows no dots."""

NAMESPACE_PREFIX = f"{MODULE_ID}/"
"""resolvekit prefixes every custom entity id with this. Strip it to recover the dcid."""

ENTITY_TYPE_ORGANISATION = "org.organisation"
ENTITY_TYPE_AGGREGATE = "org.dac_aggregate"

_PACKAGE = "dfo_data_tools.indexes.entity_resolution"
_DATA_DIR = "data"
_CURATED_FILENAME = "curated_aliases.json"
_REGION_IDS_FILENAME = "region_ids.json"
_QUERY_ALIASES_FILENAME = "query_aliases.json"
_GEO_NAMES_FILENAME = "geo_names.json"
_GEO_ABBREVIATIONS_FILENAME = "geo_abbreviations.json"

_CODE_SYSTEM = "dac"
_ALIAS_COLUMN_PREFIX = "alias"
_ORG_PACK_ID = "org"


def curated_path() -> Traversable:
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _CURATED_FILENAME


def region_ids_path() -> Traversable:
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _REGION_IDS_FILENAME


def query_aliases_path() -> Traversable:
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _QUERY_ALIASES_FILENAME


def geo_names_path() -> Traversable:
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _GEO_NAMES_FILENAME


_MINUS_SIGN = "\u2212"
_SOFT_HYPHEN = "\u00ad"


def _folded_char(char: str) -> str:
    """A soft hyphen marks a break without separating words, so it is dropped."""
    if char == _SOFT_HYPHEN:
        return ""
    if char == _MINUS_SIGN or unicodedata.category(char) == "Pd":
        return " "
    return char


def fold_hyphens(normalized: str) -> str:
    """So a name written with a hyphen matches one written with a space. Idempotent."""
    return " ".join("".join(map(_folded_char, normalized)).split())


def org_name_key(text: str, normalize: Callable[[str], str]) -> str:
    return fold_hyphens(normalize(text))


@functools.cache
def geo_abbreviations() -> dict[str, str]:
    path = importlib.resources.files(_PACKAGE) / _DATA_DIR / _GEO_ABBREVIATIONS_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


@functools.cache
def _geo_names() -> dict[str, tuple[str, ...]]:
    rows = json.loads(geo_names_path().read_text(encoding="utf-8"))
    return {dcid: tuple(names) for dcid, names in rows.items()}


def geo_names(dcid: str) -> tuple[str, ...]:
    """The names Search reads a country, region or group by in a variable phrase, from the committed
    export. Empty for any other dcid.
    """
    return _geo_names().get(dcid, ())


@functools.cache
def _geo_forms() -> dict[str, tuple[str, ...]]:
    forms: dict[str, list[str]] = {}
    for names in _geo_names().values():
        for name in names:
            forms.setdefault(_geo_key(name), []).append(name)
    return {key: tuple(dict.fromkeys(written)) for key, written in forms.items()}


def _geo_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _geo_word_key(text: str) -> str:
    """Punctuation reads as a space, as the source scan splits words."""
    return " ".join(
        "".join(
            " " if char.isspace() or unicodedata.category(char).startswith("P") else char
            for char in text.casefold()
        ).split()
    )


@functools.cache
def _geo_place_keys() -> frozenset[str]:
    rows = json.loads(region_ids_path().read_text(encoding="utf-8"))
    regions = {row["dcid"] for row in rows}
    return frozenset(
        _geo_word_key(name)
        for dcid, names in _geo_names().items()
        if dcid.startswith("country/") or dcid in regions
        for name in names
    )


def names_a_geo_place(text: str) -> bool:
    """A group's name, such as "G7", names no place."""
    return _geo_word_key(text) in _geo_place_keys()


@functools.cache
def longest_geo_name_tokens() -> int:
    return max(
        (len(re.findall(r"\w+", name)) for names in _geo_names().values() for name in names),
        default=0,
    )


def geo_name_forms(text: str) -> tuple[str, ...]:
    """Each exported name equal to `text`, casing and spacing aside, as the export writes it."""
    return _geo_forms().get(_geo_key(text), ())


@functools.cache
def curated_aliases() -> Mapping[str, tuple[str, ...]]:
    rows = json.loads(curated_path().read_text(encoding="utf-8"))
    return {dcid: tuple(aliases) for dcid, aliases in rows.items()}


def dangling_curated(
    records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]] | None = None
) -> list[str]:
    """A release without a party has nothing for its alias to name, so the pack leaves those out."""
    names = curated_aliases() if curated is None else curated
    return sorted(set(names) - {record.dcid for record in records})


def _entity_type(kind: str) -> str:
    if kind == "organisation":
        return ENTITY_TYPE_ORGANISATION
    if kind == "aggregate":
        return ENTITY_TYPE_AGGREGATE
    raise ValueError(f"unknown record kind {kind!r}, expected 'organisation' or 'aggregate'")


def _deduped_aliases(*, name: str, raw_aliases: Sequence[str], normalizer) -> list[str]:
    """`OrgNormalizer` catches legal-suffix collisions that casefolding misses."""
    seen = {normalizer.normalize_name(name)}
    kept = []
    for alias in raw_aliases:
        if not alias:
            continue
        key = normalizer.normalize_name(alias)
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(alias)
    return kept


def _rows(
    *, records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]], normalizer
) -> list[dict]:
    rows = []
    for record in records:
        aliases = _deduped_aliases(
            name=record.name,
            raw_aliases=[*record.aliases, *curated.get(record.dcid, ())],
            normalizer=normalizer,
        )
        row = {
            "id": record.dcid,
            "name": record.name,
            "entity_type": _entity_type(record.kind),
            _CODE_SYSTEM: record.dac_code,
        }
        for index, alias in enumerate(aliases):
            row[f"{_ALIAS_COLUMN_PREFIX}{index}"] = alias
        rows.append(row)
    return rows


@dataclass(frozen=True, slots=True)
class AliasIndex:
    """Keys and queries pass through `OrgNormalizer.normalize_name` then `fold_hyphens`, matching
    the stored `value_norm` and the listed-name gate.
    """

    owners: Mapping[str, tuple[CandidateSummary, ...]]
    normalize: Callable[[str], str]

    def owners_of(self, text: str) -> tuple[CandidateSummary, ...]:
        return self.owners.get(self.normalize(text), ())

    def with_owners(
        self, candidates: Sequence[CandidateSummary], text: str
    ) -> tuple[CandidateSummary, ...]:
        """Appends rows that store `text` but resolvekit did not propose: its exact-name and acronym
        sources skip aliases (`OAPEC`), and punctuation in stored aliases defeats the org query
        profile (`C&A Foundation`). Appended owners have no confidence, so they rank last.
        """
        present = {candidate.entity_id for candidate in candidates}
        owners = tuple(owner for owner in self.owners_of(text) if owner.entity_id not in present)
        return (*candidates, *owners)


def build_alias_index(
    *, records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]]
) -> AliasIndex:
    """Rows come from the same `_rows` call as `build_pack`, so the index has exactly the pack's
    names.
    """
    from resolvekit.core.model.result import CandidateSummary
    from resolvekit.packs.org.normalizer import OrgNormalizer

    normalizer = OrgNormalizer()
    owners: dict[str, list[CandidateSummary]] = {}
    for row in _rows(records=records, curated=curated, normalizer=normalizer):
        candidate = CandidateSummary(
            entity_id=f"{NAMESPACE_PREFIX}{row['id']}",
            canonical_name=row["name"],
            entity_type=row["entity_type"],
            pack_id=_ORG_PACK_ID,
        )
        names = [row["name"]] + [
            value for column, value in row.items() if column.startswith(_ALIAS_COLUMN_PREFIX)
        ]
        for key in dict.fromkeys(org_name_key(name, normalizer.normalize_name) for name in names):
            if key:
                owners.setdefault(key, []).append(candidate)
    return AliasIndex(
        owners={key: tuple(candidates) for key, candidates in owners.items()},
        normalize=functools.partial(org_name_key, normalize=normalizer.normalize_name),
    )


@dataclass(frozen=True, slots=True)
class StoredNames:
    alias_index: AliasIndex
    forms: Mapping[str, tuple[str, ...]]
    organisation_forms: Mapping[str, tuple[str, ...]]
    longest_tokens: int
    longest_words: int


def stored_names(records: Sequence[EntityRecord]) -> StoredNames:
    curated = curated_aliases()
    alias_index = build_alias_index(records=records, curated=curated)
    written = {
        record.dcid: (record.name, *record.aliases, *curated.get(record.dcid, ()))
        for record in records
    }
    forms: dict[str, list[str]] = {}
    for names in written.values():
        for name in names:
            if key := alias_index.normalize(name):
                forms.setdefault(key, []).append(name)
    return StoredNames(
        alias_index=alias_index,
        forms={key: tuple(dict.fromkeys(names)) for key, names in forms.items()},
        organisation_forms={
            record.dcid: written[record.dcid] for record in records if record.kind == "organisation"
        },
        longest_tokens=max(
            (len(re.findall(r"\w+", name)) for names in written.values() for name in names),
            default=0,
        ),
        longest_words=max((len(key.split()) for key in alias_index.owners), default=0),
    )


PACKS_KEPT = 3
"""The served release and those it replaced, which requests bound before a swap still read."""

names: dict[str, StoredNames] = {}
_names_lock = threading.Lock()


def names_of(entities: ReleaseEntities) -> StoredNames:
    """Built once per `entities` part, outside the lock, so other reads never wait on it."""
    with _names_lock:
        found = names.pop(entities.digest, None)
        if found is not None:
            names[entities.digest] = found
            return found
    built = stored_names(entities.records)
    with _names_lock:
        found = names.pop(entities.digest, built)
        names[entities.digest] = found
        while len(names) > PACKS_KEPT:
            del names[next(iter(names))]
        return found


def _bound_names() -> StoredNames:
    """Raises `ReleaseNotBound`."""
    return names_of(current_views().entities)


def organisations_named(text: str) -> frozenset[str]:
    """No resolver is started. Places are outside the pack, so a place name names none."""
    return frozenset(
        candidate.entity_id.removeprefix(NAMESPACE_PREFIX)
        for candidate in _bound_names().alias_index.owners_of(text)
        if candidate.entity_type == ENTITY_TYPE_ORGANISATION
    )


def is_stored_name(text: str) -> bool:
    return bool(_bound_names().alias_index.owners_of(text))


def longest_stored_name_tokens() -> int:
    return _bound_names().longest_tokens


def stored_name_forms(text: str) -> tuple[str, ...]:
    names = _bound_names()
    return names.forms.get(names.alias_index.normalize(text), ())


def warm_geo_forms() -> None:
    """So no request is the one that builds them."""
    _geo_forms()
    _geo_place_keys()
    longest_geo_name_tokens()


def is_organisation_name(text: str) -> bool:
    return bool(organisations_named(text))


def written_as_stored(word: str) -> bool:
    """Whether `word` names an organisation and is written, casing kept, as a word of a stored name."""
    forms = _bound_names().organisation_forms
    return any(
        word in re.findall(r"\w+", form)
        for dcid in organisations_named(word)
        for form in forms.get(dcid, ())
    )


def longest_name_words() -> int:
    return _bound_names().longest_words


def build_pack(*, records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]]) -> Path:
    """Builds the pack in a fresh temp directory, which the caller deletes once no resolver reads
    it.

    It depends on the served release, so it never goes in `RESOLVEKIT_CACHE_DIR`, which a serving
    process mounts read-only. Sets `RESOLVEKIT_OFFLINE=1`.
    """
    # A private helper that reports the pack directory, which the public constructor does not.
    # resolvekit is pinned exactly.
    from resolvekit.core.api._byod import prepare_standalone_pack
    from resolvekit.packs.org.normalizer import OrgNormalizer

    rows = _rows(records=records, curated=curated, normalizer=OrgNormalizer())

    _FIXED_ROW_KEYS = 4  # id, name, entity_type, and the "dac" code column
    max_row_width = max((len(row) for row in rows), default=_FIXED_ROW_KEYS)
    # `from_records` declares alias columns for the whole pack, so size them to the widest row.
    alias_columns = [f"{_ALIAS_COLUMN_PREFIX}{i}" for i in range(max_row_width - _FIXED_ROW_KEYS)]

    os.environ["RESOLVEKIT_OFFLINE"] = "1"

    outcome = prepare_standalone_pack(
        data=rows,
        domain="org",
        namespace=MODULE_ID,
        name="name",
        id="id",
        aliases=alias_columns,
        codes=[_CODE_SYSTEM],
        attrs=None,
        entity_type="entity_type",
        cache=False,
    )
    return Path(outcome.pack_dir)
