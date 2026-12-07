"""Build the `dfo_graph` resolvekit pack from a release's entity records and the curated aliases.

The records are the bound graph release's `entities` part (`dfo_data_tools.indexes.entity_resolution.pack.entities`). The curated
aliases are `curated_aliases.json`, authored by hand. The pack uses `domain="org"` and is
registered with the shared resolver (`dfo_data_tools.indexes.entity_resolution.shared`). The name reads below
(`organisations_named`, `stored_name_forms` and the rest) read the bound release's records,
indexed once per `entities` part."""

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
"""The pack's flat resolvekit module id. Flat because `namespace` (and so
`module_id`, which the builder writes as exactly `namespace`) is validated
against `^[a-zA-Z0-9][a-zA-Z0-9_-]*$` -- no dots -- so this cannot follow the
bundled packs' dotted convention (`geo.countries`, `org.data_sources`).
"""

NAMESPACE_PREFIX = f"{MODULE_ID}/"
"""resolvekit prefixes every custom entity id with its namespace. A caller
strips this prefix to recover the dcid a resolved entity id names."""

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
    """The packaged `curated_aliases.json` path."""
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _CURATED_FILENAME


def region_ids_path() -> Traversable:
    """The packaged `region_ids.json` path."""
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _REGION_IDS_FILENAME


def query_aliases_path() -> Traversable:
    """The packaged `query_aliases.json` path."""
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _QUERY_ALIASES_FILENAME


def geo_names_path() -> Traversable:
    """The packaged `geo_names.json` path."""
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _GEO_NAMES_FILENAME


_MINUS_SIGN = "\u2212"
_SOFT_HYPHEN = "\u00ad"


def _folded_char(char: str) -> str:
    """`char` as `fold_hyphens` reads it: a space for a hyphen or dash (Unicode category
    Pd) or the minus sign, nothing for the soft hyphen, which marks where a word may break
    without separating words, and `char` otherwise."""
    if char == _SOFT_HYPHEN:
        return ""
    if char == _MINUS_SIGN or unicodedata.category(char) == "Pd":
        return " "
    return char


def fold_hyphens(normalized: str) -> str:
    """`normalized` with every hyphen or dash (Unicode category Pd) and the minus sign, and
    the spaces around it, read as one space, and every soft hyphen dropped.

    "world bank-ida", "world bank - ida" and "world bank ida" give one form, so a name the
    records write with a hyphen matches the same name written with a space. Idempotent, so it
    folds a stored normal form and a query's alike."""
    return " ".join("".join(map(_folded_char, normalized)).split())


def org_name_key(text: str, normalize: Callable[[str], str]) -> str:
    """The form an organisation name is matched in: `normalize` (`OrgNormalizer.normalize_name`),
    then `fold_hyphens`."""
    return fold_hyphens(normalize(text))


@functools.cache
def geo_abbreviations() -> dict[str, str]:
    """The reviewed abbreviations clients write for a country, region or group ("US", "UK",
    "G7", "LDCs"), each with the dcid it names (`geo_abbreviations.json`), which
    `scripts/export_geo_names.py` adds to `geo_names`."""
    path = importlib.resources.files(_PACKAGE) / _DATA_DIR / _GEO_ABBREVIATIONS_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


@functools.cache
def _geo_names() -> dict[str, tuple[str, ...]]:
    rows = json.loads(geo_names_path().read_text(encoding="utf-8"))
    return {dcid: tuple(names) for dcid, names in rows.items()}


def geo_names(dcid: str) -> tuple[str, ...]:
    """The names Search reads the country, region or group `dcid` names by in a variable
    phrase: its canonical names in resolvekit's geo modules and its reviewed abbreviations
    ("United States", "US" and "USA" for `country/USA`; "Group of Seven" and "G7" for
    `GroupOfSeven`), read once from the committed export (`scripts/export_geo_names.py`).
    Empty for any other dcid."""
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
    """`text` casefolded with each punctuation mark read as a space, the way the source scan
    splits words: "Guinea-Bissau" and "Côte d'Ivoire" key as "guinea bissau" and
    "côte d ivoire"."""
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
    """Whether `text`, casing, spacing and punctuation aside (`_geo_word_key`), is a name the
    committed export (`geo_names`) contains for a country or a region, a continent or subregion `region_ids.json` maps:
    "Nigeria", "Sub-Saharan Africa". A group's name, as "G7" or "OECD Development
    Assistance Committee", names no place."""
    return _geo_word_key(text) in _geo_place_keys()


@functools.cache
def longest_geo_name_tokens() -> int:
    """The most word tokens any name in the committed export (`geo_names`) has."""
    return max(
        (len(re.findall(r"\w+", name)) for names in _geo_names().values() for name in names),
        default=0,
    )


def geo_name_forms(text: str) -> tuple[str, ...]:
    """Each name of a country, region or group contained in the committed export (`geo_names`) that
    is `text` casing and spacing aside, as the export writes it: ("South Africa",) for
    "south africa". Empty when `text` names none."""
    return _geo_forms().get(_geo_key(text), ())


@functools.cache
def curated_aliases() -> Mapping[str, tuple[str, ...]]:
    """The packaged curated aliases (`curated_aliases.json`), by dcid."""
    rows = json.loads(curated_path().read_text(encoding="utf-8"))
    return {dcid: tuple(aliases) for dcid, aliases in rows.items()}


def dangling_curated(
    records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]] | None = None
) -> list[str]:
    """The dcids `curated`, the packaged curated aliases by default, names that no record of
    `records` has, sorted. The pack leaves their aliases out: a release without a party
    has nothing for its alias to name."""
    names = curated_aliases() if curated is None else curated
    return sorted(set(names) - {record.dcid for record in records})


def _entity_type(kind: str) -> str:
    if kind == "organisation":
        return ENTITY_TYPE_ORGANISATION
    if kind == "aggregate":
        return ENTITY_TYPE_AGGREGATE
    raise ValueError(f"unknown record kind {kind!r}, expected 'organisation' or 'aggregate'")


def _deduped_aliases(*, name: str, raw_aliases: Sequence[str], normalizer) -> list[str]:
    """Keep aliases in order, dropping empty or duplicate normalised names.

    `OrgNormalizer` catches legal-suffix collisions that casefolding misses."""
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
    """One pack row per record, with its aliases and the curated aliases of its dcid. A curated
    alias of a dcid no record has is left out (`dangling_curated`)."""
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
    """Every name the pack stores for a row, mapped to that row as an org-pack candidate.

    Keys and queries both pass through `normalize`, which is `OrgNormalizer.normalize_name`
    (the form the BYOD build stores as `value_norm`) followed by `fold_hyphens` (the form the
    listed-name gate compares organisation names in)."""

    owners: Mapping[str, tuple[CandidateSummary, ...]]
    normalize: Callable[[str], str]

    def owners_of(self, text: str) -> tuple[CandidateSummary, ...]:
        return self.owners.get(self.normalize(text), ())

    def with_owners(
        self, candidates: Sequence[CandidateSummary], text: str
    ) -> tuple[CandidateSummary, ...]:
        """Append each row that stores `text` as a name and is missing from `candidates`.

        Resolvekit generates no candidate for many stored aliases. Its org exact-name and
        acronym sources skip `alias` rows, so `OAPEC` misses its organisation. Resolvekit
        offers only `groups/OPEC`, which the gate rejects. The BYOD build stores each alias
        with its punctuation, which the org query profile strips, so `C&A Foundation` misses
        in every source. Appended owners have no confidence, so they rank after resolvekit's
        candidates, and they pass the listed-name gate like any other candidate."""
        present = {candidate.entity_id for candidate in candidates}
        owners = tuple(owner for owner in self.owners_of(text) if owner.entity_id not in present)
        return (*candidates, *owners)


def build_alias_index(
    *, records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]]
) -> AliasIndex:
    """Index the canonical name and every alias of each row `build_pack` writes.

    The rows come from the same `_rows` call on the same inputs, so the index has exactly
    the names the pack contains. Each candidate has no confidence."""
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
    """What the name reads know of one release's records and the curated aliases: the alias
    index, each stored name's written forms by normal form, each organisation's names by dcid,
    and the most word tokens and normal-form words any stored name has."""

    alias_index: AliasIndex
    forms: Mapping[str, tuple[str, ...]]
    organisation_forms: Mapping[str, tuple[str, ...]]
    longest_tokens: int
    longest_words: int


def stored_names(records: Sequence[EntityRecord]) -> StoredNames:
    """The `StoredNames` of `records` and the curated aliases."""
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
"""The releases whose entity records the process indexes at once, the newest first: the served
release's and those of the releases it replaced, which requests bound before a swap still read.
Bounds both `SharedResolver`'s packs and the `StoredNames` `names_of` keeps."""

_names: dict[str, StoredNames] = {}
_names_lock = threading.Lock()


def names_of(entities: ReleaseEntities) -> StoredNames:
    """The `StoredNames` of `entities`, built once per `entities` part. The build runs outside
    the lock, so reads of other parts never wait on it; two callers that miss together each
    build, and the first to finish is kept."""
    with _names_lock:
        found = _names.pop(entities.digest, None)
        if found is not None:
            _names[entities.digest] = found
            return found
    built = stored_names(entities.records)
    with _names_lock:
        found = _names.pop(entities.digest, built)
        _names[entities.digest] = found
        while len(_names) > PACKS_KEPT:
            del _names[next(iter(_names))]
        return found


def _bound_names() -> StoredNames:
    """The `StoredNames` of the bound release. Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound`
    when no release is bound."""
    return names_of(current_views().entities)


def organisations_named(text: str) -> frozenset[str]:
    """The dcids of the organisations the pack stores `text` as a name or alias of: IBRD
    and IDA for "World Bank", the International Monetary Fund for "IMF". Read from the bound
    release's entity records and the curated aliases the shared resolver indexes, with no
    resolver started. Countries and other places are outside the pack, so a place name names
    none."""
    return frozenset(
        candidate.entity_id.removeprefix(NAMESPACE_PREFIX)
        for candidate in _bound_names().alias_index.owners_of(text)
        if candidate.entity_type == ENTITY_TYPE_ORGANISATION
    )


def is_stored_name(text: str) -> bool:
    """Whether the pack stores `text` as the name or an alias of any of its records, an
    organisation, a DAC aggregate or a residual: "developing countries unspecified" for the
    DAC's bilateral unallocated line."""
    return bool(_bound_names().alias_index.owners_of(text))


def longest_stored_name_tokens() -> int:
    """The most word tokens any name or alias the pack stores has, as the bound release's
    records and the curated aliases write it, so a reader stepping a text by those tokens
    reaches every stored name."""
    return _bound_names().longest_tokens


def stored_name_forms(text: str) -> tuple[str, ...]:
    """Each name or alias the pack stores that is `text` in its normal form
    (`is_stored_name`), as the bound release's records and the curated aliases write it:
    ("Africa Finance Corporation",) for "africa finance corporation". Empty when the pack
    stores none."""
    names = _bound_names()
    return names.forms.get(names.alias_index.normalize(text), ())


def warm_geo_forms() -> None:
    """Read the geo name forms (`geo_name_forms`) and place names (`names_a_geo_place`) now,
    so no request is the one that builds them."""
    _geo_forms()
    _geo_place_keys()
    longest_geo_name_tokens()


def is_organisation_name(text: str) -> bool:
    """Whether `text` is a name the pack stores for an organisation (`organisations_named`)."""
    return bool(organisations_named(text))


def written_as_stored(word: str) -> bool:
    """Whether `word` names an organisation (`organisations_named`) and is written as a word
    of a name or alias the pack stores for it, casing kept: "Gavi" of "Gavi, the Vaccine
    Alliance", "AfDB", "IsDB"."""
    forms = _bound_names().organisation_forms
    return any(
        word in re.findall(r"\w+", form)
        for dcid in organisations_named(word)
        for form in forms.get(dcid, ())
    )


def longest_name_words() -> int:
    """The most words any name or alias the pack stores has, in its normal form."""
    return _bound_names().longest_words


def build_pack(*, records: Sequence[EntityRecord], curated: Mapping[str, Sequence[str]]) -> Path:
    """Build the pack of `records` and `curated` (a `{dcid: [alias, ...]}` map) in a fresh
    directory under the system temp space, and return that directory. The caller deletes it once
    no resolver reads it.

    The pack depends on the served release, so it is built in writable scratch space and never
    in the resolvekit cache (`RESOLVEKIT_CACHE_DIR`), which the image bakes and a serving
    process mounts read-only. Sets `RESOLVEKIT_OFFLINE=1`. A curated alias of a dcid no record
    contains is left out (`dangling_curated`)."""
    # The build step `Resolver.from_records` runs before it loads the pack. It reports the
    # pack directory, which the public constructor does not. resolvekit is pinned exactly.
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
