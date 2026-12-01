"""The `entities` part: the organisations and DAC aggregates the `dfo_graph` resolver pack names.

`entity_records` builds the records from the parties block of a release's code index, the
graph's whole populations of `ENTITY_TYPES` and each entity's `name`, `typeOf`, `alternateName`
and `dacCode` arcs, so the resolver knows an organisation whether or not a dataset holds it. It
holds every node typed `Organization`, `DACRecipientUnallocatedByCountry` or
`DACUnspecifiedParty`, and every declared total a request names as a whole party: a total some
dataset publishes as a donor, a whole total (`PartyRow.whole`) and a total of the bilateral
destinations (`scope_conventions.bilateral_side_total`). A record's `dac_code` is the entity's
numerically lowest `dacCode`; its other codes join its aliases, since a resolvekit entity holds
one code per system and every code must resolve. A total that holds a resolver group
(`PartyRow.totals`) lists only its codes, under its dcid as name: its names resolve to the group,
and its DAC codes name the total itself. It has no record when it has no DAC code. Two records
merge only where `SAME_ENTITY` declares their nodes one organisation; records that share a name
stay apart.

`parse_entities` reads the part back, refusing a malformed one.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from code_index.query import CodeIndex
from code_index.scope_conventions import bilateral_side_total
from code_index.types import ANY_AXIS, ANY_DATASET, PartyRow
from dc_graph import label_or_self_name

EntityKind = Literal["organisation", "aggregate"]

ENTITIES_PART: Final[str] = "entities"

_KIND_BY_TYPE: Final[Mapping[str, EntityKind]] = {
    "Organization": "organisation",
    "DACRecipientUnallocatedByCountry": "aggregate",
    "DACUnspecifiedParty": "aggregate",
}
"""The party types that make an entity. `aggregate` covers both DAC residual classes: stand-ins
for parties the DAC does not name."""
ENTITY_TYPES: Final[tuple[str, ...]] = tuple(_KIND_BY_TYPE)
"""The graph types whose whole populations are entities, whether or not a dataset holds them."""
_ENTITY_PROPERTIES: Final[tuple[str, ...]] = ("alternateName", "dacCode", "name", "typeOf")

SAME_ENTITY: Final[Mapping[str, str]] = {
    "Africa_Finance_Corporation": "AfricaFinanceCorporation",
}
"""Reviewed pairs of graph nodes that are one organisation, each mapped to the dcid the data
names. The graph holds no identity arc between them. `Africa_Finance_Corporation` carries the
alternate name "AFC"; `AfricaFinanceCorporation` is the node the datasets publish."""


class EntityRefused(ValueError):
    """A party the `entities` part cannot hold, or a part that does not parse."""


class ArcAnswers(Protocol):
    """The read `entities_json` makes of each party's arcs."""

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


@dataclass(frozen=True, slots=True)
class EntityRecord:
    """One organisation or DAC aggregate the resolver pack names: its graph name, its aliases
    (the graph's `alternateName` values, then its DAC codes beyond `dac_code`) and its
    numerically lowest DAC code."""

    dcid: str
    name: str
    kind: EntityKind
    aliases: tuple[str, ...] = ()
    dac_code: str | None = None


@dataclass(frozen=True, slots=True)
class ReleaseEntities:
    """The records of a release's `entities` part and the part's SHA-256, which names them: two
    releases with one `digest` hold the same records."""

    records: tuple[EntityRecord, ...]
    digest: str


def entity_records(
    index: CodeIndex,
    arcs: ArcAnswers,
    *,
    population: Collection[str] = (),
    same_entity: Mapping[str, str] = SAME_ENTITY,
) -> tuple[EntityRecord, ...]:
    """The entity records of `index`'s parties and of `population`, the graph's entity
    populations (`ENTITY_TYPES`), sorted by dcid, with names, aliases and codes from `arcs`.

    A party takes its code-index label as its name, any other entity its graph name. A record
    `same_entity` maps to another record merges into it (`_merge_same`); every other record stands
    alone, whatever name it shares. Raises `EntityRefused` for an entity with no graph name, an
    entity `arcs` holds no node for, a `dacCode` that is not numeric, or a merge of two kinds or of
    two different DAC codes."""
    chosen: dict[str, EntityKind | None] = {}
    for dcid, party in index.parties.items():
        kind = next((_KIND_BY_TYPE[t] for t in party.types if t in _KIND_BY_TYPE), None)
        if _named_total(party):
            chosen[dcid] = None if party.totals is not None else kind or "aggregate"
        elif kind is not None:
            chosen[dcid] = kind

    dcids = sorted(set(chosen) | set(population))
    found = arcs.node_arcs_many(dcids, properties=_ENTITY_PROPERTIES)
    records = []
    for dcid in dcids:
        answer = found.get(dcid)
        if answer is None:
            raise EntityRefused(f"the graph holds no node for entity {dcid}")
        dac_code, other_codes = _split_dac_codes(answer.get("dacCode", ()), dcid=dcid)
        party = index.parties.get(dcid)
        if dcid in chosen:
            kind = chosen[dcid]
        else:
            types = answer.get("typeOf", ())
            kind = next((_KIND_BY_TYPE[t] for t in types if t in _KIND_BY_TYPE), None)
            if kind is None:
                raise EntityRefused(f"entity {dcid} has none of the types {sorted(_KIND_BY_TYPE)}")
        if kind is None:
            if dac_code is not None:
                records.append(
                    EntityRecord(
                        dcid=dcid,
                        name=dcid,
                        kind="aggregate",
                        aliases=other_codes,
                        dac_code=dac_code,
                    )
                )
            continue
        name = (
            party.label if party is not None else label_or_self_name(answer.get("name", ()), dcid)
        )
        if name is None or not name.strip():
            raise EntityRefused(f"entity {dcid} has no graph name")
        aliases = [alias for alias in answer.get("alternateName", ()) if alias]
        records.append(
            EntityRecord(
                dcid=dcid,
                name=name,
                kind=kind,
                aliases=tuple(dict.fromkeys([*aliases, *other_codes])),
                dac_code=dac_code,
            )
        )
    return _merge_same(records, same_entity=same_entity)


def _merge_same(
    records: Sequence[EntityRecord], *, same_entity: Mapping[str, str]
) -> tuple[EntityRecord, ...]:
    """`records` with each record `same_entity` maps to another present record merged into that
    record, which gains its name and aliases as aliases and, when it has none, its DAC code. A
    mapped record whose target is absent stays as it is."""
    merged: dict[str, EntityRecord] = {record.dcid: record for record in records}
    for source_dcid, target_dcid in same_entity.items():
        source, target = merged.get(source_dcid), merged.get(target_dcid)
        if source is None or target is None:
            continue
        if source.kind != target.kind:
            raise EntityRefused(
                f"entities {source_dcid} and {target_dcid} merge as one but are of kinds "
                f"{source.kind} and {target.kind}"
            )
        codes = {r.dac_code for r in (source, target) if r.dac_code is not None}
        if len(codes) > 1:
            raise EntityRefused(
                f"entities {source_dcid} and {target_dcid} merge as one but carry the DAC codes "
                f"{sorted(codes)}"
            )
        names = [source.name] if source.name != target.name else []
        merged[target_dcid] = dataclasses.replace(
            target,
            aliases=tuple(dict.fromkeys([*target.aliases, *names, *source.aliases])),
            dac_code=next(iter(codes), None),
        )
        del merged[source_dcid]
    return tuple(merged[record.dcid] for record in records if record.dcid in merged)


def _named_total(party: PartyRow) -> bool:
    return party.kind_over(ANY_AXIS) == "total" and (
        party.publishes("origin", ANY_DATASET)
        or bool(party.whole)
        or bilateral_side_total(party.dcid)
    )


def _split_dac_codes(values: Sequence[str], *, dcid: str) -> tuple[str | None, tuple[str, ...]]:
    """The numerically lowest code and the rest in numeric order."""
    codes = sorted({value for value in values if value})
    if bad := [code for code in codes if not code.isdigit()]:
        raise EntityRefused(f"entity {dcid} has dacCode {bad[0]!r}, which is not numeric")
    codes.sort(key=int)
    if not codes:
        return None, ()
    return codes[0], tuple(codes[1:])


def entities_json(records: Sequence[EntityRecord]) -> bytes:
    """`records` as the part's bytes: a JSON list in record order, keys sorted."""
    document = [
        {
            "aliases": list(record.aliases),
            "dac_code": record.dac_code,
            "dcid": record.dcid,
            "kind": record.kind,
            "name": record.name,
        }
        for record in records
    ]
    return (json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def parse_entities(data: bytes) -> tuple[EntityRecord, ...]:
    """The records of an `entities` part. Raises `EntityRefused` for a part that is not a list
    of records with a string `dcid` and `name`, a known `kind`, string `aliases` and a string or
    null `dac_code`, that lists a dcid twice, or that holds a record the resolver pack cannot:
    one whose `dcid` or `name` is empty or only whitespace."""
    try:
        rows = json.loads(data)
        if not isinstance(rows, list):
            raise TypeError(f"the part is a {type(rows).__name__}, not a list")
        records = tuple(_record(row) for row in rows)
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise EntityRefused(f"the entities part is malformed: {exc!r}") from exc
    dcids = [record.dcid for record in records]
    if len(set(dcids)) < len(dcids):
        raise EntityRefused("the entities part lists a dcid twice")
    if blank := next((r for r in records if not r.dcid.strip() or not r.name.strip()), None):
        raise EntityRefused(
            f"entity record {blank.dcid!r} named {blank.name!r} has a blank dcid or name, which "
            "the resolver pack cannot hold"
        )
    return records


def _record(row: Mapping[str, object]) -> EntityRecord:
    dcid, name, kind, aliases, dac_code = (
        row["dcid"],
        row["name"],
        row["kind"],
        row["aliases"],
        row["dac_code"],
    )
    written = (
        [alias for alias in aliases if isinstance(alias, str)] if isinstance(aliases, list) else []
    )
    if (
        not isinstance(dcid, str)
        or not isinstance(name, str)
        or (kind != "organisation" and kind != "aggregate")
        or not isinstance(aliases, list)
        or len(written) != len(aliases)
        or not (dac_code is None or isinstance(dac_code, str))
    ):
        raise TypeError(f"malformed entity record {row!r}")
    entity_kind: EntityKind = "organisation" if kind == "organisation" else "aggregate"
    return EntityRecord(
        dcid=dcid, name=name, kind=entity_kind, aliases=tuple(written), dac_code=dac_code
    )


__all__ = [
    "ENTITIES_PART",
    "ENTITY_TYPES",
    "SAME_ENTITY",
    "ArcAnswers",
    "EntityKind",
    "EntityRecord",
    "EntityRefused",
    "ReleaseEntities",
    "entities_json",
    "entity_records",
    "parse_entities",
]
