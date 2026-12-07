"""The `entities` part: the organisations and DAC aggregates the `dfo_graph` resolver pack names.

`entity_records` builds the records from the parties block of a release's code index, the
graph's whole populations of `ENTITY_TYPES` and each entity's `name`, `typeOf`, `alternateName`
and `dacCode` arcs, so the resolver knows an organisation whether or not a dataset has it. It
has every node typed `Organization`, `DACRecipientUnallocatedByCountry` or
`DACUnspecifiedParty`, and every declared total a request names as a whole party: a total some
dataset publishes as a provider, a whole total (`PartyRow.whole`) and a total of the bilateral
destinations (`scope_conventions.bilateral_side_total`). A record's `dac_code` is the entity's
numerically lowest `dacCode`; its other codes join its aliases, since a resolvekit entity lists
one code per system and every code must resolve. A total that has a resolver group
(`PartyRow.totals`) lists only its codes, under its dcid as name: its names resolve to the group,
and its DAC codes name the total itself. It has no record when it has no DAC code. Two records
merge only where `SAME_ENTITY` declares their nodes one organisation. Records that share a name
stay apart. A node that cannot make a record refuses the part only when the code index names it as
a party. Any other such node is left out and logged.

`parse_entities` reads the part back, refusing a malformed one.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import bilateral_side_total
from dfo_data_tools.indexes.code_index.model.types import ANY_AXIS, ANY_DATASET, PartyRow
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

EntityKind = Literal["organisation", "aggregate"]

ENTITIES_PART: Final[str] = "entities"

logger = logging.getLogger(__name__)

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
names. The graph holds no identity arc between them. `AfricaFinanceCorporation` carries the
alternate name "AFC" and is the creditor the IDS series in the DFO layer name;
`Africa_Finance_Corporation` is a base-graph node only base debt variables name, by
`lendingEntity`, and no release series holds."""


class EntityRefused(ValueError):
    """A party the `entities` part cannot have, or a part that does not parse."""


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
    releases with one `digest` have the same records."""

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
    `same_entity` maps to another record merges into it (`_merge_same`). Every other record stands
    alone, whatever name it shares.

    An entity with no graph name, one `arcs` has no node for, a population node of none of
    `ENTITY_TYPES`, a `dacCode` that is not numeric, or a merge of two kinds or of two different
    DAC codes raises `EntityRefused` where it touches one of `index`'s parties. Elsewhere it
    drops the node, the merge's mapped node for a merge, and logs every dropped node in one
    `graph_release_entities_dropped` WARNING line, so one bad node no dataset uses leaves the
    release standing."""
    chosen: dict[str, EntityKind | None] = {}
    for dcid, party in index.parties.items():
        kind = next((_KIND_BY_TYPE[t] for t in party.types if t in _KIND_BY_TYPE), None)
        if _named_total(party):
            chosen[dcid] = None if party.totals is not None else kind or "aggregate"
        elif kind is not None:
            chosen[dcid] = kind

    dcids = sorted(set(chosen) | set(population))
    found = arcs.node_arcs_many(dcids, properties=_ENTITY_PROPERTIES)
    records: list[EntityRecord] = []
    dropped: dict[str, str] = {}
    for dcid in dcids:
        try:
            record = _entity_record(dcid, found.get(dcid), index=index, chosen=chosen)
        except EntityRefused as exc:
            if dcid in index.parties:
                raise
            dropped[dcid] = str(exc)
            continue
        if record is not None:
            records.append(record)
    merged = _merge_same(records, same_entity=same_entity, parties=index.parties, dropped=dropped)
    if dropped:
        log_event(
            logger,
            logging.WARNING,
            "graph_release_entities_dropped",
            dcids=sorted(dropped),
            reasons=[dropped[dcid] for dcid in sorted(dropped)],
        )
    return merged


def _entity_record(
    dcid: str,
    answer: Mapping[str, Sequence[str]] | None,
    *,
    index: CodeIndex,
    chosen: Mapping[str, EntityKind | None],
) -> EntityRecord | None:
    """The record of `dcid`, `None` for a grouped total with no DAC code. Raises `EntityRefused`
    where the record does not build."""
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
        if dac_code is None:
            return None
        return EntityRecord(
            dcid=dcid, name=dcid, kind="aggregate", aliases=other_codes, dac_code=dac_code
        )
    name = party.label if party is not None else label_or_self_name(answer.get("name", ()), dcid)
    if name is None or not name.strip():
        raise EntityRefused(f"entity {dcid} has no graph name")
    aliases = [alias for alias in answer.get("alternateName", ()) if alias]
    return EntityRecord(
        dcid=dcid,
        name=name,
        kind=kind,
        aliases=tuple(dict.fromkeys([*aliases, *other_codes])),
        dac_code=dac_code,
    )


def _merge_same(
    records: Sequence[EntityRecord],
    *,
    same_entity: Mapping[str, str],
    parties: Collection[str],
    dropped: dict[str, str],
) -> tuple[EntityRecord, ...]:
    """`records` with each record `same_entity` maps to another present record merged into that
    record, which gains its name and aliases as aliases and, when it has none, its DAC code. A
    mapped record whose target is absent stays as it is. A pair of two kinds or of two different
    DAC codes raises `EntityRefused` where either record is one of `parties`, and otherwise
    drops the mapped record, noting why in `dropped`."""
    merged: dict[str, EntityRecord] = {record.dcid: record for record in records}
    for source_dcid, target_dcid in same_entity.items():
        source, target = merged.get(source_dcid), merged.get(target_dcid)
        if source is None or target is None:
            continue
        codes = {r.dac_code for r in (source, target) if r.dac_code is not None}
        refusal = None
        if source.kind != target.kind:
            refusal = (
                f"entities {source_dcid} and {target_dcid} merge as one but are of kinds "
                f"{source.kind} and {target.kind}"
            )
        elif len(codes) > 1:
            refusal = (
                f"entities {source_dcid} and {target_dcid} merge as one but carry the DAC codes "
                f"{sorted(codes)}"
            )
        if refusal is not None:
            if source_dcid in parties or target_dcid in parties:
                raise EntityRefused(refusal)
            dropped[source_dcid] = refusal
            del merged[source_dcid]
            continue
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
    null `dac_code`, that lists a dcid twice, or that has a record the resolver pack cannot:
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
