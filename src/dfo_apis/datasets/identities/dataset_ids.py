"""Every id one dataset goes by, for a takedown and for the builds it refuses.

A version 1 definition with no bound row has its version 2 ids computed each time, and nothing is
written. The computation has no inverse, so two datasets at hand are compared by content names,
which need a bound graph release.
"""

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import lru_cache, partial
from types import MappingProxyType
from typing import cast

from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Held, v2_ids
from dfo_apis.search.families.dataset_content import (
    UNNAMED,
    known_names,
    read_names,
    version_2_ids,
)
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.database.dataset_blocks import DatasetBlock, DatasetIds
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import KnownDataset
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.binding.release import ReleaseNotBound

# The protection `verify-compatible` asks an image for before a rollback to it.
HONOURS = "withdrawn_contents"


def linked_ids(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, DatasetIds]:
    """`DatasetIds` without `names`. A definition that cannot be imported or placed in one family is
    listed in `uncovered`.
    """
    bound = dataset_blocks.ids_of(tx, dataset_ids)
    return {each: _linked(tx, ids) for each, ids in bound.items()}


def dataset_ids(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, DatasetIds]:
    """`linked_ids` with content `names`, for a takedown. With no graph release bound there are
    none.
    """
    linked = linked_ids(tx, dataset_ids)
    every = frozenset().union(*(ids.own for ids in linked.values()))
    known = {
        each.id: each for each in v2_versions.known_datasets(tx, {each: {each} for each in every})
    }
    return {
        each: replace(ids, names=partial(_names_read, [known[own] for own in sorted(ids.own)]))
        for each, ids in linked.items()
    }


def _names_read(datasets: Collection[KnownDataset], trace: Mapping[str, object]) -> frozenset[str]:
    sources = source_refs_of(trace)
    try:
        return frozenset().union(*(known_names(each, sources=sources) for each in datasets))
    except ReleaseNotBound:
        return frozenset()


def build_block(
    tx: Transaction,
    dataset_id: str,
    *,
    read_at: datetime | None = None,
    sources: Collection[str] | None = None,
) -> DatasetBlock | None:
    """The block that refuses a build of `dataset_id`, the one rule of every door that builds or
    publishes: under any id of the dataset, and under any blocked dataset reading the same
    content.

    Raises:
        ReleaseNotBound: A block stands and no graph release is bound.
    """
    if not (blocked := dataset_blocks.blocked_since(tx, read_at)):
        return None
    also = _compared(tx, dataset_id, blocked, sources=sources)
    return dataset_blocks.refusing_block(tx, dataset_id, read_at=read_at, also=also)


def import_blocks(
    tx: Transaction, dataset_id: str, *, sources: Collection[str]
) -> list[DatasetBlock]:
    """Every block, lifted ones included, that refuses an import of an old frame into `dataset_id`.

    Raises:
        ReleaseNotBound: As `build_block`.
    """
    if not (blocked := dataset_blocks.blocked_since(tx, _EVER)):
        return []
    also = _compared(tx, dataset_id, blocked, sources=sources)
    return dataset_blocks.import_blocks(tx, dataset_id, also=also)


_EVER = datetime.min.replace(tzinfo=UTC)


def _compared(
    tx: Transaction,
    dataset_id: str,
    blocked: Collection[tuple[str, str]],
    *,
    sources: Collection[str] | None,
) -> set[str]:
    linked = linked_ids(tx, dataset_blocks.built_from(tx, dataset_id))
    own = frozenset().union(*(ids.own for ids in linked.values()))
    read = {} if sources is None else dict.fromkeys(linked[dataset_id].own, sources)
    return {*own, *blocked_alike(tx, own, blocked, sources=read)}


def blocked_alike(
    tx: Transaction,
    own: Collection[str],
    blocked: Collection[tuple[str, str]],
    *,
    sources: Mapping[str, Collection[str]] = MappingProxyType({}),
) -> set[str]:
    """The datasets of `blocked` pairs that read, from one source, what a dataset of `own` reads.

    What a blocked dataset read is what the version taken down records, not its latest. A dataset of
    several possible families shares only content it reads with one. Stored block names count for
    `blocked` alone, since a lifted block says nothing of a build.

    Raises:
        ReleaseNotBound: `blocked` has a pair and no graph release is bound.
    """
    if not blocked:
        return set()
    built = {**_latest_sources(tx, own), **{each: [read] for each, read in sources.items()}}
    names = _names(tx, {each: {each} for each in own}, built, blocks=())
    reads = read_names(frozenset().union(*names.values()))
    withdrawn = _sources_of(v2_versions.recorded_traces(tx, blocked))
    known = _names(tx, {each: {each} for each, _ in blocked}, withdrawn, blocks=blocked)
    return {each for each, its in known.items() if not reads.isdisjoint(its)}


def _names(
    tx: Transaction,
    ids: Mapping[str, Collection[str]],
    read: Mapping[str, Sequence[Collection[str]]],
    *,
    blocks: Collection[tuple[str, str]],
) -> dict[str, frozenset[str]]:
    every = frozenset().union(*ids.values())
    each_id = v2_versions.known_datasets(tx, {each: {each} for each in every}, blocks=blocks)
    names = {
        each.id: frozenset().union(
            *(known_names(each, sources=sources) for sources in read.get(each.id, ((),)))
        )
        for each in each_id
    }
    return {each: frozenset().union(*(names[own] for own in its)) for each, its in ids.items()}


def _latest_sources(tx: Transaction, ids: Collection[str]) -> dict[str, list[list[str]]]:
    return _sources_of(v2_versions.latest_traces(tx, ids))


def _sources_of(
    traces: Iterable[tuple[str, Mapping[str, object]]],
) -> dict[str, list[list[str]]]:
    read: dict[str, list[list[str]]] = {}
    for dataset, trace in traces:
        read.setdefault(dataset, []).append(source_refs_of(trace))
    return read


def _linked(tx: Transaction, bound: Collection[str]) -> DatasetIds:
    own, imported = set(bound), set[str]()
    uncovered: dict[str, str] = {}
    unread = {each for each in own if each.startswith("spec_")}
    while unread:
        made: set[str] = set()
        for spec_id, definition in _v1_definitions(tx, unread).items():
            try:
                ids = _computed(spec_id, definition)
            except Held as held:
                ids = _fresh(definition)
                if not ids:
                    uncovered[spec_id] = str(held)
            made |= ids
        made -= own
        imported |= made
        # An imported id can have rows of its own, which bind other version 1 ids to it.
        reached = set().union(*dataset_blocks.ids_of(tx, made).values())
        unread = reached - own - made
        own |= reached
    return DatasetIds(
        own=frozenset(own),
        imported=frozenset(imported),
        uncovered=uncovered,
    )


def _fresh(definition: str) -> frozenset[str]:
    """The ids `/v2` gives the definition read as a new question, empty where it cannot place it."""
    try:
        fresh = version_2_ids(json.loads(definition))
    except (*UNNAMED, ReleaseNotBound):
        return frozenset()
    return frozenset(fresh) if len({*fresh.values()}) == 1 else frozenset()


def _v1_definitions(tx: Transaction, spec_ids: Collection[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for row in tx.fetch_all(
        "SELECT d.spec_id, d.definition FROM datasets.spec_definition d "
        "JOIN datasets.spec_registry r ON r.spec_id = d.spec_id "
        "WHERE d.spec_id = ANY(%s) AND r.identity_version = %s ORDER BY d.schema_version",
        (sorted(spec_ids), identity.IDENTITY_VERSION),
    ):
        stored = cast("dict[str, object]", row["definition"]).get("identity")
        if isinstance(stored, bytes):
            stored = stored.decode()
        found[cast(str, row["spec_id"])] = (
            stored if isinstance(stored, str) else json.dumps(stored, sort_keys=True)
        )
    return found


@lru_cache(maxsize=1024)
def _computed(spec_id: str, definition: str) -> frozenset[str]:
    """Cached, since a build asks several times."""
    value = json.loads(definition)
    if not isinstance(value, dict):
        raise Held("placement_error")
    return v2_ids(spec_id, value, runtime_rules())


__all__ = [
    "blocked_alike",
    "build_block",
    "dataset_ids",
    "import_blocks",
    "linked_ids",
]
