"""Every id one dataset goes by, for a takedown and for the builds it refuses.

`datasets.id_map` and `datasets.spec_alias` bind the ids an operator or a build proved to be one
dataset (`dataset_blocks.ids_of`). A version 1 definition posted after the map was loaded has no
row there, so its version 2 ids are computed from the definition itself (`import_v1.v2_ids`),
each time they are needed. One the importer cannot place has the ids a fresh read of it has on
`/v2`, which need the bound graph release. Nothing here writes. The computation has no inverse:
a version 2 id does not lead to a version 1 dataset that no row binds to it. Two datasets at hand
are compared by the names of their contents (`DatasetIds.names`), which need the release too.
"""

import json
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import lru_cache, partial
from types import MappingProxyType
from typing import cast

from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Held, V2Ids, v2_ids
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

# The protection `verify-compatible` asks an image for before a rollback to it: its builds
# (`build_block`) and its Search answers compare what datasets hold, by content as well as by id.
HONOURS = "withdrawn_contents"


def linked_ids(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, DatasetIds]:
    """The `DatasetIds` of each dataset of `dataset_ids`, computed for every version 1 definition
    stored under one of its ids, and without `names`. A definition that cannot be imported, and that
    a fresh read places in no one family, is in `uncovered`, and its dataset keeps the ids that rows
    bind to it."""
    bound = dataset_blocks.ids_of(tx, dataset_ids)
    return {each: _linked(tx, ids) for each, ids in bound.items()}


def dataset_ids(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, DatasetIds]:
    """`linked_ids` with the `names` of the content of each dataset, for a takedown, which compares
    datasets that no id links. With no graph release bound none has any."""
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
    """The names of the content of `datasets`, the ids of one dataset, as the version with `trace`
    read it."""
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
    """The block that refuses a build of `dataset_id` on either surface, `None` when none does: the
    one rule of every door that builds or publishes. It is `dataset_blocks.refusing_block` under
    each id of the dataset (`linked_ids`), and under each blocked dataset that reads the same
    content (`blocked_alike`) as it, or as one it is derived from. `sources` are the datasets the
    build read, where it has read them, else those its latest version records. While nothing is
    blocked it is one read.

    Raises:
        ReleaseNotBound: a block stands and no graph release is bound, so the contents cannot be
            compared. No build runs without one either.
    """
    if not (blocked := dataset_blocks.blocked_since(tx, read_at)):
        return None
    also = _compared(tx, dataset_id, blocked, sources=sources)
    return dataset_blocks.refusing_block(tx, dataset_id, read_at=read_at, also=also)


def import_blocks(
    tx: Transaction, dataset_id: str, *, sources: Collection[str]
) -> list[DatasetBlock]:
    """Every block that refuses an import of an old frame, read from `sources`, into `dataset_id`:
    `dataset_blocks.import_blocks` under each dataset that `build_block` looks at, lifted blocks
    included. While no dataset has ever been blocked it is one read.

    Raises:
        ReleaseNotBound: as `build_block` raises.
    """
    if not (blocked := dataset_blocks.blocked_since(tx, _EVER)):
        return []
    also = _compared(tx, dataset_id, blocked, sources=sources)
    return dataset_blocks.import_blocks(tx, dataset_id, also=also)


_EVER = datetime.min.replace(tzinfo=UTC)
"""Before every lift, so each lifted block is among those since then."""


def _compared(
    tx: Transaction,
    dataset_id: str,
    blocked: Collection[tuple[str, str]],
    *,
    sources: Collection[str] | None,
) -> set[str]:
    """Every id of `dataset_id` and of the datasets it is derived from, and those of the `blocked`
    pairs that read the same content (`blocked_alike`)."""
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
    """Those of the `blocked` (dataset, version) pairs' datasets that read what one of the datasets
    `own` reads, from the same source, under whatever id. What a blocked dataset read is what the
    version taken down records: its latest version can have read another source. A dataset that can be of several families shares only the content it reads
    with one (`dataset_content.read_names`), so it builds while another source of its measure is
    blocked. `sources` has what a build read, by dataset, in place of what its latest version
    records. The names a block keeps count for the pairs of `blocked` alone, and none for `own`,
    since a lifted block says nothing of a build.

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


def stored_alike(
    tx: Transaction,
    stored: Mapping[tuple[str, str], Mapping[str, object]],
    taken: Collection[tuple[str, str]],
    stop: float,
) -> set[tuple[str, str]]:
    """Those of the `stored` (dataset, version) pairs that read what one of the pairs `taken` down
    read, from the same source, under whatever id: the comparison of `blocked_alike`, for a
    takedown to name the versions it leaves. `stored` has the part of the trace of each that
    names its sources. Two definitions that name no source share a name whatever they read, so a
    pair that records other sources than those taken down is no match.

    Raises:
        TimeoutError: `time.monotonic()` passed `stop` with versions left to compare.
        ReleaseNotBound: there is something to compare and no graph release is bound.
    """
    if not stored:
        return set()
    withdrawn = _sources_of(v2_versions.recorded_traces(tx, taken))
    names = _names(tx, {each: {each} for each, _ in taken}, withdrawn, blocks=taken)
    reads = read_names(frozenset().union(*names.values()))
    if not reads:
        return set()
    of_each = [withdrawn.get(dataset) or [[]] for dataset, _ in taken]
    # One taken down without its sources can have read any.
    known_sources = all(sources for each in of_each for sources in each)
    read = {source for each in of_each for sources in each for source in sources}
    datasets = {dataset: {dataset} for dataset, _ in stored}
    known = {each.id: each for each in v2_versions.known_datasets(tx, datasets, blocks=())}
    alike = set[tuple[str, str]]()
    for pair, trace in stored.items():
        if time.monotonic() > stop:
            raise TimeoutError
        sources = source_refs_of(trace)
        if known_sources and sources and read.isdisjoint(sources):
            continue
        if not reads.isdisjoint(known_names(known[pair[0]], sources=sources)):
            alike.add(pair)
    return alike


def _names(
    tx: Transaction,
    ids: Mapping[str, Collection[str]],
    read: Mapping[str, Sequence[Collection[str]]],
    *,
    blocks: Collection[tuple[str, str]],
) -> dict[str, frozenset[str]]:
    """The names of the content of each dataset of `ids`, which has its ids. `read` has the sources
    of each version of an id that counts, and `blocks` the pairs whose stored names do."""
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
    """The sources of the latest version of each dataset of `ids` that records them."""
    return _sources_of(v2_versions.latest_traces(tx, ids))


def _sources_of(
    traces: Iterable[tuple[str, Mapping[str, object]]],
) -> dict[str, list[list[str]]]:
    read: dict[str, list[list[str]]] = {}
    for dataset, trace in traces:
        read.setdefault(dataset, []).append(source_refs_of(trace))
    return read


def _linked(tx: Transaction, bound: Collection[str]) -> DatasetIds:
    own, imported, possible = set(bound), set[str](), set[str]()
    uncovered: dict[str, str] = {}
    unread = {each for each in own if each.startswith("spec_")}
    while unread:
        made: set[str] = set()
        for spec_id, definition in _v1_definitions(tx, unread).items():
            try:
                ids = _computed(spec_id, definition)
            except Held as held:
                ids = _fresh(definition)
                if not ids.imported:
                    uncovered[spec_id] = str(held)
            made |= ids.imported
            possible |= ids.possible
        made -= own
        imported |= made
        # An imported id can have rows of its own, which bind other version 1 ids to it.
        reached = set().union(*dataset_blocks.ids_of(tx, made).values())
        unread = reached - own - made
        own |= reached
    return DatasetIds(
        own=frozenset(own),
        imported=frozenset(imported),
        possible=frozenset(own | possible),
        uncovered=uncovered,
    )


def _fresh(definition: str) -> V2Ids:
    """The version 2 ids `/v2` gives a definition's JSON text when it reads it as a new question
    (`version_2_ids`). They are `imported` where the content places it in one family, and
    `possible` alone where it leaves several. There are none with no graph release bound, or for
    a definition `/v2` cannot state."""
    try:
        fresh = version_2_ids(json.loads(definition))
    except (*UNNAMED, ReleaseNotBound):
        return V2Ids(imported=frozenset(), possible=frozenset())
    one = len({*fresh.values()}) == 1
    return V2Ids(imported=frozenset(fresh if one else ()), possible=frozenset(fresh))


def _v1_definitions(tx: Transaction, spec_ids: Collection[str]) -> dict[str, str]:
    """The newest stored definition of each version 1 id of `spec_ids`, as JSON text."""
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
def _computed(spec_id: str, definition: str) -> V2Ids:
    """`v2_ids` of a definition's JSON text. A build asks for its dataset's several times."""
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
    "stored_alike",
]
