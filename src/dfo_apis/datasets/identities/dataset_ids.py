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
from collections.abc import Collection, Mapping
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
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
from dfo_apis.stores.database.dataset_blocks import DatasetIds
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.binding.release import ReleaseNotBound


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
    try:
        names = _names(tx, {each: ids.own for each, ids in linked.items()})
    except ReleaseNotBound:
        return linked
    return {each: replace(ids, names=names[each]) for each, ids in linked.items()}


def blocked_alike(
    tx: Transaction, own: Collection[str], *, read_at: datetime | None = None
) -> set[str]:
    """The blocked datasets that read what the dataset with the ids `own` reads, from the same source,
    under whatever id: those whose block refuses a build that began reading at `read_at`, or that
    has yet to begin. A dataset that can be of several families shares only the content it reads
    with one (`dataset_content.read_names`), so it builds while another source of its measure is
    blocked. Without a block it is one read. With no graph release bound there is none."""
    if not (blocked := dataset_blocks.blocked_since(tx, read_at)):
        return set()
    try:
        reads = read_names(_names(tx, {"": own})[""])
        names = _names(tx, {each: {each} for each in blocked})
    except ReleaseNotBound:
        return set()
    return {each for each, its in names.items() if not reads.isdisjoint(its)}


def _names(tx: Transaction, ids: Mapping[str, Collection[str]]) -> dict[str, frozenset[str]]:
    """The names of the content of each dataset of `ids`, which has its ids."""
    return {each.id: known_names(each) for each in v2_versions.known_datasets(tx, ids)}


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


__all__ = ["blocked_alike", "dataset_ids", "linked_ids"]
