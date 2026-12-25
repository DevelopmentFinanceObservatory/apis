"""Every id one dataset goes by, for a takedown and for the builds it refuses.

`datasets.id_map` and `datasets.spec_alias` bind the ids an operator or a build proved to be one
dataset (`dataset_blocks.ids_of`). A version 1 definition posted after the map was loaded has no
row there, so its version 2 ids are computed from the definition itself (`import_v1.v2_ids`),
each time they are needed. One the importer cannot place has the ids a fresh read of it has on
`/v2`, which need the bound graph release. Nothing here writes. The computation has no inverse:
a version 2 id does not lead to a version 1 dataset that no row binds to it.
"""

import json
from collections.abc import Collection
from functools import lru_cache
from typing import cast

from dfo_spec_kit import identity
from dfo_spec_kit.identity import IdentityError
from pydantic import ValidationError

from dfo_apis.datasets.identities.import_v1 import Held, V2Ids, v2_ids
from dfo_apis.search.families.dataset_forms import stored_forms
from dfo_apis.stores.database import dataset_blocks
from dfo_apis.stores.database.dataset_blocks import DatasetIds
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.binding.release import ReleaseNotBound


def dataset_ids(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, DatasetIds]:
    """The `DatasetIds` of each dataset of `dataset_ids`, computed for every version 1 definition
    stored under one of its ids. A definition that cannot be imported, and that a fresh read
    places in no one family, is in `uncovered`, and its dataset keeps the ids that rows bind to
    it."""
    bound = dataset_blocks.ids_of(tx, dataset_ids)
    return {each: _linked(tx, ids) for each, ids in bound.items()}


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
    (`stored_forms`). They are `imported` where the content places it in one family, and
    `possible` alone where it leaves several. There are none with no graph release bound, or for
    a definition `/v2` cannot state."""
    try:
        forms = stored_forms(json.loads(definition))
    except (IdentityError, ReleaseNotBound, ValidationError):
        return V2Ids(imported=frozenset(), possible=frozenset())
    fresh = {spec_id: form for spec_id, form in forms.items() if form.identity_version == 2}
    one = len({form.family for form in fresh.values()}) == 1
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


__all__ = ["dataset_ids"]
