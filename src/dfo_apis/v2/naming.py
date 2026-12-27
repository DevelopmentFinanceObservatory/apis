"""The definitions one answer names, and the rows route 4 writes before it sends an id.

`Named` is the request's map from dataset id to the definition row
(`stores.database.definition_rows`) that keeps it. The projection puts every id it mints (`projection._named`),
and the described part puts the stored definition it reads (`described.described_part`), so
the map has every id the answer can name with the document the id hashes. Route 4 sends
every event through one emit function (`route.emitted`), which walks the event's data for every
dataset id (`named_ids`), takes every one's row from the map (`Named.unwritten`) and writes the
rows before the event leaves. An id missing from the map raises `UnnamedDataset`, so no
event names an id without its row.

`quarantined_named` reads the quarantine for the ids an answer names, and route 4 replaces a
part that names one with a refusal (`base.withhold_quarantined`) before any event leaves.
`write_named` writes the rows in one statement, and both run their connection borrow and their
statements under the time the answer's hard deadline leaves (`definition_rows.bound_statement`,
`LiveDatasetStore.transaction`), so neither keeps the answer's permit past it. A store fault
answers `503 upstream_unavailable`, and a read or write that the deadline ends raises
`DeadlinePassed`, which the route answers as it does its own timer. A route that later needs a registry row promotes the
definition row (`builds.stored_dataset`), which recomputes the identity and applies the
quarantine.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1

from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    bound_statement,
    write_definition_rows,
)
from dfo_apis.stores.database.errors import DeadlinePassed
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.reader import StoredDefinition, refused_ids
from dfo_apis.v2.edits import named_public
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

DATASET_ID = re.compile(r"spec_[0-9a-f]{32}(?![0-9a-f])")
"""A dataset id in a reference member: an edit's base or an href."""


class UnnamedDataset(RuntimeError):
    """An event names a dataset id the request's `Named` map lacks, so no definition
    row can be written for it."""

    def __init__(self, dataset_ids: set[str]) -> None:
        super().__init__(f"the answer names {sorted(dataset_ids)} with no definition")
        self.dataset_ids = dataset_ids


def named_ids(node: object) -> set[str]:
    """Every dataset id a reference member of `node`, a wire value, names: a `dataset` member's
    `id`, an edit's `base` and the target of an `href`. Text the question or the engine
    states (a question, a sentence, a token's words, an `ask` body) names none."""
    found: set[str] = set()
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key == "dataset" and isinstance(value, Mapping) and isinstance(value.get("id"), str):
                found.add(value["id"])
            elif key == "base" and isinstance(value, str) and DATASET_ID.fullmatch(value):
                found.add(value)
            elif key == "href" and isinstance(value, str):
                found.update(DATASET_ID.findall(value))
            found |= named_ids(value)
    elif isinstance(node, list | tuple):
        for item in node:
            found |= named_ids(item)
    return found


def stored_row(stored: StoredDefinition) -> DefinitionRow:
    """The definition row of a stored definition: its registry bytes as a document, which
    hash to its id."""
    version: str | int = SPEC1 if stored.identity_version == SPEC1 else 2
    return DefinitionRow(identity_version=version, definition=json.loads(stored.identity_bytes))


class Named:
    """One request's definitions by dataset id, and the ids whose rows it has stored."""

    def __init__(self) -> None:
        self._rows: dict[str, DefinitionRow] = {}
        self._written: set[str] = set()

    def put(self, dataset_id: str, document: Mapping[str, Any]) -> None:
        """Keep the identity document `dataset_id` was minted from. The first definition kept
        for an id stays, since an id hashes exactly one definition.

        A `spec1` document is kept as given. A version 2 document is kept as its public
        definition read by its RFC 8785 bytes (`edits.named_public`), the bytes its id hashes,
        so every version 2 row this map holds is one `identity.row_identity` reads.

        Raises:
            NamedIdentityMismatch: a version 2 document hashes to another id. The map keeps no
                row for the id.
            IdentityError: a version 2 document is no identity version 2 definition.
        """
        if dataset_id in self._rows:
            return
        # A document without the member was hashed as `spec1` (`recompute_identity`).
        version = document.get("identity_version", SPEC1)
        if version == 2:
            document = named_public(document, dataset_id)
        self._rows[dataset_id] = DefinitionRow(identity_version=version, definition=document)

    def put_stored(self, stored: StoredDefinition) -> None:
        """Keep the stored definition a route read for its id."""
        self._rows.setdefault(stored.spec_id, stored_row(stored))

    def rows_of(self, node: object) -> dict[str, DefinitionRow]:
        """The row of every dataset id `node` names, sorted by id.

        Raises:
            UnnamedDataset: `node` names an id missing from this map.
        """
        ids = named_ids(node)
        if missing := ids - self._rows.keys():
            raise UnnamedDataset(missing)
        return {dataset_id: self._rows[dataset_id] for dataset_id in sorted(ids)}

    def unwritten(self, node: object) -> dict[str, DefinitionRow]:
        """`rows_of(node)` less the rows `wrote` recorded."""
        rows = self.rows_of(node)
        return {key: row for key, row in rows.items() if key not in self._written}

    def wrote(self, rows: Mapping[str, DefinitionRow]) -> None:
        """Record that `rows` are stored."""
        self._written.update(rows)


def quarantined_named(store: DatasetStore, node: object) -> set[str]:
    """The dataset ids `node` names (`named_ids`) that route 6 refuses as quarantined, read
    in one transaction on `store` (`stores.specs.reader.refused_ids`, the rule
    `known.known_definition` applies), its connection borrow and its statement under the
    time the bound request deadline leaves (`request_deadline.bounded_deadline`).

    Synchronous. Async callers run it in a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the quarantine cannot be read.
        DeadlinePassed: the bound request deadline passed before the read ended.
    """
    ids = sorted(named_ids(node))
    if not ids:
        return set()
    deadline = bounded_deadline(None)
    try:
        with store.transaction(deadline=deadline) as tx:
            bound_statement(tx, deadline)
            return refused_ids(tx, ids)
    except DeadlinePassed:
        raise
    except Exception as exc:
        raise ProblemError(
            "upstream_unavailable", detail="The dataset definitions could not be checked."
        ) from exc


def write_named(
    store: DatasetStore, rows: Mapping[str, DefinitionRow], *, deadline: float | None = None
) -> None:
    """Write the definition rows `rows`, by dataset id, in one transaction on `store`, its
    connection borrow and its statement under the time `deadline`, a `time.monotonic`
    instant, leaves when one is given.

    Synchronous. Async callers run it in a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written.
        DeadlinePassed: `deadline` passed before the write ended, and nothing is written.
    """
    if not rows:
        return
    try:
        with store.transaction(deadline=bounded_deadline(deadline)) as tx:
            write_definition_rows(tx, rows, deadline=deadline)
    except DeadlinePassed:
        raise
    except Exception as exc:
        # Any failure of the one statement is a store fault.
        raise ProblemError(
            "upstream_unavailable", detail="The dataset definitions could not be stored."
        ) from exc
