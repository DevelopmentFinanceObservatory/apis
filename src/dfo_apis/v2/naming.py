"""The definitions one answer names, and the rows route 4 writes before it sends an id.

Route 4 writes the definition row of every dataset id in an event before the event leaves, so no
client gets an id without its row. A quarantined dataset is refused first. Both the read and the
write are bounded by the answer's hard deadline, so neither keeps the answer's permit past it.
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


class UnnamedDataset(RuntimeError):
    """An event names a dataset id with no definition in the request's `Named`."""

    def __init__(self, dataset_ids: set[str]) -> None:
        super().__init__(f"the answer names {sorted(dataset_ids)} with no definition")
        self.dataset_ids = dataset_ids


def named_ids(node: object) -> set[str]:
    """The dataset ids in reference members of `node`. Ids in question or engine text do not count."""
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
    version: str | int = SPEC1 if stored.identity_version == SPEC1 else 2
    return DefinitionRow(identity_version=version, definition=json.loads(stored.identity_bytes))


class Named:
    """One request's definitions by dataset id, and the ids whose rows it has stored."""

    def __init__(self) -> None:
        self._rows: dict[str, DefinitionRow] = {}
        self._written: set[str] = set()

    def put(self, dataset_id: str, document: Mapping[str, Any]) -> None:
        """Keep the identity document `dataset_id` was minted from; the first one kept stays.

        A version 2 document is kept as the RFC 8785 bytes its id hashes, which
        `identity.row_identity` needs.

        Raises:
            NamedIdentityMismatch: a version 2 document hashes to another id, and no row is kept.
            IdentityError: the document is no identity version 2 definition.
        """
        if dataset_id in self._rows:
            return
        version = document.get("identity_version", SPEC1)
        if version == 2:
            document = named_public(document, dataset_id)
        self._rows[dataset_id] = DefinitionRow(identity_version=version, definition=document)

    def put_stored(self, stored: StoredDefinition) -> None:
        self._rows.setdefault(stored.spec_id, stored_row(stored))

    def rows_of(self, node: object) -> dict[str, DefinitionRow]:
        """Raises `UnnamedDataset` for an id missing from this map."""
        ids = named_ids(node)
        if missing := ids - self._rows.keys():
            raise UnnamedDataset(missing)
        return {dataset_id: self._rows[dataset_id] for dataset_id in sorted(ids)}

    def unwritten(self, node: object) -> dict[str, DefinitionRow]:
        rows = self.rows_of(node)
        return {key: row for key, row in rows.items() if key not in self._written}

    def wrote(self, rows: Mapping[str, DefinitionRow]) -> None:
        self._written.update(rows)


def quarantined_named(store: DatasetStore, node: object) -> set[str]:
    """The dataset ids `node` names that route 6 refuses as quarantined.

    Synchronous, so async callers use a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the quarantine cannot be read.
        DeadlinePassed: the request deadline passed first.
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
    """Write the definition rows in one transaction, bounded by the `time.monotonic` `deadline`.

    Synchronous, so async callers use a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written.
        DeadlinePassed: `deadline` passed first, and nothing is written.
    """
    if not rows:
        return
    try:
        with store.transaction(deadline=bounded_deadline(deadline)) as tx:
            write_definition_rows(tx, rows, deadline=deadline)
    except DeadlinePassed:
        raise
    except Exception as exc:
        raise ProblemError(
            "upstream_unavailable", detail="The dataset definitions could not be stored."
        ) from exc
