"""The definition rows an answer writes before it names a dataset id.

`write_named` writes the definition row (`stores.database.definition_rows`) of every dataset id
one answer part names, candidates and alternatives included, in one statement. A store fault
answers `503 upstream_unavailable`. A route that looks the dataset up later promotes its row
into the registry (`builds.stored_dataset`), which recomputes the identity and applies the
quarantine.
"""

from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.stores.database.definition_rows import DefinitionRow, write_definition_rows
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.problems import ProblemError


def write_named(store: DatasetStore, rows: Mapping[str, DefinitionRow]) -> None:
    """Write the definition rows `rows`, by dataset id, in one transaction on `store`.

    Synchronous. Async callers run it in a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written.
    """
    if not rows:
        return
    try:
        with store.transaction() as tx:
            write_definition_rows(tx, rows)
    except Exception as exc:
        # Any failure of the one statement is a store fault.
        raise ProblemError(
            "upstream_unavailable", detail="The dataset definitions could not be stored."
        ) from exc
