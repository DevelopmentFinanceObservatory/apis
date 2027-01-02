"""Reads one stored revision of a component for the readback, render, and export operations."""

from __future__ import annotations

import dataclasses

from dfo_data_tools.assembler.core.errors import RevisionNotFound
from dfo_data_tools.assembler.core.ports import EditConflict, RevisionRecord, RevisionStore


def without_title(record: RevisionRecord) -> RevisionRecord:
    """`record` with no stored title, so a rendering titles itself from the data it draws."""
    intent = {name: value for name, value in record.stored_intent.items() if name != "title"}
    return dataclasses.replace(record, stored_intent=intent)


def read_stored_revision(
    *, component_id: str, revision: int, revision_store: RevisionStore
) -> RevisionRecord:
    """Return revision `revision` of `component_id`.

    Raises:
        DraftNotFound: no such component.
        RevisionNotFound: the head exists but not that revision.
        EditConflict: the component has no head.
    """
    record = revision_store.read_revision(component_id=component_id, revision=revision)
    if record is not None:
        return record
    head = revision_store.read_current(component_id=component_id)
    if head is None:
        raise EditConflict
    raise RevisionNotFound(
        component_id=component_id,
        revision=revision,
        detail=(
            f"component {component_id} has no revision {revision}; "
            f"the current head is revision {head.revision}"
        ),
    )
