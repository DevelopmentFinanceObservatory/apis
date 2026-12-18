"""Presentation leg: v1 Presentation requests over this tree's own migrated Datasets and
Presentation databases, with the Datasets surface mounted beside it as in production."""

from __future__ import annotations

import contextlib
from pathlib import Path

from v1_wire_gate_legs import stores
from v1_wire_gate_legs.datasets import database_inputs

SURFACES = frozenset({"DATASETS", "PRESENTATION"})
# A fixed time, so both trees' takedowns read alike.
TAKEN_DOWN_AT = "2026-01-01T00:00:00+00:00"


def inputs(data: Path, work: Path, *, recording: bool) -> contextlib.AbstractContextManager[None]:
    return database_inputs(data, work, "presentation", recording=recording, presentation=True)


def seed(work: Path, name: str, fields: dict[str, str]) -> None:
    """`revoke`: take the minted version `fields` names down, as an operator does with a
    `datasets.version_revocation` row, which a v1 request cannot write."""
    if name != "revoke":
        raise ValueError(f"no seed named {name!r}")
    connection = stores.connect(f"datasets_{work.name}")
    try:
        connection.run(
            "INSERT INTO datasets.version_revocation"
            " (subject_id, content_version, reason, revoked_at)"
            " VALUES (:subject, :version, 'v1 wire gate takedown', CAST(:at AS timestamptz))",
            subject=fields["subject_id"],
            version=fields["content_version"],
            at=TAKEN_DOWN_AT,
        )
    finally:
        connection.close()
