"""The reader of `datasets.description_record`, where version 1 kept each version's
`DescriptionRecord`.

A record has the facts and evidence a description is composed from, keyed by the version's
`(subject_id, content_version)`, where `subject_id` is the record's `id`. The row includes
`schema_version` and `basis` beside the record's JSON.

A row whose JSON fails to validate counts as no record: it is logged as
`DESCRIPTION_RECORD_INVALID_MARKER`, and every reader takes its absent-record path. A row whose
`schema_version` is above this image's (`dfo_data_tools.description.records.facts.SCHEMA_VERSION`)
was written by a later image and reads as no record too, without the marker. A row of an earlier
schema version reads as this image's version (`upgraded_record`). Nothing here writes a row.

Store errors become `DatasetsStoreUnavailable` after the transaction exits.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import cast

from pydantic import ValidationError

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    DescriptionRecord,
)
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)


# Logs a stored record that fails validation, with the version's id and content version. Reads
# treat it as absent.
DESCRIPTION_RECORD_INVALID_MARKER = "description_record_invalid"


def read_description(tx: Transaction, *, id: str, content_version: str) -> DescriptionRecord | None:
    """Return the version's record, or `None` when it has none, its row is of a later
    schema version, or its row fails validation, which is logged."""
    row = tx.fetch_one(
        "SELECT schema_version, record FROM datasets.description_record "
        "WHERE subject_id = %s AND content_version = %s",
        (id, content_version),
    )
    if row is None:
        return None
    return validated_record(
        row["record"],
        schema_version=cast(int, row["schema_version"]),
        id=id,
        content_version=content_version,
    )


def validated_record(
    stored: object, *, schema_version: int, id: str, content_version: str
) -> DescriptionRecord | None:
    """`stored`, a row's record JSON stored under `schema_version`, as a record. `None` when
    a later image's schema wrote it, and `None` after logging `DESCRIPTION_RECORD_INVALID_MARKER`
    when it fails validation."""
    if schema_version > SCHEMA_VERSION:
        logger.info(
            "description record of a later schema read as none schema_version=%s id=%s "
            "content_version=%s",
            schema_version,
            id,
            content_version,
        )
        return None
    try:
        return DescriptionRecord.model_validate(
            upgraded_record(stored, schema_version=schema_version)
        )
    except ValidationError:
        logger.exception(
            "%s id=%s content_version=%s",
            DESCRIPTION_RECORD_INVALID_MARKER,
            id,
            content_version,
        )
        return None


def upgraded_record(stored: object, *, schema_version: int) -> object:
    """`stored`, a row's record JSON of `schema_version`, as this image's `SCHEMA_VERSION`
    reads it.

    Each version's record is the previous version's with members added, each unset in a record
    written before it, so a row of an earlier version upgrades by taking this version's number
    alone: a version 1 record is a version 2 record whose dimensions have no `within_set`. A
    version whose upgrade would change or drop a member breaks this rule and needs a step of
    its here. The upgrade happens in memory: a read never rewrites the row. A row of this
    version or a later one, or JSON that is no object, is returned as stored."""
    if schema_version >= SCHEMA_VERSION or not isinstance(stored, dict):
        return stored
    return {**cast(dict[str, object], stored), "schema_version": SCHEMA_VERSION}


def read_descriptions(
    tx: Transaction, *, versions: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], DescriptionRecord]:
    """Read `versions` in one query and return records keyed by `(id, content_version)`.
    Omit missing records, newer schema versions, and records that fail validation. Log
    validation failures."""
    if not versions:
        return {}
    matches = " OR ".join(["(subject_id = %s AND content_version = %s)"] * len(versions))
    rows = tx.fetch_all(
        "SELECT subject_id, content_version, schema_version, record "
        f"FROM datasets.description_record WHERE {matches}",
        [part for version in versions for part in version],
    )
    records: dict[tuple[str, str], DescriptionRecord] = {}
    for row in rows:
        key = (cast(str, row["subject_id"]), cast(str, row["content_version"]))
        record = validated_record(
            row["record"],
            schema_version=cast(int, row["schema_version"]),
            id=key[0],
            content_version=key[1],
        )
        if record is not None:
            records[key] = record
    return records


class LiveDescriptionStore:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        """Return the version's record, or `None` when it has none."""
        return self._run(
            lambda tx: read_description(tx, id=id, content_version=content_version),
            doing=f"reading description id {id!r} content_version {content_version!r}",
        )

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
        """The records `versions` have, by `(id, content_version)`, in one read; a version
        that has none is left out."""
        return self._run(
            lambda tx: read_descriptions(tx, versions=versions),
            doing=f"reading {len(versions)} descriptions",
        )

    def _run[T](self, work: Callable[[Transaction], T], *, doing: str) -> T:
        failure = ""
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                return work(tx)
        except ValueError:
            raise
        except Exception as exc:
            # Save only safe diagnostics, then raise after leaving this exception handler.
            failure = f"{doing} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
