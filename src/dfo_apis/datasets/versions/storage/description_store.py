"""The reader of `datasets.description_record`, where version 1 kept each version's
`DescriptionRecord`.

A row that fails validation is logged and reads as no record. A row of a later `SCHEMA_VERSION` also
reads as none. Nothing here writes a row.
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


# Reads treat a logged record as absent.
DESCRIPTION_RECORD_INVALID_MARKER = "description_record_invalid"


def read_description(tx: Transaction, *, id: str, content_version: str) -> DescriptionRecord | None:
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
    """`stored` upgraded in memory to this image's `SCHEMA_VERSION`.

    Each version only adds members, so taking the new number is enough. A version that changes or
    drops a member needs a step here.
    """
    if schema_version >= SCHEMA_VERSION or not isinstance(stored, dict):
        return stored
    return {**cast(dict[str, object], stored), "schema_version": SCHEMA_VERSION}


def read_descriptions(
    tx: Transaction, *, versions: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], DescriptionRecord]:
    """Versions without a readable record are left out."""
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
        return self._run(
            lambda tx: read_description(tx, id=id, content_version=content_version),
            doing=f"reading description id {id!r} content_version {content_version!r}",
        )

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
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
            # Keep only safe diagnostics, and raise after leaving this exception handler.
            failure = f"{doing} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
