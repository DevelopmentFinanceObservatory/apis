"""The Postgres reader of stored version 1 dataset versions.

`list_head_versions` reads the versions one raw head made or is the recorded base of, each with
every link and the heads it records, servable or not. `read_frame_stat_vars` and
`read_sum_refused` read what a version 1 analysis found of a version when it first read it
(`datasets.version_stat_vars`, `datasets.version_sum_refusal`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.records.versions import (
    HeadLink,
    HeadVersion,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics


class LiveVersionLister:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]:
        """The subject's versions that link a file made from `head_content_version` or are
        recorded as derived from it, newest first, each with every file linked under it, the
        heads that link records, read in one transaction. Links are read without their locations,
        since an expired file still says which heads made the version."""
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        links: list[Mapping[str, object]] = []
        heads: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT content_version, base_content_version "
                    "FROM datasets.version_record WHERE subject_id = %s "
                    "AND (base_content_version = %s OR content_version IN ("
                    "SELECT content_version FROM datasets.version_artifact_head "
                    "WHERE subject_id = %s AND head_content_version = %s)) "
                    # `content_version` orders versions recorded at one instant.
                    "ORDER BY recorded_at DESC, content_version DESC",
                    (subject_id, head_content_version, subject_id, head_content_version),
                )
                if rows:
                    # Placeholders the in-memory test store binds as well as Postgres does.
                    listed = (subject_id, *(row["content_version"] for row in rows))
                    in_listed = ", ".join("%s" for _ in rows)
                    links = tx.fetch_all(
                        "SELECT content_version, rendering_key, rendering "
                        "FROM datasets.version_artifact "
                        f"WHERE subject_id = %s AND content_version IN ({in_listed}) "
                        "ORDER BY rendering_key",
                        listed,
                    )
                    heads = tx.fetch_all(
                        "SELECT content_version, rendering_key, head_content_version, "
                        "code_index_stamp FROM datasets.version_artifact_head "
                        f"WHERE subject_id = %s AND content_version IN ({in_listed})",
                        listed,
                    )
        except Exception as exc:
            failure = (
                f"listing versions subject_id {subject_id!r} made from "
                f"{head_content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        made_from: dict[tuple[str, str], dict[str, Mapping[str, object]]] = {}
        for head in heads:
            key = (cast(str, head["content_version"]), cast(str, head["rendering_key"]))
            made_from.setdefault(key, {})[cast(str, head["head_content_version"])] = head
        linked: dict[str, list[HeadLink]] = {}
        for link in links:
            content_version = cast(str, link["content_version"])
            head_rows = made_from.get((content_version, cast(str, link["rendering_key"])), {})
            linked.setdefault(content_version, []).append(
                HeadLink(
                    rendering=cast("Mapping[str, object]", link["rendering"]),
                    heads=frozenset(head_rows),
                    rendered_under={
                        head: cast(str, row["code_index_stamp"])
                        for head, row in head_rows.items()
                        if row["code_index_stamp"] is not None
                    },
                )
            )
        return [
            HeadVersion(
                content_version=(content_version := cast(str, row["content_version"])),
                base_content_version=cast("str | None", row["base_content_version"]),
                links=tuple(linked.get(content_version, ())),
            )
            for row in rows
        ]

    def read_frame_stat_vars(self, subject_id: str, content_version: str) -> list[str] | None:
        """The version's `datasets.version_stat_vars` row's statistical variables, else `None`."""
        row = self._root_read_statement(
            "reading the StatVars",
            subject_id,
            content_version,
            lambda tx: tx.fetch_one(
                "SELECT stat_vars FROM datasets.version_stat_vars "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, content_version),
            ),
        )
        return None if row is None else [str(ref) for ref in cast("list[object]", row["stat_vars"])]

    def read_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
    ) -> dict[str, str] | None:
        """The version's `datasets.version_sum_refusal` row for `options_sha256` under
        `rendered_under`, `fold_version` and `method_status`, as `{axis, precondition}`, else
        `None`."""
        row = self._root_read_statement(
            "reading a refused sum",
            subject_id,
            content_version,
            lambda tx: tx.fetch_one(
                "SELECT axis, precondition FROM datasets.version_sum_refusal "
                "WHERE subject_id = %s AND content_version = %s AND options_sha256 = %s "
                "AND rendered_under = %s AND fold_version = %s AND method_status = %s",
                (
                    subject_id,
                    content_version,
                    options_sha256,
                    rendered_under,
                    fold_version,
                    method_status,
                ),
            ),
        )
        if row is None:
            return None
        return {"axis": str(row["axis"]), "precondition": str(row["precondition"])}

    def _root_read_statement[T](
        self,
        action: str,
        subject_id: str,
        content_version: str,
        statement: Callable[[Transaction], T],
    ) -> T:
        """Run `statement` in one transaction, a store error raised as
        `DatasetsStoreUnavailable` naming `action` once the transaction exits.

        Raises:
            DatasetsStoreUnavailable: The statement failed.
        """
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                return statement(tx)
        except Exception as exc:
            failure = (
                f"{action} of subject_id {subject_id!r} content_version {content_version!r} "
                f"failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
