from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import cast

from dfo_apis.datasets.versions.storage.version_store import _json_key, enriched_rendering_key
from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    HeadLink,
    HeadVersion,
    ListedVersion,
    ReadRendering,
    RenderingName,
    VersionsPageKey,
    carries_party_kind,
    holds_party_role,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

_LINKED_RENDERINGS_SQL = (
    "SELECT va.content_version AS content_version, va.rendering AS rendering, "
    "va.rendering_key AS rendering_key "
    "FROM datasets.version_artifact va "
    "JOIN datasets.artifact_inventory ai "
    "ON ai.artifact_digest = va.artifact_digest "
    "JOIN datasets.artifact_location al "
    "ON al.artifact_digest = va.artifact_digest "
    "WHERE {where} "
    "ORDER BY COALESCE((va.rendering ->> 'statistics') = 'series', false), "
    "va.artifact_digest, va.rendering_key, al.tier"
)


# The names of the role columns a version's stored output profile lists, as a JSON array, and
# NULL for a version stored without one. Reading only these keeps the listing independent of the
# rest of the profile's shape.
_ROLE_COLUMNS_SQL = (
    "jsonb_path_query_array(output_profile, '$.columns[*] ? (@.kind == \"role\").name') "
    "AS role_columns"
)


def _placeholders(count: int) -> str:
    return ", ".join(["%s"] * count)


class _ServedIdFailed(Exception):
    """Includes an exception `read_stored_heads`' `served_id` raised out of its transaction, so
    it reaches the caller as raised and not as a store failure."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _served_ids(
    definitions: Mapping[str, StoredDefinition],
    spec_ids: Sequence[str],
    *,
    served_id: Callable[[StoredDefinition], str | None],
) -> dict[str, str]:
    """The served id `served_id` gives each of `spec_ids`, leaving out those it gives none."""
    served: dict[str, str] = {}
    for spec_id in spec_ids:
        try:
            resolved = served_id(definitions[spec_id])
        except Exception as exc:
            raise _ServedIdFailed(exc) from exc
        if resolved is not None:
            served[spec_id] = resolved
    return served


def _listed_versions(
    rows: Sequence[Mapping[str, object]],
    linked: Sequence[Mapping[str, object]],
    role_columns: Mapping[str, Sequence[str]],
) -> list[ListedVersion]:
    """The versions `rows` have, in their order, each with the renderings in `linked` for
    its content version, in theirs, and whether its frame has a party role, read from the
    its role columns in `role_columns` (`_listed_holds_party_role`)."""
    renderings: dict[str, list[Mapping[str, object]]] = {}
    party_free: set[str] = set()
    for link in linked:
        content_version = cast(str, link["content_version"])
        rendering = cast("Mapping[str, object]", link["rendering"])
        renderings.setdefault(content_version, []).append(rendering)
        if carries_party_kind(rendering) and link["rendering_key"] == enriched_rendering_key(
            rendering, NO_PARTY_ROLE
        ):
            party_free.add(content_version)
    return [
        ListedVersion(
            content_version=(content_version := cast(str, row["content_version"])),
            base_content_version=cast("str | None", row["base_content_version"]),
            recorded_at=cast(datetime, row["recorded_at"]),
            renderings=tuple(renderings.get(content_version, ())),
            holds_party_role=_listed_holds_party_role(
                role_columns.get(content_version), party_free_link=content_version in party_free
            ),
        )
        for row in rows
    ]


def _listed_holds_party_role(
    role_columns: Sequence[str] | None, *, party_free_link: bool
) -> bool | None:
    """`ListedVersion.holds_party_role` of a version whose stored output profile names
    `role_columns` (`_ROLE_COLUMNS_SQL`), `None` when it stored none, and which links a file
    that `carries_party_kind` under `NO_PARTY_ROLE` when `party_free_link`."""
    if role_columns is not None:
        return holds_party_role(role_columns)
    return False if party_free_link else None


def _unrevoked(record: str, in_subjects: str) -> str:
    """The predicate that the version record aliased `record` is revoked under none of the
    subjects `in_subjects` binds, neither its content version nor its base version."""
    return (
        "NOT EXISTS (SELECT 1 FROM datasets.version_revocation r "
        f"WHERE r.subject_id IN ({in_subjects}) "
        f"AND (r.content_version = {record}.content_version "
        f"OR r.content_version = {record}.base_content_version))"
    )


def _servable_page_query(
    subjects: Sequence[str], *, after: VersionsPageKey | None, limit: int
) -> tuple[str, tuple[object, ...]]:
    """The statement and parameters reading the page of `subjects`' unrevoked versions after
    `after`, newest first, with `content_version` ordering versions recorded at one instant.
    Each row identifies the subject whose record it reads.

    One subject reads its rows through `version_record_recency` (migration 0037): the primary
    key makes `content_version` unique within a subject, so no choice is needed, and the row
    comparison bounds the index scan at the cursor and ends it at `limit`. Several subjects
    choose one record per `content_version` first, the one recorded under the earliest of
    `subjects`, as `doors.snapshot.read_under_served_id` reads the first subject in served
    order that records the version. Revocation is then checked against the chosen record, and
    the version lists at its `recorded_at`."""
    in_subjects = _placeholders(len(subjects))
    keyset_params = () if after is None else (after.recorded_at, after.content_version)
    if len(subjects) == 1:
        keyset = "" if after is None else "AND (vr.recorded_at, vr.content_version) < (%s, %s) "
        return (
            "SELECT vr.subject_id, vr.content_version, vr.base_content_version, vr.recorded_at "
            "FROM datasets.version_record vr "
            f"WHERE vr.subject_id = %s AND {_unrevoked('vr', in_subjects)} "
            f"{keyset}"
            "ORDER BY vr.recorded_at DESC, vr.content_version DESC LIMIT %s",
            (*subjects, *subjects, *keyset_params, limit),
        )
    served_rank = " ".join(f"WHEN %s THEN {rank}" for rank in range(len(subjects)))
    keyset = "" if after is None else "AND (chosen.recorded_at, chosen.content_version) < (%s, %s) "
    return (
        "SELECT chosen.subject_id, chosen.content_version, chosen.base_content_version, "
        "chosen.recorded_at FROM ("
        "SELECT vr.subject_id, vr.content_version, vr.base_content_version, vr.recorded_at, "
        "ROW_NUMBER() OVER (PARTITION BY vr.content_version "
        f"ORDER BY CASE vr.subject_id {served_rank} END) AS served_rank "
        "FROM datasets.version_record vr "
        f"WHERE vr.subject_id IN ({in_subjects})) chosen "
        f"WHERE chosen.served_rank = 1 AND {_unrevoked('chosen', in_subjects)} "
        f"{keyset}"
        "ORDER BY chosen.recorded_at DESC, chosen.content_version DESC LIMIT %s",
        (*subjects, *subjects, *subjects, *keyset_params, limit),
    )


class LiveVersionLister:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def list_versions(self, subject_id: str) -> list[ListedVersion]:
        """The subject's versions, newest first, each with the renderings of the files linked
        under it, read in one transaction."""
        error: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        links: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT content_version, base_content_version, recorded_at, "
                    f"{_ROLE_COLUMNS_SQL} "
                    "FROM datasets.version_record WHERE subject_id = %s "
                    # `content_version` orders versions recorded at one instant.
                    "ORDER BY recorded_at DESC, content_version DESC",
                    (subject_id,),
                )
                links = tx.fetch_all(
                    _LINKED_RENDERINGS_SQL.format(where="va.subject_id = %s"), (subject_id,)
                )
        except Exception as exc:
            error = f"listing versions subject_id {subject_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if error is not None:
            raise DatasetsStoreUnavailable(error, sqlstate=sqlstate)
        return _listed_versions(rows, links, _stored_role_columns(rows))

    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]:
        """The subject's versions that link a file made from `head_content_version` or are
        recorded as derived from it, newest first, each with every file linked under it, the
        heads that link records and whether its profile's labels were read, read in one
        transaction. Links are read without their
        locations, since an expired file still says which heads made the version."""
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        links: list[Mapping[str, object]] = []
        heads: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT content_version, base_content_version, labels_incomplete "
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
                        "code_index_stamp, read_at FROM datasets.version_artifact_head "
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
                    read_at={
                        head: cast(datetime, row["read_at"])
                        for head, row in head_rows.items()
                        if row["read_at"] is not None
                    },
                )
            )
        return [
            HeadVersion(
                content_version=(content_version := cast(str, row["content_version"])),
                base_content_version=cast("str | None", row["base_content_version"]),
                links=tuple(linked.get(content_version, ())),
                labels_incomplete=row["labels_incomplete"] is not None,
            )
            for row in rows
        ]

    def list_read_renderings(self, subject_id: str, *, read_since: datetime) -> list[ReadRendering]:
        """Each rendering of the subject's links an analysis root read as made from any head at
        or after `read_since`, once with its latest read, latest first, read in one
        transaction. Equal renderings linked under several versions, made from several heads,
        are one rendering."""
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT va.rendering, vah.read_at "
                    "FROM datasets.version_artifact_head vah "
                    "JOIN datasets.version_artifact va ON va.subject_id = vah.subject_id "
                    "AND va.content_version = vah.content_version "
                    "AND va.rendering_key = vah.rendering_key "
                    "WHERE vah.subject_id = %s AND vah.read_at >= %s "
                    # `rendering_key` orders reads recorded at one instant.
                    "ORDER BY vah.read_at DESC, vah.rendering_key",
                    (subject_id, read_since),
                )
        except Exception as exc:
            failure = (
                f"listing renderings read of subject_id {subject_id!r} failed: "
                f"{safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        read: dict[str, ReadRendering] = {}
        for row in rows:
            rendering = cast("Mapping[str, object]", row["rendering"])
            read.setdefault(
                _json_key(rendering),
                ReadRendering(rendering=rendering, read_at=cast(datetime, row["read_at"])),
            )
        return list(read.values())

    def renderings_read_since(self, subject_id: str, *, read_since: datetime) -> bool:
        """Whether a head row of the subject records a read at or after `read_since`, read with
        one `EXISTS`."""
        failure: str | None = None
        sqlstate: str | None = None
        row: Mapping[str, object] | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT EXISTS (SELECT 1 FROM datasets.version_artifact_head "
                    "WHERE subject_id = %s AND read_at >= %s) AS found",
                    (subject_id, read_since),
                )
        except Exception as exc:
            failure = (
                f"checking renderings read of subject_id {subject_id!r} failed: "
                f"{safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return row is not None and bool(row["found"])

    def mark_rendering_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        head_content_version: str,
        rendering_keys: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Set `read_at` on the head rows of the links under `content_version` keyed by any of
        `rendering_keys` for `head_content_version`, unless a row records a read at or after
        `unless_read_since`, in one statement."""
        if not rendering_keys:
            return
        failure: str | None = None
        sqlstate: str | None = None
        keys = ", ".join("%s" for _ in rendering_keys)
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.version_artifact_head SET read_at = %s "
                    "WHERE subject_id = %s AND content_version = %s "
                    f"AND head_content_version = %s AND rendering_key IN ({keys}) "
                    "AND (read_at IS NULL OR read_at < %s)",
                    (
                        read_at,
                        subject_id,
                        content_version,
                        head_content_version,
                        *rendering_keys,
                        unless_read_since,
                    ),
                )
        except Exception as exc:
            failure = (
                f"marking a read of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def mark_files_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        artifact_digests: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Upsert `read_at` into the `datasets.file_read` row of each of `artifact_digests`
        under `{subject_id, content_version}`, keeping a row that records a read at or after
        `unless_read_since`, in one statement. The rows are written in digest order, so two
        listings of one version lock them in the same order and neither deadlocks the other."""
        digests = sorted(set(artifact_digests))
        if not digests:
            return
        failure: str | None = None
        sqlstate: str | None = None
        values = ", ".join("(%s, %s, %s, %s)" for _ in digests)
        params: list[object] = []
        for digest in digests:
            params.extend((subject_id, content_version, digest, read_at))
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.file_read AS r "
                    "(subject_id, content_version, artifact_digest, read_at) "
                    f"VALUES {values} "
                    "ON CONFLICT (subject_id, content_version, artifact_digest) "
                    "DO UPDATE SET read_at = EXCLUDED.read_at WHERE r.read_at < %s",
                    (*params, unless_read_since),
                )
        except Exception as exc:
            failure = (
                f"marking a read of the files of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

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

    def record_frame_stat_vars(
        self,
        subject_id: str,
        content_version: str,
        *,
        stat_vars: Sequence[str],
        recorded_at: datetime,
    ) -> None:
        """Insert the version's `datasets.version_stat_vars` row, leaving one already there."""
        self._root_read_statement(
            "recording the StatVars",
            subject_id,
            content_version,
            lambda tx: tx.execute(
                "INSERT INTO datasets.version_stat_vars "
                "(subject_id, content_version, stat_vars, recorded_at) "
                "VALUES (%s, %s, %s::jsonb, %s) "
                "ON CONFLICT (subject_id, content_version) DO NOTHING",
                (subject_id, content_version, json.dumps(list(stat_vars)), recorded_at),
            ),
        )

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

    def record_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
        refused: Mapping[str, str],
        recorded_at: datetime,
    ) -> None:
        """Insert the version's `datasets.version_sum_refusal` row for `options_sha256` under
        `rendered_under`, `fold_version` and `method_status`, leaving one already there."""
        self._root_read_statement(
            "recording a refused sum",
            subject_id,
            content_version,
            lambda tx: tx.execute(
                "INSERT INTO datasets.version_sum_refusal "
                "(subject_id, content_version, options_sha256, rendered_under, fold_version, "
                "method_status, axis, precondition, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (subject_id, content_version, options_sha256, rendered_under, "
                "fold_version, method_status) DO NOTHING",
                (
                    subject_id,
                    content_version,
                    options_sha256,
                    rendered_under,
                    fold_version,
                    method_status,
                    refused["axis"],
                    refused["precondition"],
                    recorded_at,
                ),
            ),
        )

    def read_rendering_name(self, spec_id: str, frame_version: str) -> RenderingName | None:
        """See `VersionLister.read_rendering_name`."""
        failure: str | None = None
        sqlstate: str | None = None
        row: Mapping[str, object] | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT spec_id, frame_version, content_version, rendering, "
                    "artifact_digest, enrichment_stamp, created_at "
                    "FROM datasets.rendering_name WHERE spec_id = %s AND frame_version = %s",
                    (spec_id, frame_version),
                )
        except Exception as exc:
            failure = (
                f"reading the rendering name of spec_id {spec_id!r} frame_version "
                f"{frame_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            return None
        return RenderingName(
            spec_id=str(row["spec_id"]),
            frame_version=str(row["frame_version"]),
            content_version=str(row["content_version"]),
            rendering=cast("Mapping[str, object]", row["rendering"]),
            artifact_digest=cast("str | None", row["artifact_digest"]),
            enrichment_stamp=cast("str | None", row["enrichment_stamp"]),
            created_at=cast(datetime, row["created_at"]),
        )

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

    def list_servable_versions(
        self, subject_ids: Sequence[str], *, after: VersionsPageKey | None, limit: int
    ) -> list[ListedVersion]:
        """The page of `subject_ids`' versions after `after`, as `VersionLister` states, read in
        one transaction. It reads the page's rows, then the renderings linked under, and the
        output profiles stored by, the record each row reads.

        A version recorded under several of the ids lists once, from the record under the
        earliest of them, as the snapshot door reads it (`_servable_page_query`), at that
        record's `recorded_at`. The revocation filter reads `datasets.version_revocation` in
        the statement that reads the rows, so a revocation that statement sees removes the
        version from the page."""
        subjects = list(dict.fromkeys(subject_ids))
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        linked: list[Mapping[str, object]] = []
        profiles: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(*_servable_page_query(subjects, after=after, limit=limit))
                chosen = [(row["subject_id"], row["content_version"]) for row in rows]
                if chosen:
                    in_chosen = ", ".join(["(%s, %s)"] * len(chosen))
                    chosen_params = tuple(value for pair in chosen for value in pair)
                    linked = tx.fetch_all(
                        _LINKED_RENDERINGS_SQL.format(
                            where=f"(va.subject_id, va.content_version) IN ({in_chosen})"
                        ),
                        chosen_params,
                    )
                    profiles = tx.fetch_all(
                        f"SELECT content_version, {_ROLE_COLUMNS_SQL} "
                        "FROM datasets.version_record "
                        f"WHERE (subject_id, content_version) IN ({in_chosen}) "
                        "AND output_profile IS NOT NULL",
                        chosen_params,
                    )
        except Exception as exc:
            failure = f"listing versions subject_ids {subjects!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return _listed_versions(rows, linked, _stored_role_columns(profiles))


def _stored_role_columns(rows: Sequence[Mapping[str, object]]) -> dict[str, Sequence[str]]:
    """The role columns of the output profile each of `rows` stored, by content version. `rows`
    have one record per content version."""
    return {
        cast(str, row["content_version"]): cast("Sequence[str]", row["role_columns"])
        for row in rows
        if row["role_columns"] is not None
    }
