"""The recipe store keeps a derived frame's recipe and its replay index.

A recipe is the op-spec tree analysis-mcp ran to produce an `ops_`/`ocv_` frame. It lives in
`datasets.frame_recipe`, keyed by the frame's pair, outside the version lineage the publish door
compares on a republish. A frame published without a recipe gains one from a later write.

`write_recipe` stores a pair's recipe once. A repeat write succeeds when its `normal_form_hash`
and `replay_key` match the stored ones, and changes nothing: the stored body stands, because
two writers of one frame can differ in display text the hashes leave out. A different
`normal_form_hash` or `replay_key` raises `RecipeDiverges`. A pair with no version row raises
`RecipeFrameNotStored`, so a recipe and a replay key only ever name a frame this store holds.

`replay_key` hashes the recipe's normal form, its root dataset versions, and the execution
identity. Two instances replaying one card mint the same frame pair, so one key names one
frame. A write naming a key another pair holds raises `ReplayKeyHeld`. `supersede_replay`
releases a pair's key, so a frame of the same computation stored under another pair can take
it; the released recipe is still read by its pair.

An analysis answer (`AnswerRecord`) is the 200 body of `POST /api/datasets/analysis`, kept in
`datasets.analysis_answer` under the run's request key (`datasets_api.analysis.request_key`)
beside the frame pair it names. `write_answer` replaces the key's row, so a recomputed answer
stands in for one whose frame file is no longer served. `read_answer` with `summary` false
reads the body without its `summary`, removed by the query, for a request that does not ask
for it.

Store errors become `DatasetsStoreUnavailable` after the transaction exits.

The store keeps `tree` as sent, whatever its shape. A reader that walks the tree's rolling
entries reads the recipe through `read_checked_recipe` (or, holding the body already,
`check_stored_recipe`), which parses every entry first
(`dfo_analysis_engine.recipe.check_rolling_entries`) and raises `StoredRecipeInvalid`
naming the first that does not parse. The analysis runner's root sources and the derived
manifest read through it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, cast

from dataset_store import DatasetStore, Transaction
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.version_store import Clock, utc_now
from dfo_analysis_engine.op_spec import ParameterInvalid
from dfo_analysis_engine.recipe import check_rolling_entries
from dfo_platform import ProblemSpec
from dfo_platform.problem import Refusal
from dfo_platform.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecipeRecord:
    """One frame's stored recipe. `body` is the whole recipe as it was written."""

    spec_id: str
    content_version: str
    normal_form_hash: str
    replay_key: str
    body: Mapping[str, object]


@dataclass(frozen=True)
class ReplayedFrame:
    """The frame stored under one replay key."""

    spec_id: str
    content_version: str


@dataclass(frozen=True)
class AnswerRecord:
    """An analysis run's 200 body under its request key, and the frame pair it names."""

    request_key: str
    spec_id: str
    content_version: str
    body: Mapping[str, object]


class RecipeRefusal(Refusal):
    """A recipe write this store refuses whatever the retry."""


class RecipeFrameNotStored(RecipeRefusal):
    """The pair has no version row, so it cannot hold a recipe. Maps to `snapshot_not_found`
    (404).
    """

    code = "snapshot_not_found"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} is not a published "
            "frame; publish the frame before writing its recipe"
        )


class RecipeDiverges(RecipeRefusal):
    """The pair holds a recipe whose `field` differs from this write's. Maps to non-retryable
    `publish_conflict` (409), with a `constraint_id` naming the field.
    """

    code = "publish_conflict"

    def __init__(self, *, spec_id: str, content_version: str, field: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.field = field
        self.constraint_id = _DIVERGENCE_CONSTRAINT_IDS[field]
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a recipe "
            f"with a different {field} than this write's own; a frame's pair identifies one "
            "recipe, so the stored recipe stands and retrying with this one will refuse "
            "identically"
        )


class ReplayKeyHeld(RecipeRefusal):
    """Another pair holds this replay key. Maps to non-retryable `publish_conflict` (409)."""

    code = "publish_conflict"
    constraint_id = "replay_key_requires_one_frame"

    def __init__(
        self,
        *,
        replay_key: str,
        spec_id: str,
        content_version: str,
        holder_spec_id: str,
        holder_content_version: str,
    ) -> None:
        self.replay_key = replay_key
        self.spec_id = spec_id
        self.content_version = content_version
        self.holder_spec_id = holder_spec_id
        self.holder_content_version = holder_content_version
        super().__init__(
            f"replay_key {replay_key!r} is already held by spec_id {holder_spec_id!r} "
            f"content_version {holder_content_version!r}; refusing to index it for spec_id "
            f"{spec_id!r} content_version {content_version!r}. One replay key names one "
            "frame, so two pairs under it mean the key does not cover everything the frame "
            "id hashes; retrying will refuse identically"
        )


class StoredRecipeInvalid(Refusal):
    """A stored recipe holds a rolling entry, or a predicate list, that does not parse
    (`check_rolling_entries`). A recipe is stored from an op-spec the engine validated, so
    this is a corrupt store. Maps to non-retryable `internal_error` (500), logged with the
    frame's identity and the entry's location."""

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str, at: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.at = at
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} stores a recipe whose "
            f"{at} does not parse"
        )


class RecipeReader(Protocol):
    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        """Return the pair's stored recipe, or `None` when it holds none."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def write_recipe(self, record: RecipeRecord) -> bool:
        """Store the pair's recipe once and index its replay key. Return `True` only when this
        call creates the row.

        Raises:
            RecipeFrameNotStored: The pair has no version row.
            RecipeDiverges: The pair holds a recipe with another `normal_form_hash` or
                `replay_key`.
            ReplayKeyHeld: Another pair holds `record.replay_key`.
        """
        ...

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        """Return the frame stored under `replay_key`, or `None` when no recipe holds it."""
        ...

    def supersede_replay(self, *, replay_key: str, spec_id: str, content_version: str) -> None:
        """Release `replay_key` from the pair's recipe, which keeps its row. Changes nothing
        when the pair no longer holds the key."""
        ...

    def read_answer(self, *, request_key: str, summary: bool = True) -> AnswerRecord | None:
        """Return the analysis answer stored under `request_key`, or `None`. With `summary`
        false the body leaves out its `summary` member, which the store never sends."""
        ...

    def write_answer(self, record: AnswerRecord) -> None:
        """Store `record` under its request key, replacing the key's row."""
        ...


def read_checked_recipe(
    reader: RecipeReader, *, spec_id: str, content_version: str
) -> RecipeRecord | None:
    """The pair's stored recipe, as `reader.read_recipe` gives it, with every rolling entry
    of its tree parsed.

    Raises:
        StoredRecipeInvalid: As `check_stored_recipe`.
    """
    record = reader.read_recipe(spec_id=spec_id, content_version=content_version)
    if record is not None:
        check_stored_recipe(record.body, spec_id=spec_id, content_version=content_version)
    return record


def check_stored_recipe(body: Mapping[str, object], *, spec_id: str, content_version: str) -> None:
    """Parse every rolling entry of the tree of `body`, the recipe stored for the pair.

    Raises:
        StoredRecipeInvalid: A node, predicate or entry of the tree does not parse
            (`check_rolling_entries`).
    """
    try:
        check_rolling_entries(body.get("tree"))
    except ParameterInvalid as exc:
        logger.error(
            "stored recipe of %s %s does not parse at %s: %s",
            spec_id,
            content_version,
            exc.at,
            exc.error,
        )
        raise StoredRecipeInvalid(
            spec_id=spec_id, content_version=content_version, at=exc.at
        ) from exc


def _write_recipe(tx: Transaction, record: RecipeRecord, *, recorded_at: datetime) -> bool:
    """Insert `record`, or compare it with the row that kept the insert out.

    `ON CONFLICT DO NOTHING` covers both the pair's primary key and the unique replay key, and
    waits for a concurrent inserter to commit. Each read after it runs as its own statement, so
    under READ COMMITTED it sees the row that won. Version rows are never deleted, so the
    existence check cannot go stale before the insert.
    """
    pair = (record.spec_id, record.content_version)
    version = tx.fetch_one(
        "SELECT 1 AS held FROM datasets.version_record "
        "WHERE subject_id = %s AND content_version = %s",
        pair,
    )
    if version is None:
        raise RecipeFrameNotStored(spec_id=record.spec_id, content_version=record.content_version)
    inserted = tx.fetch_one(
        "INSERT INTO datasets.frame_recipe "
        "(subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) "
        "VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT DO NOTHING RETURNING subject_id",
        (*pair, record.normal_form_hash, record.replay_key, dict(record.body), recorded_at),
    )
    if inserted is not None:
        return True
    stored = tx.fetch_one(
        "SELECT normal_form_hash, replay_key FROM datasets.frame_recipe "
        "WHERE subject_id = %s AND content_version = %s",
        pair,
    )
    if stored is None:
        holder = tx.fetch_one(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "WHERE replay_key = %s AND superseded_at IS NULL",
            (record.replay_key,),
        )
        if holder is None:
            # Recipe rows are never deleted, so the conflicting row cannot have gone.
            raise AssertionError("a recipe insert conflicted with no stored recipe row")
        raise ReplayKeyHeld(
            replay_key=record.replay_key,
            spec_id=record.spec_id,
            content_version=record.content_version,
            holder_spec_id=cast(str, holder["subject_id"]),
            holder_content_version=cast(str, holder["content_version"]),
        )
    for field in ("normal_form_hash", "replay_key"):
        if stored[field] != getattr(record, field):
            raise RecipeDiverges(
                spec_id=record.spec_id, content_version=record.content_version, field=field
            )
    return False


class LiveRecipeStore:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def write_recipe(self, record: RecipeRecord) -> bool:
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        refusal: RecipeRefusal | None = None
        created = False
        try:
            with self._store.transaction() as tx:
                created = _write_recipe(tx, record, recorded_at=recorded_at)
        except RecipeRefusal as exc:
            refusal = exc
        except Exception as exc:
            # Save only safe diagnostics, then raise after leaving this exception handler.
            failure = (
                f"writing recipe spec_id {record.spec_id!r} content_version "
                f"{record.content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if refusal is not None:
            raise refusal
        return created

    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        row = self._fetch_one(
            "SELECT normal_form_hash, replay_key, recipe FROM datasets.frame_recipe "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
            reading=f"recipe spec_id {spec_id!r} content_version {content_version!r}",
        )
        if row is None:
            return None
        return RecipeRecord(
            spec_id=spec_id,
            content_version=content_version,
            normal_form_hash=cast(str, row["normal_form_hash"]),
            replay_key=cast(str, row["replay_key"]),
            body=cast(Mapping[str, object], row["recipe"]),
        )

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        row = self._fetch_one(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "WHERE replay_key = %s AND superseded_at IS NULL",
            (replay_key,),
            reading=f"replay_key {replay_key!r}",
        )
        if row is None:
            return None
        return ReplayedFrame(
            spec_id=cast(str, row["subject_id"]),
            content_version=cast(str, row["content_version"]),
        )

    def supersede_replay(self, *, replay_key: str, spec_id: str, content_version: str) -> None:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.frame_recipe SET superseded_at = %s "
                    "WHERE subject_id = %s AND content_version = %s AND replay_key = %s "
                    "AND superseded_at IS NULL",
                    (self._now(), spec_id, content_version, replay_key),
                )
        except Exception as exc:
            failure = (
                f"superseding replay_key {replay_key!r} of spec_id {spec_id!r} "
                f"content_version {content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def read_answer(self, *, request_key: str, summary: bool = True) -> AnswerRecord | None:
        # The top step's summary grows with the frame (an aggregate's `group_summaries` holds
        # one entry per row, megabytes for a sum by recipient and purpose), so a lean read
        # drops it in the database and neither sends nor parses it.
        body = "body" if summary else "body - 'summary' AS body"
        row = self._fetch_one(
            f"SELECT subject_id, content_version, {body} FROM datasets.analysis_answer "
            "WHERE request_key = %s",
            (request_key,),
            reading=f"analysis answer {request_key!r}",
        )
        if row is None:
            return None
        return AnswerRecord(
            request_key=request_key,
            spec_id=cast(str, row["subject_id"]),
            content_version=cast(str, row["content_version"]),
            body=cast(Mapping[str, object], row["body"]),
        )

    def write_answer(self, record: AnswerRecord) -> None:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.analysis_answer "
                    "(request_key, subject_id, content_version, body, recorded_at) "
                    "VALUES (%s, %s, %s, %s, %s) "
                    "ON CONFLICT (request_key) DO UPDATE SET "
                    "subject_id = EXCLUDED.subject_id, "
                    "content_version = EXCLUDED.content_version, "
                    "body = EXCLUDED.body, recorded_at = EXCLUDED.recorded_at",
                    (
                        record.request_key,
                        record.spec_id,
                        record.content_version,
                        dict(record.body),
                        self._now(),
                    ),
                )
        except Exception as exc:
            failure = (
                f"writing analysis answer {record.request_key!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def _fetch_one(
        self, sql: str, params: tuple[object, ...], *, reading: str
    ) -> Mapping[str, object] | None:
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(sql, params)
        except Exception as exc:
            failure = f"reading {reading} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return row


_DIVERGENCE_CONSTRAINT_IDS = {
    "normal_form_hash": "recipe_requires_matching_normal_form_hash",
    "replay_key": "recipe_requires_matching_replay_key",
}


def classify_recipe_store_exception(exc: BaseException) -> ProblemSpec | None:
    return classify_datasets_refusal(exc) if isinstance(exc, RecipeRefusal) else None
