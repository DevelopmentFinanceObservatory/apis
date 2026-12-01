"""The recipe store keeps a derived frame's recipe and its replay index.

A recipe is the op-spec tree analysis-mcp ran to produce an `ops_`/`ocv_` frame. It lives in
`datasets.frame_recipe`, keyed by the frame's pair, outside the version lineage the publish door
compares on a republish. A frame published without a recipe gains one from a later write.

`write_recipe` stores a pair's recipe once. A repeat write succeeds when its `normal_form_hash`
and `replay_key` match the stored ones. A different `normal_form_hash` or `replay_key` raises
`RecipeDiverges`. A pair with no version row raises `RecipeFrameNotStored`, so a recipe and a
replay key only ever name a frame this store holds. The stored body is the first writer's: a
repeat write leaves it, because two writers of one frame can differ in display text the hashes
leave out, and only `datasets-maintenance normalise-recipes`
(`maintenance.run_normalise_recipes`) rewrites it. A write leaves its size the size checked
when it was written (`publish_models.MAX_RECIPE_BYTES`); the maintenance rewrite skips a
recipe whose rewritten body would pass that bound. Its `left_out` is the first writer's, null for a frame a client published before any
run.

The warnings an Analysis run raises live beside the body, in `datasets.frame_run_warning`,
keyed by the pair and the run's overlap policy (`RunWarnings.policy_key`). `write_recipe` with
`run_warnings` writes the run's row in the transaction that writes or matches the recipe, and
replaces the warnings, reporters and `recorded_at` of a row the key already holds, so a row
holds the text of the latest run under its key: neither key hashes the message or severity
the warning catalogue gives. A row holds 1 to `MAX_RUN_WARNINGS` warnings in at most
`MAX_RUN_WARNING_BYTES` of JSON (`run_warnings_breach`). The analysis runner checks both
before it stores anything, and the table's CHECKs refuse a row past either as the store's
backstop: the write raises `RunWarningsRefused`, and nothing the call wrote is kept. The
manifest validates each stored warning as a `WarningModel`, so a change of that model's shape
needs a migration of this table's rows, as `datasets_api.warning_backfill` migrates the
warnings of version rows. `read_recipe_with_warnings` reads a pair's recipe and every warning
row of it in one transaction.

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
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, cast

import pyarrow as pa
import pyarrow.compute as pc

from dataset_store import DatasetStore, Transaction
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.version_store import Clock, utc_now
from dfo_analysis_engine.engine.columnar import REPORTER_SEPARATOR
from dfo_platform import ProblemSpec
from dfo_platform.problem import Refusal
from dfo_platform.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)

_RUN_WARNING_CHECKS = frozenset({"frame_run_warning_count", "frame_run_warning_bytes"})
"""The CHECK constraints of `datasets.frame_run_warning` (`0052_frame_run_warning.sql`)."""
_CHECK_VIOLATION = "23514"

MAX_RUN_WARNINGS = 16
"""The most warnings one run warning row holds, the bound of the `frame_run_warning_count`
CHECK."""
MAX_RUN_WARNING_BYTES = 16_384
"""The most bytes one run warning row's warnings take, the bound of the
`frame_run_warning_bytes` CHECK. Both measure the UTF-8 bytes of the warnings' JSON text with
`, ` and `: ` separators and unescaped non-ASCII, the form Postgres prints a JSONB value in, so
`run_warnings_breach` refuses exactly the rows the CHECK refuses."""


def run_warnings_breach(warnings: Sequence[Mapping[str, object]]) -> str | None:
    """The `datasets.frame_run_warning` CHECK a row of `warnings` breaks, or `None` when it
    holds 1 to `MAX_RUN_WARNINGS` of them in at most `MAX_RUN_WARNING_BYTES`."""
    if not 1 <= len(warnings) <= MAX_RUN_WARNINGS:
        return "frame_run_warning_count"
    if len(_warnings_json(warnings).encode()) > MAX_RUN_WARNING_BYTES:
        return "frame_run_warning_bytes"
    return None


def _warnings_json(warnings: Sequence[Mapping[str, object]]) -> str:
    return json.dumps([dict(warning) for warning in warnings], ensure_ascii=False)


MAX_SUMMED_REPORTER_BYTES = 65_536
"""The most bytes a run warning row's `summed_reporters` take while they hold each set exactly,
measured as the UTF-8 bytes of the JSON text the row is written with (`stored_summed_reporters`).
"""


def stored_summed_reporters(sets: pa.Array) -> frozenset[frozenset[str]]:
    """The `summed_reporters` a run warning row stores for the distinct sets `sets`, each joined
    by `REPORTER_SEPARATOR` (`analysis.summed_evidence`): the sets themselves while their JSON
    text takes at most `MAX_SUMMED_REPORTER_BYTES`, else one set, their union. The size is
    read off the joined text before any set is built, and the union is one pass over it.

    A policy naming two members of a set names two of the union, so the union warns wherever
    the sets do (`derived.frame_warnings`). It also warns under a policy naming two members
    no single value added together, so past the budget a manifest can warn where a run under
    that policy would not. The union holds only overlapping reporters, so it is no larger than
    the row's `overlapping_reporters`."""
    if not len(sets):
        return frozenset()
    names = pc.split_pattern(sets, REPORTER_SEPARATOR)
    # The JSON text `_summed_json` writes when no name needs escaping, else less than it:
    # each name in quotes, `, ` between names and between sets, and brackets around each.
    count = len(sets)
    members = len(pc.list_flatten(names))
    lengths = pc.binary_length(sets)  # ty: ignore[no-matching-overload]  # pyarrow-stubs
    least = pc.sum(lengths).as_py() - (members - count) + 4 * members + 2 * count
    if least <= MAX_SUMMED_REPORTER_BYTES:
        exact = frozenset(
            frozenset(each.split(REPORTER_SEPARATOR)) for each in cast(list[str], sets.to_pylist())
        )
        if len(_summed_json(exact).encode()) <= MAX_SUMMED_REPORTER_BYTES:
            return exact
    union = pc.unique(pc.list_flatten(names))
    return frozenset({frozenset(cast(list[str], union.to_pylist()))})


def _summed_json(summed: frozenset[frozenset[str]]) -> str:
    return json.dumps(sorted(sorted(each) for each in summed), ensure_ascii=False)


@dataclass(frozen=True)
class RecipeRecord:
    """One frame's stored recipe. `body` is the whole recipe as it was written."""

    spec_id: str
    content_version: str
    normal_form_hash: str
    replay_key: str
    body: Mapping[str, object]


@dataclass(frozen=True)
class RunWarnings:
    """The warnings one Analysis run of a frame raised, under the overlap policy it evaluated
    with: `overlapping_reporters`, the reporting organisations the code index declared
    overlapping, and `policy_key`, their key (`analysis.overlap_policy_key`). `warnings` are
    the run's Datasets warnings as JSON, at least one. `summed_reporters` is the evidence they
    rest on (`analysis.summed_evidence`): the distinct sets of `overlapping_reporters` the
    values of the frame adding two or more of them add together, or none when a root
    version's own warning raised them. Past `MAX_SUMMED_REPORTER_BYTES` of JSON the sets
    give way to their union, one set (`stored_summed_reporters`), which also warns under a
    policy naming two reporters no single value added together."""

    policy_key: str
    overlapping_reporters: frozenset[str]
    summed_reporters: frozenset[frozenset[str]]
    warnings: tuple[Mapping[str, object], ...]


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


class RunWarningsRefused(RecipeRefusal):
    """The run's warnings break a bound of a `datasets.frame_run_warning` row, `constraint`:
    more than `MAX_RUN_WARNINGS` warnings or more than `MAX_RUN_WARNING_BYTES` of them. A run
    raises a bounded list, so this is a fault of the runner. Maps to non-retryable
    `internal_error` (500)."""

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str, constraint: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.constraint = constraint
        super().__init__(
            f"the run warnings of spec_id {spec_id!r} content_version {content_version!r} "
            f"break the store's {constraint} bound, so neither they nor the recipe are stored"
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


class RecipeReader(Protocol):
    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        """Return the pair's stored recipe, or `None` when it holds none."""
        ...

    def read_recipe_with_warnings(
        self, *, spec_id: str, content_version: str
    ) -> tuple[RecipeRecord, list[RunWarnings]] | None:
        """Return the pair's stored recipe and every run warning row of the pair, oldest
        `recorded_at` first, then by `policy_key`, and none when no run of it raised a
        warning, read in one transaction; or
        `None` when the pair holds no recipe, and so no row."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def write_recipe(
        self, record: RecipeRecord, *, run_warnings: RunWarnings | None = None
    ) -> bool:
        """Store the pair's recipe once and index its replay key, and store `run_warnings` under
        the pair and its policy key, replacing the row that key holds. Return `True` only when
        this call creates the recipe row.

        Raises:
            RecipeFrameNotStored: The pair has no version row.
            RecipeDiverges: The pair holds a recipe with another `normal_form_hash` or
                `replay_key`.
            ReplayKeyHeld: Another pair holds `record.replay_key`.
            RunWarningsRefused: `run_warnings` break a CHECK of the warning table.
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


def _write_recipe(
    tx: Transaction,
    record: RecipeRecord,
    *,
    recorded_at: datetime,
    run_warnings: RunWarnings | None,
) -> bool:
    """Insert `record`, or compare it with the row that kept the insert out, then write
    `run_warnings` under their key, replacing the row it holds.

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
    if inserted is None:
        _match_stored(tx, record)
    if run_warnings is not None:
        tx.execute(
            "INSERT INTO datasets.frame_run_warning "
            "(subject_id, content_version, policy_key, overlapping_reporters, summed_reporters, "
            "warnings, recorded_at) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s) "
            "ON CONFLICT (subject_id, content_version, policy_key) DO UPDATE SET "
            "warnings = EXCLUDED.warnings, "
            "overlapping_reporters = EXCLUDED.overlapping_reporters, "
            "summed_reporters = EXCLUDED.summed_reporters, "
            "recorded_at = EXCLUDED.recorded_at",
            (
                *pair,
                run_warnings.policy_key,
                json.dumps(sorted(run_warnings.overlapping_reporters)),
                _summed_json(run_warnings.summed_reporters),
                _warnings_json(run_warnings.warnings),
                recorded_at,
            ),
        )
    return inserted is not None


def _match_stored(tx: Transaction, record: RecipeRecord) -> None:
    """Compare `record` with the stored recipe row that kept its insert out.

    Raises:
        RecipeDiverges: The pair's row holds another `normal_form_hash` or `replay_key`.
        ReplayKeyHeld: Another pair's row holds `record.replay_key`.
    """
    pair = (record.spec_id, record.content_version)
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


_READ_RECIPE = (
    "SELECT normal_form_hash, replay_key, recipe FROM datasets.frame_recipe "
    "WHERE subject_id = %s AND content_version = %s"
)


def _stored_sets(stored: object) -> frozenset[frozenset[str]]:
    """A run warning row's `summed_reporters`, a JSON array of arrays of reporters.

    Raises:
        ValueError: `stored` is not an array of arrays of strings.
    """
    sets: set[frozenset[str]] = set()
    for each in stored if isinstance(stored, list) else [stored]:
        if not isinstance(each, list) or not all(isinstance(name, str) for name in each):
            raise ValueError(
                f"a run warning row's summed_reporters is not an array of arrays of reporters: "
                f"{stored!r:.200}"
            )
        sets.add(frozenset(cast(list[str], each)))
    return frozenset(sets)


def _recipe_record(
    row: Mapping[str, object], *, spec_id: str, content_version: str
) -> RecipeRecord:
    return RecipeRecord(
        spec_id=spec_id,
        content_version=content_version,
        normal_form_hash=cast(str, row["normal_form_hash"]),
        replay_key=cast(str, row["replay_key"]),
        body=cast(Mapping[str, object], row["recipe"]),
    )


def _broken_check(exc: BaseException) -> str | None:
    """The `datasets.frame_run_warning` CHECK `exc` reports breaking, from pg8000's SQLSTATE
    and constraint name, or `None` for any other failure."""
    if extract_sqlstate(exc) != _CHECK_VIOLATION:
        return None
    constraint = cast(Mapping[str, object], exc.args[0]).get("n")
    return constraint if isinstance(constraint, str) and constraint in _RUN_WARNING_CHECKS else None


class LiveRecipeStore:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def write_recipe(
        self, record: RecipeRecord, *, run_warnings: RunWarnings | None = None
    ) -> bool:
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        refusal: RecipeRefusal | None = None
        created = False
        try:
            with self._store.transaction() as tx:
                created = _write_recipe(
                    tx, record, recorded_at=recorded_at, run_warnings=run_warnings
                )
        except RecipeRefusal as exc:
            refusal = exc
        except Exception as exc:
            if (constraint := _broken_check(exc)) is not None:
                refusal = RunWarningsRefused(
                    spec_id=record.spec_id,
                    content_version=record.content_version,
                    constraint=constraint,
                )
            else:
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
            _READ_RECIPE,
            (spec_id, content_version),
            reading=f"recipe spec_id {spec_id!r} content_version {content_version!r}",
        )
        if row is None:
            return None
        return _recipe_record(row, spec_id=spec_id, content_version=content_version)

    def read_recipe_with_warnings(
        self, *, spec_id: str, content_version: str
    ) -> tuple[RecipeRecord, list[RunWarnings]] | None:
        failure: str | None = None
        sqlstate: str | None = None
        recipe: Mapping[str, object] | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                recipe = tx.fetch_one(_READ_RECIPE, (spec_id, content_version))
                if recipe is not None:
                    rows = tx.fetch_all(
                        "SELECT policy_key, overlapping_reporters, summed_reporters, warnings "
                        "FROM datasets.frame_run_warning "
                        "WHERE subject_id = %s AND content_version = %s "
                        "ORDER BY recorded_at, policy_key",
                        (spec_id, content_version),
                    )
        except Exception as exc:
            failure = (
                f"reading the recipe and run warnings of spec_id {spec_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if recipe is None:
            return None
        return _recipe_record(recipe, spec_id=spec_id, content_version=content_version), [
            RunWarnings(
                policy_key=cast(str, row["policy_key"]),
                overlapping_reporters=frozenset(cast(list[str], row["overlapping_reporters"])),
                summed_reporters=_stored_sets(row["summed_reporters"]),
                warnings=tuple(cast(list[Mapping[str, object]], row["warnings"])),
            )
            for row in rows
        ]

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
