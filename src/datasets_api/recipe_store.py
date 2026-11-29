"""The recipe store keeps a derived frame's recipe and its replay index.

A recipe is the op-spec tree analysis-mcp ran to produce an `ops_`/`ocv_` frame. It lives in
`datasets.frame_recipe`, keyed by the frame's pair, outside the version lineage the publish door
compares on a republish. A frame published without a recipe gains one from a later write.

`write_recipe` stores a pair's recipe once. A repeat write succeeds when its `normal_form_hash`
and `replay_key` match the stored ones, and changes nothing: the stored body stands, because
two writers of one frame can differ in display text the hashes leave out. A write whose
hashes a self-consistent stored body gives with its anchor roots in canonical form
(`canonical_recipe`, `names_same_recipe`) succeeds the same way: a recipe stored before the
runner placed them so names the same frame, and `maintenance normalise-recipes` rewrites the row
and the card revisions drawing it together. Any other different `normal_form_hash` or
`replay_key` raises `RecipeDiverges`. A pair with no version row raises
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
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, cast

from dataset_store import DatasetStore, Transaction
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.version_store import Clock, utc_now
from dfo_analysis_engine.recipe import (
    normal_form,
    normal_form_hash,
    replay_key,
    root_identity,
)
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.rolling import anchor_roots_of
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
class RecipeWritten:
    """A recipe write's outcome: whether it created the pair's row, and the
    `normal_form_hash` and `replay_key` the row holds, the write's own or those of a stored
    row naming the same recipe (`names_same_recipe`)."""

    created: bool
    normal_form_hash: str
    replay_key: str


@dataclass(frozen=True)
class AnswerRecord:
    """An analysis run's 200 body under its request key, and the frame pair it names. A read
    also gives `recipe`, the `normal_form_hash` and `replay_key` the pair's stored recipe holds
    now, `None` when the pair holds none; a write leaves it unset."""

    request_key: str
    spec_id: str
    content_version: str
    body: Mapping[str, object]
    recipe: Mapping[str, str] | None = None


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


class RecipeReader(Protocol):
    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        """Return the pair's stored recipe, or `None` when it holds none."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def write_recipe(self, record: RecipeRecord) -> RecipeWritten:
        """Store the pair's recipe once and index its replay key. Return whether this call
        creates the row and the hashes the row holds. A stored recipe that hashes as `record` does once in canonical
        form (`canonical_recipe`, `names_same_recipe`) stands as stored, as an identical one
        does.

        Raises:
            RecipeFrameNotStored: The pair has no version row.
            RecipeDiverges: The pair holds a recipe with another `normal_form_hash` or
                `replay_key` that differs by more than its canonical form.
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


_ANCHOR_ROOTS = "anchor_roots"
_PRIMARY_SLOT = "frame_ref"
_ROLLING = "rolling"
# The members of a stored recipe body its two hashes fill.
_HASH_MEMBERS = ("normal_form_hash", "replay_key")


def canonical_tree(tree: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe tree `tree` with its anchor roots on its top node alone: the roots its
    latest period is taken over (`dfo_analysis_engine.rolling.anchor_roots_of`), named there
    when there are any, and every `anchor_roots` below the top removed. `tree` itself when it
    is already so.

    The runner calls it before it evaluates and hashes a tree, `maintenance normalise-recipes`
    rewrites every stored tree to it, and the write path compares a stored body under it
    (`names_same_recipe`), so the three place a recipe's anchors by one rule.

    Raises:
        AnalysisRefused: As `anchor_roots_of` refuses, `op_spec_invalid` for a predicate that
            is no object.
    """
    if "root" in tree:
        return tree
    anchors = anchor_roots_of(tree)
    canonical = _unanchored(tree)
    if anchors:
        canonical[_ANCHOR_ROOTS] = [dict(node) for node in anchors]
    return tree if canonical == tree else canonical


def _unanchored(node: Mapping[str, Any]) -> dict[str, Any]:
    """The derived node `node` with no `anchor_roots` on it or any node below it."""
    unanchored = {key: value for key, value in node.items() if key != _ANCHOR_ROOTS}
    unanchored["inputs"] = {
        slot: child if "root" in child else _unanchored(child)
        for slot, child in node["inputs"].items()
    }
    return unanchored


def canonical_recipe(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` in the canonical form the analysis route stores, `body` itself when it
    already is: its tree's anchor roots on the top node alone (`canonical_tree`), its roots
    numbered in the order a depth-first walk first reaches them, slots in
    `recipe.input_slots` order and then the top node's anchor roots, `roots` in that order
    with any no node reaches left out, and each anchor root naming its root's frame. Anchor
    roots the top node did not name are listed in root order.

    The route numbers its roots by the same walk before it evaluates (`analysis._renumbered`),
    so a row the task hoists and the route's own write of its request store one recipe.

    Raises:
        AnalysisRefused: As `canonical_tree`.
    """
    tree = cast("Mapping[str, Any]", body["tree"])
    roots = cast("Sequence[Mapping[str, Any]]", body["roots"])
    canonical = canonical_tree(tree)
    if "root" in canonical:
        return body
    order: list[int] = []
    numbered = _numbered(canonical, order)
    if _ANCHOR_ROOTS in numbered:
        anchors = numbered[_ANCHOR_ROOTS]
        if _ANCHOR_ROOTS not in tree:
            anchors = sorted(anchors, key=lambda node: node["root"])
        numbered[_ANCHOR_ROOTS] = [
            {
                **({"frame": frame} if (frame := roots[order[node["root"]]].get("frame")) else {}),
                **node,
            }
            for node in anchors
        ]
    ordered = [roots[index] for index in order]
    if numbered == tree and ordered == list(roots):
        return body
    return {**body, "tree": numbered, "roots": ordered}


def _numbered(node: Mapping[str, Any], order: list[int]) -> dict[str, Any]:
    """`node` with each root numbered by where a depth-first walk first reaches it, appending
    each old index to `order` as it is reached."""
    if "root" in node:
        if node["root"] not in order:
            order.append(node["root"])
        return {**node, "root": order.index(node["root"])}
    inputs = cast("Mapping[str, Mapping[str, Any]]", node["inputs"])
    slots = [_PRIMARY_SLOT, *sorted(slot for slot in inputs if slot != _PRIMARY_SLOT)]
    numbered = {
        **node,
        "inputs": {slot: _numbered(inputs[slot], order) for slot in slots if slot in inputs},
    }
    if _ANCHOR_ROOTS in node:
        numbered[_ANCHOR_ROOTS] = [_numbered(root, order) for root in node[_ANCHOR_ROOTS]]
    return numbered


def recipe_hashes(body: Mapping[str, Any]) -> tuple[str, str]:
    """The `normal_form_hash` and `replay_key` of the recipe `body`, its `tree`, `roots` and
    `execution_identity`, as the analysis route names the frame it runs: the normal form reads
    each root's `spec_id` and `options`, and the replay key each root's identity (its dataset
    pair and any `enrichment_stamp`)."""
    roots = cast("Sequence[Mapping[str, Any]]", body["roots"])
    normal_hash = normal_form_hash(normal_form(cast("Mapping[str, Any]", body["tree"]), roots))
    key = replay_key(
        normal_form_hash=normal_hash,
        root_datasets=[
            root_identity(root["dataset"], enrichment_stamp=root.get("enrichment_stamp"))
            for root in roots
        ],
        execution_identities=[cast(str, body["execution_identity"])],
    )
    return normal_hash, key


def names_same_recipe(
    stored: Mapping[str, Any], *, stored_hashes: tuple[str, str], record: RecipeRecord
) -> bool:
    """Whether the stored recipe body `stored`, whose row holds `stored_hashes`, and `record`
    name one recipe: each body reproduces its own hashes, and the two hash alike in the
    canonical form the runner stores (`canonical_recipe`, `recipe_hashes`). That is the
    equivalence a repeat write already rests on, so display members, `left_out` and root
    record members the hashes leave out do not count, and a body whose hashes it does not
    give itself stays divergent. The test is symmetric: a canonical write meets a row stored
    before the runner placed anchors or numbered roots so, and a writer that still sends that
    form meets the row `maintenance normalise-recipes` rewrote. Options the task rewrites
    from a root version's roles, such as the legacy `kind` column, are no part of the
    canonical form, so a write still naming them diverges from a rewritten row."""
    try:
        if recipe_hashes(stored) != stored_hashes:
            return False
        incoming = cast("Mapping[str, Any]", record.body)
        if recipe_hashes(incoming) != (record.normal_form_hash, record.replay_key):
            return False
        return recipe_hashes(canonical_recipe(stored)) == recipe_hashes(canonical_recipe(incoming))
    except (KeyError, TypeError, AttributeError, ValueError, AnalysisRefused):
        # A body that is no recipe tree the engine reads names no recipe the other could
        # match, and the write diverges as a differing hash does.
        return False


def _write_recipe(tx: Transaction, record: RecipeRecord, *, recorded_at: datetime) -> RecipeWritten:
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
        return RecipeWritten(
            created=True, normal_form_hash=record.normal_form_hash, replay_key=record.replay_key
        )
    stored = tx.fetch_one(
        "SELECT normal_form_hash, replay_key, recipe FROM datasets.frame_recipe "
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
    held = RecipeWritten(
        created=False,
        normal_form_hash=cast(str, stored["normal_form_hash"]),
        replay_key=cast(str, stored["replay_key"]),
    )
    differs = any(stored[field] != getattr(record, field) for field in _HASH_MEMBERS)
    if differs and names_same_recipe(
        cast("Mapping[str, Any]", stored["recipe"]),
        stored_hashes=(held.normal_form_hash, held.replay_key),
        record=record,
    ):
        return held
    for field in _HASH_MEMBERS:
        if stored[field] != getattr(record, field):
            raise RecipeDiverges(
                spec_id=record.spec_id, content_version=record.content_version, field=field
            )
    return held


class LiveRecipeStore:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def write_recipe(self, record: RecipeRecord) -> RecipeWritten:
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        refusal: RecipeRefusal | None = None
        written: RecipeWritten | None = None
        try:
            with self._store.transaction() as tx:
                written = _write_recipe(tx, record, recorded_at=recorded_at)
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
        # The transaction either returned an outcome or raised, which the branches above
        # re-raise.
        assert written is not None
        return written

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
        # The pair's recipe hashes ride in the same read, so a body naming hashes its pair no
        # longer holds is told apart without another round trip.
        held = (
            "(SELECT {column} FROM datasets.frame_recipe AS recipe "
            "WHERE recipe.subject_id = answer.subject_id "
            "AND recipe.content_version = answer.content_version) AS recipe_{column}"
        )
        row = self._fetch_one(
            f"SELECT subject_id, content_version, {body}, "
            f"{held.format(column='normal_form_hash')}, {held.format(column='replay_key')} "
            "FROM datasets.analysis_answer AS answer WHERE request_key = %s",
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
            recipe=None
            if row["recipe_normal_form_hash"] is None
            else {
                "normal_form_hash": cast(str, row["recipe_normal_form_hash"]),
                "replay_key": cast(str, row["recipe_replay_key"]),
            },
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
