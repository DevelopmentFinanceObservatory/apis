"""The recipe store keeps a derived frame's recipe and its replay index.

A recipe is the op-spec tree analysis-mcp ran to produce an `ops_`/`ocv_` frame. It is in
`datasets.frame_recipe`, keyed by the frame's pair, outside the version lineage the publish door
compares on a republish. A frame published without a recipe gains one from a later write. The
row's `normal_form_hash` and `replay_key` columns have the frame's identity: the render door
compares them across frames, and a cached answer naming other hashes is a miss.

A recipe states its form in `schema_version`. 2 (`RECIPE_FORM`) is the canonical form the
analysis route writes: its anchor roots and roots as `canonical_recipe` places them, its root
options as the route writes them, no legacy `kind` column, every root one the analysis runner
reads and none scoped, every mint-record copy judged, every constant-price unit pin naming its
deflation basis, and no owner's mark (`form_faults`). `write_recipe` stores every recipe at 2.
It stores a body stating 2 only when it is in that form and gives the hashes it is written
under, and brings a body stating 1 to that form by the rewrite `maintenance normalise-recipes` makes of
a stored version 1 row (`maintenance.normalised_record`), recomputing its hashes and keeping
each rewritten root's former options in `root_options.READ_OPTIONS`. A body stating 1 that
rewrite cannot bring there is stored as sent, at version 1, with one
`datasets_recipe_stored_unnormalised` warning naming the skip reasons and the route, or,
while the write fence is on (`LiveRecipeStore.write_fence`), refused with `RecipeFormRefused`
naming them. A body stating 2 outside the canonical form or under hashes it does not give
is refused with `RecipeFormRefused`. `normalise-recipes` settles the version 1 rows these
writes leave, where it can.

`write_recipe` stores a pair's recipe once. A repeat write succeeds when its `normal_form_hash`
and `replay_key`, those it was sent with or those of its canonical form, match the stored ones,
and changes nothing: the stored body stands, because two writers of one frame can differ in
display text the hashes leave out. So a version 1 row stored before writes were brought to the
canonical form, or one the sweep leaves, takes a repeat of its body. A write whose
hashes a self-consistent stored body gives in canonical form, or the other way round
(`canonical_recipe`, `names_same_recipe`), succeeds the same way, so a canonical write meets
a version 1 row before the sweep rewrites it. Both sides are compared with the roots
that are one root merged first (`merged_recipe`), as the runner merges them, so a version 2 row
stored listing one root twice meets the runner's write of its tree, which lists it once.
Any other different `normal_form_hash` or
`replay_key` raises `RecipeDiverges`. A pair with no version row raises
`RecipeFrameNotStored`, so a recipe and a replay key only ever name a frame this store has.

The warnings an Analysis run raises live beside the body, in `datasets.frame_run_warning`,
keyed by the pair and the run's overlap policy (`RunWarnings.policy_key`). `write_recipe` with
`run_warnings` writes the run's row in the transaction that writes or matches the recipe, and
replaces the warnings, reporters and `recorded_at` of a row the key already has, so a row
has the text of the latest run under its key: neither key hashes the message or severity
the warning catalogue gives. A run that settles a code (`RunWarnings.settled`) first withdraws it
from every row of the pair. The `reporting_organisation_count` of a `reporters_summed` or
`reporters_combined` warning, of which a run raises at most one, has a separate column
beside the digest of the warnings it was written with. Restore the count on
read while that digest matches (`_stored_warnings`, `_read_warnings`), so the row's `warnings`
have only fields an image without the count reads (`0060_frame_run_warning_reporter_count.sql`). A row has 1 to `MAX_RUN_WARNINGS` warnings in
at most `MAX_RUN_WARNING_BYTES` of JSON as stored (`run_warnings_breach`). The analysis runner
checks both before it stores anything, and the table's CHECKs refuse a row past either as the
store's backstop: the write raises `RunWarningsRefused`, and nothing the call wrote is kept. The
manifest validates each stored warning as a `WarningModel`, so a change of that model's shape
needs a migration of this table's rows, as `dfo_apis.maintenance.warning_backfill` migrates the
warnings of version rows. `read_recipe_with_warnings` reads a pair's recipe and every warning
row of it in one transaction.

`replay_key` hashes the recipe's normal form, what each member its sums leave out covered, its
root dataset versions, and the execution identity. Two instances replaying one card mint the same frame pair, so one key identifies one
frame. A write naming a key another pair uses raises `ReplayKeyHeld`. `supersede_replay`
releases a pair's key, so a frame of the same computation stored under another pair can take
it. The released recipe is still read by its pair.

An analysis answer (`AnswerRecord`) is the 200 body of `POST /api/datasets/analysis`, kept in
`datasets.analysis_answer` under the run's request key (`dfo_apis.datasets.analysis.runner.answers.request_key`)
beside the frame pair it names and its facts basis (`dfo_apis.datasets.analysis.runner.computing.facts_basis`).
`write_answer` replaces the key's row, so a recomputed answer stands in for one whose frame
file is not served. `read_answer` with `summary` false reads the body without its
`summary`, removed by the query, for a request that does not ask for it, and the facts basis
either way, since a hit checks the frame's move facts record against it.

Store errors become `DatasetsStoreUnavailable` after the transaction exits.

The store keeps `tree` as sent, whatever its shape. The derived manifest checks a recipe
whose rolling anchor it walks with `check_stored_recipe`, which parses every entry
(`dfo_analysis_engine.spec.recipe.check_rolling_entries`) and raises `StoredRecipeInvalid`
naming the first that does not parse. The analysis runner expands a derived root's recipe
only once its verdict lets it (`replay_verdict`), and the verdict refuses a body whose
rolling entries do not parse, so the runner does not need a check.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol, cast

import pyarrow as pa
import pyarrow.compute as pc

from dfo_analysis_engine.kernel.columnar import REPORTER_SEPARATOR
from dfo_analysis_engine.spec.op_spec import ParameterInvalid
from dfo_analysis_engine.spec.recipe import (
    check_rolling_entries,
)
from dfo_apis.datasets.analysis.recipes.forms import (
    HASH_MEMBERS,
    RECIPE_FORM,
    NormalisedRecipe,
    RecipeFormRefused,
    RecipeRecord,
    RecipeRefusal,
    canonical_recipe,
    form_refusal,
    names_same_recipe,
    recipe_hashes,
)
from dfo_apis.datasets.analysis.recipes.root_options import (
    UNREADABLE_BODY,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import Clock, utc_now
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.datasets.wire.warnings import REPORTER_CODES
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)

_STORED_UNNORMALISED_EVENT = "datasets_recipe_stored_unnormalised"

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
    stores 1 to `MAX_RUN_WARNINGS` of them in at most `MAX_RUN_WARNING_BYTES` as stored
    (`_stored_warnings`)."""
    if not 1 <= len(warnings) <= MAX_RUN_WARNINGS:
        return "frame_run_warning_count"
    stored, _count = _stored_warnings(warnings)
    if len(_warnings_json(stored).encode()) > MAX_RUN_WARNING_BYTES:
        return "frame_run_warning_bytes"
    return None


_REPORTER_COUNT = "reporting_organisation_count"


def _stored_warnings(
    warnings: Sequence[Mapping[str, object]],
) -> tuple[list[Mapping[str, object]], int | None]:
    """`warnings` as a run warning row's `warnings` column has them, each without
    `reporting_organisation_count`, and the count the `reporters_summed` or `reporters_combined`
    warning states, which the row's column has."""
    count = next(
        (
            cast(int, warning[_REPORTER_COUNT])
            for warning in warnings
            if warning.get("code") in REPORTER_CODES and warning.get(_REPORTER_COUNT) is not None
        ),
        None,
    )
    return [
        {field: value for field, value in warning.items() if field != _REPORTER_COUNT}
        for warning in warnings
    ], count


def warnings_digest(stored: Sequence[Mapping[str, object]]) -> str:
    """The sha256 of the canonical JSON of `stored`, a run warning row's `warnings` as stored
    (`_stored_warnings`), which the row's `reporting_organisation_count_of` stores beside the
    count written with them. JSONB keeps neither key order nor spacing, so the digest sorts
    keys and drops spaces, and gives the same value for the warnings as written and as read."""
    canonical = json.dumps(
        [dict(warning) for warning in stored],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _read_warnings(
    stored: Sequence[Mapping[str, object]], *, count: int | None, count_of: str | None
) -> tuple[Mapping[str, object], ...]:
    """A run warning row's `warnings`, the `reporters_summed` or `reporters_combined` warning
    given `count`, the row's `reporting_organisation_count`, when it is set and `count_of`, the
    digest it was written with, is that of `stored` (`warnings_digest`). An image without the
    count that replaced the warnings since leaves a digest of others, and its warnings do not get a
    count."""
    if count is None or count_of != warnings_digest(stored):
        return tuple(stored)
    return tuple(
        {**warning, _REPORTER_COUNT: count} if warning.get("code") in REPORTER_CODES else warning
        for warning in stored
    )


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
    that policy would not. The union has only overlapping reporters, so it is no larger than
    the row's `overlapping_reporters`."""
    if not len(sets):
        return frozenset()
    names = pc.split_pattern(sets, REPORTER_SEPARATOR)
    # The JSON text `summed_json` writes when no name needs escaping, else less than it:
    # each name in quotes, `, ` between names and between sets, and brackets around each.
    count = len(sets)
    members = len(pc.list_flatten(names))
    lengths = pc.binary_length(sets)  # ty: ignore[no-matching-overload]  # pyarrow-stubs
    least = pc.sum(lengths).as_py() - (members - count) + 4 * members + 2 * count
    if least <= MAX_SUMMED_REPORTER_BYTES:
        exact = frozenset(
            frozenset(each.split(REPORTER_SEPARATOR)) for each in cast(list[str], sets.to_pylist())
        )
        if len(summed_json(exact).encode()) <= MAX_SUMMED_REPORTER_BYTES:
            return exact
    union = pc.unique(pc.list_flatten(names))
    return frozenset({frozenset(cast(list[str], union.to_pylist()))})


def summed_json(summed: frozenset[frozenset[str]]) -> str:
    return json.dumps(sorted(sorted(each) for each in summed), ensure_ascii=False)


@dataclass(frozen=True)
class RunWarnings:
    """The warnings one Analysis run of a frame raised, under the overlap policy it evaluated
    with: `overlapping_reporters`, the reporting organisations the code index declared
    overlapping, and `policy_key`, their key (`analysis.overlap_policy_key`). `warnings` are
    the run's Datasets warnings as JSON, and a row has at least one. `settled` are the codes the
    run decides for the frame whatever the policy, so a warning of one that an earlier run stored
    and this one does not raise is withdrawn, under every policy. `undecided` are the codes the run
    could not decide, so the row it replaces keeps its warnings of them, and takes the run's own
    of a code where it has none. `summed_reporters` is the evidence they
    rest on (`analysis.summed_evidence`): the distinct sets of `overlapping_reporters` the
    values of the frame adding two or more of them add together, or none when a root
    version's warning raised them. Past `MAX_SUMMED_REPORTER_BYTES` of JSON the sets
    give way to their union, one set (`stored_summed_reporters`), which also warns under a
    policy naming two reporters no single value added together."""

    policy_key: str
    overlapping_reporters: frozenset[str]
    summed_reporters: frozenset[frozenset[str]]
    warnings: tuple[Mapping[str, object], ...]
    settled: frozenset[str] = frozenset()
    undecided: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ReplayedFrame:
    """The frame stored under one replay key."""

    spec_id: str
    content_version: str


@dataclass(frozen=True)
class RecipeWritten:
    """A recipe write's outcome: whether it created the pair's row, and the
    `normal_form_hash` and `replay_key` the row has, the write's or those of a stored
    row naming the same recipe (`names_same_recipe`)."""

    created: bool
    normal_form_hash: str
    replay_key: str


@dataclass(frozen=True)
class AnswerRecord:
    """An analysis run's 200 body under its request key, the frame pair it names, and the
    facts basis a hit checks the record of its frame's move facts against
    (`dfo_apis.datasets.analysis.runner.computing.facts_basis`), `None` for a body whose summary states none. A read
    also gives `recipe`, the `normal_form_hash` and `replay_key` of the pair's stored recipe
    now, `None` when the pair has none, and `recorded_at`, when the row was written; a write
    leaves both unset."""

    request_key: str
    spec_id: str
    content_version: str
    body: Mapping[str, object]
    facts_basis: Mapping[str, object] | None = None
    recipe: Mapping[str, str] | None = None
    recorded_at: datetime | None = None


class RecipeFrameNotStored(RecipeRefusal):
    """The pair has no version row, so it cannot have a recipe. Maps to `snapshot_not_found`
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
    """The pair has a recipe whose `field` differs from this write's. Maps to non-retryable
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
    """Another pair has this replay key. Maps to non-retryable `publish_conflict` (409)."""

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
    """A stored recipe has a node, predicate or rolling entry that does not parse
    (`check_rolling_entries`). A recipe is stored from an op-spec the engine validated, so
    this is a corrupt store. Maps to non-retryable `internal_error` (500). Its message gives
    the frame and the entry's location, so the door's one problem line logs both."""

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
        """Return the pair's stored recipe, or `None` when it has none."""
        ...

    def read_recipe_with_warnings(
        self, *, spec_id: str, content_version: str
    ) -> tuple[RecipeRecord, list[RunWarnings]] | None:
        """Return the pair's stored recipe and every run warning row of the pair, oldest
        `recorded_at` first, then by `policy_key`, and none when no run of it raised a
        warning, read in one transaction; or
        `None` when the pair has no recipe, and so no row."""
        ...

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        """Return every run warning row of the pair, ordered as `read_recipe_with_warnings`
        orders them, reading no recipe body; none when no run of it raised a warning or the pair
        has no recipe, since a row needs its pair's recipe."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def normalised(self, record: RecipeRecord) -> NormalisedRecipe:
        """`record` as `write_recipe` stores it: a body stating `RECIPE_FORM` as it is, and any
        other brought to that form as `maintenance normalise-recipes` brings a stored row
        (`maintenance.normalised_record`), with its hashes recomputed. A body the rewrite
        leaves at version 1 comes back as sent, its reasons in `skipped`.

        Raises:
            RecipeFormRefused: The body states `RECIPE_FORM` outside the canonical form or
                under hashes it does not give, or the write fence is on and the rewrite leaves
                the body at version 1.
        """
        ...

    def write_refusal(self, record: RecipeRecord) -> RecipeFormRefused | None:
        """The refusal `write_recipe` would raise for `record` before it writes anything, `None`
        when it raises none: `form_refusal`, and while the write fence is on, the refusal of a
        body stating 1 that the rewrite leaves at version 1 (`normalised`). A publish asks it
        before it records the frame."""
        ...

    def write_recipe(
        self,
        record: RecipeRecord,
        *,
        route: str | None = None,
        run_warnings: RunWarnings | None = None,
    ) -> RecipeWritten:
        """Store the pair's recipe once, in the canonical form (`normalised`), and index its
        replay key, and store `run_warnings` under the pair and its policy key, replacing the
        row that key has. A body the rewrite leaves at version 1 is stored as sent, unless the write
        fence refuses it (`normalised`), and a call that
        creates its row logs one `datasets_recipe_stored_unnormalised` warning with the skip
        reasons, the pair's `spec_id` and `route`, the name of the route that sent it. Return whether this call creates the row and the hashes the row has,
        which for a recipe sent at schema version 1 are those of its canonical form. A stored
        recipe that hashes as the canonical record does once in canonical form
        (`canonical_recipe`, `names_same_recipe`) stands as stored, as an identical one does,
        and so does one with the hashes the recipe was sent with. A recipe sent at schema
        version 1 whose canonical replay key belongs to a row of the same recipe under another pair,
        at version 2 or at version 1 already in the canonical form, is stored retired
        (`superseded_at`), as the sweep retires such a row.

        Raises:
            RecipeFormRefused: `normalised` refuses `record`.
            RecipeFrameNotStored: The pair has no version row.
            RecipeDiverges: The pair has a recipe with another `normal_form_hash` or
                `replay_key` that differs by more than its canonical form.
            ReplayKeyHeld: Another pair has `record.replay_key`.
            RunWarningsRefused: `run_warnings` break a CHECK of the warning table.
        """
        ...

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        """Return the frame stored under `replay_key`, or `None` when no recipe has it."""
        ...

    def supersede_replay(self, *, replay_key: str, spec_id: str, content_version: str) -> None:
        """Release `replay_key` from the pair's recipe, which keeps its row. Changes nothing
        when the pair does not have the key."""
        ...

    def read_answer(self, *, request_key: str, summary: bool = True) -> AnswerRecord | None:
        """Return the analysis answer stored under `request_key`, or `None`. With `summary`
        false the body leaves out its `summary` member, which the store never sends; the facts
        basis is read either way."""
        ...

    def write_answer(self, record: AnswerRecord) -> None:
        """Store `record` under its request key, replacing the key's row."""
        ...


def check_stored_recipe(body: Mapping[str, object], *, spec_id: str, content_version: str) -> None:
    """Parse every rolling entry of the tree of `body`, the recipe stored for the pair.

    Raises:
        StoredRecipeInvalid: A node, predicate or entry of the tree does not parse
            (`check_rolling_entries`).
    """
    try:
        check_rolling_entries(body.get("tree"))
    except ParameterInvalid as exc:
        raise StoredRecipeInvalid(
            spec_id=spec_id, content_version=content_version, at=exc.at
        ) from exc


# A write inserts again only after another transaction released the replay key that kept
# its previous insert out, so a third attempt needs a third release between two statements.
_INSERT_ATTEMPTS = 3


def _write_recipe(
    tx: Transaction,
    record: RecipeRecord,
    *,
    recorded_at: datetime,
    retire_beside_twin: bool = False,
    sent_hashes: tuple[str, str] | None = None,
    run_warnings: RunWarnings | None = None,
) -> RecipeWritten:
    """`_stored_recipe`, then the warnings `run_warnings` settles withdrawn
    (`_withdraw_run_warnings`) and its own written under their key, replacing the row it stores
    (`_write_run_warnings`)."""
    written = _stored_recipe(
        tx,
        record,
        recorded_at=recorded_at,
        retire_beside_twin=retire_beside_twin,
        sent_hashes=sent_hashes,
    )
    if run_warnings is not None:
        if run_warnings.settled:
            _withdraw_run_warnings(tx, record, codes=run_warnings.settled)
        if run_warnings.warnings:
            kept = _undecided_warnings(tx, record, run_warnings=run_warnings)
            codes = {warning["code"] for warning in kept}
            own = (each for each in run_warnings.warnings if each["code"] not in codes)
            _write_run_warnings(
                tx,
                record,
                run_warnings=replace(run_warnings, warnings=(*own, *kept)),
                recorded_at=recorded_at,
            )
    return written


def _undecided_warnings(
    tx: Transaction, record: RecipeRecord, *, run_warnings: RunWarnings
) -> tuple[Mapping[str, object], ...]:
    """The warnings of the codes `run_warnings` leaves undecided in the row it replaces."""
    if not run_warnings.undecided:
        return ()
    return tuple(
        warning
        for row in tx.fetch_all(_LOCK_RUN_WARNINGS, (record.spec_id, record.content_version))
        if row["policy_key"] == run_warnings.policy_key
        for warning in _run_warnings(row).warnings
        if warning["code"] in run_warnings.undecided
    )


def _withdraw_run_warnings(tx: Transaction, record: RecipeRecord, *, codes: frozenset[str]) -> None:
    """Take the warnings of `codes` out of every warning row of the pair, and delete a row left
    with none, since a row has one at least. A row that keeps others keeps its age. The rows are
    locked as they are read, so a warning another run writes meanwhile is not lost."""
    pair = (record.spec_id, record.content_version)
    for row in tx.fetch_all(_LOCK_RUN_WARNINGS, pair):
        held = _run_warnings(row)
        kept = tuple(warning for warning in held.warnings if warning["code"] not in codes)
        if len(kept) == len(held.warnings):
            continue
        if kept:
            _write_run_warnings(
                tx,
                record,
                run_warnings=replace(held, warnings=kept),
                recorded_at=cast(datetime, row["recorded_at"]),
            )
        else:
            tx.execute(
                "DELETE FROM datasets.frame_run_warning "
                "WHERE subject_id = %s AND content_version = %s AND policy_key = %s",
                (*pair, held.policy_key),
            )


def _write_run_warnings(
    tx: Transaction, record: RecipeRecord, *, run_warnings: RunWarnings, recorded_at: datetime
) -> None:
    stored, count = _stored_warnings(run_warnings.warnings)
    tx.execute(
        "INSERT INTO datasets.frame_run_warning "
        "(subject_id, content_version, policy_key, overlapping_reporters, summed_reporters, "
        "warnings, reporting_organisation_count, reporting_organisation_count_of, recorded_at) "
        "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s) "
        "ON CONFLICT (subject_id, content_version, policy_key) DO UPDATE SET "
        "warnings = EXCLUDED.warnings, "
        "reporting_organisation_count = EXCLUDED.reporting_organisation_count, "
        "reporting_organisation_count_of = EXCLUDED.reporting_organisation_count_of, "
        "overlapping_reporters = EXCLUDED.overlapping_reporters, "
        "summed_reporters = EXCLUDED.summed_reporters, "
        "recorded_at = EXCLUDED.recorded_at",
        (
            record.spec_id,
            record.content_version,
            run_warnings.policy_key,
            json.dumps(sorted(run_warnings.overlapping_reporters)),
            summed_json(run_warnings.summed_reporters),
            _warnings_json(stored),
            count,
            None if count is None else warnings_digest(stored),
            recorded_at,
        ),
    )


def _stored_recipe(
    tx: Transaction,
    record: RecipeRecord,
    *,
    recorded_at: datetime,
    retire_beside_twin: bool = False,
    sent_hashes: tuple[str, str] | None = None,
) -> RecipeWritten:
    """Insert `record`, or compare it with the row that kept the insert out. With
    `retire_beside_twin`, a live row of another pair with the replay key in the canonical
    form with `record`'s hashes, the twin the sweep retires a row beside, has `record` inserted
    retired (`superseded_at`), since a retired row claims no key. `sent_hashes`, the
    `normal_form_hash` and `replay_key` the writer sent before `record` was brought to the
    canonical form, also match the pair's row (`_held_recipe`).

    `ON CONFLICT DO NOTHING` covers both the pair's primary key and the unique replay key, and
    waits for a concurrent inserter to commit. Run the subsequent lookup in a separate statement,
    so under READ COMMITTED it sees the row that won, reading the pair's row and the live
    holder of the key in one snapshot. Recipe rows are never deleted, but `normalise-recipes`,
    `rekey-left-out-recipes`, `restore-recipes` and `supersede_replay` can retire a row or rewrite its key between the
    insert and the lookup. A lookup that finds neither row inserts again. Version rows are
    never deleted, so the existence check cannot go stale before the insert.
    """
    pair = (record.spec_id, record.content_version)
    version = tx.fetch_one(
        "SELECT 1 AS held FROM datasets.version_record "
        "WHERE subject_id = %s AND content_version = %s",
        pair,
    )
    if version is None:
        raise RecipeFrameNotStored(spec_id=record.spec_id, content_version=record.content_version)
    retired_at: datetime | None = None
    for _ in range(_INSERT_ATTEMPTS):
        inserted = tx.fetch_one(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at, superseded_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT DO NOTHING RETURNING subject_id",
            (
                *pair,
                record.normal_form_hash,
                record.replay_key,
                dict(record.body),
                recorded_at,
                retired_at,
            ),
        )
        if inserted is not None:
            return RecipeWritten(
                created=True,
                normal_form_hash=record.normal_form_hash,
                replay_key=record.replay_key,
            )
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
            "FROM datasets.frame_recipe "
            "WHERE (subject_id = %s AND content_version = %s) "
            "OR (replay_key = %s AND superseded_at IS NULL)",
            (*pair, record.replay_key),
        )
        stored = next(
            (row for row in rows if (row["subject_id"], row["content_version"]) == pair), None
        )
        if stored is not None:
            return _held_recipe(record, stored, sent_hashes=sent_hashes)
        if rows and retire_beside_twin and _is_twin(rows[0], record):
            retired_at = recorded_at
            continue
        if rows:
            raise ReplayKeyHeld(
                replay_key=record.replay_key,
                spec_id=record.spec_id,
                content_version=record.content_version,
                holder_spec_id=cast(str, rows[0]["subject_id"]),
                holder_content_version=cast(str, rows[0]["content_version"]),
            )
    raise RuntimeError(
        f"replay_key {record.replay_key!r} was released {_INSERT_ATTEMPTS} times between "
        "a recipe insert and its lookup"
    )


def _is_twin(held: Mapping[str, object], record: RecipeRecord) -> bool:
    """Whether the live row `held` names `record`'s recipe under `record`'s hashes. A row in
    `RECIPE_FORM` reports its hashes (`form_refusal`), so matching hashes identify the
    same recipe. A row stating version 1, stored before the sweep stated its canonical form,
    is the same recipe when its body gives the hashes it is stored under and, in the canonical
    form (`canonical_recipe`), `record`'s."""
    body = held["recipe"]
    hashes = (record.normal_form_hash, record.replay_key)
    if not isinstance(body, Mapping) or (held["normal_form_hash"], held["replay_key"]) != hashes:
        return False
    if body.get("schema_version") == RECIPE_FORM:
        return True
    recipe = cast("Mapping[str, Any]", body)
    try:
        return recipe_hashes(recipe) == hashes == recipe_hashes(canonical_recipe(recipe))
    except UNREADABLE_BODY:
        return False


def _held_recipe(
    record: RecipeRecord,
    stored: Mapping[str, object],
    *,
    sent_hashes: tuple[str, str] | None = None,
) -> RecipeWritten:
    """The outcome of writing `record` over the pair's `stored` row: the stored hashes when
    both name one recipe, else `RecipeDiverges`. A row with `sent_hashes`, those the
    writer sent before `record` was brought to the canonical form, names the recipe sent, as
    a version 1 row stored before writes were normalised, or left by the sweep, does."""
    held = RecipeWritten(
        created=False,
        normal_form_hash=cast(str, stored["normal_form_hash"]),
        replay_key=cast(str, stored["replay_key"]),
    )
    if (held.normal_form_hash, held.replay_key) == sent_hashes:
        return held
    differs = any(stored[field] != getattr(record, field) for field in HASH_MEMBERS)
    if differs and names_same_recipe(
        cast("Mapping[str, Any]", stored["recipe"]),
        stored_hashes=(held.normal_form_hash, held.replay_key),
        record=record,
    ):
        return held
    for field in HASH_MEMBERS:
        if stored[field] != getattr(record, field):
            raise RecipeDiverges(
                spec_id=record.spec_id, content_version=record.content_version, field=field
            )
    return held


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
    """The recipe store over the Datasets database. With `write_fence` on
    (`DATASETS_RECIPE_WRITE_FENCE`), a body stating 1 that the rewrite leaves at version 1 is
    refused with `RecipeFormRefused` naming its reasons, and nothing is written."""

    def __init__(
        self, *, store: DatasetStore, now: Clock = utc_now, write_fence: bool = False
    ) -> None:
        self._store = store
        self._now = now
        self.write_fence = write_fence

    def normalised(self, record: RecipeRecord) -> NormalisedRecipe:
        # `maintenance` imports this module, so its rewrite is imported where it runs.
        from dfo_apis.datasets.analysis.recipes.normal_form import normalised_record

        normalised = normalised_record(
            record,
            # The rewrite reads versions and links, no move facts row.
            snapshots=LiveSnapshotReader(store=self._store, facts_stamp=NO_FACTS),
            specs=LiveSpecReader(store=self._store),
        )
        if self.write_fence and normalised.skipped:
            raise RecipeFormRefused(
                spec_id=record.spec_id,
                content_version=record.content_version,
                skipped=normalised.skipped,
            )
        return normalised

    def write_refusal(self, record: RecipeRecord) -> RecipeFormRefused | None:
        if not self.write_fence:
            return form_refusal(record)
        try:
            self.normalised(record)
        except RecipeFormRefused as refused:
            return refused
        return None

    def write_recipe(
        self,
        record: RecipeRecord,
        *,
        route: str | None = None,
        run_warnings: RunWarnings | None = None,
    ) -> RecipeWritten:
        sent_canonical = record.body.get("schema_version") == RECIPE_FORM
        sent_hashes = (record.normal_form_hash, record.replay_key)
        normalised = self.normalised(record)
        record = normalised.record
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        refusal: RecipeRefusal | None = None
        written: RecipeWritten | None = None
        try:
            with self._store.transaction() as tx:
                written = _write_recipe(
                    tx,
                    record,
                    recorded_at=recorded_at,
                    retire_beside_twin=not sent_canonical,
                    sent_hashes=sent_hashes,
                    run_warnings=run_warnings,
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
        # The transaction either returned an outcome or raised, which the branches above
        # re-raise.
        assert written is not None
        if written.created and normalised.skipped:
            logger.warning(
                "Datasets recipe stored unnormalised spec_id=%s content_version=%s reasons=%s "
                "route=%s",
                record.spec_id,
                record.content_version,
                ",".join(normalised.skipped),
                route,
                extra={
                    JSON_FIELDS_ATTR: {
                        "event": _STORED_UNNORMALISED_EVENT,
                        "spec_id": record.spec_id,
                        "content_version": record.content_version,
                        "reason": normalised.skipped[0],
                        "reasons": list(normalised.skipped),
                        "route": route,
                    }
                },
            )
        return written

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
                    rows = tx.fetch_all(_READ_RUN_WARNINGS, (spec_id, content_version))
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
            _run_warnings(row) for row in rows
        ]

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(_READ_RUN_WARNINGS, (spec_id, content_version))
        except Exception as exc:
            failure = (
                f"reading the run warnings of spec_id {spec_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return [_run_warnings(row) for row in rows]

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
        # A top-step summary runs to 4 MiB of JSON (`SUMMARY_MAX_BYTES` of the client
        # contract's `analysis_summary`), so a lean read drops it in the database and neither
        # sends nor parses it.
        body = "body" if summary else "body - 'summary' AS body"
        # The pair's recipe hashes ride in the same read. A body whose hashes differ from its
        # pair is distinguished without another round trip.
        held = (
            "(SELECT {column} FROM datasets.frame_recipe AS recipe "
            "WHERE recipe.subject_id = answer.subject_id "
            "AND recipe.content_version = answer.content_version) AS recipe_{column}"
        )
        row = self._fetch_one(
            f"SELECT subject_id, content_version, {body}, facts_basis, recorded_at, "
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
            facts_basis=cast("Mapping[str, object] | None", row.get("facts_basis")),
            recorded_at=cast(datetime, row["recorded_at"]),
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
                    "(request_key, subject_id, content_version, body, facts_basis, recorded_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (request_key) DO UPDATE SET "
                    "subject_id = EXCLUDED.subject_id, "
                    "content_version = EXCLUDED.content_version, "
                    "body = EXCLUDED.body, facts_basis = EXCLUDED.facts_basis, "
                    "recorded_at = EXCLUDED.recorded_at",
                    (
                        record.request_key,
                        record.spec_id,
                        record.content_version,
                        dict(record.body),
                        None if record.facts_basis is None else dict(record.facts_basis),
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


_PAIR_RUN_WARNINGS = (
    "SELECT policy_key, overlapping_reporters, summed_reporters, warnings, "
    "reporting_organisation_count, reporting_organisation_count_of, recorded_at "
    "FROM datasets.frame_run_warning "
    "WHERE subject_id = %s AND content_version = %s "
)

_READ_RUN_WARNINGS = f"{_PAIR_RUN_WARNINGS}ORDER BY recorded_at, policy_key"
"""Every run warning row of one pair, oldest `recorded_at` first, then by `policy_key`. The
table's key leads with the pair, so the read touches the pair's rows alone."""

_LOCK_RUN_WARNINGS = f"{_PAIR_RUN_WARNINGS}ORDER BY policy_key FOR UPDATE"
"""Every run warning row of one pair, locked until the transaction ends. A write changes a row's
`recorded_at` and never its `policy_key`, so every run locks the rows in one order and no two wait
for each other."""


def _run_warnings(row: Mapping[str, object]) -> RunWarnings:
    """A `_READ_RUN_WARNINGS` row as `RunWarnings`."""
    return RunWarnings(
        policy_key=cast(str, row["policy_key"]),
        overlapping_reporters=frozenset(cast(list[str], row["overlapping_reporters"])),
        summed_reporters=_stored_sets(row["summed_reporters"]),
        warnings=_read_warnings(
            cast(list[Mapping[str, object]], row["warnings"]),
            count=cast("int | None", row["reporting_organisation_count"]),
            count_of=cast("str | None", row["reporting_organisation_count_of"]),
        ),
    )


_DIVERGENCE_CONSTRAINT_IDS = {
    "normal_form_hash": "recipe_requires_matching_normal_form_hash",
    "replay_key": "recipe_requires_matching_replay_key",
}


def classify_recipe_store_exception(exc: BaseException) -> ProblemSpec | None:
    return classify_datasets_refusal(exc) if isinstance(exc, RecipeRefusal) else None
