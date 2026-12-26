from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import pg8000.exceptions
from dfo_frame_grammar.grammar import DeflationBasis

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass, Reservation
from dfo_apis.datasets.analysis.recipes.forms import (
    FROZEN_MARK,
    LEGACY_KIND_COLUMN,
    RECIPE_FORM,
    RENDERING_SHARED,
    recipe_hashes,
)
from dfo_apis.datasets.analysis.recipes.normal_form import Plan, RecipeSkip, form_of
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    Replayable,
    Settleable,
    replay_verdict,
)
from dfo_apis.datasets.analysis.recipes.root_options import UNREADABLE_BODY
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisTooLarge,
    FrameUnavailable,
    RecipeFrozen,
    RecipeNotMigrated,
)
from dfo_apis.datasets.runtime.config import frame1_decode_fitting
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.maintenance.frame1_backfill import configured_job_budget, job_budget_bytes
from dfo_apis.maintenance.recipes.golden import CaseOutcome, record_case
from dfo_apis.maintenance.recipes.replay import ReplayOutcome, StoredRootSource, replay_recipe
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.errors import DatasetStoreError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

if TYPE_CHECKING:
    from dfo_apis.presentation.store.revisions import DrawnCards


def stored_recipe_pairs(store: DatasetStore) -> list[tuple[str, str]]:
    """`(spec_id, content_version)` of every frame with a recipe, oldest recipe first."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "ORDER BY recorded_at, subject_id, content_version"
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _replay_source(
    store: DatasetStore, *, artifact_store: ArtifactStore, now: Clock, frame1_max_bytes: int
) -> StoredRootSource:
    return StoredRootSource(
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        artifact_store=artifact_store,
        recipes=LiveRecipeStore(store=store),
        now=now,
        frame1_max_bytes=frame1_max_bytes,
    )


def _frame_permit(budget: int) -> Callable[[], Reservation]:
    """The reservation a maintenance run has in each phase of one recipe that loads frames,
    reading and writing no record under it (`recipe_replay.replay_recipe`,
    `recipe_golden.record_case`): the whole of a ledger of the task's that admits one
    holder, `budget` bytes (`job_budget_bytes`, `pricing.serial`). The task replays one
    recipe at a time, so the reservation never waits and bounds no memory: the task has one
    recipe's frames at a time because it is serial."""
    ledger = ByteLedger.single(budget)

    def permit() -> Reservation:
        price = pricing.serial(ledger)
        reservation = ledger.reserve(price.bytes, caller=CallerClass.outside, timeout=None)
        if reservation is None:
            raise RuntimeError("a wait with no timeout ended with no reservation")
        reservation.kind = price.kind.value
        return reservation

    return permit


def run_diff_recipes(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    report: TextIO,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> int:
    """Replay every stored recipe, one at a time, each inside `_frame_permit` of `budget_bytes`
    (`job_budget_bytes` unless given), its frame1 reads bounded by the largest document whose
    decode fits it (`config.frame1_decode_fitting`), write each one that is not equal to
    `report` and emit the count of each outcome (`equal`, `differs`, `roots_unreadable`,
    `over_ceiling`, `over_job_budget`, `frame_unreadable`, `unavailable`). Return how many
    differ or could not be computed now (`unavailable`), the line's severity `ERROR` when any
    did, since a run that compared nothing for want of a store proves nothing, else `WARNING`
    when any recipe is past the job budget, which no rerun changes."""
    counts = {family: dict.fromkeys(ReplayOutcome, 0) for family in ("compare", "sum_of", "other")}
    relocated = dict.fromkeys(ReplayOutcome, 0)
    budget = job_budget_bytes() if budget_bytes is None else budget_bytes
    frame1_max_bytes = frame1_decode_fitting(budget)
    permit = _frame_permit(budget)
    recipes = LiveRecipeStore(store=store)
    for spec_id, content_version in stored_recipe_pairs(store):
        record = recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        if record is None:
            continue
        replay = replay_recipe(
            spec_id=spec_id,
            content_version=content_version,
            recipe=record.body,
            source=_replay_source(
                store, artifact_store=artifact_store, now=now, frame1_max_bytes=frame1_max_bytes
            ),
            permit=permit,
            budget_bytes=budget,
        )
        counts[replay.family][replay.outcome] += 1
        relocated[replay.outcome] += replay.read_options_roots > 0
        if replay.outcome is not ReplayOutcome.EQUAL:
            report.write(json.dumps(replay.as_json(), sort_keys=True) + "\n")
    totals = {outcome: sum(by[outcome] for by in counts.values()) for outcome in ReplayOutcome}
    failures = totals[ReplayOutcome.DIFFERS] + totals[ReplayOutcome.UNAVAILABLE]
    if failures:
        severity = "ERROR"
    elif totals[ReplayOutcome.OVER_JOB_BUDGET]:
        severity = "WARNING"
    else:
        severity = "INFO"
    emit(
        "datasets_recipes_diffed",
        severity=severity,
        **{outcome.value: count for outcome, count in totals.items()},
        families={
            family: {outcome.value: count for outcome, count in by.items()}
            for family, by in counts.items()
        },
        read_options_recipes={outcome.value: count for outcome, count in relocated.items()},
    )
    return failures


def diff_recipes(report: Path) -> int:
    budget = configured_job_budget("diff-recipes")
    if budget is None:
        return 1
    with report.open("w", encoding="utf-8") as sink:
        return run_over_artifacts(
            "diff-recipes", partial(run_diff_recipes, report=sink, budget_bytes=budget)
        )


def run_record_recipe_golden(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    out: Path,
    limit: int,
    max_bytes: int,
    origin: str,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> None:
    """Write up to `limit` readable recipes with their frames under `out`, one case each,
    labelled `origin`, one at a time, each inside `_frame_permit` of `budget_bytes`
    (`job_budget_bytes` unless given), its frame1 reads bounded as `run_diff_recipes` bounds
    them."""
    outcomes = dict.fromkeys(CaseOutcome, 0)
    budget = job_budget_bytes() if budget_bytes is None else budget_bytes
    frame1_max_bytes = frame1_decode_fitting(budget)
    permit = _frame_permit(budget)
    for spec_id, content_version in stored_recipe_pairs(store):
        if outcomes[CaseOutcome.WRITTEN] >= limit:
            break
        try:
            outcome = record_case(
                spec_id=spec_id,
                content_version=content_version,
                source=_replay_source(
                    store, artifact_store=artifact_store, now=now, frame1_max_bytes=frame1_max_bytes
                ),
                out=out / f"{spec_id}-{content_version}",
                origin=origin,
                max_bytes=max_bytes,
                permit=permit,
            )
        except (FrameUnavailable, RecipeFrozen, RecipeNotMigrated):
            # A root it cannot read, or a recipe whose verdict refuses a run storing nothing.
            outcome = CaseOutcome.NOT_HELD
        except (AnalysisTooLarge, OverCeilingError) as bounded:
            emit(
                "datasets_recipe_golden_skipped",
                spec_id=spec_id,
                content_version=content_version,
                ceiling_kind=bounded.ceiling_kind,
            )
            outcome = CaseOutcome.OVER_CEILING
        outcomes[outcome] += 1
    written = outcomes.pop(CaseOutcome.WRITTEN)
    emit(
        "datasets_recipe_golden_recorded",
        written=written,
        skipped=sum(outcomes.values()),
        skipped_by={outcome.value: count for outcome, count in outcomes.items()},
    )


def record_recipe_golden(out: Path, limit: int, max_bytes: int, origin: str) -> int:
    budget = configured_job_budget("record-recipe-golden")
    if budget is None:
        return 1
    return run_over_artifacts(
        "record-recipe-golden",
        partial(
            run_record_recipe_golden,
            out=out,
            limit=limit,
            max_bytes=max_bytes,
            origin=origin,
            budget_bytes=budget,
        ),
    )


# What settles each skip, named on its line.
SETTLES: Mapping[RecipeSkip, str] = {
    RecipeSkip.UNREPRODUCIBLE: "correct the row's hashes or body by hand",
    RecipeSkip.COUNT_UNRECORDED: "pass --shared SPEC_ID@CONTENT_VERSION=true|false",
    RecipeSkip.ROOT_UNRESOLVED: (
        "record each unresolved root version's coverage, or rewrite its options by hand"
    ),
    RecipeSkip.SCOPE_UNVERIFIED: "pass --accept SPEC_ID@CONTENT_VERSION",
    RecipeSkip.ANCHOR_UNDETERMINED: "correct the tree's rolling predicates by hand",
    RecipeSkip.BASIS_UNDETERMINED: (
        "pass --basis SPEC_ID@CONTENT_VERSION:PIN=BASIS for each pin, one of its "
        "candidate_bases, or SPEC_ID@CONTENT_VERSION=BASIS when one basis fits every pin"
    ),
    RecipeSkip.FORM_UNREACHED: "bring the recipe to the canonical form by hand",
    RecipeSkip.OVER_SIZE: "shorten the recipe by hand to fit MAX_RECIPE_BYTES once rewritten",
    RecipeSkip.REPLAY_KEY_HELD: "release the key from this row or the holder, then run again",
    RecipeSkip.ROLLING_ENTRY_INVALID: "correct the tree's rolling entries by hand",
}


class FlagRefusal(StrEnum):
    """Why `normalise-recipes` refuses a `--basis`, `--shared` or `--accept` before it writes."""

    # The pair has no recipe at schema version 1.
    PAIR_NOT_HELD = "pair_not_held"
    # The flag identifies the pair, or one pin, more than once, or a `--basis` names the pair both
    # whole and by pin.
    PAIR_REPEATED = "pair_repeated"
    # The `--basis` names a pin the pair's recipe does not list (`_pin_names`).
    PIN_NOT_HELD = "pin_not_held"
    # The pair's recipe is no recipe the rewrite reads, so no flag settles it.
    RECIPE_UNREADABLE = "recipe_unreadable"
    # The pair's pins lack no basis the run cannot give from their roots.
    BASIS_UNNEEDED = "basis_unneeded"
    # The basis given is none of the pin's candidates (`_UndeterminedPin.candidates`), or for
    # the pair-wide form, of every undetermined pin's.
    BASIS_NOT_CANDIDATE = "basis_not_candidate"
    # The pair's row is no `count_unrecorded` row, so the run judges its copies itself.
    SHARED_UNNEEDED = "shared_unneeded"
    # The run brings the pair's row to the canonical form, so `--accept` does not leave any row to mark.
    ROW_NORMALISED = "row_normalised"
    # `--survey` reads and writes nothing, so an `--accept` beside it marks no row.
    SURVEY_READS = "survey_reads"


def kind_roots(recipe: Mapping[str, Any]) -> int:
    """How many of `recipe`'s roots name `LEGACY_KIND_COLUMN` among their `options.columns`."""
    return sum(
        LEGACY_KIND_COLUMN in ((root.get("options") or {}).get("columns") or ())
        for root in recipe["roots"]
    )


_PRESENTATION_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
"""What reading the Presentation database raises when it cannot answer: a connection the pool
cannot give (`DatasetStoreError`), a query the database refuses (`pg8000.exceptions.Error`), or
a socket that fails (`OSError`)."""


def drawing_cards(
    presentation: DatasetStore, plans: Sequence[Plan]
) -> tuple[dict[str, DrawnCards], str | None]:
    """The cards drawing each row the run would write with a root marked shared, by pair
    (`dfo_apis.presentation.store.revisions.count_drawing_cards`), read before the run's transaction opens
    so a Presentation failure never follows a commit, and `None`. When the Presentation
    database cannot answer, every such row with no cards counted and the class of the failure,
    so the summary still counts the frozen rows and states their cards unknown."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.revisions import DrawnCards as Drawn
    from dfo_apis.presentation.store.revisions import count_drawing_cards

    drawn: dict[str, DrawnCards] = {}
    for plan in plans:
        if plan.upgraded is None or not _holds_shared_root(plan.upgraded):
            continue
        try:
            drawn[plan.pair] = count_drawing_cards(
                presentation, spec_id=plan.spec_id, content_version=plan.content_version
            )
        except _PRESENTATION_FAILURES as exc:
            # The run writes nothing in Presentation, so its counts are reported unknown.
            return {
                plan.pair: Drawn(heads=0, revisions=0)
                for plan in plans
                if plan.upgraded is not None and _holds_shared_root(plan.upgraded)
            }, type(exc).__name__
    return drawn, None


@dataclass(frozen=True)
class Draws:
    """What draws one frame: `card_heads`, the components whose head revision draws it
    (`dfo_apis.presentation.store.revisions.count_drawing_cards`), and `share_slots`, the slots of live
    shares' latest revisions naming it (`dfo_apis.presentation.store.shares.live_share_frames`)."""

    card_heads: int
    share_slots: int


def draws_of_accepts(
    presentation: DatasetStore, accepts: Sequence[str]
) -> tuple[dict[str, Draws] | None, str | None]:
    """The card heads and live share slots drawing each pair `accepts` names, by pair, read
    before the run's transaction opens so a Presentation failure never follows a commit, and
    `None`. An acceptance ends every later analysis on those cards, so the run reports them.
    `None` and the class of the failure when Presentation cannot answer. Empty when nothing is
    accepted, which reads nothing."""
    if not accepts:
        return {}, None
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.revisions import count_drawing_cards
    from dfo_apis.presentation.store.shares import live_share_frames

    try:
        with presentation.transaction() as tx:
            slots = Counter(
                f"{slot.spec_id}@{slot.content_version}" for slot in live_share_frames(tx)
            )
        draws: dict[str, Draws] = {}
        for pair in accepts:
            spec_id, _, content_version = pair.partition("@")
            cards = count_drawing_cards(
                presentation, spec_id=spec_id, content_version=content_version
            )
            draws[pair] = Draws(card_heads=cards.heads, share_slots=slots[pair])
    except _PRESENTATION_FAILURES as exc:
        # The run writes nothing in Presentation, so its counts are reported unknown.
        return None, type(exc).__name__
    return draws, None


def accepted_totals(
    skips: Sequence[_Skip], draws: Mapping[str, Draws] | None
) -> dict[str, int | None]:
    """The summary's `accepted_card_heads` and `accepted_share_slots`: the card heads and live
    share slots drawing the rows this run marked, each `None` when Presentation could not say."""
    marked = [skip.plan.pair for skip in skips if skip.written is not None]
    if draws is None:
        return {"accepted_card_heads": None, "accepted_share_slots": None}
    return {
        "accepted_card_heads": sum(draws[pair].card_heads for pair in marked),
        "accepted_share_slots": sum(draws[pair].share_slots for pair in marked),
    }


def _repeated(flags: Sequence[tuple[str, object]]) -> set[str]:
    """The pairs `flags` name more than once."""
    seen: set[str] = set()
    repeated: set[str] = set()
    for pair, _ in flags:
        (repeated if pair in seen else seen).add(pair)
    return repeated


def bases_refused(
    bases: Sequence[tuple[str, str | None, DeflationBasis]], plans: Sequence[Plan]
) -> list[dict[str, str]]:
    """Each `--basis` the run refuses, with its `FlagRefusal`: one naming a pin or a pair more
    than once, or a pair both whole and by pin; a pair that has no recipe at schema version
    1, or one the rewrite cannot read; a pin absent from its recipe; one that settles no pin;
    and one that is none of a pin's candidates, or for the pair-wide form, of every pin's
    its roots cannot settle."""
    by_pair = {plan.pair: plan for plan in plans}
    keys = [(pair, pin) for pair, pin, _ in bases]
    whole = {pair for pair, pin in keys if pin is None}
    named = {pair for pair, pin in keys if pin is not None}
    repeated = {key for key in keys if keys.count(key) > 1} | {
        key for key in keys if key[0] in whole & named
    }
    refused: list[dict[str, str]] = []
    for pair, pin, basis in bases:
        plan = by_pair.get(pair)
        found = None if plan is None else plan.found
        if (pair, pin) in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif plan is None:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif found is None:
            reason = FlagRefusal.RECIPE_UNREADABLE
        elif pin is not None and pin not in found.pins:
            reason = FlagRefusal.PIN_NOT_HELD
        elif (pin is not None and pin in found.applied) or (pin is None and found.wide_used):
            continue
        elif (pin is None and found.undetermined) or any(
            left.pin == pin for left in found.undetermined
        ):
            reason = FlagRefusal.BASIS_NOT_CANDIDATE
        else:
            reason = FlagRefusal.BASIS_UNNEEDED
        refused.append(
            {"pair": pair, **({} if pin is None else {"pin": pin}), "basis": basis}
            | {"reason": reason.value}
        )
    return refused


def shared_refused(
    shared: Sequence[tuple[str, bool]], plans: Sequence[Plan]
) -> list[dict[str, str | bool]]:
    """Each `--shared` the run refuses, with its `FlagRefusal`: one naming a pair more than
    once, a pair that has no recipe at schema version 1 or one the rewrite cannot read, and
    one whose row is no `count_unrecorded` row."""
    by_pair = {plan.pair: plan for plan in plans}
    repeated = _repeated(shared)
    refused: list[dict[str, str | bool]] = []
    for pair, value in shared:
        plan = by_pair.get(pair)
        if pair in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif plan is None:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif plan.found is None:
            reason = FlagRefusal.RECIPE_UNREADABLE
        elif not plan.shared_used:
            reason = FlagRefusal.SHARED_UNNEEDED
        else:
            continue
        refused.append({"pair": pair, "shared": value, "reason": reason.value})
    return refused


class AcceptRefused(Exception):
    """`run_normalise_recipes` refused an `--accept` before it wrote, on its
    `datasets_recipes_normalise_refused` line: the task exits 2."""


def accepts_refused(accepts: Sequence[str], plans: Sequence[Plan]) -> list[dict[str, str]]:
    """Each `--accept` the run refuses before its transaction, with its `FlagRefusal`: one
    naming a pair more than once, and a pair that has no recipe at schema version 1. One whose
    row the run writes is refused once the write set is settled (`AcceptsRefused`), since a
    row the run plans to write may still be left, as `replay_key_held`, and a pair whose stored
    recipe is no JSON object, which has no body to mark."""
    held = {plan.pair: plan for plan in plans}
    repeated = _repeated([(pair, None) for pair in accepts])
    refused: list[dict[str, str]] = []
    for pair in accepts:
        if pair in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif pair not in held:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif not isinstance(held[pair].stored, Mapping):
            reason = FlagRefusal.RECIPE_UNREADABLE
        else:
            continue
        refused.append({"pair": pair, "reason": reason.value})
    return refused


class AcceptsRefused(Exception):
    """An `--accept` names a row the run's transaction wrote at `RECIPE_FORM`, which does not leave a
    row to mark (`FlagRefusal.ROW_NORMALISED`): the transaction rolls back whole, including each
    such `--accept` as `accepts_refused` lists one."""

    def __init__(self, refused: list[dict[str, str]]) -> None:
        super().__init__("row_normalised")
        self.refused = refused


@dataclass(frozen=True)
class _Skip:
    """A row the run leaves at schema version 1, its reasons in `RecipeSkip` order, the holder
    of the key it would take, and `written`, the mark the run wrote on it for an `--accept`
    (`recipe_store.FROZEN_MARK`), else `None`."""

    plan: Plan
    reasons: tuple[RecipeSkip, ...]
    holder: str | None = None
    written: str | None = None

    @property
    def body(self) -> Mapping[str, Any]:
        """The row's recipe as the run leaves it, the mark it wrote included."""
        body = self.plan.stored
        return body if self.written is None else {**body, FROZEN_MARK: self.written}

    @property
    def accepted(self) -> str | None:
        """The owner's mark the row has as the run leaves it, written by this run or an
        earlier one, else `None`. A mark that is no string leaves the body unreadable, and a
        body that is no JSON object has no mark."""
        body = self.body
        if not isinstance(body, Mapping):
            return None
        mark = body.get(FROZEN_MARK)
        return mark if isinstance(mark, str) else None

    @property
    def verdict(self) -> Settleable | Frozen:
        """The verdict of the row as the run leaves it (`replay_verdict.replay_verdict`), the
        mark it wrote included. A row left at version 1 is never `Replayable`."""
        verdict = replay_verdict(self.body)
        assert not isinstance(verdict, Replayable)
        return verdict


@dataclass(frozen=True)
class _Swept:
    """What one transaction of the run did: each row it wrote, with whether it retired it, and
    each row it left, both in table order."""

    written: list[tuple[Plan, bool]]
    skips: list[_Skip]


class RolledBack(Exception):
    """A dry run's transaction, rolled back once it has swept, including what it did."""

    def __init__(self, swept: _Swept) -> None:
        super().__init__("dry run")
        self.swept = swept


@dataclass(frozen=True)
class Run:
    """The id and start of one run of `normalise-recipes` or `rekey-left-out-recipes`, which
    each pre-image it writes includes."""

    run_id: str
    run_at: datetime


class SweptElsewhere(Exception):
    """A row the run planned is not the one it read when the run locks it: it is missing,
    `normalise-recipes` finds it at schema version 2, or `rekey-left-out-recipes` finds another
    body. Another run or a request wrote it."""

    def __init__(self, pair: str) -> None:
        super().__init__(pair)
        self.pair = pair


def in_passes[T, B](items: Sequence[T], attempt: Callable[[T], B | None]) -> list[tuple[T, B]]:
    """Call `attempt` on each of `items`, in order, and again on each it returned a blocker for,
    pass after pass while a pass settles at least one item, and return each item still blocked
    when a pass settles none, with the blocker its last attempt returned.

    A row waiting on a replay key assigned to another row of the same task settles once that row moves
    off the key, whichever of the two comes first in `items`. Rows that wait on each other in a
    cycle never settle, and each is returned with the row it waits on."""
    waiting = list(items)
    while True:
        blocked = [(item, blocker) for item in waiting if (blocker := attempt(item)) is not None]
        if len(blocked) == len(waiting):
            return blocked
        waiting = [item for item, _ in blocked]


@dataclass(frozen=True)
class _SweepTables:
    """The recipe table a run writes and the table its pre-images go to."""

    recipes: str
    preimages: str


STORED = _SweepTables(recipes="datasets.frame_recipe", preimages="datasets.frame_recipe_preimage")
"""The tables a real run writes."""


_DRY = _SweepTables(recipes="sweep_frame_recipe", preimages="sweep_frame_recipe_preimage")
"""The temporary tables a dry run writes, which `dry_copy` creates."""


_RECIPE_ROW = (
    "subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at, superseded_at"
)


def dry_copy(tx: Transaction, plans: Sequence[Plan], *, accepts: frozenset[str]) -> _SweepTables:
    """Create `_DRY`'s temporary tables in `tx`, with the recipe table's primary key and partial
    unique index on live replay keys, copy into them every row a run of `plans` marking the
    rows `accepts` names reads, and return them.

    A run reads the row of each plan it would write or mark and the live holder of each replay
    key it would give, and moves keys only onto keys of that set, so the copy answers every statement
    of the run as the stored table would when the copy was taken. Plain reads do not take any row
    locks, so a dry run has none on `datasets.frame_recipe` and does not keep any recipe write
    waiting. The tables are dropped when the dry run's transaction rolls back.
    """
    tx.execute(
        f"CREATE TEMPORARY TABLE {_DRY.recipes} ("
        "subject_id text NOT NULL, content_version text NOT NULL, "
        "normal_form_hash text NOT NULL, replay_key text NOT NULL, recipe jsonb NOT NULL, "
        "recorded_at timestamptz NOT NULL, superseded_at timestamptz, "
        "PRIMARY KEY (subject_id, content_version))",
        (),
    )
    tx.execute(
        f"CREATE UNIQUE INDEX {_DRY.recipes}_replay_key_idx "
        f"ON {_DRY.recipes} (replay_key) WHERE superseded_at IS NULL",
        (),
    )
    tx.execute(
        f"CREATE TEMPORARY TABLE {_DRY.preimages} ("
        "run_id text NOT NULL, run_at timestamptz NOT NULL, subject_id text NOT NULL, "
        "content_version text NOT NULL, schema_version integer, recipe jsonb NOT NULL, "
        "normal_form_hash text NOT NULL, replay_key text NOT NULL, "
        "superseded_at timestamptz, swept_recipe jsonb NOT NULL, "
        "swept_normal_form_hash text NOT NULL, swept_replay_key text NOT NULL, "
        "swept_superseded_at timestamptz, PRIMARY KEY (run_id, subject_id, content_version))",
        (),
    )
    for plan in plans:
        if plan.upgraded is None and plan.pair not in accepts:
            continue
        tx.execute(
            f"INSERT INTO {_DRY.recipes} ({_RECIPE_ROW}) SELECT {_RECIPE_ROW} "
            f"FROM {STORED.recipes} WHERE subject_id = %s AND content_version = %s "
            "ON CONFLICT DO NOTHING",
            (plan.spec_id, plan.content_version),
        )
        if plan.upgraded is not None:
            _copy_holders(tx, _DRY, plan.upgraded["replay_key"])
    return _DRY


def _copy_holders(tx: Transaction, tables: _SweepTables, replay_key: str) -> None:
    """Copy into a dry run's `tables` the live stored row with `replay_key` when the copy
    has no row of its pair, so a row the analysis route stores while the dry run reads is met
    as the real run meets it. A real run's `tables` are the stored ones, and do not need any copy."""
    if tables == STORED:
        return
    tx.execute(
        f"INSERT INTO {tables.recipes} ({_RECIPE_ROW}) SELECT {_RECIPE_ROW} "
        f"FROM {STORED.recipes} WHERE replay_key = %s AND superseded_at IS NULL "
        "ON CONFLICT DO NOTHING",
        (replay_key,),
    )


def upgrade_rows(
    tx: Transaction,
    plans: Sequence[Plan],
    *,
    accepts: frozenset[str],
    run: Run,
    now: Clock,
    tables: _SweepTables,
) -> _Swept:
    """Write each planned row that has no skip reason in `tables` through `tx`, as
    `run_normalise_recipes` describes, with its pre-image under `run` (`write_upgrade`), write
    the owner's mark on each row `accepts` names that it leaves, with its pre-image too
    (`_accepted`), and return what it wrote and left.

    Raises:
        SweptElsewhere: A row it would write or mark has a schema version other than 1.
        AcceptsRefused: `accepts` names a row it wrote.
    """
    order = {plan.pair: index for index, plan in enumerate(plans)}
    skips = [_Skip(plan, plan.reasons) for plan in plans if plan.upgraded is None]
    pending = [plan for plan in plans if plan.upgraded is not None]
    live: dict[str, bool] = {}
    for plan in pending:
        # The lock has the row against a second run until this transaction ends.
        row = tx.fetch_one(
            f"SELECT recipe, superseded_at FROM {tables.recipes} "
            "WHERE subject_id = %s AND content_version = %s FOR UPDATE",
            (plan.spec_id, plan.content_version),
        )
        if row is None or form_of(row["recipe"]) == RECIPE_FORM:
            raise SweptElsewhere(plan.pair)
        live[plan.pair] = row["superseded_at"] is None
    written: list[tuple[Plan, bool]] = []
    remaining = {plan.pair for plan in pending}

    def upgrade(plan: Plan) -> str | None:
        upgraded = cast(dict[str, Any], plan.upgraded)
        _copy_holders(tx, tables, upgraded["replay_key"])
        # The replay key's unique index covers live rows alone, so a superseded row claims no
        # key and is written beside any holder.
        held = (
            tx.fetch_one(
                "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
                f"FROM {tables.recipes} WHERE replay_key = %s AND superseded_at IS NULL "
                "AND NOT (subject_id = %s AND content_version = %s)",
                (upgraded["replay_key"], plan.spec_id, plan.content_version),
            )
            if live[plan.pair]
            else None
        )
        holder = None if held is None else f"{held['subject_id']}@{held['content_version']}"
        if held is not None and not is_current_twin(held, upgraded) and holder in remaining:
            # An unswept row has the key. It may move off it later in this pass.
            return holder
        remaining.discard(plan.pair)
        if held is None or is_current_twin(held, upgraded):
            taker = write_upgrade(
                tx, plan, superseding=held is not None, run=run, now=now, tables=tables
            )
            if taker is None:
                written.append((plan, held is not None))
            else:
                # A live row the route wrote after the holder check took the key first.
                skips.append(_Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=taker.holder))
        else:
            skips.append(_Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=holder))
        return None

    skips.extend(
        _Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=holder)
        for plan, holder in in_passes(pending, upgrade)
    )
    written.sort(key=lambda item: order[item[0].pair])
    # The accepts are judged once the write set is settled, so a row the run planned to write
    # but left, as `replay_key_held`, takes its mark.
    if normalised := [
        {"pair": plan.pair, "reason": FlagRefusal.ROW_NORMALISED.value}
        for plan, _ in written
        if plan.pair in accepts
    ]:
        raise AcceptsRefused(normalised)
    skips = [
        _accepted(tx, skip, run=run, tables=tables) if skip.plan.pair in accepts else skip
        for skip in skips
    ]
    skips.sort(key=lambda skip: order[skip.plan.pair])
    return _Swept(written=written, skips=skips)


def _accepted(tx: Transaction, skip: _Skip, *, run: Run, tables: _SweepTables) -> _Skip:
    """Write the owner's mark (`recipe_store.FROZEN_MARK`) on `skip`'s row, which the run
    leaves at schema version 1, with its first skip reason, with the row's pre-image under
    `run` (`_write_preimage`), and return the skip with the mark it wrote. The mark is written
    on the row as locked, so the body keeps its other fields, and its hashes and
    `superseded_at` stay, so a restore of the run takes the mark off and leaves the rest.

    Raises:
        SweptElsewhere: The row has a schema version other than 1.
    """
    plan = skip.plan
    pair = (plan.spec_id, plan.content_version)
    row = tx.fetch_one(
        f"SELECT recipe, normal_form_hash, replay_key FROM {tables.recipes} "
        "WHERE subject_id = %s AND content_version = %s FOR UPDATE",
        pair,
    )
    if row is None or form_of(row["recipe"]) == RECIPE_FORM:
        raise SweptElsewhere(plan.pair)
    mark = skip.reasons[0].value
    marked = {**cast(Mapping[str, Any], row["recipe"]), FROZEN_MARK: mark}
    # The mark leaves the replay key as it is, so no unique index can refuse it and the
    # savepoint only keeps the row and its pre-image together.
    tx.execute("SAVEPOINT recipe_upgrade", ())
    _write_preimage(
        tx,
        run=run,
        pair=pair,
        stated=form_of(row["recipe"]),
        swept=(marked, row["normal_form_hash"], row["replay_key"]),
        retired_at=None,
        tables=tables,
    )
    tx.execute(
        f"UPDATE {tables.recipes} SET recipe = %s WHERE subject_id = %s AND content_version = %s",
        (marked, *pair),
    )
    tx.execute("RELEASE SAVEPOINT recipe_upgrade", ())
    return replace(skip, written=mark)


def is_current_twin(held: Mapping[str, Any], upgraded: Mapping[str, Any]) -> bool:
    """Whether the live row `held` is a schema version 2 row of the recipe `upgraded`: its body
    states `RECIPE_FORM` and gives its hashes, which are `upgraded`'s."""
    body = held["recipe"]
    if form_of(body) != RECIPE_FORM:
        return False
    hashes = (held["normal_form_hash"], held["replay_key"])
    try:
        return hashes == recipe_hashes(cast(Mapping[str, Any], body)) == recipe_hashes(upgraded)
    except UNREADABLE_BODY:
        return False


UNIQUE_VIOLATION = "23505"
"""The SQLSTATE of a write a unique index refuses."""


@dataclass(frozen=True)
class KeyTaken:
    """A live row took the replay key a write would give its row: `holder`, its
    `spec_id@content_version`, `None` when it does not have the key by the time the run
    reads it."""

    holder: str | None


def write_upgrade(
    tx: Transaction,
    plan: Plan,
    *,
    superseding: bool,
    run: Run,
    now: Clock,
    tables: _SweepTables,
) -> KeyTaken | None:
    """Write `plan`'s upgraded body and hashes on its row, retiring it when `superseding`, with
    the row's pre-image under `run`, and return `None`; or, when a live row has taken its new
    replay key since the run looked, leave `plan`'s row as it was and name that row
    (`KeyTaken`).

    The pre-image (`datasets.frame_recipe_preimage`) copies the row's old body, hashes and
    `superseded_at` in the database, so `restore-recipes` puts back what the row had, and
    records what the rewrite writes, so a restore can tell a row changed since. The route keeps
    writing while the run does, and a row it inserts after the run's holder check, or commits
    while the update waits on it, trips the key's unique index. Both statements run under a
    savepoint, so that refusal rolls back this row and its pre-image alone and the run includes
    on.
    """
    upgraded = cast(dict[str, Any], plan.upgraded)
    retired_at = now() if superseding else None
    pair = (plan.spec_id, plan.content_version)
    _copy_holders(tx, tables, upgraded["replay_key"])
    tx.execute("SAVEPOINT recipe_upgrade", ())
    try:
        _write_preimage(
            tx,
            run=run,
            pair=pair,
            stated=form_of(plan.stored),
            swept=(upgraded, upgraded["normal_form_hash"], upgraded["replay_key"]),
            retired_at=retired_at,
            tables=tables,
        )
        tx.execute(
            f"UPDATE {tables.recipes} "
            "SET normal_form_hash = %s, replay_key = %s, recipe = %s, "
            "superseded_at = COALESCE(superseded_at, %s) "
            "WHERE subject_id = %s AND content_version = %s",
            (
                upgraded["normal_form_hash"],
                upgraded["replay_key"],
                upgraded,
                retired_at,
                *pair,
            ),
        )
    except Exception as exc:
        if extract_sqlstate(exc) != UNIQUE_VIOLATION:
            raise
        tx.execute("ROLLBACK TO SAVEPOINT recipe_upgrade", ())
        taker = tx.fetch_one(
            f"SELECT subject_id, content_version FROM {tables.recipes} "
            "WHERE replay_key = %s AND superseded_at IS NULL "
            "AND NOT (subject_id = %s AND content_version = %s)",
            (upgraded["replay_key"], plan.spec_id, plan.content_version),
        )
        return KeyTaken(
            None if taker is None else f"{taker['subject_id']}@{taker['content_version']}"
        )
    tx.execute("RELEASE SAVEPOINT recipe_upgrade", ())
    return None


def _write_preimage(
    tx: Transaction,
    *,
    run: Run,
    pair: tuple[str, str],
    stated: object,
    swept: tuple[Mapping[str, Any], object, object],
    retired_at: datetime | None,
    tables: _SweepTables,
) -> None:
    """Write the pre-image of `pair`'s row under `run` to `tables.preimages`
    (`datasets.frame_recipe_preimage` on a real run), before the run rewrites it: the
    `schema_version` the old body states (`stated`, null when it states no integer), the row's
    body, hashes and `superseded_at` copied in the database, and what the rewrite writes, `swept` (the body, `normal_form_hash` and `replay_key`) and
    the `superseded_at` it leaves, either the row's stored value or `retired_at`. Every rewrite of a run goes
    through it, so `restore-recipes` puts back each one."""
    body, normal_form_hash, replay_key = swept
    tx.execute(
        f"INSERT INTO {tables.preimages} "
        "(run_id, run_at, subject_id, content_version, schema_version, recipe, "
        "normal_form_hash, replay_key, superseded_at, swept_recipe, swept_normal_form_hash, "
        "swept_replay_key, swept_superseded_at) "
        "SELECT %s, %s, subject_id, content_version, CAST(%s AS integer), recipe, "
        "normal_form_hash, replay_key, superseded_at, %s, %s, %s, "
        "COALESCE(superseded_at, %s) "
        f"FROM {tables.recipes} WHERE subject_id = %s AND content_version = %s",
        (
            run.run_id,
            run.run_at,
            stated if type(stated) is int else None,
            body,
            normal_form_hash,
            replay_key,
            retired_at,
            *pair,
        ),
    )


def emit_skip(skip: _Skip, *, draws: Mapping[str, Draws] | None) -> None:
    """One `datasets_recipe_normalise_skipped` line for `skip`, naming for a row this run marked
    the card heads and live share slots drawing it (`draws`, `None` when unknown)."""
    plan, found = skip.plan, skip.plan.found
    undetermined = () if found is None else found.undetermined
    detail: dict[str, Any] = {}
    if plan.upgraded is not None:
        detail["replay_key"] = plan.upgraded["replay_key"]
    if skip.holder is not None:
        detail["holder"] = skip.holder
    if plan.error is not None:
        detail["error"] = plan.error
    if plan.at is not None:
        detail["at"] = plan.at
    if found is not None and found.unresolved:
        detail["unresolved_roots"] = [
            {"root": root, "cause": cause.value} for root, cause in found.unresolved
        ]
    if found is not None and found.anchor_cause is not None:
        detail["anchor_cause"] = found.anchor_cause.value
    if undetermined:
        detail["pins"] = [
            {
                "pin": pin.pin,
                "roots": [f"{root}@{version}" for root, version in pin.roots],
                "unread_roots": [
                    {"root": f"{root}@{version}", "cause": cause.value}
                    for (root, version), cause in pin.unread
                ],
                "cause": pin.cause.value,
                "candidate_bases": sorted(pin.candidates),
            }
            for pin in undetermined
        ]
    if plan.faults:
        detail["faults"] = [fault.value for fault in plan.faults]
    if found is not None and found.unverified:
        detail["unverified_scopes"] = list(found.unverified)
    verdict = skip.verdict
    if isinstance(verdict, Frozen):
        detail["frozen"] = verdict.reason.value
    # The mark the row has, whichever rule its verdict follows, as the summary counts it.
    if skip.accepted is not None:
        detail["accepted"] = skip.accepted
    if skip.written is not None:
        drawing = None if draws is None else draws[skip.plan.pair]
        detail["card_heads"] = None if drawing is None else drawing.card_heads
        detail["share_slots"] = None if drawing is None else drawing.share_slots
    emit(
        "datasets_recipe_normalise_skipped",
        severity="WARNING",
        spec_id=plan.spec_id,
        content_version=plan.content_version,
        reason=skip.reasons[0].value,
        reasons=[reason.value for reason in skip.reasons],
        settle=SETTLES[skip.reasons[0]],
        verdict="settleable" if isinstance(verdict, Settleable) else "frozen",
        **detail,
    )


def _holds_shared_root(recipe: Mapping[str, Any]) -> bool:
    """Whether a root of `recipe` is marked `RENDERING_SHARED` true, which data-mcp's replay
    refuses, so the card drawing its frame stops refreshing."""
    return any(root.get(RENDERING_SHARED) is True for root in recipe["roots"])
