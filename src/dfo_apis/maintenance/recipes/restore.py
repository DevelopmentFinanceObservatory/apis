from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from enum import StrEnum
from functools import cache, partial
from typing import Any, cast, get_args
from uuid import uuid4

from dfo_frame_grammar.grammar import DeflationBasis

from dfo_analysis_engine.spec.recipe import left_out_coverage, replay_key, root_identity
from dfo_apis.datasets.analysis.recipes.forms import RECIPE_FORM, recipe_hashes
from dfo_apis.datasets.analysis.recipes.normal_form import (
    Normalised,
    Plan,
    RecipeSkip,
    form_of,
    holds_copied_root,
    planned,
    raw_single_variable,
    rolling_entry_invalid,
    root_deflation_bases,
    root_role_columns,
    scope_fixed_point,
)
from dfo_apis.datasets.analysis.recipes.replay_verdict import Settleable
from dfo_apis.datasets.analysis.recipes.root_options import UNREADABLE_BODY
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.maintenance.recipes.upgrades import (
    SETTLES,
    STORED,
    UNIQUE_VIOLATION,
    AcceptRefused,
    AcceptsRefused,
    Draws,
    FlagRefusal,
    KeyTaken,
    RolledBack,
    Run,
    SweptElsewhere,
    accepted_totals,
    accepts_refused,
    bases_refused,
    drawing_cards,
    draws_of_accepts,
    dry_copy,
    emit_skip,
    in_passes,
    is_current_twin,
    kind_roots,
    shared_refused,
    upgrade_rows,
    write_upgrade,
)
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate


def run_normalise_recipes(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    runner_since: datetime,
    dry_run: bool = False,
    allow_moved_periods: bool = False,
    bases: Sequence[tuple[str, str | None, DeflationBasis]] = (),
    shared: Sequence[tuple[str, bool]] = (),
    accepts: Sequence[str] = (),
    now: Clock = utc_now,
) -> int:
    """Bring stored recipes at schema version 1 to `RECIPE_FORM` in one Datasets transaction.

    Returns how many rows left at version 1 an operator can still settle. A dry run runs the same
    statements over a temporary copy and rolls back, so it locks no stored row and its lines are the
    real run's. Each rewrite keeps a pre-image under `run_id` for `run_restore_recipes`.

    Raises:
        AcceptRefused: An `--accept` names no version 1 row, a pair twice, or a row the run wrote.
            Nothing is written.
    """
    form = json.dumps(RECIPE_FORM)
    with datasets.transaction() as tx:
        counted = tx.fetch_one(
            "SELECT count(*) AS current FROM datasets.frame_recipe "
            "WHERE recipe -> 'schema_version' = %s::jsonb",
            (form,),
        )
        unswept = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe, "
            "recorded_at FROM datasets.frame_recipe "
            "WHERE (recipe -> 'schema_version' = %s::jsonb) IS NOT TRUE "
            "ORDER BY recorded_at, subject_id, content_version",
            (form,),
        )
    current = cast(int, cast(Mapping[str, Any], counted)["current"])
    snapshots = LiveSnapshotReader(store=datasets, facts_stamp=EVERY_FACTS_ROW)
    root_bases = cache(partial(root_deflation_bases, snapshots))
    root_roles = cache(partial(root_role_columns, snapshots))
    raw_single = cache(partial(raw_single_variable, snapshots))
    scope_verified = cache(partial(scope_fixed_point, LiveSpecReader(store=datasets)))
    given: dict[str, dict[str | None, DeflationBasis]] = {}
    for pair, pin, basis in bases:
        given.setdefault(pair, {})[pin] = basis
    marks = dict(shared)
    plans = [
        rolling_entry_invalid(row)
        or planned(
            row,
            runner_since=runner_since,
            root_bases=root_bases,
            root_roles=root_roles,
            raw_single=raw_single,
            scope_verified=scope_verified,
            bases=given.get(f"{row['subject_id']}@{row['content_version']}"),
            shared=marks.get(f"{row['subject_id']}@{row['content_version']}"),
        )
        for row in unswept
    ]
    refused = {
        key: value
        for key, value in (
            ("bases_refused", bases_refused(bases, plans)),
            ("shared_refused", shared_refused(shared, plans)),
            ("accepts_refused", accepts_refused(accepts, plans)),
        )
        if value
    }
    if refused:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            **refused,
        )
        if "accepts_refused" in refused:
            raise AcceptRefused
        return 1
    # A moved latest period changes what a stored literal resolves to (`literal_differs`), so the
    # owner reads the count first. A card can draw a superseded row, so both count.
    periods_moved = sum(plan.upgraded is not None and plan.periods_moved for plan in plans)
    periods_moved_skipped = sum(plan.upgraded is None and plan.periods_moved for plan in plans)
    # A dry run refuses as the real run would, so its lines match.
    if periods_moved and not allow_moved_periods:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            periods_moved=periods_moved,
            periods_moved_skipped=periods_moved_skipped,
        )
        return 1
    # One Presentation failure leaves every card count unknown.
    drawn, presentation_error = drawing_cards(presentation, plans)
    accepted_draws: dict[str, Draws] | None = None
    if presentation_error is None:
        accepted_draws, presentation_error = draws_of_accepts(presentation, accepts)
    run = Run(run_id=uuid4().hex, run_at=now())
    try:
        with datasets.transaction() as tx:
            tables = dry_copy(tx, plans, accepts=frozenset(accepts)) if dry_run else STORED
            swept = upgrade_rows(
                tx, plans, accepts=frozenset(accepts), run=run, now=now, tables=tables
            )
            if dry_run:
                raise RolledBack(swept)
    except RolledBack as rolled:
        swept = rolled.swept
    except AcceptsRefused as normalised:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            accepts_refused=normalised.refused,
        )
        raise AcceptRefused from None
    except SweptElsewhere as elsewhere:
        # Another run wrote a planned row. The whole transaction rolled back.
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            swept_elsewhere=elsewhere.pair,
        )
        return 1
    for skip in swept.skips:
        emit_skip(skip, draws=accepted_draws)
    outcomes: dict[str, int] = dict.fromkeys(("normalised", "superseded", "unchanged"), 0)
    counts: dict[str, int] = dict.fromkeys(
        (
            "kind_roots",
            "kind_recipes",
            "widened_roots",
            "widened_recipes",
            "anchor_recipes",
            "anchors_hoisted",
            "judged_roots",
            "shared_roots",
            "bases_applied",
            "shared_applied",
            "frozen_recipes",
        ),
        0,
    )
    frozen_cards = frozen_revisions = 0
    for plan, superseded in swept.written:
        found = cast(Normalised, plan.found)
        outcome = "superseded" if superseded else "normalised" if found.rewritten else "unchanged"
        outcomes[outcome] += 1
        if roots_of_kind := kind_roots(plan.stored):
            counts["kind_roots"] += roots_of_kind
            counts["kind_recipes"] += 1
        if found.widened:
            counts["widened_roots"] += found.widened
            counts["widened_recipes"] += 1
        counts["anchor_recipes"] += found.anchoring.filled
        counts["anchors_hoisted"] += found.anchoring.hoisted
        counts["judged_roots"] += found.judged
        counts["shared_roots"] += found.shared
        counts["bases_applied"] += found.basis_used
        counts["shared_applied"] += plan.shared_used
        if (cards := drawn.get(plan.pair)) is not None:
            counts["frozen_recipes"] += 1
            frozen_cards += cards.heads
            frozen_revisions += cards.revisions
    skipped = dict.fromkeys(RecipeSkip, 0)
    for skip in swept.skips:
        skipped[skip.reasons[0]] += 1
    settleable = sum(isinstance(skip.verdict, Settleable) for skip in swept.skips)
    emit(
        "datasets_recipes_normalised",
        severity="WARNING" if swept.skips else "INFO",
        dry_run=dry_run,
        # A dry run keeps no pre-image to restore.
        run_id=None if dry_run else run.run_id,
        recipes=len(unswept),
        current=current,
        **outcomes,
        **counts,
        frozen_cards=None if presentation_error else frozen_cards,
        frozen_revisions=None if presentation_error else frozen_revisions,
        **({} if presentation_error is None else {"presentation_error": presentation_error}),
        periods_moved=periods_moved,
        periods_moved_skipped=periods_moved_skipped,
        **{reason.value: count for reason, count in skipped.items()},
        left_settleable=settleable,
        left_frozen=len(swept.skips) - settleable,
        accepted=sum(skip.accepted is not None for skip in swept.skips),
        **accepted_totals(swept.skips, accepted_draws),
    )
    return settleable


def run_survey_recipes(*, datasets: DatasetStore, runner_since: datetime) -> int:
    """Write one line summarising the stored recipes, and write nothing to the store.

    `uncounted_before_runner` counts version 1 rows recorded before `runner_since` (the v1 API's
    first write) with no data-mcp copied root: data-mcp rows from before `stat_var_count`, which
    `normalise-recipes` leaves as `count_unrecorded`.
    """
    with datasets.transaction() as tx:
        rows = tx.fetch_all("SELECT recipe, recorded_at FROM datasets.frame_recipe")
    copied: list[datetime] = []
    uncounted = 0
    for row in rows:
        recorded_at = cast(datetime, row["recorded_at"])
        if holds_copied_root(row["recipe"]):
            copied.append(recorded_at)
        elif recorded_at < runner_since and form_of(row["recipe"]) != RECIPE_FORM:
            # Only version 1 rows wait on a mark.
            uncounted += 1
    emit(
        "datasets_recipes_surveyed",
        severity="INFO",
        recipes=len(rows),
        current=sum(form_of(row["recipe"]) == RECIPE_FORM for row in rows),
        runner_since=runner_since.isoformat(),
        newest_copied_recorded_at=max(copied).isoformat() if copied else None,
        uncounted_before_runner=uncounted,
    )
    return 0


def _key_without_coverage(body: Mapping[str, Any], normal_form_hash: str) -> str:
    return replay_key(
        normal_form_hash=normal_form_hash,
        root_datasets=[
            root_identity(root["dataset"], enrichment_stamp=root.get("enrichment_stamp"))
            for root in body["roots"]
        ],
        execution_identities=[body["execution_identity"]],
    )


def run_rekey_left_out_recipes(
    *, datasets: DatasetStore, dry_run: bool = False, now: Clock = utc_now
) -> int:
    """Rekey schema version 2 rows whose tree leaves members out, so the key hashes what they
    covered.

    Returns how many such rows stay under another key. A row is rewritten only where its stored body
    reproduces both stored hashes. A version 2 row that cannot be read, or that changes before the
    lock, stops the run with nothing written. `run_restore_recipes` undoes the run.
    """
    with datasets.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
            "FROM datasets.frame_recipe WHERE recipe -> 'schema_version' = %s::jsonb "
            "ORDER BY recorded_at, subject_id, content_version",
            (json.dumps(RECIPE_FORM),),
        )
    plans: list[Plan] = []
    left: list[tuple[Plan, RecipeSkip, str | None]] = []
    unreadable: list[dict[str, str]] = []
    current = 0
    for row in rows:
        body = cast(Mapping[str, Any], row["recipe"])
        plan = Plan(
            spec_id=str(row["subject_id"]),
            content_version=str(row["content_version"]),
            stored=body,
            found=None,
            reasons=(),
            faults=(),
            upgraded=None,
        )
        stored = (row["normal_form_hash"], row["replay_key"])
        try:
            if not left_out_coverage(body["tree"]):
                continue
            normal_hash, key = recipe_hashes(body)
            former = (normal_hash, _key_without_coverage(body, normal_hash))
        except UNREADABLE_BODY as exc:
            unreadable.append({"pair": plan.pair, "error": type(exc).__name__})
            continue
        if stored == (normal_hash, key):
            current += 1
        elif stored == former:
            upgraded = {**body, "normal_form_hash": normal_hash, "replay_key": key}
            plans.append(replace(plan, upgraded=upgraded))
        else:
            left.append((plan, RecipeSkip.UNREPRODUCIBLE, None))
    refused = partial(
        emit,
        "datasets_recipes_rekey_refused",
        severity="ERROR",
        dry_run=dry_run,
        recipes=len(rows),
    )
    if unreadable:
        refused(unreadable=unreadable)
        return len(unreadable)
    run = Run(run_id=uuid4().hex, run_at=now())
    rekeyed = superseded = 0
    try:
        with datasets.transaction() as tx:
            tables = dry_copy(tx, plans, accepts=frozenset()) if dry_run else STORED
            for plan in plans:
                upgraded = cast(dict[str, Any], plan.upgraded)
                pair = (plan.spec_id, plan.content_version)
                live = tx.fetch_one(
                    f"SELECT recipe, superseded_at FROM {tables.recipes} "
                    "WHERE subject_id = %s AND content_version = %s FOR UPDATE",
                    pair,
                )
                if live is None or live["recipe"] != plan.stored:
                    raise SweptElsewhere(plan.pair)
                # The key's unique index covers live rows alone, so a superseded row is written
                # beside any holder.
                held = (
                    tx.fetch_one(
                        "SELECT subject_id, content_version, normal_form_hash, replay_key, "
                        f"recipe FROM {tables.recipes} "
                        "WHERE replay_key = %s AND superseded_at IS NULL",
                        (upgraded["replay_key"],),
                    )
                    if live["superseded_at"] is None
                    else None
                )
                if held is not None and not is_current_twin(held, upgraded):
                    holder = f"{held['subject_id']}@{held['content_version']}"
                    left.append((plan, RecipeSkip.REPLAY_KEY_HELD, holder))
                    continue
                taken = write_upgrade(
                    tx, plan, superseding=held is not None, run=run, now=now, tables=tables
                )
                if taken is not None:
                    left.append((plan, RecipeSkip.REPLAY_KEY_HELD, taken.holder))
                elif held is not None:
                    superseded += 1
                else:
                    rekeyed += 1
            if dry_run:
                raise _DryRunDone
    except _DryRunDone:
        pass
    except SweptElsewhere as elsewhere:
        refused(swept_elsewhere=elsewhere.pair)
        return 1
    for plan, reason, holder in left:
        emit(
            "datasets_recipe_rekey_skipped",
            severity="WARNING",
            spec_id=plan.spec_id,
            content_version=plan.content_version,
            reason=reason.value,
            settle=SETTLES[reason],
            **({} if holder is None else {"holder": holder}),
        )
    held_back = sum(reason is RecipeSkip.REPLAY_KEY_HELD for _, reason, _ in left)
    emit(
        "datasets_recipes_rekeyed",
        severity="WARNING" if left else "INFO",
        dry_run=dry_run,
        # A dry run keeps no pre-image to restore.
        run_id=None if dry_run else run.run_id,
        recipes=len(rows),
        leaving_out=len(plans) + current + len(left) - held_back,
        rekeyed=rekeyed,
        superseded=superseded,
        current=current,
        unreproducible=len(left) - held_back,
        replay_key_held=held_back,
    )
    return len(left)


class _DryRunDone(Exception):
    """Rolls a dry run's transaction back."""


class RestoreRefusal(StrEnum):
    """Why `restore-recipes` leaves a swept row as it is."""

    # Changed since the run, and no `--force` was given.
    CHANGED = "changed_since_run"
    KEY_HELD = "replay_key_held"


_RECIPE_COLUMNS = ("recipe", "normal_form_hash", "replay_key", "superseded_at")


def run_restore_recipes(
    *,
    datasets: DatasetStore,
    run_id: str,
    pair: tuple[str, str] | None = None,
    force: bool = False,
) -> int:
    """Put back the rows a normalise or rekey run rewrote or marked, from their pre-images.

    Returns how many rows it refuses, or 1 when there is no pre-image. A row changed since the run
    is refused unless `force`, and a second restore changes nothing. A row whose old key another
    live row has is retried pass after pass, since a run can move keys between rows.
    """
    selected = "" if pair is None else " AND subject_id = %s AND content_version = %s"
    refused: list[tuple[tuple[str, str], RestoreRefusal, str | None]] = []
    restorable: list[tuple[tuple[str, str], object, bool]] = []
    already = 0
    with datasets.transaction() as tx:
        images = tx.fetch_all(
            "SELECT subject_id, content_version, recipe, normal_form_hash, replay_key, "
            "superseded_at, swept_recipe, swept_normal_form_hash, swept_replay_key, "
            "swept_superseded_at FROM datasets.frame_recipe_preimage WHERE run_id = %s"
            f"{selected} ORDER BY subject_id, content_version",
            (run_id, *(pair or ())),
        )
        for image in images:
            held = (cast(str, image["subject_id"]), cast(str, image["content_version"]))
            live = tx.fetch_one(
                "SELECT recipe, normal_form_hash, replay_key, superseded_at "
                "FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s "
                "FOR UPDATE",
                held,
            )
            # The pre-image's foreign key has the row, and recipe rows are never deleted.
            assert live is not None
            now_held = [live[column] for column in _RECIPE_COLUMNS]
            if now_held == [image[column] for column in _RECIPE_COLUMNS]:
                already += 1
                continue
            changed = now_held != [image[f"swept_{column}"] for column in _RECIPE_COLUMNS]
            if changed and not force:
                refused.append((held, RestoreRefusal.CHANGED, None))
                continue
            restorable.append((held, image["replay_key"], changed))

        def restore(row: tuple[tuple[str, str], object, bool]) -> KeyTaken | None:
            held, replay_key, _ = row
            return _restore_row(tx, run_id=run_id, pair=held, replay_key=replay_key)

        # A run can move a key from one row to another, so restore order matters.
        blocked = in_passes(restorable, restore)
    held_back = {row[0] for row, _ in blocked}
    refused.extend((row[0], RestoreRefusal.KEY_HELD, taken.holder) for row, taken in blocked)
    refused.sort(key=lambda refusal: refusal[0])
    restored = len(restorable) - len(blocked)
    forced = sum(changed for held, _, changed in restorable if held not in held_back)
    target = None if pair is None else "@".join(pair)
    if not images:
        emit(
            "datasets_recipes_restore_no_preimage",
            severity="ERROR",
            run_id=run_id,
            pair=target,
            reason="preimage_not_held",
        )
        return 1
    for (spec_id, content_version), reason, holder in refused:
        emit(
            "datasets_recipe_restore_row_refused",
            severity="WARNING",
            run_id=run_id,
            spec_id=spec_id,
            content_version=content_version,
            reason=reason.value,
            **({} if holder is None else {"holder": holder}),
        )
    emit(
        "datasets_recipes_restored",
        severity="WARNING" if refused else "INFO",
        run_id=run_id,
        pair=target,
        force=force,
        preimages=len(images),
        restored=restored,
        forced=forced,
        already_restored=already,
        refused=len(refused),
    )
    return len(refused)


def _restore_row(
    tx: Transaction, *, run_id: str, pair: tuple[str, str], replay_key: object
) -> KeyTaken | None:
    """Copied in the database, so the restored body is the stored one byte for byte. Returns
    `KeyTaken` and leaves the row when another live row has its old `replay_key`.
    """
    tx.execute("SAVEPOINT recipe_restore", ())
    try:
        tx.execute(
            "UPDATE datasets.frame_recipe "
            "SET (recipe, normal_form_hash, replay_key, superseded_at) = "
            "(SELECT recipe, normal_form_hash, replay_key, superseded_at "
            "FROM datasets.frame_recipe_preimage "
            "WHERE run_id = %s AND subject_id = %s AND content_version = %s) "
            "WHERE subject_id = %s AND content_version = %s",
            (run_id, *pair, *pair),
        )
    except Exception as exc:
        if extract_sqlstate(exc) != UNIQUE_VIOLATION:
            raise
        tx.execute("ROLLBACK TO SAVEPOINT recipe_restore", ())
        holder = tx.fetch_one(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "WHERE replay_key = %s AND superseded_at IS NULL "
            "AND NOT (subject_id = %s AND content_version = %s)",
            (replay_key, *pair),
        )
        return KeyTaken(
            None if holder is None else f"{holder['subject_id']}@{holder['content_version']}"
        )
    tx.execute("RELEASE SAVEPOINT recipe_restore", ())
    return None


def normalise_recipes(
    dry_run: bool,
    *,
    runner_since: datetime,
    survey: bool = False,
    allow_moved_periods: bool = False,
    basis: Sequence[tuple[str, str | None, DeflationBasis]] = (),
    shared: Sequence[tuple[str, bool]] = (),
    accept: Sequence[str] = (),
) -> int:
    if survey and accept:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            accepts_refused=[
                {"pair": pair, "reason": FlagRefusal.SURVEY_READS.value} for pair in accept
            ],
        )
        return 2
    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        if survey:
            return run_survey_recipes(datasets=datasets, runner_since=runner_since)
        # Presentation is another surface's store, so its modules load for this task alone.
        from dfo_apis.presentation.store import provider as presentation_provider

        presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
        try:
            skipped = run_normalise_recipes(
                datasets=datasets,
                presentation=presentation,
                runner_since=runner_since,
                dry_run=dry_run,
                allow_moved_periods=allow_moved_periods,
                bases=basis,
                shared=shared,
                accepts=accept,
            )
        except AcceptRefused:
            return 2
        finally:
            presentation_provider.close_shared_pool()
    finally:
        close_shared_pool()
    return 1 if skipped else 0


def rekey_left_out_recipes(dry_run: bool) -> int:
    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        left = run_rekey_left_out_recipes(datasets=datasets, dry_run=dry_run)
    finally:
        close_shared_pool()
    return 1 if left else 0


def restore_recipes(run_id: str, *, pair: tuple[str, str] | None, force: bool) -> int:
    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        refused = run_restore_recipes(datasets=datasets, run_id=run_id, pair=pair, force=force)
    finally:
        close_shared_pool()
    return 1 if refused else 0


def pair_flag(value: str) -> tuple[str, str]:
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return spec_id, content_version


def runner_since(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{value!r} states no UTC offset, such as Z")
    return instant


def shared_flag(value: str) -> tuple[str, bool]:
    pair, _, mark = value.rpartition("=")
    spec_id, _, content_version = pair.partition("@")
    if not spec_id or not content_version or mark not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION=true|false")
    return pair, mark == "true"


def accept_flag(value: str) -> str:
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return value


def basis_flag(value: str) -> tuple[str, str | None, DeflationBasis]:
    """`SPEC_ID@CONTENT_VERSION=BASIS` without a `:PIN` covers every pin of the row."""
    target, _, basis = value.rpartition("=")
    pair, colon, pin = target.partition(":")
    spec_id, _, content_version = pair.partition("@")
    bases = get_args(DeflationBasis)
    if not spec_id or not content_version or (colon and not pin) or basis not in bases:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not SPEC_ID@CONTENT_VERSION[:PIN]=BASIS with BASIS one of "
            f"{', '.join(bases)}"
        )
    return pair, pin or None, cast(DeflationBasis, basis)
