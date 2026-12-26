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
    """Bring every stored recipe at schema version 1 to the canonical form `RECIPE_FORM` names
    (`_normalised_recipe`), with its two hashes recomputed and `schema_version` 2, in one
    Datasets transaction, and return how many rows it leaves at version 1 whose verdict is
    `Settleable` (`replay_verdict.replay_verdict`): rows an operator can still settle. A row it
    leaves `Frozen`, whose roots the runner does not read or whose owner accepted it, is not
    counted. `accepts` names, by `spec_id@content_version`, each row the owner accepts as never
    replaying: the run writes `recipe_store.FROZEN_MARK` on it, with its first skip reason,
    when the run leaves it at version 1, judged once its write set is settled. An `--accept`
    naming a pair with no version 1 row, or a pair twice, stops the run before it writes, and
    one naming a row the run wrote rolls its transaction back whole. Both raise `AcceptRefused`.
    `runner_since` is when the analysis route first wrote a recipe: a row recorded before it
    whose roots have no `stat_var_count` is a data-mcp row from before the count. `bases`
    gives the deflation basis of a pin whose roots cannot give it, by its row's
    `spec_id@content_version` and the pin's name (`_pin_names`), or with no name, of every
    such pin of the row when it is a candidate of each, and `shared` the `RENDERING_SHARED` mark of a `count_unrecorded`
    row's roots. A flag the run cannot apply, or a pair named twice, stops it before it
    writes.

    The run reads the rows and everything their rewrites read before its transaction, then
    locks each row it would write, writes it, and retires (`superseded_at`) a live row whose
    new replay key a version 2 row of the same recipe uses. A row whose new key another
    unswept row has waits for that row, and the run passes over the waiting rows until a
    pass changes nothing. A row still waiting has `replay_key_held`. Each write runs under a
    savepoint, so a live row the route stores with the same key after the holder check leaves
    assigned only to that row (`_write_upgrade`). A row the rewrite cannot read takes
    `form_unreached` and the run continues. With `dry_run` the same statements run over a
    temporary copy of the rows the run reads (`dry_copy`) and the transaction rolls back, so
    its lines are the real run's and it locks no stored row.

    Each row takes one outcome, so the summary's `normalised`, `superseded`, `unchanged` and
    skip counts add up to its `recipes`, the rows read at version 1. A row's skip line names
    every reason that applies in `reasons`, what settles it in `settle`, its `verdict` as the
    run leaves it, and the detail of its reasons: `holder`, `unresolved_roots`,
    `unverified_scopes`, `anchor_cause`, `pins` (each undetermined pin with
    its `pin` name, `roots`, `unread_roots`, `cause` and `candidate_bases`), `faults`, and
    `error`, the class of what reading an unreadable recipe raised. `replay_key` is the key the rewrite
    computes, left out when the run computes none.

    The summary also counts, over the rows written, the roots and recipes whose `kind` it
    rewrites (`kind_roots`, `kind_recipes`), the other roots and their recipes it gives the
    flow enrichment (`widened_roots`, `widened_recipes`), the recipes it gives `anchor_roots`
    (`anchor_recipes`) and those whose inner `anchor_roots` it hoists (`anchors_hoisted`), the
    mint-record copies it judges (`judged_roots`) and marks shared (`shared_roots`), the rows
    whose pins a `--basis` settled (`bases_applied`) and whose roots a `--shared` marked
    (`shared_applied`), the rows with a root marked shared
    (`frozen_recipes`), the cards whose latest revision draws one (`frozen_cards`) and every
    revision drawing one (`frozen_revisions`), these two read before the transaction opens and
    null when the Presentation database cannot answer. `periods_moved` counts the rows the run
    would write whose hoist changes the roots their latest period is taken over, which stop the
    run, dry or real, before it writes unless `allow_moved_periods`, and
    `periods_moved_skipped` those it leaves. `current` counts the rows already at version 2, which the run does not read.

    Each rewrite writes its row's pre-image under the run's `run_id`, which the summary names
    and `run_restore_recipes` reads, and a dry run names none."""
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
    # A row whose anchor hoist changes the roots its latest period is taken over has op-spec
    # literals resolved under the former roots. Where the period over the new roots differs,
    # an exact read (`latest` false) of its frame refuses `literal_differs` and a refresh on
    # newer data computes the new period under a new pair, so the owner reads the count before
    # allowing the run. A card can draw a superseded row as a live one, so both count.
    periods_moved = sum(plan.upgraded is not None and plan.periods_moved for plan in plans)
    periods_moved_skipped = sum(plan.upgraded is None and plan.periods_moved for plan in plans)
    # A dry run refuses as the real run would, so its lines are the real run's.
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
    # One Presentation failure leaves every card count unknown: `accepted_draws` is `None`
    # exactly when `presentation_error` names the failure.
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
        # The transaction rolled back whole, so the run wrote nothing.
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            accepts_refused=normalised.refused,
        )
        raise AcceptRefused from None
    except SweptElsewhere as elsewhere:
        # Another run wrote a row this one planned. This run's transaction rolled back whole.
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
        # The id `restore-recipes --run` takes. A dry run does not keep any pre-image to restore.
        run_id=None if dry_run else run.run_id,
        recipes=len(unswept),
        current=current,
        **outcomes,
        **counts,
        # The card counts are unknown when the Presentation database could not be read.
        frozen_cards=None if presentation_error else frozen_cards,
        frozen_revisions=None if presentation_error else frozen_revisions,
        **({} if presentation_error is None else {"presentation_error": presentation_error}),
        periods_moved=periods_moved,
        periods_moved_skipped=periods_moved_skipped,
        **{reason.value: count for reason, count in skipped.items()},
        left_settleable=settleable,
        left_frozen=len(swept.skips) - settleable,
        accepted=sum(skip.accepted is not None for skip in swept.skips),
        # What the accepts this run wrote end: unknown when Presentation could not be read.
        **accepted_totals(swept.skips, accepted_draws),
    )
    return settleable


def run_survey_recipes(*, datasets: DatasetStore, runner_since: datetime) -> int:
    """Read every stored recipe and write one `datasets_recipes_surveyed` line: how many rows
    there are (`recipes`) and how many state schema version 2 (`current`), the newest
    `recorded_at` of a row with a root copied from a data-mcp mint record (it includes
    `stat_var_count`), which says whether a writer of copied records still writes
    (`newest_copied_recorded_at`, `None` when no row has one), and how many rows with no
    such root at schema version 1 were recorded before `runner_since`, when the analysis route
    first wrote a recipe (`uncounted_before_runner`): data-mcp rows from before the count,
    which `normalise-recipes` leaves as `count_unrecorded`. It writes nothing and returns 0."""
    with datasets.transaction() as tx:
        rows = tx.fetch_all("SELECT recipe, recorded_at FROM datasets.frame_recipe")
    copied: list[datetime] = []
    uncounted = 0
    for row in rows:
        recorded_at = cast(datetime, row["recorded_at"])
        if holds_copied_root(row["recipe"]):
            copied.append(recorded_at)
        elif recorded_at < runner_since and form_of(row["recipe"]) != RECIPE_FORM:
            # A row already at version 2 was swept or written in the canonical form, so it
            # waits on no mark.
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
    """The replay key of the recipe `body` over all `recipe_hashes` reads but what its
    `leave_out` names covered."""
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
    """Give each schema version 2 row whose tree leaves members out (`left_out_coverage`) the
    replay key that hashes what they covered (`recipe_hashes`), in one Datasets transaction, and
    return how many such rows it leaves under another key.

    It rewrites a row, superseded or not, only where the stored body gives the stored
    `normal_form_hash` and, with the coverage left out, the stored `replay_key`. A row under its
    present key counts as `current`, and any other is left as `unreproducible`. Each rewrite is
    `write_upgrade`'s: it changes the key in the column and the body, keeps `superseded_at` and
    writes the row's pre-image, so `run_restore_recipes` undoes the run. A live row whose new
    key a live row of the same recipe holds (`is_current_twin`) is written and retired, and one
    whose key another recipe holds is left as `replay_key_held`.

    A version 2 row it cannot read, or one changed between the read and the lock, stops the run
    with one `datasets_recipes_rekey_refused` line and no row written. With `dry_run` the same
    statements run over a temporary copy (`dry_copy`) that rolls back. Each row left gets one
    `datasets_recipe_rekey_skipped` line, and one `datasets_recipes_rekeyed` line counts the
    version 2 rows read (`recipes`), those leaving members out (`leaving_out`) and each outcome,
    which add up to `leaving_out`."""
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
        # The id `restore-recipes --run` takes. A dry run keeps no pre-image to restore.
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
    """Rolls a dry run's transaction back once it has done what the real run does."""


class RestoreRefusal(StrEnum):
    """Why `restore-recipes` leaves a swept row as it is."""

    # The row's live columns are neither what the run wrote nor what it found, and no `--force`
    # was given.
    CHANGED = "changed_since_run"
    # Another live row has the replay key the row had before the run.
    KEY_HELD = "replay_key_held"


_RECIPE_COLUMNS = ("recipe", "normal_form_hash", "replay_key", "superseded_at")
"""The `datasets.frame_recipe` columns `normalise-recipes` and `rekey-left-out-recipes` rewrite
and a restore puts back."""


def run_restore_recipes(
    *,
    datasets: DatasetStore,
    run_id: str,
    pair: tuple[str, str] | None = None,
    force: bool = False,
) -> int:
    """Put back each row run `run_id` of `normalise-recipes` or `rekey-left-out-recipes` rewrote,
    or `normalise-recipes` marked for an `--accept`, or the one row of `pair`,
    from its pre-image (`datasets.frame_recipe_preimage`), in one Datasets transaction, and
    return how many rows it refuses.

    It locks each row and compares its live `recipe`, hashes and `superseded_at` with the
    pre-image. A row with what the run wrote takes back what the run found, copied in the
    database from the pre-image, so the row and its hashes are the ones the run read. A row
    already matching what the run found is left (`already_restored`), so a second restore
    changes nothing. Any other row changed since the run and is refused as `changed_since_run`
    unless `force`, which restores it too (`forced`). A row whose old replay key another live
    row has is left under a savepoint and tried again after the rest, pass after pass while a
    pass restores a row (`in_passes`), so a key the run moved from one row to another goes back
    whatever order the rows come in. A row still blocked when a pass restores none is refused
    as `replay_key_held`, naming the holder: a row outside the run, which a later restore gets
    past once the holder has moved off the key, or a row of a cycle, each row waiting on the
    next, which no restore resolves.

    It writes one `datasets_recipe_restore_row_refused` line per refused row and one
    `datasets_recipes_restored` line with `preimages`, `restored`, `forced`, `already_restored`
    and `refused`. With no pre-image for `run_id` and `pair` it writes one
    `datasets_recipes_restore_no_preimage` line and returns 1."""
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

        # A run can move a key from one row to another. Wait to restore a row if its old key
        # is still assigned to another row from this run.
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
    """Put the pre-image stored for `run_id` and `pair` back on its row and return `None`; or, when
    another live row has the row's old `replay_key`, leave the row as it is and name that row
    (`KeyTaken`). The columns are copied from the pre-image in the database, so the restored
    body is the stored one, byte for byte."""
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
    """A `--pair SPEC_ID@CONTENT_VERSION` flag."""
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return spec_id, content_version


def runner_since(value: str) -> datetime:
    """The `--runner-since` instant, which must state its UTC offset."""
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{value!r} states no UTC offset, such as Z")
    return instant


def shared_flag(value: str) -> tuple[str, bool]:
    """A `--shared SPEC_ID@CONTENT_VERSION=true|false` flag."""
    pair, _, mark = value.rpartition("=")
    spec_id, _, content_version = pair.partition("@")
    if not spec_id or not content_version or mark not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION=true|false")
    return pair, mark == "true"


def accept_flag(value: str) -> str:
    """An `--accept SPEC_ID@CONTENT_VERSION` flag."""
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return value


def basis_flag(value: str) -> tuple[str, str | None, DeflationBasis]:
    """A `--basis SPEC_ID@CONTENT_VERSION:PIN=BASIS` flag, or `SPEC_ID@CONTENT_VERSION=BASIS`
    for every pin of the row, its basis one of `DeflationBasis`."""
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
