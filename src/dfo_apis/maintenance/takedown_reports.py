"""What a takedown (`maintenance.takedown_command`) tells an operator beside what it closed: the
components, old cards, shares and files that show or have the withdrawn versions, what the run left
undone, and the command to repeat."""

from __future__ import annotations

import os
import shlex
from collections.abc import Collection, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

from pydantic_settings import BaseSettings

from dfo_apis.datasets.serving.builds import component_retention
from dfo_apis.datasets.serving.builds.takedown import TakedownLockTimeout
from dfo_apis.presentation.shares.withdrawn_cards import (
    AffectedShares,
    FramePairs,
    affected_shares,
    old_cards,
    shown_versions,
)
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.v2_components import LEGACY_LIVE_SLOT, STILL_DRAWS
from dfo_apis.stores.database import ops_proofs, pinned_map, withdrawals
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

# `admin takedown`'s exit status when every write succeeded and a version it reached is still
# `withdrawing`: its check found an object that is not a tombstone, written after the
# tombstone pass by a writer that registered nothing. A rerun tombstones it.
TAKEDOWN_WITHDRAWING = 3


# `admin takedown`'s exit status when the versions are closed and something else is left, which
# `datasets_takedown_unfinished` names: a component, page or old card not withdrawn, copies at the
# edge not purged, a share or a version for a person to settle. The incident stays open until a
# run exits 0.
TAKEDOWN_AFTERMATH_NOT_RUN = 4


class NotDone(NamedTuple):
    """Something a takedown left undone, and the exit `status` it gives the run: 1 for what failed,
    `TAKEDOWN_WITHDRAWING`, or `TAKEDOWN_AFTERMATH_NOT_RUN`."""

    said: str
    status: int = TAKEDOWN_AFTERMATH_NOT_RUN


def exit_status(not_done: Sequence[NotDone]) -> int:
    """The exit status of a takedown that left `not_done`. The lowest number wins: what failed, then
    a file left, then the rest."""
    return min((each.status for each in not_done), default=0)


class ComponentTakedownSettings(BaseSettings):
    dfo_takedown_components: bool = False


REPEAT = "repeat this command after components are on (DFO_TAKEDOWN_COMPONENTS=true)"


type Option = str | int | Sequence[str] | None


def command_line(*words: str, **options: Option) -> str:
    """The `datasets-maintenance` command an operator can paste, without the options that have
    no value. One with several values is repeated, once for each value.

    The words can be passed to `gcloud run jobs execute --args`, which refuses a word that occurs
    twice. So an option and its value are one word (`_option`), which also lets a value start with a
    dash."""
    flags = [
        f"--{name.replace('_', '-')}" if value is True else _option(name, value)
        for name, values in options.items()
        for value in (dict.fromkeys(values) if isinstance(values, list | tuple) else [values])
        if value
    ]
    return shlex.join(["datasets-maintenance", *words, *flags])


def _option(name: str, value: object) -> str:
    """The option `name` with its `value`, as the one word a printed command has for it."""
    return f"--{name.replace('_', '-')}={value}"


class _NoPresentationUser(ValueError):
    """The job has no Presentation database user, so what draws on a version cannot be read."""


def _require_presentation_user() -> None:
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        raise _NoPresentationUser(
            "PRESENTATION_STORE_RUNTIME_DB_USER is unset, so the drawn components and shares "
            "cannot be read"
        )


def drawn_components(store: DatasetStore, versions: Sequence[str]) -> int:
    """How many components and pages not yet withdrawn draw on `versions`, read from
    Presentation's database, without the live slots a queued pass will move (`drawn_on`). With no
    v2 component table in it, none can exist and the count is 0.

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset. Every environment that takes
            a version down has a Presentation store, so the count cannot be read.
        Exception: The count could not be read.
    """
    if not versions:
        return 0
    _require_presentation_user()
    return len({row["id"] for row in drawn_on(store, versions)})


def drawn_on(store: DatasetStore, versions: Sequence[str]) -> list[Mapping[str, object]]:
    """The `id`, `kind` and `version_id` of each component and page not yet withdrawn that draws
    on one of `versions`, as `withdraw_drawn_on` finds them, without the live slots a queued
    component pass will move (`component_retention.moving_components`)."""
    rows = _drawn_rows(versions)
    moving = _slot_moves(store, rows, versions, job="live").moving
    return [row for row in rows if row["id"] not in moving]


def _slot_moves(
    store: DatasetStore,
    rows: Iterable[Mapping[str, object]],
    versions: Sequence[str],
    *,
    job: Literal["plan", "live"],
) -> component_retention.SlotMoves:
    slots = {cast(str, row["id"]) for row in rows if row["live_slot"]}
    if not slots:
        return component_retention.SlotMoves()
    with store.transaction() as tx:
        return component_retention.moving_components(tx, slots, versions=versions, job=job)


# What an operator does about live slots a takedown withdraws because no component pass runs.
UNSCHEDULED_NEXT = (
    "a takedown would withdraw these live share slots for good while DFO_V2_COMPONENT_WRITES is "
    "off: turn component writes on first, so that a pass moves them to newer data, or accept it "
    "with --withdraw-live-slots"
)


SLOTS_UNREAD = (
    "the live share slots this takedown would withdraw for good could not be counted: correct the "
    "cause, or accept them uncounted with --withdraw-live-slots"
)


def _unscheduled_fields(count: int) -> dict[str, object]:
    """The count of live slots a takedown withdraws because no component pass is scheduled, with
    what to do about them when there are any."""
    fields: dict[str, object] = {"live_slots_unscheduled": count}
    return fields | ({"live_slots_unscheduled_next": UNSCHEDULED_NEXT} if count else {})


# What an operator can do about live slots a takedown withdraws whatever the settings.
_LOST_NEXT = (
    "a takedown withdraws these live share slots for good, since their dataset has no clean newer "
    "version they can move to: publish the correction first, if the incident allows the wait, and "
    "repeat the dry run"
)


def planned_slots(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    """`_unscheduled_fields` for a takedown of `versions` that has not withdrawn components, and
    the count of the live slots it withdraws although passes are scheduled (`live_slots_lost`)."""
    _require_presentation_user()
    rows = _drawn_rows(versions)
    moves = _slot_moves(store, rows, versions, job="plan")
    lost = {row["id"] for row in rows if row["live_slot"]} - moves.moving - moves.unscheduled
    fields = _unscheduled_fields(len(moves.unscheduled)) | {"live_slots_lost": len(lost)}
    return fields | ({"live_slots_lost_next": _LOST_NEXT} if lost else {})


# What an operator does about slots that waited for a version this takedown withdraws.
_WAITING_NEXT = (
    "an earlier takedown left these live share slots to move to a version this one withdraws: "
    "correct the source, lift the dataset's block with `admin lift-block`, and let the dataset "
    "build again, which moves them, before you repeat the earlier takedown that `recover` names, "
    "since that repeat can withdraw them for good"
)


def waiting_fields(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    """The ids of the live slots an earlier takedown left to move to one of `versions`
    (`component_retention.waiting_components`), with what to do about them when there are any."""
    try:
        with store.transaction() as tx:
            waiting = component_retention.waiting_components(tx, versions)
    except Exception as exc:
        return {"live_slots_waiting": None, "live_slots_waiting_unread": unread(exc)}
    fields: dict[str, object] = {"live_slots_waiting": waiting}
    return fields | ({"live_slots_waiting_next": _WAITING_NEXT} if waiting else {})


def unread_slots(exc: Exception) -> dict[str, object]:
    """The fields of `planned_slots` when the slots could not be counted."""
    return {
        "live_slots_unscheduled": None,
        "live_slots_lost": None,
        "live_slots_unread": unread(exc),
    }


def _drawn_rows(versions: Sequence[str]) -> list[Mapping[str, object]]:
    """The rows `drawn_on` filters, with whether each is a `live_slot`."""
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            present = tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"
            )
            if present is None:
                return []
            return tx.fetch_all(
                f"SELECT DISTINCT c.id, c.kind, v.version_id, {LEGACY_LIVE_SLOT} AS live_slot "
                "FROM presentation.v2_component_version v "
                "JOIN presentation.v2_component c ON c.id = v.comp_id "
                f"WHERE v.version_id = ANY(%s) AND c.withdrawn_at IS NULL AND {STILL_DRAWS}",
                (list(versions),),
            )
    finally:
        close_presentation_pool()


def old_cards_on(store: DatasetStore, versions: Set[VersionReference]) -> list[str]:
    """The v1 cards not withdrawn that drew on one of `versions`, read from Presentation's
    database (`withdrawn_cards.old_cards`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The cards could not be read.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            return old_cards(tx, versions)
    finally:
        close_presentation_pool()


def shares_showing(store: DatasetStore, versions: Iterable[VersionReference]) -> AffectedShares:
    """The shares that show one of `versions`, under any of its names (`pinned_map.names_of`), read
    from Presentation's database (`withdrawn_cards.affected_shares`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The shares could not be read.
    """
    _require_presentation_user()
    with store.transaction() as tx:
        references = pinned_map.names_of(tx, set(versions))

    def trace(frames: FramePairs) -> tuple[FramePairs, FramePairs]:
        with store.transaction() as tx:
            computed, untraced = ops_proofs.trace_frames(tx, frames, references)
            # A frame an operator revoked is refused, so its shares need nothing more.
            return computed, untraced - pinned_map.withdrawn_references(tx, untraced)

    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return affected_shares(presentation, references, trace=trace)
    finally:
        close_presentation_pool()


def versions_shown(store: DatasetStore) -> dict[str, set[str]]:
    """The versions that public content shows (`withdrawn_cards.shown_versions`), without those that
    an operator withdrew.

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: Presentation's database could not be read.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return shown_versions(presentation)
    finally:
        close_presentation_pool()


# How many share ids one `datasets_takedown_shares` line names, which keeps it far below Cloud
# Logging's 256 KiB entry limit.
SHARE_IDS_PER_LINE = 1_000


@dataclass(frozen=True)
class SharesReport:
    """`fields` for the takedown's own line, whether the shares were `read`, whether some are
    `owed` a person's decision, and what the last line says of them as `done` and `not_done`."""

    fields: Mapping[str, object]
    read: bool = True
    owed: bool = False
    done: Sequence[str] = ()
    not_done: Sequence[NotDone] = ()

    @property
    def steps(self) -> list[str]:
        if not self.owed:
            return []
        return [
            "read each share named under `unnamed`, take it down with "
            "`datasets-maintenance take-down-share`, or accept their exact count with "
            "--accept-unnamed"
        ]


_SHARES_UNREAD = "the shares that show these versions could not be read, so none was checked"


@dataclass(frozen=True)
class CardsReport:
    """`fields` for the takedown's own line, and how many v1 cards are left, `None` when they
    could not be read."""

    fields: Mapping[str, object]
    left: int | None

    @property
    def not_done(self) -> list[NotDone]:
        if self.left is None:
            said = "the old cards (cmp_) that draw on these versions could not be read"
            return [NotDone(said, status=1)]
        said = f"{self.left} old cards (cmp_) that draw on these versions are not withdrawn"
        return [NotDone(said)] if self.left else []

    @property
    def steps(self) -> list[str]:
        if not self.left:
            return []
        return [
            "run `datasets-maintenance admin map-components --drain`, which withdraws each old "
            "card named that has no v2 component"
        ]


# What an operator needs to know of the files a takedown leaves.
_FILES_LEFT = (
    "a file of an `/api` version stays in its bucket, since another version can have the same one. "
    "No address of ours gives it any more. A signed address given out before the run does until it "
    "expires. Delete an object by hand only when `linked_elsewhere` is false"
)


def report_old_cards(
    store: DatasetStore, version: str, reached: Set[VersionReference]
) -> CardsReport:
    """Name the v1 cards that draw on the versions in `reached` and are not withdrawn, on
    `datasets_takedown_old_cards` lines. One on a v1 version no map row names has no v2 component
    to withdraw, and its own read refuses a revoked version, so `old_cards_closed` counts it."""
    v2: set[VersionReference] = {each for each in reached if isinstance(each, str)}
    try:
        with store.transaction() as tx:
            drawn = pinned_map.names_of(tx, v2)
            closed = pinned_map.names_of(tx, reached)
        cards = old_cards_on(store, drawn)
        refused = set(old_cards_on(store, closed - drawn)) - set(cards)
    except Exception as exc:
        return CardsReport({"old_cards": None, "old_cards_unread": unread(exc)}, left=None)
    for start in range(0, len(cards), SHARE_IDS_PER_LINE):
        emit(
            "datasets_takedown_old_cards",
            severity="WARNING",
            version=version,
            component_ids=cards[start : start + SHARE_IDS_PER_LINE],
        )
    return CardsReport({"old_cards": len(cards), "old_cards_closed": len(refused)}, left=len(cards))


def report_api_files(
    store: DatasetStore, version: str, pairs: Set[tuple[str, str]]
) -> tuple[dict[str, object], bool]:
    """Name the stored objects of the v1 `pairs`, which a takedown revokes and leaves in place, on
    `datasets_takedown_files_left` lines, those that a version still served links too apart.
    Return `fields` for the takedown's own line and whether the objects were read."""
    try:
        with store.transaction() as tx:
            found = withdrawals.api_objects(tx, pairs)
    except Exception as exc:
        return {"api_files_left": None, "api_files_left_unread": unread(exc)}, False
    for elsewhere in (False, True):
        objects = [each for each, linked in found.items() if linked is elsewhere]
        for start in range(0, len(objects), SHARE_IDS_PER_LINE):
            emit(
                "datasets_takedown_files_left",
                version=version,
                linked_elsewhere=elsewhere,
                objects=objects[start : start + SHARE_IDS_PER_LINE],
                why=_FILES_LEFT,
            )
    return {"api_files_left": len(found)}, True


def report_shares(
    store: DatasetStore,
    version: str,
    reached: Iterable[VersionReference],
    accept_unnamed: int,
) -> SharesReport:
    """Name the shares that show the versions in `reached` on `datasets_takedown_shares` lines.
    A share that shows an analysis frame whose inputs are not recorded has a
    `datasets_takedown_share_still_public` line too, with those frames and the command that
    removes it. `unnamed` shares, those among them, are owed a decision unless `accept_unnamed`
    is their exact count: no run can clear them, and another count means the operator has not
    read them all."""
    try:
        found = shares_showing(store, reached)
    except _NoPresentationUser as exc:
        fields = {"shares_affected": None, "shares_unread": failure_text(exc)}
        return SharesReport(fields, read=False, not_done=[NotDone(_SHARES_UNREAD, status=1)])
    except Exception as exc:
        # A driver's message can quote a row, so the line has the error's type alone.
        fields = {"shares_affected": None, "shares_unread": type(exc).__name__}
        return SharesReport(fields, read=False, not_done=[NotDone(_SHARES_UNREAD, status=1)])
    for shown_in, share_ids in (
        ("cards", found.cards),
        ("whole", found.whole),
        ("slots", found.slots),
        ("text", found.text),
        ("unnamed", found.unnamed),
        ("computed", found.computed),
    ):
        for start in range(0, len(share_ids), SHARE_IDS_PER_LINE):
            emit(
                "datasets_takedown_shares",
                severity="WARNING" if shown_in == "unnamed" else "INFO",
                version=version,
                shown_in=shown_in,
                share_ids=share_ids[start : start + SHARE_IDS_PER_LINE],
            )
    for share_id, frames in sorted(found.untraced_frames.items()):
        emit(
            "datasets_takedown_share_still_public",
            severity="WARNING",
            version=version,
            share_id=share_id,
            frames=[f"{dataset}@{frame}" for dataset, frame in frames],
            state="still public",
            why="the share shows an analysis whose inputs are not recorded, so it may repeat this data",
            command=command_line("take-down-share", share_id),
        )
    unnamed = len(found.unnamed)
    done = [f"{len(found.affected)} shares that show these versions withhold them when read"]
    not_done = []
    still_public = f"{unnamed} shares that have a card no takedown can withhold are still public"
    if unnamed and unnamed == accept_unnamed:
        done.append(f"{still_public}, as accepted")
    elif unnamed:
        not_done.append(NotDone(still_public))
    return SharesReport(
        {
            "shares_affected": len(found.affected),
            "shares_text_withheld": len(found.text),
            "shares_unnamed": unnamed,
            "shares_computed": len(found.computed),
        },
        owed=unnamed not in (0, accept_unnamed),
        done=done,
        not_done=not_done,
    )


def unread(exc: Exception) -> str:
    """How a line names an error. A driver's message can quote a row, so it has the type alone."""
    return str(exc) if isinstance(exc, _NoPresentationUser) else type(exc).__name__


def emit_lock_timeout(exc: TakedownLockTimeout, *, task: str, version: str) -> None:
    """The failure line of a run of `task` for `version` whose transaction passed its time limit."""
    emit(
        "datasets_maintenance_failed",
        severity="ERROR",
        task=task,
        version=version,
        error=failure_text(exc),
        waited_on=exc.waited_on,
        action="the run wrote nothing; repeat this command",
    )


def stated_rows(rows: Collection[WithheldRows]) -> list[dict[str, object]]:
    return [
        {
            "variable": each.stat_var,
            "nodes": sorted(each.nodes),
            "periods": [each.first_period, each.last_period],
            "source": each.source,
        }
        for each in sorted(rows, key=lambda each: (each.stat_var, sorted(each.nodes)))
    ]
