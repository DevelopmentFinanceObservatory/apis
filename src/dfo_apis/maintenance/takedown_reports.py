"""What a takedown tells an operator beside what it closed: what shows the withdrawn versions, what
was left undone and the command to repeat.
"""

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
from dfo_apis.presentation.store.v2_components import SHOWS_LIVE, STILL_DRAWS
from dfo_apis.stores.database import ops_proofs, pinned_map, withdrawals
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

# A version is still `withdrawing`: a writer that registered nothing left an object after the
# tombstone pass. A rerun tombstones it.
TAKEDOWN_WITHDRAWING = 3


# Versions are closed but something else is left. The incident stays open until a run exits 0.
TAKEDOWN_AFTERMATH_NOT_RUN = 4


class NotDone(NamedTuple):
    said: str
    status: int = TAKEDOWN_AFTERMATH_NOT_RUN


def exit_status(not_done: Sequence[NotDone]) -> int:
    """The lowest number wins: a failure, then a file left, then the rest."""
    return min((each.status for each in not_done), default=0)


class ComponentTakedownSettings(BaseSettings):
    dfo_takedown_components: bool = False


REPEAT = "repeat this command after components are on (DFO_TAKEDOWN_COMPONENTS=true)"


type Option = str | int | Sequence[str] | None


def command_line(*words: str, **options: Option) -> str:
    """A pasteable command. An option and its value are one word, because `gcloud run jobs execute
    --args` refuses a word that occurs twice, which also lets a value start with a dash.
    """
    flags = [
        f"--{name.replace('_', '-')}" if value is True else _option(name, value)
        for name, values in options.items()
        for value in (dict.fromkeys(values) if isinstance(values, list | tuple) else [values])
        if value
    ]
    return shlex.join(["datasets-maintenance", *words, *flags])


def _option(name: str, value: object) -> str:
    return f"--{name.replace('_', '-')}={value}"


class _NoPresentationUser(ValueError):
    """The job has no Presentation database user."""


def _require_presentation_user() -> None:
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        raise _NoPresentationUser(
            "PRESENTATION_STORE_RUNTIME_DB_USER is unset, so the drawn components and shares "
            "cannot be read"
        )


def drawn_components(store: DatasetStore, versions: Sequence[str]) -> int:
    """Components and pages not withdrawn that draw on `versions`, without live charts a queued pass
    will move.

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
    """
    if not versions:
        return 0
    _require_presentation_user()
    return len({row["id"] for row in drawn_on(store, versions)})


def drawn_on(store: DatasetStore, versions: Sequence[str]) -> list[Mapping[str, object]]:
    rows = _drawn_rows(versions)
    moving = _moving_slots(store, rows, versions, job="live")
    return [row for row in rows if row["id"] not in moving]


def _moving_slots(
    store: DatasetStore,
    rows: Iterable[Mapping[str, object]],
    versions: Sequence[str],
    *,
    job: Literal["plan", "live"],
) -> frozenset[str]:
    slots = {cast(str, row["id"]) for row in rows if row["live"]}
    if not slots:
        return frozenset()
    with store.transaction() as tx:
        return component_retention.moving_components(tx, slots, versions=versions, job=job)


SLOTS_UNREAD = (
    "the live charts this takedown would withdraw for good could not be counted: correct the "
    "cause and repeat the dry run"
)


_LOST_NEXT = (
    "a takedown withdraws these live charts for good, since their dataset has no clean newer "
    "version they can move to: publish the correction first, if the incident allows the wait, and "
    "repeat the dry run"
)


def planned_slots(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    """For a takedown that has not withdrawn components."""
    _require_presentation_user()
    rows = _drawn_rows(versions)
    moving = _moving_slots(store, rows, versions, job="plan")
    lost = {row["id"] for row in rows if row["live"]} - moving
    fields: dict[str, object] = {"live_slots_lost": len(lost)}
    return fields | ({"live_slots_lost_next": _LOST_NEXT} if lost else {})


_WAITING_NEXT = (
    "an earlier takedown left these live charts to move to a version this one withdraws: "
    "correct the source, lift the dataset's block with `admin lift-block`, and let the dataset "
    "build again, which moves them, before you repeat the earlier takedown that `recover` names, "
    "since that repeat can withdraw them for good"
)


def waiting_fields(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    try:
        with store.transaction() as tx:
            waiting = component_retention.waiting_components(tx, versions)
    except Exception as exc:
        return {"live_slots_waiting": None, "live_slots_waiting_unread": unread(exc)}
    fields: dict[str, object] = {"live_slots_waiting": waiting}
    return fields | ({"live_slots_waiting_next": _WAITING_NEXT} if waiting else {})


def unread_slots(exc: Exception) -> dict[str, object]:
    return {"live_slots_lost": None, "live_slots_unread": unread(exc)}


def _drawn_rows(versions: Sequence[str]) -> list[Mapping[str, object]]:
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            present = tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"
            )
            if present is None:
                return []
            return tx.fetch_all(
                f"SELECT DISTINCT c.id, c.kind, v.version_id, {SHOWS_LIVE} AS live "
                "FROM presentation.v2_component_version v "
                "JOIN presentation.v2_component c ON c.id = v.comp_id "
                f"WHERE v.version_id = ANY(%s) AND c.withdrawn_at IS NULL AND {STILL_DRAWS}",
                (list(versions),),
            )
    finally:
        close_presentation_pool()


def old_cards_on(store: DatasetStore, versions: Set[VersionReference]) -> list[str]:
    """Raises:
    ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            return old_cards(tx, versions)
    finally:
        close_presentation_pool()


def shares_showing(store: DatasetStore, versions: Iterable[VersionReference]) -> AffectedShares:
    """Shares showing one of `versions` under any of its names.

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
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
    """Raises:
    ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return shown_versions(presentation)
    finally:
        close_presentation_pool()


# Keeps a line far below Cloud Logging's 256 KiB entry limit.
SHARE_IDS_PER_LINE = 1_000


@dataclass(frozen=True)
class SharesReport:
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
    """`left` is `None` when the cards could not be read."""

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


_FILES_LEFT = (
    "a file of an `/api` version stays in its bucket, since another version can have the same one. "
    "No address of ours gives it any more. A signed address given out before the run does until it "
    "expires. Delete an object by hand only when `linked_elsewhere` is false"
)


def report_old_cards(
    store: DatasetStore, version: str, reached: Set[VersionReference]
) -> CardsReport:
    """A v1 card on a version no map row names has no v2 component to withdraw; its read refuses a
    revoked version.
    """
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
    """A takedown revokes v1 pairs and leaves their objects in place. Returns the line's fields and
    whether the objects were read.
    """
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
    """Name the shares showing the versions. Unrecorded-input analysis shares are owed a decision
    unless `accept_unnamed` is their exact count, since no run can clear them.
    """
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
    """A driver's message can quote a row, so a line has the type alone."""
    return str(exc) if isinstance(exc, _NoPresentationUser) else type(exc).__name__


def emit_lock_timeout(exc: TakedownLockTimeout, *, task: str, version: str) -> None:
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
