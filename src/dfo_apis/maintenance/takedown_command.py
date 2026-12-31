"""`admin takedown` and `admin lift-block`: withdraw wrong source rows with every stored version that
has one, and let their dataset build again (`datasets.serving.builds.takedown`).

A takedown names a version that shows the numbers and, in `--rows`, the source rows behind them. It
closes that version first, then searches the stored versions for the rows, and closes those it finds
once the operator has given the code of their list in `--matches`. An operator reads what the search found on
`datasets_takedown_match` lines, with the shares that show it, before that.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Literal, NamedTuple

from pydantic import ValidationError

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.builds.takedown import (
    TAKEDOWN_TIME_LIMIT,
    FiguresWithheld,
    LiftedBlock,
    NotBlocked,
    NotClosed,
    Takedown,
    TakedownLockTimeout,
    TakedownRefused,
    closing_with,
    content_version,
    finish_search,
    kept_public,
    lift_block,
    planned_matches,
    planned_takedown,
    record_matches,
    take_down,
    unrecorded,
    withdraw_matches,
)
from dfo_apis.datasets.versions.manifests.description_facts import resolved_variables
from dfo_apis.datasets.versions.storage.matching_versions import (
    SEARCH_TIME_LIMIT,
    Answer,
    Matches,
    SearchCutShort,
    find_matches,
    replacement_rows,
    rows_checked,
)
from dfo_apis.datasets.versions.storage.withheld_inputs import BaseVersion, bases_under
from dfo_apis.maintenance.edge import (
    EdgePurge,
    EdgePurgeFailed,
    configured_purge,
    purge_dataset_files,
)
from dfo_apis.maintenance.takedown_reports import (
    REPEAT,
    SLOTS_UNREAD,
    TAKEDOWN_WITHDRAWING,
    CardsReport,
    ComponentTakedownSettings,
    NotDone,
    Option,
    SharesReport,
    command_line,
    drawn_components,
    emit_lock_timeout,
    exit_status,
    planned_slots,
    report_api_files,
    report_old_cards,
    report_shares,
    stated_rows,
    unread_slots,
    versions_shown,
    waiting_fields,
)
from dfo_apis.maintenance.takedown_reports import unread as said_of_error
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.presentation.components.withdraw import TakedownImpact, withdraw_drawn_on
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import (
    dataset_blocks,
    ops_proofs,
    takedown_causes,
    v2_versions,
    withheld_rows,
)
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.takedown_causes import Cause, pair_name
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.job_output import failure_text
from dfo_data_tools.release.serving.service import Release, get_release_service

ROW_FIELDS = ("variable", "nodes", "periods", "source")

_APPROVAL = re.compile(r"[1-9][0-9]*-[0-9a-f]{8}")


def approval_of(names: Collection[str]) -> str:
    """The code that approves the versions `names` and no other: their count, and a digest of them."""
    digest = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    return f"{len(names)}-{digest[:8]}"


def approval(value: str) -> str:
    """A `--matches` value, as `approval_of` makes it."""
    if _APPROVAL.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a code such as 3-1f2e3d4c: take it from the `command` of a dry run"
        )
    return value


class OnUnread(NamedTuple):
    """What a takedown does with the versions whose rows cannot be compared, for the list of them that
    `approval` approves."""

    action: Literal["withdraw", "leave"]
    approval: str

    def __str__(self) -> str:
        return f"{self.action}:{self.approval}"


def on_unread(value: str) -> OnUnread:
    """An `--unread` value, `withdraw:CODE` or `leave:CODE`."""
    action, _, code = value.partition(":")
    if action not in ("withdraw", "leave"):
        raise argparse.ArgumentTypeError(f"{value!r} is not withdraw:CODE or leave:CODE")
    return OnUnread("withdraw" if action == "withdraw" else "leave", approval(code))


def named_rows(value: str) -> WithheldRows:
    """A `--rows` value, `variable=ID;nodes=ID+ID;periods=FIRST..LAST;source=ID`, of which only the
    variable is required. One period stands for itself, and `2019..` or `..2020` leaves an end open.
    Its `version_id` is empty, since the value names no version."""
    given: dict[str, str] = {}
    for part in value.split(";"):
        name, separator, content = part.strip().partition("=")
        if not separator or not content.strip() or name not in ROW_FIELDS or name in given:
            raise argparse.ArgumentTypeError(
                f"{part!r} is not one of {', '.join(f'{each}=...' for each in ROW_FIELDS)}, each once"
            )
        given[name] = content.strip()
    if "variable" not in given:
        raise argparse.ArgumentTypeError(f"{value!r} names no variable")
    nodes = [bare_dcid(each.strip()) for each in given.get("nodes", "").split("+")]
    if "nodes" in given and not all(nodes):
        raise argparse.ArgumentTypeError(f"{given['nodes']!r} has an empty node")
    first, ranged, last = given.get("periods", "").partition("..")
    if given.get("periods") == "..":
        raise argparse.ArgumentTypeError("periods=.. leaves both ends open")
    try:
        return WithheldRows(
            version_id="",
            stat_var=bare_dcid(given["variable"]),
            source=bare_dcid(given["source"]) if "source" in given else None,
            nodes=frozenset(filter(None, nodes)),
            first_period=first or None,
            last_period=(last if ranged else first) or None,
        )
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{given['periods']!r} is not a year, month or day such as 2021-03, or a range of them"
        ) from None


def _rows_option(rows: WithheldRows) -> str:
    """The `--rows` value that gives `rows` (`named_rows`)."""
    first, last = rows.first_period or "", rows.last_period or ""
    parts = {
        "variable": rows.stat_var,
        "nodes": "+".join(sorted(rows.nodes)),
        "periods": first if first == last else f"{first}..{last}",
        "source": rows.source,
    }
    return ";".join(f"{name}={value}" for name, value in parts.items() if value)


_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class _RunImage:
    """The `commit` of the image a takedown runs on, beside `serving`, the commit the operator read
    from the apis service. `accepted` lets the two differ. `release_unread` is why the run could not
    read the served graph release, which tells the tables a declared source stands for."""

    commit: str
    serving: str
    accepted: bool = False
    release_unread: str | None = None

    @property
    def refusal(self) -> str | None:
        if _FULL_COMMIT.fullmatch(self.serving) is None:
            return (
                f"--serving takes the full 40-character commit the apis service names in "
                f"`x-dfo-commit`, and {self.serving!r} is not one"
            )
        if _FULL_COMMIT.fullmatch(self.commit) is None:
            return (
                f"this image gives its own commit as {self.commit!r}, so it cannot be compared "
                f"with the serving commit {self.serving}: point the job at the serving image"
            )
        if self.commit != self.serving and not self.accepted:
            return (
                f"this image is commit {self.commit} and the apis service serves {self.serving}: "
                "point the job at the serving image, or run on this one with --accept-other-image"
            )
        return None

    @property
    def options(self) -> dict[str, str | bool]:
        """The options that give the next command the same answer."""
        return {"serving": self.serving, "accept_other_image": self.accepted}

    @property
    def fields(self) -> dict[str, object]:
        return {
            "image_commit": self.commit,
            "serving_commit": self.serving,
            "other_image_accepted": self.accepted,
            **({} if self.release_unread is None else {"release_unread": self.release_unread}),
        }


_NO_UNDO = (
    "no command brings a `cv_` version back by itself: after `admin lift-block DATASET --reissue "
    "VERSION`, the next build that finds the same rows issues it again. A lift frees some without "
    "--reissue: what is made from the version, and each `cv_` closed for a row of it, unless all "
    "their rows are the same. With --source-corrected the run frees those at once, and lists them in "
    "`not_closed`. Cards in shares show a version again when it is issued again. A chart stays withdrawn when the takedown withdrew it, which it does with "
    "DFO_TAKEDOWN_COMPONENTS on"
)


_REASON_IS_PUBLIC = (
    "the reason stays on record with each version withdrawn, and a refusal of the version can "
    "quote it, so write nothing in it that must stay internal"
)


def _live_artifacts(store: DatasetStore, settings: MaintenanceSettings) -> LiveArtifactStore:
    return LiveArtifactStore(
        buckets={
            Tier.working: settings.artifact_bucket_working,
            Tier.pinned: settings.artifact_bucket_pinned,
        },
        inventory=LiveArtifactInventory(store=store),
    )


def _figures_fields(figures: FiguresWithheld) -> dict[str, object]:
    return {
        "figures_withheld_by": dict(figures.by),
        "figures_of_other_sources": list(figures.other_sources),
        "figures_not_told": list(figures.not_told),
    }


def rows_allowed(
    tx: Transaction, lifted: Collection[DatasetBlock], left: Collection[str]
) -> dict[str, list[dict[str, object]]]:
    """The named rows that every build may read again once the blocks `lifted` have ended, by the
    version they are named for, which is none of `left` (`rows_left`)."""
    return {
        version: stated_rows(rows)
        for version in sorted({each.version_id for each in lifted} - set(left))
        if (rows := withheld_rows.of_version(tx, version))
    }


def rows_left(tx: Transaction, lifted: Collection[DatasetBlock]) -> dict[str, dict[str, object]]:
    """The named rows that no build may read once the blocks `lifted` have ended, by the version
    they are named for: its `rows`, and `blocked`, the datasets whose block for that version
    stands."""
    left: dict[str, dict[str, object]] = {}
    ended = {(each.dataset_id, each.version_id) for each in lifted}
    for version in sorted({each.version_id for each in lifted}):
        if not (rows := withheld_rows.of_version(tx, version)):
            continue
        standing = tx.fetch_all(
            "SELECT dataset_id FROM datasets.dataset_block "
            "WHERE version_id = %s AND lifted_at IS NULL ORDER BY dataset_id",
            (version,),
        )
        blocked = [
            each["dataset_id"] for each in standing if (each["dataset_id"], version) not in ended
        ]
        if blocked:
            left[version] = {"rows": stated_rows(rows), "blocked": blocked}
    return left


def lift_block_command(
    *,
    dataset: str,
    reason: str,
    by: str,
    apply: bool = False,
    reissue: Sequence[str] = (),
    frees: str | None = None,
) -> int:
    """Lift the block of `dataset` and those its takedowns put on datasets derived from it
    (`takedown.lift_block`). Writes one `datasets_block_lifted` line, or without `apply`
    `datasets_block_lift_planned` and nothing to the store: each block with its version, who set
    it and when, and `next_build`, what the served release says of a build now
    (`takedown.NextBuild`). `still_refused_by` names a block on a dataset it is derived from.
    A lift frees every version that the takedown closed for its rows, but for those with the same
    rows, so `apply` needs `frees`, the code of all the ids in `freed` and `issued_again`
    (`approval_of`). The dry run has it in `command`. When the lift would free others, it writes
    nothing, names them on its `datasets_maintenance_failed` line and exits 1.
    `freed` lists the ids that a build may issue again, those `reissue` names among them,
    `closed_for` why each of them was closed until this lift, and
    `issued_again` the v1 versions of `reissue` that are served again, and
    `stays_closed` each other id the dataset's takedowns closed, with the versions that keep it
    closed and why. `blocked_by` has each freed id that no build may issue yet, with the datasets
    whose block refuses it. `rows_allowed` has the source rows, those refused in advance among them,
    that builds may read again. `rows_still_withheld` has the source rows withdrawn with a
    version of these blocks and that another block of it keeps in force (`rows_left`).
    `figures_withheld_by` names every dataset of the same content that keeps
    Search from showing the numbers, listed by the operator or not, with what each waits for
    (`v2_versions.WithheldUntil`), `figures_of_other_sources` those of them whose block is for
    another source, and `figures_not_told` the ids whose content could not be worked
    out. The failure line of a dataset with nothing to lift has these too, so the command can be
    run again after a build.
    The line is a `WARNING` when a build would make a version again that stays closed, or is still
    refused, when named rows stay in force, or when a takedown it lifts has not finished with the
    other versions that have its rows, which `search_unfinished` names. A release that cannot be read leaves `next_build`
    `not_known`, with the error in `release_unread`. A dataset with nothing to
    lift or free, or an id of `reissue` that no takedown of it keeps closed, writes one `datasets_maintenance_failed` line and exits 1."""
    fields: dict[str, object] = {}
    serving: ServingRelease | None = None
    release: Release | None = None
    try:
        release = get_release_service().snapshot()
        serving = ServingRelease.of(release)
    except Exception as exc:
        fields["release_unread"] = failure_text(exc)

    def command(lifted: LiftedBlock) -> str:
        return command_line(
            "admin",
            "lift-block",
            dataset,
            reason=reason,
            by=by,
            reissue=list(reissue),
            frees=_frees(lifted),
            apply=True,
        )

    def confirm(lifted: LiftedBlock) -> None:
        if apply and _frees(lifted) != frees:
            raise _FreesOthers(lifted)

    store = LiveDatasetStore(connections=shared_pool())
    try:
        with contextlib.nullcontext() if release is None else bound_release(release):
            lifted = lift_block(
                store,
                dataset,
                lifted_by=by,
                reason=reason,
                serving=serving,
                apply=apply,
                reissue=reissue,
                confirm=confirm,
            )
        with store.transaction() as tx:
            blocks = (*lifted.blocks, *lifted.derived)
            rows = rows_left(tx, blocks)
            allowed = rows_allowed(tx, blocks, rows)
    except (NotBlocked, NotClosed, _FreesOthers) as exc:
        if isinstance(exc, NotBlocked):
            fields |= _figures_fields(exc.figures)
        elif isinstance(exc, _FreesOthers):
            fields |= _freed_fields(exc.lifted) | {"command": command(exc.lifted)}
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="lift-block",
            dataset=dataset,
            error=failure_text(exc),
            **fields,
        )
        return 1
    finally:
        close_shared_pool()

    def described(block: DatasetBlock) -> dict[str, object]:
        return {
            "dataset": block.dataset_id,
            "version": block.version_id,
            "reason_code": block.reason_code,
            "set_by": block.set_by,
            "set_at": block.set_at.isoformat(),
        }

    refused = lifted.still_refused_by
    made_again = {
        each for each, how in lifted.next_build.items() if how == "same_withdrawn_version"
    }
    emit(
        "datasets_block_lifted" if apply else "datasets_block_lift_planned",
        severity="WARNING"
        if refused is not None
        or lifted.blocked_by
        or lifted.unfinished_searches
        or rows
        or made_again - set(lifted.freed)
        else "INFO",
        dataset=dataset,
        dry_run=not apply,
        blocks=[
            described(block) | {"next_build": lifted.next_build[block.version_id]}
            for block in lifted.blocks
        ],
        derived_blocks=[described(block) for block in lifted.derived],
        still_refused_by=None if refused is None else described(refused),
        **_freed_fields(lifted),
        **({} if apply else {"command": command(lifted)}),
        blocked_by=lifted.blocked_by,
        rows_allowed=allowed,
        rows_still_withheld=rows,
        search_unfinished=list(lifted.unfinished_searches),
        **(
            {
                "search_unfinished_action": "other stored versions can still show the rows of these "
                "takedowns, and the lift ends the search for them: finish each first with its `admin "
                "takedown` command, which `recover` gives until the lift. After it, take down each "
                "version that is still wrong by its name"
            }
            if lifted.unfinished_searches
            else {}
        ),
        **_figures_fields(lifted.figures),
        stays_closed=_said_of_causes(lifted.stays_closed),
        withdrawals="kept: a freed id answers `410` until a build issues it again. Cards in shares "
        "show it again then, and `take-down-share` removes one for good. Charts stay withdrawn when "
        "the takedown withdrew them, which it does with DFO_TAKEDOWN_COMPONENTS on. To free an id "
        "that `stays_closed` lists as `rows: VERSION`, name it with --reissue in a lift of the "
        "dataset of that VERSION",
        **fields,
    )
    return 0


class _FreesOthers(ValueError):
    """The operator did not approve what `lifted` frees, so the lift wrote nothing."""

    def __init__(self, lifted: LiftedBlock) -> None:
        super().__init__(
            "nothing was written: this lift frees other versions than --frees approves. Read "
            "`freed` and `issued_again`, since the next build that finds the same rows makes each "
            "of `freed` public again, and `issued_again` is public at once. If the source is right "
            "for all of them, run `command`"
        )
        self.lifted = lifted


def _frees(lifted: LiftedBlock) -> str | None:
    """The code of what `lifted` lets be public again, `None` when that is nothing."""
    ids = [*lifted.freed, *lifted.issued_again]
    return approval_of(ids) if ids else None


def _freed_fields(lifted: LiftedBlock) -> dict[str, object]:
    return {
        "freed": lifted.freed,
        "issued_again": lifted.issued_again,
        "closed_for": _said_of_causes(lifted.closed_for),
        "approvals": {"frees": _frees(lifted)},
    }


def _said_of_causes(causes: Mapping[str, Sequence[Cause]]) -> dict[str, list[str]]:
    return {name: [f"{each.why}: {each.root}" for each in its] for name, its in causes.items()}


def _takedown_impact(
    store: DatasetStore,
    reached: Set[VersionReference],
    *,
    root: str,
    by: str,
    edge: EdgePurge | None,
) -> tuple[TakedownImpact, int, bool]:
    versions = _v2(reached)
    # The gateway caches both v2 version URLs and their v1 aliases.
    file_tags = sorted({each if isinstance(each, str) else each[1] for each in reached})
    impact = TakedownImpact(tuple(versions))
    failed = False
    try:
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            impact = withdraw_drawn_on(
                presentation=presentation,
                datasets=store,
                versions=versions,
                cause=f"takedown:{root}",
                by=by,
            )
        finally:
            close_presentation_pool()
    except Exception as exc:
        failed = True
        emit("datasets_component_takedown_failed", severity="ERROR", error=type(exc).__name__)

    purged = _purge_edge(file_tags, edge)
    return impact, purged or 0, failed or purged is None or bool(impact.failed)


def _purge_edge(content_versions: list[str], edge: EdgePurge | None) -> int | None:
    """Purge the cached files of `content_versions` and return how many tags went, 0 without an
    `edge`, or `None` when the purge failed, which a line says."""
    if edge is None:
        emit("dataset_file_purge_skipped", content_versions=content_versions)
        return 0
    try:
        return purge_dataset_files(content_versions, config=edge)
    except EdgePurgeFailed as exc:
        emit(
            "dataset_file_purge_failed",
            severity="ERROR",
            error=failure_text(exc),
            content_versions=content_versions,
        )
        return None


_EDGE_NOT_PURGED = "copies cached at the edge are not purged"


def _components_left(drawn: int | None) -> list[NotDone]:
    """What a takedown leaves while component takedown is off, `drawn` being the count of
    `drawn_components`, `None` when it could not be read."""
    unread = "no component was withdrawn, and how many draw on these versions could not be read"
    said = f"{drawn} components and pages that draw on these versions are not withdrawn"
    left = [NotDone(unread if drawn is None else said)] if drawn != 0 else []
    return [*left, NotDone(_EDGE_NOT_PURGED)]


def _said_of_inputs(found: ops_proofs.ComputedFrom | None) -> str:
    """What an analysis was computed from, in words. `None` when it could not be read."""
    if found is None:
        return "What it was computed from could not be read, so repeat this command"
    named = ", ".join(found.versions)
    if found.in_full:
        return f"It was computed from {named}"
    return (
        "What it was computed from cannot be named in full, so read the analysis itself too. "
        f"The store names {named or 'no version'}"
    )


def _inputs_fields(found: ops_proofs.ComputedFrom | None) -> dict[str, object]:
    """What the line of an analysis says of the versions it was computed from. Empty for a version
    that is none."""
    if found is None:
        return {}
    return {"computed_from": found.versions, "computed_from_in_full": found.in_full}


@dataclass(frozen=True)
class _Run:
    """What an operator gave a takedown of `version`. `matches` approves the versions the search may
    close (`approval_of`), `on_unread` says what to do with those whose rows cannot be compared, and
    `accept_public` approves the list of those that stay public for the replacement.
    `accept_unchecked` approves `rows_not_checked`, the rows whose places and periods could not be
    compared with the version, those of `rows_in_advance` that it does not have among them.
    `accept_replacement` approves a replacement whose values could not be compared. `time_limit`
    bounds each transaction that withdraws, and `search_time_limit` the search, in seconds."""

    version: str
    reason: str
    by: str
    image: _RunImage
    rows: Sequence[WithheldRows]
    rows_in_advance: Sequence[WithheldRows]
    replaced_by: str | None
    source_corrected: bool
    again: bool
    accept_unnamed: int
    matches: str | None
    on_unread: OnUnread | None
    accept_public: str | None
    accept_unchecked: str | None
    accept_replacement: str | None
    time_limit: int
    search_time_limit: int
    index: CodeIndex | None
    rows_not_checked: Collection[WithheldRows] = ()
    components_on: bool = False
    edge: EdgePurge | None = None

    @property
    def limit(self) -> timedelta:
        return timedelta(seconds=self.time_limit)

    @property
    def every_row(self) -> list[WithheldRows]:
        """The rows the run puts in force."""
        return [*self.rows, *self.rows_in_advance]

    def command(self, version: str | None = None, **changed: Option) -> str:
        """This command, but for the options `changed`, or the same of another `version`."""
        given: dict[str, Option] = {
            "reason": self.reason,
            "by": self.by,
            "rows": [_rows_option(each) for each in self.rows],
            "rows_in_advance": [_rows_option(each) for each in self.rows_in_advance],
            "replaced_by": self.replaced_by if version is None else None,
            "source_corrected": self.source_corrected,
            "again": self.again and version is None,
            "accept_unnamed": self.accept_unnamed,
            "matches": self.matches if version is None else None,
            "unread": None if self.on_unread is None or version else str(self.on_unread),
            "accept_public": self.accept_public if version is None else None,
            "accept_unchecked": self.accept_unchecked if version is None else None,
            "accept_replacement": self.accept_replacement if version is None else None,
            "time_limit": None
            if self.time_limit == TAKEDOWN_TIME_LIMIT.total_seconds()
            else self.time_limit,
            "search_time_limit": None
            if self.search_time_limit == SEARCH_TIME_LIMIT.total_seconds()
            else self.search_time_limit,
            **self.image.options,
        }
        return command_line("admin", "takedown", version or self.version, **{**given, **changed})


def takedown_command(
    *,
    version: str,
    reason: str,
    replaced_by: str | None,
    by: str,
    serving: str,
    rows: Sequence[WithheldRows] = (),
    rows_in_advance: Sequence[WithheldRows] = (),
    accept_other_image: bool = False,
    dry_run: bool = False,
    source_corrected: bool = False,
    again: bool = False,
    accept_unnamed: int = 0,
    matches: str | None = None,
    unread: OnUnread | None = None,
    accept_public: str | None = None,
    accept_unchecked: str | None = None,
    accept_replacement: str | None = None,
    time_limit: int = int(TAKEDOWN_TIME_LIMIT.total_seconds()),
    search_time_limit: int = int(SEARCH_TIME_LIMIT.total_seconds()),
) -> int:
    """Withdraw `version`, a `cv_` or a v1 `DATASET@VERSION`, with all that is made from it, put the
    source `rows` behind its numbers in force, and withdraw every stored version that has one
    (`takedown.take_down`, `matching_versions.find_matches`, `takedown.withdraw_matches`).

    The first run for a version needs `rows`, and is refused when one of them matches no row of the
    version, as a mistyped id does. Where the rows of the version cannot be read, nothing tells whether
    a place or a period is mistyped, so the run is refused until `accept_unchecked` is the code of
    those rows. `rows_in_advance` are wrong rows that the version need not have, put in force with
    the others so that no build can publish them. One that it does not have needs that approval too.
    A repeat can leave the rows out, and gives others by naming them. The
    search names each version it found on a `datasets_takedown_match` line, and each it could not
    compare on a `datasets_takedown_unread` one. It closes those it found when `matches` is the code of
    their list (`approval_of`), and those it could not compare when `unread` says so of theirs.

    A replacement with one of the rows is refused when it has the same value as the version. When the
    values cannot be compared, `accept_replacement` has to be the code in the refusal. A match, or a version that could not be
    compared, stays public when the replacement is made from it or is it, with all that is made from
    it. The run is unfinished until `accept_public` is the code of that list,
    `left_public_for_replacement`.

    With `dry_run` it writes nothing to a store and one `datasets_takedown_planned` line. A run
    writes one `datasets_version_taken_down` line, and `datasets_takedown_unfinished` after it when
    something is left (`NotDone`), with the steps and the command to repeat. Both exit with what is
    left: 0 for nothing, 1 for something that failed, `TAKEDOWN_WITHDRAWING` for a file left in a
    bucket, and `TAKEDOWN_AFTERMATH_NOT_RUN` for the rest. A run refused before it wrote anything
    writes one `datasets_maintenance_failed` line and exits 1.

    An analysis is refused with the versions it was computed from, whose takedowns close it.
    `serving` is the commit the apis service names in `x-dfo-commit`: the job this runs in can have
    an older image, and is refused unless `accept_other_image`."""
    image = _RunImage(commit=build_commit(), serving=serving, accepted=accept_other_image)
    if (refusal := image.refusal) is not None:
        return _refuse(version, refusal, **image.fields)
    release: Release | None = None
    try:
        release = get_release_service().snapshot()
    except Exception as exc:
        image = replace(image, release_unread=failure_text(exc))
    run = _Run(
        version=version,
        reason=reason,
        by=by,
        image=image,
        rows=rows,
        rows_in_advance=rows_in_advance,
        replaced_by=replaced_by,
        source_corrected=source_corrected,
        again=again,
        accept_unnamed=accept_unnamed,
        matches=matches,
        on_unread=unread,
        accept_public=accept_public,
        accept_unchecked=accept_unchecked,
        accept_replacement=accept_replacement,
        time_limit=time_limit,
        search_time_limit=search_time_limit,
        index=None if release is None else release.views.code_index,
    )
    try:
        analysis = version.startswith("ops_")
        components_on = ComponentTakedownSettings().dfo_takedown_components
        run = replace(
            run,
            components_on=components_on,
            edge=configured_purge() if components_on and not (dry_run or analysis) else None,
        )
        store = LiveDatasetStore(connections=shared_pool())
        if analysis:
            try:
                return _refuse_analysis(store, run)
            finally:
                close_shared_pool()
        artifacts = _live_artifacts(store, MaintenanceSettings())
    except (ValidationError, EdgePurgeFailed, ValueError) as exc:
        close_shared_pool()
        return _refuse(version, failure_text(exc))
    try:
        with contextlib.nullcontext() if release is None else bound_release(release):
            return _take_down(store, artifacts, run, dry_run=dry_run)
    except TakedownLockTimeout as exc:
        emit_lock_timeout(exc, task="takedown", version=version)
        return 1
    except _NeedsApproval as exc:
        return _refuse(
            version,
            failure_text(exc),
            approvals={exc.of: exc.approval},
            command=run.command(**{f"accept_{exc.of}": exc.approval}, dry_run=dry_run),
        )
    except SearchCutShort as exc:
        return _refuse(version, f"{failure_text(exc)}: {_SEARCH_LONGER}")
    except TakedownRefused as exc:
        return _refuse(version, failure_text(exc))
    finally:
        close_shared_pool()


def _refuse(version: str, why: str, **fields: object) -> int:
    emit(
        "datasets_maintenance_failed",
        severity="ERROR",
        task="takedown",
        version=version,
        error=f"nothing was written: {why}",
        **fields,
    )
    return 1


def _refuse_analysis(store: DatasetStore, run: _Run) -> int:
    """Refuse the takedown of an analysis, `ops_...@ocv_...`, with the versions it was computed from
    in `computed_from` and the dry run of each in `next`, or say that none is stored as it."""
    dataset, _, version = run.version.partition("@")
    frame = (dataset, version)
    with store.transaction() as tx:
        if not ops_proofs.is_recorded(tx, frame):
            return _refuse(run.version, f"no analysis is recorded as {run.version}")
        found = ops_proofs.name_inputs(tx, {frame})[frame]
        reopened = takedown_causes.reopened(tx)
    return _refuse(
        run.version,
        f"{run.version} is an analysis and has no takedown of its own. It closes with a version it "
        f"was computed from. {_said_of_inputs(found)}",
        **_inputs_fields(found),
        next=[
            run.command(each, dry_run=True, again=each in reopened)
            for each in (() if found is None else found.versions)
        ],
    )


class _NeedsApproval(TakedownRefused):
    """Something could not be compared, and the run does not accept that. `approval` is the code that
    does, for the option `--accept-` with the name `of`."""

    def __init__(
        self, message: str, *, of: Literal["unchecked", "replacement"], approval: str
    ) -> None:
        super().__init__(message)
        self.of, self.approval = of, approval


_SEARCH_LONGER = (
    "repeat the command, and if the search passes its time limit again, give it a "
    "--search-time-limit of more seconds"
)

_ROWS_EXAMPLE = "--rows, such as --rows='variable=ID;nodes=ID+ID;periods=2019..2020;source=ID'"


def _check_rows(
    store: DatasetStore, artifacts: LiveArtifactStore, run: _Run, plan: Takedown
) -> list[WithheldRows]:
    """Refuse a run whose rows cannot do what the operator means. Return the rows whose places and
    periods could not be compared with the version, which the run accepts. A row that an earlier run
    named was checked then, before the files of the version were overwritten.

    Raises:
        _NeedsApproval: Rows of the version cannot be read, or it does not have one of
            `rows_in_advance`, and the run does not accept that.
        TakedownRefused: The first run for a version has no rows, one of them matches no row of the
            version, one names a source while the graph release is not read, no dataset is known to
            block for them, or `rows_in_advance` would be in force without the others or not at all.
    """
    if run.index is None and any(each.source for each in plan.rows):
        raise TakedownRefused(
            "the graph release could not be read, so which tables a source stands for is not "
            f"known ({run.image.release_unread}): repeat the command, or leave the source out"
        )
    version = content_version(run.version)
    if run.rows_in_advance and run.source_corrected:
        raise TakedownRefused(
            "with --source-corrected no row is refused after the run, so --rows-in-advance would do "
            "nothing: leave one of the two out"
        )
    in_advance = {replace(each, version_id=version) for each in run.rows_in_advance}
    # The search would look for these alone, and end as if no version had the wrong row.
    if in_advance and not plan.rows - in_advance:
        raise TakedownRefused(
            f"--rows-in-advance adds to the wrong rows of the version, so name those too with "
            f"{_ROWS_EXAMPLE}"
        )
    if not plan.searches or not (run.every_row or plan.first):
        return []
    with store.transaction() as tx:
        bases = bases_under(tx, [version])
        blocked = "@" in run.version or bool(dataset_blocks.v2_pairs(tx, [version]))
    if not plan.rows:
        raise TakedownRefused(
            f"the first takedown of a version needs the wrong source rows in {_ROWS_EXAMPLE}. "
            f"This version has {_said_of_rows(bases)}"
        )
    if not blocked:
        raise TakedownRefused(
            f"no row names the dataset of {run.version}, so no block could keep its rows from "
            "being built again: name another version that shows them"
        )
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}
    answers = rows_checked(bases, plan.added_rows, reads=reads, index=run.index)
    unchecked = {row: it.not_checked for row, it in answers.items() if it.not_checked is not None}
    unchecked |= {
        row: "it has no such row"
        for row, it in answers.items()
        if it == Answer() and row in in_advance
    }
    wrong = sorted(
        _rows_option(row)
        for row, it in answers.items()
        if it.matched is None and row not in unchecked
    )
    if wrong:
        raise TakedownRefused(
            f"no row of {run.version} is one of "
            f"{' or '.join(map(repr, wrong))}, so a value of it is "
            f"mistyped or belongs to another version. If no version has the row yet, name it in "
            f"--rows-in-advance. This version has {_said_of_rows(bases)}"
        )
    names = sorted(map(_rows_option, unchecked))
    if names and run.accept_unchecked != (code := approval_of(names)):
        given = "" if run.accept_unchecked is None else ", and --accept-unchecked approves others"
        raise _NeedsApproval(
            f"the places and periods of {' and '.join(map(repr, names))} were not checked{given}, "
            f"since they could not be compared with a row of {run.version} "
            f"({', '.join(sorted(set(unchecked.values())))}). "
            "A mistyped one matches nothing and leaves the wrong figure public: compare each with "
            f"the wrong figure, then add --accept-unchecked={code}. This version has "
            f"{_said_of_rows(bases)}",
            of="unchecked",
            approval=code,
        )
    return list(unchecked)


def _check_replacement(
    store: DatasetStore, artifacts: LiveArtifactStore, run: _Run, plan: Takedown
) -> None:
    """Refuse a public replacement that shows the wrong figure, since readers of the version would be
    sent to it. A corrected version has the same rows with other values. Rows of an earlier run were
    compared then, before the files of the version were overwritten.

    Raises:
        TakedownRefused: It has a row with the value that the version has.
        _NeedsApproval: It has a row whose value could not be compared, and the run does not accept that.
    """
    rows = plan.rows if run.version in plan.withdrawn else plan.added_rows
    if run.replaced_by is None or not plan.searches or not rows:
        return
    with store.transaction() as tx:
        if takedown_causes.closed(tx, [run.replaced_by]):
            return
        version = v2_versions.get_version(tx, run.version)
        better = v2_versions.get_version(tx, run.replaced_by)
    if better is None:
        return
    # The search names a replacement that could not be read, which then waits for --accept-public.
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}
    said = replacement_rows(version, better, rows, reads=reads, index=run.index)
    another = (
        f"The first run for {run.version} can name another replacement, and a repeat has to keep "
        "its own"
    )
    if said.same is not None:
        raise TakedownRefused(
            f"the replacement {run.replaced_by} has a row that this takedown withdraws, with the "
            f"same value ({said.same}): if that value is wrong, take it down first by its name, and "
            f"if it is right, name fewer rows. {another}"
        )
    code = approval_of([f"{run.replaced_by} {_rows_option(each)}" for each in rows])
    if said.not_compared is not None and run.accept_replacement != code:
        given = (
            "" if run.accept_replacement is None else ", and --accept-replacement approves others"
        )
        raise _NeedsApproval(
            f"the replacement {run.replaced_by} has rows that this takedown withdraws, and their "
            f"values were not compared ({said.not_compared}){given}: read them, and if they are "
            f"right, add --accept-replacement={code}. {another}",
            of="replacement",
            approval=code,
        )


def _said_of_rows(bases: Iterable[BaseVersion]) -> str:
    """The variables and sources of a version, as its record names them."""
    traces = [each.trace for each in bases]
    variables = {bare_dcid(name) for trace in traces for name, _ in resolved_variables(trace)}
    sources = {each for trace in traces for each in source_refs_of(trace)}
    return (
        f"the variables {', '.join(sorted(variables)) or 'its record does not name'} and the "
        f"sources {', '.join(sorted(sources)) or 'its record does not name'}"
    )


class _Search(NamedTuple):
    """The versions a run may close for their rows, `closing`, among those the search `found`, and
    what it leaves, with the steps for it. `causes` are the v1 pairs revoked before that get this
    takedown's cause too. `left_public` are those that would close the replacement with them, and
    `kept` all that stays public for it: those and what is made from them.
    `closed_unread` are the revoked pairs that could not be compared and have no cause of it yet."""

    found: Matches
    closing: Set[VersionReference] = frozenset()
    not_done: Sequence[NotDone] = ()
    steps: Sequence[str] = ()
    causes: Set[tuple[str, str]] = frozenset()
    left_public: Set[VersionReference] = frozenset()
    kept: Set[VersionReference] = frozenset()
    closed_unread: Set[tuple[str, str]] = frozenset()

    @property
    def matches(self) -> Set[VersionReference]:
        """The versions found that `--matches` approves for closing."""
        return self.found.found.keys() - self.left_public

    @property
    def unread(self) -> Set[VersionReference]:
        """The versions that `--unread` settles."""
        return (self.found.unread.keys() - self.left_public) | self.closed_unread

    @property
    def would_close(self) -> Set[VersionReference]:
        """What the run closes once the operator approves what it found."""
        return self.matches | self.closing

    def fields(self, reached: Set[VersionReference]) -> dict[str, object]:
        """What the line of a run says of its search, `reached` being all that it closes."""
        return {
            "matches": len(self.found.found),
            "versions_unread": len(self.found.unread) + len(self.closed_unread),
            "approvals": {
                "matches": _approval(self.matches),
                "unread": _approval(self.unread),
                "left_public": _approval(self.kept),
            },
            "versions_compared": self.found.compared,
            "left_public_for_replacement": sorted(map(_name, self.kept - reached)),
            "matches_revoked_before": sorted(map(_name, self.found.closed)),
        }


def _approval(references: Collection[VersionReference]) -> str | None:
    """The code of the list `references`, `None` when it is empty."""
    return approval_of([_name(each) for each in references]) if references else None


def _search(
    store: DatasetStore, artifacts: LiveArtifactStore, run: _Run, plan: Takedown
) -> _Search:
    """Search the stored versions for the rows of `plan`, name what it found, and decide what the
    options of the run let it close."""
    if not plan.rows:
        said = "no source row is named, so no other version was compared"
        step = f"add the wrong source rows with {_ROWS_EXAMPLE}"
        return _Search(Matches({}, {}, 0), not_done=[NotDone(said)], steps=[step])
    not_done: list[NotDone] = []
    steps: list[str] = []
    shown: Mapping[str, Set[str]] = {}
    try:
        shown = versions_shown(store)
    except Exception as exc:
        said = (
            f"what shares and charts show could not be read ({said_of_error(exc)}), so no expired "
        )
        not_done.append(NotDone(f"{said}version was compared", status=1))
    found = find_matches(
        store,
        artifacts,
        plan.rows,
        index=run.index,
        shown=shown,
        without=plan.references,
        until=plan.until,
        time_limit=timedelta(seconds=run.search_time_limit),
    )
    if not plan.searches:
        return _search_after_lift(run, found)
    # A revoked pair is in no public answer. It gets this takedown's cause too, so that no lift of
    # the one that revoked it serves it again.
    revoked = unrecorded(store, run.version, found.closed | found.closed_unread.keys())
    causes, closed_unread = revoked & found.closed, revoked - found.closed
    left_public = closing_with(store, {*found.found, *found.unread}, run.replaced_by)
    unread = {**found.unread, **{each: found.closed_unread[each] for each in closed_unread}}
    _emit_found(run, found.found, unread, revoked=closed_unread, left_public=left_public)
    closing: set[VersionReference] = set()
    matches = found.found.keys() - left_public
    kept = kept_public(store, left_public, closing=matches, closed=plan.references)
    unread = unread.keys() - left_public
    count, code, unread_code = len(matches), _approval(matches), _approval(unread)
    if count and run.matches == code:
        closing |= matches
    elif count:
        given = "" if run.matches is None else ", and --matches approves another list"
        not_done.append(NotDone(f"{count} versions that hold these rows are public{given}"))
        steps.append(
            "read the versions on the `datasets_takedown_match` lines, then run `command`, which "
            "closes those with no `left_public`. If one is sound, name fewer rows, since its places, periods or source tell "
            "them apart: once a run has put rows in force, add --again to --rows, which replaces them"
        )
    if unread and run.on_unread is not None and run.on_unread.approval == unread_code:
        if run.on_unread.action == "withdraw":
            closing |= found.unread.keys() - left_public
            causes |= closed_unread
    elif unread:
        given = "" if run.on_unread is None else ", and --unread approves another list"
        not_done.append(
            NotDone(f"{len(unread)} versions could not be compared with these rows{given}")
        )
        steps.append(
            "read the versions on the `datasets_takedown_unread` lines, then add "
            f"--unread=withdraw:{unread_code} to close them all, or --unread=leave:{unread_code} to "
            "leave them as they are"
        )
    if kept and run.accept_public != (kept_code := _approval(kept)):
        given = "" if run.accept_public is None else ", and --accept-public approves another list"
        not_done.append(
            NotDone(
                f"{len(kept)} versions that can show these rows stay public for the replacement "
                f"{run.replaced_by}{given}"
            )
        )
        steps.append(
            "check the figures of each version of `left_public_for_replacement`, which the run "
            "leaves public because it is the replacement, or is made from the same version as it. "
            "If one is wrong, take it down by its name, then repeat `command`. If none is, add "
            f"--accept-public={kept_code} to leave them public"
        )
    return _Search(
        found,
        closing,
        not_done,
        steps,
        causes=causes,
        left_public=left_public,
        kept=kept,
        closed_unread=closed_unread,
    )


def _emit_found(
    run: _Run,
    matches: Mapping[VersionReference, WithheldRows],
    unread: Mapping[VersionReference, str],
    *,
    revoked: Set[VersionReference] = frozenset(),
    left_public: Set[VersionReference] = frozenset(),
) -> None:
    """Name each of `matches`, and each version of `unread`, on a line of its own."""
    for reference, rows in matches.items():
        emit(
            "datasets_takedown_match",
            severity="WARNING",
            version=run.version,
            match=_name(reference),
            rows=stated_rows([rows]),
            **_replacement_note(run, reference, left_public),
        )
    for reference, why in unread.items():
        emit(
            "datasets_takedown_unread",
            severity="WARNING",
            version=run.version,
            unread=_name(reference),
            why=why,
            **({"revoked": True} if reference in revoked else {}),
            **_replacement_note(run, reference, left_public),
        )


def _search_after_lift(run: _Run, found: Matches) -> _Search:
    """What a search leaves when the block of the version is lifted, so that the run closes nothing. The
    versions revoked before are left out, since they are not public."""
    _emit_found(run, found.found, found.unread)
    not_done: list[NotDone] = []
    steps: list[str] = []
    if count := len(found.found):
        said = f"{count} versions that hold these rows are public, and the block is lifted"
        not_done.append(NotDone(said))
        steps.append(
            "read the versions on the `datasets_takedown_match` lines, and if their rows are "
            "wrong, add --again to `command`, which blocks the dataset again"
        )
    code = _approval(found.unread.keys())
    if code is not None and run.on_unread != OnUnread("leave", code):
        said = f"{len(found.unread)} versions could not be compared with these rows"
        not_done.append(NotDone(f"{said}, and the block is lifted"))
        steps.append(
            "read the versions on the `datasets_takedown_unread` lines, then add "
            f"--unread=leave:{code} to leave them public. To close them, add --again to `command`, "
            "which blocks the dataset again, and then the --unread=withdraw that it names"
        )
    return _Search(found, not_done=not_done, steps=steps)


def _replacement_note(
    run: _Run, reference: VersionReference, left_public: Set[VersionReference]
) -> dict[str, object]:
    """The field for the line of a version whose closing would withdraw the replacement."""
    if reference not in left_public:
        return {}
    said = (
        "this is the replacement"
        if reference == run.replaced_by
        else f"the replacement {run.replaced_by} is made from it"
    )
    return {
        "left_public": f"{said}, so the run does not close it: check its figures, and if one is "
        "wrong, take it down by its own name"
    }


def _name(reference: VersionReference) -> str:
    return reference if isinstance(reference, str) else pair_name(reference)


def _reference(name: str) -> VersionReference:
    dataset, _, version = name.rpartition("@")
    return (dataset, version) if dataset else version


def _v2(references: Iterable[VersionReference]) -> list[str]:
    return sorted(each for each in references if isinstance(each, str))


def _slots(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    try:
        return planned_slots(store, versions)
    except Exception as exc:
        return unread_slots(exc)


def _take_down(
    store: DatasetStore, artifacts: LiveArtifactStore, run: _Run, *, dry_run: bool
) -> int:
    plan = planned_takedown(
        store,
        run.version,
        rows=run.every_row,
        replaced_by=run.replaced_by,
        source_corrected=run.source_corrected,
        again=run.again,
    )
    run = replace(run, rows_not_checked=_check_rows(store, artifacts, run, plan))
    _check_replacement(store, artifacts, run, plan)
    with store.transaction() as tx:
        earlier = {_reference(each) for each in takedown_causes.closed_by(tx, run.version)}
    if dry_run:
        return _plan(store, artifacts, run, plan, earlier)
    buckets = {tier: artifacts.named_objects(tier) for tier in Tier}
    outcome = take_down(
        store,
        buckets,
        version_id=run.version,
        reason=run.reason,
        withdrawn_by=run.by,
        rows=run.every_row,
        replaced_by=run.replaced_by,
        source_corrected=run.source_corrected,
        again=run.again,
        time_limit=run.limit,
    )
    # What fails from here on leaves the version withdrawn, so it goes on the run's line.
    not_done: list[NotDone] = []
    steps: list[str] = []
    search: _Search | None = None
    try:
        search = _search(store, artifacts, run, outcome)
        # `_repeat` leaves out the causes that are recorded, which none is yet.
        causes, search = search.causes, search._replace(causes=frozenset())
        withdraw_matches(
            store,
            buckets,
            outcome,
            search.closing,
            reason=run.reason,
            withdrawn_by=run.by,
            source_corrected=run.source_corrected,
            time_limit=run.limit,
        )
        if outcome.searches and causes:
            record_matches(store, outcome, causes, withdrawn_by=run.by, time_limit=run.limit)
            search = search._replace(causes=causes)
        if not search.not_done:
            finish_search(store, outcome)
    except Exception as exc:
        what = "closing the versions that hold" if search else "searching the versions for"
        told = isinstance(exc, TakedownRefused | SearchCutShort)
        why = failure_text(exc) if told else type(exc).__name__
        said = f"{what} these rows failed ({why})"
        waited = f", waiting on {exc.waited_on}" if isinstance(exc, TakedownLockTimeout) else ""
        not_done.append(NotDone(said + waited, status=1))
        cut = isinstance(exc, SearchCutShort)
        steps.append(_SEARCH_LONGER if cut else "repeat `command`, which searches again")
    if search is not None:
        not_done += search.not_done
        steps += search.steps
    return _finish(store, run, outcome, search, outcome.references | earlier, not_done, steps)


class _Reports(NamedTuple):
    """What shows the versions a takedown reaches, and the files it leaves."""

    cards: CardsReport
    shares: SharesReport
    files: Mapping[str, object]
    files_read: bool
    waiting: Mapping[str, object]

    @property
    def not_done(self) -> list[NotDone]:
        unread = NotDone("the files left in the buckets could not be read", status=1)
        return [
            *self.cards.not_done,
            *([] if self.files_read else [unread]),
            *self.shares.not_done,
        ]

    @property
    def fields(self) -> dict[str, object]:
        return {**self.waiting, **self.cards.fields, **self.shares.fields, **self.files}


def _report(store: DatasetStore, run: _Run, reached: Set[VersionReference]) -> _Reports:
    files, files_read = report_api_files(
        store, run.version, {each for each in reached if not isinstance(each, str)}
    )
    return _Reports(
        cards=report_old_cards(store, run.version, reached),
        shares=report_shares(store, run.version, reached, run.accept_unnamed),
        files=files,
        files_read=files_read,
        waiting=waiting_fields(store, _v2(reached)),
    )


def _drawn(store: DatasetStore, versions: Sequence[str]) -> int | None:
    try:
        return drawn_components(store, versions)
    except Exception:
        return None


def _plan(
    store: DatasetStore,
    artifacts: LiveArtifactStore,
    run: _Run,
    plan: Takedown,
    earlier: Set[VersionReference],
) -> int:
    """Write what the run would close and what it would leave, on one `datasets_takedown_planned`
    line, and exit as it would. `matches` it would close need `--matches`, which `command` has."""
    search = _search(store, artifacts, run, plan)
    found = planned_matches(store, run.version, search.would_close)
    reached = plan.references | found.references | earlier
    slots = _slots(store, _v2(reached))
    reports = _report(store, run, reached)
    slots_unread = run.components_on and slots["live_slots_lost"] is None
    # A run with `again` closes them all.
    open_ = _NotClosed({}, owed=0) if run.again else _not_closed(store, run, searched=True)
    not_done = [
        *([NotDone(SLOTS_UNREAD, status=1)] if slots_unread else []),
        *search.not_done,
        *open_.not_done,
        *([] if run.components_on else _components_left(_drawn(store, _v2(reached)))),
        *reports.not_done,
    ]
    status = exit_status(not_done)
    known = plan.references
    emit(
        "datasets_takedown_planned",
        severity=_severity(
            status,
            bool(not_done or slots["live_slots_lost"] or reports.waiting["live_slots_waiting"]),
        ),
        version=run.version,
        replaced_by=run.replaced_by,
        dry_run=True,
        not_done=[each.said for each in not_done],
        **run.image.fields,
        **_rows_fields(run, plan),
        versions=plan.versions,
        would_revoke=[pair_name(each) for each in plan.revoked],
        **search.fields(reached),
        versions_with_matches=sorted(_name(each) for each in found.references - known),
        **_blocks_fields(plan),
        reason_is_public=_REASON_IS_PUBLIC,
        undo=_NO_UNDO,
        **slots,
        **reports.fields,
        not_closed=open_.states,
        next=[*search.steps, *open_.steps, *reports.shares.steps] or ["run `command`"],
        command=run.command(
            matches=_approval(search.matches),
            unread=str(run.on_unread) if _settles(run, search) else None,
            accept_public=run.accept_public if _accepts(run, search) else None,
        ),
    )
    return status


class _NotClosed(NamedTuple):
    """The versions this takedown closed once that are not closed now, each with its state in
    `states`, and how many a person has to look at."""

    states: Mapping[str, str]
    owed: int

    @property
    def not_done(self) -> list[NotDone]:
        said = f"{self.owed} versions of this takedown are not closed"
        return [NotDone(said)] if self.owed else []

    @property
    def steps(self) -> list[str]:
        if not self.owed:
            return []
        return [
            "read each version of `not_closed`: if one is wrong, add --again to `command`, which "
            "closes them all, and if none is, leave them"
        ]


def _not_closed(store: DatasetStore, run: _Run, *, searched: bool) -> _NotClosed:
    """What the run leaves open. One that a lift freed, or that a build issued again, needs a look.
    One that the takedown itself freed does not, since its source was corrected before. None does
    after a whole search (`searched`) while the block of the root stands: a build that reads one of
    the rows is refused, and the search names each public version that has one."""
    with store.transaction() as tx:
        ids = takedown_causes.takedown_ids(tx, run.version, ())
        settled = searched and takedown_causes.root_blocked(tx, run.version)
    left = {
        each: it
        for each, it in ids.items()
        if it.state == "freed" or (it.state == "public" and it.reissued)
    }
    return _NotClosed(
        {each: it.state for each, it in left.items()},
        owed=0 if settled else sum(not it.corrected for it in left.values()),
    )


def _rows_fields(run: _Run, outcome: Takedown) -> dict[str, object]:
    return {
        "rows": stated_rows(outcome.rows),
        "rows_not_checked": stated_rows(run.rows_not_checked),
        "replaces_rows": stated_rows(outcome.replaced_rows),
        "rows_in_force": outcome.searches,
    }


def _blocks_fields(outcome: Takedown) -> dict[str, object]:
    """The datasets blocked for the version named, under any of their ids, and those open since
    their block was lifted or never needed."""
    datasets = {each.dataset_id for each in outcome.blocks}
    return {
        "blocked_datasets": sorted(outcome.blocked),
        "open_datasets": sorted(datasets - outcome.blocked),
        "names_added": list(outcome.names_added),
    }


def _severity(status: int, check: bool) -> Literal["ERROR", "WARNING", "INFO"]:
    return "ERROR" if status == 1 else "WARNING" if check else "INFO"


def _finish(
    store: DatasetStore,
    run: _Run,
    outcome: Takedown,
    search: _Search | None,
    reached: Set[VersionReference],
    not_done: list[NotDone],
    steps: list[str],
) -> int:
    """Withdraw what draws on the versions in `reached`, name what shows them, and write the lines
    of the run."""
    if outcome.withdrawing:
        said = f"{len(outcome.withdrawing)} versions still have a file in a bucket"
        not_done.append(NotDone(said, status=TAKEDOWN_WITHDRAWING))
    if outcome.failed:
        said = f"{len(outcome.failed)} files could not be listed or overwritten"
        not_done.append(NotDone(said, status=1))
    done = [f"{len(reached)} versions are withdrawn"]
    if run.components_on:
        aftermath = _settle_components(store, run, reached, done, not_done)
    else:
        drawn = _drawn(store, _v2(reached))
        aftermath = {"drawn_components": drawn, **_slots(store, _v2(reached))}
        not_done += _components_left(drawn)
        steps.append(REPEAT)
    reports = _report(store, run, reached)
    not_done += reports.not_done
    steps += [*reports.cards.steps, *reports.shares.steps]
    open_ = _not_closed(store, run, searched=search is not None)
    not_done += open_.not_done
    steps += open_.steps
    status = exit_status(not_done)
    state = "withdrawing" if outcome.withdrawing else "unfinished" if not_done else "purged"
    emit(
        "datasets_version_taken_down",
        severity=_severity(status, bool(not_done or reports.waiting["live_slots_waiting"])),
        version=run.version,
        replaced_by=run.replaced_by,
        state=state,
        **run.image.fields,
        **_rows_fields(run, outcome),
        withdrawing=outcome.withdrawing,
        withdrawn=outcome.withdrawn,
        already_withdrawn=outcome.already,
        revoked_pairs=[pair_name(each) for each in outcome.revoked],
        already_revoked=[pair_name(each) for each in outcome.already_revoked],
        **({} if search is None else search.fields(reached)),
        not_closed=open_.states,
        stale_datasets=outcome.stale,
        **_blocks_fields(outcome),
        tombstoned_objects=len(outcome.tombstoned),
        failed_writes=outcome.failed,
        soft_deleted_pinned=outcome.soft_deleted,
        undo=_NO_UNDO,
        **reports.fields,
        **aftermath,
    )
    if not_done:
        emit(
            "datasets_takedown_unfinished",
            severity="WARNING",
            version=run.version,
            versions=sorted(map(_name, reached)),
            done=[*done, *reports.shares.done],
            not_done=[each.said for each in not_done],
            next=steps or ["correct the cause and repeat this command"],
            command=_repeat(run, search, reached),
        )
    return status


def _repeat(run: _Run, search: _Search | None, reached: Set[VersionReference]) -> str:
    """The command that finishes the run, which approves what the search found and the run did not
    close. The repeat finds the version closed, so it is not to close it `again`."""
    if search is None:
        return run.command(again=None, accept_unchecked=None, accept_replacement=None)
    given, code = run.on_unread, _approval(search.unread - reached - search.causes)
    return run.command(
        again=None,
        accept_unchecked=None,
        accept_replacement=None,
        matches=_approval(search.matches - reached),
        unread=str(given._replace(approval=code))
        if given and code and _settles(run, search)
        else None,
        accept_public=_approval(search.kept - reached) if _accepts(run, search) else None,
    )


def _settles(run: _Run, search: _Search) -> bool:
    """Whether `--unread` is for the list that the search found."""
    return run.on_unread is not None and run.on_unread.approval == _approval(search.unread)


def _accepts(run: _Run, search: _Search) -> bool:
    """Whether `--accept-public` is for the list that the search found."""
    return run.accept_public is not None and run.accept_public == _approval(search.kept)


def _settle_components(
    store: DatasetStore,
    run: _Run,
    reached: Set[VersionReference],
    done: list[str],
    not_done: list[NotDone],
) -> dict[str, object]:
    """Withdraw the components that draw on `reached` and purge the edge. Return the fields of the
    run's line, and add what was done and what is left to the lists."""
    impact, purged, failed = _takedown_impact(
        store,
        reached,
        root=run.version,
        by=run.by,
        edge=run.edge,
    )
    components = len(set(impact.components) - set(impact.failed))
    done.append(f"{components} components that draw on these versions are withdrawn")
    if impact.moving:
        done.append(
            f"{len(impact.moving)} live share slots have a job that moves them to newer data, "
            "and answer 410 until it runs"
        )
    if impact.failed:
        said = f"{len(impact.failed)} components or pages could not be settled"
        not_done.append(NotDone(said, status=1))
    elif failed:
        said = "withdrawing the components or purging the edge failed"
        not_done.append(NotDone(said, status=1))
    return {
        "components_withdrawn": impact.components,
        "components_moving": impact.moving,
        "pages_affected": impact.pages,
        "failed_component_withdrawals": impact.failed,
        "purge_tags": impact.tags,
        "dataset_tags_purged": purged,
    }


__all__ = [
    "ROW_FIELDS",
    "OnUnread",
    "approval",
    "approval_of",
    "lift_block_command",
    "named_rows",
    "on_unread",
    "rows_left",
    "takedown_command",
]
