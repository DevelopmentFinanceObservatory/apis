"""Taking a v2 version down, and every version derived from it (`datasets-maintenance admin
takedown`), and proving a version's objects are tombstones (`recover`).

`take_down` runs in two parts.

1. The closure, one transaction. It takes the retention lock exclusive
   (`v2_versions.lock_retention`), which every transaction that commits a fact assuming a
   version is available takes shared: a publication, a name registration, a pinned map row.
   The v1 writes behind `/api` that record a version or move a head take it shared too, and
   while the transaction waits for the lock or holds it, all of them wait. So the whole
   transaction, every lock wait and statement together, has `TAKEDOWN_TIME_LIMIT` unless the
   operator gives another; past it the run fails with `TakedownLockTimeout`, writing nothing,
   and a rerun goes on. Under the lock it reads the closure: the named
   version and every version with a row derived from it, directly or through others
   (`v2_versions.derived_from`). A derived publication that committed first is in it, and
   one that comes later reads the withdrawal of its direct input, which this transaction
   wrote. It then takes the write lock of each (`write_grants.lock_version_writes`), the
   advisory lock every writer takes to register the names it writes, and each row lock
   (`v2_versions.lock_versions`), both in id order, and inserts a `withdrawal` row for each.
   A registration that committed first is one the second part finds. One that comes second
   reads the withdrawal and registers nothing. So the names a withdrawn version can ever have
   are closed when its withdrawal commits.

   The named version decides: when the insert wrote nothing, the run goes on only when the
   stored `replaced_by` equals the run's, and refuses (`TakedownRefused`) naming the stored
   one otherwise. A concurrent run waits on the lock and compares against the committed row.
   The run that inserts the row checks the replacement, whose row is locked in the same
   id-ordered pass as the closure's: it must have a
   version row, no withdrawal, and not be in the closure, since each would send `next` to a
   `404` or a `410`. A run that finds the row stored skips that check, so a replacement
   withdrawn since does not block a rerun. A `cv_` with neither a version row nor a
   withdrawal is refused, and a refused run writes nothing.

   The named version's row carries the run's `withdrawn_by`, `reason` and `replaced_by`. Every
   other version in the closure inherits it: its row carries `withdrawn_by`
   `lineage:<named cv>` (`v2_versions.LINEAGE_PREFIX`), the run's `reason`, and no
   `replaced_by`. A version is withdrawn when its own row exists, and no read follows
   inputs. The transaction also withdraws the id a build of the same rows would get under each
   other id of the dataset (`takedown_closure.standing_versions`), as `take_down_api` does, so v2 refuses
   the rows after a lift whichever id it builds them under. The ids are those rows bind, and those
   computed from a v1 definition that no row binds (`identities.dataset_ids`). A version that stands
   and can hold the figures, but that the closure does not reach, needs its own takedown and is in
   `Takedown.standing`. The transaction marks stale every dataset whose `latest_version` is a version whose
   row is new, locking the dataset rows in `dataset_id` order, the order route 5 and the daily
   delete take them. It writes the v1 revocation of each v1 pair that holds the rows of a version
   in the closure under one of its dataset's ids, mapped or not, and of each grouping or cut of
   one (`takedown_closure.api_versions`), since `/api` serves those and builds groupings from them. A
   pair of another dataset with equal rows stays. For each version in the closure it ends every live
   `hold` row while the version has no `kept_at`, so no keep of it finishes, and fails every
   live file job of it with the `410` a build of it fails with (`jobs.fail_live_file_jobs`).
   `latest_version` stays: route 8 builds a stale dataset again, and a build of the same bytes
   is refused and clears the mark (`publication.publish_version`), unless the refusal is for
   an inherited withdrawal, which leaves the head. Whether a version is kept or permanent
   plays no part.

   It also blocks the dataset of each version in the closure (`dataset_blocks.set_blocks`),
   since the source's next change gives the withdrawn figures another `cv_`. While the block
   stands no build of the dataset, or of one derived from it, publishes, and route 8 answers
   the `410` with no build. `lift_block` ends it. With `source_corrected` the row is written
   lifted, and refuses only a build that began reading before it. A replacement sends readers
   on and says nothing of the source, so it changes neither.

   It records why it closed each id (`takedown_closure.causes`, `takedown_causes.record`), which
   `lift_block` reads to free the ids that a build may issue again. A repeated takedown closes
   nothing that a lift freed or a build issued again since. It refuses a version named that was
   freed or issued again, unless `again` says to take that one down too: the run then closes and
   blocks as a first one does.
2. The objects (`reconcile_withdrawn`). For every version in the closure, each name
   registered for it, or for a derived build that named it as an input
   (`write_grants.registered_writes`), and each name a listing of those versions' `{cv}/`
   prefixes finds, gets a tombstone (`NamedDeletes.tombstone`): zero bytes, marked
   `dfo-withdrawn`, created where the name is free and written over the object where it is
   not. Every write under a version's prefix is create-only, so an upload or copy still in
   flight, from a live writer or a restarted one, fails when it finalises. A version is
   `purged`, with a `withdrawal_purge` row, once a second pass finds every registered and
   listed name a tombstone in both buckets. That stays true once true, so no clock is read.
   A listing or a tombstone write that fails is listed in `failed`, and a second run writes
   what is left. A run killed before this part leaves the versions withdrawn and their files
   in place: `recover` names them and overwrites nothing, and a rerun writes the tombstones.
   Writing over an object in the pinned bucket leaves its old generation in
   soft delete; `Takedown.soft_deleted` names those, which the operator removes.

Purge needs both buckets: `take_down` and `reconcile_withdrawn` refuse a bucket map without
every tier. A second takedown of the same `cv_` and `replaced_by` writes no row, marks nothing
stale and tombstones only what landed under its versions' prefixes since the first, except with `again`.
Components, pages and shares drawn on a withdrawn version, and cached copies at the edge, are
outside this takedown. `planned_closure` runs the first part's checks and names its closure,
writing nothing.

`recover` checks: it writes the purge row of a withdrawal whose names are all tombstones, and
lists again each version purged in the last `RELIST_AFTER_PURGE`. A writer of an image older
than the write grants registers nothing, so a live object found under a purged version is
reported as late. The relisting detects it and prevents nothing.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.identities.dataset_ids import blocked_alike, dataset_ids, linked_ids
from dfo_apis.datasets.serving.builds.admission import job_withdrawal_problem
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.operations.jobs import fail_live_file_jobs
from dfo_apis.search.families.dataset_content import (
    known_names,
    made_from_others,
    read_names,
)
from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    dataset_blocks,
    pinned_map,
    takedown_causes,
    takedown_closure,
    v2_versions,
    withdrawals,
    withheld_rows,
    write_grants,
)
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.takedown_causes import Cause, IdState, pair_name
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.binding.release import ReleaseNotBound
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")
API_VERSION = re.compile(r"spec_[0-9a-f]{32}@cv_[0-9a-f]{32}")
"""How an operator names a version behind `/api`: its id is the digest of the rows alone, which two
datasets can share, so it goes with the dataset's."""

# The SQLSTATE of a statement past `statement_timeout`.
_QUERY_CANCELED = "57014"

# How long the takedown's transaction may take in all, from its wait for the retention lock to
# its last statement, before it fails, writing nothing. Every publication, registration, pinned
# map row and v1 write waits that long at most. The time grows with the versions withdrawn, by
# about six statements each, so the operator can allow more (`--time-limit`). It is shorter than
# the 30 s a store waits for the reply to a statement (`bounds.CONNECT_TIMEOUT_SECONDS`), so none
# of them breaks its connection. A v1 write gives up sooner (`version_store.WRITE_LOCK_WAIT`).
TAKEDOWN_TIME_LIMIT = timedelta(seconds=25)

# How long `recover` lists a purged version's prefixes again, to detect a write by an instance
# of an image older than the write grants during a deploy. Detection only: a purge row never
# waits on it.
RELIST_AFTER_PURGE = timedelta(hours=24)


class TakedownRefused(ValueError):
    """The takedown checks refused the run before it wrote anything."""


class TakedownLockTimeout(TakedownRefused):
    """A `limited_transaction` passed its `time_limit` and rolled back, writing nothing. `run`
    says what it was for, `waited_on` names the last lock it asked for, and `repeat` says how to
    run it again, which goes on."""

    def __init__(self, run: str, waited_on: str, time_limit: timedelta, *, repeat: str) -> None:
        super().__init__(
            f"{run} took more than {int(time_limit.total_seconds())} s, the last lock it asked "
            f"for being {waited_on}, and wrote nothing; {repeat}"
        )
        self.waited_on = waited_on


_REPEAT_LONGER = "run it again, with a longer --time-limit when many versions are derived from it"


@contextmanager
def limited_transaction(
    store: DatasetStore,
    waits: Sequence[str],
    *,
    run: str,
    time_limit: timedelta,
    repeat: str = "run it again",
) -> Generator[Transaction]:
    """A transaction for a caller that takes the retention lock, bounded by `time_limit` as a whole
    (`v2_versions.TimeLimited`), since every publication and v1 write waits while one that wants it
    exclusive waits for it or holds it. The caller appends each lock it is about to ask for to `waits`.

    Raises:
        TakedownLockTimeout: the limit passed, and the transaction wrote nothing.
    """
    try:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            yield v2_versions.TimeLimited(tx, time_limit)
    except Exception as exc:
        if isinstance(exc, v2_versions.TimeLimitPassed) or extract_sqlstate(exc) == _QUERY_CANCELED:
            raise TakedownLockTimeout(run, waits[-1], time_limit, repeat=repeat) from exc
        raise


@dataclass(frozen=True)
class RowsInForceAgain:
    """The source `rows` named for the version `version_id` (`withheld_rows`), whose lifted block
    a takedown sets again on `datasets`, so that no build may read them. `reason` is that of the
    takedown of the version."""

    version_id: str
    datasets: Sequence[str]
    rows: Set[WithheldRows]
    reason: str


def rows_in_force_again(
    tx: Transaction,
    versions: Collection[tuple[str, str]],
    *,
    closed_now: Collection[str],
    source_corrected: bool,
    reason: str,
) -> list[RowsInForceAgain]:
    """The rows named before that `dataset_blocks.set_blocks` of the (dataset, version) pairs
    `versions` puts back in force, asked before it runs: those of each version of `closed_now` whose
    blocks were all lifted. A run with `source_corrected` leaves every block lifted. `reason` is
    the run's own, for a version whose takedown left none."""
    if source_corrected:
        return []
    standing = {each.version_id for each in withheld_rows.standing(tx)}
    found = []
    for version_id in sorted(dataset_blocks.lifted_among(tx, versions) & set(closed_now)):
        rows = withheld_rows.of_version(tx, version_id)
        block = dataset_blocks.block_of_version(tx, version_id)
        if not rows or version_id in standing or block is None:
            continue
        found.append(
            RowsInForceAgain(
                version_id=version_id,
                datasets=sorted({dataset for dataset, each in versions if each == version_id}),
                rows=rows,
                reason=dataset_blocks.takedown_reason(tx, block) or reason,
            )
        )
    return found


@dataclass
class Reconciled:
    """What `reconcile_withdrawn` found, each object as `tier:name`. `tombstoned` the
    tombstones it wrote and `overwritten` those that replaced an object, and `found` each object
    that was not a tombstone under a version with no purge row, after any write; `late` each
    such object under a purged version; `failed` each listing (`tier:{cv}/`), read or write
    that failed. `purged` names the versions it wrote a purge row for and `unpurged` those it
    left without one."""

    tombstoned: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)
    late: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    purged: list[str] = field(default_factory=list)
    unpurged: list[str] = field(default_factory=list)


@dataclass
class Takedown:
    """What one takedown did. `withdrawn` lists the versions of the closure this run withdrew,
    `already` those withdrawn before, `stale` the datasets it marked stale, `revoked` the v1
    pairs it revoked, `refused_in_v2` the ids
    that v2 refuses to build the rows under, and `standing` the versions that can hold the figures
    and stay served until each is taken down, with why (`takedown_closure.standing_versions`),
    `uncovered_in_v2` the v1 ids whose v2 id cannot be
    worked out, with why (`DatasetIds.uncovered`),
    `tombstoned` the tombstones it wrote as `tier:name`, `soft_deleted` the pinned objects a
    tombstone replaced, whose old generation the operator removes, and `failed` each listing, read
    or write that failed. `withdrawing` lists the versions of the closure, and the ids of
    `refused_in_v2`, that have no purge row. The rest are `purged`. `blocks` has the block of each version
    of the closure as it stands after the run, one from an earlier run or one lifted since
    included, and `blocked_datasets` those of their datasets that a standing block refuses, under
    whichever of the dataset's ids it was set. `names_added` are the datasets whose earlier block
    lacked a name of their content, which this run stored (`dataset_blocks.add_names`). `rows_again` has the source rows named
    for a version before its block was lifted, which this run puts back in force. `ids` are all that the takedown closes, and `left`
    those of them that a repeated one leaves public (`left_public`). `takedown_causes.takedown_ids`
    says where each stands."""

    version_id: str
    replaced_by: str | None = None
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    revoked: list[pinned_map.PinnedPair] = field(default_factory=list)
    refused_in_v2: list[str] = field(default_factory=list)
    standing: dict[str, takedown_closure.Standing] = field(default_factory=dict)
    uncovered_in_v2: dict[str, str] = field(default_factory=dict)
    tombstoned: list[str] = field(default_factory=list)
    soft_deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    withdrawing: list[str] = field(default_factory=list)
    blocks: list[DatasetBlock] = field(default_factory=list)
    blocked_datasets: frozenset[str] = frozenset()
    names_added: Sequence[str] = ()
    rows_again: Sequence[RowsInForceAgain] = ()
    ids: Set[str] = frozenset()
    left: Set[str] = frozenset()


def _refuse_repeat(ids: Mapping[str, IdState], names: Iterable[str], *, again: bool) -> None:
    """Refuse the takedown of a version of `names` that a lift freed or a build issued again since
    an earlier one, unless `again`. `ids` has the state of each.

    Raises:
        TakedownRefused: One was, and `again` is false.
    """
    if again:
        return
    if issued := sorted({n for n in names if ids[n].state == "public" and ids[n].reissued}):
        raise TakedownRefused(
            f"{', '.join(issued)} was taken down before and issued again after a lift, so "
            "this can be a repeat of the earlier command: run it with --again to take down the "
            "version that stands now"
        )
    if freed := sorted({n for n in names if ids[n].state == "freed"}):
        raise TakedownRefused(
            f"a lift freed {', '.join(freed)}, so the next build can issue it again: run "
            "the command with --again to close it and block its dataset again"
        )


def left_public(ids: Mapping[str, IdState], root: str, *, again: bool) -> set[str]:
    """Those of `ids` (`takedown_causes.takedown_ids`) that a repeat of the takedown of `root`, which
    still stands, does not close again unless `again`: those a build issued again. One can have come
    back by mistake or rightly, and the run cannot tell which, so its caller names each one."""
    if again or ids[root].state == "public":
        return set()
    return {each for each, it in ids.items() if it.state == "public" and it.reissued}


def planned_ids(
    tx: Transaction,
    root: str,
    names: Collection[str],
    causes: Set[Cause],
    *,
    again: bool,
    source_corrected: bool,
) -> dict[str, IdState]:
    """What `takedown_causes.takedown_ids` would give after a takedown of `root` that closes `names`
    for `causes`. A cut or a derived version is free as soon as it is closed when no block of the
    root stands after the run (`_record_causes`)."""
    ids = takedown_causes.takedown_ids(tx, root, names)
    left = left_public(ids, root, again=again)
    repeat = not again and ids[root].state != "public"
    unblocked = (source_corrected or repeat) and not takedown_causes.root_blocked(tx, root)
    for_rows = {cause.closed for cause in causes if cause.why == "rows"}
    for each in {root, *names} - left:
        now = ids[each]
        if now.state == "closed" or (now.state == "freed" and now.recorded and not again):
            continue
        freed = unblocked and each not in for_rows
        # An id that was closed keeps the causes it has, which a lift can have freed.
        ids[each] = now._replace(
            state="freed" if freed else "closed",
            corrected=freed and (now.state == "public" or now.corrected),
        )
    return ids


def take_down(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    version_id: str,
    reason: str,
    withdrawn_by: str,
    replaced_by: str | None = None,
    source_corrected: bool = False,
    again: bool = False,
    before_files: Callable[[Sequence[str]], None] | None = None,
    time_limit: timedelta = TAKEDOWN_TIME_LIMIT,
) -> Takedown:
    """Withdraw `version_id` and every version derived from it, block their datasets, and
    tombstone their objects in `buckets`, as the module docstring describes. `source_corrected`
    says that the source no longer has the withdrawn figures, so the datasets stay open to
    builds that begin after it. `before_files` gets the closure once its withdrawal and blocks
    are committed and before any file is overwritten, the last time a run can read those files.
    An error it raises is logged, and the files are overwritten all the same. `time_limit`
    bounds the withdrawing transaction as a whole, and no later step. `again` takes down a version
    that was freed or issued again since an earlier takedown.

    Raises:
        ValueError: `version_id` or `replaced_by` is not a `cv_` id, they are the same id,
            `reason` or `withdrawn_by` is empty, `withdrawn_by` starts with
            `v2_versions.LINEAGE_PREFIX`, or `buckets` lacks a tier.
        TakedownRefused: the named version's transaction refused the run, and wrote nothing.
        TakedownLockTimeout: the transaction passed its time limit, and wrote nothing.
    """
    _check_ids(version_id, replaced_by)
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    if withdrawn_by.startswith(v2_versions.LINEAGE_PREFIX):
        raise ValueError(f"{v2_versions.LINEAGE_PREFIX!r} names an inherited withdrawal")
    _require_every_tier(buckets)
    outcome = Takedown(version_id=version_id, replaced_by=replaced_by)
    waits: list[str] = []
    with limited_transaction(
        store,
        waits,
        run=f"the takedown of {version_id}",
        time_limit=time_limit,
        repeat=_REPEAT_LONGER,
    ) as tx:
        reached = _withdraw_closure(
            tx,
            outcome,
            reason=reason,
            withdrawn_by=withdrawn_by,
            source_corrected=source_corrected,
            again=again,
            waits=waits,
        )
    if before_files is not None:
        try:
            before_files(reached)
        except Exception as exc:
            # A driver's message can quote a row, so the line has the error's type alone.
            logger.error("reading the files of %s failed: %s", version_id, type(exc).__name__)
    withdrawn = [*reached, *outcome.refused_in_v2]
    reconciled = reconcile_withdrawn(
        store, buckets, tombstone=True, verified_by="admin takedown", versions=withdrawn
    )
    outcome.tombstoned = reconciled.tombstoned
    outcome.soft_deleted = [
        entry for entry in reconciled.overwritten if entry.startswith(f"{Tier.pinned.value}:")
    ]
    outcome.failed = reconciled.failed
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        outcome.withdrawing = [row.version_id for row in withdrawals.unpurged(tx, withdrawn)]
    return outcome


class HeldByV2(TakedownRefused):
    """The v1 version has the rows of the v2 `versions`, which stand. A takedown of those reaches
    it, and the v2 files and cards with it."""

    def __init__(self, pair: tuple[str, str], versions: Sequence[str]) -> None:
        super().__init__(
            f"{'@'.join(pair)} holds the rows of {', '.join(versions)}, which stands in /v2: take "
            "that down, which revokes this version too"
        )
        self.versions = list(versions)


@dataclass(frozen=True)
class ApiTakedown:
    """What a takedown of a v1 version did. `revoked` are the pairs of the `family` this run
    revoked, `already` those revoked before, `withdrawn` the v2 ids of the rows it withdrew,
    `withdrawing` those of the family's with no purge row yet, `failed` each listing or write
    of theirs that failed, and `blocks`, `blocked_datasets`, `names_added` and `rows_again` are
    `Takedown`'s."""

    family: takedown_closure.ApiFamily
    revoked: Sequence[tuple[str, str]]
    already: Sequence[tuple[str, str]]
    withdrawn: Sequence[str]
    withdrawing: Sequence[str]
    failed: Sequence[str]
    blocks: Sequence[DatasetBlock]
    blocked_datasets: frozenset[str]
    names_added: Sequence[str]
    rows_again: Sequence[RowsInForceAgain]


def _api_family(
    tx: Transaction, pair: tuple[str, str], *, again: bool
) -> takedown_closure.ApiFamily:
    family = takedown_closure.api_family(tx, *pair, linked=dataset_ids)
    if family is None:
        raise TakedownRefused(f"no version behind /api is recorded as {'@'.join(pair)}")
    held = [
        each
        for each, how in family.standing.items()
        # The takedown of a v2 version of another dataset does not close the pair.
        if how.relation == "same_rows" and "@" not in each and how.dataset in family.reached.ids
    ]
    if held:
        raise HeldByV2(pair, held)
    root = pair_name(family.root)
    ids = takedown_causes.takedown_ids(tx, root, family.ids)
    _refuse_repeat(ids, [pair_name(family.named), root], again=again)
    left = left_public(ids, root, again=again) & family.ids
    return replace(
        family,
        refused_in_v2=[each for each in family.refused_in_v2 if each not in left],
        left=left,
    )


def planned_api_takedown(
    store: DatasetStore, pair: tuple[str, str], *, again: bool = False
) -> takedown_closure.ApiFamily:
    """What `take_down_api` of the v1 (dataset, version) `pair` would revoke now. It takes no lock
    and writes nothing.

    Raises:
        TakedownRefused: `take_down_api` would refuse the run.
    """
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        return _api_family(tx, pair, again=again)


def take_down_api(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    pair: tuple[str, str],
    *,
    reason: str,
    withdrawn_by: str,
    source_corrected: bool = False,
    again: bool = False,
    time_limit: timedelta = TAKEDOWN_TIME_LIMIT,
) -> ApiTakedown:
    """Revoke the v1 (dataset, version) `pair` and what `takedown_closure.api_family` ties to it, and
    block the dataset, in one transaction under the retention lock held exclusive. A pair that
    groups or cuts another takes down the one it was made from, since the sum alone withdraws no
    figure. It also withdraws the v2 version a build of the rows would make under each id of the
    dataset, which has no version row, so v2 refuses them after a lift as v1 does. The ids are those
    rows bind and those computed from the v1 definition (`identities.dataset_ids`), and the block
    covers each id the definition imports to. A version of `ApiFamily.standing` stays up and needs
    a takedown of its own. A v2 build that is
    writing files at that moment has them tombstoned (`reconcile_withdrawn`), and is refused.
    The v1 files stay: a v1 file is named by the digest of its bytes, so another version can
    have the same one. `source_corrected`, `again` and `time_limit` are `take_down`'s.

    Raises:
        ValueError: `reason` or `withdrawn_by` is empty, `withdrawn_by` starts with
            `v2_versions.LINEAGE_PREFIX`, or `buckets` lacks a tier.
        HeldByV2: a v2 version of the dataset with equal rows stands.
        TakedownRefused: no record of the pair. A refused run writes nothing.
        TakedownLockTimeout: the transaction passed its time limit, and wrote nothing.
    """
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    if withdrawn_by.startswith(v2_versions.LINEAGE_PREFIX):
        raise ValueError(f"{v2_versions.LINEAGE_PREFIX!r} names an inherited withdrawal")
    _require_every_tier(buckets)
    waits = ["the retention lock"]
    with limited_transaction(
        store,
        waits,
        run=f"the takedown of {'@'.join(pair)}",
        time_limit=time_limit,
        repeat=_REPEAT_LONGER,
    ) as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        waits.append("the v1 version rows of the dataset, or the write locks of its rows' v2 ids")
        family = _api_family(tx, pair, again=again)
        write_grants.lock_version_writes(tx, family.refused_in_v2)
        withdrawn = _refuse_rows(tx, family.refused_in_v2, withdrawn_by=withdrawn_by, reason=reason)
        pairs = {each for each in family.reached.pairs if pair_name(each) not in family.left}
        revoked = pinned_map.revoke_pairs(tx, [(*each, reason) for each in pairs])
        closed_now = {*withdrawn, *(version for _, version in pairs if again)}
        closed_now |= {version for _, version in revoked}
        if again:
            closed_now |= set(family.refused_in_v2)
        content = _names_of(tx, family.blocked)
        rows_again = rows_in_force_again(
            tx,
            family.blocked,
            closed_now=closed_now,
            source_corrected=source_corrected,
            reason=reason,
        )
        blocks = dataset_blocks.set_blocks(
            tx,
            family.blocked,
            set_by=withdrawn_by,
            source_corrected=source_corrected,
            closed_now=closed_now,
            names=content,
        )
        names_added = dataset_blocks.add_names(tx, family.blocked, content)
        _record_causes(
            tx,
            family.causes,
            root=pair_name(family.root),
            set_by=withdrawn_by,
            closed_now={*withdrawn, *map(pair_name, revoked)},
            again=again,
        )
        blocked = dataset_blocks.blocked_datasets(tx, [block.dataset_id for block in blocks])
    reconciled = reconcile_withdrawn(
        store, buckets, tombstone=True, verified_by="admin takedown", versions=family.refused_in_v2
    )
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        withdrawing = [row.version_id for row in withdrawals.unpurged(tx, family.refused_in_v2)]
    return ApiTakedown(
        family=family,
        withdrawn=withdrawn,
        withdrawing=withdrawing,
        failed=reconciled.failed,
        revoked=sorted(revoked),
        already=sorted(pairs - revoked),
        blocks=blocks,
        blocked_datasets=blocked,
        names_added=names_added,
        rows_again=rows_again,
    )


def _record_causes(
    tx: Transaction,
    causes: Set[Cause],
    *,
    root: str,
    set_by: str,
    closed_now: Collection[str],
    again: bool,
) -> None:
    """Record why the takedown of `root` closed each id (`takedown_causes.record`), once it wrote its
    blocks. What is made from a root whose blocks are all lifted is free at once, as after
    `source_corrected`: no lift comes later to free it."""
    takedown_causes.record(tx, causes, set_by=set_by, closed_now=closed_now, again=again)
    takedown_causes.free_made_from(
        tx, [root], freed_by=set_by, reason=dataset_blocks.SOURCE_CORRECTED
    )


def _refuse_rows(
    tx: Transaction,
    versions: Sequence[str],
    *,
    withdrawn_by: str,
    reason: str,
    replaced_by: str | None = None,
) -> list[str]:
    """Withdraw each of `versions`, the ids a v2 build of the withdrawn rows gets under the ids of
    the dataset, so v2 refuses the rows after a lift under any of them. The caller holds their
    write locks. Return those not withdrawn before.

    Raises:
        TakedownRefused: One has a version that stands, whose withdrawal has to close the
            versions derived from it too (`take_down`).
    """
    standing = [
        each
        for each in versions
        if v2_versions.get_version(tx, each) is not None
        and v2_versions.get_withdrawal(tx, each) is None
    ]
    if standing:
        raise TakedownRefused(
            f"these versions of /v2 with the withdrawn rows stand: {', '.join(standing)}. "
            "Take each down by its id first"
        )
    return [
        each
        for each in versions
        if v2_versions.insert_withdrawal(
            tx, version_id=each, withdrawn_by=withdrawn_by, reason=reason, replaced_by=replaced_by
        )
    ]


def _check_ids(version_id: str, replaced_by: str | None) -> None:
    for value in (version_id, replaced_by):
        if value is not None and VERSION_ID.fullmatch(value) is None:
            raise ValueError(f"{value!r} is not a cv_ id")
    if replaced_by == version_id:
        raise ValueError("a version cannot replace itself")


def planned_closure(
    store: DatasetStore, *, version_id: str, replaced_by: str | None = None, again: bool = False
) -> list[str]:
    """The versions `take_down` would withdraw now, the named version first. It takes no lock
    and writes nothing, so a version derived afterwards is not in it.

    Raises:
        ValueError: An id is not a `cv_` id, or both are the same id.
        TakedownRefused: `take_down` would refuse the run.
    """
    _check_ids(version_id, replaced_by)
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        ids = takedown_causes.takedown_ids(tx, version_id, [])
        _refuse_repeat(ids, [version_id], again=again)
        derived = v2_versions.derived_from(tx, [version_id])
        named = [version_id, *([replaced_by] if replaced_by else [])]
        rows = [named_id for named_id in named if v2_versions.get_version(tx, named_id)]
        stored = v2_versions.get_withdrawal(tx, version_id)
        if version_id not in rows and stored is None:
            raise TakedownRefused(f"{version_id} has no version row and no withdrawal")
        _decide(
            tx,
            Takedown(version_id=version_id, replaced_by=replaced_by),
            stored=stored,
            inserted=stored is None,
            derived=derived,
            rows=rows,
        )
    return [version_id, *derived]


def _withdraw_closure(
    tx: Transaction,
    outcome: Takedown,
    *,
    reason: str,
    withdrawn_by: str,
    source_corrected: bool,
    again: bool,
    waits: list[str],
) -> list[str]:
    """Run the module docstring's first part in `tx`, recording into `outcome`, and return the
    closure, the named version first. Each lock it is about to wait for is appended to
    `waits`, so the last entry names the one a timeout met."""
    root = outcome.version_id
    waits.append("the retention lock")
    v2_versions.lock_retention(tx, exclusive=True)
    derived = v2_versions.derived_from(tx, [root])
    closure = [root, *derived]
    found = takedown_closure.api_versions(tx, closure, linked=dataset_ids)
    for each in found.values():
        outcome.uncovered_in_v2 |= each.uncovered
    refused, standing = takedown_closure.standing_versions(tx, found, linked=dataset_ids)
    names = set().union(*(api.recorded for api in found.values()))
    outcome.ids = {*closure, *refused, *names}
    ids = takedown_causes.takedown_ids(tx, root, outcome.ids)
    left = outcome.left = left_public(ids, root, again=again) & {*refused, *names}
    outcome.refused_in_v2 = [each for each in refused if each not in left]
    outcome.standing = standing
    writes = sorted([*closure, *outcome.refused_in_v2])
    waits.append(f"the write locks of {', '.join(writes)}")
    write_grants.lock_version_writes(tx, writes)
    # The replacement's row is locked in the same id-ordered pass as the closure's.
    locked = sorted({*closure, *([outcome.replaced_by] if outcome.replaced_by else [])})
    waits.append(f"the version rows of {', '.join(locked)}")
    rows = v2_versions.lock_versions(tx, locked)
    if root not in rows and v2_versions.get_withdrawal(tx, root) is None:
        raise TakedownRefused(f"{root} has no version row and no withdrawal")
    _refuse_repeat(ids, [root], again=again)
    inserted = v2_versions.insert_withdrawal(
        tx,
        version_id=root,
        withdrawn_by=withdrawn_by,
        reason=reason,
        replaced_by=outcome.replaced_by,
    )
    stored = v2_versions.get_withdrawal(tx, root)
    assert stored is not None
    _decide(tx, outcome, stored=stored, inserted=inserted, derived=derived, rows=rows)
    refused_now = _refuse_rows(
        tx,
        outcome.refused_in_v2,
        withdrawn_by=withdrawn_by,
        reason=reason,
        replaced_by=outcome.replaced_by,
    )
    inserted_by_version = {root: inserted}
    for version_id in derived:
        inserted_by_version[version_id] = v2_versions.insert_withdrawal(
            tx,
            version_id=version_id,
            withdrawn_by=f"{v2_versions.LINEAGE_PREFIX}{root}",
            reason=reason,
        )
    v2_versions.drop_figures(tx, closure)
    outcome.withdrawn = [version_id for version_id in closure if inserted_by_version[version_id]]
    outcome.already = [version_id for version_id in closure if not inserted_by_version[version_id]]
    closed_now = closure if again else outcome.withdrawn
    pairs = blocked_pairs(tx, closure, found, closed_now=closed_now)
    content = _names_of(tx, pairs)
    outcome.rows_again = rows_in_force_again(
        tx, pairs, closed_now=closed_now, source_corrected=source_corrected, reason=reason
    )
    outcome.blocks = dataset_blocks.set_blocks(
        tx,
        pairs,
        set_by=withdrawn_by,
        source_corrected=source_corrected,
        closed_now=closed_now,
        names=content,
    )
    outcome.names_added = dataset_blocks.add_names(tx, pairs, content)
    outcome.blocked_datasets = dataset_blocks.blocked_datasets(
        tx, [block.dataset_id for block in outcome.blocks]
    )
    if outcome.withdrawn:
        waits.append("the dataset rows whose latest version the closure has")
        outcome.stale = v2_versions.mark_stale_where_latest(tx, outcome.withdrawn)
    waits.append("the hold, v1 version and file job rows of the closure")
    reasons = {row.version_id: row.reason for row in v2_versions.withdrawals_of(tx, closure)}
    outcome.revoked = _revoke_api_versions(tx, reasons, found=found, left=left)
    _record_causes(
        tx,
        takedown_closure.causes(found, root, name=root),
        root=root,
        set_by=withdrawn_by,
        closed_now={
            *outcome.withdrawn,
            *refused_now,
            *(pair_name(pair[:2]) for pair in outcome.revoked),
        },
        again=again,
    )
    for version_id in closure:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        assert withdrawal is not None
        v2_versions.release_unkept_holds(tx, version_id)
        fail_live_file_jobs(
            tx,
            version_id=version_id,
            problem=job_withdrawal_problem(tx, withdrawal, subject=version_id),
        )
    return closure


def _revoke_api_versions(
    tx: Transaction,
    reasons: Mapping[str, str],
    *,
    found: Mapping[str, takedown_closure.ApiVersions],
    left: Set[str],
) -> list[pinned_map.PinnedPair]:
    """Write the v1 revocation of every pair of `found` (`takedown_closure.api_versions`) but those
    of `left`, by name, with the reason `reasons` gives for the v2 version it belongs to, and return the pairs this call revoked. A pair
    revoked before keeps its row."""
    # Two versions can close one pair, which goes to the first.
    owner = {
        pair: withdrawn
        for withdrawn in sorted(found)[::-1]
        for pair in found[withdrawn].pairs
        if pair_name(pair) not in left
    }
    pairs = sorted(pinned_map.PinnedPair(*pair, withdrawn) for pair, withdrawn in owner.items())
    new = pinned_map.revoke_pairs(tx, [(*pair[:2], reasons[pair.version_id]) for pair in pairs])
    return [pair for pair in pairs if pair[:2] in new]


def blocked_pairs(
    tx: Transaction,
    closure: Sequence[str],
    found: Mapping[str, takedown_closure.ApiVersions],
    *,
    closed_now: Collection[str] = (),
) -> list[tuple[str, str]]:
    """The (dataset, version) pairs a takedown of `closure` blocks: the dataset of each version, and
    each v1 dataset that imports to it with no row that binds the two (`ApiVersions.unbound`),
    which Search leaves the figures out of by its own block alone. A lift of either dataset lifts
    both (`_ids_to_lift`). A run repeated after the lift blocks no v1 dataset it finds since, unless
    the version is one of `closed_now` (`dataset_blocks.set_blocks`)."""
    pairs = dataset_blocks.v2_pairs(tx, closure)
    lifted = dataset_blocks.lifted_among(tx, pairs).difference(closed_now)
    unbound = {
        (each, version)
        for version, api in found.items()
        if version not in lifted
        for each in api.unbound
    }
    return sorted({*pairs, *unbound})


def _decide(
    tx: Transaction,
    outcome: Takedown,
    *,
    stored: v2_versions.Withdrawal | None,
    inserted: bool,
    derived: Sequence[str],
    rows: Sequence[str],
) -> None:
    """Check the run against the stored withdrawal of the named version: refuse a
    `replaced_by` other than the stored one, and check the replacement only when this run
    inserted the row. `derived` is the rest of the closure, and `rows` the locked versions
    that have a row, the replacement's among them."""
    root, replaced_by = outcome.version_id, outcome.replaced_by
    if not inserted:
        assert stored is not None
        if stored.replaced_by != replaced_by:
            raise TakedownRefused(
                f"{root} was withdrawn with replaced_by={stored.replaced_by}, and a "
                "withdrawal is kept as written"
            )
        return
    if replaced_by is None:
        return
    if replaced_by in derived:
        raise TakedownRefused(
            f"replacement {replaced_by} is derived from {root}, so this takedown withdraws it"
        )
    if replaced_by not in rows:
        raise TakedownRefused(f"replacement {replaced_by} has no version row")
    if v2_versions.get_withdrawal(tx, replaced_by) is not None:
        raise TakedownRefused(f"replacement {replaced_by} is withdrawn")


@dataclass(frozen=True)
class FiguresWithheld:
    """The datasets that keep Search from showing the figures of the datasets of a lift, `by` id with
    what each waits for (`v2_versions.WithheldUntil`): every dataset of the same content
    (`dataset_content`), such as one in another unit, whether or not a row binds it to the dataset
    lifted. `other_sources` are
    those of them that read another source than the dataset lifted, whose definition leaves the
    source open. `not_told` are the datasets of the lift whose content could not be worked out. One with no stored definition is
    left to the others of the lift, and named where none of them has one."""

    by: Mapping[str, v2_versions.WithheldUntil] = field(default_factory=dict)
    other_sources: Collection[str] = ()
    not_told: Collection[str] = ()


class NotBlocked(ValueError):
    """The dataset has no block to lift. `figures` is what still withholds its figures."""

    def __init__(self, message: str, *, figures: FiguresWithheld) -> None:
        super().__init__(message)
        self.figures = figures


class NotClosed(ValueError):
    """A version named to be issued again is not closed, or no takedown of the dataset closed it."""


type NextBuild = Literal["same_withdrawn_version", "source_changed", "not_known"]
"""What the recorded sources say of a build after the lift. `same_withdrawn_version`: the served
release gives every source the revision the withdrawn version read, so a build makes that
version again and is refused. `source_changed`: it gives one another revision, which does not
prove that the withdrawn figures are gone. `not_known`: no release was read, the version's row
is gone, or a source is known by its refresh date or its age."""


@dataclass(frozen=True)
class LiftedBlock:
    """What a lift ended, or would end: the dataset's own `blocks`, the blocks of `derived`
    datasets that a takedown of one of its versions set, and `next_build` by withdrawn version
    of its own. `still_refused_by` is a block that refuses the dataset's builds all the same,
    on a dataset it is derived from, or on one that reads the same content from the same source
    (`blocked_alike`). Of the ids that the dataset's takedowns closed, `freed` are
    those a build may issue again, which answer `410` until one does, and `stays_closed` has the
    causes that keep each of the others. `blocked_by` has, for each freed id that a block still
    keeps closed, the datasets blocked, such as that of another version that closed it.
    `figures` is what withholds the figures once the lift is done."""

    blocks: list[DatasetBlock]
    derived: list[DatasetBlock]
    next_build: Mapping[str, NextBuild]
    still_refused_by: DatasetBlock | None
    freed: list[str]
    stays_closed: Mapping[str, list[Cause]]
    blocked_by: Mapping[str, list[str]]
    figures: FiguresWithheld


class _DryRun(Exception):
    """Rolls a dry run's transaction back."""


def lift_block(
    store: DatasetStore,
    dataset_id: str,
    *,
    lifted_by: str,
    reason: str,
    serving: ServingRelease | None,
    apply: bool,
    reissue: Collection[str] = (),
) -> LiftedBlock:
    """Lift the block of `dataset_id` and those its takedowns put on datasets derived from it
    (`dataset_blocks.lift`), so their next request builds: each one whose latest version is
    withdrawn is marked stale. The blocks of a v1 dataset and of the v2 ids its definition imports
    to are lifted together, whichever of them is `dataset_id` (`_ids_to_lift`). Without `apply` the same statements run and are rolled back.
    `serving` is the release `next_build` compares with, `None` when it could not be read. The ids
    of `LiftedBlock.figures` need the graph release bound.

    The withdrawals stay, and the lift frees ids that the next build may issue again. An id made
    from a version taken down is free once every block of that version is lifted. One that was
    named in a takedown, or that holds the same rows, is freed only when `reissue` names it, by its
    `cv_` or as `DATASET@VERSION`, which works after the blocks are lifted too. It takes the
    retention lock shared, so it commits wholly before a takedown or after it.

    Raises:
        ValueError: `lifted_by` or `reason` is empty.
        NotClosed: an id of `reissue` is not closed, or no takedown of the dataset closed it.
        NotBlocked: the dataset has no block, or its blocks were lifted before and nothing is left
            to free.
    """
    if not lifted_by.strip() or not reason.strip():
        raise ValueError("a lift needs a reason and who lifts the block")
    lifted: LiftedBlock | None = None
    try:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            v2_versions.lock_retention(tx)
            also = _ids_to_lift(tx, dataset_id)
            own, derived = dataset_blocks.lift(
                tx, dataset_id, lifted_by=lifted_by, reason=reason, also=also, reissue=reissue
            )
            every = dataset_blocks.blocks_of(tx, dataset_id, also=also)
            roots = _root_names(every)
            closed = takedown_causes.closed_with(
                tx, roots, {dataset_id, *also, *(block.dataset_id for block in every)}
            )
            if unknown := sorted(set(reissue) - closed):
                raise NotClosed(
                    f"no takedown of {dataset_id} keeps {', '.join(unknown)} closed: name a version "
                    "as `stays_closed` gives it, with the dataset it was taken down in"
                )
            before = takedown_causes.freed_at(tx, closed)
            takedown_causes.free_made_from(
                tx, roots | _root_names(derived), freed_by=lifted_by, reason=reason
            )
            takedown_causes.free_rows(tx, reissue, roots, freed_by=lifted_by, reason=reason)
            freed = takedown_causes.freed_at(tx, closed)
            figures = _figures_withheld(
                tx, {dataset_id, *also, *(block.dataset_id for block in (*every, *derived))}
            )
            if not own and not reissue and freed.keys() == before.keys():
                raise NotBlocked(
                    f"{dataset_id} has no block"
                    if not every
                    else f"the block of {dataset_id} was lifted at {every[-1].lifted_at}",
                    figures=figures,
                )
            try:
                alike = blocked_alike(
                    tx,
                    also | dataset_blocks.built_from(tx, dataset_id),
                    dataset_blocks.blocked_since(tx, None),
                )
            except ReleaseNotBound:
                # The line of the command says that the release was not read.
                alike = set[str]()
            versions = {*(block.version_id for block in (*own, *derived)), *reissue}
            v2_versions.mark_stale_where_latest(tx, sorted(versions))
            lifted = LiftedBlock(
                blocks=own,
                derived=derived,
                next_build={
                    block.version_id: _next_build(tx, block.version_id, serving) for block in own
                },
                still_refused_by=dataset_blocks.refusing_block(tx, dataset_id, also=also | alike),
                freed=sorted(freed),
                stays_closed=takedown_causes.standing(tx, closed),
                blocked_by=takedown_causes.blocked_by(tx, freed),
                figures=figures,
            )
            if not apply:
                raise _DryRun
    except _DryRun:
        pass
    assert lifted is not None
    return lifted


def _figures_withheld(tx: Transaction, dataset_ids: Collection[str]) -> FiguresWithheld:
    """What withholds the figures of `dataset_ids` in `tx`, by the comparison Search makes
    (`dataset_content.withdrawn_names`). Search shows no figure of a dataset made from others, so
    one of those counts under its own id alone."""
    ids, names, not_told = set(dataset_ids), set[str](), set[str]()
    withdrawn = v2_versions.read_withdrawn_datasets(tx)
    contents: dict[str, frozenset[str]] = {}
    try:
        contents = {each.id: known_names(each) for each in withdrawn}
        known = v2_versions.known_datasets(tx, {each: {each} for each in ids})
        for each in known:
            names |= known_names(each)
            if each.definitions and not known_names(each) and not made_from_others(each):
                not_told.add(each.id)
        if not any(each.definitions or each.names for each in known):
            not_told |= ids
    except ReleaseNotBound:
        not_told |= ids
    by, elsewhere = dict[str, v2_versions.WithheldUntil](), list[str]()
    for each in withdrawn:
        shared = names & contents.get(each.id, frozenset())
        if ids & each.ids or shared:
            by[each.id] = each.until
            if not ids & each.ids and not read_names(shared):
                elsewhere.append(each.id)
    return FiguresWithheld(by=by, other_sources=elsewhere, not_told=sorted(not_told))


def _names_of(tx: Transaction, pairs: Iterable[tuple[str, str]]) -> dict[str, frozenset[str]]:
    """The names a block keeps of the content of each dataset of `pairs` (`set_blocks`), with the
    sources that each version was read from, and none with no graph release bound. An id that a
    definition imports to and that nothing was stored under has those of the definition, which is
    blocked with it."""
    pairs = set(pairs)
    datasets = {dataset for dataset, _ in pairs}
    known = v2_versions.known_datasets(tx, {each: {each} for each in datasets})
    read: dict[str, set[frozenset[str]]] = {each: {frozenset()} for each in datasets}
    for dataset, trace in v2_versions.recorded_traces(tx, pairs):
        read[dataset].add(frozenset(source_refs_of(trace)))
    try:
        names = {
            each.id: frozenset().union(*(known_names(each, sources=its) for its in read[each.id]))
            for each in known
        }
    except ReleaseNotBound:
        return {}
    undefined = {each.id for each in known if not each.definitions}
    its = linked_ids(tx, datasets - undefined) if undefined else {}
    for each in undefined:
        names[each] = names[each].union(
            *(names[dataset] for dataset, ids in its.items() if each in ids.own)
        )
    return names


def _root_names(blocks: Iterable[DatasetBlock]) -> set[str]:
    """The names a cause can give the version each block was set for: a `cv_`, or the v1 pair."""
    return {
        name
        for block in blocks
        for name in (block.version_id, pair_name((block.dataset_id, block.version_id)))
    }


def _ids_to_lift(tx: Transaction, dataset_id: str) -> frozenset[str]:
    """The ids of the dataset (`DatasetIds.own`), with those of each blocked dataset that imports
    to one of them. A v2 id does not lead to the v1 definition by itself, so the blocked datasets
    are read."""
    own = dataset_ids(tx, [dataset_id])[dataset_id].own
    blocked = dataset_ids(tx, dataset_blocks.standing(tx))
    return own.union(*(each.own for each in blocked.values() if each.own & own))


def _next_build(tx: Transaction, version_id: str, serving: ServingRelease | None) -> NextBuild:
    version = v2_versions.get_version(tx, version_id)
    sources = v2_versions.version_sources(tx, version_id)
    if serving is None or version is None or version.inputs or not sources:
        return "not_known"
    by_release = [source for source in sources if source.known_by == "release"]
    if any(source.revision != serving.revision(source.source) for source in by_release):
        return "source_changed"
    return "same_withdrawn_version" if len(by_release) == len(sources) else "not_known"


def reconcile_withdrawn(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    tombstone: bool,
    verified_by: str,
    versions: Sequence[str] | None = None,
) -> Reconciled:
    """Bring the objects of withdrawn versions to tombstones, or check them, and write each
    version's purge row (`withdrawals.insert_purge`, naming `verified_by`) once a pass finds
    every registered and listed name in both buckets a tombstone. `versions` names the versions
    to look at, each withdrawn one of them purged or not; `None` means every withdrawal with no
    purge row and every version purged in the last `RELIST_AFTER_PURGE`. It reads no version
    row, so a version whose row is gone is covered. A listing, read or write that fails is
    logged and listed in `failed`.

    With `tombstone` set it writes a tombstone under every name first, then checks. Without,
    it is `recover`'s check: it writes no object, and reports each name that is not a
    tombstone.

    Raises:
        ValueError: `buckets` lacks a tier, so no purge can be proven.
    """
    _require_every_tier(buckets)
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        unpurged = {row.version_id: row for row in withdrawals.unpurged(tx, versions)}
        if versions is None:
            purged = withdrawals.purged_within(tx, RELIST_AFTER_PURGE)
        else:
            purged = [
                row.version_id
                for row in v2_versions.withdrawals_of(tx, sorted(set(versions)))
                if row.version_id not in unpurged
            ]
    outcome = Reconciled()
    for version_id in sorted(set(unpurged) | set(purged)):
        if tombstone:
            _pass(store, buckets, version_id, tombstone=True, into=outcome)
        live: list[str] = []
        listed_at, clean = _pass(
            store, buckets, version_id, tombstone=False, into=outcome, live=live
        )
        row = unpurged.get(version_id)
        if row is None:
            outcome.late += live
            continue
        outcome.found += live
        if not clean:
            outcome.unpurged.append(version_id)
            continue
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            withdrawals.insert_purge(
                tx,
                version_id=version_id,
                withdrawn_at=row.withdrawn_at,
                listed_at=listed_at,
                verified_by=verified_by,
            )
        outcome.purged.append(version_id)
    return outcome


def _require_every_tier(buckets: Mapping[Tier, NamedDeletes]) -> None:
    missing = sorted(tier.value for tier in Tier if tier not in buckets)
    if missing:
        raise ValueError(f"a purge needs every bucket, and {', '.join(missing)} is missing")


def _pass(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    version_id: str,
    *,
    tombstone: bool,
    into: Reconciled,
    live: list[str] | None = None,
) -> tuple[datetime, bool]:
    """One pass over the version's names: those registered for it or for a build derived from
    it, and those a listing of those versions' prefixes finds, in each bucket. With
    `tombstone` set, write a tombstone under each name that is not one; without, add each
    listed object that is not a tombstone to `live`. A name that a build registered after a lift
    freed the version is that build's and is left alone, as is every name once a build issued the
    version again. Return the database clock read before the first listing, and whether every
    listing and read succeeded and every name was a tombstone."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        listed_at = withdrawals.database_clock(tx)
        registered = write_grants.registered_writes(tx, version_id)
    prefixes = sorted({version_id, *(write.version_id for write in registered)})
    clean = True
    listings: dict[Tier, set[str]] = {tier: set() for tier in Tier}
    for tier, listed in listings.items():
        for prefix in prefixes:
            try:
                listed.update(buckets[tier].names(f"{prefix}/"))
            except GoogleAPICallError:
                logger.exception("listing %s objects of %s failed", tier.value, prefix)
                into.failed.append(f"{tier.value}:{prefix}/")
                clean = False
    # Read after the listings: a build registers a name before it writes the object, so each object
    # listed that a build of the freed version wrote is registered by now.
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if not takedown_causes.closed(tx, [version_id]):
            return listed_at, False
        freed = takedown_causes.freed_at(tx, [version_id]).get(version_id)
        rebuilt = set() if freed is None else write_grants.registered_since(tx, version_id, freed)
    for tier, listed in listings.items():
        bucket = buckets[tier]
        names = {write.object_name for write in registered if write.tier == tier.value}
        names = {name for name in names | listed if (tier.value, name) not in rebuilt}
        for name in sorted(names):
            entry = f"{tier.value}:{name}"
            try:
                if bucket.is_tombstone(name):
                    continue
                if tombstone and bucket.tombstone(name):
                    into.tombstoned.append(entry)
                    if name in listed:
                        into.overwritten.append(entry)
            except GoogleAPICallError:
                logger.exception("writing or reading the tombstone of %s failed", entry)
                into.failed.append(entry)
                clean = False
                continue
            if not tombstone:
                clean = False
                if name in listed and live is not None:
                    live.append(entry)
    return listed_at, clean


def unwithdrawn_revocations(store: DatasetStore) -> list[pinned_map.PinnedPair]:
    """Every v1 revocation of a pair whose kept v2 version has no withdrawal
    (`pinned_map.revoked_unwithdrawn`), for the `recover` task to report: a revocation
    written outside `take_down`, which an `admin takedown` of the version pairs."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        return pinned_map.revoked_unwithdrawn(tx)


__all__ = [
    "API_VERSION",
    "RELIST_AFTER_PURGE",
    "TAKEDOWN_TIME_LIMIT",
    "VERSION_ID",
    "ApiTakedown",
    "HeldByV2",
    "LiftedBlock",
    "NextBuild",
    "NotBlocked",
    "NotClosed",
    "Reconciled",
    "Takedown",
    "TakedownLockTimeout",
    "TakedownRefused",
    "left_public",
    "lift_block",
    "planned_api_takedown",
    "planned_closure",
    "planned_ids",
    "reconcile_withdrawn",
    "take_down",
    "take_down_api",
    "unwithdrawn_revocations",
]
