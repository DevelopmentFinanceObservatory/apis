"""Taking a version down with the source rows that are wrong in it, all that is made from it and
every stored version that has one of those rows (`datasets-maintenance admin takedown`), and
proving that the objects of a withdrawn version are tombstones (`recover`).

A withdrawal is of source rows: a variable, and optionally places, periods and a source
(`withheld_rows`). The version an operator names, the root, is one that shows them. While its block
stands, every build refuses a source row that matches (`frames.withheld`), for whatever dataset.

The takedown closes versions in two transactions, `take_down` and `withdraw_matches`, and
overwrites their files after each. The caller searches the stored versions between the two
(`versions.storage.matching_versions`), which takes minutes and runs without a lock. The figure an
operator reported is closed before that. The rows are in force from then on, so no build publishes
one while the search runs, and the search is whole. A run that ends between the two
is finished by the same command.

1. Each transaction takes the retention lock exclusive (`v2_versions.lock_retention`), which every
   transaction that commits a fact assuming a version is available takes shared: a publication, a
   name registration, a pinned map row. While it waits for the lock or has it, all of them wait.
   So the whole transaction, every lock wait and statement together, has `TAKEDOWN_TIME_LIMIT`
   unless the operator gives another. Past it the run fails with `TakedownLockTimeout`, writing
   nothing, and a rerun goes on. Under the lock it reads what is made from the versions named
   (`_closure`): the v2 versions computed from one, directly or through others, the v1 groupings
   and cuts, and what the version map binds to any of them. A derived publication that committed
   first is in it, and one that comes later reads the withdrawal of its direct input. It then takes
   the write lock of each (`write_grants.lock_version_writes`), the advisory lock every writer takes
   to register the names it writes, and each row lock (`v2_versions.lock_versions`), both in id
   order, and inserts a `withdrawal` row for each. A registration that committed first is one the
   next part finds. One that comes second reads the withdrawal and registers nothing. So the names
   a withdrawn version can ever have are closed when its withdrawal commits.

   The root's row has the run's `withdrawn_by`, `reason` and `replaced_by`. A version closed for its
   rows has `rows:<root>` in `withdrawn_by`, and one made from another `lineage:<root>`
   (`v2_versions.INHERITED`). A replacement is checked by the run that closes the root: it needs a
   version row, no withdrawal, and not to be made from the root, since each would send `next` to a
   `404` or a `410`. A repeat has to name the same one. The transaction also writes the v1
   revocation of each v1 pair, marks stale every dataset whose `latest_version` it withdrew, takes
   the numbers out of the stored facts, ends every live `hold` row of a version with no `kept_at`,
   and fails every live file job with the `410` a build of it fails with. `latest_version` stays, so
   route 8 builds a stale dataset again.

   A match that is the replacement, or that the replacement is made from, is not closed, since that
   would withdraw what the root's readers are sent to. The caller names it (`closing_with`).

   The first transaction puts the rows in force and blocks the dataset of the root
   (`dataset_blocks.set_blocks`). The rows count while that block stands, so `lift_block` ends both.
   Another dataset is not blocked: its builds are refused by the rows they read, and one that reads
   none of them publishes. With `source_corrected` the block is written lifted, and refuses only a
   build that began reading before it.

   It records why it closed each id (`takedown_causes.record`), which `lift_block` reads to free the
   ids that a build may issue again. A run that names a root which a lift freed or a build issued
   again is refused unless it says `again`. One whose block was lifted while the root stays closed
   finishes the files and closes nothing (`Takedown.searches`).

   It also records that a search has begun (`takedown_searches.start`), and `finish_search` deletes
   that once a search has left nothing to decide. `recover` names the ones that stay.
2. The objects (`reconcile_withdrawn`). For every version closed, each name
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
every tier. A repeated takedown closes what has a row and stood until then, and tombstones what
landed under its versions' prefixes since the first.
Components, pages and shares drawn on a withdrawn version, and cached copies at the edge, are
outside this module. `planned_takedown` and `planned_matches` name what a run would close, writing
nothing.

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
from itertools import batched
from typing import Literal

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.identities.dataset_ids import blocked_alike, dataset_ids, linked_ids
from dfo_apis.datasets.serving.builds.admission import job_withdrawal_problem
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.operations.jobs import fail_live_file_jobs
from dfo_apis.datasets.versions.storage.matching_versions import without_an_input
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
    takedown_searches,
    v2_versions,
    withdrawals,
    withheld_rows,
    write_grants,
)
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.takedown_causes import Cause, IdState, pair_name
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.binding.release import ReleaseNotBound
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")
API_VERSION = re.compile(r"spec_[0-9a-f]{32}@cv_[0-9a-f]{32}")
"""How an operator names a version of version 1: its id is the digest of the rows alone, which two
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


_IDS_PER_READ = 200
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
        with store.transaction() as tx:
            yield v2_versions.TimeLimited(tx, time_limit)
    except Exception as exc:
        if isinstance(exc, v2_versions.TimeLimitPassed) or extract_sqlstate(exc) == _QUERY_CANCELED:
            raise TakedownLockTimeout(run, waits[-1], time_limit, repeat=repeat) from exc
        raise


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
    """What the takedown of `root` did, or would do. `first` says that no
    takedown named it before, or that it is public. `rows` are the source rows it withdraws, and
    `added_rows` those of them that no earlier run named, and
    `replaced_rows` those it withdrew before this run gave others. `withdrawn` are the v2 versions
    this run closed and `already` those closed before, `revoked` and `already_revoked` the same of
    the v1 pairs, and `stale` the datasets it marked stale. `blocks` has each block of the root as it
    stands after the run, and `blocked` those of their datasets that one blocks under any of its ids. `searches` says whether the rows are in force for this run, so that its
    caller is to close the stored versions that have one (`withdraw_matches`). It is false for a
    repeat after a lift, which finishes the files alone.

    `tombstoned` are the tombstones written as `tier:name`, `soft_deleted` the pinned objects one
    replaced, whose old generation the operator removes, and `failed` each listing, read or write
    that failed. `withdrawing` are the versions that have no purge row.

    `search_started` is when the run recorded that it searches. `reopens` says that this is a plan of
    a run that blocks the dataset again, so its lifted blocks say nothing of `until`."""

    root: str
    replaced_by: str | None = None
    first: bool = True
    searches: bool = True
    rows: Set[WithheldRows] = frozenset()
    added_rows: Set[WithheldRows] = frozenset()
    replaced_rows: Set[WithheldRows] = frozenset()
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    revoked: list[Pair] = field(default_factory=list)
    already_revoked: list[Pair] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    blocks: list[DatasetBlock] = field(default_factory=list)
    blocked: Set[str] = frozenset()
    names_added: Sequence[str] = ()
    search_started: datetime | None = None
    reopens: bool = False
    tombstoned: list[str] = field(default_factory=list)
    soft_deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    withdrawing: list[str] = field(default_factory=list)

    @property
    def versions(self) -> list[str]:
        """Every v2 version closed."""
        return [*self.withdrawn, *self.already]

    @property
    def pairs(self) -> set[Pair]:
        """Every v1 pair closed."""
        return {*self.revoked, *self.already_revoked}

    @property
    def references(self) -> set[VersionReference]:
        return {*self.versions, *self.pairs}

    @property
    def until(self) -> datetime | None:
        """When the last block of the root was lifted, `None` while one stands or before there is
        any. A version published since was read from the source as it is after the lift."""
        if self.reopens:
            return None
        lifted = [each.lifted_at for each in self.blocks if each.lifted_at is not None]
        return max(lifted) if lifted and len(lifted) == len(self.blocks) else None


type Pair = tuple[str, str]
"""A v1 version: its dataset and its content version."""


def content_version(root: str) -> str:
    """The `cv_` of `root`, which can be a v1 `DATASET@VERSION`. Rows and blocks go by it."""
    return root.rpartition("@")[2]


def _pair(root: str) -> Pair | None:
    dataset, _, version = root.rpartition("@")
    return (dataset, version) if dataset else None


@dataclass(frozen=True)
class _Closure:
    """The v2 `versions` and the v1 `pairs` that one takedown closes. `equal` are those of them that
    the version map binds to one that was named, so they have its rows, and the rest is made from
    one of the others."""

    versions: Set[str]
    pairs: Set[Pair]
    equal: Set[VersionReference]


def _closure(tx: Transaction, named: Iterable[VersionReference]) -> _Closure:
    """`named` with all that is made from one of them: the v2 versions that have one among their
    inputs at any depth, the v1 groupings and cuts, and what the version map binds to any of these.
    An analysis of `/api` is not closed separately. Its reads withhold it by what it was computed
    from (`ops_proofs.withdrawn_frame`)."""
    named = set(named)
    versions = {each for each in named if isinstance(each, str)}
    pairs = {each for each in named if not isinstance(each, str)}
    equal: set[VersionReference] = {
        *pinned_map.versions_of_pairs(tx, pairs),
        *pinned_map.pairs_of_versions(tx, versions),
    } - named
    size = -1
    while size != (size := len(versions) + len(pairs)):
        versions |= pinned_map.versions_of_pairs(tx, pairs)
        versions |= set(v2_versions.derived_from(tx, sorted(versions)))
        pairs |= pinned_map.pairs_of_versions(tx, versions)
        pairs |= pinned_map.groupings_of(tx, pairs)
    return _Closure(versions, pairs, equal)


def _without_reissued(tx: Transaction, root: str, closure: _Closure) -> _Closure:
    """`closure` without what a build issued again since the takedown of `root` closed it, which a
    repeat leaves public. One that still has a withdrawn row is found by its rows, and one that only
    another takedown closed is closed by this one."""
    states = takedown_causes.takedown_ids(tx, root, ())
    left = {each for each, it in states.items() if it.state == "public" and it.reissued}
    left.discard(root)
    return replace(
        closure,
        versions=closure.versions - left,
        pairs={each for each in closure.pairs if pair_name(each) not in left},
    )


def _refuse_repeat(root: str, state: IdState, *, again: bool) -> None:
    """Refuse the takedown of a `root` that a lift freed or a build issued again since an earlier
    one, unless `again`.

    Raises:
        TakedownRefused: It was, and `again` is false.
    """
    if again:
        return
    if state.state == "public" and state.reissued:
        raise TakedownRefused(
            f"{root} was taken down before and issued again after a lift, so this can be a repeat "
            "of the earlier command: run it with --again to take down the version that stands now"
        )
    if state.state == "freed":
        raise TakedownRefused(
            f"a lift freed {root}, so the next build can issue it again: run the command with "
            "--again to close it and block its dataset again"
        )


def _begin(
    tx: Transaction,
    root: str,
    *,
    rows: Collection[WithheldRows],
    replaced_by: str | None,
    source_corrected: bool,
    again: bool,
) -> Takedown:
    """What a run over `root` starts from, once the checks passed. It writes nothing.

    Raises:
        TakedownRefused: `take_down` refuses the run.
    """
    pair, version = _pair(root), content_version(root)
    stored = withheld_rows.of_version(tx, version)
    withdrawal = v2_versions.get_withdrawal(tx, root) if pair is None else None
    given = frozenset(replace(each, version_id=version) for each in rows)
    if pair is None and withdrawal is None:
        if v2_versions.get_version(tx, root) is None:
            raise TakedownRefused(f"{root} has no version row and no withdrawal")
        _check_replacement(tx, root, replaced_by)
    elif withdrawal is not None and withdrawal.replaced_by != replaced_by:
        raise TakedownRefused(
            f"{root} was withdrawn with replaced_by={withdrawal.replaced_by}, and a withdrawal is "
            "kept as written"
        )
    elif pair is not None and not pinned_map.is_recorded(tx, pair):
        raise TakedownRefused(f"no version behind /api is recorded as {root}")
    state = takedown_causes.takedown_ids(tx, root, [])[root]
    _refuse_repeat(root, state, again=again)
    blocks = _blocks(tx, root)
    # Another takedown can have closed the root before one names it.
    first = root not in takedown_causes.closed(tx, [root]) or not (
        blocks
        or (withdrawal is not None and v2_versions.takedown_root(withdrawal.withdrawn_by) is None)
    )
    searches = (
        again
        or first
        or any(each.lifted_at is None for each in blocks)
        or (
            source_corrected
            and any(each.lift_reason == dataset_blocks.SOURCE_CORRECTED for each in blocks)
        )
    )
    if given and given != stored and not searches:
        raise TakedownRefused(
            f"the block of {root} was lifted, so its rows are in force no more: run the command "
            "with --again to withdraw these"
        )
    # A repeat adds the rows it gives, so that a mistyped one ends the refusal of none. Two v1
    # datasets can have the version, and then the rows of the other one's takedown stay too.
    shared = any(
        each.lifted_at is None and each not in blocks
        for each in dataset_blocks.blocks_of_version(tx, version)
    )
    replaces = bool(given) and (first or again) and not shared
    kept = given if replaces else stored | given
    return Takedown(
        root=root,
        replaced_by=replaced_by,
        first=first,
        searches=searches,
        rows=kept,
        added_rows=given - stored,
        replaced_rows=stored - kept,
        blocks=blocks,
    )


def _blocks(tx: Transaction, root: str) -> list[DatasetBlock]:
    """The blocks that the takedown of `root` set."""
    pair = _pair(root)
    return [
        each
        for each in dataset_blocks.blocks_of_version(tx, content_version(root))
        if pair is None or each.dataset_id == pair[0]
    ]


def _check_replacement(tx: Transaction, root: str, replaced_by: str | None) -> None:
    """Refuse a replacement that a reader could not be sent to, when the run closes `root` first."""
    if replaced_by is None:
        return
    if replaced_by in v2_versions.derived_from(tx, [root]):
        raise TakedownRefused(
            f"replacement {replaced_by} is derived from {root}, so this takedown withdraws it"
        )
    if v2_versions.get_version(tx, replaced_by) is None:
        raise TakedownRefused(f"replacement {replaced_by} has no version row")
    if v2_versions.get_withdrawal(tx, replaced_by) is not None:
        raise TakedownRefused(f"replacement {replaced_by} is withdrawn")


def planned_takedown(
    store: DatasetStore,
    root: str,
    *,
    rows: Collection[WithheldRows] = (),
    replaced_by: str | None = None,
    source_corrected: bool = False,
    again: bool = False,
) -> Takedown:
    """What `take_down` would close now. It does not lock or write anything, so a version derived
    afterwards is not in it.

    Raises:
        ValueError: An id is not one of a version, or both are the same.
        TakedownRefused: `take_down` would refuse the run.
    """
    _check_ids(root, replaced_by)
    with store.transaction() as tx:
        outcome = _begin(
            tx,
            root,
            rows=rows,
            replaced_by=replaced_by,
            source_corrected=source_corrected,
            again=again,
        )
        _plan(tx, outcome, [_pair(root) or root], again=again)
        _read_blocks(tx, outcome)
        outcome.reopens = again
    return outcome


def planned_matches(
    store: DatasetStore, root: str, matches: Collection[VersionReference]
) -> Takedown:
    """What `withdraw_matches` would close now. It writes nothing."""
    outcome = Takedown(root=root)
    with store.transaction() as tx:
        _plan(tx, outcome, matches)
    return outcome


def closing_with(
    store: DatasetStore, matches: Collection[VersionReference], version_id: str | None
) -> set[VersionReference]:
    """Those of `matches` whose closing would withdraw the public v2 version `version_id` too: itself,
    and each one that it is made from."""
    if version_id is None or not matches:
        return set()
    with store.transaction() as tx:
        if takedown_causes.closed(tx, [version_id]) or (
            version_id not in _closure(tx, matches).versions
        ):
            return set()
        return {each for each in matches if version_id in _closure(tx, [each]).versions}


def kept_public(
    store: DatasetStore,
    left_public: Collection[VersionReference],
    *,
    closing: Collection[VersionReference],
    closed: Set[VersionReference],
) -> set[VersionReference]:
    """The public versions that stay so because `left_public` do: those, and all that is made from
    them. What closes with one of `closing` is left out, and so is `closed`, which the takedown of
    the version named closes."""
    if not left_public:
        return set()
    with store.transaction() as tx:
        kept, gone = _closure(tx, left_public), _closure(tx, closing)
        left = {*kept.versions, *kept.pairs} - {*gone.versions, *gone.pairs} - closed
        withdrawn = takedown_causes.closed(tx, set(map(_name, left)))
    return {each for each in left if _name(each) not in withdrawn}


def record_matches(
    store: DatasetStore,
    outcome: Takedown,
    pairs: Collection[Pair],
    *,
    withdrawn_by: str,
    time_limit: timedelta = TAKEDOWN_TIME_LIMIT,
) -> None:
    """Record the takedown of `outcome` as a cause of each revoked v1 pair of `pairs` that has one of
    its rows, so that a lift of the takedown that revoked it does not serve it again. It closes
    nothing."""
    names = {pair_name(each) for each in pairs}
    waits: list[str] = []
    with _closing(
        store, waits, f"the versions that hold the rows of {outcome.root}", time_limit
    ) as tx:
        takedown_causes.record(
            tx,
            {Cause(each, outcome.root, "rows") for each in names},
            set_by=withdrawn_by,
            closed_now=(),
            again=True,
        )


def unrecorded(store: DatasetStore, root: str, pairs: Collection[Pair]) -> set[Pair]:
    """Those of the revoked `pairs` that the takedown of `root` is no standing cause of."""
    if not pairs:
        return set()
    with store.transaction() as tx:
        causes = takedown_causes.standing(tx, {pair_name(each) for each in pairs})
        closed = takedown_causes.closed(tx, {pair_name(each) for each in pairs})
    known = {name for name, each in causes.items() if any(cause.root == root for cause in each)}
    return {each for each in pairs if pair_name(each) in closed - known}


def finish_search(
    store: DatasetStore, outcome: Takedown, *, left_out: Collection[str] = ()
) -> None:
    """Record that the search of `outcome` left nothing to decide. `left_out` are the versions it did
    not compare because all they were made from was stored (`matching_versions.Matches`). One that
    still has its inputs once the matches are closed was reached by `withdraw_matches` if it is made
    from a match, since a withdrawn version is not deleted.

    Raises:
        TakedownRefused: One of `left_out` lost an input since, and is stored and not withdrawn. The
            search is not finished.
    """
    with store.transaction() as tx:
        for ids in batched(sorted(left_out), _IDS_PER_READ):
            if without_an_input(tx, ids):
                raise TakedownRefused(
                    "a version that another was made from was deleted while the run searched, so "
                    "the other was not compared"
                )
        takedown_searches.finish(tx, outcome.root, started_at=outcome.search_started)


def _plan(
    tx: Transaction, outcome: Takedown, named: Iterable[VersionReference], *, again: bool = True
) -> None:
    closure = _closure(tx, named)
    if not again:
        closure = _without_reissued(tx, outcome.root, closure)
    closed = takedown_causes.closed(tx, closure.versions)
    revoked = pinned_map.revoked_pairs(tx, closure.pairs)
    outcome.withdrawn = sorted(closure.versions - closed)
    outcome.already = sorted(closed)
    outcome.revoked = sorted(closure.pairs - revoked)
    outcome.already_revoked = sorted(revoked)


def take_down(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    version_id: str,
    reason: str,
    withdrawn_by: str,
    rows: Collection[WithheldRows] = (),
    replaced_by: str | None = None,
    source_corrected: bool = False,
    again: bool = False,
    time_limit: timedelta = TAKEDOWN_TIME_LIMIT,
) -> Takedown:
    """Withdraw `version_id`, a `cv_` or a v1 `DATASET@VERSION`, with all that is made from it, put
    its `rows` in force, block its dataset, and tombstone the v2 files in `buckets`, as the module
    docstring describes. The rows given before stay, unless `again` or the first takedown of the
    version gives others. `source_corrected` says that the
    source has dropped the withdrawn numbers, so the block is written lifted and refuses only the
    builds that began before it. `again` takes down a version that was freed or issued again since
    an earlier takedown. `time_limit` bounds the withdrawing transaction as a whole.

    Raises:
        ValueError: `version_id` or `replaced_by` is not the id of a version, they are the same,
            `reason` or `withdrawn_by` is empty, `withdrawn_by` starts with a prefix of
            `v2_versions.INHERITED`, or `buckets` lacks a tier.
        TakedownRefused: the checks refused the run, which wrote nothing.
        TakedownLockTimeout: the transaction passed its time limit, and wrote nothing.
    """
    _check_ids(version_id, replaced_by)
    _check_run(buckets, reason=reason, withdrawn_by=withdrawn_by)
    pair, version = _pair(version_id), content_version(version_id)
    waits: list[str] = []
    with _closing(store, waits, version_id, time_limit) as tx:
        outcome = _begin(
            tx,
            version_id,
            rows=rows,
            replaced_by=replaced_by,
            source_corrected=source_corrected,
            again=again,
        )
        closure = _closure(tx, [pair or version_id])
        if outcome.searches:
            if not again:
                closure = _without_reissued(tx, version_id, closure)
            outcome.search_started = takedown_searches.start(
                tx,
                version_id,
                reason=reason,
                set_by=withdrawn_by,
                replaced_by=replaced_by,
                source_corrected=source_corrected,
                anew=again or outcome.first,
            )
            if outcome.replaced_rows or outcome.rows:
                withheld_rows.replace_rows(tx, version, outcome.rows, set_by=withdrawn_by)
            _close(
                tx,
                outcome,
                closure,
                rows_of={pair or version_id, *closure.equal},
                reason=reason,
                withdrawn_by=withdrawn_by,
                waits=waits,
                then=lambda: _block(
                    tx,
                    outcome,
                    set_by=withdrawn_by,
                    source_corrected=source_corrected,
                    again=again,
                ),
                again=again,
            )
        else:
            _plan(tx, outcome, [pair or version_id])
            outcome.withdrawn, outcome.revoked = [], []
            _read_blocks(tx, outcome)
        # Those that an earlier run closed for the rows too, since it can have left a file.
        closed = takedown_causes.closed_by(tx, version_id)
    earlier = {each for each in closed if _pair(each) is None}
    _overwrite(store, buckets, outcome, sorted({*outcome.versions, *earlier}))
    return outcome


def withdraw_matches(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    outcome: Takedown,
    matches: Collection[VersionReference],
    *,
    reason: str,
    withdrawn_by: str,
    source_corrected: bool = False,
    time_limit: timedelta = TAKEDOWN_TIME_LIMIT,
) -> None:
    """Close the stored versions `matches` that have a row of `outcome`
    (`versions.storage.matching_versions`) with all that is made from them, add them to it, and
    tombstone their v2 files. The rows are in force since `take_down`, so no build has published
    another since. A v2 one says in `withdrawn_by` which takedown closed it for its rows
    (`v2_versions.ROWS_PREFIX`).

    Raises:
        TakedownRefused: A lift ended the block of the root since, or the replacement would close
            too. The run wrote nothing.
        TakedownLockTimeout: the transaction passed its time limit, and wrote nothing.
    """
    _check_run(buckets, reason=reason, withdrawn_by=withdrawn_by)
    if not matches:
        return
    root, found = outcome.root, Takedown(root=outcome.root)
    waits: list[str] = []
    with _closing(store, waits, f"the versions that hold the rows of {root}", time_limit) as tx:
        if not source_corrected and not takedown_causes.root_blocked(tx, root):
            raise TakedownRefused(
                f"the block of {root} was lifted while the run searched, so its rows are in force "
                "no more"
            )
        closure = _closure(tx, matches)
        better = outcome.replaced_by
        if better is not None and better in closure.versions - takedown_causes.closed(tx, [better]):
            raise TakedownRefused(
                f"the replacement {better} is made from one of these versions now"
            )
        _close(
            tx,
            found,
            closure,
            rows_of={*matches, *closure.equal},
            reason=reason,
            withdrawn_by=withdrawn_by,
            waits=waits,
        )
    _overwrite(store, buckets, outcome, found.versions)
    known, revoked = set(outcome.versions), outcome.pairs
    outcome.withdrawn += found.withdrawn
    outcome.already += [each for each in found.already if each not in known]
    outcome.revoked += found.revoked
    outcome.already_revoked += [each for each in found.already_revoked if each not in revoked]
    outcome.stale = sorted({*outcome.stale, *found.stale})


@contextmanager
def _closing(
    store: DatasetStore, waits: list[str], what: str, time_limit: timedelta
) -> Generator[Transaction]:
    """A `limited_transaction` that has the retention lock exclusive."""
    waits.append("the retention lock")
    with limited_transaction(
        store,
        waits,
        run=f"the takedown of {what}",
        time_limit=time_limit,
        repeat=_REPEAT_LONGER,
    ) as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        yield tx


def _check_run(buckets: Mapping[Tier, NamedDeletes], *, reason: str, withdrawn_by: str) -> None:
    if not reason.strip() or not withdrawn_by.strip():
        raise TakedownRefused("a takedown needs a reason and who took it down")
    if withdrawn_by.startswith(v2_versions.INHERITED):
        raise TakedownRefused(f"{withdrawn_by!r} names a withdrawal that another one brought")
    _require_every_tier(buckets)


def _close(
    tx: Transaction,
    outcome: Takedown,
    closure: _Closure,
    *,
    rows_of: Set[VersionReference],
    reason: str,
    withdrawn_by: str,
    waits: list[str],
    then: Callable[[], Collection[str]] = tuple,
    again: bool = False,
) -> None:
    """Withdraw and revoke what `closure` has, for the takedown of `outcome.root`, and record it in
    `outcome`. `rows_of` are those closed for their rows, and the rest is made from one of them.
    `then` runs once the withdrawals are written and before why each id closed is recorded. It
    returns the datasets to mark stale with those whose latest version is withdrawn. Each lock
    it is about to wait for is appended to `waits`, so the last entry names the one a timeout met."""
    root = outcome.root
    versions = sorted(closure.versions)
    waits.append(f"the write locks of {_some(versions)}")
    write_grants.lock_version_writes(tx, versions)
    # The replacement's row is locked in the same id-ordered pass.
    locked = sorted({*versions, *([outcome.replaced_by] if outcome.replaced_by else [])})
    waits.append(f"the version rows of {_some(locked)}")
    v2_versions.lock_versions(tx, locked)
    for version_id in versions:
        inserted = v2_versions.insert_withdrawal(
            tx,
            version_id=version_id,
            withdrawn_by=withdrawn_by
            if version_id == root
            else f"{v2_versions.ROWS_PREFIX}{root}"
            if version_id in rows_of
            else f"{v2_versions.LINEAGE_PREFIX}{root}",
            reason=reason,
            replaced_by=outcome.replaced_by if version_id == root else None,
        )
        (outcome.withdrawn if inserted else outcome.already).append(version_id)
    v2_versions.drop_figures(tx, versions)
    waits.append("the v1 version rows")
    revoked = pinned_map.revoke_pairs(tx, [(*pair, reason) for pair in sorted(closure.pairs)])
    outcome.revoked = sorted(revoked)
    outcome.already_revoked = sorted(closure.pairs - revoked)
    open_now = then()
    if outcome.withdrawn or open_now:
        waits.append("the dataset rows whose latest version the closure has")
        outcome.stale = v2_versions.mark_stale_where_latest(
            tx, outcome.withdrawn, datasets=open_now
        )
    takedown_causes.record(
        tx,
        {
            Cause(_name(each), root, "rows" if each in rows_of else "made_from")
            for each in (*versions, *closure.pairs)
        },
        set_by=withdrawn_by,
        closed_now={*outcome.withdrawn, *map(pair_name, revoked)},
        again=again,
    )
    # With no block left to lift, as after `source_corrected`, no lift comes later to free them.
    takedown_causes.free_unnamed(
        tx, [root], freed_by=withdrawn_by, reason=dataset_blocks.SOURCE_CORRECTED
    )
    waits.append("the hold and file job rows of the closure")
    for withdrawal in v2_versions.withdrawals_of(tx, versions):
        v2_versions.release_unkept_holds(tx, withdrawal.version_id)
        fail_live_file_jobs(
            tx,
            version_id=withdrawal.version_id,
            problem=job_withdrawal_problem(tx, withdrawal, subject=withdrawal.version_id),
        )


def _name(reference: VersionReference) -> str:
    return reference if isinstance(reference, str) else pair_name(reference)


def _some(ids: Sequence[str]) -> str:
    more = len(ids) - 5
    return ", ".join(ids[:5]) + (f" and {more} more" if more > 0 else "")


def _block(
    tx: Transaction, outcome: Takedown, *, set_by: str, source_corrected: bool, again: bool
) -> frozenset[str]:
    """Block the dataset of the root, for as long as its rows are in force. Return every id of it for
    a first run with `source_corrected`: Search shows the numbers of a v1 id once a later
    build of its `/v2` dataset is sound (`api_heads.REVOKED_BEHIND_API`)."""
    pair, version = _pair(outcome.root), content_version(outcome.root)
    pairs = dataset_blocks.v2_pairs(tx, [version]) if pair is None else [pair]
    names = _names_of(tx, pairs)
    now = again or outcome.first
    dataset_blocks.set_blocks(
        tx,
        pairs,
        set_by=set_by,
        source_corrected=source_corrected,
        closed_now=[version] if now else [],
        names=names,
    )
    outcome.names_added = dataset_blocks.add_names(tx, pairs, names)
    _read_blocks(tx, outcome)
    if not (source_corrected and now):
        return frozenset()
    ids = dataset_blocks.ids_of(tx, [dataset for dataset, _ in pairs])
    return frozenset().union(*ids.values())


def _read_blocks(tx: Transaction, outcome: Takedown) -> None:
    outcome.blocks = _blocks(tx, outcome.root)
    outcome.blocked = dataset_blocks.blocked_datasets(tx, [b.dataset_id for b in outcome.blocks])


def _overwrite(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    outcome: Takedown,
    versions: Sequence[str],
) -> None:
    """Tombstone the files of the withdrawn `versions` and record it in `outcome`."""
    done = reconcile_withdrawn(
        store, buckets, tombstone=True, verified_by="admin takedown", versions=versions
    )
    outcome.tombstoned += done.tombstoned
    pinned = f"{Tier.pinned.value}:"
    outcome.soft_deleted += [each for each in done.overwritten if each.startswith(pinned)]
    outcome.failed += done.failed
    with store.transaction() as tx:
        outcome.withdrawing += [row.version_id for row in withdrawals.unpurged(tx, versions)]


def _check_ids(version_id: str, replaced_by: str | None) -> None:
    if VERSION_ID.fullmatch(version_id) is None and API_VERSION.fullmatch(version_id) is None:
        raise TakedownRefused(f"{version_id!r} is not a cv_ id or DATASET@VERSION")
    if replaced_by is None:
        return
    if VERSION_ID.fullmatch(replaced_by) is None:
        raise TakedownRefused(f"{replaced_by!r} is not a cv_ id")
    if replaced_by == version_id:
        raise TakedownRefused("a version cannot replace itself")
    if _pair(version_id) is not None:
        raise TakedownRefused("a version behind /api has no replacement: its refusal links to none")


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
    causes that keep each of the others. `closed_for` has the causes that kept each freed id closed
    until this lift, and leaves out one that an earlier lift freed. `rows` has the source rows named
    for each version of the blocks. `blocked_by` has, for each freed id that a block still
    keeps closed, the datasets blocked, such as that of another version that closed it.
    `unfinished_searches` are the versions of the dataset whose takedown has not finished with the
    other versions that have its rows. The lift ends the search of each one that no block keeps.
    `figures` is what withholds the figures once the lift is done."""

    blocks: list[DatasetBlock]
    derived: list[DatasetBlock]
    next_build: Mapping[str, NextBuild]
    still_refused_by: DatasetBlock | None
    freed: list[str]
    issued_again: list[str]
    stays_closed: Mapping[str, list[Cause]]
    blocked_by: Mapping[str, list[str]]
    closed_for: Mapping[str, list[Cause]]
    rows: Mapping[str, RowsAfterLift]
    figures: FiguresWithheld
    unfinished_searches: Sequence[str] = ()


@dataclass(frozen=True)
class RowsAfterLift:
    """The source rows named for a version of a lift, and the datasets whose block for that version
    still stands, `blocked`. Without one, builds may read the rows again."""

    rows: Set[WithheldRows]
    blocked: list[str]


def _rows_after(tx: Transaction, lifted: Iterable[DatasetBlock]) -> dict[str, RowsAfterLift]:
    """The rows named for each version whose blocks `lifted` have ended in `tx`."""
    return {
        version: RowsAfterLift(
            rows,
            sorted(
                each.dataset_id
                for each in dataset_blocks.blocks_of_version(tx, version)
                if each.lifted_at is None
            ),
        )
        for version in sorted({each.version_id for each in lifted})
        if (rows := withheld_rows.of_version(tx, version))
    }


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
    confirm: Callable[[LiftedBlock], None] = lambda _: None,
) -> LiftedBlock:
    """Lift the block of `dataset_id` and those its takedowns put on datasets derived from it
    (`dataset_blocks.lift`), so their next request builds: each one whose latest version is
    withdrawn is marked stale, and so is the dataset itself, under each `/v2` id it has. The blocks
    of a v1 dataset and of the v2 ids its definition imports to are lifted together, whichever of
    them is `dataset_id` (`_ids_to_lift`). Without `apply` the same statements run and are rolled
    back. `confirm` is called with the result before anything is committed, and what it raises rolls
    the lift back.
    `serving` is the release `next_build` compares with, `None` when it could not be read. The ids
    of `LiftedBlock.figures` need the graph release bound.

    The withdrawals stay, and the lift frees ids that the next build may issue again. An id made
    from a version taken down is free once every block of that version is lifted. One that was
    named in a takedown, or that holds the same rows, is freed only when `reissue` names it, by its
    `cv_` or as `DATASET@VERSION`, which works after the blocks are lifted too. It ends the search of
    each takedown that no block keeps, one with `source_corrected` too, and names it. It takes the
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
        with store.transaction() as tx:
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
            stood = takedown_causes.standing(tx, closed)
            takedown_causes.free_unnamed(
                tx, roots | _root_names(derived), freed_by=lifted_by, reason=reason
            )
            takedown_causes.free_rows(tx, reissue, roots, freed_by=lifted_by, reason=reason)
            freed = takedown_causes.freed_at(tx, closed)
            back = _reissue_pairs(tx, reissue, freed)
            figures = _figures_withheld(
                tx, {dataset_id, *also, *(block.dataset_id for block in (*every, *derived))}
            )
            searches = [each.root for each in takedown_searches.unfinished_of(tx, roots)]
            if not (own or reissue or searches) and freed.keys() == before.keys():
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
            versions = {*(block.version_id for block in (*own, *derived)), *freed}
            # A `/v2` version from before the takedown does not end what a v1 id withholds.
            v2_versions.mark_stale_where_latest(
                tx, sorted(versions), datasets={dataset_id, *also} if own else ()
            )
            lifted = LiftedBlock(
                blocks=own,
                derived=derived,
                next_build={
                    block.version_id: _next_build(tx, block.version_id, serving) for block in own
                },
                still_refused_by=dataset_blocks.refusing_block(tx, dataset_id, also=also | alike),
                freed=sorted(freed.keys() - back),
                issued_again=sorted(back),
                stays_closed=takedown_causes.standing(tx, closed),
                blocked_by=takedown_causes.blocked_by(tx, freed),
                closed_for={each: stood[each] for each in sorted(freed) if each in stood},
                rows=_rows_after(tx, (*own, *derived)),
                figures=figures,
                unfinished_searches=searches,
            )
            confirm(lifted)
            # A repeat closes no match after a lift, and none is accepted for a root that is free.
            for root in searches:
                if root in freed or not takedown_causes.root_blocked(tx, root):
                    takedown_searches.finish(tx, root, started_at=None)
            if not apply:
                raise _DryRun
    except _DryRun:
        pass
    assert lifted is not None
    return lifted


def _reissue_pairs(
    tx: Transaction, reissue: Collection[str], freed: Mapping[str, datetime]
) -> set[str]:
    """End the revocation of each v1 pair of `reissue` that is `freed`, with its groupings, and
    return their names. No build makes a v1 version any more, and a takedown leaves its files in
    place, so naming it is what brings it back. One that a block still refuses stays closed."""
    pairs = {pair for each in reissue if each in freed and (pair := _pair(each)) is not None}
    pairs |= {each for each in pinned_map.groupings_of(tx, pairs) if pair_name(each) in freed}
    # Past the time of the lift, which `end_withdrawal` compares it with.
    now = withdrawals.database_clock(tx)
    return {
        name
        for name in map(pair_name, sorted(pairs))
        if takedown_causes.end(tx, name, read_at=now, job="admin lift-block")
    }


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
    with store.transaction() as tx:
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
        with store.transaction() as tx:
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
    with store.transaction() as tx:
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
    with store.transaction() as tx:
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
    with store.transaction() as tx:
        return pinned_map.revoked_unwithdrawn(tx)


__all__ = [
    "API_VERSION",
    "RELIST_AFTER_PURGE",
    "TAKEDOWN_TIME_LIMIT",
    "VERSION_ID",
    "LiftedBlock",
    "NextBuild",
    "NotBlocked",
    "NotClosed",
    "Reconciled",
    "Takedown",
    "TakedownLockTimeout",
    "TakedownRefused",
    "content_version",
    "lift_block",
    "planned_matches",
    "planned_takedown",
    "reconcile_withdrawn",
    "take_down",
    "unwithdrawn_revocations",
    "withdraw_matches",
]
