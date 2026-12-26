"""`datasets-maintenance admin mark-stale`: mark the v2 heads an old image built, so that each
is built again.

A fix to the code that builds a version changes nothing about the versions already stored, and a
derived head has no age limit (`staleness.dataset_stale_reason`), so a wrong one is served until
an input moves. A fix that reaches every head raises `stored_facts.BUILD_RULES`, which makes them
all stale. For one that reaches some heads alone, this run marks those. Route 8 then builds a marked
dataset on its next request, and the daily maintenance passes build those that a live share or
component reads. A build that gives other rows gives another `cv_`, and the old version stays
readable at its link.

The selected heads are those that match the selection. Every head that follows a selected
dataset, directly or through others, is reached too: the base may rebuild to equal rows, after
which the derived head would read as fresh although its own rows came from the old code. An
input fixed to a version is not followed. Of the heads selected or reached, the run marks those
whose build began before `--before` (`head_read_at`) and which have no mark from that instant or
later. The walk starts from every head that matches, whatever its age, so a base already built
again still leads to its derived heads.

A mark older than `--before` is replaced by one of now. `v2_versions.clear_stale` clears a mark
only for a build that began at or after it, so a build the old image began after the older mark
would have cleared that one, and cannot clear this one.

`--empty` leaves, of the heads a run would mark, those whose stored version has no rows. A head
that follows one of them needs no mark for it: a rebuild that finds rows gives the input
another `cv_`, which makes the follower stale. A dry run also counts every current head stored
with no rows, whatever the selection and `--before` (`EmptyHeads`). An empty version can be
right, so the count alone proves no fault.

A head whose builds a takedown block refuses (`dataset_blocks.refused_among`) is left out and
counted (`Plan.blocked`), whether its latest version is withdrawn or not. The block can stand for
an older version while a clean one is served, and a mark would only turn that answer into a `410`,
since route 8 builds a stale dataset and the block refuses the build. A derived head that follows a
marked dataset is stale with it (`staleness.StaleReason.INPUT`) without a mark, and
`Plan.blocked_stale` counts the blocked ones that answer until then.

A withdrawn head that no block refuses, because its block was lifted or its source was corrected
before the takedown, is left out too (`Plan.withdrawn`): the lift or the takedown marked it, and a
build since then found the withdrawn rows again. `Plan.withdrawn_stale` counts those that a marked
dataset makes stale, which the next request builds.

Everything but the marks is read in read-only transactions under `READ_STATEMENT_TIMEOUT` and
`LOCK_TIMEOUT` (`_reading`): one for each page of heads, and one for the blocks and the live
readers. They take no row lock, so a request never waits for a dry run.

Heads are marked in id order, `BATCH` to a transaction, and each batch checks the instants
and the withdrawals again under its row locks, and the blocks under the retention lock, which a
takedown holds alone while it writes them. A row another transaction has locked is passed
over, and the run then exits 1. A run cut short keeps the batches it committed. In both cases
the same command then marks the rest.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import batched
from typing import Any, NamedTuple

from dfo_apis.datasets.doors.worker.v2_jobs import ANONYMOUS_ROWS
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, DatasetsConfigError
from dfo_apis.datasets.serving.builds.share_holds import live_shares, live_slot_pass_enabled
from dfo_apis.stores.database import component_live, dataset_blocks, v2_versions
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.specs.definition import SHAPE_FIELDS
from dfo_apis.stores.specs.inputs import resolved_datasets
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

BATCH = 500
"""How many heads one transaction reads or marks."""

READ_STATEMENT_TIMEOUT = "10s"
"""How long one statement of a read may run before the server ends it and the run fails."""

LOCK_TIMEOUT = timedelta(seconds=1)
"""How long a read or a batch waits for a table a migration has locked, or a batch for a takedown
to commit, before the run fails."""

_TIMED_OUT = {"55P03": "waited too long for a lock", "57014": "ran past its time limit"}
"""The SQLSTATEs of a statement ended by `LOCK_TIMEOUT` or `READ_STATEMENT_TIMEOUT`."""


class MarkRefused(ValueError):
    """The run cannot start as asked, and wrote nothing."""


class HeadsLocked(RuntimeError):
    """The run marked every head but those whose rows other transactions had locked."""


@dataclass(frozen=True)
class Selection:
    """Which heads to mark. A head matches when it meets every option given: any of `sources`
    among the sources its build read, any of `variables`, every field of `shape`, and a step
    of any of `operations`. An empty selection matches every head."""

    sources: Collection[str] = ()
    variables: Collection[str] = ()
    shape: Mapping[str, str] = field(default_factory=dict)
    operations: Collection[str] = ()
    empty: bool = False
    """Mark only heads stored with no rows, of those that match or follow a match."""

    def matches(self, sources: Collection[str], definition: Mapping[str, Any]) -> bool:
        shape = _public_shape(definition)
        steps = {step["op"] for step in definition.get("steps", ())}
        return (
            (not self.sources or bool({*self.sources} & {*sources}))
            and (not self.variables or shape.get("variable") in self.variables)
            and all(shape.get(name) == value for name, value in self.shape.items())
            and (not self.operations or bool({*self.operations} & steps))
        )


def _public_shape(definition: Mapping[str, Any]) -> dict[str, Any]:
    """The shape of a stored definition of either identity version under its public names, empty
    for a derived one."""
    shape = definition.get("shape", {})
    match shape.get("kind"):
        case None:
            return dict(shape)
        case "stat_var":
            return {"variable": shape["id"]}
    return {name: shape[key] for key, name in SHAPE_FIELDS.items() if key in shape}


_GROWTH_OPERATION = Selection(operations=("growth",))
_GROWTH_RATE = Selection(shape={"stat_type": "growthRate"})


def _growth_rate_base(head: v2_versions.BuiltHead, definition: Mapping[str, Any]) -> bool | None:
    """Whether `head`, stored with no rows, is a base dataset of growth rates, by its definition
    or by a statistical variable its build resolved. `None` when neither states a `stat_type`,
    as for a definition that names one variable and a version with no manifest or a trace
    written before entries stated it."""
    if "inputs" in definition:
        return False
    if _GROWTH_RATE.matches((), definition) or head.traced_growth_rate:
        return True
    return False if "stat_type" in _public_shape(definition) else head.traced_growth_rate


class EmptyHeads(NamedTuple):
    """How many current heads are stored with no rows. A withdrawn head is counted in
    `withdrawn` alone."""

    total: int
    growth_operation: int
    """Those of them whose definition has a `growth` step, as `--operation growth` selects."""
    growth_rate_base: int
    """Those of them that are base datasets of `growthRate` variables (`_growth_rate_base`)."""
    growth_rate_unknown: int
    """Those of them that are base datasets whose stat type neither the definition nor the
    trace states, so `growth_rate_base` may fall short by up to this many."""
    unknown: int
    """The heads whose version records no row count, left out of every other count."""
    withdrawn: int
    """The heads with no rows whose version is withdrawn, left out of `total`."""


@dataclass(frozen=True)
class Plan:
    """What a run would mark and what follows from it."""

    selected: int
    """The heads to mark that match the selection."""
    derived: int
    """The heads to mark that do not match it and follow, through any number of others, a
    dataset that does."""
    dataset_ids: list[str]
    """The heads to mark, in id order."""
    blocked: int
    """The heads left out because a takedown block refuses their builds."""
    blocked_stale: int
    """The blocked heads whose latest version is not withdrawn, that have no mark, and that follow a
    head to mark: they answer `410` once the marks make them stale. One that is stale already by
    its age or by an input counts too."""
    withdrawn: int
    """The heads left out because their latest version is withdrawn, though no block stands."""
    withdrawn_stale: int
    """The withdrawn heads no block refuses that follow a head to mark, which makes them stale
    without a mark."""
    without_source: int
    """The heads built before `--before`, not withdrawn, whose build recorded no source, which
    `--source` cannot select."""
    over_anonymous_rows: int
    """The heads to mark that are stored with more than `ANONYMOUS_ROWS` rows, or follow a
    dataset that is. Route 8 refuses an anonymous build by its own estimate, so this is a
    guide."""
    live_shares: int
    """The live shares that hold a version of a dataset the marks make stale."""
    live_components: int
    """The live components drawn on such a dataset."""
    live_rebuilds: int
    """The datasets the daily passes queue a background build for because of the marks."""
    empty: EmptyHeads

    def counts(self) -> dict[str, object]:
        return {
            "heads": len(self.dataset_ids),
            "selected": self.selected,
            "derived": self.derived,
            "blocked": self.blocked,
            "blocked_stale": self.blocked_stale,
            "withdrawn": self.withdrawn,
            "withdrawn_stale": self.withdrawn_stale,
            "without_source": self.without_source,
            "over_anonymous_rows": self.over_anonymous_rows,
            "live_shares": self.live_shares,
            "live_components": self.live_components,
            "live_rebuilds": self.live_rebuilds,
        }


@contextmanager
def _reading(store: DatasetStore) -> Generator[Transaction]:
    """A transaction that can only read, with a limit on each statement and lock wait."""
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION READ ONLY")
        tx.execute("SELECT set_config('statement_timeout', %s, true)", (READ_STATEMENT_TIMEOUT,))
        v2_versions.limit_lock_waits(tx, LOCK_TIMEOUT)
        yield tx


def plan(store: DatasetStore, *, selection: Selection, before: datetime) -> Plan:
    """The heads a run marks, read a page to a transaction.

    Raises:
        MarkRefused: `before` is later than the database clock.
    """
    matched: set[str] = set()
    due: set[str] = set()
    follows: dict[str, set[str]] = {}
    empty: set[str] = set()
    withdrawn: set[str] = set()
    has_mark: set[str] = set()
    large: set[str] = set()
    without_source = growth_operation = growth_rate_base = growth_rate_unknown = unknown = 0
    with _reading(store) as tx:
        if before > v2_versions.database_now(tx):
            raise MarkRefused("--before is in the future: it would mark heads the fix built")
    after = ""
    while True:
        with _reading(store) as tx:
            page = v2_versions.built_heads(tx, after=after, limit=BATCH)
        if not page:
            break
        after = page[-1].dataset_id
        for head in page:
            definition = json.loads(head.identity_bytes)
            if selection.matches(head.sources, definition):
                matched.add(head.dataset_id)
            if v2_versions.due_for_mark(head, before=before):
                due.add(head.dataset_id)
                without_source += not head.sources and not head.withdrawn
            if head.stale_at is not None:
                has_mark.add(head.dataset_id)
            if head.rows == 0:
                empty.add(head.dataset_id)
            if head.withdrawn:
                withdrawn.add(head.dataset_id)
            elif head.rows is None:
                unknown += 1
            elif head.rows == 0:
                growth_operation += _GROWTH_OPERATION.matches((), definition)
                growth_rate = _growth_rate_base(head, definition)
                growth_rate_base += growth_rate is True
                growth_rate_unknown += growth_rate is None
            elif head.rows > ANONYMOUS_ROWS:
                large.add(head.dataset_id)
            for value in definition.get("inputs", {}).values():
                if isinstance(value, str):
                    follows.setdefault(value, set()).add(head.dataset_id)
    with _reading(store) as tx:
        current = resolved_datasets(tx, {named: named for named in follows})
        followers: dict[str, set[str]] = {}
        for named, heads in follows.items():
            followers.setdefault(current[named], set()).update(heads)
        to_mark = _with_followers(matched, followers) & due
        if selection.empty:
            to_mark &= empty
        blocked: set[str] = set()
        for batch in batched(sorted(_with_followers(to_mark, followers)), BATCH):
            blocked |= dataset_blocks.refused_among(tx, batch)
        refused = to_mark & blocked
        left_out = to_mark & withdrawn - blocked
        to_mark -= blocked | withdrawn
        stale = _with_followers(to_mark, followers)
        shares = live_shares(tx, stale)
        components = component_live.subscribed(tx, stale)
    live: set[str] = set()
    if live_slot_pass_enabled():
        live.update(shares)
    if component_live.scheduling_enabled():
        live.update(components)
    live -= blocked
    return Plan(
        selected=len(to_mark & matched),
        derived=len(to_mark - matched),
        dataset_ids=sorted(to_mark),
        blocked=len(refused),
        blocked_stale=len(stale & blocked - withdrawn - has_mark),
        withdrawn=len(left_out),
        withdrawn_stale=len(stale & withdrawn - blocked),
        without_source=without_source,
        over_anonymous_rows=len(to_mark & _with_followers(large, followers)),
        live_shares=len(set().union(*shares.values())),
        live_components=sum(components.values()),
        live_rebuilds=len(live),
        empty=EmptyHeads(
            total=len(empty - withdrawn),
            growth_operation=growth_operation,
            growth_rate_base=growth_rate_base,
            growth_rate_unknown=growth_rate_unknown,
            unknown=unknown,
            withdrawn=len(empty & withdrawn),
        ),
    )


def _with_followers(dataset_ids: Iterable[str], followers: Mapping[str, set[str]]) -> set[str]:
    """`dataset_ids` and every dataset that follows one of them, through any number of
    others."""
    reached = set(dataset_ids)
    waiting = list(reached)
    while waiting:
        new = followers.get(waiting.pop(), set()) - reached
        reached |= new
        waiting.extend(new)
    return reached


def run_mark_stale(
    store: DatasetStore,
    *,
    selection: Selection,
    before: datetime,
    apply: int | None,
    backlog_max: int,
) -> int:
    """Plan the marks and, with `apply`, the count a dry run gave, write them. Returns how many
    heads it marked.

    Raises:
        MarkRefused: `before` is in the future, or more heads are to be marked than `apply`.
        HeadsLocked: Other transactions had some of the rows locked. The rest are marked.
    """
    planned = plan(store, selection=selection, before=before)
    line = {
        **planned.counts(),
        "before": before.isoformat(),
        "backlog_max": backlog_max,
    }
    if apply is None:
        emit("datasets_stale_marks_planned", **line)
        emit("datasets_empty_heads_counted", **planned.empty._asdict())
        return 0
    if len(planned.dataset_ids) > apply:
        raise MarkRefused(
            f"{len(planned.dataset_ids)} heads are to be marked, more than --apply {apply}: "
            "run without --apply and check the new count"
        )
    marked = locked = blocked_since_plan = 0
    for batch in batched(planned.dataset_ids, BATCH):
        with store.transaction() as tx:
            v2_versions.limit_lock_waits(tx, LOCK_TIMEOUT)
            v2_versions.lock_retention(tx)
            refused = dataset_blocks.refused_among(tx, batch)
            marks = v2_versions.mark_heads_stale(tx, sorted(set(batch) - refused), before=before)
        marked += marks.marked
        locked += marks.locked
        blocked_since_plan += len(refused)
    emit(
        "datasets_marked_stale",
        **line,
        marked=marked,
        locked=locked,
        blocked_since_plan=blocked_since_plan,
    )
    if locked:
        raise HeadsLocked(
            f"{locked} heads were locked by other transactions and are not marked: run the same "
            "command again"
        )
    return marked


def mark_stale_command(
    *,
    before: datetime,
    source: list[str],
    variable: list[str],
    shape: list[tuple[str, str]],
    operation: list[str],
    empty: bool,
    every: bool,
    apply: int | None,
) -> int:
    """Mark the selected heads, or without `apply` write what that would do. Writes one
    `datasets_marked_stale` line, or a `datasets_stale_marks_planned` and a
    `datasets_empty_heads_counted` line without `apply`, and exits 0. A refused run
    writes one `datasets_maintenance_failed` line and no mark, and exits 1. A run that passed
    over locked heads, or that a time limit ended, writes that line too and exits 1, and the
    same command then marks what is left."""

    def refuse(reason: object) -> int:
        emit("datasets_maintenance_failed", severity="ERROR", task="mark-stale", error=str(reason))
        return 1

    fields = dict(shape)
    if every == bool(source or variable or fields or operation or empty):
        return refuse(
            "give at least one of --source, --variable, --shape, --operation and --empty, or --all"
        )
    if len(fields) < len(shape):
        return refuse("--shape names one field twice")
    if operation and (variable or fields):
        return refuse(
            "--operation matches derived datasets, which have no --variable or --shape of their own"
        )
    try:
        backlog_max = DatasetsBuildSettings.from_env().operation_backlog_max
    except DatasetsConfigError as exc:
        return refuse(exc)
    try:
        run_mark_stale(
            LiveDatasetStore(connections=shared_pool()),
            selection=Selection(
                sources=source,
                variables=variable,
                shape=fields,
                operations=operation,
                empty=empty,
            ),
            before=before,
            apply=apply,
            backlog_max=backlog_max,
        )
    except (MarkRefused, HeadsLocked) as exc:
        return refuse(exc)
    except Exception as exc:
        if (ended := _TIMED_OUT.get(extract_sqlstate(exc) or "")) is None:
            raise
        return refuse(f"a statement {ended}: run the same command again")
    finally:
        close_shared_pool()
    return 0
