"""Admission checks run before materialisation or network calls.

Frame work reserves its bytes on the `ByteLedger` first, priced from records. A holder never grows.
A release swap takes the whole ledger, so it never overlaps a frame holder. A waiting request is
refused once a swap replaces its bound release, rather than restarted: it has already resolved
members and read heads under that release.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from dfo_apis.datasets.admission.ledger import (
    ByteLedger,
    CallerClass,
    Reservation,
    caller_class,
    held_reservation,
    rss_bytes,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.output_options import movable_totals_roles
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.timings import count, label, phase
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined, MintBackpressure
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration, PartyRow
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Estimate, Role
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.formats import (
    EXCEL_MAX_ROWS,
    ExcelLimitError,
    check_excel_rows,
)
from dfo_data_tools.materialise.run.generation import (
    request_batch_key,
    stat_var_chunk_positions,
)
from dfo_data_tools.materialise.run.group_generation import (
    dispatch_lanes,
)
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.run.served_rows import (
    family_latest_year,
    time_period_for_window,
)
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError

_STAT_VAR_PREFIX = "dcid:"

UNCOVERED_MEMBER_CAP = 700

STALE_CHECK_SECONDS = 0.1


def bound_release_served() -> Callable[[], bool]:
    release = current_release()
    return lambda: release.served


_no_wait: ContextVar[bool] = ContextVar("datasets_materialise_no_wait", default=False)

_wait_limit: ContextVar[tuple[float, float] | None] = ContextVar(
    "datasets_materialise_wait_limit", default=None
)


@contextmanager
def refusing_materialise_waits() -> Generator[None]:
    """For a job that must never queue for ledger bytes."""
    token = _no_wait.set(True)
    try:
        yield
    finally:
        _no_wait.reset(token)


@contextmanager
def limiting_materialise_waits(seconds: float, *, until: float) -> Generator[None]:
    """Cap every wait in the block at `seconds`, and never past the monotonic time `until`."""
    token = _wait_limit.set((seconds, until))
    try:
        yield
    finally:
        _wait_limit.reset(token)


@contextmanager
def bounded_materialise_slot(
    ledger: ByteLedger | None,
    *,
    charge: Price,
    wait_seconds: float,
    deadline: float | None = None,
) -> Generator[Reservation | None]:
    """Reserve `charge` on `ledger` and yield the reservation, or `None` with no ledger.

    `deadline` is monotonic, and a past one makes a single attempt with no wait. A background caller
    never waits. The bytes cover the frame while the block runs: the entering function must bind no
    frame in its locals, or the bytes are given back while the frame lives.

    Raises:
        MintBackpressure: No room in time, or a swap replaced the bound release (`for_swap`).
        MintBackgroundDeclined: A background ask that would wait or be refused.
        RuntimeError: The context already has a reservation on `ledger`.
    """
    if ledger is None:
        yield None
        return
    kind = charge.kind.value
    held = held_reservation()
    if held is not None and held.ledger is ledger:
        raise RuntimeError(
            f"a {kind} slot was entered while the context holds a {held.kind} reservation"
        )
    served = bound_release_served()
    replaced = False

    def still_waiting() -> bool:
        nonlocal replaced
        replaced = not served()
        return not replaced

    caller = caller_class()
    ask = charge.bytes
    background = caller is CallerClass.background
    _wait_seconds = 0.0 if _no_wait.get() else float(wait_seconds)
    if (limit := _wait_limit.get()) is not None:
        seconds, until = limit
        _wait_seconds = max(0.0, min(_wait_seconds, seconds, until - time.monotonic()))
    if deadline is not None:
        _wait_seconds = max(0.0, min(_wait_seconds, deadline - time.monotonic()))
    refusal = MintBackgroundDeclined if background else MintBackpressure
    started = time.perf_counter()
    with phase("materialise_wait"):
        if background:
            fits = ask <= ledger.cap(caller)
            reservation = (
                ledger.try_reserve(ask, caller=caller) if fits and still_waiting() else None
            )
        else:
            reservation = ledger.reserve(
                ask,
                caller=caller,
                timeout=_wait_seconds,
                keep_waiting=still_waiting,
                poll_seconds=STALE_CHECK_SECONDS,
            )
    if reservation is None:
        # Read before anything else runs, so a swap that ends next still counts as the cause.
        for_swap = replaced or ledger.swapping() or not served()
    count("permit_wait_ms", round((time.perf_counter() - started) * 1000))
    if reservation is None:
        raise refusal(ask_bytes=ask, for_swap=for_swap)
    reservation.kind = kind
    with reservation:
        with phase("materialise_wait"):
            still_served = served()
        if not still_served:
            raise refusal(ask_bytes=ask, for_swap=True)
        label_grant(ledger, reservation)
        try:
            yield reservation
        finally:
            _label_rss("rss_release_bytes")


def label_grant(ledger: ByteLedger, reservation: Reservation) -> None:
    label("ledger_kind", reservation.kind)
    label("ledger_ask_bytes", str(reservation.ask))
    for caller, held in ledger.held_by_class().items():
        label(f"ledger_held_{caller.value}_bytes", str(held))
    _label_rss("rss_bytes")


def _label_rss(name: str) -> None:
    """A failed resident read is swallowed: the label is for the log and must not fail the request."""
    try:
        resident = rss_bytes()
    except Exception:  # any platform read failure leaves the optional label out
        return
    label(name, str(resident))


def _bare_dcid(stat_var: str) -> str:
    return stat_var.removeprefix(_STAT_VAR_PREFIX)


def bound_roles(request: MaterialisationRequest, *, index: CoverageIndex) -> BoundRoles:
    """Unbound roles and `ContainedIn` filters are omitted, the latter to avoid a graph read."""
    names = index.role_names.get(_bare_dcid(request.stat_var))
    if names is None:
        return {}
    bound: dict[Role, frozenset[str]] = {}
    for role, declared_role in (("donor", names.donor), ("recipient", names.recipient)):
        refs = request.role_bindings.get(declared_role)
        if refs is None or isinstance(refs, ContainedIn):
            continue
        bound[role] = frozenset(refs.members if isinstance(refs, Among) else refs)
    return bound


def _window_years(request: MaterialisationRequest) -> tuple[int | None, int | None]:
    window = request.window
    if window.kind == "range":
        return window.start_year, window.end_year
    return None, None


def _members_read_twice(
    variables: Sequence[str], *, bound: BoundRoles, index: CoverageIndex
) -> frozenset[str]:
    """The `variables` a `latest` read can read a second time, at the year the member elected: those
    whose observation groups do not all end in one year at or before the index's build year. A
    member that elects no year reads once but is still counted, as only the mint knows its
    facets.
    """
    ends: dict[str, tuple[int, int]] = {}
    for (variable, _facet_id), span in index.facet_spans(variables=variables, bound=bound).items():
        earliest, newest = ends.get(variable, (span.first_series_end, span.last_year))
        ends[variable] = (min(earliest, span.first_series_end), max(newest, span.last_year))
    build_year = index.build_year
    return frozenset(
        variable
        for variable, (earliest, newest) in ends.items()
        if earliest != newest or (build_year is not None and newest > build_year)
    )


def _elects_a_year(members: Sequence[MaterialisationRequest], *, index: CoverageIndex) -> bool:
    facets: dict[str, set[str]] = {}
    by_batch: dict[tuple[object, ...], list[MaterialisationRequest]] = {}
    for member in members:
        by_batch.setdefault(request_batch_key(member), []).append(member)
    for batch in by_batch.values():
        variables = sorted(_bare_dcid(member.stat_var) for member in batch)
        for variable, facet_id in index.facet_spans(
            variables=variables, bound=bound_roles(batch[0], index=index)
        ):
            facets.setdefault(variable, set()).add(facet_id)
    return (
        family_latest_year(
            [
                (member, sorted(facets.get(_bare_dcid(member.stat_var), ())), ())
                for member in members
            ],
            coverage=index,
        )
        is not None
    )


def sync_estimate(
    requests: Sequence[MaterialisationRequest],
    *,
    index: CoverageIndex,
    member_concurrency: int,
    composite: CompositeDeclaration | None = None,
) -> Estimate:
    """Estimate covered rows and SDMX requests, and uncovered members, before any network call.

    Uncovered members price as zero, so such a request runs inline by design. Grouping, lanes and
    chunks must match materialisation. A range window clips rows only, since requests fetch all
    years. `index` must come from the same coverage snapshot as the caller's coverage stamp.
    `composite` adds the most zero rows its composed frame could contain.

    Raises:
        OverCeilingError: Too many uncovered members (`member_cardinality`).
    """
    groups: dict[
        tuple[str | None, tuple[object, ...], int | None, int | None],
        list[MaterialisationRequest],
    ] = {}
    uncovered_requests = 0
    for request in requests:
        if index.role_names.get(_bare_dcid(request.stat_var)) is None:
            uncovered_requests += 1
        first_year, last_year = _window_years(request)
        key = (request.component, request_batch_key(request), first_year, last_year)
        groups.setdefault(key, []).append(request)
    if uncovered_requests > UNCOVERED_MEMBER_CAP:
        raise OverCeilingError(
            f"{uncovered_requests} member(s) carry no coverage row at all, exceeding "
            f"member_cap={UNCOVERED_MEMBER_CAP}. Coverage has no price to put on an "
            "uncovered member, so this ceiling counts how many of them one request "
            "names, independent of the covered part's own rows/requests estimate. "
            "Narrow the identity (another slot binding) to "
            "bring the uncovered member count under the cap.",
            ceiling_kind="member_cardinality",
            count=uncovered_requests,
            cap=UNCOVERED_MEMBER_CAP,
        )
    fetched: dict[tuple[str | None, tuple[object, ...], int | None, int | None], list[str]] = {}
    fetching_members: dict[str | None, int] = {}
    for key, members in groups.items():
        variables = sorted(_bare_dcid(member.stat_var) for member in members)
        with_rows = index.variables_with_rows(
            variables=variables, bound=bound_roles(members[0], index=index)
        )
        fetched[key] = [variable for variable in variables if variable in with_rows]
        fetching_members[key[0]] = fetching_members.get(key[0], 0) + len(fetched[key])
    members_of: dict[str | None, list[MaterialisationRequest]] = {}
    for request in requests:
        members_of.setdefault(request.component, []).append(request)
    electing = {
        component: _elects_a_year(members, index=index)
        for component, members in members_of.items()
        if len(members) > 1 and members[0].window.kind == "latest"
    }
    total_rows = 0
    total_requests = 0
    for key, members in groups.items():
        component, _batch_key, first_year, last_year = key
        bound = bound_roles(members[0], index=index)
        variables = fetched[key]
        lanes = dispatch_lanes(member_concurrency, fetching_members[component])
        time_period = time_period_for_window(members[0].window)
        # Every year is asked for by four digits, so any year prices the read of one.
        elected_period = time_period_for_window(members[0].window, year=index.horizon.max_year)
        latest = members[0].window.kind == "latest"
        grouped = latest and len(members_of[component]) > 1
        if grouped and electing.get(component):
            time_period = elected_period
        read_twice = (
            _members_read_twice(variables, bound=bound, index=index)
            if latest and not grouped
            else frozenset()
        )
        for position_group in stat_var_chunk_positions(variables, lanes=lanes):
            chunk_variables = [variables[position] for position in position_group]
            chunk_estimate = index.estimate(
                variables=chunk_variables,
                bound=bound,
                first_year=first_year,
                last_year=last_year,
                lanes=1,
                time_period=time_period,
            )
            total_rows += chunk_estimate.rows
            total_requests += chunk_estimate.requests
            if grouped and time_period != elected_period:
                total_requests += index.estimate(
                    variables=chunk_variables, bound=bound, lanes=1, time_period=elected_period
                ).requests
            total_requests += sum(
                index.estimate(
                    variables=[variable], bound=bound, lanes=1, time_period=elected_period
                ).requests
                for variable in chunk_variables
                if variable in read_twice
            )
    if composite is not None and requests:
        total_rows += _zero_row_bound(requests, composite=composite, index=index)
    return Estimate(rows=total_rows, requests=total_requests, uncovered_requests=uncovered_requests)


def _zero_row_bound(
    requests: Sequence[MaterialisationRequest],
    *,
    composite: CompositeDeclaration,
    index: CoverageIndex,
) -> int:
    zero_filling = {recipe.role for recipe in composite.components if recipe.zero_absent}
    members = sum(1 for request in requests if request.component in zero_filling)
    if not members:
        return 0
    first_year, last_year = _window_years(requests[0])
    cells = index.cell_count(
        variables=list(dict.fromkeys(_bare_dcid(request.stat_var) for request in requests)),
        bound=bound_roles(requests[0], index=index),
        first_year=first_year,
        last_year=last_year,
    )
    return members * cells


def within_sync_budget(
    estimate: Estimate, *, sync_budget_rows: int, sync_budget_requests: int
) -> bool:
    return estimate.rows <= sync_budget_rows and estimate.requests <= sync_budget_requests


def xlsx_splits_totals(
    options: MintOptions,
    *,
    identity: Mapping[str, object],
    role_columns: Sequence[str],
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> bool:
    """Whether an `xlsx` render of `identity` can keep total rows on a second sheet.

    This must read the renderer's split-totals rule with the renderer's arguments. Before fetch,
    `datasets` is empty when the read can select any provenance.
    """
    return (
        options.format == "xlsx"
        and options.pivot is None
        and bool(movable_totals_roles(identity, role_columns, parties=parties, datasets=datasets))
    )


def identity_role_keys(identity: Mapping[str, object]) -> tuple[str, ...]:
    entities = identity.get("entities")
    open_roles = identity.get("open_roles")
    keys = [str(role) for role in entities] if isinstance(entities, Mapping) else []
    if isinstance(open_roles, Sequence) and not isinstance(open_roles, str):
        keys.extend(str(role) for role in open_roles)
    return tuple(dict.fromkeys(keys))


def _excel_data_row_limit(*, splits_totals: bool) -> int:
    return (2 if splits_totals else 1) * (EXCEL_MAX_ROWS - 1)


def _two_sheet_detail(rows: int, *, estimated: bool) -> str:
    return (
        f"{'estimated ' if estimated else ''}{rows} data row(s) exceeds the "
        f"{_excel_data_row_limit(splits_totals=True)} that Excel's {EXCEL_MAX_ROWS}-row limit "
        "allows on the data sheet and the totals sheet together; request csv or parquet instead"
    )


def refuse_excel_over_stored_rows(rows: int, *, splits_totals: bool) -> None:
    if not splits_totals:
        check_excel_rows(min(rows + 1, EXCEL_MAX_ROWS + 1))
    elif rows > _excel_data_row_limit(splits_totals=True):
        raise ExcelLimitError(detail=_two_sheet_detail(rows, estimated=False))


def refuse_async_over_ceiling(
    estimate: Estimate, *, async_max_rows: int, async_max_requests: int
) -> None:
    """Rows are checked first, so a request over both reports `operation_rows`."""
    if estimate.rows > async_max_rows:
        raise OverCeilingError(
            f"estimated {estimate.rows} row(s) exceeds the async admission ceiling "
            f"cap={async_max_rows}. Narrow the identity (another slot "
            "binding, a shorter window) to bring the estimate under the cap.",
            ceiling_kind="operation_rows",
            count=estimate.rows,
            cap=async_max_rows,
        )
    if estimate.requests > async_max_requests:
        raise OverCeilingError(
            f"estimated {estimate.requests} SDMX request(s) exceeds the async admission "
            f"ceiling cap={async_max_requests}. Narrow the identity (another "
            "slot binding, a shorter window) to bring the estimate under the cap.",
            ceiling_kind="operation_requests",
            count=estimate.requests,
            cap=async_max_requests,
        )


__all__ = [
    "STALE_CHECK_SECONDS",
    "UNCOVERED_MEMBER_CAP",
    "bound_release_served",
    "bounded_materialise_slot",
    "limiting_materialise_waits",
    "refuse_async_over_ceiling",
    "refusing_materialise_waits",
    "sync_estimate",
    "within_sync_budget",
]
