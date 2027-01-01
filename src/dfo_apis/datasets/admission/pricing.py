"""What every frame holder asks of the byte ledger, computed from records before it reads a frame
byte. Every ask comes from this module and is the priced peak of one phase, which has no wait
except the store reads, writes and fetches of its bytes. Graph, record and lock waits sit between
holders, and a holder never grows. Materialisation's reads and enrichment labels inside a render
are the only exceptions. A capacity refusal propagates and is never read as a comparison verdict,
and no serving path reads a frame to learn what a record can have. Measured figures are for Linux
arm64 with `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` at 131072.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import overload

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.admission.ledger import (
    ByteLedger,
    CallerClass,
    CapacityOverCeiling,
    caller_class,
)
from dfo_apis.datasets.runtime.config import (
    ARROW_FOLD_BYTES_PER_GROUP,
    ARROW_FOLD_BYTES_PER_ROW,
    FRAME1_DECODE_BYTES_PER_BYTE,
    STORED_RENDER_BASE_BYTES,
    STORED_RENDER_BYTES_PER_ROW,
    stored_render_bytes,
    stored_render_rows_fitting,
)
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE


class PriceKind(StrEnum):
    """The holder a price is for, named on the grant line."""

    build = "build"
    render = "render"
    stored_read = "stored_read"
    stat_var_read = "stat_var_read"
    analysis = "analysis"
    verification = "verification"
    export_shape = "export_shape"
    derived_render = "derived_render"
    observations = "observations"
    serial = "serial"


@dataclass(frozen=True)
class Price:
    """The bytes a holder asks of the ledger. Only this module builds one."""

    bytes: int
    kind: PriceKind


@overload
def class_cap(ledger: ByteLedger, *, caller: CallerClass | None = None) -> int: ...


@overload
def class_cap(ledger: ByteLedger | None, *, caller: CallerClass | None = None) -> int | None: ...


def class_cap(ledger: ByteLedger | None, *, caller: CallerClass | None = None) -> int | None:
    """The cap a price is checked against, or `None` without a ledger. A background caller gets the
    outside cap, so one that fits it but not the background cap declines at the reservation.
    """
    if ledger is None:
        return None
    caller = caller_class() if caller is None else caller
    return ledger.cap(CallerClass.outside if caller is CallerClass.background else caller)


def own_class_cap(ledger: ByteLedger | None) -> int | None:
    """The cap the reservation itself applies, a background caller's included. An optional share of
    a price is limited to it, so the share never makes a reservation decline.
    """
    if ledger is None:
        return None
    return ledger.cap(caller_class())


def has_room(price: Price, share: int, *, ledger: ByteLedger | None) -> bool:
    cap = own_class_cap(ledger)
    return cap is None or price.bytes + share <= cap


def with_shares(price: Price, shares: int) -> Price:
    return Price(price.bytes + shares, price.kind)


def _over_cap(*, what: str, held: int, cap: int) -> CapacityOverCeiling:
    detail = (
        f"{what} holds {held} bytes, more than the {cap} this caller may hold on this instance."
    )
    return CapacityOverCeiling(detail, detail=detail, ceiling_kind="bytes", count=held, cap=cap)


# --- Builds and renders --------------------------------------------------------------------------


def build(build_charge: int) -> Price:
    """Also prices a v2 file job's render of a version's bundle."""
    return Price(build_charge, PriceKind.build)


# A 2,000,000-row frame whose one total shares a cell with almost every row peaked 2,105 MiB above
# its start, which this share covers.
PARTY_TOTALS_CUT_BYTES_PER_ROW = 1_100


def party_totals_cut_build(build_charge: int, *, rows: int, ledger: ByteLedger | None) -> Price:
    """Raises:
    CapacityOverCeiling: Past the cap of the caller's class.
    """
    held = max(build_charge, PARTY_TOTALS_CUT_BYTES_PER_ROW * rows)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"leaving party totals out of {rows} rows", held=held, cap=cap)
    return Price(held, PriceKind.build)


# The file job reads the named Parquet and the CSV whole. The largest sheet peaked at 4.0 bytes for
# each of their bytes.
XLSX_BYTES_PER_FILE_BYTE = 5


def xlsx_file(
    build_charge: int, *, parquet_bytes: int, csv_bytes: int, ledger: ByteLedger | None
) -> Price:
    """Raises:
    CapacityOverCeiling: Past the cap of the caller's class.
    """
    held = max(build_charge, XLSX_BYTES_PER_FILE_BYTE * (parquet_bytes + csv_bytes))
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(
            what=f"an xlsx of {parquet_bytes + csv_bytes} stored bytes", held=held, cap=cap
        )
    return Price(held, PriceKind.build)


def frame1_decode_bytes(location: StoredArtifactLocation) -> int:
    return STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * location.size_bytes


def stored_render_charge(
    location: StoredArtifactLocation,
    *,
    rows: int,
    folds: bool,
    fold_max_rows: int,
    groups: int | None = None,
) -> int:
    """A frame1 decode's transient objects are freed before the render has its rows, so the peak is
    the larger of the two, not their sum.
    """
    charge = stored_render_bytes(rows, folds=folds, fold_max_rows=fold_max_rows, groups=groups)
    if location.media_type == FRAME1_MEDIA_TYPE:
        return max(charge, frame1_decode_bytes(location))
    return charge


# What keeping two measures apart adds to one sum: at least 1.25 times the peaks measured.
MEASURE_COPY_BYTES_PER_ROW = 350
MEASURE_STACK_BYTES_PER_GROUP = 600

# 1.25 times the most measured for the types of the places in a column a `filter` keeps a level of.
PLACE_TYPE_BYTES_PER_ROW = 470


def grouped_read_bytes(rows: int, *, groups: int | None, apart: bool) -> int:
    held = stored_render_bytes(rows, folds=True, fold_max_rows=rows, groups=groups)
    if not apart:
        return held
    kept = rows if groups is None else min(groups, rows)
    return held + rows * MEASURE_COPY_BYTES_PER_ROW + kept * MEASURE_STACK_BYTES_PER_GROUP


def render(
    location: StoredArtifactLocation,
    *,
    rows: int,
    folds: bool,
    fold_max_rows: int,
    ledger: ByteLedger | None,
    groups: int | None = None,
) -> Price:
    """Every render from a stored frame prices itself here before it reserves.

    Raises:
        CapacityOverCeiling: Past the cap of the caller's class, with the most rows that would fit.
    """
    charge = stored_render_charge(
        location, rows=rows, folds=folds, fold_max_rows=fold_max_rows, groups=groups
    )
    cap = class_cap(ledger)
    if cap is not None and charge > cap:
        most = stored_render_rows_fitting(
            cap, folds=folds, fold_max_rows=fold_max_rows, groups=groups
        )
        raise CapacityOverCeiling(
            f"the stored frame holds {rows} rows, more than the {most} a render "
            f"{'that groups them ' if folds else ''}can hold on this instance. Narrow the "
            "identity (another slot binding, a shorter window) to bring the frame under the "
            "ceiling.",
            ceiling_kind="rows",
            count=rows,
            cap=most,
        )
    return Price(charge, PriceKind.render)


def facts_fold_bytes(rows: int, *, fold_max_rows: int, groups: int | None) -> int:
    """At most `fold_max_rows` rows are folded, since the read refuses a larger frame before
    folding.
    """
    folded = min(rows, fold_max_rows)
    kept = folded if groups is None else min(groups, folded)
    return folded * ARROW_FOLD_BYTES_PER_ROW + kept * ARROW_FOLD_BYTES_PER_GROUP


@dataclass(frozen=True)
class RenderAsk:
    """A render's price, and whether it includes the summed read of its file's move facts."""

    price: Price
    sums_facts: bool


def render_with_facts(
    location: StoredArtifactLocation,
    *,
    rows: int,
    folds: bool,
    fold_max_rows: int,
    ledger: ByteLedger | None,
    groups: int | None = None,
    facts_fold: bool = False,
    facts_groups: int | None = None,
) -> RenderAsk:
    """A render's price, with the fold of the facts' summed read added when it fits.

    The fold is dropped, and the file states no facts, when it would pass the caller's cap: no
    render declines for it. This is the one place that decides.

    Raises:
        CapacityOverCeiling: The render alone passes the caller's class cap.
    """
    price = render(
        location, rows=rows, folds=folds, fold_max_rows=fold_max_rows, ledger=ledger, groups=groups
    )
    if not facts_fold or rows > fold_max_rows:
        return RenderAsk(price=price, sums_facts=False)
    combined = price.bytes + facts_fold_bytes(
        rows, fold_max_rows=fold_max_rows, groups=facts_groups
    )
    cap = own_class_cap(ledger)
    if cap is not None and combined > cap:
        return RenderAsk(price=price, sums_facts=False)
    return RenderAsk(price=Price(combined, PriceKind.render), sums_facts=True)


def stored_frame_read_bytes(location: StoredArtifactLocation, *, rows: int) -> int:
    if location.media_type == FRAME1_MEDIA_TYPE:
        return frame1_decode_bytes(location)
    return stored_render_bytes(rows, folds=False, fold_max_rows=0)


def stored_frame_compare(
    copies: Sequence[StoredArtifactLocation], *, rows: int, ledger: ByteLedger | None
) -> Price:
    """`copies` are the links the read may request. A copy that skips decoding may stay in memory
    while the next is read, so each other copy's size is added.

    Raises:
        CapacityOverCeiling: Past the cap of the caller's class.
    """
    sizes = sum(copy.size_bytes for copy in copies)
    held = STORED_RENDER_BASE_BYTES + max(
        (sizes - copy.size_bytes + stored_frame_read_bytes(copy, rows=rows) for copy in copies),
        default=0,
    )
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what="reading a stored frame to compare it", held=held, cap=cap)
    return Price(held, PriceKind.stored_read)


def stat_var_read(
    location: StoredArtifactLocation, *, rows: int, ledger: ByteLedger | None
) -> Price:
    """Raises:
    CapacityOverCeiling: Past the cap of the caller's class.
    """
    held = stored_frame_read_bytes(location, rows=rows)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what="reading the StatVars of a stored frame", held=held, cap=cap)
    return Price(held, PriceKind.stat_var_read)


def root_read_bytes(location: StoredArtifactLocation | None, *, rows: int) -> int:
    """A root with no stored frame located is priced by its rows."""
    by_rows = stored_render_bytes(rows, folds=False, fold_max_rows=0)
    if location is None or location.media_type != FRAME1_MEDIA_TYPE:
        return by_rows
    return max(by_rows, frame1_decode_bytes(location))


# --- Analysis runs -------------------------------------------------------------------------------


class OperatorClass(StrEnum):
    """How a verb's working memory grows: with its output rows, which grow with the root rows
    (`row_growing`), or with the groups it reduces the roots to (`reducer`)."""

    row_growing = "row_growing"
    reducer = "reducer"


# A verb's class follows its measured peak bytes per root row. A `rank` that keeps the periods apart
# grows rows. A verb added to the engine fails `tests/apis/datasets/test_pricing.py` until it is
# classed here.
VERB_CLASSES: dict[Verb, OperatorClass] = {
    Verb.AGGREGATE: OperatorClass.reducer,
    Verb.COMPARE: OperatorClass.row_growing,
    Verb.GROWTH: OperatorClass.reducer,
    Verb.RANK: OperatorClass.reducer,
    Verb.SHARE_OF: OperatorClass.row_growing,
    Verb.JOIN: OperatorClass.row_growing,
    Verb.FILTER: OperatorClass.reducer,
    Verb.SUM_OF: OperatorClass.row_growing,
    Verb.QUOTIENT_OF: OperatorClass.row_growing,
}
_PER_PERIOD_ROW_GROWING = frozenset({Verb.RANK})

# The worst measured, 1,704 (`share_of`), times 1.25.
ROW_GROWING_BYTES_PER_ROW = 2_130
# The worst measured reducer, 660 (`growth`), times 1.25.
REDUCER_BYTES_PER_ROW = 825
# The worst measured with few groups, 403 (`filter`), times 1.25.
LOW_CARDINALITY_REDUCER_BYTES_PER_ROW = 504
# Members of the roles times statistical variables.
LOW_CARDINALITY_GROUPS = 80_000
# The worst measured join, 1,399 a row of output, times 1.25.
JOIN_BYTES_PER_OUTPUT_ROW = 1_750
# Comparing two sets of summed values took up to 827 bytes a row, and the price is about 1.55 times
# that.
AMOUNT_BYTES_PER_ROW = 1_290
ANALYSIS_BASE_BYTES = STORED_RENDER_BASE_BYTES


# `years` is not a dimension a reducer's groups multiply by.
_YEARS_DIMENSION = "years"


@dataclass(frozen=True)
class Step:
    """One verb of a tree, as pricing reads it: the verb, whether it keeps periods apart, and
    the maximum recorded row count for each input (`input_rows`), `None` for
    an input they do not bound. Only a join's inputs are read (`join_output_rows`)."""

    verb: Verb
    per_period: bool = False
    input_rows: tuple[int | None, ...] = ()


def operator_class(step: Step) -> OperatorClass:
    if step.per_period and step.verb in _PER_PERIOD_ROW_GROWING:
        return OperatorClass.row_growing
    return VERB_CLASSES[step.verb]


@dataclass(frozen=True)
class RootRead:
    """One root a run reads: its recorded `rows`, its bytes in memory once read (`held`), and
    the groups its records bound (`groups`), `None` where they bound none."""

    rows: int
    held: int
    groups: int | None = None


def recorded_groups(dimensions: Iterable[tuple[str, int]], *, stat_vars: int | None) -> int | None:
    """`None` when the records bound no number of statistical variables."""
    if stat_vars is None:
        return None
    groups = stat_vars
    for label, count in dimensions:
        if label != _YEARS_DIMENSION:
            groups *= count
    return groups


def engine_bytes_per_row(steps: Iterable[Step], roots: Sequence[RootRead]) -> int:
    classes = {operator_class(step) for step in steps}
    if not classes:
        return 0
    if OperatorClass.row_growing in classes:
        return ROW_GROWING_BYTES_PER_ROW
    if roots and all(
        root.groups is not None and root.groups <= LOW_CARDINALITY_GROUPS for root in roots
    ):
        return LOW_CARDINALITY_REDUCER_BYTES_PER_ROW
    return REDUCER_BYTES_PER_ROW


def join_output_rows(step: Step, *, max_join_rows: int) -> int:
    """The most rows the join `step` writes.

    The engine's join is inner and refuses a repeated key on either side, so it writes at most two
    rows a matched key: twice the smaller input, and never more than `max_join_rows`.
    """
    known = [rows for rows in step.input_rows if rows is not None]
    if not known:
        return max_join_rows
    return min(max_join_rows, 2 * min(known))


def analysis_bytes(
    *,
    roots: Sequence[RootRead],
    steps: Sequence[Step],
    max_join_rows: int,
    amount_rows: int = 0,
    beside: int = 0,
) -> int:
    rows = sum(root.rows for root in roots)
    return (
        ANALYSIS_BASE_BYTES
        + sum(root.held for root in roots)
        + rows * engine_bytes_per_row(steps, roots)
        + sum(
            JOIN_BYTES_PER_OUTPUT_ROW * join_output_rows(step, max_join_rows=max_join_rows)
            for step in steps
            if step.verb is Verb.JOIN
        )
        + amount_rows * AMOUNT_BYTES_PER_ROW
        + beside
    )


def analysis(
    *,
    roots: Sequence[RootRead],
    steps: Sequence[Step],
    max_join_rows: int,
    cap: int | None,
    kind: PriceKind = PriceKind.analysis,
    amount_rows: int = 0,
    beside: int = 0,
) -> Price:
    """Raises:
    CapacityOverCeiling: The price passes `cap`, naming the most root rows such a tree fits.
    """
    held = analysis_bytes(
        roots=roots,
        steps=steps,
        max_join_rows=max_join_rows,
        amount_rows=amount_rows,
        beside=beside,
    )
    if cap is not None and held > cap:
        rows = sum(root.rows for root in roots)
        per_row = STORED_RENDER_BYTES_PER_ROW + engine_bytes_per_row(steps, roots)
        if rows and amount_rows:
            per_row += amount_rows * AMOUNT_BYTES_PER_ROW // rows
        fixed = held - rows * per_row
        most = max(0, (cap - fixed) // per_row)
        detail = (
            f"the {kind.value} reads {rows} root rows and holds {held} bytes, more than the "
            f"{cap} this caller may hold on this instance, which fits about {most} root rows "
            "of this tree. Read fewer rows (another slot binding, a shorter window) or ask "
            "from Studio."
        )
        raise CapacityOverCeiling(detail, detail=detail, ceiling_kind="bytes", count=held, cap=cap)
    return Price(held, kind)


# --- Exports -------------------------------------------------------------------------------------

# By format and whether it is a zip bundle, whose member is unzipped whole. The most measured, times
# 1.25.
EXPORT_SHAPE_BYTES_PER_FILE_BYTE: dict[tuple[str, bool], float] = {
    ("csv", False): 1.25,
    ("csv", True): 1.25,
    ("xlsx", False): 1.37,
    ("xlsx", True): 2.47,
    ("parquet", False): 1.11,
    ("parquet", True): 2.38,
}
# Margin for the reader's buffers.
EXPORT_SHAPE_BASE_BYTES = 16 * 2**20


def export_shape(size_bytes: int, *, format: str, bundle: bool, ledger: ByteLedger | None) -> Price:
    """Raises:
    CapacityOverCeiling: Past the cap of the caller's class.
    """
    multiple = EXPORT_SHAPE_BYTES_PER_FILE_BYTE[(format, bundle)]
    held = EXPORT_SHAPE_BASE_BYTES + math.ceil(multiple * size_bytes)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"reading the shape of a {format} file", held=held, cap=cap)
    return Price(held, PriceKind.export_shape)


# The peak of a render of a 250,000-row frame over its rows, times 1.25. Smaller frames peak higher
# a row but far below this total.
DERIVED_RENDER_BYTES_PER_ROW: dict[tuple[str, bool], int] = {
    ("csv", False): 1_223,
    ("csv", True): 1_283,
    ("xlsx", False): 1_069,
    ("xlsx", True): 1_075,
    ("parquet", False): 1_224,
    ("parquet", True): 1_267,
}


MAX_OUTPUT_ROWS = 250_000
"""Coverage cannot estimate a tree's rows, so this is checked once its top step has run."""


def derived_render(*, format: str, bundle: bool, max_rows: int, ledger: ByteLedger | None) -> Price:
    """Priced at `max_rows`, since a derived version records no row count.

    Raises:
        CapacityOverCeiling: Past the cap of the caller's class.
    """
    held = DERIVED_RENDER_BYTES_PER_ROW[(format, bundle)] * max_rows
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"rendering a derived {format} file", held=held, cap=cap)
    return Price(held, PriceKind.derived_render)


# --- Observations --------------------------------------------------------------------------------

# A base, a share per recorded row and a share per observation group, 1.25 times the measured fit.
OBSERVATIONS_BASE_BYTES = 128 * 2**20
OBSERVATIONS_BYTES_PER_ROW = 315
OBSERVATIONS_BYTES_PER_SERIES = 1_305


def observations_bytes(rows: int, *, series: int | None) -> int:
    """A version that records no count is priced at one group a row."""
    return (
        OBSERVATIONS_BASE_BYTES
        + OBSERVATIONS_BYTES_PER_ROW * rows
        + OBSERVATIONS_BYTES_PER_SERIES * (rows if series is None else min(series, rows))
    )


def observations_rows_fitting(cap: int, *, points_per_series: float) -> int:
    per_row = OBSERVATIONS_BYTES_PER_ROW + OBSERVATIONS_BYTES_PER_SERIES / max(
        1.0, points_per_series
    )
    return max(0, int((cap - OBSERVATIONS_BASE_BYTES) // per_row))


def observations(
    location: StoredArtifactLocation,
    *,
    rows: int,
    series: int | None,
    ledger: ByteLedger | None,
) -> Price:
    """Raises:
    CapacityOverCeiling: Past the cap of the caller's class, with the most rows that fit.
    """
    held = observations_bytes(rows, series=series)
    if location.media_type == FRAME1_MEDIA_TYPE:
        held = max(held, frame1_decode_bytes(location))
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        points = rows / series if series else 1.0
        most = observations_rows_fitting(cap, points_per_series=points)
        raise CapacityOverCeiling(
            f"the stored frame holds {rows} rows, more than the {most} a preview of its series "
            "can decode on this instance. Narrow the identity (another slot binding, a shorter "
            "window) to bring the frame under the ceiling.",
            ceiling_kind="rows",
            count=rows,
            cap=most,
        )
    return Price(held, PriceKind.observations)


# --- Serial tasks --------------------------------------------------------------------------------


def serial(ledger: ByteLedger) -> Price:
    """The whole ledger: the task bounds its memory by running one recipe at a time."""
    return Price(ledger.budget, PriceKind.serial)


__all__ = [
    "PARTY_TOTALS_CUT_BYTES_PER_ROW",
    "PLACE_TYPE_BYTES_PER_ROW",
    "XLSX_BYTES_PER_FILE_BYTE",
    "Price",
    "PriceKind",
    "RenderAsk",
    "RootRead",
    "Step",
    "analysis",
    "build",
    "class_cap",
    "derived_render",
    "export_shape",
    "facts_fold_bytes",
    "has_room",
    "observations",
    "own_class_cap",
    "party_totals_cut_build",
    "render",
    "render_with_facts",
    "serial",
    "stat_var_read",
    "stored_frame_compare",
    "with_shares",
    "xlsx_file",
]
