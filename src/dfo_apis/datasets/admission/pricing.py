"""What every frame holder asks of the byte ledger, priced from records before it reads a frame
byte.

Every ask a holder makes of `ledger.ByteLedger` is a `Price` this module returns: the bytes the
holder will have at its peak, and the `PriceKind` that names the holder on the grant line
(`admission.bounded_materialise_slot`). Each price is computed from what the records say (a
version's recorded rows, a location's recorded size, the verbs of a tree) before the holder
reads any frame byte, and each figure below was measured on Linux arm64 with the image's
allocator settings (`MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` at 131072). A price
that passes the cap of its caller's class refuses `over_ceiling` before any reservation, as a
`ledger.CapacityOverCeiling`, the type every capacity refusal takes, so no holder asks the
ledger above a cap (`ledger.AskAboveCap`). A background caller is limited to the
outside class's cap here, and one whose price fits that cap but not its declines at the
reservation, since a foreground caller could run it.

Every holder keeps seven rules:

1. Every ask comes from this module, computed from records before the holder reads a frame
   byte.
2. A reservation is the priced peak of one phase. A phase has no wait except the store
   reads and writes of its bytes and the fetches that produce them. Every ledger is bound, a
   task's one-holder ledger included.

   A render that writes a bare frame-layout Parquet file of a frame with no groupby reads its
   move facts in the same phase, and their summed read folds the frame again
   (`render.check_summed_read`). Where it runs there, the render's price has that fold
   (`render_with_facts`): a fold's share a row and a group beside the render's row and group charges, decided
   once, when the render is priced. A render whose price with the fold would pass its caller's
   class cap (`own_class_cap`), so that no render declines for the fold, or whose records bound no more than one `StatVar`, is priced alone, and its file
   defers the facts to the worker's refill, which reads them under a separate reservation
   (`facts_refill`, `operations.move_facts_refill`). A render priced with the fold waits
   for the render's and the fold's bytes together, up to `DATASETS_MATERIALISE_WAIT_SECONDS`
   (30 s by default) or the request deadline, and answers 503 when they do not free in time,
   where the render priced alone might have been granted.
3. Graph, client, record and lock waits sit between holders. A slot body returns a value that
   references no frame and returns only data recorded from that frame. The code
   after the slot reads the graph and reads and writes records. A holder never grows: nothing
   opens a scope beside a reservation, and a slot entered while the context has one raises
   (`admission.bounded_materialise_slot`).
4. A capacity refusal propagates. It is never read as a comparison verdict.
5. A serving path reads no frame to learn a fact a record can have.
6. A give-back never blocks, never raises into its caller and never runs ledger code inside
   ledger code (`ledger.ByteLedger`).
7. Sending a rendered response body keeps its bytes reserved without counting a holder
   (`ledger.Reservation.hand_over`). A send uses only the body and stream bytes
   and performs no store, record or graph reads. Each message can wait at most
   `derived_send_stall_seconds`. A release swap cuts the send off at once (`doors.derived`).

Rule 3 has these exceptions, and no others:

- Materialisation's SDMX and graph reads (`serve.materialise_scoped`), the empty-probe
  refusal checks included. They produce the rows the build charge prices and interleave with
  the fetch, so they cannot move.
- Enrichment label reads inside `render.render_and_store`. The refs come from the frame being
  rendered, and every priced byte is live.
- The observations preview releases its decoded frame and keeps a smaller reservation
  for the retained observation groups through graph reads and assembly
  (`doors.observations._snapshot_observations`, priced by `observations_retained_bytes`).

The prices:

- A build, rebuild or refresh reserves the build charge (`build`), which the row ceiling
  bounds, while it materialises and stores the canonical frame and statistics
  (`serve.build_version`). It describes and records the version with nothing, and a
  rendering the call asks for renders from the stored frame as a head hit does.
- A render from a stored frame reserves `STORED_RENDER_BASE_BYTES` and
  `STORED_RENDER_BYTES_PER_ROW` a recorded row, with `ARROW_FOLD_BYTES_PER_ROW` a row and
  `ARROW_FOLD_BYTES_PER_GROUP` a group for a fold, its groups bounded by the version's records
  (`groupby.recorded_fold_groups`) and one a row where they bound none, and a frame1 document
  at least its decode (`render`). A render whose file's move facts read the frame summed adds
  that fold where the sum fits its caller's class cap (`render_with_facts`), and the
  worker's refill of those facts prices the file, the stored frame and the fold
  (`facts_refill`).
- A comparison with a stored frame, by the publish door for a pair recorded without a frame
  hash and by an analysis run or verification for the pair it answers, reads that frame under
  a separate reservation, with nothing else, priced on its links before it reads any
  (`stored_frame_compare`).
- An analysis run reserves `ANALYSIS_BASE_BYTES`, the read of each root (`root_read_bytes`),
  an engine term of its root rows times its operator class's bytes a row, and a join term for
  each join over the most rows it writes (`join_output_rows`) (`analysis`). A verification
  prices the same, each rendering it makes in memory at its render price.
- A renewal reserves nothing: it copies its object server-side
  (`artifact_store.RenewingArtifactStore.renew`), so no frame byte enters the process.
- An export's read of its file's shape reserves a per-format multiple of the file
  (`export_shape`), and a derived file render a per-format share a row at the most rows a
  derived frame has (`derived_render`).
- An observations preview reserves a base, a share per recorded row and a share per recorded
  observation-group count (`observations`), then shrinks to the groups retained after freeing the frame
  (`observations_retained_bytes`).
- A publish reserves `PUBLISH_BASE_BYTES` and `PUBLISH_BYTES_PER_BODY_BYTE` times its decoded
  body, and again for each byte its text takes a character past one (`publish`).
- A serial maintenance task has its one-holder ledger whole (`serial`).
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
    publish = "publish"
    serial = "serial"
    facts_refill = "facts_refill"


@dataclass(frozen=True)
class Price:
    """The bytes a holder of `kind` asks of the ledger. Only this module builds one."""

    bytes: int
    kind: PriceKind


@overload
def class_cap(ledger: ByteLedger, *, caller: CallerClass | None = None) -> int: ...


@overload
def class_cap(ledger: ByteLedger | None, *, caller: CallerClass | None = None) -> int | None: ...


def class_cap(ledger: ByteLedger | None, *, caller: CallerClass | None = None) -> int | None:
    """The most bytes a holder of `caller`, else of the caller in context, may reserve, as a price
    is checked against it: its class's cap. Use the outside class cap when pricing a background caller. The reservation
    still checks the background class limit (`admission.bounded_materialise_slot`). Return `None`
    without a ledger."""
    if ledger is None:
        return None
    caller = caller_class() if caller is None else caller
    return ledger.cap(CallerClass.outside if caller is CallerClass.background else caller)


def own_class_cap(ledger: ByteLedger | None) -> int | None:
    """The most bytes a reservation of the caller in context may take: its class's cap, a
    background caller's included, past which its reservation declines
    (`admission.bounded_materialise_slot`). `None` with no ledger. An optional share of a price
    is limited to it, so the share never makes a reservation decline."""
    if ledger is None:
        return None
    return ledger.cap(caller_class())


def has_room(price: Price, share: int, *, ledger: ByteLedger | None) -> bool:
    """Whether an optional `share` of bytes beside `price` is within the cap of the caller in
    context (`own_class_cap`). A holder with no room does without what the share is for."""
    cap = own_class_cap(ledger)
    return cap is None or price.bytes + share <= cap


def with_shares(price: Price, shares: int) -> Price:
    """`price` with the optional `shares` that it has room for (`has_room`)."""
    return Price(price.bytes + shares, price.kind)


def _over_cap(*, what: str, held: int, cap: int) -> CapacityOverCeiling:
    detail = (
        f"{what} holds {held} bytes, more than the {cap} this caller may hold on this instance."
    )
    return CapacityOverCeiling(detail, detail=detail, ceiling_kind="bytes", count=held, cap=cap)


# --- Builds and renders --------------------------------------------------------------------------


def build(build_charge: int) -> Price:
    """An inline build, rebuild or refresh, or a v2 file job's render of a version's bundle
    (`doors.worker.v2_jobs.run_file_job`): `DATASETS_MATERIALISE_BUILD_CHARGE_BYTES`,
    which the settings keep within every class's cap."""
    return Price(build_charge, PriceKind.build)


# Peak bytes the party-totals cut of a v2 build needs for a row of the frame it cuts
# (`builds.build.leave_party_totals_out`): a 2,000,000-row frame whose one total shares a cell
# with almost every row peaked 2,105 MiB above its start, which this share covers.
PARTY_TOTALS_CUT_BYTES_PER_ROW = 1_100


def party_totals_cut_build(build_charge: int, *, rows: int, ledger: ByteLedger | None) -> Price:
    """A v2 build of a definition that leaves party totals out, whose cut uses memory in
    proportion to the frame: the larger of the build charge (`build`) and
    `PARTY_TOTALS_CUT_BYTES_PER_ROW` for each of the `rows` the build estimates.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`), so the
            build is refused before it reserves anything.
    """
    held = max(build_charge, PARTY_TOTALS_CUT_BYTES_PER_ROW * rows)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"leaving party totals out of {rows} rows", held=held, cap=cap)
    return Price(held, PriceKind.build)


# Bytes a v2 file job's xlsx keeps in memory for each byte of the version's named Parquet, which it
# reads whole, and of its CSV, whose size stands for the cells decoded from that Parquet
# (`later_files.write_xlsx`): the file, the table read from it, and a chunk of workbook rows. The
# largest sheet, 1,048,575 rows and 176 MB of both files, peaked at 4.0 bytes for each.
XLSX_BYTES_PER_FILE_BYTE = 5


def xlsx_file(
    build_charge: int, *, parquet_bytes: int, csv_bytes: int, ledger: ByteLedger | None
) -> Price:
    """A v2 file job's render of a version's xlsx (`doors.worker.v2_jobs.run_file_job`): the
    larger of the build charge (`build`) and `XLSX_BYTES_PER_FILE_BYTE` for each byte of the
    recorded named Parquet and CSV.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`), so the
            job is refused before it reserves or reads anything.
    """
    held = max(build_charge, XLSX_BYTES_PER_FILE_BYTE * (parquet_bytes + csv_bytes))
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(
            what=f"an xlsx of {parquet_bytes + csv_bytes} stored bytes", held=held, cap=cap
        )
    return Price(held, PriceKind.build)


def frame1_decode_bytes(location: StoredArtifactLocation) -> int:
    """The bytes the decode of the frame1 document at `location` uses, the document included:
    `STORED_RENDER_BASE_BYTES` and `FRAME1_DECODE_BYTES_PER_BYTE` a recorded byte."""
    return STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * location.size_bytes


def stored_render_charge(
    location: StoredArtifactLocation,
    *,
    rows: int,
    folds: bool,
    fold_max_rows: int,
    groups: int | None = None,
) -> int:
    """The bytes a render from the stored frame at `location` needs, priced from its recorded
    `rows` before it is read (`config.stored_render_bytes`): the render's base and share per
    row, and when the render `folds` it, a fold's share for at most `fold_max_rows` rows and
    for the `groups` groups the records bound it to keep (`groupby.recorded_fold_groups`), one
    a row when `groups` is `None`. A frame1 document has at least its decode
    (`frame1_decode_bytes`): its decode's transient objects are freed before the render has
    its rows, so the larger of the two is its peak."""
    charge = stored_render_bytes(rows, folds=folds, fold_max_rows=fold_max_rows, groups=groups)
    if location.media_type == FRAME1_MEDIA_TYPE:
        return max(charge, frame1_decode_bytes(location))
    return charge


# Bytes a summed read that keeps two measures apart (`builds.summed_roots.SummedRoot.summed`) has
# above one sum of the same frame: a copy of one measure's rows, a share a row, and the sums
# stacked in one frame, a share a group. 1,000,000 rows with 95% under one measure, in the image
# with its allocator settings, peaked at 292 bytes a row above the price of one sum with 225,403
# groups and at 652 with a group a row, which is about 187 a row and 465 a group. The shares are at
# least 1.25 times those, and the one a row covers the 333 bytes that a row of that frame has.
MEASURE_COPY_BYTES_PER_ROW = 350
MEASURE_STACK_BYTES_PER_GROUP = 600

# Bytes a row that a run has for the types of the places in one column a `filter` keeps a level of
# (`builds.stored_versions.StoredVersions.locate`): the lookup of each place, the column, and the frame made
# with it. 200,000 rows had 373 a row with a place a row, and 305 with 200 places. The share is
# 1.25 times the most.
PLACE_TYPE_BYTES_PER_ROW = 470


def grouped_read_bytes(rows: int, *, groups: int | None, apart: bool) -> int:
    """The bytes a summed read of a stored canonical frame of `rows` rows needs: a render
    that folds every row (`config.stored_render_bytes`) and keeps `groups` groups, one a row
    when `groups` is `None`, and where it may sum two measures `apart`, the copy of the rows of one
    and the stack of their sums."""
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
    """A render from the stored frame at `location`, of `rows` recorded rows, that `folds` it
    or not (`current.render_folds`), its fold priced up to `fold_max_rows` rows and `groups`
    groups, one a row when `None` (`stored_render_charge`). Every render from a stored frame
    prices itself here before it reserves.

    Raises:
        CapacityOverCeiling: `rows`, past the cap of the caller's class (`class_cap`), with the
            most rows such a render fits, keeping the same groups, as its cap.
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
    """The bytes the summed read of a file's move facts folds beside the render that wrote it
    (`render.check_summed_read`): `ARROW_FOLD_BYTES_PER_ROW` for each of at most
    `fold_max_rows` of the frame's `rows`, since the read refuses a frame past its fold ceiling
    before it folds (`render.refuse_past_fold_ceiling`), and `ARROW_FOLD_BYTES_PER_GROUP` for
    each of at most `groups` groups it keeps, one a folded row when `groups` is `None`."""
    folded = min(rows, fold_max_rows)
    kept = folded if groups is None else min(groups, folded)
    return folded * ARROW_FOLD_BYTES_PER_ROW + kept * ARROW_FOLD_BYTES_PER_GROUP


@dataclass(frozen=True)
class RenderAsk:
    """A render's price, and whether it has the fold of its file's move facts' summed read
    (`render_with_facts`), so the render runs that read in place of deferring it."""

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
    """A render's price (`render`) and, when `facts_fold` says its file's move facts read the
    frame summed, the fold of that read added (`facts_fold_bytes`, its groups bounded by
    `facts_groups`). The fold is added only when the frame's `rows` are within the fold ceiling
    `fold_max_rows` and the sum fits the cap of the caller's class (`own_class_cap`), the
    bytes its reservation may take, a background caller's cap included; otherwise the
    render is priced alone and `sums_facts` is false, so the file defers its facts to the
    worker's refill. No render declines for its facts' fold. This is
    the one place the decision is made.

    Raises:
        CapacityOverCeiling: `rows`, the render alone passes the caller's class cap (`render`).
    """
    price = render(
        location, rows=rows, folds=folds, fold_max_rows=fold_max_rows, ledger=ledger, groups=groups
    )
    if not facts_fold or rows > fold_max_rows:
        # A fold of more rows than its ceiling refuses them (`render.refuse_past_fold_ceiling`),
        # so the file defers its facts to the worker's refill, whose ceiling is larger.
        return RenderAsk(price=price, sums_facts=False)
    combined = price.bytes + facts_fold_bytes(
        rows, fold_max_rows=fold_max_rows, groups=facts_groups
    )
    cap = own_class_cap(ledger)
    if cap is not None and combined > cap:
        return RenderAsk(price=price, sums_facts=False)
    return RenderAsk(price=Price(combined, PriceKind.render), sums_facts=True)


def facts_refill(
    copies: Sequence[StoredArtifactLocation],
    *,
    rows: int,
    file_bytes: int,
    fold_max_rows: int,
    ledger: ByteLedger | None,
    groups: int | None = None,
) -> Price:
    """The worker's refill of a file's move facts (`operations.move_facts_refill`), priced
    before it reads a byte: the file's recorded `file_bytes`, the stored frame it reads at
    `rows` recorded rows priced as for a render (`stored_render_charge`), at the
    dearest of the `copies` the read may request, and the summed read's fold
    (`facts_fold_bytes`), its groups bounded by `groups`, one a row when `None`. A render that
    sums its facts asks the same beside its file (`render_with_facts`).

    Raises:
        CapacityOverCeiling: `bytes`, past the caller's class cap (`own_class_cap`), which
            its reservation would decline.
    """
    frame = max(
        (
            stored_render_charge(copy, rows=rows, folds=False, fold_max_rows=fold_max_rows)
            for copy in copies
        ),
        default=STORED_RENDER_BASE_BYTES,
    )
    held = file_bytes + frame + facts_fold_bytes(rows, fold_max_rows=fold_max_rows, groups=groups)
    cap = own_class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what="the move facts refill", held=held, cap=cap)
    return Price(held, PriceKind.facts_refill)


def stored_frame_read_bytes(location: StoredArtifactLocation, *, rows: int) -> int:
    """The bytes a read of the stored frame at `location`, of `rows` rows, into a `Frame`
    uses: a frame1 document's decode, the document included, priced on its recorded size
    (`frame1_decode_bytes`), else a render of `rows` rows (`config.stored_render_bytes`), the
    object included."""
    if location.media_type == FRAME1_MEDIA_TYPE:
        return frame1_decode_bytes(location)
    return stored_render_bytes(rows, folds=False, fold_max_rows=0)


def stored_frame_compare(
    copies: Sequence[StoredArtifactLocation], *, rows: int, ledger: ByteLedger | None
) -> Price:
    """A read of a pair's stored frame to hash it, as the publish door compares a pair recorded
    without a frame hash (`render.linked_stored_frame`), where `copies` are the links the read
    may request: the pair's canonical frames and its frame1 documents within the decode bound.
    It has `STORED_RENDER_BASE_BYTES`, and at most the read of one copy
    (`stored_frame_read_bytes`) at the pair's recorded `rows` beside the recorded size of each
    other copy, which a copy that skips decoding may keep in memory while the next is read.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`).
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
    """A read of the `stat_var` column of the stored frame at `location`, of `rows` recorded
    rows: a frame1 document's whole decode, else a read of that many rows
    (`stored_frame_read_bytes`).

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`).
    """
    held = stored_frame_read_bytes(location, rows=rows)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what="reading the StatVars of a stored frame", held=held, cap=cap)
    return Price(held, PriceKind.stat_var_read)


def root_read_bytes(location: StoredArtifactLocation | None, *, rows: int) -> int:
    """The bytes an analysis root of `rows` recorded rows has once read: a stored frame read
    (`stored_frame_read_bytes`), a frame1 document at the larger of its decode and its rows,
    and a root with no stored frame located, read from a file or a rendering, by its rows."""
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


# Each engine verb's class. A verb's peak above its root frames was measured per root row on
# Linux arm64 at 250,000, 1,000,000 and 2,000,000 rows, at 200 and at 125,000 to 1,000,000
# entities: `share_of` peaked at 1,704 bytes a root row, `sort` (a per-period rank) at 1,282,
# `join` at 1,399, `sum_of` at 961 and `compare` at 903, and every other verb at most 661
# (`growth`, high cardinality). `quotient_of` runs `share_of`'s code. A `rank` that keeps the
# periods apart (`per_period`) writes a row per entity and period, so it is row-growing; one
# that collapses them reduces (`_PER_PERIOD_ROW_GROWING`). A verb added to the engine fails
# `tests/apis/datasets/test_pricing.py` until it is classed here.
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

# Bytes a root row a row-growing verb uses above its roots: the worst measured, 1,704
# (`share_of`, 1,000,000 entities), times 1.25.
ROW_GROWING_BYTES_PER_ROW = 2_130
# Bytes a root row a reducer uses above its roots: the worst measured, 660 (`growth`, high
# cardinality), times 1.25.
REDUCER_BYTES_PER_ROW = 825
# Bytes a root row a reducer uses when its roots have few groups (`LOW_CARDINALITY_GROUPS`):
# the worst measured at 200 entities, 403 (`filter`, 250,000 rows), times 1.25.
LOW_CARDINALITY_REDUCER_BYTES_PER_ROW = 504
# The most groups a root may record and still price as low cardinality: its roles' member
# counts multiplied, times its statistical variables (`ResolvedRoot.groups`). The low-cardinality cases
# measured had 200 reporters and up to 400 counterparts, 80,000 pairs, with one `StatVar`.
LOW_CARDINALITY_GROUPS = 80_000
# Bytes a join uses per output row, beside its roots: the worst measured, 1,399 a row of its
# 2 x 250,000-row output, times 1.25. A join writes at most `join_output_rows` rows.
JOIN_BYTES_PER_OUTPUT_ROW = 1_750
# Bytes a row of what a run's values add up takes (`dfo_analysis_engine.run.amounts`), while a sum
# compares two sets of them. A comparison of two sides over 300,000 rows and two years, with eight
# role columns, the most one dataset has, takes up to 827 of resident memory. The price is about
# 1.55 times that.
AMOUNT_BYTES_PER_ROW = 1_290
# What a run has beside its roots and the engine: the store of its output, written a row
# group at a time, and its digest, as a render from a stored frame has them.
ANALYSIS_BASE_BYTES = STORED_RENDER_BASE_BYTES


# The coverage dimension that counts a version's years, which a reducer's groups do not
# multiply by (`dfo_data_tools.materialise.frames.columnar`).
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
    """The class `step`'s verb is priced in (`VERB_CLASSES`)."""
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
    """The most groups a version's records bound: the member count of each coverage dimension
    but `years` (`manifest_models.CoverageDimension`), multiplied, times its `stat_vars`
    statistical variables as its records bound them (`groupby.recorded_stat_var_bound`), `None` where they
    bound none."""
    if stat_vars is None:
        return None
    groups = stat_vars
    for label, count in dimensions:
        if label != _YEARS_DIMENSION:
            groups *= count
    return groups


def engine_bytes_per_row(steps: Iterable[Step], roots: Sequence[RootRead]) -> int:
    """Extra bytes per root row used by the tree's verbs: the row-growing figure when
    any verb grows rows, else the reducer figure, low when every root records at most
    `LOW_CARDINALITY_GROUPS` groups. A tree of no verb has none."""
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
    """The most rows the join `step` writes, from the row counts of its inputs (`Step.input_rows`).

    The engine's join (`dfo_analysis_engine.verbs.join.run_join`) is an inner join, its only
    kind, on the join keys and `time_period`. It refuses `JoinAmbiguousKeyError` when a key
    repeats on either side, before it matches, so every key it matches pairs one row of each
    side, and it writes two rows a matched key, one a side. It therefore writes at most twice
    the rows of its smaller input, and refuses `JoinResultTooLargeError` past `max_join_rows`
    (`Policy.max_frame_rows`) before it builds an output column. An input whose rows the
    records do not bound leaves the other to bound the join; with neither, `max_join_rows`."""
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
    """The bytes a run over `roots` of `steps` needs: `ANALYSIS_BASE_BYTES`, each root's read,
    the engine term (the root rows times `engine_bytes_per_row`) and, for each join,
    `JOIN_BYTES_PER_OUTPUT_ROW` times the most rows it writes (`join_output_rows`). A run that
    states what its values add up holds `amount_rows` rows of it, and `beside` is what its
    caller holds through the run."""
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
    """An analysis run, or with `kind` a verification, over `roots` (`analysis_bytes`).

    Raises:
        CapacityOverCeiling: `bytes`, when the price passes `cap` (`class_cap`), naming the root
            rows and the most root rows such a tree fits.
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


def analysis_rows_fitting(
    cap: int, *, operator: OperatorClass, roots: int = 1, joins: int = 0, max_join_rows: int = 0
) -> int:
    """The most root rows a tree of `operator`'s class over `roots` roots read from stored
    frames fits within `cap` (`analysis_bytes`), 0 when none does, with `joins` joins over
    those roots split evenly between two sides, so each join writes a row a root row
    (`join_output_rows`), at most `max_join_rows`. A reducer is priced at high cardinality."""
    per_row = STORED_RENDER_BYTES_PER_ROW + (
        ROW_GROWING_BYTES_PER_ROW
        if operator is OperatorClass.row_growing
        else REDUCER_BYTES_PER_ROW
    )
    fixed = ANALYSIS_BASE_BYTES + roots * STORED_RENDER_BASE_BYTES
    joined = joins * JOIN_BYTES_PER_OUTPUT_ROW
    under = (cap - fixed) // (per_row + joined)
    if under <= max_join_rows:
        return max(0, under)
    return max(0, (cap - fixed - joined * max_join_rows) // per_row)


# --- Exports -------------------------------------------------------------------------------------

# Peak bytes `exports.file_shape` uses per byte of the file it reads, the file included, by
# format and whether it is a zip bundle: the most measured over files of 50,000, 100,000 and
# 250,000 rows, times 1.25. A CSV streams, so memory use is close to the file size; a bundle's xlsx or
# Parquet member is unzipped whole beside the bundle. Each figure here and below is the peak
# resident growth of one case in a fresh interpreter on Linux arm64 with the image's
# allocator settings (`MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` at 131072).
EXPORT_SHAPE_BYTES_PER_FILE_BYTE: dict[tuple[str, bool], float] = {
    ("csv", False): 1.25,
    ("csv", True): 1.25,
    ("xlsx", False): 1.37,
    ("xlsx", True): 2.47,
    ("parquet", False): 1.11,
    ("parquet", True): 2.38,
}
# What an export's shape read has beside its file: none measured above the file, kept as
# margin for the reader's buffers.
EXPORT_SHAPE_BASE_BYTES = 16 * 2**20


def export_shape(size_bytes: int, *, format: str, bundle: bool, ledger: ByteLedger | None) -> Price:
    """An export's read of the shape of its file of `size_bytes` recorded bytes, in `format`,
    alone or in a bundle (`exports._stored_file_shape`): `EXPORT_SHAPE_BASE_BYTES` and the
    format's multiple of the file (`EXPORT_SHAPE_BYTES_PER_FILE_BYTE`).

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`).
    """
    multiple = EXPORT_SHAPE_BYTES_PER_FILE_BYTE[(format, bundle)]
    held = EXPORT_SHAPE_BASE_BYTES + math.ceil(multiple * size_bytes)
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"reading the shape of a {format} file", held=held, cap=cap)
    return Price(held, PriceKind.export_shape)


# Peak bytes a derived file render has per row of the derived frame it reads, the stored
# frame, its decode and the file included, by format and whether it is a zip bundle: the
# render of a 250,000-row frame, the most a derived frame has, over its rows, times 1.25.
# Smaller frames peaked higher a row, up to 1,687 bytes at 50,000 rows, but far below this
# price's total.
DERIVED_RENDER_BYTES_PER_ROW: dict[tuple[str, bool], int] = {
    ("csv", False): 1_223,
    ("csv", True): 1_283,
    ("xlsx", False): 1_069,
    ("xlsx", True): 1_075,
    ("parquet", False): 1_224,
    ("parquet", True): 1_267,
}


def derived_render(*, format: str, bundle: bool, max_rows: int, ledger: ByteLedger | None) -> Price:
    """A derived file render in `format`, alone or in a bundle (`derived.render_derived_file`,
    `derived.restore_frame_file`): the format's bytes a row (`DERIVED_RENDER_BYTES_PER_ROW`) at
    `max_rows`, the most rows a derived frame has (`doors.publish.PUBLISH_MAX_ROWS`), since a
    derived version records no row count.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class (`class_cap`).
    """
    held = DERIVED_RENDER_BYTES_PER_ROW[(format, bundle)] * max_rows
    cap = class_cap(ledger)
    if cap is not None and held > cap:
        raise _over_cap(what=f"rendering a derived {format} file", held=held, cap=cap)
    return Price(held, PriceKind.derived_render)


# --- Observations --------------------------------------------------------------------------------

# The memory an observations preview uses as it decodes a stored frame to Python objects and groups
# its rows into observation groups (`doors.observations._load_series_reads`): a base, a share per recorded
# row and a share per observation group. Measured over canonical frames of 250,000, 1,000,000 and
# 2,000,000 rows grouped into 25-point and 1-point sequences, the preview peaked at 183, 419 and 711
# MB and at 417, 1,410 and 2,704 MB, which a base of 127 MB, 251 bytes a row and 1,043 bytes a
# groups fit. The shares are those times 1.25.
OBSERVATIONS_BASE_BYTES = 128 * 2**20
OBSERVATIONS_BYTES_PER_ROW = 315
OBSERVATIONS_BYTES_PER_SERIES = 1_305
# Bytes the retained observation groups use after the preview frees the frame, per point and per observation group
# (`dfo_apis.search.render.observations.SeriesRead`): 89 and 705 measured with `tracemalloc` over the same
# frames, times 1.25.
OBSERVATIONS_RETAINED_BYTES_PER_POINT = 112
OBSERVATIONS_RETAINED_BYTES_PER_SERIES = 882


def observations_bytes(rows: int, *, series: int | None) -> int:
    """The bytes a preview of a stored frame of `rows` recorded rows in `series` recorded
    observation group has, one group per row when the version records no count."""
    return (
        OBSERVATIONS_BASE_BYTES
        + OBSERVATIONS_BYTES_PER_ROW * rows
        + OBSERVATIONS_BYTES_PER_SERIES * (rows if series is None else min(series, rows))
    )


def observations_rows_fitting(cap: int, *, points_per_series: float) -> int:
    """The most recorded rows a preview whose groups contain `points_per_series` points each fits within
    `cap` (`observations_bytes`), 0 when none does."""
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
    """An observations preview of the stored frame at `location`, of `rows` recorded rows in
    `series` recorded observation groups (`observations_bytes`), a frame1 document at least its decode
    (`frame1_decode_bytes`).

    Raises:
        CapacityOverCeiling: `rows`, past the cap of the caller's class (`class_cap`), with the
            most rows that fit in a preview with groups of that length.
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


def observations_retained_bytes(*, points: int, series: int) -> int:
    """The bytes for `series` observation groups with `points` points in total, after freeing the decoded frame:
    what a preview keeps through its graph reads for labels."""
    return (
        OBSERVATIONS_RETAINED_BYTES_PER_POINT * points
        + OBSERVATIONS_RETAINED_BYTES_PER_SERIES * series
    )


# --- Publishes -----------------------------------------------------------------------------------

# What a publish reserves on the byte ledger: `PUBLISH_BASE_BYTES` and
# `PUBLISH_BYTES_PER_BODY_BYTE` times its decoded body (`publish_charge`). Measured through the
# publish door in a fresh process on Linux with the image's allocator settings, the larger of a
# publish whose rows each start an observation group and one of the same bytes in groups of 50 periods
# peaked above the idle process at 26.9 MiB at 10,000 rows of 70 bytes, 88.0 MiB at 100,000
# rows of 72 bytes, 194.9 MiB at 250,000 rows of 73 bytes, 184.7 MiB at 250,000 rows of 132
# bytes, and 721.5 MiB at 240,000 rows of 532 bytes (121.8 MiB). Bodies past 30 MiB peak at 5.5
# to 6.0 times their size, and smaller ones at up to 90.6 MiB beyond six times it. The base
# covers both. At the defaults `doors.publish.MAX_PUBLISH_BODY_BYTES` is charged 866.5 MiB,
# within the 960 MiB outside cap. Those bodies were ASCII. The decoded text takes one, two or
# four bytes a character, as its widest character needs (`doors.publish._TextBytes`), and the
# decode of a 31,777,976-byte body peaked on macOS at 5.86 times its size as ASCII, 6.83 times
# with one euro sign and 8.65 times with one character past the Basic Multilingual Plane, so
# each byte the text takes past one a character is charged again (`publish_charge`'s
# `text_bytes_per_byte`).
PUBLISH_BASE_BYTES = 128 * 2**20
PUBLISH_BYTES_PER_BODY_BYTE = 6


def publish_charge(decoded_bytes: int, *, text_bytes_per_byte: int = 1) -> int:
    """The bytes a publish of `decoded_bytes` decoded body bytes uses: `PUBLISH_BASE_BYTES`
    and `PUBLISH_BYTES_PER_BODY_BYTE` times its size, and the bytes its decoded text takes
    past one a body byte, when it takes `text_bytes_per_byte` a body byte."""
    per_byte = PUBLISH_BYTES_PER_BODY_BYTE + text_bytes_per_byte - 1
    return PUBLISH_BASE_BYTES + per_byte * decoded_bytes


def publish(decoded_bytes: int, *, text_bytes_per_byte: int) -> Price:
    """A publish (`publish_charge`). The publish door refuses a body whose price passes the cap
    its caller's price is checked against (`class_cap`) before it reserves
    (`doors.publish.publish_decoded_cap`)."""
    return Price(
        publish_charge(decoded_bytes, text_bytes_per_byte=text_bytes_per_byte), PriceKind.publish
    )


# --- Serial tasks --------------------------------------------------------------------------------


def serial(ledger: ByteLedger) -> Price:
    """What a maintenance task that runs one recipe at a time reserves on its single-holder
    ledger (`ledger.ByteLedger.single`): all of it. The task bounds its memory by running
    serially, and the ledger only marks the context as having a reservation."""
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
    "facts_refill",
    "has_room",
    "observations",
    "own_class_cap",
    "party_totals_cut_build",
    "publish",
    "publish_charge",
    "render",
    "render_with_facts",
    "serial",
    "stat_var_read",
    "stored_frame_compare",
    "with_shares",
    "xlsx_file",
]
