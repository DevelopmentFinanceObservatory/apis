"""Measure the resident memory of groupby folds against the bytes the ledger grants them.

A render from a stored canonical frame that folds a groupby reserves
`pricing.stored_render_charge`: `config.STORED_RENDER_BASE_BYTES` and
`config.STORED_RENDER_BYTES_PER_ROW` a row, and for the fold the larger of the Arrow fold's
share (`config.ARROW_FOLD_BYTES_PER_ROW` a row and `config.ARROW_FOLD_BYTES_PER_GROUP` a group
it keeps, here the groups the render writes) and the row fold's (`config.ROW_FOLD_BYTES_PER_ROW`
a row). Two such renders that the byte ledger admits together can reach its whole budget, so
the charge holds only while each fold, and any two folds together, peak within what they were
granted.

The frame has `--rows` rows of 200 StatVars, each coded with its own `crsPurpose`, over up to 30
providers, 150 recipients and 52 years, and the render groups it by `crsPurpose`. Each StatVar
is one code, so the fold of the first axis (`stat_var`) keeps one group a row, as spec_09ff's
does, and the fold's output is as large as its input.

With `--groups G`, each StatVar also carries a summable `crsFlow` code, and the groupby by
`crsPurpose` sums that axis away, so the render writes about `G` groups of `rows // G` StatVars
each, one `crsPurpose` and cell per group. The first fold still keeps one group a row, since
the decoded codes tell every StatVar apart (`groupby.refuse_stat_var_collision`); the sum over
`crsFlow` reduces the rows to the groups. A frame of more rows a group holds more StatVars: at
most 4,000 when groups hold fewer than 4,000 rows, else one group's rows.

`--path arrow`, the default, folds frames the Arrow fold sums (`groupby_columnar._grouped_sums`).
`--path python` folds a frame that sends the first fold to the row fold
(`reshape.fold_groupby_sum_chunks`), each `--fallback` by one of its causes:

- `facet`: the frame's first row has a twin in its group whose `measurementMethod` is
  `Estimated`, so the group's facet differs and the fold sums it to an estimated total. The
  frame holds one row more than `--rows`, and the render writes its groups.
- `absent`: the code index and the trace hold one more StatVar, coded as the first one and with
  no row, so the groups of its codes miss a member the source does not declare zero. The fold
  reads every row and refuses `rollup_not_summable`.
- `order`: the stored frame's last two rows are swapped, so its rows leave grain order at the
  last row, where the fold refuses.
- `nulls`: the frame's last value is null. A stored frame cannot hold one (`read_stored_frame`
  refuses it), so the value is set in the frame read, and the fold fails at that row.

Each fold takes the head-hit path of `current._rendered_from_frame`: under a reservation on a
`ledger.ByteLedger` at the defaults, granted at `pricing.stored_render_charge`, it reads the
stored frame's bytes (`store_errors.read_stored_frame`) and renders a CSV groupby with
`render.render_and_store` into a store that hashes and drops what it is given, as a live store's
streamed upload holds none of it.

Each measurement runs in a fresh interpreter. A warm-up fold of a small frame on the Arrow path
first loads every import and cache, the idle figure is read after it, and a thread samples
resident memory every 5 ms while the measured folds run. Each fold is measured alone, then both
together: the two reservations are taken before either fold starts. The first fold reserves as
a Studio caller and the second as an outside caller, so the ledger admits a pair up to its whole
budget, as it does in service. A pair whose grants pass the default budget runs on a ledger
widened to hold them, and `--alone` skips the pair. The render's fold ceiling is set to the
frame's rows, so the measurement folds frames past the service's ceiling. Set
`MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` to 131072, as the Dockerfile does, for
figures that stand for the service: glibc reads them at start, and macOS ignores them.

One JSON line per run goes to stdout. Each fold reports its rows, the groups its render wrote
and its StatVars. `arrow_max_bytes` is the most Arrow's memory pool held at once, beside the
resident peak, which adds what the pool's allocator kept. `implied_fold_bytes_per_row` is the
fold's share a row at which the charge would equal the measured peak, with the base and the
render's share a row as they are: on the Arrow path `ARROW_FOLD_BYTES_PER_ROW`, beside the
fold's share a group, and on the row fold's path `ROW_FOLD_BYTES_PER_ROW`. It means little
below about 100,000 rows, where the base dominates.

Usage:
    uv run python scripts/measure_fold_rss.py --rows 50000
    uv run python scripts/measure_fold_rss.py --rows 700000 --rows 352793
    uv run python scripts/measure_fold_rss.py --rows 2000000 --groups 100 --alone
    uv run python scripts/measure_fold_rss.py --path python --fallback facet --rows 300000 --alone
"""

from __future__ import annotations

import argparse
import contextvars
import gc
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame
from dfo_frame_grammar.arrow import build_frame_from_arrow

from artifact_store import ArtifactStore, StoredArtifact, Tier
from code_index import CodeIndex, CodeRow, CodeSystemDeclaration, IndexStamp
from code_index.types import StatVarRow
from dataset_store.snapshot import StoredArtifactLocation
from datasets_api import pricing, render
from datasets_api.config import (
    ARROW_FOLD_BYTES_PER_GROUP,
    ARROW_FOLD_BYTES_PER_ROW,
    DEFAULT_BUDGET_BYTES,
    DEFAULT_FLAT_CHARGE_BYTES,
    DEFAULT_STUDIO_RESERVE_BYTES,
    ROW_FOLD_BYTES_PER_ROW,
    STORED_RENDER_BASE_BYTES,
    STORED_RENDER_BYTES_PER_ROW,
)
from datasets_api.ledger import ByteLedger, CallerClass, rss_bytes
from datasets_api.mint_models import GroupbyOptions, MintOptions
from datasets_api.store_errors import read_stored_frame
from dfo_platform.config import PublicSiteSettings
from graph_release.context import bind_release
from graph_release.service import Release
from materialise import groupby_columnar
from materialise.enrichment import EnrichmentLookup, GraphReader
from materialise.errors import MaterialisationUsageError
from materialise.formats import CANONICAL_FRAME_MEDIA_TYPE, write_canonical_frame
from materialise.reshape import RollupNotSummableError

_STAT_VARS = 200
# The most StatVars a frame of `--groups` holds while its groups hold fewer rows.
_MAX_STAT_VARS = 4_000
_PROVIDERS = 30
_RECIPIENTS = 150
_YEARS = tuple(str(year) for year in range(1973, 2025))
_PROVENANCE = "OECD_CRS"
_WARM_UP_ROWS = 2_000
_SAMPLE_SECONDS = 0.005
_CHILD_TIMEOUT_SECONDS = 1_800


_CELLS = _PROVIDERS * _RECIPIENTS * len(_YEARS)
_FLOW_SYSTEM = "crsFlow"
_METHOD_COLUMN = "measurementMethod"
_ESTIMATED_METHOD = "Estimated"
# The StatVar the `absent` fallback adds to the code index and the trace, with no row.
_ABSENT_STAT_VAR = "CRSSyntheticAbsent"
# Each `--fallback` of `--path python`, and what its fold ends in: the groups written, or the
# error it raises once it has read the frame (see the module docstring).
FALLBACKS: dict[str, type[BaseException] | None] = {
    "facet": None,
    "absent": RollupNotSummableError,
    "order": MaterialisationUsageError,
    "nulls": AssertionError,
}


@dataclass(frozen=True)
class FrameShape:
    """A frame of `rows` rows whose render writes `groups` groups. Each group is one
    `crsPurpose` in one (provider, recipient, year) cell and holds `flows` StatVars, one a
    `crsFlow` code: `full_groups` groups over `purposes` purposes, cell after cell, and, when
    `remainder` is set, one group of an extra purpose holding that many StatVars. Without
    `flow_axis` each StatVar is its purpose alone and every group one row. `asked` is the
    groups `frame_shape` was asked for, and `fallback` the cause by which the frame sends its
    first fold to the row fold (`FALLBACKS`), `None` for one the Arrow fold sums."""

    rows: int
    asked: int | None
    flows: int
    purposes: int
    full_groups: int
    remainder: int
    flow_axis: bool
    fallback: str | None = None

    @property
    def groups(self) -> int:
        return self.full_groups + (1 if self.remainder else 0)

    @property
    def frame_rows(self) -> int:
        """The rows the stored frame holds: `rows`, and the twin a `facet` frame adds."""
        return self.rows + (1 if self.fallback == "facet" else 0)

    def stat_vars(self) -> list[tuple[int, int]]:
        """The (purpose, flow) of each StatVar the frame holds."""
        held = {
            (purpose, flow)
            for purpose in range(min(self.purposes, self.full_groups))
            for flow in range(self.flows)
        }
        held.update((self.purposes, flow) for flow in range(self.remainder))
        return sorted(held)


def frame_shape(rows: int, *, groups: int | None, fallback: str | None = None) -> FrameShape:
    """The shape of a frame of `rows` rows folded to `groups` groups, or to one group a row
    over 200 one-code StatVars when `groups` is `None`, whose first fold takes the row fold by
    `fallback` when it is set."""
    flows = 1 if groups is None else rows // groups
    full_groups = rows // flows
    shape = FrameShape(
        rows=rows,
        asked=groups,
        flows=flows,
        purposes=max(1, min(full_groups, _STAT_VARS, _MAX_STAT_VARS // flows)),
        full_groups=full_groups,
        remainder=rows - full_groups * flows,
        flow_axis=groups is not None,
        fallback=fallback,
    )
    if math.ceil(full_groups / shape.purposes) > _CELLS:
        raise SystemExit(f"{rows} rows in {groups} groups need more than {_CELLS} cells")
    return shape


def _stat_var(purpose: int, flow: int, *, flow_axis: bool) -> str:
    if not flow_axis:
        return f"CRSSyntheticFlow{purpose:03d}"
    return f"CRSSyntheticFlow{purpose:03d}x{flow:05d}"


def _purpose_dcid(index: int) -> str:
    return f"dcid:CRSPurposeCode{10_000 + index}"


def _flow_dcid(index: int) -> str:
    return f"dcid:CRSFlowCode{index}"


def _stat_var_refs(shape: FrameShape) -> list[str]:
    refs = [
        f"dcid:{_stat_var(purpose, flow, flow_axis=shape.flow_axis)}"
        for purpose, flow in shape.stat_vars()
    ]
    if shape.fallback == "absent":
        refs.append(f"dcid:{_ABSENT_STAT_VAR}")
    return refs


def build_frame_bytes(shape: FrameShape) -> bytes:
    """The canonical frame of `shape` as a mint stores it (`write_canonical_frame`). Row `i` of
    the full groups is flow `i % flows` of group `i // flows`, which is purpose `group %
    purposes` in cell `group // purposes`, a (provider, recipient, year) triple; the remainder's
    rows sit in cell 0. Without a flow axis, every cell but the last holds every StatVar.

    A `facet` frame adds a twin of the first row whose `measurementMethod` is `Estimated`, and
    an `order` frame's stored rows swap their last two (`FrameShape.fallback`)."""
    index = np.arange(shape.rows, dtype=np.int64)
    full_rows = shape.full_groups * shape.flows
    in_full = index < full_rows
    group = index // shape.flows
    flow = np.where(in_full, index % shape.flows, index - full_rows)
    purpose = np.where(in_full, group % shape.purposes, shape.purposes)
    cell = np.where(in_full, group // shape.purposes, 0)
    by_recipient = cell // len(_YEARS)
    names = pa.array(
        [
            f"dcid:{_stat_var(p, f, flow_axis=shape.flow_axis)}"
            for p in range(shape.purposes + 1)
            for f in range(shape.flows)
        ]
    )
    table = pa.table(
        {
            "stat_var": names.take(purpose * shape.flows + flow),
            "provider": pa.array([f"country/D{i:04d}" for i in range(_PROVIDERS)]).take(
                by_recipient // _RECIPIENTS
            ),
            "recipient": pa.array([f"country/R{i:04d}" for i in range(_RECIPIENTS)]).take(
                by_recipient % _RECIPIENTS
            ),
            "time_period": pa.array(_YEARS).take(cell % len(_YEARS)),
            "value": index + 0.25,
            "unit": pa.array(["unit/USD"] * shape.rows),
            "provenance": pa.array([_PROVENANCE] * shape.rows),
        }
    )
    if shape.fallback == "facet":
        methods = pa.nulls(shape.rows, pa.string())
        table = table.append_column(_METHOD_COLUMN, methods)
        twin = table.slice(0, 1).set_column(
            table.column_names.index(_METHOD_COLUMN),
            _METHOD_COLUMN,
            pa.array([_ESTIMATED_METHOD], pa.string()),
        )
        table = pa.concat_tables([table, twin])
    frame = build_frame_from_arrow(table, role_keys=("provider", "recipient"))
    sink = io.BytesIO()
    write_canonical_frame((frame,), sink=sink)
    if shape.fallback != "order":
        return sink.getvalue()
    # The writer orders the rows, so the swap is made on the bytes it wrote.
    stored = pq.read_table(io.BytesIO(sink.getvalue()))
    last = stored.num_rows - 1
    swapped = io.BytesIO()
    pq.write_table(stored.take([*range(last - 1), last, last - 1]), swapped)
    return swapped.getvalue()


def _code_index(shapes: Iterable[FrameShape]) -> CodeIndex:
    """The `crsPurpose` code of each StatVar of `shapes`, and its `crsFlow` code when the shape
    has a flow axis, each system summable, and for an `absent` shape one more StatVar coded as
    the first, which the frame holds no row of."""
    shapes = tuple(shapes)
    flow_axis = shapes[0].flow_axis
    held = sorted({stat_var for shape in shapes for stat_var in shape.stat_vars()})
    purposes = max(purpose for purpose, _flow in held) + 1
    flows = max(flow for _purpose, flow in held) + 1
    systems = ("crsPurpose", _FLOW_SYSTEM) if flow_axis else ("crsPurpose",)
    statvars = [
        StatVarRow(
            dcid=_stat_var(purpose, flow, flow_axis=flow_axis),
            population_type="Amount",
            measured_property="amount",
            stat_type=None,
            measurement_qualifier=None,
            measurement_denominator=None,
            observation_properties=("provider", "recipient"),
            constraint_properties=(
                {"crsPurpose": _purpose_dcid(purpose), _FLOW_SYSTEM: _flow_dcid(flow)}
                if flow_axis
                else {"crsPurpose": _purpose_dcid(purpose)}
            ),
        )
        for purpose, flow in held
    ]
    if any(shape.fallback == "absent" for shape in shapes):
        statvars.append(replace(statvars[0], dcid=_ABSENT_STAT_VAR))
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://example.test/core/api",
            exported_at="2026-12-01T00:00:00Z",
            code_counts={},
            statvar_shape_counts={},
            content_hash="0" * 8,
        ),
        declarations=tuple(
            CodeSystemDeclaration(
                code_system=system,
                hierarchical=system == "crsPurpose",
                disjoint_from_children=True,
                summable=True,
                absent_reading="not_declared",
                plain_name="sector" if system == "crsPurpose" else "flow",
            )
            for system in systems
        ),
        codes=(
            *(
                CodeRow(
                    dcid=_purpose_dcid(i),
                    code_system="crsPurpose",
                    code=str(10_000 + i),
                    label=f"Purpose {i}",
                    synonyms=(),
                    parent=None,
                )
                for i in range(purposes)
            ),
            *(
                CodeRow(
                    dcid=_flow_dcid(i),
                    code_system=_FLOW_SYSTEM,
                    code=str(i),
                    label=f"Flow {i}",
                    synonyms=(),
                    parent=None,
                )
                for i in range(flows if flow_axis else 0)
            ),
        ),
        statvars=tuple(statvars),
    )


class _DroppedSink:
    """Hashes and counts the bytes and lines written to it, and keeps none of them."""

    def __init__(self) -> None:
        self.hash = hashlib.sha256()
        self.size = 0
        self.lines = 0
        self.stored: StoredArtifact | None = None

    def write(self, data: bytes, /) -> int:
        self.hash.update(data)
        self.size += len(data)
        self.lines += data.count(b"\n")
        return len(data)

    def flush(self) -> None:
        return None

    def tell(self) -> int:
        return self.size

    @property
    def closed(self) -> bool:
        return False

    def result(self) -> StoredArtifact:
        assert self.stored is not None
        return self.stored


class _DroppingStore:
    """The one store call a render without a bundle makes, `open_put`, into a `_DroppedSink`."""

    def __init__(self) -> None:
        self.sinks: list[_DroppedSink] = []

    @contextmanager
    def open_put(self, *, tier: Tier) -> Iterator[_DroppedSink]:
        sink = _DroppedSink()
        yield sink
        digest = "sha256:" + sink.hash.hexdigest()
        sink.stored = StoredArtifact(
            digest=digest,
            tier=tier,
            bucket="dropped",
            object_name=digest,
            size_bytes=sink.size,
            deduplicated=False,
        )
        self.sinks.append(sink)


class _NamingGraph:
    """Names every node after its dcid, for the names a render reads (`EnrichmentLookup`)."""

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        return {dcid: {"name": (dcid,)} for dcid in dcids}


@contextmanager
def _counting_row_folds() -> Iterator[list[int]]:
    """A one-item list counting the row folds the folds in the block run
    (`reshape.fold_groupby_sum_chunks`, which `groupby_columnar` calls by that name when the
    Arrow fold cannot sum), so a measurement checks its frame took the path it measures."""
    counted = [0]
    row_fold = groupby_columnar.fold_groupby_sum_chunks

    def counting(*args: Any, **kwargs: Any) -> Any:
        counted[0] += 1
        return row_fold(*args, **kwargs)

    groupby_columnar.fold_groupby_sum_chunks = counting
    try:
        yield counted
    finally:
        groupby_columnar.fold_groupby_sum_chunks = row_fold


def _fold(path: Path, *, shape: FrameShape, code_index: CodeIndex, row_folds: list[int]) -> None:
    """Reads the stored frame of `shape` at `path` and renders its `crsPurpose` groupby to CSV,
    as a head hit renders it (`current._rendered_from_frame`), checking its first fold took the
    path `shape.fallback` names and that it wrote one line a group, or raised what its fallback
    ends in (`FALLBACKS`), counting its row folds in `row_folds` (`_counting_row_folds`)."""
    data = path.read_bytes()
    frame = read_stored_frame(data, media_type=CANONICAL_FRAME_MEDIA_TYPE, digest=path.name)
    del data
    if shape.fallback == "nulls":
        values = frame.table.column("value").to_pylist()
        values[-1] = None
        position = frame.table.column_names.index("value")
        table = frame.table.set_column(position, "value", pa.array(values, pa.float64()))
        frame = replace(frame, table=table)
    store = _DroppingStore()
    expected = None if shape.fallback is None else FALLBACKS[shape.fallback]
    before = row_folds[0]
    try:
        _render(frame, shape=shape, code_index=code_index, store=store)
    except BaseException as error:
        if expected is None or not isinstance(error, expected):
            raise
    else:
        if expected is not None:
            raise RuntimeError(f"the {shape.fallback} fold did not raise {expected.__name__}")
        written = store.sinks[-1].lines - 1
        if written != shape.groups:
            raise RuntimeError(
                f"the fold of {shape.rows} rows wrote {written} groups, not {shape.groups}"
            )
    took_row_fold = row_folds[0] > before
    if took_row_fold != (shape.fallback is not None):
        raise RuntimeError(
            f"the {shape.fallback or 'arrow'} fold {'took' if took_row_fold else 'missed'} "
            "the row fold"
        )


def _render(
    frame: Frame, *, shape: FrameShape, code_index: CodeIndex, store: _DroppingStore
) -> None:
    render.render_and_store(
        frame_chunks=lambda: iter((frame,)),
        frame_rows=frame.table.num_rows,
        options=MintOptions(
            format="csv", bundle=False, groupby=GroupbyOptions(by=["crsPurpose"], op="sum")
        ),
        spec={"spec_id": "measure-fold-rss"},
        provenance_refs=[_PROVENANCE],
        citations={},
        reproducing_call=None,
        content_version="sha256:" + "0" * 64,
        prepared_at=datetime(2026, 12, 1, tzinfo=UTC),
        site=PublicSiteSettings(public_site_url="https://site.example"),
        artifact_store=cast(ArtifactStore, store),
        entity_columns=("provider", "recipient"),
        enrichment=EnrichmentLookup(cast(GraphReader, _NamingGraph())),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=shape.frame_rows,
        code_index=code_index,
        resolved_stat_var_refs=_stat_var_refs(shape),
    )


def _grant(shape: FrameShape, path: Path) -> int:
    """`pricing.stored_render_charge` for a fold of the frame of `shape` at `path`, priced at the
    groups its render writes."""
    now = datetime.now(UTC)
    location = StoredArtifactLocation(
        artifact_digest=path.name,
        rendering_key="canonical_frame",
        rendering={},
        media_type=CANONICAL_FRAME_MEDIA_TYPE,
        size_bytes=path.stat().st_size,
        created_at=now,
        stored_at=now,
        tier="working",
        bucket="local",
        object_name=path.name,
    )
    return pricing.stored_render_charge(
        location,
        rows=shape.frame_rows,
        folds=True,
        fold_max_rows=shape.frame_rows,
        groups=shape.groups,
    )


type _Frame = tuple[FrameShape, Path]


def _measure_child(frames: Sequence[_Frame], warm_up: _Frame) -> dict[str, object]:
    """Folds each of `frames` at once, each under its own reservation, after a warm-up fold of
    `warm_up`, and returns the grants and the peak above idle, checking each fold took the path
    its frame names (`_counting_row_folds`)."""
    with _counting_row_folds() as row_folds:
        return _measured(frames, warm_up, row_folds=row_folds)


def _measured(
    frames: Sequence[_Frame], warm_up: _Frame, *, row_folds: list[int]
) -> dict[str, object]:
    # A render's names are cached per release, and only the release's id is read.
    bind_release(cast(Release, SimpleNamespace(release_id="measure-fold-rss")))
    code_index = _code_index([warm_up[0], *(shape for shape, _path in frames)])
    _fold(warm_up[1], shape=warm_up[0], code_index=code_index, row_folds=row_folds)
    gc.collect()
    grants = [_grant(shape, path) for shape, path in frames]
    ledger = ByteLedger(
        # Wide enough for the pair's grants, which pass the default budget past about 600,000
        # rows a fold.
        budget_bytes=max(DEFAULT_BUDGET_BYTES, sum(grants) + DEFAULT_STUDIO_RESERVE_BYTES),
        studio_reserve_bytes=DEFAULT_STUDIO_RESERVE_BYTES,
        background_cap_bytes=DEFAULT_FLAT_CHARGE_BYTES,
        build_charge=DEFAULT_FLAT_CHARGE_BYTES,
        flat_charge=DEFAULT_FLAT_CHARGE_BYTES,
    )
    callers = (CallerClass.studio, CallerClass.outside)
    reservations = [
        ledger.try_reserve(grant, caller=caller)
        for grant, caller in zip(grants, callers[: len(frames)], strict=True)
    ]
    idle = rss_bytes()
    peak = idle
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, rss_bytes())
            time.sleep(_SAMPLE_SECONDS)

    start = threading.Barrier(len(frames))
    errors: list[BaseException] = []

    def fold(shape: FrameShape, path: Path) -> None:
        try:
            start.wait()
            _fold(path, shape=shape, code_index=code_index, row_folds=row_folds)
        except BaseException as error:
            errors.append(error)

    if None in reservations:
        raise SystemExit(f"the ledger does not admit grants of {grants} bytes together")
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    folds = [
        threading.Thread(target=contextvars.copy_context().run, args=(fold, shape, path))
        for shape, path in frames
    ]
    started = time.monotonic()
    try:
        for thread in folds:
            thread.start()
        for thread in folds:
            thread.join()
    finally:
        stop.set()
        sampler.join()
    if errors:
        raise errors[0]
    return {
        "grants": grants,
        "idle_bytes": idle,
        "peak_above_idle_bytes": peak - idle,
        # The most bytes Arrow's pool held at once in the process, which its allocator's
        # retention leaves out, so a resident peak far above it is the allocator's.
        "arrow_max_bytes": pa.default_memory_pool().max_memory(),
        "seconds": round(time.monotonic() - started, 2),
    }


def _frame_argument(frame: _Frame) -> str:
    shape, path = frame
    return f"{shape.rows}:{shape.asked or 0}:{shape.fallback or ''}:{path}"


def _parse_frame(argument: str) -> _Frame:
    rows, groups, fallback, path = argument.split(":", 3)
    shape = frame_shape(int(rows), groups=int(groups) or None, fallback=fallback or None)
    return shape, Path(path)


def _run_child(frames: Sequence[_Frame], warm_up: _Frame) -> dict[str, object]:
    """`_measure_child` of `frames` in a fresh interpreter."""
    command = [sys.executable, __file__, "--child", _frame_argument(warm_up)]
    for frame in frames:
        command += ["--frame", _frame_argument(frame)]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=_CHILD_TIMEOUT_SECONDS, check=False
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stdout[-4000:] + completed.stderr[-4000:])
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _implied_per_row(peak: int, rows: int, *, groups: int, renders: int, row_fold: bool) -> int:
    """The fold's share a row at which `renders` renders of `rows` rows in all, folded to
    `groups` groups in all, would be charged `peak` bytes: `ARROW_FOLD_BYTES_PER_ROW` beside
    `ARROW_FOLD_BYTES_PER_GROUP` a group, or with `row_fold` `ROW_FOLD_BYTES_PER_ROW`, which
    holds the groups in its share a row."""
    rest = (
        peak
        - renders * STORED_RENDER_BASE_BYTES
        - rows * STORED_RENDER_BYTES_PER_ROW
        - (0 if row_fold else groups * ARROW_FOLD_BYTES_PER_GROUP)
    )
    return math.ceil(rest / rows)


def _summary(
    shapes: Sequence[FrameShape], *, grant: int, measured: dict[str, object], renders: int
) -> dict:
    peak = cast(int, measured["peak_above_idle_bytes"])
    rows = sum(shape.frame_rows for shape in shapes)
    groups = sum(shape.groups for shape in shapes)
    row_fold = shapes[0].fallback is not None
    return {
        "rows": rows,
        "groups": groups,
        "stat_vars": sum(len(shape.stat_vars()) for shape in shapes),
        "grant_bytes": grant,
        "peak_above_idle_bytes": peak,
        "headroom_bytes": grant - peak,
        "implied_fold_bytes_per_row": _implied_per_row(
            peak, rows, groups=groups, renders=renders, row_fold=row_fold
        ),
        "arrow_max_bytes": measured["arrow_max_bytes"],
        "seconds": measured["seconds"],
    }


def measure(
    row_counts: Sequence[int],
    *,
    groups: int | None = None,
    pair: bool = True,
    fallback: str | None = None,
) -> dict[str, object]:
    """Each fold of `row_counts` alone, folded to `groups` groups or to one a row, then the two
    together unless `pair` is false, a second fold of the first count when one count is given,
    each measurement in a fresh interpreter. With `fallback` each frame sends its first fold to
    the row fold by that cause (`FALLBACKS`)."""
    counts = (row_counts[0], row_counts[-1]) if pair else tuple(dict.fromkeys(row_counts))
    with tempfile.TemporaryDirectory(prefix="fold-rss-") as directory:
        frames: list[_Frame] = []
        for position, rows in enumerate(counts):
            shape = frame_shape(rows, groups=groups, fallback=fallback)
            path = Path(directory) / f"frame-{position}.parquet"
            path.write_bytes(build_frame_bytes(shape))
            frames.append((shape, path))
        warm_up_shape = frame_shape(
            _WARM_UP_ROWS, groups=None if groups is None else min(groups, _WARM_UP_ROWS)
        )
        warm_up = (warm_up_shape, Path(directory) / "warm-up.parquet")
        warm_up[1].write_bytes(build_frame_bytes(warm_up_shape))
        alone = [_run_child([frame], warm_up) for frame in frames]
        together = _run_child(frames, warm_up) if pair else None
    shapes = [shape for shape, _path in frames]
    grants = [cast("list[int]", measured["grants"])[0] for measured in alone]
    return {
        "path": "arrow" if fallback is None else "python",
        "fallback": fallback,
        "arrow_fold_bytes_per_row": ARROW_FOLD_BYTES_PER_ROW,
        "arrow_fold_bytes_per_group": ARROW_FOLD_BYTES_PER_GROUP,
        "row_fold_bytes_per_row": ROW_FOLD_BYTES_PER_ROW,
        "platform": sys.platform,
        "cpus": os.cpu_count(),
        "arrow_pool": pa.default_memory_pool().backend_name,
        "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
        "malloc_trim_threshold": os.environ.get("MALLOC_TRIM_THRESHOLD_"),
        "folds": [
            _summary([shape], grant=grant, measured=measured, renders=1)
            for shape, grant, measured in zip(shapes, grants, alone, strict=True)
        ],
        "pair": (
            None
            if together is None
            else _summary(shapes, grant=sum(grants), measured=together, renders=2)
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--rows",
        type=int,
        action="append",
        help="frame rows of a fold; give it twice for a pair of two sizes",
    )
    parser.add_argument(
        "--groups",
        type=int,
        help="groups each fold's render writes, summing a crsFlow axis; one a row when unset",
    )
    parser.add_argument(
        "--alone", action="store_true", help="measure each fold alone and skip the pair"
    )
    parser.add_argument(
        "--path",
        choices=("arrow", "python"),
        default="arrow",
        help="the fold the frames take: the Arrow fold, or the row fold it falls back to",
    )
    parser.add_argument(
        "--fallback",
        choices=tuple(FALLBACKS),
        help="with --path python, the cause that sends the fold to the row fold; facet by default",
    )
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--frame", action="append", default=[], help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.child is not None:
        frames = [_parse_frame(frame) for frame in arguments.frame]
        print(json.dumps(_measure_child(frames, _parse_frame(arguments.child))))
        return
    if not arguments.rows or len(arguments.rows) > 2 or min(arguments.rows) < 1:
        parser.error("give --rows once or twice, each at least 1")
    if arguments.groups is not None and not 1 <= arguments.groups <= min(arguments.rows):
        parser.error("give --groups between 1 and the fewest --rows")
    if arguments.path == "arrow" and arguments.fallback is not None:
        parser.error("give --fallback with --path python only")
    fallback = None if arguments.path == "arrow" else arguments.fallback or "facet"
    measured = measure(
        arguments.rows, groups=arguments.groups, pair=not arguments.alone, fallback=fallback
    )
    print(json.dumps(measured))


if __name__ == "__main__":
    main()
