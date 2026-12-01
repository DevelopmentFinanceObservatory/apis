"""Measure the resident memory of groupby folds against the bytes the ledger grants them.

A render from a stored canonical frame that folds a groupby reserves
`pricing.stored_render_charge`: `config.STORED_RENDER_BASE_BYTES`, then
`config.STORED_RENDER_BYTES_PER_ROW` and `config.ARROW_FOLD_BYTES_PER_ROW` a row and
`config.ARROW_FOLD_BYTES_PER_GROUP` a group its fold keeps, here the groups the render writes. Two such
renders that the byte ledger admits together can reach its whole budget, so the charge holds
only while each fold, and any two folds together, peak within what they were granted.

The frame has `--rows` rows of 200 StatVars, each coded with its own `crsPurpose`, over up to 30
providers, 150 recipients and 52 years, and the render groups it by `crsPurpose`. Each StatVar
is one code, so the fold of the first axis (`stat_var`) keeps one group a row, as spec_09ff's
does, and the fold's output is as large as its input.

With `--groups G`, each StatVar also carries a summable `crsFlow` code, and the groupby by
`crsPurpose` sums that axis away, so the render writes about `G` groups of `rows // G` StatVars
each, one `crsPurpose` and cell per group. The first fold still keeps one group a row, since
the decoded codes tell every StatVar apart (`groupby.refuse_stat_var_collision`); the sum over
`crsFlow` reduces the rows to the groups. A frame of more rows a group holds more StatVars: at
most 4,000 when groups hold fewer than 4,000 rows, else one group's rows. Each fold takes the
head-hit path of
`current._rendered_from_frame`: under a reservation on a `ledger.ByteLedger` at the defaults,
granted at `pricing.stored_render_charge`, it reads the stored frame's bytes
(`store_errors.read_stored_frame`) and renders a CSV groupby with `render.render_and_store` into
a store that hashes and drops what it is given, as a live store's streamed upload holds none
of it.

Each measurement runs in a fresh interpreter. A warm-up fold of a small frame first loads every
import and cache, the idle figure is read after it, and a thread samples resident memory every
5 ms while the measured folds run. Each fold is measured alone, then both together: the two
reservations are taken before either fold starts, and each fold has a fold permit of its own
(`render._fold_permits`), as when the permit is gone, where the module still has one. The first
fold reserves as a Studio caller and the second as an outside caller, so the ledger admits a
pair up to its whole budget, as it does in service. A pair whose grants pass the default budget
runs on a ledger widened to hold them, and `--alone` skips the pair. The render's fold ceiling
is set to the frame's rows, so the measurement folds frames past the service's ceiling. Set `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` to 131072, as the
Dockerfile does, for figures that stand for the service: glibc reads them at start, and macOS
ignores them.

One JSON line per run goes to stdout. Each fold reports its rows, the groups its render wrote
and its StatVars. `arrow_max_bytes` is the most Arrow's memory pool held at once, beside the
resident peak, which adds what the pool's allocator kept.
`implied_fold_bytes_per_row` is the `ARROW_FOLD_BYTES_PER_ROW` at which the charge would equal
the measured peak, with the base, the render's share a row and the fold's share a group as they
are. It means little below about 100,000 rows, where the base dominates.

Usage:
    uv run python scripts/measure_fold_rss.py --rows 50000
    uv run python scripts/measure_fold_rss.py --rows 700000 --rows 352793
    uv run python scripts/measure_fold_rss.py --rows 2000000 --groups 100 --alone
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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pyarrow as pa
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
    STORED_RENDER_BASE_BYTES,
    STORED_RENDER_BYTES_PER_ROW,
)
from datasets_api.ledger import ByteLedger, CallerClass, rss_bytes
from datasets_api.mint_models import GroupbyOptions, MintOptions
from datasets_api.store_errors import read_stored_frame
from dfo_platform.config import PublicSiteSettings
from graph_release.context import bind_release
from graph_release.service import Release
from materialise.enrichment import EnrichmentLookup, GraphReader
from materialise.formats import CANONICAL_FRAME_MEDIA_TYPE, write_canonical_frame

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


@dataclass(frozen=True)
class FrameShape:
    """A frame of `rows` rows whose render writes `groups` groups. Each group is one
    `crsPurpose` in one (provider, recipient, year) cell and holds `flows` StatVars, one a
    `crsFlow` code: `full_groups` groups over `purposes` purposes, cell after cell, and, when
    `remainder` is set, one group of an extra purpose holding that many StatVars. Without
    `flow_axis` each StatVar is its purpose alone and every group one row. `asked` is the
    groups `frame_shape` was asked for."""

    rows: int
    asked: int | None
    flows: int
    purposes: int
    full_groups: int
    remainder: int
    flow_axis: bool

    @property
    def groups(self) -> int:
        return self.full_groups + (1 if self.remainder else 0)

    def stat_vars(self) -> list[tuple[int, int]]:
        """The (purpose, flow) of each StatVar the frame holds."""
        held = {
            (purpose, flow)
            for purpose in range(min(self.purposes, self.full_groups))
            for flow in range(self.flows)
        }
        held.update((self.purposes, flow) for flow in range(self.remainder))
        return sorted(held)


def frame_shape(rows: int, *, groups: int | None) -> FrameShape:
    """The shape of a frame of `rows` rows folded to `groups` groups, or to one group a row
    over 200 one-code StatVars when `groups` is `None`."""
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
    return [
        f"dcid:{_stat_var(purpose, flow, flow_axis=shape.flow_axis)}"
        for purpose, flow in shape.stat_vars()
    ]


def build_frame_bytes(shape: FrameShape) -> bytes:
    """The canonical frame of `shape` as a mint stores it (`write_canonical_frame`). Row `i` of
    the full groups is flow `i % flows` of group `i // flows`, which is purpose `group %
    purposes` in cell `group // purposes`, a (provider, recipient, year) triple; the remainder's
    rows sit in cell 0. Without a flow axis, every cell but the last holds every StatVar."""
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
    frame = build_frame_from_arrow(table, role_keys=("provider", "recipient"))
    sink = io.BytesIO()
    write_canonical_frame((frame,), sink=sink)
    return sink.getvalue()


def _code_index(shapes: Iterable[FrameShape]) -> CodeIndex:
    """The `crsPurpose` code of each StatVar of `shapes`, and its `crsFlow` code when the shape
    has a flow axis, each system summable."""
    shapes = tuple(shapes)
    flow_axis = shapes[0].flow_axis
    held = sorted({stat_var for shape in shapes for stat_var in shape.stat_vars()})
    purposes = max(purpose for purpose, _flow in held) + 1
    flows = max(flow for _purpose, flow in held) + 1
    systems = ("crsPurpose", _FLOW_SYSTEM) if flow_axis else ("crsPurpose",)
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
        statvars=tuple(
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
        ),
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


def _fold(path: Path, *, shape: FrameShape, code_index: CodeIndex) -> None:
    """Reads the stored frame of `shape` at `path` and renders its `crsPurpose` groupby to CSV,
    as a head hit renders it (`current._rendered_from_frame`), checking it wrote one line a
    group."""
    data = path.read_bytes()
    frame = read_stored_frame(data, media_type=CANONICAL_FRAME_MEDIA_TYPE, digest=path.name)
    del data
    store = _DroppingStore()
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
        groupby_fold_max_rows=shape.rows,
        code_index=code_index,
        resolved_stat_var_refs=_stat_var_refs(shape),
    )
    written = store.sinks[-1].lines - 1
    if written != shape.groups:
        raise RuntimeError(
            f"the fold of {shape.rows} rows wrote {written} groups, not {shape.groups}"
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
        location, rows=shape.rows, folds=True, fold_max_rows=shape.rows, groups=shape.groups
    )


type _Frame = tuple[FrameShape, Path]


def _measure_child(frames: Sequence[_Frame], warm_up: _Frame) -> dict[str, object]:
    """Folds each of `frames` at once, each under its own reservation, after a warm-up fold of
    `warm_up`, and returns the grants and the peak above idle."""
    # A render's names are cached per release, and only the release's id is read.
    bind_release(cast(Release, SimpleNamespace(release_id="measure-fold-rss")))
    permits = threading.BoundedSemaphore(len(frames))
    # Each fold takes a permit of its own where the module still limits folds with one.
    if hasattr(render, "_fold_permits"):
        # `_fold_permits` is typed as its cache wrapper, which a plain function does not match.
        setattr(render, "_fold_permits", lambda: permits)  # noqa: B010
    code_index = _code_index([warm_up[0], *(shape for shape, _path in frames)])
    _fold(warm_up[1], shape=warm_up[0], code_index=code_index)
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
            _fold(path, shape=shape, code_index=code_index)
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
    return f"{shape.rows}:{shape.asked or 0}:{path}"


def _parse_frame(argument: str) -> _Frame:
    rows, groups, path = argument.split(":", 2)
    return frame_shape(int(rows), groups=int(groups) or None), Path(path)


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


def _implied_per_row(peak: int, rows: int, *, groups: int, renders: int) -> int:
    """The `ARROW_FOLD_BYTES_PER_ROW` at which `renders` renders of `rows` rows in all, folded
    to `groups` groups in all, would be charged `peak` bytes."""
    rest = (
        peak
        - renders * STORED_RENDER_BASE_BYTES
        - rows * STORED_RENDER_BYTES_PER_ROW
        - groups * ARROW_FOLD_BYTES_PER_GROUP
    )
    return math.ceil(rest / rows)


def _summary(
    shapes: Sequence[FrameShape], *, grant: int, measured: dict[str, object], renders: int
) -> dict:
    peak = cast(int, measured["peak_above_idle_bytes"])
    rows = sum(shape.rows for shape in shapes)
    groups = sum(shape.groups for shape in shapes)
    return {
        "rows": rows,
        "groups": groups,
        "stat_vars": sum(len(shape.stat_vars()) for shape in shapes),
        "grant_bytes": grant,
        "peak_above_idle_bytes": peak,
        "headroom_bytes": grant - peak,
        "implied_fold_bytes_per_row": _implied_per_row(peak, rows, groups=groups, renders=renders),
        "arrow_max_bytes": measured["arrow_max_bytes"],
        "seconds": measured["seconds"],
    }


def measure(
    row_counts: Sequence[int], *, groups: int | None = None, pair: bool = True
) -> dict[str, object]:
    """Each fold of `row_counts` alone, folded to `groups` groups or to one a row, then the two
    together unless `pair` is false, a second fold of the first count when one count is given,
    each measurement in a fresh interpreter."""
    counts = (row_counts[0], row_counts[-1]) if pair else tuple(dict.fromkeys(row_counts))
    with tempfile.TemporaryDirectory(prefix="fold-rss-") as directory:
        frames: list[_Frame] = []
        for position, rows in enumerate(counts):
            shape = frame_shape(rows, groups=groups)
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
        "arrow_fold_bytes_per_row": ARROW_FOLD_BYTES_PER_ROW,
        "arrow_fold_bytes_per_group": ARROW_FOLD_BYTES_PER_GROUP,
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
    print(json.dumps(measure(arguments.rows, groups=arguments.groups, pair=not arguments.alone)))


if __name__ == "__main__":
    main()
