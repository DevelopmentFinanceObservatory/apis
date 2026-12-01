"""Measure the resident memory of groupby folds against the bytes the ledger grants them.

A render from a stored canonical frame that folds a groupby reserves
`pricing.stored_render_charge`: `config.STORED_RENDER_BASE_BYTES`, then
`config.STORED_RENDER_BYTES_PER_ROW` and `config.ARROW_FOLD_BYTES_PER_ROW` a row. Two such
renders that the byte ledger admits together can reach its whole budget, so the charge holds
only while each fold, and any two folds together, peak within what they were granted.

The frame has `--rows` rows of 200 StatVars, each coded with its own `crsPurpose`, over up to 30
providers, 150 recipients and 52 years, and the render groups it by `crsPurpose`. Each StatVar
is one code, so the fold of the first axis (`stat_var`) keeps one group a row, as spec_09ff's
does, and the fold's output is as large as its input. Each fold takes the head-hit path of
`current._rendered_from_frame`: under a reservation on a `ledger.ByteLedger` at the defaults,
granted at `pricing.stored_render_charge`, it reads the stored frame's bytes
(`store_errors.read_stored_frame`) and renders a CSV groupby with `render.render_and_store` into
a store that hashes and drops what it is given, as a live store's streamed upload holds none
of it.

Each measurement runs in a fresh interpreter. A warm-up fold of a small frame first loads every
import and cache, the idle figure is read after it, and a thread samples resident memory every
5 ms while the measured folds run. Each fold is measured alone, then both together: the two
reservations are taken before either fold starts, and each fold has a fold permit of its own
(`render._fold_permits`), as when the permit is gone. The first fold reserves as a Studio caller
and the second as an outside caller, so the ledger admits a pair up to its whole budget, as it
does in service. Set `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` to 131072, as the
Dockerfile does, for figures that stand for the service: glibc reads them at start, and macOS
ignores them.

One JSON line per run goes to stdout. `arrow_max_bytes` is the most Arrow's memory pool held at
once, beside the resident peak, which adds what the pool's allocator kept.
`implied_fold_bytes_per_row` is the `ARROW_FOLD_BYTES_PER_ROW` at which the charge would equal
the measured peak, with the base and the render's share a row as they are. It means little below
about 100,000 rows, where the base dominates.

Usage:
    uv run python scripts/measure_fold_rss.py --rows 50000
    uv run python scripts/measure_fold_rss.py --rows 700000 --rows 352793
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
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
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
    ARROW_FOLD_BYTES_PER_ROW,
    DEFAULT_BUDGET_BYTES,
    DEFAULT_FLAT_CHARGE_BYTES,
    DEFAULT_GROUPBY_FOLD_MAX_ROWS,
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
_PROVIDERS = 30
_RECIPIENTS = 150
_YEARS = tuple(str(year) for year in range(1973, 2025))
_PROVENANCE = "OECD_CRS"
_WARM_UP_ROWS = 2_000
_SAMPLE_SECONDS = 0.005
_CHILD_TIMEOUT_SECONDS = 1_800


def _stat_var(index: int) -> str:
    return f"CRSSyntheticFlow{index:03d}"


def _purpose_dcid(index: int) -> str:
    return f"dcid:CRSPurposeCode{10_000 + index}"


def build_frame_bytes(rows: int) -> bytes:
    """The canonical frame of `rows` rows as a mint stores it (`write_canonical_frame`). Row `i`
    is StatVar `i % 200` in cell `i // 200`, a (provider, recipient, year) triple, so every cell
    but the last holds every StatVar."""
    index = np.arange(rows, dtype=np.int64)
    cell = index // _STAT_VARS
    by_recipient = cell // len(_YEARS)
    table = pa.table(
        {
            "stat_var": pa.array([f"dcid:{_stat_var(i)}" for i in range(_STAT_VARS)]).take(
                index % _STAT_VARS
            ),
            "provider": pa.array([f"country/D{i:04d}" for i in range(_PROVIDERS)]).take(
                by_recipient // _RECIPIENTS
            ),
            "recipient": pa.array([f"country/R{i:04d}" for i in range(_RECIPIENTS)]).take(
                by_recipient % _RECIPIENTS
            ),
            "time_period": pa.array(_YEARS).take(cell % len(_YEARS)),
            "value": index + 0.25,
            "unit": pa.array(["unit/USD"] * rows),
            "provenance": pa.array([_PROVENANCE] * rows),
        }
    )
    frame = build_frame_from_arrow(table, role_keys=("provider", "recipient"))
    sink = io.BytesIO()
    write_canonical_frame((frame,), sink=sink)
    return sink.getvalue()


def _code_index() -> CodeIndex:
    """One summable `crsPurpose` code a StatVar."""
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://example.test/core/api",
            exported_at="2026-12-01T00:00:00Z",
            code_counts={},
            statvar_shape_counts={},
            content_hash="0" * 8,
        ),
        declarations=(
            CodeSystemDeclaration(
                code_system="crsPurpose",
                hierarchical=True,
                disjoint_from_children=True,
                summable=True,
                absent_reading="not_declared",
                plain_name="sector",
            ),
        ),
        codes=tuple(
            CodeRow(
                dcid=_purpose_dcid(i),
                code_system="crsPurpose",
                code=str(10_000 + i),
                label=f"Purpose {i}",
                synonyms=(),
                parent=None,
            )
            for i in range(_STAT_VARS)
        ),
        statvars=tuple(
            StatVarRow(
                dcid=_stat_var(i),
                population_type="Amount",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("provider", "recipient"),
                constraint_properties={"crsPurpose": _purpose_dcid(i)},
            )
            for i in range(_STAT_VARS)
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


def _fold(path: Path, *, rows: int, code_index: CodeIndex) -> None:
    """Reads the stored frame at `path` and renders its `crsPurpose` groupby to CSV, as a head
    hit renders it (`current._rendered_from_frame`), checking it wrote one line a row."""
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
        groupby_fold_max_rows=DEFAULT_GROUPBY_FOLD_MAX_ROWS,
        code_index=code_index,
        resolved_stat_var_refs=[f"dcid:{_stat_var(i)}" for i in range(_STAT_VARS)],
    )
    written = store.sinks[-1].lines - 1
    if written != rows:
        raise RuntimeError(f"the fold of {rows} rows wrote {written}, not one group a row")


def _grant(rows: int, path: Path) -> int:
    """`pricing.stored_render_charge` for a fold of the `rows`-row frame at `path`."""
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
        location, rows=rows, folds=True, fold_max_rows=DEFAULT_GROUPBY_FOLD_MAX_ROWS
    )


def _measure_child(frames: Sequence[tuple[int, Path]], warm_up: Path) -> dict[str, object]:
    """Folds each of `frames` at once, each under its own reservation, after a warm-up fold of
    `warm_up`, and returns the grants and the peak above idle."""
    # A render's names are cached per release, and only the release's id is read.
    bind_release(cast(Release, SimpleNamespace(release_id="measure-fold-rss")))
    permits = threading.BoundedSemaphore(len(frames))
    # `_fold_permits` is typed as its cache wrapper, which a plain function does not match.
    setattr(render, "_fold_permits", lambda: permits)  # noqa: B010
    code_index = _code_index()
    _fold(warm_up, rows=_WARM_UP_ROWS, code_index=code_index)
    gc.collect()
    ledger = ByteLedger(
        budget_bytes=DEFAULT_BUDGET_BYTES,
        studio_reserve_bytes=DEFAULT_STUDIO_RESERVE_BYTES,
        background_cap_bytes=DEFAULT_FLAT_CHARGE_BYTES,
        build_charge=DEFAULT_FLAT_CHARGE_BYTES,
        flat_charge=DEFAULT_FLAT_CHARGE_BYTES,
    )
    grants = [_grant(rows, path) for rows, path in frames]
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

    def fold(rows: int, path: Path) -> None:
        try:
            start.wait()
            _fold(path, rows=rows, code_index=code_index)
        except BaseException as error:
            errors.append(error)

    if None in reservations:
        raise SystemExit(f"the ledger does not admit grants of {grants} bytes together")
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    folds = [
        threading.Thread(target=contextvars.copy_context().run, args=(fold, rows, path))
        for rows, path in frames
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


def _run_child(frames: Sequence[tuple[int, Path]], warm_up: Path) -> dict[str, object]:
    """`_measure_child` of `frames` in a fresh interpreter."""
    command = [sys.executable, __file__, "--child", str(warm_up)]
    for rows, path in frames:
        command += ["--frame", f"{rows}:{path}"]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=_CHILD_TIMEOUT_SECONDS, check=False
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stdout[-4000:] + completed.stderr[-4000:])
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _implied_per_row(peak: int, rows: int, *, renders: int) -> int:
    """The `ARROW_FOLD_BYTES_PER_ROW` at which `renders` renders of `rows` rows in all would be
    charged `peak` bytes."""
    rest = peak - renders * STORED_RENDER_BASE_BYTES - rows * STORED_RENDER_BYTES_PER_ROW
    return math.ceil(rest / rows)


def _summary(rows: int, *, grant: int, measured: dict[str, object], renders: int) -> dict:
    peak = cast(int, measured["peak_above_idle_bytes"])
    return {
        "rows": rows,
        "grant_bytes": grant,
        "peak_above_idle_bytes": peak,
        "headroom_bytes": grant - peak,
        "implied_fold_bytes_per_row": _implied_per_row(peak, rows, renders=renders),
        "arrow_max_bytes": measured["arrow_max_bytes"],
        "seconds": measured["seconds"],
    }


def measure(row_counts: Sequence[int]) -> dict[str, object]:
    """Each fold of `row_counts` alone, then the two together, a second fold of the first count
    when one count is given, each measurement in a fresh interpreter."""
    counts = (row_counts[0], row_counts[-1])
    with tempfile.TemporaryDirectory(prefix="fold-rss-") as directory:
        frames: list[tuple[int, Path]] = []
        for position, rows in enumerate(counts):
            path = Path(directory) / f"frame-{position}.parquet"
            path.write_bytes(build_frame_bytes(rows))
            frames.append((rows, path))
        warm_up = Path(directory) / "warm-up.parquet"
        warm_up.write_bytes(build_frame_bytes(_WARM_UP_ROWS))
        alone = {rows: _run_child([(rows, path)], warm_up) for rows, path in frames}
        pair = _run_child(frames, warm_up)
    grants = cast("list[int]", pair["grants"])
    return {
        "arrow_fold_bytes_per_row": ARROW_FOLD_BYTES_PER_ROW,
        "platform": sys.platform,
        "cpus": os.cpu_count(),
        "arrow_pool": pa.default_memory_pool().backend_name,
        "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
        "malloc_trim_threshold": os.environ.get("MALLOC_TRIM_THRESHOLD_"),
        "folds": [
            _summary(rows, grant=grant, measured=alone[rows], renders=1)
            for rows, grant in zip(counts, grants, strict=True)
        ],
        "pair": _summary(sum(counts), grant=sum(grants), measured=pair, renders=2),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--rows",
        type=int,
        action="append",
        help="frame rows of a fold; give it twice for a pair of two sizes",
    )
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--frame", action="append", default=[], help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.child is not None:
        frames = [
            (int(rows), Path(path))
            for rows, path in (frame.split(":", 1) for frame in arguments.frame)
        ]
        print(json.dumps(_measure_child(frames, arguments.child)))
        return
    if not arguments.rows or len(arguments.rows) > 2 or min(arguments.rows) < 1:
        parser.error("give --rows once or twice, each at least 1")
    print(json.dumps(measure(arguments.rows)))


if __name__ == "__main__":
    main()
