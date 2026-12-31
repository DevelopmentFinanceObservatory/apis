"""The recorded engine answers the tests read, in the form `/api/search/resolve` answered them.

`tests/fixtures/recorded_answers` holds the answers, re-asks and definitions of 121 recorded
client exchanges, one file for each recording and each request or response at its place in it. Its `v2` folder holds the answer `/v2` gives each of them
(`test_recorded_answers.py`).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from dfo_apis.search.models.request import ResubmitIdentityEntry
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
    ResolveResponse,
)
from dfo_data_tools.indexes.series_coverage.schema import CoverageManifest
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.publication.jobs import Ingestion
from dfo_data_tools.release.serving.views import coverage_index

FIXTURES = Path(__file__).parents[3] / "fixtures"
RECORDED_DIR = FIXTURES / "recorded_answers"


def exchange_answers(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Each answer the recording at `path` holds, with the number of its exchange."""
    exchanges = json.loads(path.read_text(encoding="utf-8")).get("exchanges", [])
    bodies = ((exchange.get("response") or {}).get("json") for exchange in exchanges)
    return [(number, body) for number, body in enumerate(bodies) if is_envelope(body)]


def is_envelope(value: Any) -> bool:
    """Whether `value` is the body of an answer."""
    kinds = ("resolution", "declined", "catalogue")
    return isinstance(value, dict) and value.get("kind") in kinds and "query_echo" in value


def restore_base_years(response: ResolveResponse) -> None:
    """Restore the engine's list of base years in each currency of a recorded answer: every
    year from `base_year_min` to `base_year_max`, a run without gaps
    (`ConversionCurrency.base_years`)."""
    if not isinstance(response, Resolution):
        return
    for part in response.parts:
        conversion = part.spec.resolved.unit_conversion if isinstance(part, DefinitePart) else None
        for currency in conversion.currencies if conversion is not None else ():
            low, high = currency.base_year_min, currency.base_year_max
            if low is not None and high is not None and not currency.base_years:
                currency.base_years = list(range(low, high + 1))


def restore_source_identities(response: ResolveResponse) -> None:
    """Restore the engine's source identities from the requests the recorded rows post."""
    if not isinstance(response, Resolution):
        return
    for index, part in enumerate(response.parts):
        for source in part.sources if isinstance(part, DefinitePart | NoDataPart) else ():
            entries = source.request.entries if source.request is not None else ()
            entry = entries[index] if index < len(entries) else None
            if source.identity is None and isinstance(entry, ResubmitIdentityEntry):
                source.identity = entry.identity


def projection_coverage() -> CoverageSnapshot:
    """The coverage in `tests/fixtures/projection_coverage`: the `series`, `edges` and `facets`
    rows of one published release for the variables the recordings read, indexed as that
    release's coverage view indexes them and stamped with its id, the `coverage_stamp` a part
    recorded on it carries."""
    folder = FIXTURES / "projection_coverage"
    meta = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    index = coverage_index(
        series=pq.read_table(folder / "series.parquet"),
        edges=pq.read_table(folder / "edges.parquet"),
        facets=pq.read_table(folder / "facets.parquet"),
        role_axes=meta["role_axes"],
        build_year=datetime.fromisoformat(meta["read_timestamp"]).astimezone(UTC).year,
        exclusions=meta["exclusions"],
    )
    manifest = CoverageManifest(
        stamp=meta["release_id"],
        build_id=meta["release_id"],
        built_at=meta["read_timestamp"],
        horizon=index.horizon,
        ingestion=Ingestion(
            workflow_execution_id=meta["import_execution_id"],
            creation_timestamp=meta["import_completed_at"],
        ),
    )
    return CoverageSnapshot(index=index, manifest=manifest, stamp=meta["release_id"])
