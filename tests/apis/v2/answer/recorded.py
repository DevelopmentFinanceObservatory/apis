"""The recorded engine answers the tests read, in the form `/api/search/resolve` answered them.

`tests/fixtures/recorded_answers` holds the answers, re-asks and definitions of 121 recorded
client exchanges, one file for each recording and each request or response at its place in it. Its `v2` folder holds the answer `/v2` gives each of them
(`test_recorded_answers.py`).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from dfo_apis.search.models.parts.asked import PartAsked
from dfo_apis.search.models.response import (
    DefinitePart,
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


_RESUBMIT_MEMBERS = ("entry", "origin", "reading_entries")
"""The members of a recorded v1 part that only a client posted back, which the engine's parts
lack."""


def engine_answer(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded answer `envelope` as the engine answers it. A part's `entry`, `origin`
    and `reading_entries` go, a refused part's form moves off its entry to `form`, what its
    question asked keeps the members the engine records (`PartAsked`), and each source row
    states the identity its recorded request posts for the part."""
    answer = copy.deepcopy(dict(envelope))
    for index, part in enumerate(answer.get("parts") or []):
        if part.get("status") == "no_data" and (form := (part.get("entry") or {}).get("form")):
            part["form"] = form
        for member in _RESUBMIT_MEMBERS:
            part.pop(member, None)
        if asked := part.get("asked"):
            sides = (asked.get("question") or {}).get("whole_sides") or []
            part["asked"] = {k: v for k, v in asked.items() if k in PartAsked.model_fields}
            part["asked"].setdefault("whole_sides", sides)
        for source in part.get("sources") or []:
            entries = (source.pop("request", None) or {}).get("entries") or []
            if index < len(entries) and (identity := entries[index].get("identity")):
                source.setdefault("identity", identity)
    return answer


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
