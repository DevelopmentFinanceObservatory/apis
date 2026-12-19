"""The `/v2` reads of the JSON rows a version serves (`row_projection`): route 11's page
enrichment and a component's rows, with a failed label read a retryable `503` and projected
rows past the component bound `select_limit_exceeded`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

from dfo_apis.datasets.doors.minting.definition import sdmx_deadline
from dfo_apis.datasets.serving.builds.files import CsvEnrichment
from dfo_apis.presentation.components import row_projection
from dfo_apis.presentation.components.selection import SelectionRejected
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_data_tools.datacommons.graph.errors import GraphReadError


def _labels_unavailable() -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail="The labels of these rows could not be read.",
        retry_after=CAPACITY_RETRY_AFTER_SECONDS,
    )


def page_enrichment(runtime: DatasetsRuntime, table: pa.Table, *, deadline: float) -> CsvEnrichment:
    """The enrichment of route 11's page `table` (`row_projection.read_enrichment`), read
    through the runtime's lookup and code index until `deadline`.

    Raises:
        ProblemError: a retryable `503 service_unavailable` with `Retry-After` when the graph
            read fails.
    """
    deps = runtime.definition_deps()
    try:
        return row_projection.read_enrichment(
            deps.enrichment, deps.code_index, table, deadline=deadline
        )
    except GraphReadError:
        raise _labels_unavailable() from None


def served_rows(
    runtime: DatasetsRuntime, rows: Sequence[Mapping[str, object]]
) -> list[dict[str, Any]]:
    """A component's `payload.rows` (`row_projection.served_rows`), with the label read
    stopping at the deadline route 11's page read takes (`definition.sdmx_deadline`).

    Raises:
        ProblemError: `503 service_unavailable` as `page_enrichment`, and
            `select_limit_exceeded` for projected rows past the component bound.
    """
    if not rows:
        return []
    deps = runtime.definition_deps()
    deadline = sdmx_deadline(runtime.settings.definition_timeout_seconds)
    try:
        return row_projection.served_rows(deps.enrichment, deps.code_index, rows, deadline=deadline)
    except GraphReadError:
        raise _labels_unavailable() from None
    except SelectionRejected as exc:
        raise ProblemError("select_limit_exceeded", detail=exc.detail, pointer="/select") from None


__all__ = ["page_enrichment", "served_rows"]
