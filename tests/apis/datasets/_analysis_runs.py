"""Runs an analysis request over test doubles, from preparing it to its stored answer."""

from __future__ import annotations

from contextlib import nullcontext

from dfo_apis.datasets.analysis.runner.answers import prepare_analysis, run_prepared
from dfo_apis.datasets.analysis.runner.computing import DEFAULT_BOUNDS, Permit
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    AnalysisResult,
    AnalysisStores,
    RootSource,
)


def run_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> AnalysisResult:
    """Prepare, compute and store `request`'s tree.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        AnalysisPending: A root is still building.
        SeveralMembers, FrameUnavailable, AnalysisTooLarge: As their docstrings say.
    """
    prepared = prepare_analysis(request, source=source, bounds=bounds, trace_id=trace_id)
    return run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
