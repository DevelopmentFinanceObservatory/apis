"""Read the latest period over the roots named by the v1 analysis anchor route."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Discriminator, Field, JsonValue, Tag, ValidationError

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.run.anchor import ResolvedPeriods, latest_period
from dfo_analysis_engine.run.calls import admit
from dfo_analysis_engine.spec.op_spec import Populations
from dfo_analysis_engine.spec.rolling import canonical_populations
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Permit,
    locate_roots,
    read_roots,
    resolve_roots,
    run_price,
)
from dfo_apis.datasets.analysis.runner.planning import (
    POPULATIONS,
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    DEFAULT_MAX_NODES,
    AnalysisBounds,
    Latest,
    LocatedRoot,
    ResolvedRoot,
    RootSource,
    SpecRoot,
    node_kind,
)


class AnchorRequest(BaseModel):
    """`POST /api/datasets/analysis/anchor`: the roots and populations a latest period is
    taken over."""

    model_config = ConfigDict(extra="forbid")

    roots: list[
        Annotated[
            Annotated[SpecRoot, Tag("spec")] | Annotated[DatasetRoot, Tag("dataset")],
            Discriminator(node_kind),
        ]
    ] = Field(min_length=1, max_length=DEFAULT_MAX_NODES)
    populations: list[dict[str, JsonValue]] = Field(min_length=1)
    latest: Latest = Field(
        default=False,
        description='as the analysis request\'s: false, true or "stored"',
    )


def parsed_populations(request: AnchorRequest) -> Populations:
    """The populations `request`'s rolling step counts over, parsed. A door parses them before
    it resolves any root (`run_anchor` parses them again), so a request they refuse reads no
    head and settles none.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for populations that do not parse.
    """
    try:
        return POPULATIONS.validate_python(canonical_populations(request.populations))
    except (ValidationError, ValueError, KeyError, TypeError) as exc:
        raise AnalysisRefused(EngineRefusal.op_spec_invalid(detail=f"populations: {exc}")) from exc


def run_anchor(
    request: AnchorRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    ledger: ByteLedger | None = None,
    trace_id: str | None = None,
) -> tuple[ResolvedPeriods, list[ResolvedRoot]]:
    """The latest period of `request`'s roots over its populations, storing nothing. The roots
    are read under the root-row bound a run reads its roots under (`bounds.max_root_rows`),
    and under `permit` of what their reads have (`run_price` of a tree of no verb), refused
    past the cap of the caller's class on `ledger`.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, `rolling_grain_unsupported`, or
            `op_spec_invalid` for populations that do not parse.
        AnalysisPending: A root is still building.
        AnalysisTooLarge: The roots have more than `bounds.max_root_rows` rows.
    """
    parsed = parsed_populations(request)
    resolved = resolve_roots(
        [PlannedRoot(root=root) for root in request.roots],
        source=source,
        latest=request.latest,
        trace_id=trace_id,
    )
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    with permit(run_price({}, located, bounds=bounds, ledger=ledger)):
        anchor = _anchor_over(parsed, resolved, located, source=source, cap=bounds.max_root_rows)
    return anchor, resolved


def _anchor_over(
    populations: Populations,
    resolved: Sequence[ResolvedRoot],
    located: Sequence[LocatedRoot],
    *,
    source: RootSource,
    cap: int,
) -> ResolvedPeriods:
    """The latest period of `populations` over the frames of `located`, read here under the
    caller's reservation, so they are freed when this returns, before it is given back."""
    frames = read_roots(located, source=source, cap=cap)
    return latest_period(
        populations,
        [
            (root.frame.spec_id, admit(frame, content_version=root.frame.content_version))
            for root, frame in zip(resolved, frames, strict=True)
        ],
    )
