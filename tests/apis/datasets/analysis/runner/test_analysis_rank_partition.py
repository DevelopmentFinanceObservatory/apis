"""Rank partitions contribute their axes to the root read plan."""

from __future__ import annotations

from typing import Any

from dfo_apis.datasets.analysis.runner.computing import (
    plan_roots,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    DatasetRoot,
)
from tests.apis.datasets._analysis_doubles import FakeRootSource


def _rank(data: dict, **arguments: Any) -> dict:
    return {
        "verb": "rank",
        "arguments": {"aggregation": "sum", **arguments},
        "inputs": {"data": data},
    }


def test_partition_by_words_are_path_words() -> None:
    """The planner reads a root summed by the summable axes a rank names in `partition_by`."""
    root = DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
    tree = _rank(root.model_dump(), rank_by=["origin"], partition_by=["crsPurpose"])
    source = FakeRootSource(frames={}, newest={})

    _, roots = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}), source=source, bounds=AnalysisBounds()
    )

    assert [planned.path_words for planned in roots] == [frozenset({"origin", "crsPurpose"})]


# The recipe ids and content version of a rank over an aggregate of the one-StatVar rig root,
# minted over op-specs that hold no `partition_by` or `allow_sparse_breakdowns` key.
