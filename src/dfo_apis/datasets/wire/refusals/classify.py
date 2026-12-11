"""Render a Datasets refusal, `classify_datasets_refusal`.

A refusal renders from its attributes (`dfo_data_tools.platform.wire.problem.classify_refusal`), with two
materialisation exceptions apart. Conversion refusals render through `conversion_errors`, since
their `cause` is a bare code. A `MixedGrainError` is a fault on this side, which
`dfo_apis.datasets.wire.refusals.failures` maps. Every door classifies refusals through this one function, so the
answer does not depend on which door's classifier runs first.
"""

from __future__ import annotations

from dfo_apis.datasets.wire.refusals.conversion import classify_conversion_exception
from dfo_data_tools.materialise.vocabulary.errors import MixedGrainError
from dfo_data_tools.platform.wire.problem import ProblemSpec, classify_refusal


def classify_datasets_refusal(exc: BaseException) -> ProblemSpec | None:
    """Render `exc` if it is a refusal, else return `None`."""
    if isinstance(exc, MixedGrainError):
        return None
    return classify_conversion_exception(exc) or classify_refusal(exc)
