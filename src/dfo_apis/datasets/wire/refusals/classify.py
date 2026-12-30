"""Render a Datasets refusal, `classify_datasets_refusal`.

A refusal renders from its attributes (`dfo_data_tools.platform.wire.problem.classify_refusal`), with two
materialisation exceptions apart. Conversion refusals render through `conversion_errors`, since
their `cause` is a bare code. A `MixedGrainError` is a fault on this side, which
`dfo_apis.datasets.wire.refusals.failures` maps. Every door classifies refusals through this one function, so the
answer does not depend on which door's classifier runs first.

A refusal of `_LOGGED_AS` answers with a client's status, and logs at ERROR what the data or the
registry has wrong.
"""

from __future__ import annotations

from dfo_apis.datasets.wire.refusals.conversion import classify_conversion_exception
from dfo_apis.stores.specs.errors import IdentityCollision, IdentityQuarantined
from dfo_data_tools.materialise.vocabulary.errors import MembersNotHeldError, MixedGrainError
from dfo_data_tools.platform.wire.problem import ProblemSpec, classify_refusal

# The refusals that log a line whatever their status, with the condition the line names.
_LOGGED_AS: dict[type[BaseException], str] = {
    MembersNotHeldError: "members_not_held",
    IdentityCollision: "identity_collision",
    IdentityQuarantined: "identity_quarantined",
}


def classify_datasets_refusal(exc: BaseException) -> ProblemSpec | None:
    """Render `exc` if it is a refusal, else return `None`."""
    if isinstance(exc, MixedGrainError):
        return None
    spec = classify_conversion_exception(exc) or classify_refusal(exc)
    if spec is not None and (condition := _LOGGED_AS.get(type(exc))) is not None:
        return spec._replace(log=f"Refusal {condition}: {exc}", log_traceback=True)
    return spec
