"""Render a Datasets refusal. Every door uses this one function, so the answer does not depend on
which door's classifier runs first.

A refusal in `_LOGGED_AS` answers with a client's status, but logs at ERROR what the data or the
registry has wrong.
"""

from __future__ import annotations

from dfo_apis.datasets.wire.refusals.conversion import classify_conversion_exception
from dfo_apis.stores.specs.errors import IdentityCollision, IdentityQuarantined
from dfo_data_tools.materialise.vocabulary.errors import MembersNotHeldError, MixedGrainError
from dfo_data_tools.platform.wire.problem import ProblemSpec, classify_refusal

_LOGGED_AS: dict[type[BaseException], str] = {
    MembersNotHeldError: "members_not_held",
    IdentityCollision: "identity_collision",
    IdentityQuarantined: "identity_quarantined",
}


def classify_datasets_refusal(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, MixedGrainError):
        return None
    spec = classify_conversion_exception(exc) or classify_refusal(exc)
    if spec is not None and (condition := _LOGGED_AS.get(type(exc))) is not None:
        return spec._replace(log=f"Refusal {condition}: {exc}", log_traceback=True)
    return spec
