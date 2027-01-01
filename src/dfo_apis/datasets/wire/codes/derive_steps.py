"""The problem code of a derive step's refusal.

A step code answers `derive_step_invalid` with itself as the `cause`, so a client reads one code for
every refused step.
"""

from __future__ import annotations

from dfo_analysis_engine.refusal import RefusalCode
from dfo_apis.datasets.shared_amounts import SharedAmountsCause

DERIVE_STEP = "derive_step_invalid"

_OUTSIDE_THE_STEP: dict[str, str] = {
    RefusalCode.OP_SPEC_INVALID.value: "request_invalid",
    RefusalCode.FRAME_TOO_LARGE.value: "too_many_rows",
}

# The engine's codes for a step, the contract's `several_members`, and the causes of a step that
# counts the same amounts twice, which `/v2` alone checks for.
DERIVE_STEP_CODES: frozenset[str] = frozenset(
    {
        *(code.value for code in RefusalCode if code.value not in _OUTSIDE_THE_STEP),
        *SharedAmountsCause,
        "several_members",
    }
)


def derive_step_problem(code: str) -> dict[str, str]:
    if code in DERIVE_STEP_CODES:
        return {"code": DERIVE_STEP, "cause": str(code)}
    return {"code": _OUTSIDE_THE_STEP[code]}


__all__ = ["DERIVE_STEP", "DERIVE_STEP_CODES", "derive_step_problem"]
