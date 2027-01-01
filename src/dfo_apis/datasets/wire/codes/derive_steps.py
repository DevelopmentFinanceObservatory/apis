"""The problem code of a derive step's refusal.

Each code of `DERIVE_STEP_CODES` answers `derive_step_invalid` with itself as the `cause`, so a
client reads one code for every step a definition or a build refuses and the cause says which. Of
the engine's other two codes, a size ceiling answers `too_many_rows` and an invalid request
`request_invalid`."""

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
    """The `code` of the problem for a refusal with `code`, one of the engine's or of
    `DERIVE_STEP_CODES`, and its `cause` where it has one."""
    if code in DERIVE_STEP_CODES:
        return {"code": DERIVE_STEP, "cause": str(code)}
    return {"code": _OUTSIDE_THE_STEP[code]}


__all__ = ["DERIVE_STEP", "DERIVE_STEP_CODES", "derive_step_problem"]
