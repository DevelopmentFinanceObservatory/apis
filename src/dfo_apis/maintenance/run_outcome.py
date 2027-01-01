"""What a one-shot maintenance command found, completed and left, and its exit status.

A run exits 0 only when each reason it left items under is out of scope or accepted by name and no
refusal stands. A reason meaning lost or unverifiable data is not acceptable. A refusal is a
baseline the run could not establish, such as an empty inventory, since a run over it passes
everything it reads. A run that passes only by accepting what it left refuses as `nothing_proven`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import JobRefusal

ACCEPTABLE_SHORTFALLS = frozenset({"dataset_unmapped", "derived_frame", "derived_rendering"})
"""Each leaves an item with no v2 home whose data is intact. Never add a reason that means lost or
unverifiable data.
"""

NOTHING_PROVEN = "nothing_proven"


def shortfall_codes(codes: Iterable[str]) -> frozenset[str]:
    """Raises:
    ValueError: A code is not in `ACCEPTABLE_SHORTFALLS`.
    """
    accepted = frozenset(codes)
    if unknown := accepted - ACCEPTABLE_SHORTFALLS:
        raise JobRefusal(f"--accept-shortfall cannot accept {', '.join(sorted(unknown))}")
    return accepted


@dataclass(frozen=True)
class RunOutcome:
    """Raises:
    ValueError: The counts do not add up to `found`, or `accepted` names an unacceptable code.
    """

    task: str
    found: int
    completed: int
    left: Mapping[str, int] = field(default_factory=dict)
    out_of_scope: frozenset[str] = frozenset()
    refusals: tuple[str, ...] = ()
    accepted: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.completed + sum(self.left.values()) != self.found:
            raise ValueError(
                f"{self.task} found {self.found} items, completed {self.completed} and left "
                f"{sum(self.left.values())}"
            )
        shortfall_codes(self.accepted)

    @property
    def blocking(self) -> dict[str, int]:
        return {
            reason: count
            for reason, count in self.left.items()
            if count and reason not in self.out_of_scope and reason not in self.accepted
        }

    @property
    def refused(self) -> tuple[str, ...]:
        unproven = (NOTHING_PROVEN,) if self.covered and not self.completed else ()
        return (*self.refusals, *unproven)

    @property
    def exit_code(self) -> int:
        return 1 if self.blocking or self.refused else 0

    def summary_fields(self) -> dict[str, object]:
        return {
            "found": self.found,
            "completed": self.completed,
            "left": sum(self.left.values()),
            "left_out_of_scope": {
                reason: count
                for reason, count in self.left.items()
                if count and reason in self.out_of_scope
            },
            "shortfall_accepted": self._accepted_coverage(),
            "refused": list(self.refused),
            "exit_code": self.exit_code,
        }

    def emit_shortfalls(self) -> None:
        for code, covered in self._accepted_coverage().items():
            emit(
                "datasets_maintenance_shortfall_accepted",
                severity="WARNING",
                task=self.task,
                code=code,
                covered=covered,
            )
        for code in self.refused:
            emit("datasets_maintenance_refused", severity="ERROR", task=self.task, code=code)

    @property
    def covered(self) -> int:
        return sum(self._accepted_coverage().values())

    def _accepted_coverage(self) -> dict[str, int]:
        return {
            code: 0 if code in self.out_of_scope else self.left.get(code, 0)
            for code in sorted(self.accepted)
        }


def summary_severity(outcome: RunOutcome) -> str:
    if outcome.exit_code:
        return "ERROR"
    return "WARNING" if outcome.covered else "INFO"


__all__ = [
    "ACCEPTABLE_SHORTFALLS",
    "NOTHING_PROVEN",
    "RunOutcome",
    "shortfall_codes",
    "summary_severity",
]
