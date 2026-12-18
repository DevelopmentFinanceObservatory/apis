"""How a one-shot maintenance command or gate ends: what it found, what it completed and what it
left, by reason, and the exit status that follows (`RunOutcome.exit_code`).

Every item a run finds is either completed or left under one reason. The run exits 0 only when
each reason it left items under is one its command documents as out of scope (`out_of_scope`)
or one the operator accepted by name (`--accept-shortfall REASON`), and no refusal stands. A
refusal is a baseline the run could not establish, such as an empty inventory or an empty id
map: a run over a missing baseline passes everything it reads, so it reports what it found and
exits 1. The operator may accept a refusal by its code in the same way. The run writes one
`datasets_maintenance_shortfall_accepted` `WARNING` line per accepted code with what it covered
and one `datasets_maintenance_refused` `ERROR` line per refusal no accept covers
(`emit_shortfalls`), then the command's summary line with `summary_fields`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from dfo_data_tools.platform.publication.jobs import emit


@dataclass(frozen=True)
class RunOutcome:
    """The end of one run of the command `task`: `found` items, `completed` of them, and the
    rest by reason in `left`. `out_of_scope` names the reasons the command documents as out of
    its scope, `refusals` the baselines it could not establish, and `accepted` the reasons and
    refusal codes the operator accepted.

    Raises:
        ValueError: `completed` and the counts of `left` do not add up to `found`.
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

    @property
    def blocking(self) -> dict[str, int]:
        """The reasons with items left that are neither out of scope nor accepted, with their
        counts."""
        return {
            reason: count
            for reason, count in self.left.items()
            if count and reason not in self.out_of_scope and reason not in self.accepted
        }

    @property
    def refused(self) -> tuple[str, ...]:
        """The refusals no accepted code covers."""
        return tuple(code for code in self.refusals if code not in self.accepted)

    @property
    def exit_code(self) -> int:
        """0 when nothing blocks and no refusal stands, else 1."""
        return 1 if self.blocking or self.refused else 0

    def summary_fields(self) -> dict[str, object]:
        """The fields of the run's summary line: the totals, the counts left out of
        scope, the accepted codes with what each covered, the standing refusals and the exit
        code."""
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
        """Write one `datasets_maintenance_shortfall_accepted` `WARNING` line per accepted code,
        with the items it covered or `refusal` for a refusal it lifted, and one
        `datasets_maintenance_refused` `ERROR` line per standing refusal."""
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

    def _accepted_coverage(self) -> dict[str, int | str]:
        """Each accepted code, sorted, with the items left under it, or `refusal` for a refusal
        it lifted. A code that covers nothing has 0."""
        return {
            code: "refusal" if code in self.refusals else self.left.get(code, 0)
            for code in sorted(self.accepted)
        }


__all__ = ["RunOutcome"]
