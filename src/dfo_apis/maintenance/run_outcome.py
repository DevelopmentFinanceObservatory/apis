"""How a one-shot maintenance command or gate ends: what it found, what it completed and what it
left, by reason, and the exit status that follows (`RunOutcome.exit_code`).

Every item a run finds is either completed or left under one reason. The run exits 0 only when
each reason it left items under is one its command documents as out of scope (`out_of_scope`)
or one the operator accepted by name (`--accept-shortfall REASON`), and no refusal stands. The
operator may accept only the reasons in `ACCEPTABLE_SHORTFALLS`, the one list `migrate-pins`,
`cited-frames-gate` and `backfill-cited-frames` share. A reason that means lost or
unverifiable data is absent from it, so `objects_missing`, `rows_unproven`, `no_manifest_facts`
and `frame1_only` always fail the run.

A refusal is a baseline the run could not establish, such as an empty inventory or an empty id
map. A run over a missing baseline passes everything it reads, so it reports what it found and
exits 1. No flag accepts a refusal. A run that completed nothing and passes only because the
operator accepted what it left proved nothing, and refuses as `nothing_proven`
(`NOTHING_PROVEN`). The run writes one `datasets_maintenance_shortfall_accepted` `WARNING` line
per accepted code with the items it covered and one `datasets_maintenance_refused` `ERROR` line
per refusal (`emit_shortfalls`), then the command's summary line with `summary_fields`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import JobRefusal

ACCEPTABLE_SHORTFALLS = frozenset({"dataset_unmapped", "derived_frame", "derived_rendering"})
"""The reasons `--accept-shortfall` takes on every command: a dataset with no `spec_v1`
mapping and no identity version 2 registration, a derived frame and a derived rendering. Each
leaves an item with no v2 home whose data is intact. A reason a command never leaves items
under covers nothing there."""

NOTHING_PROVEN = "nothing_proven"
"""The refusal of a run that completed no item while an accepted reason covered at least one."""


def shortfall_codes(codes: Iterable[str]) -> frozenset[str]:
    """`codes` as the set of reasons an operator accepts.

    Raises:
        ValueError: A code is not in `ACCEPTABLE_SHORTFALLS`.
    """
    accepted = frozenset(codes)
    if unknown := accepted - ACCEPTABLE_SHORTFALLS:
        raise JobRefusal(f"--accept-shortfall cannot accept {', '.join(sorted(unknown))}")
    return accepted


@dataclass(frozen=True)
class RunOutcome:
    """The end of one run of the command `task`: `found` items, `completed` of them, and the
    rest by reason in `left`. `out_of_scope` names the reasons the command documents as out of
    its scope, `refusals` the baselines it could not establish, and `accepted` the reasons the
    operator accepted.

    Raises:
        ValueError: `completed` and the counts of `left` do not add up to `found`, or
            `accepted` names a code outside `ACCEPTABLE_SHORTFALLS` (`shortfall_codes`).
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
        """The reasons with items left that are neither out of scope nor accepted, with their
        counts."""
        return {
            reason: count
            for reason, count in self.left.items()
            if count and reason not in self.out_of_scope and reason not in self.accepted
        }

    @property
    def refused(self) -> tuple[str, ...]:
        """The run's refusals, with `NOTHING_PROVEN` when it completed nothing and an accepted
        reason covered an item."""
        unproven = (NOTHING_PROVEN,) if self.covered and not self.completed else ()
        return (*self.refusals, *unproven)

    @property
    def exit_code(self) -> int:
        """0 when nothing blocks and no refusal stands, else 1."""
        return 1 if self.blocking or self.refused else 0

    def summary_fields(self) -> dict[str, object]:
        """The fields of the run's summary line: the totals, the counts left out of
        scope, the accepted codes with the items each covered, the refusals and the exit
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
        with the items it covered, and one `datasets_maintenance_refused` `ERROR` line per
        refusal."""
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
        """The items left under an accepted reason that is not out of scope."""
        return sum(self._accepted_coverage().values())

    def _accepted_coverage(self) -> dict[str, int]:
        """Each accepted code, sorted, with the items left under it. A code that covers nothing,
        or names a reason out of the command's scope, has 0."""
        return {
            code: 0 if code in self.out_of_scope else self.left.get(code, 0)
            for code in sorted(self.accepted)
        }


def summary_severity(outcome: RunOutcome) -> str:
    """The severity of a run's summary line: `ERROR` when it exits 1, `WARNING` when an
    accepted reason covered an item, and `INFO` otherwise."""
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
