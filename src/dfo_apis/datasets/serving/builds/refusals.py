"""A calculation whose next version was refused, since a step surely counts the same amounts twice or
divides by a total that does not include the part (`SharedAmountsCause`).

The worker records the refusal beside the dataset's head (`Dataset.head_refused`), and only a certain
fault is recorded: a graph that is down or a time limit says nothing of the calculation. The dataset
keeps its latest version, and a component that follows it keeps its drawing, whose `drawn_on` states
the `cause`.

While the refusal `stands`, the same inputs under the same release and rules would be refused again.
So route 8 answers with it, the daily refresh asks for no build, and a build that finds it once it has
the versions of its inputs computes nothing (`doors.worker.v2_jobs`).

A refusal keeps the time its build began to read (`read_at`) and stands only while the head has no
stale mark later than that. Every mark moves the time of the one before (`v2_versions.mark_stale`), so
a mark lifts a refusal whichever of the two commits first.

A refusal does not know the code that judged it. A correction of the checks raises
`SHARED_AMOUNTS_RULES`, and any other correction that could change the judgment, such as one of a
definition the checks read from the graph between two releases, needs `admin mark-stale`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.wire.shared_amounts import SharedAmountsCause
from dfo_apis.stores.database.v2_versions import Dataset


@dataclass(frozen=True, slots=True)
class Refusal:
    """The `problem` a build failed with, and what it read: the version of each of its `inputs`, or
    `None` for the one input that was refused itself, and the `activation` of its release. `read_at` is
    when it began to read, by the database's clock."""

    problem: Mapping[str, object]
    inputs: Mapping[str, str | None]
    activation: int | None
    read_at: datetime
    rules: int = SHARED_AMOUNTS_RULES

    @classmethod
    def of(cls, dataset: Dataset) -> Refusal | None:
        if dataset.head_refused is None:
            return None
        stored = cast("Mapping[str, Any]", dataset.head_refused)
        return cls(
            problem=stored["problem"],
            inputs=stored["inputs"],
            activation=stored["activation"],
            read_at=datetime.fromisoformat(stored["read_at"]),
            rules=stored["rules"],
        )

    @property
    def document(self) -> dict[str, object]:
        return {
            "problem": dict(self.problem),
            "inputs": dict(self.inputs),
            "activation": self.activation,
            "read_at": self.read_at.isoformat(),
            "rules": self.rules,
        }

    @property
    def cause(self) -> str:
        return str(self.problem["cause"])

    def stands(self, dataset: Dataset, *, activation: int | None) -> bool:
        """Whether a build of `dataset` under the release of `activation` and today's rules would
        judge the same inputs alike: that release is no later than the one of the refused build, and
        the dataset was not marked stale since that build began to read. A release with no activation,
        or none known, counts as the same."""
        return (
            self.rules == SHARED_AMOUNTS_RULES
            and (dataset.stale_at is None or dataset.stale_at <= self.read_at)
            and (activation is None or self.activation is None or activation <= self.activation)
        )


def is_certain_fault(problem: Mapping[str, object]) -> bool:
    """Whether a build failed with `problem` for one of the causes of `SharedAmountsCause`. Any other lasting
    refusal can come from a fault or a limit of the service that a later deployment removes, and a
    record of it would hold the dataset back until an input moves."""
    return problem.get("cause") in set(SharedAmountsCause)


__all__ = ["Refusal", "is_certain_fault"]
