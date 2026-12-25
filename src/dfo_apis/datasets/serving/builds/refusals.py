"""A calculation whose next version was refused, since a step surely counts the same amounts twice or
divides by a total that does not include the part (`SharedAmountsCause`).

The worker records the refusal beside the dataset's head (`Dataset.head_refused`), and only a certain
fault is recorded: a graph that is down or a time limit says nothing of the calculation. The dataset
keeps its latest version, and a component that follows it keeps its drawing, whose `drawn_on` states
the `cause`.

While the refusal `stands`, the same inputs under the same release and rules would be refused again.
So route 8 answers with it, the daily refresh asks for no build, and a build that finds it once it has
the versions of its inputs computes nothing (`doors.worker.v2_jobs`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.wire.shared_amounts import SharedAmountsCause
from dfo_apis.stores.database.v2_versions import Dataset


@dataclass(frozen=True, slots=True)
class Refusal:
    """The `problem` a build failed with, and what it read: the version of each of its `inputs`, or
    `None` for the one input that was refused itself, and the `activation` of its release."""

    problem: Mapping[str, object]
    inputs: Mapping[str, str | None]
    activation: int | None
    rules: int = SHARED_AMOUNTS_RULES

    @classmethod
    def of(cls, dataset: Dataset) -> Refusal | None:
        stored = dataset.head_refused
        return None if stored is None else cls(**cast("dict[str, Any]", stored))

    @property
    def document(self) -> dict[str, object]:
        return {
            "problem": dict(self.problem),
            "inputs": dict(self.inputs),
            "activation": self.activation,
            "rules": self.rules,
        }

    @property
    def cause(self) -> str:
        return str(self.problem["cause"])

    def stands(self, activation: int | None) -> bool:
        """Whether a build under the release of `activation` and today's rules would judge the same
        inputs alike: that release is no later than the one of the refused build. One with no
        activation, or none known, counts as the same."""
        return self.rules == SHARED_AMOUNTS_RULES and (
            activation is None or self.activation is None or activation <= self.activation
        )


def is_certain_fault(problem: Mapping[str, object]) -> bool:
    """Whether a build failed with `problem` for one of the causes of `SharedAmountsCause`."""
    return problem.get("cause") in set(SharedAmountsCause)


__all__ = ["Refusal", "is_certain_fault"]
