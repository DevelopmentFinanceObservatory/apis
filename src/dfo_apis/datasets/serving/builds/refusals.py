"""A calculation whose next version was refused for a certain fault in its amounts, recorded beside
the dataset's head, which the dataset keeps.

Only a certain fault is recorded, as a graph that is down or a time limit says nothing of the
calculation. The refusal stands while the same inputs, release and rules would be refused again, and
any later stale mark lifts it. A correction that none of those show needs `admin mark-stale`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.serving.operations.amounts_check import states_others
from dfo_apis.datasets.shared_amounts import certain_cause
from dfo_apis.stores.database.stored_facts import build_rules
from dfo_apis.stores.database.v2_versions import Dataset, Version


@dataclass(frozen=True, slots=True)
class Refusal:
    """The `problem` a build failed with, and what it read: the version of each of its `inputs`, or
    `None` for the one input that was refused itself, and the `activation` of its release. `read_at` is
    when it began to read, by the database's clock, and `input_cautions` are the digests of the
    cautions it read of the inputs (`amounts_check.cautions_read`)."""

    problem: Mapping[str, object]
    inputs: Mapping[str, str | None]
    activation: int | None
    read_at: datetime
    build_rules: int
    rules: int = SHARED_AMOUNTS_RULES
    declared: str = ""
    input_cautions: Mapping[str, str] = field(default_factory=dict)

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
            build_rules=stored.get("build_rules", 0),
            declared=stored.get("declared", ""),
            input_cautions=stored.get("input_cautions", {}),
        )

    @property
    def document(self) -> dict[str, object]:
        return {
            "problem": dict(self.problem),
            "inputs": dict(self.inputs),
            "activation": self.activation,
            "read_at": self.read_at.isoformat(),
            "rules": self.rules,
            "build_rules": self.build_rules,
            "declared": self.declared,
            "input_cautions": dict(self.input_cautions),
        }

    @property
    def cause(self) -> str:
        return certain_cause(self.problem) or ""

    def stands(
        self,
        dataset: Dataset,
        *,
        activation: int | None,
        declared: str,
        read: Collection[Version],
    ) -> bool:
        """Whether a build now would judge the same inputs alike. A release with no activation, or
        none known, counts as the same.
        """
        return (
            self.rules == SHARED_AMOUNTS_RULES
            and self.build_rules == build_rules(self.inputs)
            and self.declared == declared
            and not states_others(read, than=self.input_cautions)
            and (dataset.stale_at is None or dataset.stale_at <= self.read_at)
            and (activation is None or self.activation is None or activation <= self.activation)
        )


__all__ = ["Refusal"]
