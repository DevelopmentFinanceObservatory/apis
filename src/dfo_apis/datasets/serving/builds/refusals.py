"""A calculation whose next version was refused, since a step surely counts the same amounts twice,
divides by a total that does not include the part (`shared_amounts.SharedAmountsCause`), or puts amounts in unlike
units into one figure or adds several years of a ratio (`shared_amounts.STORED_FAULTS`).

The worker records the refusal beside the dataset's head (`Dataset.head_refused`), and only a certain
fault is recorded: a graph that is down or a time limit says nothing of the calculation. The dataset
keeps its latest version, and a component that follows it keeps its drawing, whose `drawn_on` states
why (`shared_amounts.REFUSED_REASONS`).

While the refusal `stands`, the same inputs under the same release and rules would be refused again.
So route 8 answers with it, the daily refresh asks for no build, and a build that finds it once it has
the versions of its inputs computes nothing (`doors.worker.v2_jobs`).

A refusal keeps the time its build began to read (`read_at`) and stands only while the head has no
stale mark later than that. Every mark moves the time of the one before (`v2_versions.mark_stale`), so
a mark lifts a refusal whichever of the two commits first.

A refusal states the rules it was judged by: those of the check of amounts, which a correction of
the checks raises (`SHARED_AMOUNTS_RULES`), those by which a build makes rows
(`stored_facts.CALCULATION_RULES`), and what the declared tables have for the series of its inputs
(`series_prices.declared_digest`). It states too which cautions the inputs had, since an input that
says of itself that it counts amounts twice is refused (`input_cautions.certain_fault`), and a later
build of equal rows can take that caution from it. Any other correction that could
change the judgment, such as one of a definition the checks read from the graph between two
releases, needs `admin mark-stale`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.serving.operations.amounts_check import states_others
from dfo_apis.datasets.shared_amounts import certain_cause
from dfo_apis.stores.database.stored_facts import CALCULATION_RULES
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
    rules: int = SHARED_AMOUNTS_RULES
    build_rules: int = CALCULATION_RULES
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
        """Whether a build of `dataset` under the release of `activation`, today's rules and what is
        `declared` for the series of its inputs would judge the same inputs alike: the rows `read`
        of those state the cautions that the refused build read, that release is no later than the
        one of that build, and the dataset was not marked stale since it began to read. A release
        with no activation, or none known, counts as the same."""
        return (
            self.rules == SHARED_AMOUNTS_RULES
            and self.build_rules == CALCULATION_RULES
            and self.declared == declared
            and not states_others(read, than=self.input_cautions)
            and (dataset.stale_at is None or dataset.stale_at <= self.read_at)
            and (activation is None or self.activation is None or activation <= self.activation)
        )


__all__ = ["Refusal"]
