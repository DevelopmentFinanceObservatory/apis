"""What a derived version records of its periods, and what a rebuild reads of them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
)

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
)
from dfo_apis.stores.database.stored_facts import (
    CALCULATION_RULES,
    LeftOutFacts,
    YearsReported,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import (
    Version,
)

HALF_RULE = "half1"


@dataclass(frozen=True, kw_only=True)
class Recorded:
    """What a rebuild reads as its version recorded it. `version_id` is the version rebuilt: giving
    it again keeps its figures with a caution where another version would be refused.
    `years_reported` and `left_out` are `None` for a build that is no rebuild, and
    `years_reported` also for a version made under other build rules, which can so give another
    one.
    """

    period: str | None = None
    growth_from: Mapping[str, str] = field(default_factory=dict)
    document: Mapping[str, Any] = field(default_factory=dict)
    version_id: str | None = None
    years_reported: Mapping[str, YearsReported] | None = None
    left_out: tuple[LeftOutFacts, ...] | None = None

    @classmethod
    def of(cls, version: Version | None) -> Recorded:
        if version is None:
            return cls()
        built = build_facts(version.facts)
        reported = built.years_reported if built.rules == CALCULATION_RULES else None
        resolved_periods = cast("Mapping[str, Any] | None", version.resolved_periods)
        if not resolved_periods:
            return cls(
                version_id=version.version_id, years_reported=reported, left_out=built.left_out
            )
        return cls(
            version_id=version.version_id,
            years_reported=reported,
            left_out=built.left_out,
            period=resolved_periods.get("period"),
            growth_from=dict(resolved_periods.get("from") or {}),
            document=dict(resolved_periods),
        )


def resolution(
    periods: Any,
    *,
    recorded: Recorded,
    growth_from: Mapping[str, str],
    left_out: list[dict[str, str]],
) -> dict[str, Any] | None:
    """A rebuild under a recorded period resolves none, so it takes what its version recorded.
    `None` for a tree with no relative period and no chosen `growth` start.
    """
    resolved: dict[str, Any] | None = None
    if periods is not None:
        resolved = {"period": periods.period, "rule": periods.rule, "left_out": left_out}
        if periods.newer is not None:
            without = [list(members) for members in periods.newer.without]
            resolved["newer"] = {"period": periods.newer.period, "without": without}
    elif recorded.period is not None:
        resolved = {
            "period": recorded.period,
            "rule": recorded.document.get("rule", HALF_RULE),
            "left_out": list(recorded.document.get("left_out") or []),
            **{key: value for key, value in recorded.document.items() if key == "newer"},
        }
    if growth_from:
        resolved = {**(resolved or {}), "from": dict(sorted(growth_from.items()))}
    return resolved


def lines_left_out(
    evaluation: Evaluation, inputs: Mapping[str, InputVersion]
) -> list[dict[str, str]]:
    """A pair of key cells counted in two inputs, or a dataset read as two inputs, names no input."""
    resolved = evaluation.resolved_periods
    if resolved is None:
        return []
    entries: list[dict[str, str]] = []
    for series in resolved.left_out:
        read = {
            version: name
            for name, version in inputs.items()
            if version.dataset_id in series.datasets
        }
        label = ", ".join(
            str(value)
            for column, value in sorted(series.coordinates.items())
            if column != TIME_PERIOD_COLUMN
        )
        named = {"input": next(iter(read.values()))} if len(read) == 1 else {}
        entries.append({**named, "label": label})
    return entries


__all__ = [
    "HALF_RULE",
    "Recorded",
    "lines_left_out",
    "resolution",
]
