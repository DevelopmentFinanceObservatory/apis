"""What a derived version records of its periods (`resolved_periods`), and what a rebuild reads of
them.

The relative periods of a tree count from one latest period over every input a step with a
relative period reads (`tree.calculation_plan`), by the rule `half1`. The version records that
period, the rule, each `growth` start the build chose and the lines left out. A rebuild of a
recorded version (`rebuild=cv_...`) reads its inputs, its period and its starts as recorded, and
records the rule and the lines left out as the version recorded them, since a run under a given
period resolves none (`resolution`). A tree with a `growth` start the build chose and no relative
period, such as a `growth` to a year, records the starts alone (`{"from": ...}`), and a reader
gets those starts alone as its `resolved_periods`.
"""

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
    """What a rebuild reads as its version recorded it: the latest period of its relative
    periods and each `growth` start, or `None` and empty for a tree with none, and the
    `resolved_periods` document they were read from, which `resolution` carries forward.
    `version_id` is the version the rebuild is of. A rebuild that gives it again keeps its figures
    with a caution, where any other version is refused (`shared_series`). `years_reported` are the
    years its donors reported in, by which it counted those without a row (`absent_years`), empty
    for one that counted none. They are `None` for a build that is no rebuild, and for a rebuild of
    a version made under other build rules (`stored_facts.CALCULATION_RULES`), which builds under today's
    and so can give another version. `left_out` is what each member that a sum leaves out covered
    (`stored_facts.LeftOutFacts`), `None` for a build that is no rebuild."""

    period: str | None = None
    growth_from: Mapping[str, str] = field(default_factory=dict)
    document: Mapping[str, Any] = field(default_factory=dict)
    version_id: str | None = None
    years_reported: Mapping[str, YearsReported] | None = None
    left_out: tuple[LeftOutFacts, ...] | None = None

    @classmethod
    def of(cls, version: Version | None) -> Recorded:
        """What `version` recorded, and nothing for a build that is no rebuild."""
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
    """The `resolved_periods` a derived version records.

    Where the run resolved `periods`, they are the latest period, the rule and the lines left out
    (`left_out`), with the newer period some of the named lack where there is one. A rebuild under
    a recorded period resolves none, so it takes what its version recorded. Each `growth` start in
    `growth_from` is added. A tree with no relative period records the starts alone, and the result
    is `None` for a tree with neither."""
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
    """Each line that the latest period of `evaluation` left out, as `{input, label}`: the input it
    was read from, and its key cells but the period, joined. A pair that two inputs were counted
    in names neither, and neither does a line of a dataset read as two inputs (`inputs` has the
    inputs' versions by name)."""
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
