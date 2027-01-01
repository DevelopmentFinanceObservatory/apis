"""What the runs of a build find as they read and compute. Each run has a `Run`, and `Shared` is
common to the runs of one build.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dfo_frame_grammar import Frame

from dfo_analysis_engine.kernel.memberships import Amounts
from dfo_analysis_engine.run.calls import LeftOutNames
from dfo_analysis_engine.run.one_year import SummedRows
from dfo_apis.datasets.analysis.builds.absent_codes import (
    ComputedTree,
)
from dfo_apis.datasets.analysis.builds.absent_years import (
    BaseYears,
)
from dfo_apis.datasets.analysis.builds.findings import (
    TotalsCut,
)
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.stores.database.stored_facts import LeftOutFacts


@dataclass(frozen=True)
class ComputedAgain:
    frame: Frame
    amounts: Amounts | None
    tree: ComputedTree
    totals: Mapping[str, frozenset[str]] = field(default_factory=dict)
    cuts: Mapping[str, TotalsCut] = field(default_factory=dict)
    sums: tuple[SummedRows, ...] = ()
    left_out: LeftOutNames = field(default_factory=dict)


@dataclass(frozen=True)
class CodeRows:
    frame: Frame
    variables: tuple[str, ...]
    coverage: MemberCoverage | None
    resolved: tuple[str, ...]


@dataclass
class Shared:
    # `None` where a row names its one amount.
    computed_again: dict[str, ComputedAgain | None] = field(default_factory=dict)
    # `None` where not known.
    sums: dict[str, tuple[SummedRows, ...] | None] = field(default_factory=dict)
    # `None` where an input that leaves members out could not be computed again.
    left_out: dict[str, LeftOutNames | None] = field(default_factory=dict)
    code_rows: dict[str, dict[str, CodeRows]] = field(default_factory=dict)
    unsummed: dict[str, dict[str, Any]] = field(default_factory=dict)

    def tree_of(self, version_id: str) -> ComputedTree | None:
        again = self.computed_again.get(version_id)
        return None if again is None else again.tree


@dataclass
class Run:
    """What one run found of the versions it read, keyed by version unless stated."""

    # Keyed by the content version of the root's frame.
    root_versions: dict[str, str] = field(default_factory=dict)
    # Roots yet to read each version, which keep its frame until the last does.
    unread: Counter[str] = field(default_factory=Counter)
    kept: dict[str, Frame] = field(default_factory=dict)
    cuts: dict[str, TotalsCut] = field(default_factory=dict)
    several_parties: dict[str, frozenset[str]] = field(default_factory=dict)
    # Per column a step reads, whether the source supplied it.
    temporary_fields: dict[str, bool] = field(default_factory=dict)
    # Place types asked for one at a time, empty where the graph has none.
    types_alone: dict[str, str] = field(default_factory=dict)
    summed_variables: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Keyed by content version.
    summed: dict[str, Amounts] = field(default_factory=dict)
    adds_reporters: set[str] = field(default_factory=set)
    # Rows of versions read as one total whose codes are not declared to add up.
    total_rows: dict[str, dict[tuple[str, ...], CodeRows]] = field(default_factory=dict)
    codes_checked: frozenset[str] = frozenset()
    not_read_again: set[str] = field(default_factory=set)
    # `None` for a base with no years counted.
    base_years: dict[str, BaseYears | None] = field(default_factory=dict)
    # Keyed by the versions read, the column and the member's name.
    left_out: dict[tuple[tuple[str, ...], str, str, bool], LeftOutFacts] = field(
        default_factory=dict
    )

    def version_of(self, content_version: str) -> str:
        return self.root_versions.get(content_version, content_version)


__all__ = [
    "CodeRows",
    "ComputedAgain",
    "Run",
    "Shared",
]
