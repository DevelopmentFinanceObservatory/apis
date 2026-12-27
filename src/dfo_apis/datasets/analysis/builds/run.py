"""What the runs of a build find as they read and compute.

A run is one evaluation of a tree over stored versions: that of the calculation itself, that of an
input computed again (`inputs_again`), or that of the subtree a `growth` starts from
(`growth_starts`). Each has a `Run` of its own. `Shared` is what the runs of one build have in
common.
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
    """A derived version's `frame` as its definition computes it, what its rows add up, and the
    `tree` that computed it."""

    frame: Frame
    amounts: Amounts | None
    tree: ComputedTree
    # The group totals its steps left out of their sums, by role (`left_out_totals`).
    totals: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # What its read of each base left out, by version (`Run.cuts`).
    cuts: Mapping[str, TotalsCut] = field(default_factory=dict)
    # The rows of the sums it is, where they were asked for (`StoredVersions.states_sums`).
    sums: tuple[SummedRows, ...] = ()
    # The members the sums behind each of its variables left out (`Evaluation.left_out`).
    left_out: LeftOutNames = field(default_factory=dict)


@dataclass(frozen=True)
class CodeRows:
    """The `frame` a base version stored, of whose rows one sum read those of `variables`.
    `coverage` is the release's coverage of its dataset, and `resolved` are the statistical
    variables of that measure that its definition resolved to."""

    frame: Frame
    variables: tuple[str, ...]
    coverage: MemberCoverage | None
    resolved: tuple[str, ...]


@dataclass
class Shared:
    """What every run of one build reads and adds to."""

    # What the rows of each derived input add up, `None` where a row names its one amount.
    computed_again: dict[str, ComputedAgain | None] = field(default_factory=dict)
    # The rows of the sums that each derived input a change reads is, `None` where they are not known.
    sums: dict[str, tuple[SummedRows, ...] | None] = field(default_factory=dict)
    # The members the sums behind each derived input left out, by its variables, `None` where one
    # that leaves members out could not be computed again.
    left_out: dict[str, LeftOutNames | None] = field(default_factory=dict)
    # The rows of each measure of each base version read with its codes apart, by the name of their
    # sum. They are kept where the steps add the codes, which `added_codes` checks.
    code_rows: dict[str, dict[str, CodeRows]] = field(default_factory=dict)
    # Why the codes of a dataset a step reads do not add up (`unsummable_codes`), by its id.
    unsummed: dict[str, dict[str, Any]] = field(default_factory=dict)

    def tree_of(self, version_id: str) -> ComputedTree | None:
        """The tree that computed `version_id` again, `None` where none did."""
        again = self.computed_again.get(version_id)
        return None if again is None else again.tree


@dataclass
class Run:
    """What one run found of the versions it read, by version unless a field says otherwise."""

    # The version each root reads, by the content version of its frame.
    root_versions: dict[str, str] = field(default_factory=dict)
    # How many roots have yet to read each version, and the frames kept until the last does.
    unread: Counter[str] = field(default_factory=Counter)
    kept: dict[str, Frame] = field(default_factory=dict)
    # The group totals the read left out of the parties the definition leaves unstated.
    cuts: dict[str, TotalsCut] = field(default_factory=dict)
    # The party roles that each calculation read has several members of, as a definition names them.
    several_parties: dict[str, frozenset[str]] = field(default_factory=dict)
    # Of each column that a read met and a step reads, whether the source supplied it.
    temporary_fields: dict[str, bool] = field(default_factory=dict)
    # The types of the places asked for alone (`step_columns.place_type_cells`), by place, empty
    # where the graph has none.
    types_alone: dict[str, str] = field(default_factory=dict)
    # The variables that each name of a measure summed apart stands for (`SummedRoot.summed`).
    summed_variables: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # What the rows of each summed root add up, by its content version.
    summed: dict[str, Amounts] = field(default_factory=dict)
    # The versions whose own sum adds the rows of two or more reporting organisations.
    adds_reporters: set[str] = field(default_factory=set)
    # The rows of each measure of a version read as one total a line, whose codes are not declared
    # to add up. By them `added_codes` finds the codes those totals lack.
    total_rows: dict[str, dict[tuple[str, ...], CodeRows]] = field(default_factory=dict)
    # The calculations among the inputs whose every row `added_codes` checked.
    codes_checked: frozenset[str] = frozenset()
    # The derived inputs that could not be computed again although no step adds.
    not_read_again: set[str] = field(default_factory=set)
    # The years by which the run counts those without a row of each base version, `None` for a base
    # that has none counted.
    base_years: dict[str, BaseYears | None] = field(default_factory=dict)
    # What each member that a sum leaves out covered, by the versions the sum read, its column and
    # its name.
    left_out: dict[tuple[tuple[str, ...], str, str, bool], LeftOutFacts] = field(
        default_factory=dict
    )

    def version_of(self, content_version: str) -> str:
        """The version that the root of `content_version` reads, itself where it is no root's."""
        return self.root_versions.get(content_version, content_version)


__all__ = [
    "CodeRows",
    "ComputedAgain",
    "Run",
    "Shared",
]
