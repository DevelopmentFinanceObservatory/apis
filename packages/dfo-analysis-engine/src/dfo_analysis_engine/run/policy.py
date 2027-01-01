"""How a tree is evaluated: the limits of a run (`Policy`), and what a caller knows of its frames
beyond their cells (`Rules`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.refusal import Refusal
from dfo_analysis_engine.run.anchor import Asked
from dfo_analysis_engine.run.calls import DEFAULT_COVERAGE_FLOOR, DEFAULT_MAX_FRAME_ROWS
from dfo_analysis_engine.run.missing_years import ZeroYears
from dfo_analysis_engine.run.one_year import SummedRows
from dfo_analysis_engine.spec.steps import TotalMembers
from dfo_analysis_engine.verbs.leave_out import Covers, LeavingOut

type CoreContributors = Callable[[LeavingOut], Sequence[str]]
"""Of the members a sum left out, those whose core contributions stay in the figures of the
multilaterals it still adds. The caller reads it from its code index, which the engine cannot.
"""


class Rules[Known](Protocol):
    """What a caller knows of the frames a tree reads, in a value of type `Known` that the engine
    passes on and does not read.
    """

    def of_root(self, content_version: str) -> Known: ...

    def after(
        self, op_spec: OpSpecVariant, known_by_slot: Mapping[str, Known], *, name: str
    ) -> Known: ...

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        """The refusal of a step that puts the rows of `frame` under one key. It is asked of every
        input of every step, except one that keeps each variable apart.
        """
        ...

    def compared_unit(self, unit: UnitCell | None, known: Known) -> ComparedUnit:
        """`unit` as every two-sided step compares it. This decides which quotients and sums of
        money across places are refused.
        """
        ...

    def zero_years(self, tree: Mapping[str, Any]) -> ZeroYears | None:
        """The years without a row that a mean, lowest value, sum over years or change counts as
        zero, `None` where missing rows say nothing.
        """
        ...


@dataclass(frozen=True, kw_only=True)
class Policy[Known]:
    """The limits of a run. `coverage_floor` is the least share of the expected grid an `aggregate`
    or `rank` result covers.

    The callbacks take the indices of the roots a call reads, `root_sums` a root's content version
    and `is_ratio` a unit. A `None` one states or checks nothing, except that without `covers` every
    `leave_out` off a replayed node is refused, and without `is_ratio` a sum of composed units.

    With `rules` the caller answers for its frames: a sum over a flow role leaves out totals that
    may include parties beside them, by `memberships`, and adds places of any level. With `None` the
    cells of a frame decide, and a missing row is no zero.
    """

    latest: bool = False
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR
    max_frame_rows: int = DEFAULT_MAX_FRAME_ROWS
    overlapping_reporters: frozenset[str] = frozenset()
    total_members: Callable[[frozenset[int]], TotalMembers] | None = None
    covers: Callable[[frozenset[int]], Covers] | None = None
    newest_year: Callable[[frozenset[int]], int | None] | None = None
    core_contributors: Callable[[frozenset[int]], CoreContributors] | None = None
    root_sums: Callable[[str], tuple[SummedRows, ...]] | None = None
    states_sums: bool = False
    memberships: Memberships | None = None
    is_ratio: Callable[[UnitCell], bool] | None = None
    asked: Asked | None = None
    rules: Rules[Known] | None = None


EXACT: Policy[Any] = Policy()

__all__ = ["EXACT", "CoreContributors", "Policy", "Rules"]
