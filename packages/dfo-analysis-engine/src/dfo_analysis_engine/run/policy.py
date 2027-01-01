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
"""Of the members a sum left out, by the names the call gives them, those whose core
contributions stay in the figures of the multilateral organisations the sum still adds. The
caller reads it from its code index, which the engine cannot."""


class Rules[Known](Protocol):
    """What a caller knows of the frames a tree reads. It states what it knows of a root (`of_root`)
    and of the result of a step (`after`), in a value of the type `Known` that the engine carries
    beside the frame (`calls.Input.known`) and does not read. A method given a `tree` reads the frame's node of the
    computed tree (`evaluate.Evaluation.tree`), which says what made it."""

    def of_root(self, content_version: str) -> Known:
        """What is known of the root frame of `content_version`."""
        ...

    def after(
        self, op_spec: OpSpecVariant, known_by_slot: Mapping[str, Known], *, name: str
    ) -> Known:
        """What is known of the result of `op_spec`, whose id is `name`, from what is known of the
        frame in each of its slots."""
        ...

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        """The refusal of a step that puts the rows of `frame` under one key, as those of two
        measures, `None` where it may. It is asked of every input of every step, a stored result's
        as a step's, except one that keeps each variable apart."""
        ...

    def compared_unit(self, unit: UnitCell | None, known: Known) -> ComparedUnit:
        """`unit`, a cell of a frame of which `known` is known, as every two-sided step compares it.
        By it a quotient of two unlike units of money is refused, and a step that puts the local
        currencies of several places into one figure (`kernel.compared_units`)."""
        ...

    def zero_years(self, tree: Mapping[str, Any]) -> ZeroYears | None:
        """The years without a row that a mean, lowest value or sum over years of the frame counts as
        zero, or a change between two (`missing_years.ZeroYears`), `None` where its missing rows say
        nothing. A sum over years covers such years too, and its period says so. In the latest period a step that reads it alone has a row of
        zero for each named place or party the period counts as zero for."""
        ...


@dataclass(frozen=True, kw_only=True)
class Policy[Known]:
    """The limits of a run.

    `latest` rewrites each rolling literal to the latest period of the roots,
    where `False` requires it to be that period already. `coverage_floor` is the
    least share of the expected grid an `aggregate` or `rank` result covers, and
    `max_frame_rows` the most rows a `join` writes. `overlapping_reporters` names
    the member provenances, as `reporting_organisation` cells have them, whose
    accounts overlap, so that a value adding rows of two or more of them counts
    them (`evaluate.EvaluatedStep.reporters_summed`). `total_members`, given the indices of the
    roots whose rows a call reads, gives the members of each party total those
    roots' data may lack (`steps.TotalMembers`), by which a rank's step counts the members of
    the totals it leaves out that it does not rank, and the totals with no declared group
    (`steps.unranked_counts`). `None` counts none. `covers`, given the same indices, states
    which cells of those roots' data may hold each member an `aggregate` leaves out
    (`dfo_analysis_engine.verbs.leave_out`). `None` refuses every `leave_out` but one on a node
    marked `evaluate.REPLAYED`. `newest_year`, given the same indices, gives the newest year the
    sources of those roots report for the variables read, whatever years the roots hold, and `None`
    where it is unknown, as it is under a policy without it (`one_year.change_of`).
    `core_contributors`, given the same indices, gives of the members an `aggregate` left out
    those whose core contributions stay in the figures of the multilaterals it still adds, which its
    step states (`evaluate.EvaluatedStep.core_contributors`), as does that of a later call that
    drops the column (`evaluate.EvaluatedStep.left_out_before`). `None` states none.
    `root_sums`, given the content version of a root, gives the rows of the sums its values are, its
    own sum's first, empty where it is no sum or they are not known. A change over that root then
    states its one-year members too. `None` reads no root as a sum. With `states_sums` the evaluation
    gives those of its own result (`evaluate.Evaluation.sums`).
    `memberships` says which places and parties
    overlap, by which the values of the last step state what they count twice
    (`evaluate.Evaluation.counted_twice`). `None` checks nothing. `is_ratio` says of a unit whether
    its values are ratios, and has a step that adds several years of them into one value refused,
    with the periods in the refusal's `fix`, whatever steps are between it and the ratio. `None`
    refuses a sum of composed units alone (`composed_unit_sum_unsupported`). `asked` says how a
    reader asked for the latest period (`anchor.Asked`), and `None` leaves it to the recipe's rule.

    With `rules` the caller answers for its frames, and tells its reader how much each step lacks
    (`evaluate.EvaluatedStep.years_held`, `evaluate.EvaluatedStep.cells_short`). Every sum over a
    flow role then leaves out the totals that may include parties beside them, by the
    `memberships`, and adds places of any level, and the floor holds only for an `aggregate` that
    can add rows and does not set `allow_sparse_breakdowns`, and never counts a `stat_var_<axis>`
    column. With `None` the cells of a frame decide: its party and place-type columns say what a sum leaves out or refuses,
    its units are compared as they are, any two of them divide, and a missing row is no zero."""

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
"""The policy of a call that states none."""


__all__ = ["EXACT", "CoreContributors", "Policy", "Rules"]
