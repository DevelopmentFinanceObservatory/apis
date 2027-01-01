"""The plan of a calculation: each step as one engine call, over the input versions it reads.

`tree.calculation_plan` compiles a definition to it, and `compute_plan` runs it. Its columns are
words such as `origin`: only the frames say which column a word names (`bound`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Protocol, overload

from dfo_frame_grammar import Frame

from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.run.calls import lift_relative_years
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Computed,
    Permit,
    amount_rows,
    evaluated_frames,
    locate_roots,
    merged_roots,
    most_amount_rows,
    read_roots,
    run_price,
    with_room,
)
from dfo_apis.datasets.analysis.runner.covering import with_left_out
from dfo_apis.datasets.analysis.runner.planning import (
    column_for,
    refuse_long_left_out,
    role_columns,
)
from dfo_apis.datasets.analysis.runner.requests import (
    ANCHOR_ROOTS,
    AnalysisBounds,
    AnalysisTooLarge,
    ResolvedRoot,
    RootSource,
)


@dataclass(frozen=True)
class Read:
    """An input version, read summed by `groupby` where it has one. `one_variable` says that a step
    above it takes one statistical variable, so several are read as their sum."""

    dataset_id: str
    version_id: str
    groupby: Mapping[str, Any] | None = None
    one_variable: bool = False


class ReadSource[Known](RootSource[Known], Protocol):
    """The input versions that a plan reads."""

    def resolve_read(self, read: Read) -> ResolvedRoot: ...


@dataclass(frozen=True)
class Call:
    """One engine verb over what its frame slots read."""

    verb: Verb
    parameters: Mapping[str, Any]
    inputs: Mapping[str, Call | Read]


@dataclass(frozen=True)
class CalculationPlan:
    """The call that gives a calculation's rows, and the reads its latest period is taken over."""

    top: Call
    anchors: tuple[Read, ...] = ()

    def numbered(self, *, max_nodes: int) -> tuple[dict[str, Any], list[Read]]:
        """The engine's tree, its reads numbered by first reach.

        Raises:
            AnalysisTooLarge: The tree has more than `max_nodes` nodes.
        """
        reads: dict[str, int] = {}
        kept: list[Read] = []
        count = 0

        def walk(node: Call | Read) -> dict[str, Any]:
            nonlocal count
            count += 1
            if count > max_nodes:
                raise AnalysisTooLarge(ceiling_kind="analysis_nodes", count=count, cap=max_nodes)
            if isinstance(node, Read):
                key = repr(node)
                if key not in reads:
                    reads[key] = len(kept)
                    kept.append(node)
                return {"root": reads[key]}
            refuse_long_left_out(node.parameters.get("leave_out", ()))
            return {
                "op_spec": {"verb": str(node.verb), "parameters": dict(node.parameters)},
                "inputs": {slot: walk(child) for slot, child in node.inputs.items()},
            }

        tree = walk(self.top)
        if self.anchors:
            tree[ANCHOR_ROOTS] = [walk(read) for read in self.anchors]
        return tree, kept


_LISTS = ("group_by", "entity_by", "rank_by", "partition_by", "numerator_by", "join_keys")


def named(
    parameters: Mapping[str, Any], columns: Sequence[str], other: Sequence[str]
) -> dict[str, Any]:
    """`parameters` with each word as the column it names, of `columns` on a verb's first side and
    of `other` on its second."""
    out = dict(parameters)

    def column(word: str, parameter: str, side: Sequence[str] = columns) -> str:
        return column_for(word, side, parameter=parameter)

    if "join_keys" in out and "right_keys" not in out:
        words = out["join_keys"]
        # One word can name two columns, as the recipient of aid and the debtor of a loan.
        apart = {word for word in words if column(word, "join_keys") not in other}
        if any(column(word, "join_keys") != column(word, "join_keys", other) for word in apart):
            out["right_keys"] = {word: word for word in words}
    for name in _LISTS:
        if name in out:
            out[name] = [column(word, name) for word in out[name]]
    if isinstance(on := out.get("on"), list):
        out["on"] = {word: word for word in on}
    for name in ("on", "denominator_by", "right_keys"):
        if name in out:
            out[name] = {
                column(left, name): column(right, name, other) for left, right in out[name].items()
            }
    for name in ("predicates", "leave_out"):
        if name in out:
            out[name] = [{**each, "column": column(each["column"], name)} for each in out[name]]
    return out


def bound(tree: Mapping[str, Any], frames: Sequence[Frame]) -> dict[str, Any]:
    """`tree` with each column named as `frames` have it, and each relative period in the overlay
    that the engine fills."""
    if "root" in tree:
        return dict(tree)
    first, *second = (_columns(child, frames) for child in tree["inputs"].values())
    verb = tree["op_spec"]["verb"]
    parameters = named(tree["op_spec"]["parameters"], first, second[0] if second else first)
    lift_relative_years(parameters, verb=Verb(verb))
    return {
        **tree,
        "op_spec": {"verb": verb, "parameters": parameters},
        "inputs": {slot: bound(child, frames) for slot, child in tree["inputs"].items()},
    }


def _columns(tree: Mapping[str, Any], frames: Sequence[Frame]) -> Sequence[str]:
    """The role columns of the read that the first input of each call leads to."""
    while "root" not in tree:
        tree = next(iter(tree["inputs"].values()))
    return role_columns(frames[tree["root"]])


@overload
def compute_plan[Known](
    plan: CalculationPlan,
    *,
    source: ReadSource[Known],
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    ledger: ByteLedger | None = ...,
    memberships: Memberships | None = ...,
    overlapping: frozenset[str] | None = ...,
    beside: int = ...,
) -> Computed[Known]: ...


@overload
def compute_plan[Known, T](
    plan: CalculationPlan,
    *,
    source: ReadSource[Known],
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    ledger: ByteLedger | None = ...,
    memberships: Memberships | None = ...,
    overlapping: frozenset[str] | None = ...,
    beside: int = ...,
    then: Callable[[Computed[Known]], T],
) -> T: ...


def compute_plan[Known](
    plan: CalculationPlan,
    *,
    source: ReadSource[Known],
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    ledger: ByteLedger | None = None,
    memberships: Memberships | None = None,
    overlapping: frozenset[str] | None = None,
    beside: int = 0,
    then: Callable[[Computed[Known]], object] | None = None,
) -> object:
    """Compute `plan` over `source` under a `permit` of its price, and store nothing. The price
    counts the `beside` bytes the caller has in memory. `then` runs on the result inside the permit, so
    that its frame is freed before the reservation ends.

    `memberships` gives the parties inside each group total, and `overlapping` the reporting
    organisations whose rows a value counts when it adds them.

    Raises:
        AnalysisRefused: The engine refuses a step.
        AnalysisTooLarge: The plan, or what it reads, is over `bounds` or the cap of `ledger`.
    """
    tree, reads = plan.numbered(max_nodes=bounds.max_nodes)
    resolved = [source.resolve_read(read) for read in reads]
    tree = with_left_out(tree, resolved, codes=source.code_index, rules=source.rules())
    tree, resolved = merged_roots(tree, resolved)
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    held = amount_rows(tree, located, memberships=memberships)
    price = run_price(tree, located, bounds=bounds, ledger=ledger, amount_rows=held, beside=beside)
    located = with_room(located, price, ledger=ledger)
    price = pricing.with_shares(price, sum(root.optional_bytes for root in located))
    with permit(price):
        frames = read_roots(located, source=source, cap=bounds.max_root_rows)
        if memberships is not None:
            memberships = replace(memberships, most_rows=most_amount_rows(frames, priced=held))
        computed = evaluated_frames(
            bound(tree, frames),
            located,
            frames,
            bounds=bounds,
            latest=False,
            codes=source.code_index,
            memberships=memberships,
            overlapping=overlapping,
            rules=source.rules(),
            is_ratio=source.is_ratio,
        )
        if then is None:
            return computed
        del frames
        result = then(computed)
        # Freed before `permit` is given back, which a `return` inside it would not do.
        del computed
    return result


__all__ = ["CalculationPlan", "Call", "Read", "ReadSource", "compute_plan", "named"]
