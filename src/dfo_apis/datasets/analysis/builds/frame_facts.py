"""What is known of a frame of a calculation beyond its cells, carried from step to step.

The engine carries a `FrameFacts` beside each frame (`policy.Rules.after`). That of an input is what
its version stores (`of_version`). Each step makes its own from those of the frames it reads
(`after`), and the value after the last step is what the build stores (`variables`, and
`price_basis.stored_amounts` of `stored_prices`). So no step, later build or reader reads the
calculations under a version again.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from functools import reduce
from operator import or_
from typing import Any

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.price_basis import NativePrices, read_amounts
from dfo_apis.stores.database.stored_facts import Kind, VariableFacts, build_facts
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount

_SOURCE = None
"""The key in `FrameFacts.kinds` of every variable that no step names: those of a base version."""

_WRITING = frozenset({Verb.COMPARE, Verb.SUM_OF, Verb.SHARE_OF, Verb.QUOTIENT_OF})


@dataclass(frozen=True, kw_only=True)
class FrameFacts:
    """What is known of a frame. `prices` is what is known of the native units of money of every
    input under it, and `shared` that a step of this run divides by a whole, whose per cent is no
    native unit. `written` has the amount that the values of each variable are that a step wrote,
    and `kinds` the kind of the values of each variable."""

    prices: NativePrices
    shared: bool = False
    written: Mapping[str, SeriesAmount] = field(default_factory=dict)
    kinds: Mapping[str | None, Kind | None] = field(default_factory=dict)

    @property
    def native(self) -> NativePrices:
        """`prices` as a step of this run compares the units of the frame by them."""
        return replace(self.prices, in_percent=False) if self.shared else self.prices

    @property
    def stored_prices(self) -> NativePrices:
        """`prices` as the version of the frame stores them. The per cent of a share is no native
        unit, whichever run divided."""
        shared = "share" in self.prices.not_amounts
        return replace(self.prices, in_percent=self.prices.in_percent and not shared)

    def variables(
        self, refs: Collection[str], *, steps: Mapping[str, str]
    ) -> dict[str, VariableFacts]:
        """What a version stores of `refs`, the variables of its rows, where `steps` has the step
        that wrote each."""
        return {
            ref: VariableFacts(
                step=steps.get(ref),
                kind=self.kinds.get(ref, self.kinds.get(_SOURCE)),
                amount=self.written.get(ref),
            )
            for ref in sorted(refs)
        }


def of_version(version: Version) -> FrameFacts:
    """What `version` states of its rows. A calculation read as one total has its rows under its
    dataset."""
    stored = build_facts(version.facts)
    prices = read_amounts(stored.amounts, dataset_id=version.dataset_id)
    if not version.inputs:
        return FrameFacts(prices=prices, kinds={_SOURCE: None})
    kinds = {ref: each.kind for ref, each in stored.variables.items()}
    every = set(kinds.values())
    return FrameFacts(
        prices=prices,
        written=stored.written_amounts | _amount_of(prices, version.dataset_id),
        kinds={**kinds, version.dataset_id: every.pop() if len(every) == 1 else None},
    )


def holds_positions(version: Version | None) -> bool:
    """Whether every value of `version` is a position in a ranking, 1 being first. Nothing in a row
    says it: a position has no unit, and neither has a ratio."""
    if version is None or not version.inputs:
        return False
    kinds = {each.kind for each in build_facts(version.facts).variables.values()}
    return kinds == {"position"}


def after(op_spec: Any, inputs: Collection[FrameFacts], *, name: str) -> FrameFacts:
    """What is known of the result of `op_spec`, whose id is `name`, from that of its `inputs`."""
    verb = op_spec.verb
    prices = reduce(or_, (each.prices for each in inputs))
    if (gives := _not_amounts(op_spec)) is not None:
        prices = replace(prices, not_amounts=prices.not_amounts | {gives})
    found = FrameFacts(
        prices=replace(prices, stated=None),
        shared=verb == Verb.SHARE_OF or any(each.shared for each in inputs),
    )
    name = bare_dcid(name)
    written = reduce(or_, (dict(each.written) for each in inputs))
    kinds = reduce(_beside, (each.kinds for each in inputs))
    amount = _amount_of(found.native, name)
    if gives == "position":
        kinds = dict.fromkeys(kinds, "position")
    elif gives is not None:
        kinds = dict.fromkeys(kinds, "ratio")
    elif verb in (Verb.GROWTH, Verb.RANK):
        # The change in a position is none, and the amounts of a rank are no positions.
        kinds = {ref: None if kind == "position" else kind for ref, kind in kinds.items()}
    if verb in _WRITING:
        every = set(kinds.values())
        one = every.pop() if len(every) == 1 else None
        if one is None and amount and not found.prices.not_amounts:
            one = "amount"
        kinds = {name: None if one == "position" else one}
    return replace(found, written=written | amount, kinds=kinds)


def _amount_of(prices: NativePrices, ref: str) -> dict[str, SeriesAmount]:
    """The amount that the values of `ref`, computed from amounts at `prices`, are, by it. Empty for
    amounts of several kinds, or of a kind not known."""
    return {} if (amount := prices.declared) is None else {ref: amount}


def _not_amounts(op_spec: Any) -> str | None:
    """What `op_spec` gives where its values are other than amounts of what its inputs are amounts
    of (`NativePrices.not_amounts`)."""
    match op_spec.verb:
        case Verb.SHARE_OF:
            return "share"
        case Verb.QUOTIENT_OF:
            return "quotient"
        case Verb.GROWTH if op_spec.change != "absolute":
            return "change"
        case Verb.RANK if op_spec.per_period and op_spec.limit is None:
            return "position"
    return None


def _beside(
    one: Mapping[str | None, Kind | None], other: Mapping[str | None, Kind | None]
) -> dict[str | None, Kind | None]:
    """The kinds of the rows of two frames together, `None` for a variable of two kinds."""

    def in_both(ref: str | None) -> Kind | None:
        found = {
            side.get(ref, side.get(_SOURCE)) for side in (one, other) if ref in side or None in side
        }
        return found.pop() if len(found) == 1 else None

    return {ref: in_both(ref) for ref in {**one, **other}}


__all__ = ["FrameFacts", "after", "holds_positions", "of_version"]
