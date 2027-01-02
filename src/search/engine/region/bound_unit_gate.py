"""Decide whether an answer serves a bound unit, from the read plan alone, so no route fetches to
decide it.

A fresh request and a resubmit return the same verdict (`bound_unit_gate_reason`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence

from dfo_apis.search.models.terms.vocab import NoDataReason
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan, ReadPlan


@dataclasses.dataclass(frozen=True)
class UnitEvidence:
    """The `StatVar`s an answer's read plan serves under their elected units within its years. Never
    on the wire.
    """

    confirmed: frozenset[str]

    def serves_any(self, served: Collection[str]) -> bool:
        return not self.confirmed.isdisjoint(served)


def _bulk_served(plan: BulkPlan) -> frozenset[str]:
    return frozenset(
        sv
        for sv, c, (first, last) in plan.member_pairs()
        if c.pairs.n_with_data(first_year=first, last_year=last)
    )


def plan_unit_evidence(plan: ReadPlan | None) -> UnitEvidence:
    """The bound-unit evidence `plan` gives, none without a plan.

    A `StatVar` whose rows a conversion left out also counts: its unit has data there, and the
    omission warning names the lost rows.
    """
    if plan is None:
        return UnitEvidence(confirmed=frozenset())
    if isinstance(plan, BulkPlan):
        return UnitEvidence(confirmed=_bulk_served(plan) | plan.omitted_served)
    omitted = frozenset(sv for sv, _role, _entity in plan.omitted)
    return UnitEvidence(confirmed=frozenset(s.stat_var for s in plan.served) | omitted)


def bound_unit_gate_reason(
    plan: ReadPlan | None,
    obs_entities: Mapping[str, Sequence[str]],
    served: Collection[str],
) -> NoDataReason | None:
    """`facet_not_available` when the request has no probe entity or no served `StatVar` has
    evidence under its elected unit, else None. One with no point in the years leaves the answer
    to the rest.
    """
    if not obs_entities or not plan_unit_evidence(plan).serves_any(served):
        return "facet_not_available"
    return None


def unit_served(elected: Mapping[str, object] | None, sv_dcids: Sequence[str]) -> Collection[str]:
    """The `StatVar`s a bound unit's decision serves, every resolved one without a decision."""
    return list(elected) if elected is not None else sv_dcids
