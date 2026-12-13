"""Decide whether an answer serves a bound unit for every resolved `StatVar`.

The single-shape path, the candidate path and the resubmit path share this gate. The
answer's read plan, narrowed to the elected units, is the record of what its preview reads
(`retrieval.read_plan`), so every route decides from the plan alone and does not make any fetch to
decide. A pair plan (`PairPlan`) confirms the variables of the observation groups it serves, and a
bulk read (`BulkPlan`) the members whose elected facet has a pair with data in their
years (`BulkPlan.member_years`).
The preview, when one is read, reports its omission and warning beside the verdict.
`bound_unit_gate_reason` is the verdict a fresh request and a resubmit both return.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence

from dfo_apis.search.models.terms.vocab import NoDataReason
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan, ReadPlan


@dataclasses.dataclass(frozen=True)
class UnitEvidence:
    """The statistical variables an answer's read plan serves under their elected units within its years.

    The evidence is internal and never reaches the wire.
    """

    confirmed: frozenset[str]

    def serves_any(self, served: Collection[str]) -> bool:
        """Whether any of the `served` statistical variables is confirmed."""
        return not self.confirmed.isdisjoint(served)


def _bulk_served(plan: BulkPlan) -> frozenset[str]:
    """The members whose pairs under the elected facet have an observation in their years
    (`BulkPlan.member_pairs`)."""
    return frozenset(
        sv
        for sv, c, (first, last) in plan.member_pairs()
        if c.pairs.n_with_data(first_year=first, last_year=last)
    )


def plan_unit_evidence(plan: ReadPlan | None) -> UnitEvidence:
    """The bound-unit evidence `plan`, narrowed to the elected units, gives.

    A bulk read confirms the members it serves (`_bulk_served`). A pair plan confirms
    the variables of the observation groups it serves (`PairPlan.served`), those whose group has a
    point in its years, the same predicate the bulk read applies per pair, and under
    `latest` those at their `StatVar`'s latest period, which every `StatVar` with data has.
    Either also confirms the statistical variables whose rows in its years a conversion left out: their unit contains
    data there, and the omission warning names the rows they lose. A pair plan omits
    only rows of the groups it serves (`ReadPlan.omitted`). A bulk plan records the members
    whose omitted rows fall in their years (`BulkPlan.omitted_served`). An answer
    without a plan confirms nothing.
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
    """The no-data reason a bound unit request answers over `plan`, or None when honoured.

    `served` are the statistical variables the unit decision serves (`unit_served`). A request with no
    probe entity cannot honour a unit filter, and otherwise at least one served `StatVar`
    needs evidence under its elected unit (`plan_unit_evidence`). A served `StatVar` without
    a point in the years still leaves the answer to the rest, as the mint names such a
    member and serves the others (`generation._GroupPlan.out_of_window_members`). Either
    failure answers ``facet_not_available``.
    """
    if not obs_entities or not plan_unit_evidence(plan).serves_any(served):
        return "facet_not_available"
    return None


def unit_served(elected: Mapping[str, object] | None, sv_dcids: Sequence[str]) -> Collection[str]:
    """The statistical variables a bound unit's decision serves: the keys of its selections
    (`convertibility.decide_spec_unit`), or with no decision `sv_dcids`, every resolved
    `StatVar`."""
    return list(elected) if elected is not None else sv_dcids
