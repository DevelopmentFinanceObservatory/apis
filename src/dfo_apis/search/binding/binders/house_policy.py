"""House policies: conventions that choose among menu shapes a phrase leaves open.

A bare "GDP", "aid" or "ODA" measures several shapes that differ by convention alone. Policies run
in `POLICY_ORDER` over the survivors, narrowing only when some of a policy's domain fit. Convention
policies run first, so a dataset default never sets aside a shape a convention keeps.

Only shapes with every constraint the binder recognised on its pick are eligible, so a policy never
trades a named value for a convention. Ties go to election probability, else the pick, else rating,
then the lower menu index.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import attrgetter
from typing import Literal, get_args

from dfo_apis.search.binding.bind import stated_reading
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_part_datasets
from dfo_apis.search.models.spec.scope import Entry
from dfo_apis.search.reading.frame import Frame
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.scope.axes.basis import (
    GRANT_EQUIVALENT_HEADLINE_FROM,
    BasisElection,
    elect_part_basis,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.model.types import HouseDefaultCase
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

type PolicyName = Literal[
    "nominal_vs_va",
    "amount_vs_ge",
    "net_vs_gross",
    "commit_vs_disb",
    "declared_basis",
    "default_dataset",
    "data_at_places",
    "money_over_un_series",
]

POLICY_ORDER: tuple[PolicyName, ...] = (
    "nominal_vs_va",
    "amount_vs_ge",
    "net_vs_gross",
    "commit_vs_disb",
    "declared_basis",
    "default_dataset",
    "data_at_places",
    "money_over_un_series",
)

# The policies that read the words by convention. The others go by the part's situation.
CONVENTION_POLICIES: tuple[PolicyName, ...] = (
    "nominal_vs_va",
    "amount_vs_ge",
    "net_vs_gross",
    "commit_vs_disb",
    "declared_basis",
)

# Large enough to cover the gap when a money shape and a UN series both measure the phrase.
MEASURE_MARGIN = 0.05

GE_STARTS = GRANT_EQUIVALENT_HEADLINE_FROM

_AXIS_FACTS: Mapping[str, str] = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "qualifier",
}


def frame_stated_form(frame: Frame | None) -> str | None:
    """`None` when the frame states only the default form."""
    norm = frame.normalisation if frame is not None else None
    if norm is None or norm.form.stated_by == "default" or not norm.form.value:
        return None
    return norm.form.value[0]


@dataclass(frozen=True, slots=True)
class ShapeFacts:
    """`datasets` are those the part may answer from, in serving order. `available` is `None` when
    unknown or no place is named.
    """

    index: int
    population_type: str | None
    measured_property: str | None
    stat_type: str | None
    qualifier: str | None
    netting: tuple[str, ...] | None
    flow_types: tuple[str, ...] | None
    datasets: tuple[str, ...]
    available: bool | None
    measure: float | None = None


@dataclass(frozen=True, slots=True)
class Context:
    """What the part asks, as the policies read it.

    `pre_ge` is set when the window starts before `GE_STARTS` or names no start, but not for a
    latest-year ask. `undirected` leaves a non-sector part with no basis until election.
    """

    pre_ge: bool
    dataset_case: HouseDefaultCase | None
    wanted_dataset: str | None
    basis: BasisElection | None = None
    undirected: bool = False
    named_values: frozenset[str] = frozenset()
    states_form: bool = False


@dataclass(frozen=True, slots=True)
class PolicyPool:
    """`election` is per-index probability, `measures` a per-index score of fit with the phrase."""

    measuring: tuple[int, ...]
    election: Mapping[int, float] | None = None
    measures: Mapping[int, float] | None = None


@dataclass(frozen=True, slots=True)
class PolicyChoice:
    survivor: int
    fired: tuple[PolicyName, ...]
    dropped: frozenset[int]
    facts: tuple[ShapeFacts, ...]


def chooses_on(
    facts: Sequence[ShapeFacts],
    context: Context,
    axis: str,
    *,
    policies: Sequence[PolicyName] = POLICY_ORDER,
) -> bool:
    """Whether a policy run over `facts` alone reduces the values on `axis`."""
    read = attrgetter(_AXIS_FACTS[axis])
    held = {read(f) for f in facts}
    return len(held) > 1 and any(
        {read(f) for f in apply_policy(policy, facts, context)} != held for policy in policies
    )


def shape_facts(
    shapes: Sequence[ShapeDraft],
    availability: Sequence[bool | None],
    indices: Sequence[int],
    *,
    code_index: CodeIndex,
) -> tuple[ShapeFacts, ...]:
    """`availability` is empty when the part names no place."""
    return tuple(
        _facts(shapes[i], i, availability[i] if availability else None, code_index) for i in indices
    )


def _facts(
    shape: ShapeDraft, index: int, available: bool | None, code_index: CodeIndex
) -> ShapeFacts:
    stated = stated_reading(shape)
    taxonomy = shape.slot_taxonomy or {}
    return ShapeFacts(
        index=index,
        population_type=stated.population_type,
        measured_property=stated.measured_property,
        stat_type=stated.stat_type,
        qualifier=stated.qualifier,
        netting=slot_values(taxonomy, "nettingBasis"),
        flow_types=slot_values(taxonomy, "financialFlowType"),
        datasets=shape_part_datasets(shape, code_index),
        available=available,
    )


def slot_values(taxonomy: Mapping[str, list[str]], prop: str) -> tuple[str, ...] | None:
    return next((tuple(v) for k, v in taxonomy.items() if k.endswith(f":{prop}")), None)


def context_of(
    frame: Frame,
    admitted_qualifiers: Sequence[Sequence[QualifierMatch]],
    pool: Sequence[int],
    *,
    wanted_datasets: Mapping[HouseDefaultCase, str],
    case_systems: Mapping[str, HouseDefaultCase],
    pool_datasets: Sequence[str],
    basis_entries: Sequence[Entry] = (),
    undirected_axis: RoleAxis | None = None,
    named_values: Collection[str] = (),
    breakdown_systems: Collection[str] = (),
) -> Context:
    """The part's context over the pool before any policy narrows it.

    A code of a system declaring a kind of question settles the kind, else the places' directions
    do. `basis_entries` (explicit first) win over the convention.
    """
    window = frame.window.value
    if window == "all":
        pre_ge = True
    elif window == "latest":
        pre_ge = False
    else:
        pre_ge = window.start_year is None or window.start_year < GE_STARTS
    directions = frame.asked_directions(undirected_axis)
    matches = [
        match for i in pool for match in (admitted_qualifiers[i] if admitted_qualifiers else ())
    ]
    systems = {match.code_system for match in matches} | set(breakdown_systems)
    admitted = {case_systems[system] for system in systems if system in case_systems}
    case: HouseDefaultCase | None
    if admitted:
        case = next(c for c in get_args(HouseDefaultCase) if c in admitted)
    elif any(d in ("destination", "both", "undirected") for d in directions):
        case = "recipient"
    elif directions:
        case = "donor"
    else:
        case = None
    basis = elect_part_basis(
        datasets=pool_datasets,
        directions=directions,
        admitted_systems=systems,
        admitted_codes={match.code_dcid for match in matches},
        sector_systems=[system for system, kind in case_systems.items() if kind == "sector"],
        window=window,
        entries=basis_entries,
    )
    wanted = basis.convention.dataset if basis is not None else None
    return Context(
        pre_ge=pre_ge,
        dataset_case=case,
        wanted_dataset=wanted or (wanted_datasets.get(case) if case else None),
        basis=basis,
        undirected="undirected" in directions,
        named_values=frozenset(named_values),
        states_form=frame_stated_form(frame) is not None,
    )


def _nominal_output(shapes: Sequence[ShapeFacts], _ctx: Context) -> list[int]:
    if not any(s.measured_property == "valueAdded" for s in shapes):
        return []
    output = [
        s
        for s in shapes
        if s.population_type == "EconomicActivity" and s.measured_property == "amount"
    ]
    nominal = [s for s in output if s.qualifier == "Nominal"]
    return [s.index for s in (nominal if 0 < len(nominal) < len(output) else output)]


def _amount_or_ge(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    flows = [s for s in shapes if s.population_type == "FinancialFlow"]
    if ctx.basis is not None:
        measure = ctx.basis.measure.measured_property
    elif ctx.undirected and any(
        ctx.wanted_dataset in s.datasets
        for s in flows
        if s.measured_property in ("amount", "grantEquivalent")
    ):
        return []
    else:
        measure = "amount" if ctx.pre_ge else "grantEquivalent"
    return [s.index for s in flows if s.measured_property == measure]


def _netting(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    wanted = (ctx.basis.measure.netting_basis if ctx.basis is not None else None) or "Gross"
    return [s.index for s in shapes if s.netting is not None and wanted in s.netting]


def differ_on_basis(a: ShapeFacts, b: ShapeFacts) -> str | None:
    """The basis axis whose `prefer` ranks `a` against `b`, when they otherwise agree (ignoring data
    at places). Two values `prefer` lists are `amount_vs_ge`'s to choose.
    """
    measure_index = get_measure_index()
    for axis in measure_index.axes:
        field_name = _AXIS_FACTS.get(axis.axis)
        if axis.role != "basis" or field_name is None:
            continue
        values = {getattr(a, field_name), getattr(b, field_name)}
        declared = {row.dcid for row in measure_index.values if row.axis == axis.axis}
        if (
            len(values) == 2
            and values <= declared
            and not values <= set(axis.prefer)
            and replace(
                a,
                index=b.index,
                available=b.available,
                measure=b.measure,
                **{field_name: getattr(b, field_name)},
            )
            == b
        ):
            return axis.axis
    return None


def _declared_basis(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    measure_index = get_measure_index()
    prefer = {axis.axis: axis.prefer for axis in measure_index.axes}

    def rank(s: ShapeFacts, axis: str) -> int:
        value = getattr(s, _AXIS_FACTS[axis]) or ""
        if value in prefer[axis]:
            return 1
        return 0 if measure_index.canonical_reading(value) in ctx.named_values else 2

    def outranked(s: ShapeFacts) -> bool:
        return any(
            (axis := differ_on_basis(s, t)) is not None and rank(t, axis) < rank(s, axis)
            for t in shapes
        )

    return [s.index for s in shapes if not outranked(s)]


def default_dataset(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    """The shapes from the dataset the house rule names for the part."""
    if ctx.wanted_dataset is None:
        return []
    return [s.index for s in shapes if ctx.wanted_dataset in s.datasets]


def _disbursed(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    if ctx.basis is not None and ctx.basis.basis == "commitments":
        return [s.index for s in shapes if s.population_type == "FinancialObligation"]
    return [
        s.index
        for s in shapes
        if s.population_type == "FinancialFlow" and "Disbursement" in (s.flow_types or ())
    ]


def _with_data(shapes: Sequence[ShapeFacts], _ctx: Context) -> list[int]:
    return [s.index for s in shapes if s.available is True]


def _money_not_un(shapes: Sequence[ShapeFacts], ctx: Context) -> list[int]:
    everything = [s.index for s in shapes]
    # Scores ignore a share or ratio form, so they cannot tell a series with it from money without.
    if ctx.states_form:
        return everything
    money = [
        s.measure
        for s in shapes
        if _declared_money(s) and s.available is not False and s.measure is not None
    ]
    best = max(money, default=None)
    if best is None:
        return everything
    # Keeps a gap of exactly the margin inside despite float error.
    slack = MEASURE_MARGIN + 1e-9
    outmatched = [
        s.measure
        for s in shapes
        if _un_series(s) and s.measure is not None and best >= s.measure - slack
    ]
    if not outmatched:
        return everything
    floor = max(outmatched) - slack
    return [
        s.index
        for s in shapes
        if not (_un_series(s) and s.measure in outmatched)
        and (s.measure is None or s.measure >= floor)
    ]


def _output_or_value_added(s: ShapeFacts) -> bool:
    return (s.population_type, s.measured_property) == ("EconomicActivity", "amount") or (
        s.measured_property == "valueAdded"
    )


def _flow_amount_or_ge(s: ShapeFacts) -> bool:
    return s.population_type == "FinancialFlow" and s.measured_property in (
        "amount",
        "grantEquivalent",
    )


def _netted(s: ShapeFacts) -> bool:
    return s.netting is not None


def _flow_or_obligation(s: ShapeFacts) -> bool:
    return (s.population_type == "FinancialFlow" and s.flow_types is not None) or (
        s.population_type == "FinancialObligation"
    )


def _un_series(s: ShapeFacts) -> bool:
    return (s.population_type or "").startswith("undata/")


def _declared_money(s: ShapeFacts) -> bool:
    money = s.population_type in ("FinancialFlow", "FinancialObligation")
    return money and bool(s.datasets)


def _any_shape(_s: ShapeFacts) -> bool:
    return True


_POLICIES: Mapping[
    PolicyName,
    tuple[Callable[[ShapeFacts], bool], Callable[[Sequence[ShapeFacts], Context], list[int]]],
] = {
    "nominal_vs_va": (_output_or_value_added, _nominal_output),
    "amount_vs_ge": (_flow_amount_or_ge, _amount_or_ge),
    "net_vs_gross": (_netted, _netting),
    "commit_vs_disb": (_flow_or_obligation, _disbursed),
    "declared_basis": (_any_shape, _declared_basis),
    "default_dataset": (_any_shape, default_dataset),
    "data_at_places": (_any_shape, _with_data),
    "money_over_un_series": (_any_shape, _money_not_un),
}


def apply_policy(
    policy: PolicyName, candidates: Sequence[ShapeFacts], ctx: Context
) -> list[ShapeFacts]:
    """The candidates `policy` keeps: all outside its domain, and those in it that fit if any do."""
    if len(candidates) < 2:
        return list(candidates)
    in_domain, fits = _POLICIES[policy]
    domain = [s for s in candidates if in_domain(s)]
    fitting = set(fits(domain, ctx))
    if 0 < len(fitting) < len(domain):
        return [s for s in candidates if not in_domain(s) or s.index in fitting]
    return list(candidates)


def apply_house_policies(
    facts: Sequence[ShapeFacts],
    pool: PolicyPool,
    context: Context,
    *,
    chosen: int,
    ratings: Mapping[int, float] | None = None,
    holds: Mapping[int, bool] | None = None,
    reported: Collection[int] | None = None,
    policies: Sequence[PolicyName] = POLICY_ORDER,
) -> PolicyChoice:
    """The pool shape the policies and tie-break elect.

    `facts` must cover every pool shape and `chosen`. `holds=None` admits the whole pool, while a
    key absent from `holds` excludes the shape. `reported` limits the facts returned. Raises
    `ValueError` for missing facts.
    """
    if chosen not in pool.measuring:
        raise ValueError(f"chosen shape {chosen} is not in the pool {pool.measuring}")
    by_index = {f.index: f for f in facts}
    missing = [i for i in pool.measuring if i not in by_index]
    if missing:
        raise ValueError(f"no facts for pool shapes {missing}")
    pooled = tuple(by_index[i] for i in pool.measuring)
    if pool.measures is not None:
        pooled = tuple(replace(f, measure=pool.measures.get(f.index)) for f in pooled)

    candidates: Sequence[ShapeFacts] = [
        f for f in pooled if holds is None or f.index == chosen or holds.get(f.index, False)
    ]
    context = _servable(context, candidates)
    fired: list[PolicyName] = []
    for policy in policies:
        kept = apply_policy(policy, candidates, context)
        set_aside = {s.index for s in candidates} - {s.index for s in kept}
        if set_aside if reported is None else not set_aside.isdisjoint(reported):
            fired.append(policy)
        candidates = kept

    survivors = [s.index for s in candidates]
    return PolicyChoice(
        survivor=_tie_break(survivors, pool, chosen, ratings),
        fired=tuple(fired),
        dropped=frozenset(pool.measuring) - frozenset(survivors),
        facts=tuple(by_index[i] for i in pool.measuring if reported is None or i in reported),
    )


def _servable(context: Context, candidates: Sequence[ShapeFacts]) -> Context:
    """Fall back to the convention's basis when no candidate measures the one an entry asks for."""
    basis = context.basis
    if basis is None or basis.entry is None:
        return context
    if any(
        basis.measured_by(f.population_type, f.measured_property, f.netting) for f in candidates
    ):
        return context
    return replace(context, basis=basis.by_convention())


def _tie_break(
    survivors: Sequence[int],
    pool: PolicyPool,
    chosen: int,
    ratings: Mapping[int, float] | None,
) -> int:
    if pool.election is not None:
        election = pool.election
        return min(survivors, key=lambda i: (-election.get(i, 0.0), i))
    if chosen in survivors:
        return chosen
    rating = ratings or {}
    return min(survivors, key=lambda i: (-rating.get(i, 0.0), i))
