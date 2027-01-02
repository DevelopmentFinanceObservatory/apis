"""Whole totals: the published total of every party on one side of a flow.

The code index marks the classes of party a total covers in a dataset. A side reads as its whole
population where it binds one total covering the `official` class, or exactly a whole total set's
members, in every dataset answering, within the marker's years. A narrower total ("Private Donors,
Total") is just a named party.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, cast

from dfo_apis.search.binding.whole_reading import (
    WholeReading,
    YearsAsked,
    identity_years,
    total_label,
    whole_reading,
    whole_total_set_of,
)
from dfo_apis.search.families.values.bound_values import (
    served_members,
)
from dfo_apis.search.families.values.measure_election import (
    identity_dataset,
    identity_variables,
)
from dfo_apis.search.models.parts.departure import (
    role_ref,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import DATE_COVERAGE_PARTIAL, WHOLE_TOTAL_AVAILABLE
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityWindow,
)
from dfo_apis.search.models.terms.scope_window import first_read_year
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.parts.departures import (
    WHOLE_MEMBER_NOUNS,
    all_population_text,
    private_outside,
    whole_residual_text,
)
from dfo_data_tools.indexes.code_index.model.declarations import CONTAINING_TOTALS
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    RolePopulation,
    bilateral_side_total,
    reads_dac_recipient_list,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    POPULATION_CLASS,
    PartyClass,
    PartyRow,
)
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.materialise.vocabulary.named_members import newer_year_warning
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)
from search.engine.region.coverage_series import series_held

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.schema import YearHorizon
    from search.engine.region.result import RegionResult


def requested_years(date_request: DateRequest | None, *, horizon: YearHorizon) -> YearsAsked | None:
    """None unless the window states both ends. A trailing span asks for the years its newest year
    may lie in, starting no earlier than the first year read.
    """
    judged = None if date_request is None else date_request.judged
    window = None if judged is None else judged.window
    if window is None or window.start_year is None or window.end_year is None:
        return None
    assert date_request is not None
    trailing = date_request.trailing
    return YearsAsked(
        first=window.start_year,
        last=window.end_year,
        trailing=trailing,
        first_read=None if trailing is None else first_read_year(horizon),
    )


def containing_reading(dcid: str, *, datasets: Sequence[str]) -> WholeReading | None:
    """The side `dcid` represents when every one of `datasets` serves it as a containing total on
    one flow axis, covering no class. None otherwise.
    """
    row = get_index().parties.get(dcid)
    if row is None or not datasets:
        return None
    axes = {
        axis
        for (dataset, axis), held in CONTAINING_TOTALS.items()
        if dataset in datasets and held.total == dcid
    }
    if len(axes) != 1:
        return None
    (axis,) = axes
    if any(
        (held := CONTAINING_TOTALS.get((dataset, axis))) is None
        or held.total != dcid
        or not row.publishes(axis, (dataset,))
        for dataset in datasets
    ):
        return None
    membership = shared_membership_policy()
    return WholeReading(
        axis=axis,
        members=(dcid,),
        total=dcid,
        label=total_label(dcid),
        whole_of=(),
        group_id=row.totals if row.totals is not None and row.totals in membership else None,
    )


def containing_totals(axes: Collection[RoleAxis]) -> tuple[str, ...]:
    return tuple(
        sorted({held.total for (_, axis), held in CONTAINING_TOTALS.items() if axis in axes})
    )


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def with_containing_total(identity: BaseIdentity, *, coverage: CoverageIndex) -> BaseIdentity:
    """`identity` with its dataset's containing total bound on each open flow side where coverage
    has observations there.

    A fresh search binds it on a side the part totals, so this makes a no-op resubmit answer the
    same Spec.
    """
    dataset = identity_dataset(identity)
    if dataset is None:
        return identity
    open_roles = set(identity.open_roles or ())
    # Entity keys keep the caller's spelling (`creditor`), so read a side by its axis.
    bound: dict[RoleAxis, Collection[str]] = {
        axis: dcids
        for role, dcids in identity.entities.items()
        if (axis := role_key_axis(role)) is not None
    }
    unbound = {axis for axis in _FLOW_AXES if axis not in bound and axis not in open_roles}
    totals = {
        reading.axis: dcid
        for dcid in containing_totals(unbound)
        if (reading := containing_reading(dcid, datasets=(dataset,))) is not None
        and reading.axis in unbound
    }
    if not totals:
        return identity
    variables = served_members(identity)
    if not variables:
        return identity
    window = _identity_window(identity.requested_window)
    entities = dict(identity.entities)
    for axis, total in totals.items():
        if series_held(
            coverage, variables=variables, bound={**bound, axis: [total]}, window=window
        ):
            entities[axis] = [total]
    if entities == identity.entities:
        return identity
    return identity.model_copy(update={"entities": dict(sorted(entities.items()))})


def covers_unpublished(
    dcids: Collection[str], *, datasets: Sequence[str], variables: Collection[str] = ()
) -> bool:
    """Whether the population `dcids` names reads on `datasets` as its side left unnamed.

    True where none publishes any of them and every party there is of a class they cover elsewhere:
    the CRS publishes no recipients total, so "all recipients" is every recipient it has. A
    bilateral destinations total reads so only on datasets with the DAC recipient list. Private
    providers keep "official donors" from covering the CRS, unless every variable leaves them out.
    """
    index = get_index()
    rows = [index.parties.get(dcid) for dcid in dcids]
    if not datasets or not rows or any(row is None for row in rows):
        return False
    parties = cast(list[PartyRow], rows)
    axis = parties[0].sole_axis()
    if any(row.publishes(axis, datasets) for row in parties):
        return False
    if any(bilateral_side_total(row.dcid) for row in parties):
        return all(bilateral_side_total(row.dcid) for row in parties) and reads_dac_recipient_list(
            datasets
        )
    covers = {cls for row in parties for marker in row.whole for cls in marker.covers}
    classes = {
        cls
        for dataset in datasets
        for cls in side_classes(axis, datasets=(dataset,))
        if not (cls == "private" and axis == "origin" and official_variables(dataset, variables))
    }
    return bool(classes) and classes <= covers


def official_variables(dataset: str, variables: Collection[str]) -> bool:
    """Whether `dataset` publishes at least one of `variables` and every one it publishes leaves out
    the private providers.
    """
    index = get_index()
    held = [
        variable
        for variable in variables
        if (row := index.statvar_by_dcid(variable)) is not None and dataset in row.datasets
    ]
    return bool(held) and all((variable, dataset) in index.official_exclusions for variable in held)


def side_classes(axis: RoleAxis, *, datasets: Sequence[str]) -> tuple[PartyClass, ...]:
    by_side = get_index().side_classes
    return tuple(sorted({cls for dataset in datasets for cls in by_side.get((axis, dataset), ())}))


def whole_total_unpublished_facts(
    spec: Spec, whole_named: Mapping[str, tuple[str, ...]]
) -> list[DepartureFact]:
    """`whole_total_unpublished` for each named whole population whose side `spec` leaves unnamed
    because its dataset publishes no total of it. A resubmit has no words, so states none.
    """
    identity = spec.definition.identity
    read = identity_variables(identity)
    if read is None:
        return []
    dataset, variables = read
    bound = {
        axis for role, dcids in identity.entities.items() if dcids and (axis := role_key_axis(role))
    }
    shown = next(
        (source.label for source in spec.resolved.trace.resolved_sources if source.ref == dataset),
        dataset,
    )
    parties = get_index().parties
    facts: list[DepartureFact] = []
    for text, dcids in whole_named.items():
        axis = parties[dcids[0]].sole_axis()
        official = axis == "origin" and official_variables(dataset, variables)
        if axis in bound or not covers_unpublished(dcids, datasets=(dataset,), variables=variables):
            continue
        facts.append(
            DepartureFact(
                code="whole_total_unpublished",
                binding_ref=role_ref(axis),
                asked=text,
                shown=shown,
                over=axis,
                whole_of=tuple(
                    cls
                    for cls in side_classes(axis, datasets=(dataset,))
                    if not (cls == "private" and official)
                ),
            )
        )
    return facts


def withheld_donors(spec: Spec, coverage: CoverageIndex) -> frozenset[str]:
    """Providers left out because the variables count official finance alone."""
    read = identity_variables(spec.definition.identity)
    if read is None:
        return frozenset()
    dataset, variables = read
    provenances = get_index().provenances_of(dataset)
    return frozenset(
        donor for variable in variables for donor in coverage.withheld_donors(variable, provenances)
    )


def official_donors_facts(
    spec: Spec, *, withheld: Collection[str], whole_named: Mapping[str, tuple[str, ...]]
) -> list[DepartureFact]:
    """`official_donors_read` for a provider side read as official providers alone.

    A side binding no provider, or a named population, states it only where `withheld` is not empty.
    A named excluded provider states it even with no rows, since private providers report no ODA.
    """
    withheld = frozenset(withheld)
    identity = spec.definition.identity
    read = identity_variables(identity)
    if read is None:
        return []
    dataset, variables = read
    index = get_index()
    excluded = {
        donor
        for variable in variables
        for donor in index.official_exclusions.get((variable, dataset), ())
    }
    shown = next(
        (source.label for source in spec.resolved.trace.resolved_sources if source.ref == dataset),
        index.datasets[dataset].label if dataset in index.datasets else dataset,
    )
    totals = sorted(
        dcid
        for dcid in withheld
        if (party := index.parties.get(dcid)) is not None and party.kind_in(dataset) == "total"
    )
    bound = [
        dcid
        for role, dcids in identity.entities.items()
        if role_key_axis(role) == "origin"
        for dcid in dcids
    ]

    def fact(*, asked: str | None, totalled: bool, named: bool = False) -> DepartureFact:
        return DepartureFact(
            code="official_donors_read",
            binding_ref=role_ref("origin"),
            asked=asked,
            shown=shown,
            over="origin",
            group_size=len(withheld) - len(totals) or None,
            group_dcid=totals[0] if totals else None,
            totalled=totalled,
            named=named,
        )

    totalled = "origin" not in (identity.open_roles or ())
    group = (spec.resolved.entity_groups or {}).get("origin")
    read_whole = group is not None and bool(group.whole_of)
    facts: list[DepartureFact] = []
    if withheld:
        if not bound or read_whole:
            facts.append(fact(asked=None, totalled=totalled))
        for text, dcids in whole_named.items():
            if excluded.intersection(dcids) and index.parties[dcids[0]].sole_axis() == "origin":
                facts.append(fact(asked=text, totalled=totalled))
    for dcid in bound:
        if dcid in excluded:
            party = index.parties.get(dcid)
            label = party.label if party is not None and party.label else dcid
            facts.append(fact(asked=label, totalled=False, named=True))
    return facts


def stating_wholes[R: RegionResult](
    result: R, coverage: CoverageIndex, whole_named: Mapping[str, tuple[str, ...]]
) -> R:
    """`result` with the unpublished whole and official donors facts of each Spec, its alternate and
    its flagged match, by `spec_id`.
    """
    shown = (
        *result.specs,
        *([result.alternate_match] if result.alternate_match else []),
        *(result.flagged_match or ()),
    )
    withheld = {spec.spec_id: found for spec in shown if (found := withheld_donors(spec, coverage))}
    facts = {
        spec.spec_id: tuple(found)
        for spec in shown
        if (
            found := [
                *whole_total_unpublished_facts(spec, whole_named),
                *official_donors_facts(
                    spec, withheld=withheld.get(spec.spec_id, ()), whole_named=whole_named
                ),
            ]
        )
    }
    if not facts and not withheld:
        return result
    return dataclasses.replace(
        result,
        unpublished_whole_facts={
            **result.unpublished_whole_facts,
            **{
                spec_id: (*result.unpublished_whole_facts.get(spec_id, ()), *found)
                for spec_id, found in facts.items()
            },
        },
        withheld_donors={**result.withheld_donors, **withheld},
    )


def named_whole(text: str, resolved: str | None) -> tuple[str, ...] | None:
    """The parties a text names as a whole population, else None.

    A whole total set by its phrase ("all donors" is official and private), else one resolved party
    that covers `official` or totals the bilateral destinations. "private donors" names a party.
    """
    index = get_index()
    if (whole_set := index.whole_set(text)) is not None:
        return whole_set.members
    party = None if resolved is None else index.parties.get(resolved)
    if party is None:
        return None
    if bilateral_side_total(party.dcid) or any(
        POPULATION_CLASS in marker.covers for marker in party.whole
    ):
        return (party.dcid,)
    return None


def named_whole_label(dcids: Collection[str]) -> str | None:
    """None when `dcids` are neither one party nor a set's members."""
    index = get_index()
    members = frozenset(dcids)
    if len(members) > 1:
        whole_set = whole_total_set_of(members)
        return None if whole_set is None else whole_set.phrase
    party = index.parties.get(next(iter(members))) if members else None
    return None if party is None else party.label or party.dcid


def population_totals(axes: Collection[RoleAxis]) -> tuple[str, ...]:
    """The parties marked as covering `official` on one of `axes`."""
    by_axis = get_index().population_totals_by_axis
    return tuple(sorted(dcid for axis in set(axes) for dcid in by_axis.get(axis, ())))


def whole_total_warnings(
    spec: Spec,
    *,
    identity: BaseIdentity,
    populations: Mapping[str, RolePopulation] | None,
    coverage: CoverageIndex,
) -> list[Warning]:
    """`whole_total_available` for each flow side `spec` lists member by member where its dataset
    publishes the side's total and coverage has it.

    A composite is read by its table identity. The variables checked are among those binding repair
    asks of, so the warning names no total binding would not serve. A side open within a population
    is offered that population's total, since the side's whole totals count destinations outside it.
    None is offered where the other side is read whole, as sources publish no figure between two
    whole totals.
    """
    dataset = identity_dataset(identity)
    groups = spec.resolved.entity_groups or {}
    if dataset is None or any(group.whole_of for group in groups.values()):
        return []
    years = identity_years(identity.requested_window)
    variables = [member.ref.ref for member in spec.resolved.members]
    window = _identity_window(identity.requested_window)
    bound: dict[RoleAxis, Collection[str]] = {
        axis: dcids
        for role, dcids in identity.entities.items()
        if (axis := role_key_axis(role)) is not None
    }

    def served(reading: WholeReading) -> bool:
        held = series_held(
            coverage,
            variables=variables,
            bound={**bound, reading.axis: reading.members},
            window=window,
        )
        return held is True

    datasets = (dataset,)
    within = {
        axis: population
        for key, population in (populations or {}).items()
        if (axis := role_key_axis(key)) is not None
    }

    def readings_of(axis: RoleAxis) -> list[WholeReading]:
        if (population := within.get(axis)) is not None:
            return [_population_reading(axis, population)]
        return [
            reading
            for dcid in population_totals((axis,))
            if (reading := whole_reading((dcid,), datasets=datasets, years=years)) is not None
        ]

    readings = [
        reading
        for fact in spec.resolved.role_axis_facts or ()
        for reading in readings_of(fact.role)
        if served(reading)
    ]
    return [
        Warning(
            code=WHOLE_TOTAL_AVAILABLE,
            severity="info",
            message=(
                _population_message(reading, within[reading.axis])
                if reading.axis in within
                else _available_message(reading, dataset=dataset)
            ),
            spec_id=spec.spec_id,
            params={
                "total": reading.members[0],
                "total_label": reading.label,
                "whole_of": ",".join(reading.whole_of),
            },
        )
        for reading in readings
    ]


def newer_year_warnings(spec: Spec) -> list[Warning]:
    shared = spec.resolved.shared_year
    if shared is None or shared.newer is None:
        return []
    names = {entity.ref: {"label": entity.label or entity.ref} for entity in spec.resolved.entities}
    stated = newer_year_warning(str(shared.year), *shared.newer, fields=names)
    return [
        Warning(
            code=DATE_COVERAGE_PARTIAL,
            severity="warn",
            message=cast(str, stated["detail"]),
            spec_id=spec.spec_id,
        )
    ]


def _population_reading(axis: RoleAxis, population: RolePopulation) -> WholeReading:
    return WholeReading(
        axis=axis,
        members=(population.total,),
        total=population.total,
        label=total_label(population.total),
        whole_of=(),
    )


def _population_message(reading: WholeReading, population: RolePopulation) -> str:
    return (
        f"The source also publishes a total for {population.source.rebound_words}, "
        f'"{reading.label}".'
    )


def _identity_window(window: IdentityWindow) -> TimeWindow | None:
    """None for every year or the latest."""
    if window.kind != "range":
        return None
    return TimeWindow(
        start_year=window.start_year, end_year=window.end_year, include=window.include
    )


def _available_message(reading: WholeReading, *, dataset: str) -> str:
    """A provider total without private providers says the listed providers include them where the
    dataset publishes any.
    """
    noun = WHOLE_MEMBER_NOUNS.get(reading.axis, "member")
    population = all_population_text(reading.axis, reading.whole_of)
    holds = whole_residual_text(reading.whole_of)
    side = side_classes(reading.axis, datasets=(dataset,))
    private = private_outside(reading.axis, reading.whole_of, side)
    including = ", which include private donors," if private else ""
    return (
        f'The source also publishes a total for {population}, "{reading.label}"{holds}. '
        f"Adding up the listed {noun}s{including} gives a different figure."
    )
