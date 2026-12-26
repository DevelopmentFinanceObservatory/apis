"""Whole totals: the published total of every party on one side of a flow.

The code index marks a total as whole in a dataset where it has every party of some classes
on its one axis (`dfo_data_tools.indexes.code_index.model.types.WholeMarker.covers`): `"Official Donors, Total"`
(`DACOfficialDonors`) covers every `official` provider in DAC2a and DAC2b, and "All Recipients,
Total" (`DACAllRecipients`) every `official` and `residual` recipient in DAC2a from 1984. It
also names unions of whole totals read as one population (`dfo_data_tools.indexes.code_index.model.types.WholeTotalSet`):
`"all donors including private"` is the official providers' total and the private providers'.

A side reads as its whole population (`retrieval.whole_reading.whole_reading`) where it binds
exactly one whole total whose marker covers the `official` class, or exactly the members of one
whole total set, in every dataset the answer is read from, within the marker's years. A total of a narrower population,
`"Private Donors, Total"` alone, is a party the request names and no whole population. Search
binds such a reading on a side the part totals (`place_roles.whole_total_candidates`), reads
a side a text names as a whole population where it applies (`place_roles.bind_place_roles`),
and reads that side as unnamed on a dataset that publishes no total of a population covering
it (`covers_unpublished`). A Spec includes the reading on `resolved.entity_groups`
(`EntityGroup.whole_of`), read from its identity (`whole_reading.whole_groups_over_identity`)
on the roles the request named or was offered a whole population on, and on a resubmit
also on the roles it posts no group on, so a span counted back from now, whose years settle
only once its observations are read, labels each side over the years it settled on. An answer that
lists a side member by member where its dataset publishes such a total states the total
beside the members in a `whole_total_available` warning (`whole_total_warnings`).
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
    """The years a part asks for, `None` unless its window states both ends. A span counted
    back from now asks for the years its newest year may lie in
    (`dates.DateRequest.judged`), short of a stale newest year, which departs, and its
    range starts no earlier than the first year a read over `horizon` lists
    (`scope_window.first_read_year`)."""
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
    """The side `dcid` represents when every one of `datasets` serves it as the containing total of
    one flow axis (`dfo_data_tools.indexes.code_index.model.declarations.CONTAINING_TOTALS`) and the code index publishes
    it on that axis in each of them (`PartyRow.publishes`), or `None`. The reading names
    the registry group represented by the total (`PartyRow.totals`) where the membership policy lists
    that group, and covers no class."""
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
    """The containing totals some dataset serves on one of `axes`, by dcid
    (`dfo_data_tools.indexes.code_index.model.declarations.CONTAINING_TOTALS`)."""
    return tuple(
        sorted({held.total for (_, axis), held in CONTAINING_TOTALS.items() if axis in axes})
    )


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def with_containing_total(identity: BaseIdentity, *, coverage: CoverageIndex) -> BaseIdentity:
    """`identity` with the containing total of its dataset (`containing_reading`) bound on
    each flow side the identity leaves open, binding no entity there and not asking for every
    member (`BaseIdentity.open_roles`), where `coverage` has observations for the variables the
    identity serves (`bound_values.served_members`) at the total beside its other places. A
    resubmit reads its posted identity so (`entry.dataset_resubmit`), as a fresh search binds
    the total on a side the part totals (`place_roles.whole_total_candidates`), so a no-op
    resubmit of a fresh answer answers the same Spec. Any other identity is returned as it
    is."""
    dataset = identity_dataset(identity)
    if dataset is None:
        return identity
    open_roles = set(identity.open_roles or ())
    # Entity keys keep the caller's spelling (`creditor`), so a side is read by its axis.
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
    """Whether the whole population `dcids` names reads, on a shape answered from
    `datasets`, as its side left unnamed: none of `datasets` publishes any of its parties on
    its side (`PartyRow.publishes`), with a whole marker or without one, those datasets have some
    party on its side, and every one, totals aside, is of a class its markers elsewhere say
    it covers. The CRS publishes no total of its recipients and has `official` and
    `residual` ones, so "all recipients" (`DACAllRecipients`, `official` and `residual`)
    reads as every recipient it includes. DAC2b publishes `DACAllRecipients` with no marker, so
    there it binds as a named party and reads as no whole population. The CRS includes private
    providers beside official ones, so `"official donors"` (`DACOfficialDonors`, `official` alone)
    never reads as every provider it includes; DAC1 covers official providers alone, so there it does.

    A total of the bilateral destinations (`scope_conventions.bilateral_side_total`,
    "Developing Countries, Total") has no marker: it reads so where the datasets are
    declared to have the DAC's recipient list (`scope_conventions.reads_dac_recipient_list`),
    as the CRS is. DAC1 and the World Bank's debt statistics are not, so there it binds as a
    named party.

    A dataset each of whose `variables` leaves its private providers out (`official_variables`),
    as the CRS's ODA flows do, has no private class on its provider side, so there `"official
    donors"` reads as every provider it includes, the same sum as a side no text names."""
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
    """Whether every one of `variables` that `dataset` publishes, at least one, leaves out
    the private providers `dataset` publishes, since it counts official finance alone there
    (`CodeIndex.official_exclusions`)."""
    index = get_index()
    held = [
        variable
        for variable in variables
        if (row := index.statvar_by_dcid(variable)) is not None and dataset in row.datasets
    ]
    return bool(held) and all((variable, dataset) in index.official_exclusions for variable in held)


def side_classes(axis: RoleAxis, *, datasets: Sequence[str]) -> tuple[PartyClass, ...]:
    """The classes of party, totals aside, that `datasets` contain on `axis`, sorted
    (`CodeIndex.side_classes`)."""
    by_side = get_index().side_classes
    return tuple(sorted({cls for dataset in datasets for cls in by_side.get((axis, dataset), ())}))


def whole_total_unpublished_facts(
    spec: Spec, whole_named: Mapping[str, tuple[str, ...]]
) -> list[DepartureFact]:
    """`whole_total_unpublished` for each whole population a text of the part names
    (`whole_named`, each text with the dcids it names) whose side `spec`'s identity leaves
    unnamed because the dataset elected for it publishes no total of the population and
    has no party outside it there (`covers_unpublished`). `asked` is the text, `shown`
    the dataset's name, `over` the side and `whole_of` the classes of party the dataset contains
    there (`side_classes`), less the private providers where its variables count official
    finance alone (`official_variables`). A door that has no words of the request (a resubmit) names no
    population, so it states none."""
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
    """The providers whose rows of `spec`'s variables, under the member provenances of the dataset
    elected for its identity (`measure_election.identity_variables`), the coverage build left out, since those variables
    count official finance alone there (`CoverageIndex.withheld_donors`). Empty where it left
    none out, as on the CRS's ODA flows, where no private provider reports."""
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
    """`official_donors_read` for `spec`, whose dataset left out `withheld`, the providers whose
    rows of its variables the coverage build dropped (`withheld_donors`): ODA counts official
    finance, so a provider side reads the official providers alone. A side that binds no provider and
    a named population depart only where `withheld` is not empty. A named excluded provider
    departs whether or not the coverage had rows of it, since private providers report no ODA.

    - A provider side that binds no provider, open or left unnamed, or that reads a whole total
      (`EntityGroup.whole_of`), states it with no `asked`: `totalled` where the side is not
      open and sums them.
    - Each whole population a text of the part names (`whole_named`) containing a party the
      variables exclude (`CodeIndex.official_exclusions`) states it with the text as `asked`:
      `"all donors"` reads `DACOfficialDonors`.
    - Each excluded provider the side names states it with its label as `asked` and `named`
      set: the measure has no data for it.

    `shown` is the dataset's name, `group_size` the withheld providers other than totals and
    `group_dcid` the withheld total, `None` where none is."""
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
    """`result` with, for each of its Specs, each named whole population (`whole_named`)
    whose side the Spec's dataset publishes no total of and reads as unnamed
    (`whole_total_unpublished_facts`), and the provider side its dataset reads as its official
    providers (`official_donors_facts`), added by `spec_id`
    (`RegionResult.unpublished_whole_facts`), and so for the alternate a no-data answer
    shows in its place (`RegionResult.alternate_match`) and the match it flags. The providers
    each Spec's dataset leaves out (`withheld_donors`, read from `coverage`) are kept by
    `spec_id` (`RegionResult.withheld_donors`). A rebuilt part names no population here: its
    question record restores them (`asked.restored_question`)."""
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
    """The parties a text of the part names as a whole population, `None` when it names
    none: the members of the whole total set whose phrase it is, else the one party it
    resolved to (`resolved`) when some dataset marks that party as covering the `official`
    class or it is a total of the bilateral destinations
    (`scope_conventions.bilateral_side_total`). `"All donors"` is a phrase of the official and
    private providers' set. `"official donors"` resolves to `DACOfficialDonors`. `"developing
    countries"` resolves to `DACDevelopingCountries`; `"private donors"` resolves to
    `DACPrivateDonors`, which covers private providers alone, and names a party, not a
    population."""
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
    """The label a side that reads `dcids` whole includes (`WholeReading.label`): the phrase
    of the whole total set they are the members of, else the one party's label. `None` when
    they are neither one party nor one set's members."""
    index = get_index()
    members = frozenset(dcids)
    if len(members) > 1:
        whole_set = whole_total_set_of(members)
        return None if whole_set is None else whole_set.phrase
    party = index.parties.get(next(iter(members))) if members else None
    return None if party is None else party.label or party.dcid


def population_totals(axes: Collection[RoleAxis]) -> tuple[str, ...]:
    """The parties some dataset marks as covering the `official` class on one of `axes`, by
    dcid: the totals a side the part totals can bind (`place_roles.totalled_axes`)."""
    by_axis = get_index().population_totals_by_axis
    return tuple(sorted(dcid for axis in set(axes) for dcid in by_axis.get(axis, ())))


def whole_total_warnings(
    spec: Spec,
    *,
    identity: BaseIdentity,
    populations: Mapping[str, RolePopulation] | None,
    coverage: CoverageIndex,
) -> list[Warning]:
    """`whole_total_available` for each flow side `spec` lists member by member, opened by
        `open_roles` or defaulted (`ResolvedSpec.role_axis_facts`), where the dataset elected
        for `identity`, the identity `spec`'s rows were read for (`measure_election.identity_dataset`),
        publishes the total of that side's whole population over the identity's requested years
        (`whole_reading`) and `coverage` has observations for the Spec's variables at that total
        beside the places its other side binds (`coverage_series.series_held`). A Spec minted as
        a composite states the composite's identity, and its rows were read for the composite's
        table identity (`state.MintedComposite.read`), whose dataset and places these read. Those variables are among the ones binding
        repair asks of the total (`place_roles.holds_whole_total`), so the warning names no
        total binding would not serve. The warning names the total in `params`, so a caller
        that sums the members sees the published figure first, and is stamped with `spec`'s
        id: it applies to that reading alone, in a candidate set as in a definite answer.

        A side the answer reads open within a population (`populations`, the roles a composite
    binds to one, `ResubmitIdentityPayload.populations`) is offered that population's
        total (`RolePopulation.total`, "Developing Countries, Total" for DAC2a's bilateral side)
        in place of the side's whole totals, since those count destinations off the population
        ("All Recipients, Total" counts the agencies too) (`_population_reading`).

        An answer that reads the other side whole states none: the source publishes no figure
            between two whole totals (`"Official Donors, Total"` to `"All Recipients, Total"`), so no
        published total stands beside the members' sum."""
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
    """The `date_coverage_partial` warning of an answer whose latest year is older than one that some
    of its named places lack (`ResolvedSpec.shared_year`), in the sentence its dataset states."""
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
    """The total of `population`, the side an answer reads open within it, as the reading a
    `whole_total_available` warning names: the dataset's published total of that side
    (`RolePopulation.total`), labelled as the code index labels it, covering no class."""
    return WholeReading(
        axis=axis,
        members=(population.total,),
        total=population.total,
        label=total_label(population.total),
        whole_of=(),
    )


def _population_message(reading: WholeReading, population: RolePopulation) -> str:
    """The `whole_total_available` message for a side read open within `population`: the
    total of the side it names."""
    return (
        f"The source also publishes a total for {population.source.rebound_words}, "
        f'"{reading.label}".'
    )


def _identity_window(window: IdentityWindow) -> TimeWindow | None:
    """The years an identity's window asks for, `None` for every year or the latest."""
    if window.kind != "range":
        return None
    return TimeWindow(
        start_year=window.start_year, end_year=window.end_year, include=window.include
    )


def _available_message(reading: WholeReading, *, dataset: str) -> str:
    """The `whole_total_available` message for a side whose dataset publishes `reading`:
    what the total represents, and that adding up the listed members gives another figure. A
    provider total that has no private provider says the listed providers include them where
    `dataset` publishes private providers on that side."""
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
