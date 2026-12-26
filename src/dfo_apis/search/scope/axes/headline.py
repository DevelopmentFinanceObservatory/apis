"""Whether an answer is the OECD's headline (`scope_conventions.OECD_HEADLINE`), read from the
identity it states.

The headline is a donor's total ODA, net flows to 2017 and grant equivalents from 2018. A donor
is a country, the EU Institutions, which are a member of the DAC, or a group of countries, whose
headline is the sum of its members' (`provider.counts_as_donor`). A multilateral organisation has
no headline of its own, since donors' totals already count what they pay into it."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    legacy_read_identity,
)
from dfo_apis.search.scope.axes.basis import (
    GRANT_EQUIVALENT_HEADLINE_FROM,
    HEADLINE_OPTION,
    basis_binding,
    convention,
    held_option,
    identity_part_shape,
    identity_window,
    window_class,
)
from dfo_apis.search.scope.axes.provider import counts_as_donor, total_counts_each
from dfo_apis.search.scope.composite import component_years, donor_years, table_document
from dfo_apis.search.scope.edits import ScopeTableError, apply_binding
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.search.scope.vocabulary import measure_basis_option_id
from dfo_data_tools.indexes.code_index.model.declarations import CONTAINING_TOTALS, DAC1
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    OECD_HEADLINE,
    MeasureBasis,
)


def is_headline(
    identity: BaseIdentity,
    *,
    facts: ScopeFacts,
    totals_left_out: bool,
    skips_empty_parties: bool = False,
) -> bool:
    """Whether `identity`, the one an answer states, is the OECD's headline: the headline line
    of donors alone, on the basis the convention gives the asked years, with every donor on it
    in each year the answer serves (`_all_on_basis`), one year for a `latest` window. An answer
    that names no provider lists each one, and without the groups' totals where
    `totals_left_out`. False where the years cannot be read. With
    `skips_empty_parties` a named party that is no donor and has no data in the asked years is
    left aside, since the answer shows none of it."""
    if identity_part_shape(identity, facts.index) not in (OECD_HEADLINE.shape, None):
        return False
    prop, code = OECD_HEADLINE.line
    lines = [
        slot.binding.ref
        for slot in legacy_read_identity(identity).slots
        if slot.property == prop and isinstance(slot.binding, IdentityBindingValue)
    ]
    asked = identity_window(identity)
    basis = convention(OECD_HEADLINE.shape, window_class(asked)).basis
    option = HEADLINE_OPTION if basis == "oecd_headline" else measure_basis_option_id(basis)
    if lines != [code] or held_option(identity) != option:
        return False
    net, grant_equivalents = (
        _years_on(identity, basis, facts=facts) for basis in ("net", "grant_equivalent")
    )
    if net is None or grant_equivalents is None:
        return False
    if asked == "latest":
        served = _latest_year(identity, facts=facts)
        net, grant_equivalents = _in_year(net, served), _in_year(grant_equivalents, served)
    providers = identity.entities.get("origin") or [
        party
        for party in {*net, *grant_equivalents}
        if not (totals_left_out and facts.index.party_kind_of(party, ()) == "total")
    ]
    if skips_empty_parties:
        providers = [
            party
            for party in providers
            if counts_as_donor(party, facts.index) or net.get(party) or grant_equivalents.get(party)
        ]
    return (
        bool(providers)
        and all(counts_as_donor(party, facts.index) for party in providers)
        and _all_on_basis(providers, net=net, grant_equivalents=grant_equivalents)
    )


def headline_providers(
    identity: BaseIdentity, *, facts: ScopeFacts, totals_left_out: bool
) -> tuple[str, ...]:
    """The providers whose headline answers in place of `identity`, which names a party with no
    headline of its own, such as a multilateral organisation: the donors named beside it that
    have one, in their order. Where none has, the DAC countries' total (`CONTAINING_TOTALS`),
    unless a donor named is outside it (`provider.total_counts_each`). Each is judged on the
    same dataset (`is_headline`). Empty where no such party is named or nothing is the
    headline."""
    named = identity.entities.get("origin") or []
    donors = [party for party in named if counts_as_donor(party, facts.index)]
    if len(donors) == len(named):
        return ()

    def held(providers: list[str]) -> bool:
        over = identity.model_copy(update={"entities": {**identity.entities, "origin": providers}})
        return is_headline(over, facts=facts, totals_left_out=totals_left_out)

    with_one = [donor for donor in donors if held([donor])]
    if with_one and held(with_one):
        return tuple(with_one)
    total = CONTAINING_TOTALS[DAC1, "origin"].total
    if with_one or not total_counts_each(total, donors, facts.index) or not held([total]):
        return ()
    return (total,)


def _all_on_basis(
    providers: Iterable[str],
    *,
    net: Mapping[str, frozenset[int]],
    grant_equivalents: Mapping[str, frozenset[int]],
) -> bool:
    """Whether each provider publishes grant equivalents in every year served from 2018 it
    publishes net flows in. A provider that does not has no headline in that year."""
    return all(
        year < GRANT_EQUIVALENT_HEADLINE_FROM or year in grant_equivalents.get(party, frozenset())
        for party in providers
        for year in net.get(party, frozenset())
    )


def _latest_year(identity: BaseIdentity, *, facts: ScopeFacts) -> int | None:
    """The one year a `latest` read of `identity` serves (`composite.component_years`)."""
    document = table_document(identity, facts.index)
    return None if document is None else component_years(document, facts=facts).latest


def _in_year(years: Mapping[str, frozenset[int]], year: int | None) -> Mapping[str, frozenset[int]]:
    """The providers of `years` with data in `year`, each with that year alone."""
    return {party: frozenset({year}) for party, held in years.items() if year in held}


def _years_on(
    identity: BaseIdentity, basis: MeasureBasis, *, facts: ScopeFacts
) -> Mapping[str, frozenset[int]] | None:
    """The asked years each provider of `identity` has data in on `basis`
    (`composite.donor_years`), None where the table publishes no such series."""
    bindings = [basis_binding(row) for row in BASIS_MEASURES]
    binding = next(
        bound for row, bound in zip(BASIS_MEASURES, bindings, strict=True) if row.basis == basis
    )
    try:
        switched = apply_binding(
            legacy_read_identity(identity),
            binding,
            bindings,
            identity_version=facts.identity_version,
        )
    except ScopeTableError:
        return None
    document = table_document(switched, facts.index)
    return None if document is None else donor_years(document, facts=facts)
