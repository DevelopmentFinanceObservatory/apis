"""A composite Search answer states the rows its Datasets mint writes: `composite_download`,
counted in memory from the coverage snapshot, equals the minted frame's `coverage.rows`,
`series_count` and years for each declared composite.

Each case mints over the fixture index's members with SDMX rows written for these tests, as
`test_mint_composite` does, and counts the same rows from the coverage snapshot that serves
them."""

from __future__ import annotations

import contextvars
from collections.abc import Mapping, Sequence

import pytest

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.statvar import ResolvedStatVars
from dfo_apis.search.scope.composite import (
    CompositeMint,
    component_years,
    composite_download,
    donor_years,
    served_components,
)
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_data_tools.indexes.binding.catalogue import (
    CatalogueNotBound,
    current_catalogue,
    scoped_reads,
)
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.composites import component_identities
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.run import composite as composite_module
from tests.apis.datasets._composite_doubles import (
    _CRS_FACET,
    _CRS_YEARS,
    _DAC2A_FACET,
    _DAC2A_IMPUTED,
    _IMPUTED_FACET,
    _IMPUTED_YEARS,
    _PROVIDER,
    _RECIPIENT,
    _SDMX_PROVENANCE,
    _dac2a_oda_identity,
    _identity,
    _members,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_DAC1 = "provenance/OECDDAC1"
_DAC1_FACET = "facet_dac1"
_PROVENANCE = {**_SDMX_PROVENANCE, _DAC1_FACET: _DAC1}

type _Populated = Mapping[str, tuple[str, int, tuple[int, ...]]]


def _stacked_crs() -> _Populated:
    """`test_mint_composite`'s rows with every CRS member the snapshot must hold: each over
    2019 to 2021, the first two valued 100 and 50, and one imputed member over 2020 and 2021,
    so the imputed table's other members fill zeros in two cells."""
    members = _members()
    bilateral = [member.removeprefix("dcid:") for member in members["bilateral"]]
    imputed = members["imputed"][0].removeprefix("dcid:")
    return {
        **{
            dcid: (_CRS_FACET, 100 if index == 0 else 50, _CRS_YEARS)
            for index, dcid in enumerate(bilateral)
        },
        imputed: (_IMPUTED_FACET, 7, _IMPUTED_YEARS),
    }


def _recipient(facet: str) -> str:
    """The recipient a facet's rows name: none for DAC1, which counts a donor's totals."""
    return ABSENT_ENTITY if facet == _DAC1_FACET else _RECIPIENT


def _coverage(populated: _Populated) -> FakeCoverageService:
    index = build_coverage_index(
        [
            (dcid, facet, _PROVIDER, _recipient(facet), list(years))
            for dcid, (facet, _value, years) in populated.items()
        ],
        role_names={
            dcid: RoleNames(
                donor="financingProvider",
                recipient=None if facet == _DAC1_FACET else "financingRecipient",
            )
            for dcid, (facet, _value, _years) in populated.items()
        },
        facet_metadata={
            facet: FacetMetadata(
                provenance_id=provenance, measurement_method="GrantEquivalent", unit="USD"
            )
            for facet, provenance in _PROVENANCE.items()
        },
    )
    return FakeCoverageService(index)


def test_a_member_the_snapshot_does_not_hold_leaves_the_counts_null_and_keeps_the_licence():
    """A CRS member with no row in the snapshot adds rows the count cannot see, so the rows,
    series and window are null, where the same composite counts them with the member held. The
    imputed table's members the snapshot lacks are zero-filled, which the count covers."""
    populated = _stacked_crs()
    missing = next(
        dcid for dcid, (facet, _value, _years) in populated.items() if facet == _CRS_FACET
    )
    partial = {dcid: held for dcid, held in populated.items() if dcid != missing}
    identity = _identity()

    def count(held: _Populated):
        facts = ScopeFacts(
            identity_version="spec1", index=get_index(), coverage=_coverage(held).snapshot()
        )
        return composite_download(
            served_components(identity, facts=facts),
            BaseIdentity.model_validate(identity),
            facts=facts,
        )

    full, uncovered = count(populated), count(partial)

    assert full is not None
    assert full.rows is not None
    assert uncovered is not None
    assert uncovered.model_dump() == {
        "rows": None,
        "rows_exact": False,
        "series": None,
        "window": None,
        "licence": full.licence,
    }


def test_the_snapshot_settles_a_component_s_years_only_while_it_holds_every_member():
    """A component's years are settled (`YearCounts.settled`) while the snapshot holds a row
    of each StatVar of its family, so an empty count there is one no series holds, and not
    once it lacks one, where an empty count may be the snapshot not knowing."""
    populated = _stacked_crs()
    missing = next(
        dcid for dcid, (facet, _value, _years) in populated.items() if facet == _CRS_FACET
    )
    partial = {dcid: held for dcid, held in populated.items() if dcid != missing}

    def settled(held: _Populated) -> dict[str, bool]:
        facts = ScopeFacts(
            identity_version="spec1", index=get_index(), coverage=_coverage(held).snapshot()
        )
        return {
            item.component.role: item.years.settled
            for item in served_components(_identity(), facts=facts)
        }

    assert settled(populated)["bilateral"]
    assert not settled(partial)["bilateral"]


_BILATERAL_206 = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"

type _SnapshotRow = tuple[str, str, str, str, list[int]]


def _rows_of(populated: _Populated) -> list[_SnapshotRow]:
    """The snapshot rows of France to Kenya `populated` holds."""
    return [
        (dcid, facet, _PROVIDER, _RECIPIENT, list(years))
        for dcid, (facet, _value, years) in populated.items()
    ]


def _dac2a_coverage(snapshot: Sequence[_SnapshotRow]) -> FakeCoverageService:
    """A coverage snapshot of DAC2a rows `snapshot`."""
    return FakeCoverageService(
        build_coverage_index(
            list(snapshot),
            role_names={
                dcid: RoleNames(donor="financingProvider", recipient="financingRecipient")
                for dcid, *_rest in snapshot
            },
            facet_metadata={
                facet: FacetMetadata(
                    provenance_id=provenance, measurement_method="GrantEquivalent", unit="USD"
                )
                for facet, provenance in _PROVENANCE.items()
            },
        )
    )


def test_a_part_s_source_scope_leaves_a_composite_s_component_reads_alone():
    """A part read under the CRS's source scope builds its scope over the DAC2a composite.
    Each component reads under its own DAC2a pin alone, as the composite answer
    (`region.composite_answer.composite_served`) and the mint read it, so the composite
    serves the years and counts it serves under no source scope."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2018, 2019, 2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }
    coverage = _dac2a_coverage(_rows_of(populated)).snapshot()
    identity = _dac2a_oda_identity("Net")

    with scoped_reads(frozenset({_PROVENANCE[_CRS_FACET]})):
        scoped = served_components(
            identity,
            facts=ScopeFacts(identity_version="spec1", index=get_index(), coverage=coverage),
        )
    unscoped = served_components(
        identity, facts=ScopeFacts(identity_version="spec1", index=get_index(), coverage=coverage)
    )

    assert [(item.served, item.years) for item in scoped] == [
        (item.served, item.years) for item in unscoped
    ]
    assert {item.served for item in unscoped} == {frozenset({2020, 2021})}


def test_a_plain_pinned_table_read_keeps_the_part_s_source_scope():
    """The DAC2a imputed line, read as a plain table pinned to DAC2a, holds 2020 and 2021.
    Under a part's CRS source scope its pin narrows that scope, which admits none of its
    rows, as a plain answer read under that scope admits none."""
    populated: _Populated = {_DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021))}
    facts = ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=_dac2a_coverage(_rows_of(populated)).snapshot(),
    )
    components = component_identities(get_index(), _dac2a_oda_identity("Net"))
    assert components is not None
    table = next(c.identity for c in components if c.role == "imputed")

    with scoped_reads(frozenset({_PROVENANCE[_CRS_FACET]})):
        scoped = component_years(table, facts=facts).held
        scoped_donors = donor_years(table, facts=facts)

    assert component_years(table, facts=facts).held == frozenset({2020, 2021})
    assert donor_years(table, facts=facts) == {_PROVIDER: frozenset({2020, 2021})}
    assert scoped == frozenset()
    assert scoped_donors == {}


def _composite_reads(mint: CompositeMint) -> tuple[object, ...]:
    return (
        mint.headline(None),
        mint.stat_vars(ResolvedStatVars(member_count=0, member_count_exact=True)),
        mint.party_split("destination"),
    )


def test_a_composite_mint_reads_its_counts_under_the_request_s_catalogue():
    """A `CompositeMint` given the request's catalogue reads its headline, StatVar counts and
    parties under it, so a context binding the request's release and no catalogue reads what
    the bound one reads."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }
    facts = ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=_dac2a_coverage(_rows_of(populated)).snapshot(),
    )
    identity = _dac2a_oda_identity("Net")

    def mint() -> CompositeMint:
        return CompositeMint(
            identity=BaseIdentity.model_validate(identity),
            spec_id="spec",
            served=tuple(served_components(identity, facts=facts)),
            facts=facts,
            catalogue=current_catalogue(),
        )

    release = current_release()

    def without_a_catalogue(composite: CompositeMint) -> tuple[object, ...]:
        with bound_release(release):
            return _composite_reads(composite)

    bound = _composite_reads(mint())
    unbound = contextvars.Context().run(without_a_catalogue, mint())

    assert bound[0] is not None
    assert unbound == bound


def test_a_pinned_component_s_years_refuse_a_read_with_no_catalogue_bound():
    """The DAC2a composite's imputed line reads its years pinned to DAC2a under the caller's
    catalogue, so a context with none bound refuses."""
    components = component_identities(get_index(), _dac2a_oda_identity("Net"))
    assert components is not None
    component = next(c for c in components if c.role == "imputed")
    coverage = _dac2a_coverage([]).snapshot().index

    with pytest.raises(CatalogueNotBound):
        contextvars.Context().run(
            composite_module.read_component_years, get_index(), coverage, component
        )
