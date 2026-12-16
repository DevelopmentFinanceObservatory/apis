"""Pins `CoverageSummary`, the per-variable facet fold `CoverageIndex` builds at load."""

from __future__ import annotations

from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.summary import FacetSummary, PartyCounts
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests.data_tools.indexes.series_coverage.support import (
    DEU,
    ETH,
    FACET_ACTUALS,
    FACET_METADATA,
    FACET_PROJECTED,
    FRA,
    KEN,
    V1,
    V2,
    V3,
    V4,
    V5,
    ZWE,
    build_test_index,
    coverage_table,
)

_FLOW_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")


def test_a_variable_summary_folds_each_facet_of_the_index() -> None:
    index = build_test_index()

    summary = index.facet_summary.variable(V1)

    assert summary is not None
    assert summary.facets == (
        FacetSummary(
            facet_id=FACET_PROJECTED,
            metadata=FACET_METADATA[FACET_PROJECTED],
            first_year=2023,
            last_year=2023,
            observations=1,
            parties={"donor": frozenset({FRA}), "recipient": frozenset({KEN})},
        ),
        FacetSummary(
            facet_id=FACET_ACTUALS,
            metadata=FACET_METADATA[FACET_ACTUALS],
            first_year=2018,
            last_year=2022,
            observations=10,
            parties={"donor": frozenset({FRA, DEU}), "recipient": frozenset({KEN, ETH})},
        ),
    )
    assert (summary.first_year, summary.last_year, summary.observations) == (2018, 2023, 11)
    assert summary.provenances == {"provenance/OECDCreditorReportingSystem"}
    # V4 has role names but no rows; an unknown variable has neither.
    assert index.facet_summary.variable(V4) is None
    assert index.facet_summary.variable("NoSuchVariable") is None


def test_facet_spans_agree_with_the_summary_for_every_variable() -> None:
    """The summary and `facet_spans` with no binding read the same rows."""
    index = build_test_index()
    variables = [V1, V2, V3, V5]

    folded = {
        (variable, facet.facet_id): (facet.observations, facet.first_year, facet.last_year)
        for variable in variables
        if (summary := index.facet_summary.variable(variable)) is not None
        for facet in summary.facets
    }

    spans = index.facet_spans(variables=variables)
    assert folded == {
        key: (span.n_obs, span.first_year, span.last_year) for key, span in spans.items()
    }


def test_party_counts_split_the_union_of_facets_by_code_index_kind() -> None:
    africa_total, africa_residual = "DACAfrica", "DACAfricaUnallocated"
    gates, private_total = "GatesFoundation", "DACPrivateDonors"
    table, horizon = coverage_table(
        [
            ("V-a", "f-1", FRA, KEN, [2020]),
            ("V-a", "f-1", FRA, africa_total, [2020]),
            ("V-a", "f-2", DEU, KEN, [2021]),
            ("V-a", "f-2", DEU, africa_residual, [2021]),
            ("V-a", "f-2", DEU, ZWE, [2021]),
            ("V-a", "f-2", gates, KEN, [2021]),
            ("V-a", "f-2", private_total, KEN, [2021]),
        ]
    )
    index = CoverageIndex(table, {"V-a": _FLOW_ROLES}, horizon=horizon)
    donor: tuple[tuple[str, RoleAxis], ...] = (("p", "origin"),)
    recipient: tuple[tuple[str, RoleAxis], ...] = (("p", "destination"),)
    parties = {
        FRA: PartyRow(dcid=FRA, kind="party", party_class="official", published=donor),
        DEU: PartyRow(dcid=DEU, kind="party", party_class="official", published=donor),
        gates: PartyRow(dcid=gates, kind="party", party_class="private", published=donor),
        KEN: PartyRow(dcid=KEN, kind="party", party_class="official", published=recipient),
        private_total: PartyRow(
            dcid=private_total, kind="total", party_class="private", published=donor
        ),
        africa_total: PartyRow(
            dcid=africa_total, kind="total", totals="africa", published=recipient
        ),
        africa_residual: PartyRow(
            dcid=africa_residual, kind="residual", party_class="residual", published=recipient
        ),
    }

    summary = index.facet_summary.variable("V-a")

    assert summary is not None
    # KEN sits in both facets and counts once; ZWE is not listed in the code index. A private
    # donor is a party, and counts again among the private ones; the private donors' total reads
    # the private class and is not a private party.
    assert summary.party_counts(parties=parties) == {
        "donor": PartyCounts(parties=3, private=1, totals=1),
        "recipient": PartyCounts(parties=1, totals=1, residual=1, unclassified=1),
    }
    assert summary.party_counts(parties=parties, facet_ids={"f-1"}) == {
        "donor": PartyCounts(parties=1),
        "recipient": PartyCounts(parties=1, totals=1),
    }
    assert summary.party_counts(parties=parties, facet_ids=set()) == {}


def test_a_party_with_a_kind_per_dataset_counts_once_under_its_own_figures() -> None:
    """The IMF trust funds are a party in the CRS and a total in DAC2A. Across both datasets, and
    in a facet with no provenance, they count once, as a party; in DAC2A alone, as a total."""
    crs, dac2a = "provenance/OECDCreditorReportingSystem", "provenance/OECDDAC2A"
    trust_funds = "IMFConcessionalTrustFunds"
    table, horizon = coverage_table(
        [
            ("V-a", "f-crs", trust_funds, KEN, [2020]),
            ("V-a", "f-dac2a", trust_funds, KEN, [2020]),
            ("V-a", "f-none", trust_funds, KEN, [2020]),
        ]
    )
    index = CoverageIndex(
        table,
        {"V-a": _FLOW_ROLES},
        horizon=horizon,
        facet_metadata={
            "f-crs": FacetMetadata(provenance_id=crs),
            "f-dac2a": FacetMetadata(provenance_id=dac2a),
        },
    )
    parties = {
        trust_funds: PartyRow(
            dcid=trust_funds,
            kind="party",
            party_class="official",
            published=((crs, "origin"), (dac2a, "origin")),
            dataset_kinds=((dac2a, "total"),),
        )
    }

    summary = index.facet_summary.variable("V-a")

    assert summary is not None
    assert [
        summary.party_counts(parties=parties, facet_ids=facet_ids)["donor"]
        for facet_ids in ({"f-crs", "f-dac2a"}, {"f-none"}, {"f-dac2a"})
    ] == [PartyCounts(parties=1), PartyCounts(parties=1), PartyCounts(totals=1)]


def test_a_party_counts_under_its_kind_on_each_role_s_axis() -> None:
    """A party published as a donor in A, where it is a party, and as a recipient in B, where it
    is a total, counts as a party among the donors and a total among the recipients."""
    mixed = "MixedParty"
    table, horizon = coverage_table(
        [("V-a", "f-1", mixed, KEN, [2020]), ("V-a", "f-1", FRA, mixed, [2020])]
    )
    index = CoverageIndex(table, {"V-a": _FLOW_ROLES}, horizon=horizon)
    parties = {
        mixed: PartyRow(
            dcid=mixed,
            kind="party",
            party_class="official",
            published=(("A", "origin"), ("B", "destination")),
            dataset_kinds=(("B", "total"),),
        )
    }

    summary = index.facet_summary.variable("V-a")

    assert summary is not None
    assert summary.party_counts(parties=parties) == {
        "donor": PartyCounts(parties=1, unclassified=1),
        "recipient": PartyCounts(totals=1, unclassified=1),
    }


def test_a_party_held_where_no_dataset_publishes_it_on_the_axis_counts_unclassified() -> None:
    """A coverage build newer than the index can hold a party in a dataset the index does not
    list it in on that axis. A party with a kind per dataset then counts unclassified there,
    and borrows no kind from the dataset that does publish it."""
    mixed = "MixedParty"
    table, horizon = coverage_table([("V-a", "f-b", mixed, KEN, [2020])])
    index = CoverageIndex(
        table,
        {"V-a": _FLOW_ROLES},
        horizon=horizon,
        facet_metadata={"f-b": FacetMetadata(provenance_id="B")},
    )
    parties = {
        mixed: PartyRow(
            dcid=mixed,
            kind="party",
            party_class="official",
            published=(("A", "origin"), ("B", "destination")),
            dataset_kinds=(("A", "total"),),
        )
    }

    summary = index.facet_summary.variable("V-a")

    assert summary is not None
    assert summary.party_counts(parties=parties)["donor"] == PartyCounts(unclassified=1)


def test_a_one_role_variable_has_no_parties_in_the_role_it_lacks() -> None:
    table, horizon = coverage_table(
        [
            ("V-recipient", "f-1", ABSENT_ENTITY, KEN, [2020]),
            ("V-recipient", "f-1", ABSENT_ENTITY, ETH, [2021]),
            ("V-both", "f-1", FRA, KEN, [2020]),
        ]
    )
    index = CoverageIndex(
        table,
        {
            "V-recipient": RoleNames(donor=None, recipient="financingRecipient"),
            "V-both": _FLOW_ROLES,
        },
        horizon=horizon,
    )

    summary = index.facet_summary.variable("V-recipient")

    assert summary is not None
    assert [facet.parties for facet in summary.facets] == [{"recipient": frozenset({KEN, ETH})}]
    assert summary.party_counts(parties={}) == {"recipient": PartyCounts(unclassified=2)}


def test_rows_out_of_order_fold_into_one_entry_per_facet() -> None:
    """Rows interleaving variables and facets fold as the index groups them, and a facet
    the build gives no metadata reads as all `None`."""
    table, horizon = coverage_table(
        [
            ("V-b", "f-2", FRA, KEN, [2019]),
            ("V-a", "f-1", FRA, KEN, [2020, 2021]),
            ("V-b", "f-1", DEU, ETH, [2015]),
            ("V-a", "f-1", DEU, KEN, [2010]),
            ("V-b", "f-2", DEU, KEN, [2022]),
        ]
    )
    index = CoverageIndex(
        table,
        {"V-a": _FLOW_ROLES, "V-b": _FLOW_ROLES},
        {"f-1": FacetMetadata(provenance_id="provenance/A", unit="CurrencyUSD")},
        horizon=horizon,
    )

    a = index.facet_summary.variable("V-a")
    b = index.facet_summary.variable("V-b")

    assert a is not None
    assert b is not None
    assert [(f.facet_id, f.first_year, f.last_year, f.observations) for f in a.facets] == [
        ("f-1", 2010, 2021, 3)
    ]
    assert [(f.facet_id, f.first_year, f.last_year, f.observations) for f in b.facets] == [
        ("f-1", 2015, 2015, 1),
        ("f-2", 2019, 2022, 2),
    ]
    assert b.facets[1].metadata == FacetMetadata()
    assert b.facets[1].parties == {"donor": frozenset({FRA, DEU}), "recipient": frozenset({KEN})}
