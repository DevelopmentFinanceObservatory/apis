"""Enrichment fields, LRU eviction, probe budgets, and concurrent cache reads."""

from __future__ import annotations

import contextvars
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

import dfo_data_tools.materialise.reads.enrichment as enrichment_module
from dfo_apis.datasets.render.reshape import RenderReads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.declarations import (
    COMPOSITES,
    CRS_INCLUSIVE,
    DAC1,
    DAC2A_BILATERAL,
    DAC2A_INCLUSIVE,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    DatasetDeclaration,
    IndexStamp,
    PartyRow,
    WholeMarker,
)
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split
from dfo_data_tools.materialise.reads.enrichment import (
    FAILED_READS_BEFORE_GIVING_UP,
    PARTY_FIELDS,
    EnrichmentLookup,
    NamesByServer,
    NamesUnread,
    is_whole_total,
    party_cell,
    period_year,
    pivot_party_cell,
    read_party_kinds,
    row_party_cell,
)
from dfo_data_tools.platform.generation.config import (
    GRAPH_CACHE_MAX_AGE_SECONDS,
    GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
)
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from tests.data_tools.indexes.origin_catalogue.serving.test_graph import (
    OURS_HOST,
    UN_HOST,
    UN_MORTALITY,
    Graph,
    origin_catalogue,
    origin_graph_client,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.data_tools.release.support import KEYED_ALIKE_CHANGES, release_keyed_alike

_FIXTURES = Path(__file__).parents[3] / "fixtures"
_DEBT = "Amount_FinancialFlow_Debt_Nominal"


def _graph() -> FakeGraphReader:
    return FakeGraphReader(
        arcs={
            "country/KEN": {
                "countryAlpha3Code": ("KEN",),
                "countryAlpha2Code": ("KE",),
                "name": ("Kenya",),
            },
            "org/WORLDBANK": {
                "name": ("World Bank",),
            },
        }
    )


def test_ref_with_all_three_fields():
    lookup = EnrichmentLookup(_graph())

    result = lookup.lookup(["country/KEN"])

    assert result == {"country/KEN": {"iso3": "KEN", "iso2": "KE", "label": "Kenya"}}


def test_a_place_type_carries_every_type_of_the_place_sorted_and_comma_joined():
    # A place can hold several levels at once: nuts/FI2 is a country, an AdministrativeArea1
    # and a NUTS 2 region. The type rides the same batched read as the label.
    graph = FakeGraphReader(
        arcs={
            "nuts/FI2": {
                "typeOf": ("EurostatNUTS2", "Country", "AdministrativeArea1"),
                "name": ("Åland",),
            },
            "Earth": {"typeOf": ("Place",)},
        }
    )
    lookup = EnrichmentLookup(graph)

    result = lookup.lookup(["nuts/FI2", "Earth"])

    assert result == {
        "nuts/FI2": {"type": "AdministrativeArea1,Country,EurostatNUTS2", "label": "Åland"},
        "Earth": {"type": "Place"},
    }
    assert graph.calls["node_arcs_many"] == 1


_DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"

_ETHIOPIA_2021_PARTIES = {
    row.dcid: row
    for row in (
        PartyRow(
            dcid="country/FRA",
            kind="party",
            party_class="official",
            published=((_DAC2A, "origin"),),
        ),
        PartyRow(
            dcid="GatesFoundation",
            kind="party",
            party_class="private",
            published=((_DAC2A, "origin"),),
        ),
        PartyRow(dcid="DACCountriesTotal", kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(
            dcid="DACOfficialDonors",
            kind="total",
            party_class="official",
            published=((_DAC2A, "origin"), (_DAC2B, "origin")),
            whole=(
                WholeMarker(dataset=_DAC2A, covers=("official",)),
                WholeMarker(dataset=_DAC2B, covers=("official",)),
            ),
        ),
        PartyRow(
            dcid="DACPrivateDonors",
            kind="total",
            party_class="private",
            published=((_DAC2A, "origin"),),
            whole=(WholeMarker(dataset=_DAC2A, covers=("private",)),),
        ),
        PartyRow(
            dcid="DACAfricaUnallocated",
            kind="residual",
            party_class="residual",
            published=((_DAC2A, "origin"),),
        ),
    )
}
"""The origin refs of DAC2A Ethiopia 2021 as the code index rows give them."""


def test_a_dac2a_ethiopia_2021_row_reads_each_partys_kind_class_and_whole_cells():
    cells = {
        ref: tuple(
            party_cell(
                field,
                ref,
                axis="origin",
                parties=_ETHIOPIA_2021_PARTIES,
                year=2021,
                provenance=_DAC2A,
            )
            for field in PARTY_FIELDS
        )
        for ref in (*_ETHIOPIA_2021_PARTIES, "country/NOWHERE")
    }

    assert PARTY_FIELDS == ("party_kind", "party_class", "party_whole")
    assert cells == {
        "country/FRA": ("party", "official", "false"),
        "GatesFoundation": ("party", "private", "false"),
        "DACCountriesTotal": ("total", "", "false"),
        "DACOfficialDonors": ("total", "official", "true"),
        "DACPrivateDonors": ("total", "private", "true"),
        "DACAfricaUnallocated": ("residual", "residual", "false"),
        "country/NOWHERE": (None, None, None),
    }


def test_official_donors_are_whole_in_both_dac_datasets_and_private_donors_in_one():
    def whole(ref: str, provenance: str) -> object:
        return party_cell(
            "party_whole",
            ref,
            axis="origin",
            parties=_ETHIOPIA_2021_PARTIES,
            year=2021,
            provenance=provenance,
        )

    assert [whole("DACOfficialDonors", dataset) for dataset in (_DAC2A, _DAC2B)] == [
        "true",
        "true",
    ]
    assert [whole("DACPrivateDonors", dataset) for dataset in (_DAC2A, _DAC2B)] == [
        "true",
        "false",
    ]


def test_a_pivot_leaves_a_whole_cell_empty_where_it_knows_no_dataset_or_year():
    """A pivot reads a party's cells for no row, so `party_whole` is empty for a party with
    whole markers and `false` for every other party; every other cell reads as the row would.
    The render's graph reads carry no party cell, since those depend on the column's axis."""
    reads = RenderReads(
        enrichment=EnrichmentLookup(FakeGraphReader(arcs={})),
        parties=_ETHIOPIA_2021_PARTIES,
        known={},
        deadline=None,
    )
    refs = [*_ETHIOPIA_2021_PARTIES, "country/NOWHERE"]

    cells = {
        ref: {
            field: cell
            for field in PARTY_FIELDS
            if (
                cell := row_party_cell(
                    field,
                    ref,
                    role="origin",
                    parties=_ETHIOPIA_2021_PARTIES,
                    period=None,
                    provenance=None,
                )
            )
            is not None
        }
        for ref in refs
    }

    assert reads.fields_of(refs, fields=PARTY_FIELDS) == {ref: {} for ref in refs}
    assert cells == {
        "country/FRA": {"party_kind": "party", "party_class": "official", "party_whole": "false"},
        "GatesFoundation": {
            "party_kind": "party",
            "party_class": "private",
            "party_whole": "false",
        },
        "DACCountriesTotal": {"party_kind": "total", "party_class": "", "party_whole": "false"},
        "DACOfficialDonors": {
            "party_kind": "total",
            "party_class": "official",
            "party_whole": "",
        },
        "DACPrivateDonors": {
            "party_kind": "total",
            "party_class": "private",
            "party_whole": "",
        },
        "DACAfricaUnallocated": {
            "party_kind": "residual",
            "party_class": "residual",
            "party_whole": "false",
        },
        "country/NOWHERE": {},
    }


_WINDOWED = PartyRow(
    dcid="W",
    kind="total",
    party_class="official",
    published=((_DAC2A, "origin"),),
    whole=(WholeMarker(dataset=_DAC2A, covers=("official",), years=(2010, 2023)),),
)
_UNWINDOWED = PartyRow(
    dcid="W",
    kind="total",
    party_class="official",
    published=((_DAC2A, "origin"),),
    whole=(WholeMarker(dataset=_DAC2A, covers=("official",)),),
)
_CRS, _IMPUTED = provenance_datasets(CRS_INCLUSIVE)
_MARKED_IN_ONE_TABLE = PartyRow(
    dcid="W",
    kind="total",
    published=((_CRS, "origin"), (_IMPUTED, "origin")),
    whole=(WholeMarker(dataset=_CRS, covers=("official",)),),
)


@pytest.mark.parametrize(
    ("row", "year", "provenance", "expected", "cell"),
    [
        pytest.param(_WINDOWED, 2021, _DAC2A, True, "true", id="inside-the-window"),
        pytest.param(_WINDOWED, 2010, _DAC2A, True, "true", id="window-start-is-inside"),
        pytest.param(_WINDOWED, 2023, _DAC2A, True, "true", id="window-end-is-inside"),
        pytest.param(_WINDOWED, 2009, _DAC2A, False, "false", id="before-the-window"),
        pytest.param(_WINDOWED, 2024, _DAC2A, False, "false", id="after-the-window"),
        pytest.param(_WINDOWED, None, _DAC2A, False, "", id="no-year-is-outside-the-window"),
        pytest.param(_WINDOWED, None, _DAC2B, False, "false", id="no-marker-needs-no-year"),
        pytest.param(_WINDOWED, 2021, _DAC2B, False, "false", id="a-dataset-with-no-marker"),
        pytest.param(_WINDOWED, 2021, None, False, "", id="no-provenance"),
        pytest.param(_WINDOWED, 2021, DAC2A_BILATERAL, True, "true", id="a-composites-table"),
        pytest.param(_MARKED_IN_ONE_TABLE, 2021, _CRS, True, "true", id="the-marked-table"),
        pytest.param(
            _MARKED_IN_ONE_TABLE,
            2021,
            CRS_INCLUSIVE,
            False,
            "false",
            id="a-composite-of-several-tables-reads-no-marker",
        ),
        pytest.param(_UNWINDOWED, None, _DAC2A, True, "true", id="no-window-needs-no-year"),
        pytest.param(_UNWINDOWED, 1960, _DAC2A, True, "true", id="no-window-in-an-early-year"),
        pytest.param(_UNWINDOWED, 2021, None, False, "", id="no-window-still-needs-a-dataset"),
        pytest.param(PartyRow(dcid="W", kind="total"), None, None, False, "false", id="no-marker"),
        pytest.param(
            PartyRow(dcid="W", kind="party", party_class="private"),
            None,
            None,
            False,
            "false",
            id="private-party",
        ),
    ],
)
def test_a_total_is_whole_only_in_the_dataset_and_years_of_its_marker(
    row: PartyRow, year: int | None, provenance: str | None, expected: bool, cell: str
):
    """The cell is empty where the row lacks the dataset, or the year a window needs, that
    decides it; a party with no marker is `false` in every dataset and year."""
    assert is_whole_total(row, year=year, provenance=provenance) is expected
    assert (
        party_cell(
            "party_whole", "W", axis="origin", parties={"W": row}, year=year, provenance=provenance
        )
        == cell
    )


def test_a_party_cell_refuses_a_field_that_is_not_a_party_field():
    with pytest.raises(ValueError, match="iso3"):
        party_cell("iso3", "W", axis="origin", parties={"W": _WINDOWED})


def test_party_kinds_read_the_index_alone_for_flow_parties():
    """A party the index does not list has no kind, whatever its graph types, and a subject
    role holds no party."""
    kinds = read_party_kinds(
        [
            ("financingProvider", "WorldBankGroup"),
            ("origin", "country/USA"),
            ("destination", "DACAfrica"),
            ("creditor", "country/KEN"),
            ("observationAbout", "country/USA"),
        ],
        parties={
            "WorldBankGroup": PartyRow(
                dcid="WorldBankGroup", kind="total", published=((_DAC2A, "origin"),)
            ),
            "country/USA": PartyRow(
                dcid="country/USA", kind="party", published=((_DAC2A, "origin"),)
            ),
            "DACAfrica": PartyRow(
                dcid="DACAfrica", kind="total", published=((_DAC2A, "destination"),)
            ),
        },
        datasets=(),
    )

    assert kinds == {
        ("financingProvider", "WorldBankGroup"): "total",
        ("origin", "country/USA"): "party",
        ("destination", "DACAfrica"): "total",
    }


def test_search_reads_a_whole_total_as_a_total():
    """Only a frame's `party_whole` cell says a total is whole; the kind on the wire stays
    `total`."""
    kinds = read_party_kinds(
        [("origin", "DACOfficialDonors")], parties=_ETHIOPIA_2021_PARTIES, datasets=(_DAC2A,)
    )

    assert kinds == {("origin", "DACOfficialDonors"): "total"}


_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A_BILATERAL = "provenance/ONEDAC2aBilateral"
_TRUST_FUNDS = PartyRow(
    dcid="IMFConcessionalTrustFunds",
    kind="party",
    party_class="official",
    published=((_CRS, "origin"), (_DAC2A, "origin")),
    dataset_kinds=((_DAC2A, "total"),),
)


def test_a_party_takes_its_dataset_kind_there_and_its_own_kind_in_every_other_dataset():
    """The IMF trust funds are a total in DAC2A, beside the IMF they equal, and a party in the
    CRS. A reader with no dataset finds no one kind, so the kind and class are unavailable."""
    parties = {_TRUST_FUNDS.dcid: _TRUST_FUNDS}

    def cells(provenance: str | None) -> tuple[str | None, ...]:
        return tuple(
            party_cell(
                field,
                _TRUST_FUNDS.dcid,
                axis="origin",
                parties=parties,
                year=2020,
                provenance=provenance,
            )
            for field in PARTY_FIELDS
        )

    assert [cells(_DAC2A), cells(_CRS), cells(None)] == [
        ("total", "", "false"),
        ("party", "official", "false"),
        (None, None, "false"),
    ]
    entity = ("financingProvider", _TRUST_FUNDS.dcid)
    assert [
        read_party_kinds([entity], parties=parties, datasets=datasets)
        for datasets in ((_DAC2A,), (_CRS,), (_CRS, _DAC2A), ())
    ] == [{entity: "total"}, {entity: "party"}, {}, {}]


@pytest.mark.parametrize(
    ("provenance", "kind"),
    [
        pytest.param(_DAC2A_BILATERAL, "total", id="composite-row"),
        pytest.param(_CRS, "party", id="crs-row"),
    ],
)
def test_a_composite_s_row_reads_a_party_s_kind_over_the_composite_s_tables(provenance, kind):
    """A row of the DAC2a bilateral composite reads the trust funds' kind over its component
    tables, where DAC2A declares them a total, and a CRS row reads the CRS's."""
    cell = row_party_cell(
        "party_kind",
        _TRUST_FUNDS.dcid,
        role="financingProvider",
        parties={_TRUST_FUNDS.dcid: _TRUST_FUNDS},
        period="2022",
        provenance=provenance,
    )

    assert cell == kind


_LEDGER = "dataset/Ledger"
_LEDGER_NORTH = "provenance/LedgerNorth"


def _ledger_parties() -> dict[str, PartyRow]:
    """The parties of an index declaring `dataset/Ledger`, whose series two member provenances
    hold, and the CRS. The trust funds are a whole total in the ledger and a party in the CRS."""
    trust_funds = PartyRow(
        dcid=_TRUST_FUNDS.dcid,
        kind="party",
        party_class="official",
        published=((_CRS, "origin"), (_LEDGER, "origin")),
        whole=(WholeMarker(dataset=_LEDGER, covers=("official",)),),
        dataset_kinds=((_LEDGER, "total"),),
    )
    index = CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fixture.example.org",
            code_counts={},
            statvar_shape_counts={},
            content_hash="sha256:fixture",
        ),
        declarations=(),
        codes=(),
        statvars=(),
        datasets=(
            DatasetDeclaration(
                id=_LEDGER,
                label="Ledger",
                description="A test register filed by publisher.",
                opt_in=False,
                absent_observation="unknown",
                account="provider",
                rank=0,
            ),
        ),
        dataset_members={_LEDGER: (_LEDGER_NORTH, "provenance/LedgerSouth")},
        parties=(trust_funds,),
    )
    return index.parties


@pytest.mark.parametrize(
    ("field", "provenance", "cell"),
    [
        pytest.param("party_kind", _LEDGER, "total", id="kind-dataset-row"),
        pytest.param("party_kind", _CRS, "party", id="kind-crs-row"),
        pytest.param("party_whole", _LEDGER, "true", id="whole-dataset-row"),
        pytest.param("party_whole", _CRS, "false", id="whole-crs-row"),
    ],
)
def test_a_row_of_a_dataset_reads_a_party_s_kind_and_marker_in_the_dataset(field, provenance, cell):
    """A row of one of the ledger's member provenances carries the ledger's id
    (`dfo_data_tools.materialise.frames.columnar.dataset_cells`), so a long row and a pivot take the ledger's
    kind."""
    parties = _ledger_parties()

    assert (
        row_party_cell(
            field,
            _TRUST_FUNDS.dcid,
            role="financingProvider",
            parties=parties,
            period="2022",
            provenance=provenance,
        )
        == cell
    )
    if field == "party_kind":
        assert (
            pivot_party_cell(
                field,
                _TRUST_FUNDS.dcid,
                role="financingProvider",
                parties=parties,
                datasets=(provenance,),
            )
            == cell
        )


def test_a_party_s_kind_and_count_read_the_role_s_axis():
    """A party that is a total where DAC2B publishes it as a recipient and a party where DAC2A
    publishes it as a donor is a party among the donors and a total among the recipients, so
    the default download keeps it as a donor and leaves it out as a recipient."""
    mixed = PartyRow(
        dcid="MixedParty",
        kind="party",
        party_class="official",
        published=((_DAC2A, "origin"), (_DAC2B, "destination")),
        dataset_kinds=((_DAC2B, "total"),),
    )
    parties = {**_ETHIOPIA_2021_PARTIES, mixed.dcid: mixed}
    members = [mixed.dcid, "country/FRA"]

    assert read_party_kinds(
        [("origin", mixed.dcid), ("destination", mixed.dcid)], parties=parties, datasets=()
    ) == {("origin", mixed.dcid): "party", ("destination", mixed.dcid): "total"}
    assert [
        party_split(members, axis=axis, parties=parties, datasets=()).member_count
        for axis in ("origin", "destination")
    ] == [2, 1]


def test_ref_with_only_a_label_omits_the_missing_fields():
    lookup = EnrichmentLookup(_graph())

    result = lookup.lookup(["org/WORLDBANK"])

    assert result == {"org/WORLDBANK": {"label": "World Bank"}}


def test_unknown_ref_maps_to_an_empty_mapping():
    lookup = EnrichmentLookup(_graph())

    result = lookup.lookup(["country/NOWHERE"])

    assert result == {"country/NOWHERE": {}}


def test_repeat_call_makes_no_graph_call():
    graph = _graph()
    lookup = EnrichmentLookup(graph)
    lookup.lookup(["country/KEN", "org/WORLDBANK"])
    assert graph.calls["node_arcs_many"] == 1

    result = lookup.lookup(["country/KEN", "org/WORLDBANK"])

    assert graph.calls["node_arcs_many"] == 1
    assert result == {
        "country/KEN": {"iso3": "KEN", "iso2": "KE", "label": "Kenya"},
        "org/WORLDBANK": {"label": "World Bank"},
    }


def test_partial_repeat_fetches_only_the_new_ref():
    graph = _graph()
    lookup = EnrichmentLookup(graph)
    lookup.lookup(["country/KEN"])
    assert graph.calls["node_arcs_many"] == 1

    result = lookup.lookup(["country/KEN", "org/WORLDBANK"])

    assert graph.calls["node_arcs_many"] == 2
    assert result == {
        "country/KEN": {"iso3": "KEN", "iso2": "KE", "label": "Kenya"},
        "org/WORLDBANK": {"label": "World Bank"},
    }


def test_empty_refs_makes_no_call():
    graph = _graph()
    lookup = EnrichmentLookup(graph)

    result = lookup.lookup([])

    assert result == {}
    assert graph.calls["node_arcs_many"] == 0


def test_concurrent_lookups_of_the_same_uncached_refs_are_all_correct_then_cached():
    # Graph reads run outside the cache lock, so concurrent misses may fetch
    # the same refs. Results remain correct and later reads use the cache. Each
    # worker runs in a copy of the caller's context, as pooled request work does,
    # so it reads the release the caller bound.
    graph = _graph()
    lookup = EnrichmentLookup(graph)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                contextvars.copy_context().run, lookup.lookup, ["country/KEN", "org/WORLDBANK"]
            )
            for _ in range(8)
        ]
        results = [future.result() for future in futures]

    for result in results:
        assert result == {
            "country/KEN": {"iso3": "KEN", "iso2": "KE", "label": "Kenya"},
            "org/WORLDBANK": {"label": "World Bank"},
        }
    calls_during_concurrency = graph.calls["node_arcs_many"]
    assert calls_during_concurrency >= 1

    result = lookup.lookup(["country/KEN", "org/WORLDBANK"])

    assert graph.calls["node_arcs_many"] == calls_during_concurrency
    assert result == {
        "country/KEN": {"iso3": "KEN", "iso2": "KE", "label": "Kenya"},
        "org/WORLDBANK": {"label": "World Bank"},
    }


def test_cache_evicts_the_least_recently_used_ref_at_the_ceiling(monkeypatch):
    monkeypatch.setattr(enrichment_module, "CACHE_CEILING", 2)
    graph = FakeGraphReader(
        arcs={
            "country/KEN": {"name": ("Kenya",)},
            "country/TGO": {"name": ("Togo",)},
            "country/UGA": {"name": ("Uganda",)},
        }
    )
    lookup = EnrichmentLookup(graph)
    lookup.lookup(["country/KEN"])
    lookup.lookup(["country/TGO"])
    # Reusing KEN makes TGO least-recently-used; UGA then evicts TGO.
    lookup.lookup(["country/KEN"])
    lookup.lookup(["country/UGA"])
    assert graph.calls["node_arcs_many"] == 3

    # KEN and UGA hit the cache; TGO's lookup makes a fresh graph call.
    assert lookup.lookup(["country/KEN"]) == {"country/KEN": {"label": "Kenya"}}
    assert lookup.lookup(["country/UGA"]) == {"country/UGA": {"label": "Uganda"}}
    assert graph.calls["node_arcs_many"] == 3

    result = lookup.lookup(["country/TGO"])

    assert graph.calls["node_arcs_many"] == 4
    assert result == {"country/TGO": {"label": "Togo"}}


class _UnknownGenerationReader(FakeGraphReader):
    """A reader whose generation provider has no token, as one stale past `stale_after`."""

    def generation_stamp(self) -> GenerationStamp:
        return GenerationStamp(token=None)


@pytest.mark.parametrize("known", [True, False], ids=["known", "unknown"])
def test_an_entry_lives_for_its_generation_stamp_s_lifetime(known: bool):
    """A ref stored under a known generation serves until `GRAPH_CACHE_MAX_AGE_SECONDS`
    passes, and one stored under the unknown generation only until the shorter
    `GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS`, as every generation-keyed cache keeps it
    (`dfo_data_tools.platform.generation.stamp.ttu_from_stamp_key`)."""
    reader = FakeGraphReader if known else _UnknownGenerationReader
    graph = reader(arcs={"country/KEN": {"name": ("Kenya",)}})
    clock = [0.0]
    lookup = EnrichmentLookup(graph, timer=lambda: clock[0])
    lookup.lookup(["country/KEN"])

    clock[0] = GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS + 1.0
    lookup.lookup(["country/KEN"])
    assert graph.calls["node_arcs_many"] == (1 if known else 2)

    clock[0] += GRAPH_CACHE_MAX_AGE_SECONDS
    lookup.lookup(["country/KEN"])
    assert graph.calls["node_arcs_many"] == (2 if known else 3)


def test_the_types_of_a_place_are_read_alone_apart_from_the_cache():
    arcs = {"country/KEN": {"name": ("Kenya",)}}
    graph = FakeGraphReader(arcs=arcs)
    lookup = EnrichmentLookup(graph)
    assert lookup.lookup(["country/KEN"]) == {"country/KEN": {"label": "Kenya"}}
    arcs["country/KEN"] = {"typeOf": ("Place", "Country")}

    assert lookup.types(["country/KEN", "country/ZZZ"]) == {"country/KEN": "Country,Place"}


def test_lookup_larger_than_the_ceiling_returns_every_requested_ref(monkeypatch):
    monkeypatch.setattr(enrichment_module, "CACHE_CEILING", 2)
    graph = FakeGraphReader(
        arcs={
            "country/KEN": {"name": ("Kenya",)},
            "country/TGO": {"name": ("Togo",)},
            "country/UGA": {"name": ("Uganda",)},
        }
    )
    lookup = EnrichmentLookup(graph)

    result = lookup.lookup(["country/KEN", "country/TGO", "country/UGA"])

    assert result == {
        "country/KEN": {"label": "Kenya"},
        "country/TGO": {"label": "Togo"},
        "country/UGA": {"label": "Uganda"},
    }
    assert len(lookup._cache) == 2


def test_refs_evicted_by_a_concurrent_store_are_still_returned(monkeypatch):
    # A concurrent store evicts fetched refs before this call returns. The
    # result must come from this call's fetched values, not the cache.
    monkeypatch.setattr(enrichment_module, "CACHE_CEILING", 2)
    graph = FakeGraphReader(
        arcs={
            "country/KEN": {"name": ("Kenya",)},
            "country/TGO": {"name": ("Togo",)},
            "country/UGA": {"name": ("Uganda",)},
            "country/RWA": {"name": ("Rwanda",)},
            "country/BDI": {"name": ("Burundi",)},
        }
    )
    lookup = EnrichmentLookup(graph)
    real_node_arcs_many = graph.node_arcs_many
    triggered = False

    def racing_node_arcs_many(dcids, **kwargs):
        nonlocal triggered
        result = real_node_arcs_many(dcids, **kwargs)
        if not triggered and set(dcids) == {"country/KEN", "country/TGO", "country/UGA"}:
            triggered = True
            # Stands in for another thread's concurrent lookup, whose
            # `_store` evicts entries from the cache before this call's own
            # `_store` and return.
            lookup.lookup(["country/RWA", "country/BDI"])
        return result

    monkeypatch.setattr(graph, "node_arcs_many", racing_node_arcs_many)

    result = lookup.lookup(["country/KEN", "country/TGO", "country/UGA"])

    assert result == {
        "country/KEN": {"label": "Kenya"},
        "country/TGO": {"label": "Togo"},
        "country/UGA": {"label": "Uganda"},
    }
    assert triggered
    assert len(lookup._cache) == 2


def test_budget_bounds_individual_probes_and_the_graph_logs_the_unprobed_count(monkeypatch, caplog):
    # Both absent refs remain suspects after the batch retry. With budget 1,
    # only AAA gets an individual probe; the graph logs BBB as unprobed.
    monkeypatch.setattr(enrichment_module, "INDIVIDUAL_PROBE_BUDGET", 1)
    responses = [
        json.dumps({"data": {"country/AAA": {}, "country/BBB": {}}}),  # initial batch
        json.dumps({"data": {"country/AAA": {}, "country/BBB": {}}}),  # group retry
        json.dumps({"data": {"country/AAA": {}}}),  # individual probe, AAA only
    ]
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=responses[len(requests) - 1])

    graph = GraphClient(
        base_url="https://graph.example.org/core/api", transport=httpx.MockTransport(handler)
    )
    lookup = EnrichmentLookup(graph)

    with caplog.at_level("INFO", logger="dfo_data_tools.datacommons.graph.reads.node_arcs"):
        result = lookup.lookup(["country/AAA", "country/BBB"])

    assert len(requests) == 3
    assert result == {"country/AAA": {}, "country/BBB": {}}
    assert any("1 dcid" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("cell", "year"),
    [
        pytest.param("2021", 2021, id="year"),
        pytest.param("2021-06", 2021, id="month"),
        pytest.param("2021-06-30", 2021, id="day"),
        pytest.param("2021/2021", 2021, id="interval-inside-a-year"),
        pytest.param("2021-01/2021-12", 2021, id="months-inside-a-year"),
        pytest.param(2021, 2021, id="integer-year"),
        pytest.param("2019/2021", None, id="interval-across-years"),
        pytest.param("2021-Q2", None, id="other-spelling"),
        pytest.param("", None, id="empty"),
        pytest.param(None, None, id="null"),
        pytest.param(True, None, id="boolean"),
    ],
)
def test_a_period_has_a_year_only_when_it_lies_in_one(cell: object, year: int | None):
    assert period_year(cell) == year


@pytest.mark.parametrize(
    ("dcid", "provenance", "inherits"),
    [
        pytest.param("DACOfficialDonors", DAC2A_BILATERAL, True, id="donor-total-bound-composite"),
        pytest.param("DACAllRecipients", _DAC2A, True, id="recipient-total-its-table"),
        pytest.param("DACAllRecipients", DAC2A_BILATERAL, False, id="spanning-total-bound-off"),
    ],
)
def test_a_bound_composite_inherits_its_tables_marker_only_where_its_population_holds_it(
    dcid: str, provenance: str, inherits: bool
):
    """A DAC2a composite binds its destinations to the bilateral side, so "All Recipients,
    Total", marked whole over every recipient in DAC2A, is no whole total on its rows. A
    donor total's marker is untouched by a destination binding."""
    party = get_index().parties[dcid]
    marker = party.marker(_DAC2A)

    assert marker is not None
    assert party.marker_over(provenance) == (marker if inherits else None)
    assert is_whole_total(party, year=2021, provenance=provenance) is inherits


_HEADLINE = next(composite.provenance for composite in COMPOSITES if composite.kind == "spliced")
_MARKED_IN_DAC1_AND_DAC2A = PartyRow(
    dcid="W",
    kind="total",
    published=((DAC1, "origin"), (_DAC2A, "origin")),
    whole=(
        WholeMarker(dataset=DAC1, covers=("official",)),
        WholeMarker(dataset=_DAC2A, covers=("official",)),
    ),
)


@pytest.mark.parametrize(
    ("provenance", "table"),
    [
        pytest.param(DAC2A_BILATERAL, _DAC2A, id="one-component"),
        pytest.param(DAC2A_INCLUSIVE, None, id="stacked-components-of-one-table"),
        pytest.param(_HEADLINE, None, id="spliced-components-of-one-table"),
    ],
)
def test_a_composite_reads_its_tables_marker_only_with_one_component(
    provenance: str, table: str | None
):
    """No composition check covers a sum of components, whether they read one table or
    several, so only a composite of one component inherits its table's marker."""
    row = _MARKED_IN_DAC1_AND_DAC2A

    assert row.marker_over(provenance) == (None if table is None else row.marker(table))


def test_a_recorded_facets_provenance_has_the_form_a_party_rows_datasets_hold():
    """A frame's `provenance` cell is its facet's `provenanceId`, the dataset the mint elected
    (`ElectedDataset.publishes`), which is also how `PartyRow.published` names a dataset. Every provenance
    in the recorded SDMX facets is such a dcid, and the DAC datasets a whole total is marked in
    are spelled the same way."""
    recorded = json.loads((_FIXTURES / "sdmx_obs.json").read_text())
    provenances = {
        facet["provenanceId"]
        for key, facets in recorded.items()
        if not key.startswith("_")
        for facet in facets
    }
    parties = get_index().parties
    listed = {dataset for party in parties.values() for dataset, _ in party.published}

    assert provenances
    assert provenances <= listed
    assert parties["DACAllRecipients"].publishes("destination", {_DAC2A})
    assert parties["DACAllRecipients"].publishes("destination", {_DAC2B})


@pytest.mark.parametrize(
    ("ref", "period", "provenance", "expected"),
    [
        pytest.param("W", "2021", _DAC2A, "true", id="dataset-and-year-inside"),
        pytest.param("W", "2022", _DAC2A, "false", id="year-outside"),
        pytest.param("W", "2021", _DAC2B, "false", id="dataset-without-marker"),
        pytest.param("W", None, _DAC2A, "", id="no-period"),
        pytest.param("W", "2020/2021", _DAC2A, "", id="period-across-years"),
        pytest.param("W", "2021", None, "", id="no-provenance"),
        pytest.param("W", "2021", 7, "", id="provenance-not-text"),
        pytest.param(None, "2021", _DAC2A, None, id="ref-not-text"),
        pytest.param("X", "2021", _DAC2A, None, id="ref-not-listed"),
    ],
)
def test_a_rows_cells_give_its_party_whole_cell(ref, period, provenance, expected):
    parties = {
        "W": PartyRow(
            dcid="W",
            kind="total",
            party_class="official",
            published=((_DAC2A, "origin"),),
            whole=(WholeMarker(dataset=_DAC2A, covers=("official",), years=(2020, 2021)),),
        )
    }

    assert (
        row_party_cell(
            "party_whole",
            ref,
            role="origin",
            parties=parties,
            period=period,
            provenance=provenance,
        )
        == expected
    )


@pytest.mark.parametrize("moved", [False, True], ids=["same-generation", "generation-moved"])
@pytest.mark.parametrize(
    ("changed", "shared"), KEYED_ALIKE_CHANGES.values(), ids=KEYED_ALIKE_CHANGES
)
def test_a_name_read_under_one_release_is_read_again_under_the_next(
    monkeypatch, changed, shared, moved
):
    """The bound release answers a DFO variable's name and the mixer a place's, so a name
    cached under one release and graph generation is served under a release serving the same
    views at the same generation, and read again under one serving other views or once the
    generation moves, as it does when a DC serving revision renames a place under a release
    serving the same views."""
    first = release_keyed_alike("rev-1")
    second = release_keyed_alike("rev-2", changed=changed)
    generation = FakeGeneration(token="gen-1")
    graph = FakeGraphReader(arcs={})
    renamed_by = {second.release_id} if changed else set()
    reads = []

    def node_arcs_many(dcids, **_kwargs):
        reads.append(tuple(dcids))
        renamed = current_release().release_id in renamed_by or generation.stamp().key != "gen-1"
        name = "Debt flows, renamed" if renamed else "Debt flows"
        return {dcid: {"name": (name,)} for dcid in dcids}

    monkeypatch.setattr(graph, "node_arcs_many", node_arcs_many)
    monkeypatch.setattr(graph, "generation_stamp", generation.stamp)
    lookup = EnrichmentLookup(graph)
    read = []
    for release in (first, second, first):
        with bound_release(release):
            read.append(lookup.lookup([_DEBT])[_DEBT]["label"])
        if moved:
            generation.advance("gen-2")

    old, new = "Debt flows", "Debt flows, renamed"
    assert (read, len(reads)) == {
        (True, False): ([old, old, old], 1),
        (True, True): ([old, new, new], 2),
        (False, False): ([old, new, old], 2),
        (False, True): ([old, new, new], 3),
    }[shared, moved]


_KENYA, _FRANCE, _AGE, _SEX = "country/KEN", "country/FRA", "undataAge", "undataSex"


@pytest.fixture
def servers(bind_catalogue):
    """Both graph servers, the answers of the one named in `faults` replaced by its fault, and
    the names a run reads from them."""
    bind_catalogue(origin_catalogue())
    faults: dict[str, Exception] = {}

    def fail(request: httpx.Request) -> None:
        if (fault := faults.get(request.url.host)) is not None:
            raise fault

    graph = Graph(
        labels={_KENYA: "Kenya", _FRANCE: "France", _AGE: "Age", _SEX: "Sex"}, on_request=fail
    )
    with origin_graph_client(graph) as client:
        yield graph, faults, NamesByServer(EnrichmentLookup(client))


_DOWN = GraphReadError("down", upstream_status=503)


def _unread(names: NamesByServer, *refs: str) -> None:
    with pytest.raises(NamesUnread):
        names.lookup(refs)


@pytest.mark.parametrize(
    ("down", "cached", "asked", "other"),
    [(UN_HOST, _AGE, _SEX, _FRANCE), (OURS_HOST, _KENYA, _FRANCE, _SEX)],
)
def test_a_run_gives_up_on_one_server_and_goes_on_with_the_other(
    servers, down, cached, asked, other
):
    graph, faults, names = servers
    names.lookup([cached])
    faults[down] = _DOWN
    for _ in range(FAILED_READS_BEFORE_GIVING_UP):
        before = len(graph.on(down))
        _unread(names, asked)
        assert len(graph.on(down)) > before

    sent = len(graph.requests)
    _unread(names, asked)
    _unread(names, asked, other)
    with pytest.raises(NamesUnread):
        names.names([asked])
    # The cache has one of these refs, and the catalogue's tables the other.
    held = names.lookup([cached, UN_MORTALITY])
    assert held[UN_MORTALITY]["label"] == "Under-five mortality"
    assert held[cached]["label"]
    assert len(graph.requests) == sent
    assert list(names.lookup([other, cached])) == [other, cached]
    assert names.names([other])[other]


def test_a_read_of_both_servers_counts_the_failure_of_the_one_that_failed(servers):
    graph, faults, names = servers
    faults[UN_HOST] = _DOWN
    for _ in range(FAILED_READS_BEFORE_GIVING_UP):
        _unread(names, _KENYA, _AGE)
    sent = len(graph.on(UN_HOST))
    assert names.lookup([_KENYA, _FRANCE])[_FRANCE]["label"] == "France"
    _unread(names, _AGE)
    assert len(graph.on(UN_HOST)) == sent


@pytest.mark.parametrize(
    "between",
    [None, GraphReadError("refused", upstream_status=400)],
    ids=["an answer resets the count", "a refusal of the refs is not counted"],
)
def test_only_failures_of_the_server_in_a_row_are_counted(servers, between):
    _, faults, names = servers
    for _ in range(FAILED_READS_BEFORE_GIVING_UP - 1):
        faults[UN_HOST] = _DOWN
        _unread(names, _AGE)
    if between is None:
        faults.clear()
        names.names([_SEX])
        faults[UN_HOST] = _DOWN
        _unread(names, _AGE)
    else:
        faults[UN_HOST] = between
        for _ in range(FAILED_READS_BEFORE_GIVING_UP):
            _unread(names, _AGE)
    faults.clear()
    assert names.lookup([_AGE])[_AGE]["label"] == "Age"


def test_a_ref_of_the_un_needs_no_server_with_the_un_off(servers, bind_catalogue):
    _, faults, names = servers
    faults[UN_HOST] = _DOWN
    for _ in range(FAILED_READS_BEFORE_GIVING_UP):
        _unread(names, _AGE)
    bind_catalogue(origin_catalogue(un_system_enabled=False))
    assert names.lookup([_AGE]) == {_AGE: {}}


@pytest.mark.parametrize("given", [None, 5.0])
def test_a_read_ends_at_the_callers_deadline_or_the_runs_own(monkeypatch, given):
    monkeypatch.setattr(enrichment_module.time, "monotonic", lambda: 100.0)
    graph, deadlines = _graph(), []
    read = graph.node_arcs_many

    def recorded(dcids, *, deadline, **options):
        deadlines.append(deadline)
        return read(dcids, **options)

    monkeypatch.setattr(graph, "node_arcs_many", recorded)
    names = NamesByServer(EnrichmentLookup(graph), read_seconds=40.0)
    names.lookup([_KENYA], deadline=given)
    assert deadlines == [given or 140.0]
