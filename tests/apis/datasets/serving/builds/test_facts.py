"""A v2 version's facts (`builds.facts`) and its CSV's enrichment columns (`builds.files`), over
frames built in memory."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import derive_columns, stream_frame_sha256, unit_cell_from_json
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart

from dfo_apis.datasets.frames.default_enrichment import with_default_enrichment
from dfo_apis.datasets.models.manifest import (
    CoverageDimension,
    CoverageModel,
    Manifest,
    WarningModel,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import FRAME_LAYOUT
from dfo_apis.datasets.render.reshape import RenderReads, reshape_select_pivot_enrich
from dfo_apis.datasets.serving.builds import files as files_module
from dfo_apis.datasets.serving.builds.facts import (
    change_facts,
    coverage_facts,
    frame_refs,
    read_build_fields,
    series_entries,
    unit_facts,
    warning_facts,
)
from dfo_apis.datasets.serving.builds.files import (
    ENRICHMENT_SLICE_ROWS,
    NO_ENRICHMENT,
    CsvEnrichment,
    attempt_names,
    codebook,
    encode_version_files,
    enriched_chunks,
    read_codebook,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.stores.artifacts.named import GcsNamedObjects
from dfo_apis.stores.database.version_id import base_version_id
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_BILATERAL
from dfo_data_tools.indexes.code_index.model.types import CodeRow, PartyRow, WholeMarker
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.run.finish import coverage_below_scope_warning
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from tests.apis.datasets._frame_chunks import frame_chunks_of
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.stores.artifacts.conftest import FakeGCSClient
from tests.apis.v2.support import schema_errors
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row

_COLUMNS = ("stat_var", "provider", "recipient", "time_period", "value", "unit", "provenance")
_ROWS = [
    ("dcid:SV_A", "country/DEU", "country/KEN", "2020", 100.0, "USD", "p1"),
    ("dcid:SV_A", "country/DEU", "country/KEN", "2021", 80.5, "USD", "p1"),
    ("dcid:SV_A", "country/DEU", "country/KEN", "2022", 120.25, "USD", "p1"),
    ("dcid:SV_A", "dfo/G7", "country/KEN", "2020", -4.0, "USD", "p1"),
    ("dcid:SV_A", "dfo/G7", "country/KEN", "2022", 6.0, "USD", "p1"),
]
_LABELS = {
    "country/DEU": {"label": "Germany", "iso3": "DEU"},
    "country/KEN": {"label": "Kenya", "iso3": "KEN"},
    "dfo/G7": {"label": "G7"},
    "SV_A": {"label": "Aid"},
}


@pytest.mark.parametrize(
    ("unit", "basis", "label"),
    [
        ({"currency": "USD", "prices": "current"}, NativeBasis("current"), "Current US dollars"),
        (
            {
                "currency": "EUR",
                "prices": "constant",
                "base_year": 2020,
                "deflation_basis": "donor",
            },
            None,
            "Constant 2020 euros, donor prices",
        ),
        (
            {"currency": "USD", "prices": "current"},
            NativeBasis("current", currency="international"),
            "Current PPP international dollars",
        ),
        ({"numerator": "USDollar", "denominator": "USDollar"}, NativeBasis("current"), "Ratio"),
        (
            {"numerator": "MetricTon", "denominator": {"stat_var": "dcid:Count_Person"}},
            None,
            "MetricTon per person",
        ),
    ],
)
def test_the_facts_state_the_unit_that_the_data_is_in(unit, basis, label) -> None:
    rows = [(*row[:5], unit_cell_from_json(unit), *row[6:]) for row in _ROWS[:1]]
    (entry,) = series_entries(_statistics(rows), fields=_LABELS, price_basis=lambda _: basis)
    assert entry["unit"] == label


_DOLLARS = {"ref": "USDollar", "label": "Constant 2015 US dollars"}
_CONVERTED = {"currency": "USD", "prices": "constant", "base_year": 2023}


@pytest.mark.parametrize(
    ("cells", "unit"),
    [
        (["USDollar", "USDollar"], _DOLLARS),
        ([_CONVERTED], {**_CONVERTED, "label": "Constant 2023 US dollars"}),
        (["Percent"], {"ref": "Percent", "label": "Percent"}),
        (
            [{"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}],
            {
                "numerator": _DOLLARS,
                "denominator": {"stat_var": "Count_Person", "label": "person"},
            },
        ),
        (["USDollar", "Percent"], None),
        ([None], None),
    ],
    ids=["constant-prices", "converted", "percentage", "quotient", "several-units", "no-unit"],
)
def test_the_facts_state_the_one_unit_of_the_rows(cells, unit) -> None:
    rows = [
        (*row[:5], unit_cell_from_json(cell), *row[6:])
        for row, cell in zip((_ROWS[0], _ROWS[3]), cells, strict=False)
    ]
    labels = {**_LABELS, "Count_Person": {"label": "Population"}, "Percent": {"label": "Percent"}}

    stated = unit_facts(
        _statistics(rows),
        fields=labels,
        price_basis=lambda _: NativeBasis("constant", base_year=2015),
    )

    assert stated == unit
    assert not schema_errors("DescriptionUnit", stated)


def _CURRENT(_stat_var: object) -> NativeBasis:
    return NativeBasis("current")


_DATASET = "spec_" + "d" * 32


@dataclass
class _CodeIndex:
    """The members of a code index the CSV's enrichment reads."""

    codes: dict[str, CodeRow] = field(default_factory=dict)
    parties: dict[str, PartyRow] = field(default_factory=dict)
    constraints: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def declarations(self) -> dict[str, object]:
        return {
            name: SimpleNamespace(absent_reading="not_declared", plain_name=name)
            for stated in self.constraints.values()
            for name in stated
        }

    @property
    def family_by_dcid(self) -> dict[str, dict[str, str]]:
        return self.constraints

    def statvar_by_dcid(self, dcid: str) -> object:
        return SimpleNamespace(constraint_properties=self.constraints[dcid])

    def composite(self, provenance: str) -> None:
        return None

    def code_by_dcid(self, dcid: str) -> CodeRow | None:
        return self.codes.get(dcid)


def _index() -> _CodeIndex:
    return _CodeIndex(
        codes={
            "dfo/G7": CodeRow(
                dcid="dfo/G7",
                code_system="donor",
                code="20001",
                label="G7",
                synonyms=(),
                parent=None,
            )
        },
        parties={
            "country/DEU": PartyRow(
                dcid="country/DEU", kind="party", published=(("p1", "origin"),)
            ),
            "dfo/G7": PartyRow(dcid="dfo/G7", kind="total", published=(("p1", "origin"),)),
            "country/KEN": PartyRow(
                dcid="country/KEN", kind="party", published=(("p1", "destination"),)
            ),
        },
    )


def _statistics(rows=_ROWS) -> bytes:
    frame = next(frame_chunks_of(_COLUMNS, [rows])())
    sink = io.BytesIO()
    pq.write_table(compute_series_statistics_table(frame), sink)
    return sink.getvalue()


class TestChange:
    @pytest.mark.parametrize(
        ("first", "change_value", "expected"),
        [
            pytest.param(100.0, 20.3, {"change_value": 20.3, "change": 0.203}, id="rise"),
            pytest.param(214.8, -111.5, {"change_value": -111.5, "change": -0.519}, id="fall"),
            # Half-even at the third place: 0.0125 rounds to 0.012, 0.0135 to 0.014.
            pytest.param(1000.0, 12.5, {"change_value": 12.5, "change": 0.012}, id="half-even"),
            pytest.param(1000.0, 13.5, {"change_value": 13.5, "change": 0.014}, id="half-even-up"),
            pytest.param(0.0, 5.0, {"change_value": 5.0}, id="zero-first"),
            pytest.param(-4.0, 10.0, {"change_value": 10.0}, id="negative-first"),
            pytest.param(3.0, None, {}, id="one-observation"),
            # The ratio's integer digits set the precision, so a large ratio is exact.
            pytest.param(1e-30, 1.0, {"change_value": 1.0, "change": 1e30}, id="large-ratio"),
            pytest.param(1e-300, 1e300, {"change_value": 1e300}, id="past-float-range"),
            pytest.param(1e300, 1e-300, {"change_value": 1e-300, "change": 0.0}, id="tiny-ratio"),
        ],
    )
    def test_change_is_change_value_over_first_left_out_from_zero_or_below_or_unrepresentable(
        self, first, change_value, expected
    ):
        assert change_facts(first=first, change_value=change_value) == expected


class TestSeries:
    def test_every_observed_number_is_a_row_value_at_its_period(self):
        entries = series_entries(_statistics(), fields=_LABELS, price_basis=_CURRENT)

        values = {(row[1], row[3]): row[4] for row in _ROWS}
        assert [entry["label"] for entry in entries] == ["Germany, Kenya", "G7, Kenya"]
        providers = ["country/DEU", "dfo/G7"]
        for provider, entry in zip(providers, entries, strict=True):
            for member in ("first", "latest", "lowest", "highest"):
                point = entry[member]
                assert point["value"] == values[(provider, point["period"])], member
        germany, g7 = entries
        assert (germany["lowest"], germany["highest"]) == (
            {"period": "2021", "value": 80.5},
            {"period": "2022", "value": 120.25},
        )
        # 20.25 over 100 rounds half-even to 0.202.
        assert (germany["change_value"], germany["change"]) == (20.25, 0.202)
        # A first value below zero leaves `change` out and keeps `change_value`.
        assert g7["change_value"] == 10.0
        assert "change" not in g7
        # A current-prices unit reads as v1's long layout words it.
        assert germany["unit"] == "Current US dollars"

    def test_a_series_of_one_observation_has_no_change(self):
        (entry,) = series_entries(_statistics(_ROWS[:1]), fields=_LABELS, price_basis=_CURRENT)

        assert entry["first"] == entry["latest"] == {"period": "2020", "value": 100.0}
        assert "change" not in entry and "change_value" not in entry

    def test_two_variables_name_the_variable_first(self):
        rows = [*_ROWS[:1], ("dcid:SV_B", *_ROWS[0][1:])]
        labels = {**_LABELS, "SV_B": {"label": "Loans"}}

        entries = series_entries(_statistics(rows), fields=labels, price_basis=_CURRENT)

        assert [entry["label"] for entry in entries] == [
            "Aid, Germany, Kenya",
            "Loans, Germany, Kenya",
        ]


# The CSV of `test_a_large_frame_writes_the_pinned_csv_bytes_one_slice_at_a_time`, as each chunk enriched whole
# wrote it.
_LARGE_CSV_SHA256 = "dd4020b574c3c8424e7ee07c41ab0159d6a7c9722a375d85cc1c14a8519611f5"
_METHOD_COLUMNS = ("stat_var", "recipient", "time_period", "value", "measurementMethod", "unit")
_ESTIMATED = ContinuedSeries(method="Estimated", continues="Reported", provenance=None)


class TestContinuations:
    def test_an_estimate_continuation_folds_into_the_series_it_continues(self):
        rows = [
            ("dcid:SV_A", "country/KEN", "2019", 50.0, "Reported", "USD"),
            ("dcid:SV_A", "country/KEN", "2020", 100.0, "Reported", "USD"),
            ("dcid:SV_A", "country/KEN", "2021", 130.0, "Estimated", "USD"),
            # No reported row for Uganda: its estimates stay a series of their own.
            ("dcid:SV_A", "country/UGA", "2021", 7.0, "Estimated", "USD"),
        ]
        frame = next(frame_chunks_of(_METHOD_COLUMNS, [rows])())
        sink = SeriesStatisticsSink(continuing=(_ESTIMATED,))
        sink.write(compute_series_statistics_table(frame))
        finished = sink.finish()
        labels = {**_LABELS, "country/UGA": {"label": "Uganda"}}

        entries = series_entries(
            finished.data, fields=labels, price_basis=_CURRENT, continuing=(_ESTIMATED,)
        )

        assert len(entries) == finished.figures.series == 2
        kenya, uganda = entries
        assert kenya["label"] == "Kenya"
        assert (kenya["first"], kenya["latest"]) == (
            {"period": "2019", "value": 50.0},
            {"period": "2021", "value": 130.0},
        )
        assert (kenya["lowest"], kenya["highest"]) == (
            {"period": "2019", "value": 50.0},
            {"period": "2021", "value": 130.0},
        )
        assert (kenya["change_value"], kenya["change"]) == (80.0, 1.6)
        assert uganda["label"] == "Uganda"
        assert uganda["first"] == uganda["latest"] == {"period": "2021", "value": 7.0}
        assert "change_value" not in uganda


class TestUnitLabels:
    def test_a_named_native_unit_is_read_and_labelled_from_the_graph(self):
        rows = [(*row[:5], "TonnesOfCarbonDioxide", row[6]) for row in _ROWS[:2]]
        chunks = frame_chunks_of(_COLUMNS, [rows])
        labels = {**_LABELS, "TonnesOfCarbonDioxide": {"label": "Tonnes of CO2"}}

        refs = frame_refs(chunks)
        (entry,) = series_entries(_statistics(rows), fields=labels, price_basis=_CURRENT)

        assert "TonnesOfCarbonDioxide" in refs
        composed = ComposedUnit("USDollar", StatVarPart("dcid:Count_Person"))
        rows = [(*rows[0][:5], composed, rows[0][6])]
        assert {"USDollar", "Count_Person"} <= set(frame_refs(frame_chunks_of(_COLUMNS, [rows])))
        assert entry["unit"] == "Tonnes of CO2"


class _NamesGraph:
    """A graph whose read of several properties answers `first` and whose read of `name` alone
    answers `second`, or raises it. `asked` records each read's refs and properties."""

    def __init__(self, first: dict, second: dict | Exception) -> None:
        self.first = first
        self.second = second
        self.asked: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def generation_stamp(self) -> GenerationStamp:
        return GenerationStamp(token="t")

    def node_arcs_many(self, refs, *, properties, **_):
        self.asked.append((tuple(refs), tuple(properties)))
        answer = self.second if tuple(properties) == ("name",) else self.first
        if isinstance(answer, Exception):
            raise answer
        return {ref: {"name": answer[ref]} if ref in answer else {} for ref in refs}


class TestBuildFields:
    def test_a_node_the_first_read_leaves_unnamed_is_asked_for_again_by_name_alone(self):
        graph = _NamesGraph({"country/KEN": ("Kenya",)}, {"country/NGA": ("Nigeria",)})
        refs = ["country/KEN", "country/NGA", "Org_Unnamed"]

        fields = read_build_fields(EnrichmentLookup(graph), refs, deadline=None)  # ty: ignore[invalid-argument-type]

        assert {ref: read.get("label") for ref, read in fields.items()} == {
            "country/KEN": "Kenya",
            "country/NGA": "Nigeria",
            # Neither read names it, so it has no label and the build goes on.
            "Org_Unnamed": None,
        }
        assert [asked for asked in graph.asked if asked[1] == ("name",)] == [
            (("country/NGA", "Org_Unnamed"), ("name",))
        ]

    def test_a_series_the_graph_misnames_has_its_publishers_name_on_v2_alone(self):
        gdp = "worldBank/NY_GDP_MKTP_KD"
        graph = _NamesGraph({gdp: ("GDP (constant 2010 US$)",)}, {})
        enrichment = EnrichmentLookup(graph)  # ty: ignore[invalid-argument-type]

        fields = read_build_fields(enrichment, [gdp], deadline=None)

        assert fields[gdp]["label"] == "GDP (constant 2015 US$)"
        # `/api` reads the same cache.
        assert enrichment.lookup([gdp])[gdp]["label"] == "GDP (constant 2010 US$)"

    def test_a_composite_source_which_the_graph_lacks_has_its_declared_name(self):
        graph = _NamesGraph({}, {})

        fields = read_build_fields(EnrichmentLookup(graph), [DAC2A_BILATERAL], deadline=None)  # ty: ignore[invalid-argument-type]

        assert fields[DAC2A_BILATERAL]["label"] == DECLARED_COMPOSITES[DAC2A_BILATERAL].label

    def test_a_source_has_the_name_its_citation_gives_it_in_the_rows_and_the_codebook(self):
        source = "dc/base/WorldDevelopmentIndicators"
        graph = _NamesGraph({source: ("WorldDevelopmentIndicators",)}, {})
        listed = provenance_row(source, "base", name="World Development Indicators")
        chunks = frame_chunks_of(_COLUMNS, [[(*_ROWS[0][:6], source)]])

        with bound_catalogue(FakeCatalogue(provenances={source: listed})):
            fields = read_build_fields(EnrichmentLookup(graph), [source], deadline=None)  # ty: ignore[invalid-argument-type]
        enrichment = CsvEnrichment(fields=fields, code_index=None)
        [table] = enriched_chunks(chunks(), enrichment)
        [row] = table.rows
        codes = read_codebook(codebook(chunks(), enrichment)).codes

        assert row[table.columns.index("provenance_label")] == listed.name
        assert {code.label for code in codes if code.code == source} == {listed.name}

    def test_a_graph_that_names_every_node_is_read_once(self):
        graph = _NamesGraph({"country/KEN": ("Kenya",)}, GraphReadError("unread"))

        read_build_fields(EnrichmentLookup(graph), ["country/KEN"], deadline=None)  # ty: ignore[invalid-argument-type]

        assert len(graph.asked) == 1


class TestMethodLabels:
    def test_a_measurement_method_is_read_so_the_codebook_labels_it(self):
        rows = [
            ("dcid:SV_A", "country/KEN", "2019", 50.0, "Reported", "USD"),
            ("dcid:SV_A", "country/KEN", "2020", 60.0, "dcid:Estimated", "USD"),
        ]
        chunks = frame_chunks_of(_METHOD_COLUMNS, [rows])
        fields = {"Reported": {"label": "Reported by the donor"}}

        refs = frame_refs(chunks)
        stored = read_codebook(codebook(chunks(), CsvEnrichment(fields=fields, code_index=None)))

        assert {"Reported", "Estimated"} <= set(refs)
        labels = {entry.code: entry.label for entry in stored.codes}
        assert labels["Reported"] == "Reported by the donor"


def _csv_and_parquet(fields) -> tuple[list[list[str]], bytes, str]:
    client = FakeGCSClient()
    objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
    chunks = frame_chunks_of(_COLUMNS, [_ROWS[:2], _ROWS[2:]])
    rows_sha256 = stream_frame_sha256(chunks())
    version_id = base_version_id(dataset_id=_DATASET, rows_sha256=rows_sha256)
    files = write_version_files(
        chunks,
        version_id=version_id,
        job_id="job_1",
        attempt=1,
        objects=objects,
        grant=grant_for(objects, *attempt_names(version_id=version_id, job_id="job_1", attempt=1)),
        enrichment=CsvEnrichment(fields=fields, code_index=_index()),  # ty: ignore[invalid-argument-type]
    )
    stored = client.bucket("working").objects
    text = stored[files["csv"].object_name].decode()
    return list(csv.reader(io.StringIO(text))), stored[files["parquet"].object_name], rows_sha256


class TestCsvEnrichment:
    def test_every_role_has_its_label_node_id_code_and_party_kind(self):
        (header, *lines), parquet, _ = _csv_and_parquet(_LABELS)

        enrichment = [
            "stat_var_label",
            "provider_label",
            "provider_code",
            "provider_code_system",
            "provider_party_kind",
            "provider_type",
            "provider_party_class",
            "provider_party_whole",
            "recipient_label",
            "recipient_code",
            "recipient_code_system",
            "recipient_party_kind",
            "recipient_type",
            "recipient_party_class",
            "recipient_party_whole",
            "unit_label",
            "measurementMethod_label",
            "provenance_label",
            "currency",
            "price_basis",
            "base_year",
        ]
        frame_columns = pq.read_table(io.BytesIO(parquet)).column_names
        assert set(_COLUMNS) <= set(frame_columns)
        assert header == [*frame_columns, *enrichment]
        cells = [dict(zip(header, line, strict=True)) for line in lines]
        assert [
            (
                cell["provider"],
                cell["provider_label"],
                cell["provider_code"],
                cell["provider_code_system"],
            )
            for cell in cells
        ] == [
            ("country/DEU", "Germany", "DEU", "iso3166-1-alpha3"),
            ("country/DEU", "Germany", "DEU", "iso3166-1-alpha3"),
            ("country/DEU", "Germany", "DEU", "iso3166-1-alpha3"),
            # A code the code index lists gives the publisher's code.
            ("dfo/G7", "G7", "20001", "oecd-dac"),
            ("dfo/G7", "G7", "20001", "oecd-dac"),
        ]
        # The CSV states each variable as its bare dcid; the canonical Parquet keeps the
        # frame grammar's prefix.
        assert {cell["stat_var"] for cell in cells} == {"SV_A"}
        # The variable's graph name is read under its bare dcid.
        assert {cell["stat_var_label"] for cell in cells} == {"Aid"}
        assert set(pq.read_table(io.BytesIO(parquet)).column("stat_var").to_pylist()) == {
            "dcid:SV_A"
        }
        assert [cell["provider_party_kind"] for cell in cells] == [
            "party",
            "party",
            "party",
            "total",
            "total",
        ]
        assert {
            (cell["recipient_label"], cell["recipient_code"], cell["recipient_party_kind"])
            for cell in cells
        } == {("Kenya", "KEN", "party")}
        # The canonical Parquet keeps the frame's columns, with no label.
        assert not any(column.endswith(("_label", "_code", "_kind")) for column in frame_columns)

    def test_other_labels_change_the_csv_and_neither_the_rows_nor_the_id(self):
        first_csv, first_parquet, first_rows = _csv_and_parquet(_LABELS)
        renamed = {**_LABELS, "country/KEN": {"label": "Kenya (renamed)", "iso3": "KEN"}}
        second_csv, second_parquet, second_rows = _csv_and_parquet(renamed)

        assert first_csv != second_csv
        assert (first_parquet, first_rows) == (second_parquet, second_rows)
        assert base_version_id(dataset_id=_DATASET, rows_sha256=first_rows) == base_version_id(
            dataset_id=_DATASET, rows_sha256=second_rows
        )

    def test_a_failed_label_read_leaves_label_and_iso3_cells_empty(self):
        (header, *lines), _, _ = _csv_and_parquet({})

        cells = [dict(zip(header, line, strict=True)) for line in lines]
        assert {cell["recipient_label"] for cell in cells} == {""}
        assert {cell["provider_code"] for cell in cells} == {"", "20001"}

    def test_a_large_frame_writes_the_pinned_csv_bytes_one_slice_at_a_time(self, monkeypatch):
        """A frame past one enrichment slice, with a first chunk past it too, in chunks the
        slices do not divide. No more than one slice of rows is enriched at once."""
        enriched: list[int] = []
        fill = files_module.fill_lookup_columns

        def _fill(table, **options):
            enriched.append(table.num_rows)
            return fill(table, **options)

        monkeypatch.setattr(files_module, "fill_lookup_columns", _fill)
        rows = [
            ("dcid:SV_A", provider, f"country/R{recipient:03d}", str(year), 1.5 * year, "USD", "p1")
            for provider in ("country/DEU", "dfo/G7")
            for recipient in range(350)
            for year in range(2000, 2030)
        ]
        chunks = frame_chunks_of(_COLUMNS, [rows[:12_000], rows[12_000:]])
        client = FakeGCSClient()
        version_id = base_version_id(dataset_id=_DATASET, rows_sha256="0" * 64)
        files = write_version_files(
            chunks,
            version_id=version_id,
            job_id="job_1",
            attempt=1,
            objects=GcsNamedObjects(client=client, bucket="working", tier="working"),  # ty: ignore[invalid-argument-type]
            grant=grant_for(
                "working", *attempt_names(version_id=version_id, job_id="job_1", attempt=1)
            ),
            enrichment=CsvEnrichment(fields=_LABELS, code_index=_index()),  # ty: ignore[invalid-argument-type]
        )

        assert files["csv"].sha256 == _LARGE_CSV_SHA256
        # The named Parquet and the CSV each read the frame once.
        assert sum(enriched) == 2 * len(rows)
        assert max(enriched) == ENRICHMENT_SLICE_ROWS


_FLOW_COLUMNS = (
    "stat_var",
    "financingProvider",
    "financingRecipient",
    "time_period",
    "value",
    "unit",
    "provenance",
)
_FLOW_ROWS = [
    ("dcid:SV_A", "country/DEU", "country/KEN", "2020", 100.0, "USD", "p1"),
    ("dcid:SV_A", "dfo/G7", "country/KEN", "2021", 6.0, "USD", "p1"),
    ("dcid:SV_A", "dfo/OfficialDonors", "nuts/FI2", "2022", 7.0, "USD", "p1"),
]
_FLOW_FIELDS = {
    "country/DEU": {"label": "Germany", "iso3": "DEU", "type": "Country"},
    "country/KEN": {"label": "Kenya", "iso3": "KEN", "type": "Country"},
    "nuts/FI2": {"label": "Åland", "type": "AdministrativeArea1,Country,EurostatNUTS1"},
    "dfo/G7": {"label": "G7"},
}
_FLOW_PARTIES = {
    "country/DEU": PartyRow(
        dcid="country/DEU", kind="party", party_class="official", published=(("p1", "origin"),)
    ),
    "dfo/G7": PartyRow(dcid="dfo/G7", kind="total", published=(("p1", "origin"),)),
    "dfo/OfficialDonors": PartyRow(
        dcid="dfo/OfficialDonors",
        kind="total",
        party_class="official",
        published=(("p1", "origin"),),
        whole=(WholeMarker(dataset="p1", covers=("official",)),),
    ),
    "country/KEN": PartyRow(
        dcid="country/KEN",
        kind="party",
        party_class="official",
        published=(("p1", "destination"),),
    ),
}


class _Lookup:
    """The graph fields of every node, as `EnrichmentLookup.lookup` returns them."""

    def lookup(self, refs, *, deadline=None):
        return {ref: _FLOW_FIELDS.get(ref, {}) for ref in refs}


def _v1_default_enrichment() -> dict[str, list[str]]:
    """The cells a v1 mint's `options.enrichment: "default"` gives the flow rows: its
    columns resolved against the frame's roles and rendered as a frame-layout file."""
    roles = ("financingProvider", "financingRecipient")
    columns = with_default_enrichment(None, roles=roles)
    assert columns is not None
    table = reshape_select_pivot_enrich(
        ReshapeTable(columns=_FLOW_COLUMNS, rows=tuple(_FLOW_ROWS)),  # ty: ignore[invalid-argument-type]
        decode_plan=None,
        options=MintOptions(format="parquet", bundle=False, layout=FRAME_LAYOUT, columns=columns),
        entity_columns=roles,
        reads=RenderReads(
            enrichment=_Lookup(),  # ty: ignore[invalid-argument-type]
            parties=_FLOW_PARTIES,
            known={},
            deadline=None,
        ),
        pivot_max_output_cells=0,
        warnings=[],
        collapse=None,
        code_index=None,
    ).table
    added = [name for name in table.columns if name not in _FLOW_COLUMNS]
    return {
        name: ["" if row[i] is None else str(row[i]) for row in table.rows]
        for i, name in enumerate(table.columns)
        if name in added
    }


@pytest.mark.parametrize(
    ("provider", "recipient"),
    [("financingProvider", "financingRecipient"), ("provider", "recipient")],
    ids=["graph-roles", "bare-roles"],
)
def test_the_csv_has_each_place_roles_v1_type_kind_class_and_whole_cells(provider, recipient):
    """A frame's flow roles get v1's default enrichment of their graph property, so a
    `recipient` column has the cells a v1 mint gives `financingRecipient`."""
    renamed = {"financingProvider": provider, "financingRecipient": recipient}
    columns = tuple(renamed.get(column, column) for column in _FLOW_COLUMNS)
    client = FakeGCSClient()
    objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
    version_id = "cv_" + "b" * 32
    files = write_version_files(
        frame_chunks_of(columns, [_FLOW_ROWS]),
        version_id=version_id,
        job_id="job_1",
        attempt=1,
        objects=objects,
        grant=grant_for(objects, *attempt_names(version_id=version_id, job_id="job_1", attempt=1)),
        enrichment=CsvEnrichment(
            fields=_FLOW_FIELDS,
            code_index=_CodeIndex(parties=_FLOW_PARTIES),  # ty: ignore[invalid-argument-type]
        ),
    )
    text = client.bucket("working").objects[files["csv"].object_name].decode()
    header, *lines = list(csv.reader(io.StringIO(text)))
    cells = {name: [line[i] for line in lines] for i, name in enumerate(header)}

    v1 = _v1_default_enrichment()
    fields = ("type", "party_kind", "party_class", "party_whole")
    assert set(v1) == {f"{role}_{field}" for role in renamed for field in fields}
    assert {
        f"{graph}_{field}": cells[f"{role}_{field}"]
        for graph, role in renamed.items()
        for field in fields
    } == v1
    assert cells[f"{recipient}_type"] == [
        "Country",
        "Country",
        "AdministrativeArea1,Country,EurostatNUTS1",
    ]
    assert cells[f"{provider}_party_whole"] == ["false", "false", "true"]
    assert header[-13:] == [
        *(
            f"{recipient}_{field}"
            for field in (
                "label",
                "code",
                "code_system",
                "party_kind",
                "type",
                "party_class",
                "party_whole",
            )
        ),
        "unit_label",
        "measurementMethod_label",
        "provenance_label",
        "currency",
        "price_basis",
        "base_year",
    ]


_CRS_VARIABLE = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)
_CRS_VARIABLE_OF_NO_MODALITY = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSPurposeCode11110_Nominal"
)
_BROKEN_DOWN = {
    "crsCooperationModality": ("CRSCooperationModalityA01", None),
    "crsPurpose": ("CRSPurposeCode11330", "CRSPurposeCode11110"),
    "crsTypeOfFinance": ("CRSTypeOfFinance110", "CRSTypeOfFinance110"),
    "crsTypeOfFlow": ("CRSTypeOfFlow10", "CRSTypeOfFlow10"),
}


def _named_rows(chunks, **enrichment) -> tuple[list[dict], dict[str, str]]:
    """The rows of the named Parquet of `chunks`, which its CSV states too, and the codebook's
    label of each code."""
    files = encode_version_files(
        chunks,
        enrichment=CsvEnrichment(code_index=load_index(INDEX_FIXTURE), **enrichment),
        formats=("data", "csv", "codes"),
    )
    rows = pq.read_table(io.BytesIO(files["data"])).to_pylist()
    assert [
        {name: "" if cell is None else str(cell) for name, cell in row.items()} for row in rows
    ] == list(csv.DictReader(io.StringIO(files["csv"].decode())))
    return rows, {entry.code: entry.label for entry in read_codebook(files["codes"]).codes}


def test_the_files_state_the_code_of_each_property_the_variables_are_broken_down_by():
    rows, codes = _named_rows(
        frame_chunks_of(
            _COLUMNS,
            [
                [
                    (f"dcid:{variable}", *_ROWS[0][1:])
                    for variable in (_CRS_VARIABLE, _CRS_VARIABLE_OF_NO_MODALITY)
                ]
            ],
        ),
        fields={},
    )

    by_variable = {row["stat_var"]: row for row in rows}
    stated = [by_variable[each] for each in (_CRS_VARIABLE, _CRS_VARIABLE_OF_NO_MODALITY)]
    for name, expected in _BROKEN_DOWN.items():
        assert tuple(row[name] for row in stated) == expected
        for row in stated:
            if row[name] is None:
                assert row[f"{name}_label"] == "not_declared"
            else:
                assert row[f"{name}_label"] == codes[row[name]] != row[name]
    names = list(rows[0])
    assert names[-11:] == [
        *(name for each in _BROKEN_DOWN for name in (each, f"{each}_label")),
        "currency",
        "price_basis",
        "base_year",
    ]


def test_a_calculation_s_own_column_of_codes_has_the_name_the_other_files_give_it():
    columns = ("stat_var", "stat_var_crsPurpose", *_COLUMNS[2:])
    code = "CRSPurposeCode11330"
    rows, codes = _named_rows(
        frame_chunks_of(columns, [[("dcid:Derived", code, *_ROWS[0][2:])]]),
        fields={code: {"label": "vocational training (CRS Purpose)"}},
    )

    (row,) = rows
    assert not [name for name in row if name.startswith("stat_var_crs")]
    assert (row["crsPurpose"], row["crsPurpose_label"], row["crsPurpose_code"]) == (
        code,
        "vocational training",
        "11330",
    )
    assert codes[code] == "vocational training"


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("USDollar", ("USDollar", "USD", "constant", 2015)),
        (
            {"currency": "EUR", "prices": "constant", "base_year": 2020},
            ("CurrencyEUR", "EUR", "constant", 2020),
        ),
        (
            {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
            ("USDollar/Count_Person", "USD", "constant", 2015),
        ),
        ({"numerator": "USDollar", "denominator": "USDollar"}, ("USDollar/USDollar", *[None] * 3)),
        ("Percent", ("Percent", None, None, None)),
        (None, (None, None, None, None)),
    ],
    ids=["native", "converted", "quotient", "ratio", "no-money", "no-unit"],
)
def test_the_files_state_a_unit_as_its_code_and_the_parts_of_money(cell, expected):
    unit = unit_cell_from_json(cell)
    (row,), codes = _named_rows(
        frame_chunks_of(_COLUMNS, [[(*_ROWS[0][:5], unit, _ROWS[0][6])]]),
        fields={},
        price_basis=lambda _: NativeBasis("constant", base_year=2015),
    )

    assert tuple(row[name] for name in ("unit", "currency", "price_basis", "base_year")) == expected
    assert (row["unit"] in codes) == (expected[0] is not None and "/" not in expected[0])


_TRIAL_FIXTURE = Path(__file__).resolve().parents[5] / "contract" / "v2" / "fixtures" / "V02.json"


def test_the_trial_csv_of_a_dac2a_version_is_the_writers():
    """The CSV the trial mock serves for its DAC2a version, which
    `contract/v2/test_trial_conformance.py` pins, is the file this writer stores for its row."""
    (trial,) = [
        entry["csv"]
        for entry in json.loads(_TRIAL_FIXTURE.read_text())["versions"].values()
        if entry.get("csv")
    ]
    columns = derive_columns(["financingProvider", "financingRecipient"])
    cells = {
        "stat_var": "dcid:Amount_FinancialFlow_Disbursement_DAC2aAidType206_Nominal",
        "financingProvider": "country/DEU",
        "financingRecipient": "country/KEN",
        "time_period": "2022",
        "value": 301250000.0,
        "unit": "USD",
        "provenance": "provenance/OECDDAC2A",
    }
    dataset = "provenance/OECDDAC2A"
    index = _CodeIndex(
        codes={
            "country/DEU": CodeRow(
                dcid="country/DEU",
                code_system="donor",
                code="5",
                label="Germany",
                synonyms=(),
                parent=None,
            ),
            "DAC2aAidType206": CodeRow(
                dcid="DAC2aAidType206",
                code_system="dac2aAidType",
                code="206",
                label="official development assistance",
                synonyms=(),
                parent=None,
            ),
        },
        constraints={cells["stat_var"].removeprefix("dcid:"): {"dac2aAidType": "DAC2aAidType206"}},
        parties={
            "country/DEU": PartyRow(
                dcid="country/DEU",
                kind="party",
                party_class="official",
                published=((dataset, "origin"),),
            ),
            "country/KEN": PartyRow(
                dcid="country/KEN",
                kind="party",
                party_class="official",
                published=((dataset, "destination"),),
            ),
        },
    )
    fields = {
        "Amount_FinancialFlow_Disbursement_DAC2aAidType206_Nominal": {
            "label": "Official development assistance"
        },
        "country/DEU": {"label": "Germany", "iso3": "DEU", "type": "Country"},
        "country/KEN": {"label": "Kenya", "iso3": "KEN", "type": "Country"},
        "provenance/OECDDAC2A": {"label": "OECD DAC2a"},
    }
    client = FakeGCSClient()
    objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
    version_id = "cv_" + "c" * 32
    files = write_version_files(
        frame_chunks_of(columns, [[tuple(cells.get(column) for column in columns)]]),
        version_id=version_id,
        job_id="job_1",
        attempt=1,
        objects=objects,
        grant=grant_for(objects, *attempt_names(version_id=version_id, job_id="job_1", attempt=1)),
        enrichment=CsvEnrichment(  # ty: ignore[invalid-argument-type]
            fields=fields,
            code_index=index,
            price_basis=_CURRENT,
        ),
    )
    written = client.bucket("working").objects[files["csv"].object_name].decode()
    assert written.splitlines() == trial.splitlines()


_FRAME_VECTOR = (
    Path(__file__).resolve().parents[5]
    / "contract"
    / "vectors"
    / "frame"
    / "frame-basic-single-row.json"
)
# The `cv_` of the vector's rows under `_DATASET`, computed before served files stated bare
# dcids and code systems.
_PINNED_VERSION_ID = "cv_34aa538b562b0646d618ea43fcd04da1"


def test_served_files_state_bare_dcids_and_leave_the_hashed_rows_and_their_id_as_they_were():
    vector = json.loads(_FRAME_VECTOR.read_text())
    columns = tuple(vector["expected_columns"])
    rows = [tuple(row.get(column) for column in columns) for row in vector["rows"]]
    chunks = frame_chunks_of(columns, [rows])

    rows_sha256 = stream_frame_sha256(chunks())
    stored = encode_version_files(
        chunks, enrichment=NO_ENRICHMENT, formats=("parquet", "data", "csv")
    )

    assert rows_sha256 == vector["expected_frame_sha256"]
    assert base_version_id(dataset_id=_DATASET, rows_sha256=rows_sha256) == _PINNED_VERSION_ID
    header, line = list(csv.reader(io.StringIO(stored["csv"].decode())))
    assert dict(zip(header, line, strict=True))["stat_var"] == "MalariaGrantDisbursements"
    parquet = pq.read_table(io.BytesIO(stored["parquet"]))
    assert parquet.column("stat_var").to_pylist() == ["dcid:MalariaGrantDisbursements"]
    named = pq.read_table(io.BytesIO(stored["data"]))
    assert named.column("stat_var").to_pylist() == ["MalariaGrantDisbursements"]
    # The canonical file, which `format=frame` serves, reproduces the id; the named one cannot.
    canonical = read_canonical_frame(stored["parquet"])
    assert stream_frame_sha256(iter((canonical,))) == rows_sha256


@pytest.mark.parametrize("countries_fallback", [None, False, True])
def test_a_coverage_caution_states_its_reasons(countries_fallback):
    stated = coverage_below_scope_warning(
        ["country/SOM"],
        countries_fallback=bool(countries_fallback),
        off_cadence=(),
        out_of_window=("SV_a",),
        unserved_members=(),
        member_count=2,
        years=({"start": 2020, "end": 2030}, {"start": 2020, "end": 2024}),
    )
    manifest = cast("Manifest", SimpleNamespace(warnings=[WarningModel.model_validate(stated)]))

    [warning] = warning_facts(
        manifest,
        countries_fallback=countries_fallback,
        fields={"country/SOM": {"label": "Somalia"}},
    )

    assert not schema_errors("Warning", warning)
    if countries_fallback is None:
        # No v1 record tells the countries with data from every country.
        assert "params" not in warning
        return
    assert warning["params"] == {
        "reasons": [
            *(["countries_with_data"] if countries_fallback else []),
            "years_without_data",
            "places_without_data",
            "series_without_data",
        ],
        "places": [{"id": "country/SOM", "label": "Somalia"}],
        "count": 1,
    }


@pytest.mark.parametrize(
    ("roles", "places"),
    [
        ({"provider": 3}, {}),
        ({"provider": 3, "recipient": 2}, {"places": 2}),
        ({"observationAbout": 0}, {"places": 0}),
    ],
    ids=["providers-alone", "a-flow", "no-place-with-rows"],
)
def test_a_version_counts_places_only_where_its_rows_name_them(roles, places):
    dimensions = [
        CoverageDimension(label=role, count=n) for role, n in (roles | {"years": 4}).items()
    ]
    manifest = cast(
        Manifest, SimpleNamespace(coverage=CoverageModel(rows=8, dimensions=dimensions))
    )
    facts = coverage_facts(manifest, series=1, judged=True, span=("2020", "2023"))
    assert {k: v for k, v in facts.items() if k == "places"} == places
