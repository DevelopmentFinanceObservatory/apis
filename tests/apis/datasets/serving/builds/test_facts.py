"""A v2 version's facts (`builds.facts`) and its CSV's enrichment columns (`builds.files`), over
frames built in memory."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import stream_frame_sha256

from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.serving.builds import files as files_module
from dfo_apis.datasets.serving.builds.facts import change_facts, frame_refs, series_entries
from dfo_apis.datasets.serving.builds.files import (
    ENRICHMENT_SLICE_ROWS,
    CsvEnrichment,
    attempt_names,
    codebook,
    read_codebook,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.version_id import base_version_id
from dfo_apis.stores.artifacts.named import GcsNamedObjects
from dfo_data_tools.indexes.code_index.model.types import CodeRow, PartyRow
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets._frame_chunks import frame_chunks_of
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.stores.artifacts.conftest import FakeGCSClient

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
_CURRENT = native_price_basis(None, resolved_stat_var_refs=[], shape_qualifier="Nominal")
_DATASET = "spec_" + "d" * 32


@dataclass
class _CodeIndex:
    """The two members of a code index the CSV's enrichment reads."""

    codes: dict[str, CodeRow] = field(default_factory=dict)
    parties: dict[str, PartyRow] = field(default_factory=dict)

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
_LARGE_CSV_SHA256 = "9a4832cb2a2f00f2911e242a184868d52463028a9b2044356bbc33eea9df7faa"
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
        assert entry["unit"] == "Tonnes of CO2"


class TestMethodLabels:
    def test_a_measurement_method_is_read_so_the_codebook_labels_it(self):
        rows = [
            ("dcid:SV_A", "country/KEN", "2019", 50.0, "Reported", "USD"),
            ("dcid:SV_A", "country/KEN", "2020", 60.0, "dcid:Estimated", "USD"),
        ]
        chunks = frame_chunks_of(_METHOD_COLUMNS, [rows])
        fields = {"Reported": {"label": "Reported by the donor"}}

        refs = frame_refs(chunks)
        stored = read_codebook(codebook(chunks(), fields))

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
            "provider_label",
            "provider_code",
            "provider_party_kind",
            "recipient_label",
            "recipient_code",
            "recipient_party_kind",
        ]
        frame_columns = pq.read_table(io.BytesIO(parquet)).column_names
        assert set(_COLUMNS) <= set(frame_columns)
        assert header == [*frame_columns, *enrichment]
        cells = [dict(zip(header, line, strict=True)) for line in lines]
        assert [
            (cell["provider"], cell["provider_label"], cell["provider_code"]) for cell in cells
        ] == [
            ("country/DEU", "Germany", "DEU"),
            ("country/DEU", "Germany", "DEU"),
            ("country/DEU", "Germany", "DEU"),
            # A code the code index lists gives the publisher's code.
            ("dfo/G7", "G7", "20001"),
            ("dfo/G7", "G7", "20001"),
        ]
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
        assert sum(enriched) == len(rows)
        assert max(enriched) == ENRICHMENT_SLICE_ROWS
