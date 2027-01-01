"""`later_files` and the codebook (`files.codebook`) over stored files built in memory."""

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frictionless
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar.frame import Frame

from dfo_apis.datasets.serving.builds.files import (
    NO_ENRICHMENT,
    CsvEnrichment,
    codebook,
    encode_version_files,
    read_codebook,
)
from dfo_apis.datasets.serving.builds.later_files import (
    BundleInputs,
    _sources,
    csv_table_schema,
    write_bundle,
    write_xlsx,
)
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, Version
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.materialise.download.bundle_columns import (
    TableScan,
    column_docs,
    summary_line,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index


def test_an_xlsx_strips_a_header_and_a_cell_a_workbook_cannot_hold():
    named = io.BytesIO()
    pq.write_table(
        pa.table({"value": [1.0], "unit": ["Per\x01son"], "recipient\x01_label": ["Kenya"]}), named
    )
    sink = io.BytesIO()

    write_xlsx(named.getvalue(), facts={}, sink=sink)

    sheet = openpyxl.load_workbook(io.BytesIO(sink.getvalue()))["data"]
    assert [[cell.value for cell in row] for row in sheet.iter_rows()] == [
        ["value", "unit", "recipient_label"],
        [1.0, "Person", "Kenya"],
    ]


@pytest.mark.parametrize(
    ("periods", "cells"),
    [(["2020", "2021"], [2020, 2021]), (["2020", "2021-03"], ["2020", "2021-03"])],
)
def test_an_xlsx_has_numbers_for_periods_that_are_all_years(periods, cells):
    named = io.BytesIO()
    pq.write_table(pa.table({"time_period": periods, "value": [1.0, 2.0]}), named)
    sink = io.BytesIO()

    write_xlsx(named.getvalue(), facts={}, sink=sink)

    sheet = openpyxl.load_workbook(io.BytesIO(sink.getvalue()))["data"]
    assert [row[0].value for row in sheet.iter_rows(min_row=2)] == cells


def _frame(rows: int) -> Frame:
    return Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": f"dcid:Count_Person_{index}",
                "observationAbout": "dcid:country/KEN" if index % 2 else "dcid:Org_A",
                "time_period": str(2000 + index % 20),
                "value": float(index),
                "unit": "dcid:USD",
            }
            for index in range(rows)
        ],
    )


class _CountedReads(io.BytesIO):
    """A reader that counts the bytes its reads return."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.returned = 0

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.returned += len(data)
        return data

    def readinto(self, buffer) -> int:
        count = super().readinto(buffer)
        self.returned += count
        return count


def test_the_bundle_s_table_schema_comes_from_the_parquet_footer_alone():
    stored = encode_version_files(
        lambda: iter((_frame(60_000),)), enrichment=NO_ENRICHMENT, formats=("parquet", "csv")
    )
    parquet = _CountedReads(stored["parquet"])
    header = next(csv.reader(io.StringIO(stored["csv"].decode())))

    schema = csv_table_schema(parquet, header)

    types = {field["name"]: field["type"] for field in schema["fields"]}
    assert list(types) == header
    # The CSV writer's types: `value` a number, every other column text, an empty one included.
    assert types["value"] == "number"
    assert types["measurementMethod"] == types["observationAbout_label"] == "string"
    assert types["unit_label"] == "string"
    assert len(stored["parquet"]) > 300_000
    assert parquet.returned < 100_000


def test_the_table_schema_states_the_columns_a_stored_csv_has():
    """A stored CSV with no `stat_var_label` or `unit_label` column has a schema of the columns it
    has; one whose columns the writer does not write is refused."""
    stored = encode_version_files(
        lambda: iter((_frame(10),)), enrichment=NO_ENRICHMENT, formats=("parquet", "csv")
    )
    header = next(csv.reader(io.StringIO(stored["csv"].decode())))
    without = [name for name in header if name not in ("stat_var_label", "unit_label")]
    assert len(without) == len(header) - 2

    schema = csv_table_schema(io.BytesIO(stored["parquet"]), without)

    assert [field["name"] for field in schema["fields"]] == without
    with pytest.raises(ValueError, match="enrichment"):
        csv_table_schema(io.BytesIO(stored["parquet"]), [*header, "unknown_column"])
    with pytest.raises(ValueError, match="enrichment"):
        csv_table_schema(io.BytesIO(stored["parquet"]), [header[1], header[0], *header[2:]])


def test_a_codebook_documents_the_frame_as_a_scan_of_its_rows_does():
    frame = _frame(40)
    fields = {
        "Org_A": {"label": "Org A", "type": "Organization"},
        "country/KEN": {"label": "Kenya", "type": "Place"},
    }
    direct = TableScan(role_columns=["observationAbout"])
    for _ in direct.observe((frame,)):
        pass

    stored = read_codebook(codebook(iter((frame,)), CsvEnrichment(fields=fields, code_index=None)))

    assert column_docs(stored.scan, code_system_names={}) == column_docs(
        direct, code_system_names={}
    )
    assert summary_line((stored.scan,), codes=stored.codes) == summary_line(
        (direct,), codes=stored.codes
    )
    kinds = {entry.code: (entry.label, entry.kind) for entry in stored.codes}
    assert kinds["dcid:Org_A"] == ("Org A", "organisation")
    assert kinds["dcid:country/KEN"] == ("Kenya", "place")


class _Files:
    """`later_files.StoredFiles` over files in memory."""

    def __init__(self, stored: Mapping[FileFormat, bytes]) -> None:
        self._stored = stored

    def read(self, file_format: FileFormat) -> bytes:
        return self._stored[file_format]

    def open(self, file_format: FileFormat) -> io.BytesIO:
        return io.BytesIO(self._stored[file_format])


def test_a_bundle_keeps_every_source_its_version_cites():
    """Two sources share a name, and nothing is recorded of one, whose input's row is gone. The
    other was renamed since."""
    documented = {"attribution": "Cite A."}
    recorded = [{"ref": "a", "label": "New name", "documentation": documented}]
    cited = [{"source": "Aid", "ref": "a"}, {"source": "Aid", "ref": "b", "attribution": "Cite B."}]

    for facts, texts in (
        (cited, {"a": "Cite A.", "b": "Cite B."}),
        ([{"source": "New name"}], {"a": "Cite A."}),
        # The input was built again since with another text.
        ([{"source": "Aid", "ref": "a", "attribution": "As cited."}], {"a": "As cited."}),
    ):
        sources = _sources({"citation": facts}, recorded)
        assert {each.ref: each.documentation.attribution for each in sources} == texts


def _row(stat_var: str, provider: str, **cells: object) -> dict[str, object]:
    return {
        "stat_var": stat_var,
        "financingProvider": provider,
        "financingRecipient": "country/KEN",
        "time_period": "2020",
        "value": 1.0,
        "unit": "CurrencyUSD",
        "measurementMethod": None,
        "provenance": "provenance/CRS",
        **cells,
    }


def _bundle(stored: Mapping[FileFormat, bytes], folder: Path) -> dict[str, Any]:
    """Unpacks the bundle of `stored` into `folder`, checks it with frictionless as its README
    recommends, and returns its data package."""
    at = datetime(2026, 12, 31, tzinfo=UTC)
    version = Version(
        version_id="cv_" + "c" * 32,
        dataset_id="spec_" + "d" * 32,
        built_at=at,
        read_at=at,
        release="r1",
        release_read_at=at,
        facts={},
        files={
            name: RecordedFile(
                object_name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
            )
            for name, data in stored.items()
        },
    )
    sink = io.BytesIO()

    write_bundle(
        version,
        files=_Files(stored),
        inputs=BundleInputs(
            definition=StoredDefinition(
                spec_id=version.dataset_id,
                schema_version=1,
                identity={},
                identity_bytes=b"{}",
                identity_digest="0" * 64,
            ),
            site_url="https://site.test",
            data_built_at=None,
            set_aside=False,
            recorded_sources=(),
        ),
        sink=sink,
    )

    with zipfile.ZipFile(sink) as bundle:
        bundle.extractall(folder)
    package = json.loads((folder / "datapackage.json").read_text())
    report = frictionless.validate(str(folder / "datapackage.json"))
    assert report.valid, report.flatten(["type", "note"])
    return package


_CODED = {"stat_var", "financingProvider", "financingRecipient", "provenance"}


@pytest.mark.parametrize(
    ("rows", "coded"),
    [
        pytest.param(
            [
                _row("dcid:Aid_Health", "country/FRA", measurementMethod="GrantEquivalent"),
                _row("dcid:Aid_Unnamed", "dac/Donor_1"),
            ],
            _CODED | {"unit", "measurementMethod"},
            id="source-units",
        ),
        pytest.param(
            [
                _row(
                    "dcid:Aid_Health",
                    "country/FRA",
                    unit={"numerator": "CurrencyUSD", "denominator": {"stat_var": "dcid:People"}},
                ),
            ],
            _CODED,
            id="composed-unit",
        ),
    ],
)
def test_every_relation_a_bundle_declares_joins_the_csv_in_it(tmp_path, rows, coded):
    """frictionless reads the unpacked bundle as its README recommends, and checks the sizes, the
    hashes and each foreign key from the data to the codes table."""
    frame = Frame.build(role_keys=["financingProvider", "financingRecipient"], rows=rows)
    fields = {
        "Aid_Health": {"label": "Aid for health"},
        "country/KEN": {"label": "Kenya", "type": "Country"},
    }
    stored = encode_version_files(
        lambda: iter((frame,)),
        enrichment=CsvEnrichment(fields=fields, code_index=None),
        formats=("parquet", "csv", "codes"),
    )
    package = _bundle(stored, tmp_path)
    [data] = [entry for entry in package["resources"] if entry["name"] != "codes"]
    assert {key["fields"][0] for key in data["schema"]["foreignKeys"]} == coded
    codes = list(csv.DictReader(io.StringIO((tmp_path / "data/codes.csv").read_text())))
    labels = {entry["code"]: entry["label"] for entry in codes}
    assert list(labels) == sorted(labels)
    assert labels["Aid_Health"] == "Aid for health"
    assert labels.get("Aid_Unnamed", "Aid_Unnamed") == "Aid_Unnamed"


_CRS_VARIABLE = (
    "dcid:Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)


def _broken_down() -> dict[FileFormat, bytes]:
    euros = {"currency": "EUR", "prices": "constant", "base_year": 2020}
    frame = Frame.build(
        role_keys=["financingProvider", "financingRecipient"],
        rows=[_row(_CRS_VARIABLE, "country/FRA", unit=euros)],
    )
    return encode_version_files(
        lambda: iter((frame,)),
        enrichment=CsvEnrichment(fields={}, code_index=load_index(INDEX_FIXTURE)),
        formats=("parquet", "data", "csv", "codes"),
    )


def test_a_bundle_gives_the_meaning_of_every_column_and_names_every_file(tmp_path):
    stored = _broken_down()

    package = _bundle(stored, tmp_path)

    header = next(csv.reader(io.StringIO(stored["csv"].decode())))
    [data] = [entry for entry in package["resources"] if entry["name"] != "codes"]
    fields = {field["name"]: field for field in data["schema"]["fields"]}
    assert list(fields) == header
    readme = (tmp_path / "README.md").read_text()
    for name, field in fields.items():
        assert field["title"] and field["description"], name
        assert f"| `{name}` |" in readme
    [row] = csv.DictReader(io.StringIO(stored["csv"].decode()))
    marked = {
        name
        for name in header
        if any(
            "Empty in this file" in line
            for line in readme.splitlines()
            if line.startswith(f"| `{name}` |")
        )
    }
    assert marked == {name for name in header if not row[name]} >= {"measurementMethod_label"}
    assert "sector" in fields["crsPurpose"]["description"]
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "README.md":
            assert f"`{path.relative_to(tmp_path)}`" in readme
    codes = {row["code"] for row in csv.DictReader((tmp_path / "data/codes.csv").open())}
    assert {"CRSPurposeCode11330", "CRSTypeOfFlow10", "CurrencyEUR"} <= codes


def test_a_workbook_has_the_columns_of_the_named_parquet():
    stored = _broken_down()
    sink = io.BytesIO()

    write_xlsx(stored["data"], facts={}, sink=sink)

    sheet = openpyxl.load_workbook(io.BytesIO(sink.getvalue()))["data"]
    header, row = [[cell.value for cell in line] for line in sheet.iter_rows()]
    cells = dict(zip(header, row, strict=True))
    assert (cells["crsPurpose"], cells["unit"]) == ("CRSPurposeCode11330", "CurrencyEUR")
    assert (cells["currency"], cells["price_basis"], cells["base_year"]) == (
        "EUR",
        "constant",
        2020,
    )


def test_the_table_schema_of_a_csv_stored_with_the_canonical_name_of_a_column_of_codes():
    frame = Frame.build(
        role_keys=["stat_var_crsPurpose"],
        rows=[
            {
                "stat_var": "dcid:Derived",
                "stat_var_crsPurpose": "CRSPurposeCode11330",
                "time_period": "2020",
                "value": 1.0,
            }
        ],
    )
    stored = encode_version_files(
        lambda: iter((frame,)), enrichment=NO_ENRICHMENT, formats=("parquet",)
    )
    header = [*frame.columns, "stat_var_label", "stat_var_crsPurpose_label"]

    schema = csv_table_schema(io.BytesIO(stored["parquet"]), header)

    assert [field["name"] for field in schema["fields"]] == header
