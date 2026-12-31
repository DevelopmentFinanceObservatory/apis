"""`later_files` and the codebook (`files.codebook`) over stored files built in memory."""

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime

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

    stored = read_codebook(codebook(iter((frame,)), fields))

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
            recorded_sources=(),
        ),
        sink=sink,
    )

    with zipfile.ZipFile(sink) as bundle:
        bundle.extractall(tmp_path)
    package = json.loads((tmp_path / "datapackage.json").read_text())
    [data] = [entry for entry in package["resources"] if entry["name"] != "codes"]
    assert {key["fields"][0] for key in data["schema"]["foreignKeys"]} == coded
    report = frictionless.validate(str(tmp_path / "datapackage.json"))
    assert report.valid, report.flatten(["type", "note"])
    codes = list(csv.DictReader(io.StringIO((tmp_path / "data/codes.csv").read_text())))
    labels = {entry["code"]: entry["label"] for entry in codes}
    assert list(labels) == sorted(labels)
    assert labels["Aid_Health"] == "Aid for health"
    assert labels.get("Aid_Unnamed", "Aid_Unnamed") == "Aid_Unnamed"
