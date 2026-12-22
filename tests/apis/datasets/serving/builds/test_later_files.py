"""`later_files` and the codebook (`files.codebook`) over stored files built in memory."""

import csv
import io

import openpyxl
import pytest
from dfo_frame_grammar.frame import Frame

from dfo_apis.datasets.serving.builds.files import (
    NO_ENRICHMENT,
    codebook,
    encode_version_files,
    read_codebook,
)
from dfo_apis.datasets.serving.builds.later_files import csv_table_schema, write_xlsx
from dfo_data_tools.materialise.download.bundle_columns import (
    TableScan,
    column_docs,
    summary_line,
)
from dfo_data_tools.materialise.output.formats import write_canonical_frame


def test_an_xlsx_strips_a_header_and_a_unit_ref_a_workbook_cannot_hold():
    frame = Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Count_Person",
                "observationAbout": "dcid:country/KEN",
                "time_period": "2021",
                "value": 1.0,
                "unit": "dcid:Per\x01son",
            }
        ],
    )
    parquet = io.BytesIO()
    write_canonical_frame((frame,), sink=parquet)
    stored_csv = io.StringIO()
    writer = csv.writer(stored_csv, lineterminator="\n")
    writer.writerow([*frame.columns, "recipient\x01_label"])
    for row in frame.rows:
        writer.writerow([*("" if cell is None else str(cell) for cell in row), "Kenya"])
    sink = io.BytesIO()

    write_xlsx(parquet.getvalue(), stored_csv.getvalue().encode(), sink=sink)

    sheet = openpyxl.load_workbook(io.BytesIO(sink.getvalue()))["data"]
    header, cells = ([cell.value for cell in row] for row in sheet.iter_rows())
    assert header[-1] == "recipient_label"
    assert cells[header.index("unit")] == "dcid:Person"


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
    stored = encode_version_files(lambda: iter((_frame(60_000),)), enrichment=NO_ENRICHMENT)
    parquet = _CountedReads(stored["parquet"])
    header = next(csv.reader(io.StringIO(stored["csv"].decode())))

    schema = csv_table_schema(parquet, header)

    types = {field["name"]: field["type"] for field in schema["fields"]}
    assert list(types) == header
    # The CSV writer's types: `value` a number, every other column text, an empty one included.
    assert types["value"] == "number"
    assert types["measurementMethod"] == types["observationAbout_label"] == "string"
    assert len(stored["parquet"]) > 300_000
    assert parquet.returned < 100_000


def test_the_table_schema_states_the_columns_a_stored_csv_has():
    """A stored CSV with no `stat_var_label` column has a schema of the columns it has; one
    whose columns the writer does not write is refused."""
    stored = encode_version_files(lambda: iter((_frame(10),)), enrichment=NO_ENRICHMENT)
    header = next(csv.reader(io.StringIO(stored["csv"].decode())))
    without = [name for name in header if name != "stat_var_label"]
    assert len(without) == len(header) - 1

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
