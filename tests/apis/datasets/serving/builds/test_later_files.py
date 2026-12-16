"""`later_files.write_xlsx` over stored files built in memory."""

import csv
import io

import openpyxl
from dfo_frame_grammar.frame import Frame

from dfo_apis.datasets.serving.builds.later_files import write_xlsx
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
