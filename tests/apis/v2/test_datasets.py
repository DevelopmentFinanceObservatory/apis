"""Route 11's JSON page reads only the Parquet row groups that hold its rows
(`dfo_apis.v2.datasets.page_table`), the named Parquet states the columns and names the CSV and
the xlsx do, a component's rows have the same shape (`frame_rows.served_rows`), a page is within
the instance's page reads (`PageReads`), and the page token and `Prefer: wait=` readers refuse
malformed values as `request_invalid`."""

from __future__ import annotations

import base64
import csv
import io
import time
from threading import Lock
from types import SimpleNamespace
from typing import cast

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame, unit_cell_array, unit_cell_from_json
from starlette.requests import Request

from dfo_apis.datasets.serving.builds import files
from dfo_apis.datasets.serving.builds.files import CsvEnrichment
from dfo_apis.datasets.serving.builds.later_files import write_xlsx
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.builds.price_basis import native_prices, stored_amounts
from dfo_apis.presentation.components.row_projection import page_rows, read_enrichment
from dfo_apis.presentation.components.selection import read_rows
from dfo_apis.stores.database.stored_facts import BuildFacts
from dfo_apis.v2.datasets import LARGE_SORT_BYTES, _sorting, newest_page, page_table
from dfo_apis.v2.frame_rows import served_rows
from dfo_apis.v2.jobs import prefer_wait
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, PageReads
from dfo_apis.v2.selected_columns import StoredFileDiffers, cut_csv
from dfo_apis.v2.versions import decode_page_token
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.materialise.output.formats import Rendering, write_csv
from dfo_data_tools.materialise.output.reshape import Table
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of


def _parquet(rows: int, *, group_rows: int) -> io.BytesIO:
    sink = io.BytesIO()
    pq.write_table(pa.table({"n": list(range(rows))}), sink, row_group_size=group_rows)
    sink.seek(0)
    return sink


@pytest.mark.parametrize(
    ("offset", "page_size", "groups", "values"),
    [
        (0, 3, [0], [0, 1, 2]),
        (8, 4, [0, 1], [8, 9, 10, 11]),
        (25, 10, [2], [25, 26, 27, 28, 29]),
        (30, 5, [], []),
    ],
)
def test_a_page_reads_only_the_row_groups_holding_its_rows(
    monkeypatch, offset, page_size, groups, values
):
    read: list[list[int]] = []
    original = pq.ParquetFile.read_row_groups

    def spy(self, row_groups, *args, **kwargs):
        read.append(list(row_groups))
        return original(self, row_groups, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", spy)
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *a, **k: pytest.fail("whole read"))

    table, total = page_table(_parquet(30, group_rows=10), offset=offset, page_size=page_size)

    assert table.column("n").to_pylist() == values
    assert total == 30
    assert read == ([groups] if groups else [])


@pytest.mark.parametrize(
    ("offset", "page_size", "rows"),
    [(0, 3, [4, 1, 5]), (3, 9, [6, 0, 3, 2, 7]), (8, 2, []), (11, 2, [])],
)
def test_the_newest_page_sorts_rows_across_row_groups(offset, page_size, rows) -> None:
    """A span of years stands at its last one."""
    sink = io.BytesIO()
    stored = {
        "row": [0, 1, 2, 3, 4, 5, 6, 7],
        "time_period": ["2021", "2022", "2020", "2021", "2022", "2022", "2019/2022", "2018/2020"],
        "value": [7.0, 5.0, 9.0, None, 8.0, 5.0, 10.0, 99.0],
    }
    pq.write_table(pa.table(stored), sink, row_group_size=2)

    table, total = newest_page(sink, offset=offset, page_size=page_size)

    assert table.column("row").to_pylist() == rows
    assert total == 8


def test_large_sorts_take_turns_and_refuse_the_third() -> None:
    runtime = cast(DatasetsRuntime, SimpleNamespace(large_sorts=PageReads(2), sorting_turn=Lock()))
    large = LARGE_SORT_BYTES + 1

    with runtime.large_sorts.holding(), _sorting(runtime, large):
        with pytest.raises(ProblemError) as raised, _sorting(runtime, large):
            pytest.fail("admitted")
        with _sorting(runtime, LARGE_SORT_BYTES):
            pass
    with _sorting(runtime, large):
        assert runtime.sorting_turn.locked()

    assert raised.value.code == "capacity_exhausted"


@pytest.mark.parametrize(
    "decoded",
    [b"[" * 5_000 + b"]" * 5_000, rb'{"v": "cv_\ud800"}', rb'{"v": "cv_\u0000"}'],
    ids=["deeply-nested", "lone-surrogate", "zero-character"],
)
def test_an_unreadable_page_token_is_request_invalid(decoded: bytes) -> None:
    token = base64.urlsafe_b64encode(decoded).decode().rstrip("=")

    with pytest.raises(ProblemError) as raised:
        decode_page_token(token)

    assert raised.value.code == "request_invalid"


def _prefer(value: str) -> Request:
    return Request({"type": "http", "headers": [(b"prefer", value.encode())]})


@pytest.mark.parametrize(
    ("value", "wait"),
    [
        ("wait=9999", 60),
        ("wait=" + "9" * 5_000, 60),
        ("wait=" + "0" * 5_000 + "7", 7),
        ("respond-async, wait=7", 7),
    ],
)
def test_a_wait_is_read_and_capped(value: str, wait: int) -> None:
    assert prefer_wait(_prefer(value), default=25) == wait


def test_page_reads_admit_up_to_their_limit_and_free_a_read_as_it_ends() -> None:
    reads = PageReads(limit=1)
    with reads.holding() as first, reads.holding() as second:
        assert (first, second) == (True, False)
    with reads.holding() as again:
        assert again


def _stored(table: pa.Table, enrichment: CsvEnrichment) -> dict:
    frame = Frame(columns=tuple(table.column_names), table=table)
    return files.encode_version_files(
        lambda: iter((frame,)), enrichment=enrichment, formats=("data", "csv")
    )


@pytest.mark.parametrize("dollars", [True, False])
def test_the_rows_of_declared_dollars_state_their_base_year(dollars) -> None:
    """A cell with no unit is named only where its series is known to be in US dollars. No conversion
    starts from constant prices, so a cell that states other ones has the declared label."""
    units = ["USDollar", None, {"currency": "USD", "prices": "constant", "base_year": 2023}]
    table = pa.table(
        {
            "stat_var": ["dcid:SV_A"] * 3,
            "financingRecipient": ["country/KEN"] * 3,
            "time_period": ["2020", "2021", "2022"],
            "value": [1.5, 2.5, 3.0],
            "unit": pa.concat_arrays(
                [unit_cell_array(unit_cell_from_json(unit), 1) for unit in units]
            ),
            "status": pa.array([None] * 3, pa.string()),
            "measurementMethod": pa.array([None] * 3, pa.string()),
            "provenance": ["p1"] * 3,
        }
    )
    basis = NativeBasis("constant", 2015, "USD", unnamed=dollars)
    enrichment = CsvEnrichment(fields={}, code_index=None, price_basis=lambda _stat_var: basis)

    rows = pq.read_table(io.BytesIO(_stored(table, enrichment)["data"])).to_pylist()

    stated = "Constant 2015 US dollars"
    assert [row["unit_label"] for row in rows] == [
        stated,
        stated if dollars else None,
        stated,
    ]


def test_every_format_of_a_version_has_the_same_columns_and_names() -> None:
    """The named Parquet, the JSON page, the CSV and the xlsx of one version, over a native, a
    converted and a composed unit, a variable no graph names and a label a spreadsheet would run
    as a formula, which the CSV and the xlsx escape."""
    units = [
        "USDollar",
        {"currency": "USD", "prices": "constant", "base_year": 2023},
        {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
        "TonnesOfCO2",
    ]
    table = pa.table(
        {
            "stat_var": ["dcid:SV_A", "dcid:SV_B", "dcid:SV_A", "dcid:SV_A"],
            "financingRecipient": ["country/KEN"] * 4,
            "time_period": ["2020", "2021", "2022", "2023"],
            "value": [1.5, 2.5, -3.0, 4.0],
            "unit": pa.concat_arrays(
                [unit_cell_array(unit_cell_from_json(unit), 1) for unit in units]
            ),
            "status": pa.array([None] * 4, pa.string()),
            "measurementMethod": ["Reported", None, "Method_Unnamed", None],
            "provenance": ["p1"] * 4,
        }
    )
    enrichment = CsvEnrichment(
        fields={
            "SV_A": {"label": "Aid"},
            "country/KEN": {"label": "-Kenya", "iso3": "KEN"},
            "TonnesOfCO2": {"label": "Tonnes of CO2"},
            "Reported": {"label": "Reported by the donor"},
            "p1": {"label": "OECD DAC2a"},
        },
        code_index=None,
        price_basis=lambda stat_var: NativeBasis("current") if stat_var == "dcid:SV_A" else None,
    )
    stored = _stored(table, enrichment)
    named = pq.read_table(io.BytesIO(stored["data"]))
    page, total = page_table(io.BytesIO(stored["data"]), offset=0, page_size=10)
    header, *lines = csv.reader(io.StringIO(stored["csv"].decode()))
    workbook = io.BytesIO()
    write_xlsx(stored["data"], facts={}, sink=workbook)
    sheet = openpyxl.load_workbook(io.BytesIO(workbook.getvalue()))["data"]
    xlsx_header, *xlsx_rows = ([cell.value for cell in row] for row in sheet.iter_rows())

    rows = named.to_pylist()

    assert (page.to_pylist(), total) == (rows, 4)
    assert named.column_names == header == xlsx_header
    assert header[-7:] == [
        "financingRecipient_party_whole",
        "unit_label",
        "measurementMethod_label",
        "provenance_label",
        "currency",
        "price_basis",
        "base_year",
    ]
    escaped = [["'-Kenya" if cell == "-Kenya" else cell for cell in row.values()] for row in rows]
    period = header.index("time_period")
    assert xlsx_rows == [[*row[:period], int(row[period]), *row[period + 1 :]] for row in escaped]
    assert lines == [["" if cell is None else str(cell) for cell in row] for row in escaped]
    assert [row["unit_label"] for row in rows] == [
        "Current US dollars",
        "Constant 2023 US dollars",
        "Current US dollars per person",
        "Tonnes of CO2",
    ]
    assert [row["unit"] for row in rows] == [
        "USDollar",
        "CurrencyUSD",
        "USDollar/Count_Person",
        "TonnesOfCO2",
    ]
    assert [row["stat_var"] for row in rows] == ["SV_A", "SV_B", "SV_A", "SV_A"]
    assert [row["stat_var_label"] for row in rows] == ["Aid", None, "Aid", "Aid"]
    assert [row["measurementMethod_label"] for row in rows] == [
        "Reported by the donor",
        None,
        None,
        None,
    ]
    assert {row["provenance_label"] for row in rows} == {"OECD DAC2a"}
    assert {(row["financingRecipient_label"], row["financingRecipient_code"]) for row in rows} == {
        ("-Kenya", "KEN")
    }


def test_a_components_rows_are_the_json_page_rows_of_the_same_parquet() -> None:
    """A component selects its rows from the Parquet as stored, with each unit a struct, and
    serves them in the row shape route 11's JSON pages serve, each native unit with the price
    basis the version's build gave it."""
    table = pa.table(
        {
            "stat_var": ["dcid:SV_A", "dcid:SV_B"],
            "financingRecipient": ["country/KEN", "country/KEN"],
            "time_period": ["2023", "2024"],
            "unit": pa.concat_arrays(
                [unit_cell_array("USDollar", 1), unit_cell_array("USDollar", 1)]
            ),
            "value": [1.5, 2.5],
            "status": pa.array([None, None], pa.string()),
        }
    )
    sink = io.BytesIO()
    pq.write_table(table, sink)
    sink.seek(0)
    selected = read_rows(sink, kind="table", select={})
    fields = {"SV_A": {"label": "Aid"}, "country/KEN": {"label": "Kenya", "iso3": "KEN"}}

    class _Lookup:
        def lookup(self, refs, *, deadline=None):
            return {ref: fields.get(ref, {}) for ref in refs}

    deps = SimpleNamespace(enrichment=_Lookup(), code_index=None)
    runtime = SimpleNamespace(
        definition_deps=lambda: deps,
        settings=SimpleNamespace(definition_timeout_seconds=30),
        store=None,
    )

    prices = native_prices(
        "spec_example",
        identity={"shape": {"measurement_qualifier": "Nominal"}},
        trace={},
        code_index=None,
    )
    version = version_stand_in(
        version_id="cv_example",
        dataset_id="spec_example",
        facts=facts_of(build=BuildFacts(amounts=stored_amounts(prices))),
        inputs={},
        manifest=None,
    )

    served = served_rows(runtime, selected, version=version)  # ty: ignore[invalid-argument-type]

    assert isinstance(selected[0]["unit"], dict)
    assert served == page_rows(
        table,
        CsvEnrichment(
            fields=fields, code_index=None, price_basis=lambda _stat_var: NativeBasis("current")
        ),
    )
    assert {row["unit_label"] for row in served} == {"Current US dollars"}
    assert (served[0]["unit"], served[0]["financingRecipient_label"]) == ("USDollar", "Kenya")
    assert [row["stat_var_label"] for row in served] == ["Aid", None]


def test_a_variable_named_only_by_its_own_id_has_no_label_in_any_row() -> None:
    """The label read gives such a node its id, which a role's label keeps. The JSON page, a
    component's rows and the CSV, read through one lookup, all leave the variable's out."""
    names = {"SV_A": ("Aid",), "SV_B": ("SV_B",), "country/KEN": ("country/KEN",)}
    graph = SimpleNamespace(
        generation_stamp=lambda: GenerationStamp(token="t"),
        node_arcs_many=lambda refs, **_: {ref: {"name": names[ref]} for ref in refs},
    )
    deps = SimpleNamespace(
        enrichment=EnrichmentLookup(graph),  # ty: ignore[invalid-argument-type]
        code_index=None,
    )
    runtime = SimpleNamespace(
        definition_deps=lambda: deps,
        settings=SimpleNamespace(definition_timeout_seconds=30),
        store=None,
    )
    table = pa.table(
        {
            "stat_var": ["dcid:SV_A", "dcid:SV_B"],
            "financingRecipient": ["country/KEN", "country/KEN"],
            "value": [1.0, 2.0],
        }
    )
    enrichment = read_enrichment(deps.enrichment, None, table, version=None, deadline=None)
    stored = _stored(table, enrichment)

    page = pq.read_table(io.BytesIO(stored["data"])).to_pylist()
    component = served_rows(runtime, table.to_pylist(), version=None)  # ty: ignore[invalid-argument-type]
    written = list(csv.DictReader(io.StringIO(stored["csv"].decode())))

    for rows, empty in ((page, None), (component, None), (written, "")):
        assert [row["stat_var_label"] for row in rows] == ["Aid", empty]
        assert {row["financingRecipient_label"] for row in rows} == {"country/KEN"}


def test_a_component_label_read_past_its_deadline_answers_a_retryable_503() -> None:
    asked: list[float | None] = []

    class _Lookup:
        def lookup(self, refs, *, deadline=None):
            asked.append(deadline)
            if deadline is not None and time.monotonic() >= deadline:
                raise GraphDeadlineExceededError("past the deadline")
            return {}

    deps = SimpleNamespace(enrichment=_Lookup(), code_index=None, deadline=None)
    runtime = SimpleNamespace(
        definition_deps=lambda: deps,
        settings=SimpleNamespace(definition_timeout_seconds=-1),
        store=None,
    )
    rows = [{"stat_var": "dcid:SV_A", "financingRecipient": "country/KEN"}]

    with pytest.raises(ProblemError) as raised:
        served_rows(runtime, rows, version=None)  # ty: ignore[invalid-argument-type]

    assert len(asked) == 1 and asked[0] is not None
    assert (raised.value.code, raised.value.retry_after) == ("service_unavailable", 3)


class _Trickle(io.BytesIO):
    """A file that gives fewer bytes than it is asked for before its end."""

    def read(self, size: int | None = -1, /) -> bytes:
        return super().read(size if size is None or size < 2 else size - 1)


@pytest.mark.parametrize("block", [64, 1 << 20])
def test_chosen_columns_have_the_stored_text(monkeypatch, block: int) -> None:
    """Every byte is the stored file's, whatever a cell holds and wherever a block ends."""
    monkeypatch.setattr("dfo_apis.v2.selected_columns.BLOCK_BYTES", block)
    cells: list[str | None] = [
        "a,b",
        'say "it"',
        '"',
        "line\nbreak",
        "line\r\nbreak",
        '",\r\n"',
        "=SUM(A1)",
        "-1",
    ]
    cells += [
        "\ufeffmarked",
        "'=quoted",
        None,
        "",
        " spaced ",
        "Côte d\u2019Ivoire",
        "日本",
        "NA",
        "null",
        "007",
    ]
    columns = ("stat_var", "stat_var_label", "unit", "unit_label", "value", "odd, name")
    rows = tuple(
        (cell, other, "USDollar", cell, number / 3, other)
        for number, (cell, other) in enumerate((c, o) for c in cells for o in cells)
    )
    sink = io.BytesIO()
    write_csv([Table(columns=columns, rows=rows)], rendering=Rendering(), sink=sink)
    stored = sink.getvalue()

    def cut(data: bytes, asked: list[str]) -> bytes:
        return b"".join(cut_csv(_Trickle(data), size=len(stored), asked=asked))

    assert cut(stored, ["unit_label", "stat_var_label"]) == stored
    kept = [name for name in columns if name != "stat_var_label"]
    by_hand = io.StringIO(newline="")
    written = csv.writer(by_hand)
    written.writerow(kept)
    for row in csv.DictReader(io.StringIO(stored.decode(), newline="")):
        written.writerow([row[name] for name in kept])
    assert cut(stored, ["unit_label"]) == by_hand.getvalue().encode()
    header_only = stored[: stored.index(b"\r\n") + 2]
    assert (
        b"".join(cut_csv(io.BytesIO(header_only), size=len(header_only), asked=["unit"]))
        == b'stat_var,unit,value,"odd, name"\r\n'
    )
    for wrong in (stored[:-1], stored + b"x"):
        with pytest.raises(StoredFileDiffers):
            cut(wrong, ["unit"])


def test_a_cell_full_of_line_ends_is_cut_in_one_pass() -> None:
    row = b'"' + b"\r\n" * (1 << 18) + b'",label,1.0\r\n'
    stored = b"stat_var,stat_var_label,value\r\n" + row * 2
    started = time.thread_time()

    cut = b"".join(cut_csv(io.BytesIO(stored), size=len(stored), asked=["value"]))

    assert cut == stored.replace(b",stat_var_label", b"").replace(b",label", b"")
    assert time.thread_time() - started < 3


def test_only_what_repeats_another_column_can_be_left_out_of_a_csv() -> None:
    """Over every column the writers make of a frame: one by class, whose class column no label
    or code repeats, and a property whose own name ends as a code column's does."""
    header = files.csv_column_types(
        [
            *("stat_var", "recipient", "recipient_party_class", "stat_var_crsPurpose"),
            *("time_period", "value", "unit", "status", "measurementMethod", "provenance"),
        ],
        properties=["sector_code"],
        held=["stat_var_crsPurpose"],
    )

    stays = set(header) - files.droppable_columns([*header, "future", "lone_code"])

    assert stays == {
        *("stat_var", "recipient", "recipient_type", "recipient_party_class"),
        *("recipient_party_kind", "recipient_party_whole", "crsPurpose", "sector_code"),
        *("time_period", "value", "unit", "status", "measurementMethod", "provenance"),
        *("currency", "price_basis", "base_year"),
    }
