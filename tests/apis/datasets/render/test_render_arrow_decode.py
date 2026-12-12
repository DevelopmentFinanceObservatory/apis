"""The Arrow decode of a frame slice (`render._decode_in_arrow`) against the row decode it
stands in for (`dfo_data_tools.materialise.output.pivot.decode_columns`): the same rows, warnings, refusals and
written files, over seeded frames and through a whole frame-layout render."""

from __future__ import annotations

import dataclasses
import random
from typing import cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitRequest

from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.render import collapse, render_and_store
from dfo_apis.datasets.render import reshape as render
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow, CodeSystemDeclaration
from dfo_data_tools.materialise.output.formats import ArrowRows, Rendering, write_csv, write_parquet
from dfo_data_tools.materialise.output.pivot import decode_columns
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._frame_chunks import frame_chunks_of, frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE
from tests.apis.datasets.frames.test_move_facts import _FRAME_FILE, _STAMP, _statvar


class _Sink:
    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes, /) -> int:
        self.data += data
        return len(data)


_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit", "provenance")
_CODE_SYSTEMS = ("crsPurpose", "flowType", "channel")
_REFS = tuple(f"dcid:SV_{at}" for at in range(6))
_RENDERING = Rendering(column_types={"value": "number"})


def _seeded_slice(seed: int, rows: int, *, null_refs: bool) -> collapse._FrameSlice:
    """A slice of a seeded frame over `_REFS`, units structured and plain. With `null_refs`
    some `stat_var` cells are null, which a slice trusts and the lookup reads as a miss."""
    rng = random.Random(seed)
    frame = frame_of_rows(
        _COLUMNS,
        [
            (
                rng.choice(_REFS),
                f"country/R{at:04d}",
                str(2000 + rng.randrange(5)),
                rng.uniform(-1e6, 1e6),
                rng.choice(
                    ("USDollar", UnitRequest(currency="EUR", prices="constant", base_year=2024))
                ),
                rng.choice((None, "p1", "p2")),
            )
            for at in range(rows)
        ],
    )
    table = frame.table
    if null_refs:
        cells = [
            None if rng.random() < 0.1 else ref for ref in table.column("stat_var").to_pylist()
        ]
        table = table.set_column(0, "stat_var", pa.array(cells, pa.string()))
    return collapse._FrameSlice(columns=frame.columns, table=table)


def _seeded_lookup(seed: int, code_systems: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Each ref's cells: a code, an absent reading, an empty string, or no entry, and some refs
    with no entry at all, so the decode leaves empty cells and warns."""
    rng = random.Random(seed + 1000)
    lookup: dict[str, dict[str, str]] = {}
    for ref in _REFS:
        if rng.random() < 0.2:
            continue
        cells: dict[str, str] = {}
        for code_system in code_systems:
            choice = rng.choice(("code", "absent", "empty", "gap"))
            if choice == "code":
                cells[code_system] = f"dcid:{code_system}Code{rng.randrange(3)}"
            elif choice == "absent":
                cells[code_system] = "not_declared"
            elif choice == "empty":
                cells[code_system] = ""
        lookup[ref] = cells
    return lookup


def _digest(writer, table) -> str:
    return writer((table,), rendering=_RENDERING, sink=_Sink()).digest


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("systems", [1, 2, 3])
@pytest.mark.parametrize("null_refs", [False, True], ids=["refs", "null-refs"])
def test_an_arrow_decode_gives_the_rows_warnings_and_files_of_the_row_decode(
    seed, systems, null_refs
):
    table = _seeded_slice(seed, 300, null_refs=null_refs)
    requests = tuple(("stat_var", code_system) for code_system in _CODE_SYSTEMS[:systems])
    lookup = _seeded_lookup(seed, _CODE_SYSTEMS[:systems])

    decoded = render._decode_in_arrow(
        table, plan=render.DecodePlan(requests=requests, lookup=lookup)
    )
    rows, warnings = decode_columns(table, requests=requests, lookup=lookup)

    assert decoded is not None
    arrow, arrow_warnings = decoded
    assert isinstance(arrow, ArrowRows)
    assert not isinstance(arrow, collapse._FrameSlice)
    assert (arrow.columns, arrow.rows) == (rows.columns, rows.rows)
    assert arrow_warnings == warnings
    assert _digest(write_parquet, arrow) == _digest(write_parquet, rows)
    assert _digest(write_csv, arrow) == _digest(write_csv, rows)


@pytest.mark.parametrize(
    "requests",
    [(("recipient_x", "crsPurpose"),), (("stat_var", "crsPurpose"), ("stat_var", "crsPurpose"))],
    ids=["unknown-column", "repeated-request"],
)
def test_an_arrow_decode_refuses_what_the_row_decode_refuses(requests):
    table = _seeded_slice(0, 20, null_refs=False)

    with pytest.raises(MaterialisationUsageError) as row_refusal:
        decode_columns(table, requests=requests, lookup={})
    with pytest.raises(MaterialisationUsageError) as arrow_refusal:
        render._decode_in_arrow(table, plan=render.DecodePlan(requests=requests, lookup={}))

    assert str(arrow_refusal.value) == str(row_refusal.value)


def test_a_decoded_name_that_repeats_a_column_leaves_the_decode_to_the_rows():
    # A role named as the decoded column: the row decode writes two columns of one name, which
    # an Arrow table of `ArrowRows` cannot read by name.
    frame = frame_of_rows(
        ("stat_var", "stat_var_crsPurpose", "time_period", "value", "unit"),
        [("dcid:SV_0", "country/KEN", "2020", 1.0, "USDollar")],
    )
    table = collapse._FrameSlice(columns=frame.columns, table=frame.table)
    plan = render.DecodePlan(requests=(("stat_var", "crsPurpose"),), lookup={})

    assert render._decode_in_arrow(table, plan=plan) is None


_PURPOSE = CodeSystemDeclaration(
    code_system="crsPurpose",
    hierarchical=True,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    plain_name="sector",
)
_FLOW = CodeSystemDeclaration(
    code_system="flowType",
    hierarchical=False,
    disjoint_from_children=False,
    summable=False,
    absent_reading="not_declared",
    plain_name="flow",
)
_CODES = (
    CodeRow(
        dcid="dcid:CRSPurposeCode122",
        code_system="crsPurpose",
        code="122",
        label="Basic health care",
        synonyms=(),
        parent=None,
    ),
    CodeRow(
        dcid="dcid:FlowTypeGrant",
        code_system="flowType",
        code="grant",
        label="Grant",
        synonyms=(),
        parent=None,
    ),
)


def _two_system_index() -> CodeIndex:
    """SV_A declares both systems, SV_B a purpose alone, so its flow reads absent, and SV_C is
    missing from the index, so its cells are empty and warn."""
    both = dataclasses.replace(
        _statvar("SV_A", "dcid:CRSPurposeCode122"),
        constraint_properties={
            "crsPurpose": "dcid:CRSPurposeCode122",
            "flowType": "dcid:FlowTypeGrant",
        },
    )
    return CodeIndex(
        stamp=_STAMP,
        declarations=(_PURPOSE, _FLOW),
        codes=_CODES,
        statvars=(both, _statvar("SV_B", "dcid:CRSPurposeCode122")),
    )


def _render_frame_file(fmt: str):
    rows = [
        (f"dcid:{stat_var}", recipient, year, 1.0 + at, "USD", "p1")
        for at, stat_var in enumerate(("SV_A", "SV_B", "SV_C"))
        for recipient in ("country/KEN", "country/ETH")
        for year in ("2021", "2022")
    ]
    return render_and_store.render_and_store(
        facts_stamp=serving_facts_stamp(_two_system_index()),
        frame_chunks=frame_chunks_of(
            ("stat_var", "recipient", "time_period", "value", "unit", "provenance"),
            [rows[:5], rows[5:]],
        ),
        options=_FRAME_FILE.model_copy(update={"format": fmt}),
        spec={"spec_id": "spec_arrow_decode"},
        provenance_refs=["p1"],
        citations={},
        reproducing_call=None,
        content_version="sha256:" + "0" * 64,
        artifact_store=FakeArtifactStore(),
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(cast(GraphReader, FakeMintGraphReader())),
        code_index=_two_system_index(),
        resolved_stat_var_refs=("dcid:SV_A", "dcid:SV_B", "dcid:SV_C"),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=2_000_000,
        prepared_at=PREPARED_AT,
        site=SITE,
        partial_years=frozenset(),
    )


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_a_frame_file_render_decodes_in_arrow_to_the_bytes_and_warnings_of_the_rows(
    fmt, monkeypatch
):
    def barred(*_: object) -> None:
        raise AssertionError("the render built a decoded slice's rows")

    with monkeypatch.context() as patch:
        patch.setattr(ArrowRows, "rows", property(barred))
        patch.setattr(Frame, "rows", property(barred))
        arrow = _render_frame_file(fmt)
    with monkeypatch.context() as patch:
        patch.setattr(render, "_decode_in_arrow", lambda *_args, **_kwargs: None)
        rows = _render_frame_file(fmt)

    assert arrow.artifact.artifact_digest == rows.artifact.artifact_digest
    assert arrow.warnings == rows.warnings
    assert [warning["code"] for warning in arrow.warnings] == ["enrichment_unavailable"] * 2
