"""The integer-code collapse (`dfo_data_tools.materialise.output.groupby_codes.collapse_codes`) reads a 200,000-row
frame without rebuilding its rows: the row engine sees only the rows of the groups a refusal
names, and cells are decoded for those rows and the output's alone."""

from __future__ import annotations

import random
from collections.abc import Callable

import pyarrow as pa
import pytest
from dfo_frame_grammar import canonical_frame_schema, derive_columns, unit_cell_array

from dfo_data_tools.materialise.output import groupby_codes
from dfo_data_tools.materialise.output.groupby_codes import collapse_codes
from dfo_data_tools.materialise.output.pivot import (
    DecodePlan,
)
from dfo_data_tools.materialise.output.reshape import (
    ExpectedPopulation,
    RollupNotSummableError,
)

_ROWS = 200_000
_PURPOSES, _RECIPIENTS, _PROVIDERS, _YEARS = 40, 150, 30, 20
_ROLES = ("financingProvider", "financingRecipient")
# Each StatVar reads a purpose, which the collapse sums, and a flow, which it keeps.
_LOOKUP = {
    f"dcid:SV_{purpose}": {
        "crsPurpose": f"dcid:CRSPurposeCode{100 + purpose}",
        "crsTypeOfFlow": f"dcid:CRSTypeOfFlowCode{10 + 10 * (purpose % 2)}",
    }
    for purpose in range(_PURPOSES)
}
_REQUESTS = (("stat_var", "crsPurpose"), ("stat_var", "crsTypeOfFlow"))


class _Slice:
    def __init__(self, table: pa.Table) -> None:
        self.table = table


def _frame() -> list[_Slice]:
    """200,000 cells drawn at random from a grid of 40 purposes, 150 recipients, 30 providers
    and 20 years, as 8,192-row slices: most recipient-provider-year cells lack some purpose."""
    rng = random.Random(11)
    grid = _PURPOSES * _RECIPIENTS * _PROVIDERS * _YEARS
    cells = []
    for cell in sorted(rng.sample(range(grid), _ROWS)):
        cell, year = divmod(cell, _YEARS)
        cell, provider = divmod(cell, _PROVIDERS)
        purpose, recipient = divmod(cell, _RECIPIENTS)
        cells.append((purpose, recipient, provider, year))
    table = pa.table(
        {
            "stat_var": [f"dcid:SV_{c[0]}" for c in cells],
            "financingProvider": [f"country/D{c[2]}" for c in cells],
            "financingRecipient": [f"country/R{c[1]}" for c in cells],
            "time_period": [str(2000 + c[3]) for c in cells],
            "value": [rng.lognormvariate(10.0, 2.5) for _ in cells],
            "unit": unit_cell_array("dcid:USDollar", _ROWS),
            "measurementMethod": ["OECD_DAC"] * _ROWS,
            "provenance": ["provenance/OECDCreditorReportingSystem"] * _ROWS,
            "status": pa.nulls(_ROWS),
        },
        schema=canonical_frame_schema(derive_columns(_ROLES)),
    )
    return [_Slice(table.slice(start, 8_192)) for start in range(0, _ROWS, 8_192)]


def _collapse(slices: list[_Slice], *, absent_zero: bool) -> groupby_codes.CodesCollapse:
    return collapse_codes(
        slices,
        axes=("stat_var", "stat_var_crsPurpose"),
        summable_axes=frozenset({"stat_var", "stat_var_crsPurpose"}),
        missing_declared_as_zero=absent_zero,
        expected_population=ExpectedPopulation(
            columns=("stat_var", "stat_var_crsPurpose", "stat_var_crsTypeOfFlow"),
            members=frozenset(
                (ref, cells["crsPurpose"], cells["crsTypeOfFlow"]) for ref, cells in _LOOKUP.items()
            ),
        ),
        decode_plan=DecodePlan(requests=_REQUESTS, lookup=_LOOKUP),
    )


def _spy(monkeypatch: pytest.MonkeyPatch, name: str, length: Callable[..., int]) -> list[int]:
    """Record `length` of each call to `groupby_codes.<name>`."""
    seen: list[int] = []
    function = getattr(groupby_codes, name)

    def spied(*args: object, **kwargs: object) -> object:
        seen.append(length(*args, **kwargs))
        return function(*args, **kwargs)

    monkeypatch.setattr(groupby_codes, name, spied)
    return seen


def _spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[int]]:
    """The rows each decode and each row-engine call reads: `groupby_sum` its table's rows,
    `canonical_frame_rows` its table's, `_decoded_cells` its StatVar codes and `lookup_cell` a
    call each."""
    return {
        "row_engine": _spy(monkeypatch, "groupby_sum", lambda table, **_: len(table.rows)),
        "frame_rows": _spy(monkeypatch, "canonical_frame_rows", lambda table: table.num_rows),
        "decoded_cells": _spy(monkeypatch, "_decoded_cells", lambda _c, _n, codes: len(codes)),
        "lookups": _spy(monkeypatch, "lookup_cell", lambda *_: 1),
    }


@pytest.fixture(scope="module")
def slices() -> list[_Slice]:
    return _frame()


def test_a_refusal_rebuilds_only_the_rows_of_the_group_it_names(
    monkeypatch: pytest.MonkeyPatch, slices: list[_Slice]
):
    seen = _spies(monkeypatch)

    with pytest.raises(RollupNotSummableError) as refused:
        _collapse(slices, absent_zero=False)

    assert (refused.value.axis, refused.value.precondition) == (
        "stat_var_crsPurpose",
        "missing_members",
    )
    assert 0 < sum(seen["row_engine"]) < 1_000
    assert 0 < max(seen["frame_rows"]) < 1_000
    assert seen["decoded_cells"] == []
    # One reading per distinct StatVar and a null `stat_var`, for each request.
    assert len(seen["lookups"]) == (_PURPOSES + 1) * len(_REQUESTS)


def test_an_answer_decodes_its_output_rows_alone(
    monkeypatch: pytest.MonkeyPatch, slices: list[_Slice]
):
    seen = _spies(monkeypatch)

    collapse = _collapse(slices, absent_zero=True)
    output = collapse.table()

    assert 0 < output.num_rows < _ROWS
    # The row engine reads no row: each stage asks it only for the refusals that need none.
    assert set(seen["row_engine"]) == {0}
    assert seen["frame_rows"] == []
    # The kept flow column, decoded for the output's rows.
    assert seen["decoded_cells"] == [output.num_rows]
    assert set(output.column("stat_var_crsTypeOfFlow").to_pylist()) == {
        "dcid:CRSTypeOfFlowCode10",
        "dcid:CRSTypeOfFlowCode20",
    }
    assert len(seen["lookups"]) == (_PURPOSES + 1) * len(_REQUESTS)


@pytest.mark.parametrize("values", [False, True])
def test_the_cells_of_an_answer_are_its_output_rows_with_or_without_their_values(
    slices: list[_Slice], values: bool
):
    collapse = _collapse(slices, absent_zero=True)
    columns = [column for column in collapse.columns if values or column != "value"]
    output = collapse.table().select(columns)

    cells = collapse.cells(columns)

    assert cells.sort_by([(c, "ascending") for c in columns if c != "unit"]).equals(
        output.sort_by([(c, "ascending") for c in columns if c != "unit"])
    )
