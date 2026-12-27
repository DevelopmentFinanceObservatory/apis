"""Pins `role_map` and `coverage_rows` against the published coverage build.

`coverage_rows/published.json` holds the published dev build's rows and role names for the
variables of the recorded `RawInputs`; its `source` field names the build. Seventeen of the
twenty variables bear roles: two-role ones, lone destination-axis ones and lone origin-axis ones
(DAC1).
"""

from __future__ import annotations

import dataclasses
import json
import random
from datetime import date
from typing import cast

import pyarrow as pa
import pytest

from dfo_data_tools.indexes.series_coverage.kernels import key_codes
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.platform.vocabulary.roles import ROLE_AXES
from dfo_data_tools.release.format import conform_part
from dfo_data_tools.release.parts import coverage
from dfo_data_tools.release.parts.coverage import HORIZON, coverage_rows, role_map, withheld_rows
from dfo_data_tools.release.parts.platform import PlatformRefusal
from dfo_data_tools.release.serving.views import coverage_index
from tests.data_tools.release.recorded import FIXTURES, platform_parts

_TWO_ROLES = "Amount_FinancialFlow_Disbursement_DAC2aAidType299_Nominal"


@pytest.fixture(scope="module")
def published() -> dict:
    return json.loads((FIXTURES / "coverage_rows/published.json").read_text())


def test_coverage_rows_equal_the_published_build(published: dict) -> None:
    parts = platform_parts()
    roles = role_map(parts.edges, ROLE_AXES)

    rows = coverage_rows(parts.series, roles)

    assert {variable: dataclasses.asdict(names) for variable, names in roles.items()} == (
        published["role_names"]
    )
    assert rows.column_names == published["columns"] == HORIZON.schema.names
    assert rows.cast(HORIZON.schema).to_pylist() == [
        dict(zip(published["columns"], row, strict=True)) for row in published["rows"]
    ]
    assert {(names.donor is None, names.recipient is None) for names in roles.values()} == {
        (False, False),
        (False, True),
        (True, False),
    }


def test_coverage_rows_read_series_split_into_files_with_their_own_dictionaries() -> None:
    parts = platform_parts()
    roles = role_map(parts.edges, ROLE_AXES)
    half = parts.series.num_rows // 2
    files = pa.concat_tables(
        [
            conform_part(parts.series.slice(0, half), name="series"),
            conform_part(parts.series.slice(half), name="series"),
        ]
    )
    assert files["variable_measured"].num_chunks == 2
    first, second = (
        cast("pa.DictionaryArray", chunk).dictionary for chunk in files["variable_measured"].chunks
    )
    assert first != second

    assert coverage_rows(files, roles).equals(coverage_rows(parts.series, roles))


@pytest.mark.parametrize("packed", [True, False], ids=["one-integer", "past-one-integer"])
def test_coverage_rows_come_sorted_by_key_whatever_order_the_series_has(
    monkeypatch: pytest.MonkeyPatch, packed: bool
) -> None:
    """Shuffled rows in three files, each dictionary with an entry no row has, sort by the key
    as strings do, and rows with one key keep the order the files have them in, whether or not the key's codes
    fit one integer."""
    if not packed:
        for module in (coverage, key_codes):
            monkeypatch.setattr(module, "fits", lambda widths: False)
    roles = {
        "Lone": RoleNames(donor=None, recipient="r"),
        "Pair": RoleNames(donor="d", recipient="r"),
        "Origin": RoleNames(donor="d", recipient=None),
    }
    places = ["country/KEN", "country/CIV", "dc/\u00e9", "Earth"]
    keys = [
        (variable, facet, place, "country/GHA" if variable == "Pair" else None)
        for variable in roles
        for facet in ("10", "9", "f")
        for place in places
    ] * 2
    random.Random(4).shuffle(keys)
    rows = [(*key, count) for count, key in enumerate(keys, start=1)]
    size = len(rows) // 3
    series = pa.concat_tables(
        [_series(rows[start : start + size]) for start in range(0, len(rows), size)]
    )

    table = coverage_rows(series, roles)

    def expected(row: tuple) -> tuple:
        variable, facet, entity1, entity2, count = row
        donor = entity1 if roles[variable].donor else ABSENT_ENTITY
        return (
            variable,
            facet,
            donor,
            entity2 or (ABSENT_ENTITY if roles[variable].donor else entity1),
            count,
        )

    # Rows are numbered in file order, so the count breaks a tie as a stable sort does.
    assert list(
        zip(*(table[name].to_pylist() for name in HORIZON.schema.names[:5]), strict=True)
    ) == (sorted(expected(row) for row in rows))


def _series(rows: list[tuple]) -> pa.Table:
    """`rows` of (variable, facet, entity1, entity2, count) as one `series` file whose
    dictionaries each hold an entry no row has."""
    columns = list(zip(*rows, strict=True))

    def key(values: tuple) -> pa.DictionaryArray:
        return cast(
            "pa.DictionaryArray", pa.array(["unused", *values], pa.string()).dictionary_encode()
        ).slice(1)

    return pa.table(
        {
            **{
                name: key(column)
                for name, column in zip(
                    ("variable_measured", "facet_id", "entity1", "entity2"), columns, strict=False
                )
            },
            "observation_count": pa.array(columns[4], pa.uint32()),
            "earliest_date": pa.array([date(2001, 1, 1)] * len(rows)),
            "latest_date": pa.array([date(2003, 1, 1)] * len(rows)),
            "period_mask_0": pa.array([1] * len(rows), pa.int64()),
            "period_mask_1": pa.array([0] * len(rows), pa.int64()),
        }
    )


@pytest.mark.parametrize(
    "role_axes",
    [
        pytest.param({}, id="lone-role-on-no-axis"),
        pytest.param(
            {**ROLE_AXES, "financingProvider": "destination", "financingRecipient": "origin"},
            id="pair-sorted-destination-first",
        ),
    ],
)
def test_role_map_refuses_roles_off_the_rule(role_axes: dict) -> None:
    with pytest.raises(PlatformRefusal) as refused:
        role_map(platform_parts().edges, role_axes)

    assert refused.value.code == "missing_role_declaration"


def test_coverage_rows_refuse_series_whose_entities_disagree_with_the_roles() -> None:
    parts = platform_parts()
    roles = dict(role_map(parts.edges, ROLE_AXES))
    roles[_TWO_ROLES] = RoleNames(donor="financingProvider", recipient=None)

    with pytest.raises(PlatformRefusal) as refused:
        coverage_rows(parts.series, roles)

    assert refused.value.code == "missing_role_declaration"
    assert _TWO_ROLES in str(refused.value)


_EXCLUDED = "DACMultilaterals"
"""A donor the recorded rows hold on `_TWO_ROLES` and on another variable."""


def test_withheld_rows_leave_out_a_donor_only_on_the_variable_and_provenance_excluding_it() -> None:
    """The rows of a donor that `(variable, provenance)` excludes go, and are reported; the
    donor's rows of another variable, and the rows of a provenance excluding nothing, stay.
    Each key column keeps a sorted dictionary of the values its rows hold. The coverage view
    built over the same parts records the donors it left out (`CoverageIndex.withheld_donors`)."""
    parts = platform_parts()
    rows = coverage_rows(parts.series, role_map(parts.edges, ROLE_AXES))
    provenances = {
        cast("str", row["facet_id"]): cast("str", row["provenance"])
        for row in parts.facets.to_pylist()
    }
    (provenance,) = {
        provenances[row["facet_id"]] for row in rows.to_pylist() if row["variable"] == _TWO_ROLES
    }
    exclusions = {(_TWO_ROLES, provenance): frozenset({_EXCLUDED})}

    kept, withheld = withheld_rows(rows, provenances, exclusions)
    untouched, none = withheld_rows(rows, dict.fromkeys(provenances, "other"), exclusions)

    def keys(table: pa.Table) -> list[tuple[str, str]]:
        return sorted((row["variable"], row["donor"]) for row in table.to_pylist())

    dropped = [key for key in keys(rows) if key == (_TWO_ROLES, _EXCLUDED)]
    assert dropped
    assert any(v != _TWO_ROLES and d == _EXCLUDED for v, d in keys(kept))
    assert keys(kept) == [key for key in keys(rows) if key != (_TWO_ROLES, _EXCLUDED)]
    assert withheld == exclusions
    assert (untouched, none) == (rows, {})
    for name in ("variable", "facet_id", "donor", "recipient"):
        # Each key column's dictionary stays sorted and names only the values its rows hold,
        # as `coverage_rows` builds them.
        column = cast("pa.DictionaryArray", kept[name].combine_chunks())
        held = cast("list[str]", kept[name].to_pylist())
        assert column.dictionary.to_pylist() == sorted(set(held)), name

    view = coverage_index(
        series=parts.series,
        edges=parts.edges,
        facets=parts.facets,
        role_axes=ROLE_AXES,
        build_year=2026,
        exclusions={provenance: {"donors": [_EXCLUDED], "variables": [_TWO_ROLES]}},
    )
    assert view.withheld_donors(_TWO_ROLES, [provenance]) == {_EXCLUDED}
    assert view.withheld_donors(_TWO_ROLES, ["other"]) == frozenset()
    assert view.num_rows == kept.num_rows
