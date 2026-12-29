"""How a takedown compares a public version's rows with the withdrawn ones."""

from __future__ import annotations

import contextlib
import io

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.maintenance import overlaps
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    write_canonical_frame,
)

_BY_SEX = {"recipient": "KEN", "sex": "Female", "value": 1.0}
_TOTAL = {"recipient": "KEN", "value": 3.0}
_FLOW = {"donor": "KEN", "recipient": "UGA", "value": 0.0}
_BACK = {"donor": "UGA", "recipient": "KEN", "value": 0.0}


_LATER = {**_TOTAL, "period": "2016"}
_GDP = {"variable": "Amount_EconomicActivity"}
_UNNAMED = {"variable": "Unnamed"}
_CONVERTED = {**_TOTAL, "unit": "dcid:EUR_Constant_2022"}


def _stored(rows):
    """The stored frame of `rows`, which give a value and the places it is for."""
    places = [column for column in rows[0] if column not in ("value", "unit", "period", "variable")]
    built = [
        {
            "stat_var": f"dcid:{row.get('variable', 'Count_Person')}",
            "time_period": row.get("period", "2015"),
            "unit": row.get("unit", "dcid:Person"),
            "measurementMethod": "dcid:Census",
            "provenance": "dcid:Source",
            "value": row["value"],
            **{column: f"dcid:{row[column]}" for column in places},
        }
        for row in rows
    ]
    sink = io.BytesIO()
    write_canonical_frame((Frame.build(role_keys=places, rows=built),), sink=sink)
    return sink.getvalue(), CANONICAL_FRAME_MEDIA_TYPE, "sha256:0"


@pytest.mark.parametrize(
    ("tables", "candidate", "expected"),
    [
        pytest.param([[_TOTAL]], [_LATER], ("none", 0, None), id="other-period"),
        pytest.param([[_TOTAL]], [{**_TOTAL, "recipient": "UGA"}], ("none", 0, None), id="place"),
        *(
            pytest.param([[down]], [row], ("may_overlap", 0, "same_series_and_period"), id=name)
            for name, down, row in (
                ("other-value", _TOTAL, {**_TOTAL, "value": 4.0}),
                ("converted-twice", _CONVERTED, {**_CONVERTED, "value": 3.1}),
                ("converted-once", _TOTAL, {**_CONVERTED, "value": 3.1}),
                ("no-unit", _TOTAL, {**_TOTAL, "unit": None}),
            )
        ),
        pytest.param(
            [[_BY_SEX], [_TOTAL]],
            [{"recipient": "KEN", "value": 1.0}],
            ("may_overlap", 0, "different_columns"),
            id="columns-of-one-table-of-two",
        ),
        pytest.param([[_BY_SEX]], [{**_TOTAL, **_GDP}], ("none", 0, None), id="other-variable"),
        pytest.param([[_BY_SEX], [_TOTAL]], [_TOTAL], ("overlaps", 1, None), id="derived-rows"),
        pytest.param(
            [[_TOTAL]],
            [{"observationAbout": "KEN", "value": 3.0}],
            ("overlaps", 1, None),
            id="other-column-name",
        ),
        pytest.param([[_FLOW]], [_BACK], ("none", 0, None), id="donor-and-recipient-swapped"),
        pytest.param([[_FLOW, _BACK]], [_FLOW, _BACK], ("overlaps", 2, None), id="both-ways"),
    ],
)
def test_a_version_is_cleared_only_against_every_withdrawn_table(
    monkeypatch, tables, candidate, expected
):
    withdrawn, found = _compared(monkeypatch, tables, candidate)

    assert not withdrawn.unread
    assert withdrawn.count == sum(map(len, tables))
    assert (found.verdict, found.shared, found.reason) == expected
    assert found.rows == len(candidate)
    assert found.other_values == (found.reason in ("same_series_and_period", "different_columns"))


@pytest.mark.parametrize("missing", ["cell", "column"])
@pytest.mark.parametrize(
    ("down", "candidate"),
    [
        ([_BY_SEX, {**_BY_SEX, **_UNNAMED}], [{**_TOTAL, **_GDP}]),
        ([_BY_SEX], [{**_TOTAL, **_GDP}, {**_TOTAL, **_UNNAMED}]),
        ([{**_TOTAL, **_UNNAMED}], [{**_TOTAL, **_GDP}]),
    ],
    ids=["withdrawn-unnamed", "candidate-unnamed", "same-columns"],
)
def test_no_table_is_cleared_when_a_row_names_no_variable(monkeypatch, down, candidate, missing):
    """A stored frame of another writer can leave the variable of a row, or its column, out."""
    read = overlaps._rows

    def without_names(*frame):
        columns, rows = read(*frame)
        at, rows = columns.index("stat_var"), list(rows)
        if not any("Unnamed" in str(row[at]) for row in rows):
            return columns, rows
        if missing == "column":
            return tuple(c for c in columns if c != "stat_var"), [
                (*row[:at], *row[at + 1 :]) for row in rows
            ]
        return columns, [
            tuple(None if "Unnamed" in str(cell) else cell for cell in row) for row in rows
        ]

    monkeypatch.setattr(overlaps, "_rows", without_names)

    withdrawn, found = _compared(monkeypatch, [down], candidate)

    assert not withdrawn.unread
    assert (found.verdict, found.reason) == ("may_overlap", "no_variable")


@pytest.mark.parametrize(
    ("tables", "made_of_others", "alone", "expected"),
    [
        # A derived version takes no part, whatever its columns, and read or not.
        ([[_TOTAL], [_BY_SEX]], {"withdrawn1"}, True, ("none", None)),
        ([[_TOTAL], None], {"withdrawn1"}, True, ("none", None)),
        ([[_TOTAL], None], set(), True, ("may_overlap", "withdrawn_rows_unread")),
        ([[_TOTAL]], {"withdrawn0"}, True, ("may_overlap", "made_of_others")),
        ([[_TOTAL]], set(), False, ("may_overlap", "made_of_others")),
    ],
    ids=["derived-too", "derived-unread", "base-unread", "derived-alone", "candidate-of-others"],
)
def test_only_figures_of_their_own_clear_a_version(
    monkeypatch, tables, made_of_others, alone, expected
):
    _, found = _compared(monkeypatch, tables, [_LATER], made_of_others=made_of_others, alone=alone)

    assert (found.verdict, found.reason) == expected


_UNKNOWN, _EXPIRED = {"input1": "no_record"}, {"input1": "expired"}


@pytest.mark.parametrize(
    ("inputs", "origins", "expected"),
    [
        ([[_LATER]], {}, ("none", None, None)),
        # A sum has other columns than its base, and neither they nor its places say anything.
        ([[_LATER], [{**_TOTAL, "recipient": "UGA"}]], {}, ("none", None, None)),
        ([[_LATER], [_CONVERTED]], {}, ("made_of_others", "input1", "same_series_and_period")),
        ([[_LATER], [_TOTAL]], {}, ("made_of_others", "input1", "some_rows")),
        ([[_LATER], [_BY_SEX]], {}, ("made_of_others", "input1", "different_columns")),
        ([[_LATER], [{**_BY_SEX, **_GDP}]], {}, ("none", None, None)),
        ([[_LATER], None], {}, ("made_of_others", "input1", "no_file")),
        ([[_LATER], [_LATER]], {"unusable": _UNKNOWN}, ("made_of_others", "input1", "no_record")),
        ([[_LATER], [_LATER]], {"unusable": _EXPIRED}, ("made_of_others", "input1", "expired")),
        (
            [[_LATER], [_LATER]],
            {"alone": {"input0"}},
            ("made_of_others", "input1", "withdrawn_made_from_it"),
        ),
        # The run did not get to it, so the dry run has to be repeated.
        ([[_LATER]] * 4, {}, ("version_limit", "input3", "version_limit")),
    ],
    ids=[
        *("clean", "two-clean", "converted", "shares-a-row", "other-columns"),
        *("other-variable", "no-file"),
        *("no-record", "expired", "source-of-withdrawn", "limit"),
    ],
)
def test_a_version_made_of_others_is_cleared_by_every_base_version_under_it(
    monkeypatch, inputs, origins, expected
):
    """Two sums of the same inputs, compared in one run: each version is read once."""
    names = [f"input{at}" for at in range(len(inputs))]
    stored = {"withdrawn0": [_TOTAL], **dict(zip(names, inputs, strict=True))}
    stored |= {sum_: [{"region": "AFR", "value": 9.0}] for sum_ in ("sum0", "sum1")}
    reads = _files(monkeypatch, stored)
    monkeypatch.setattr(overlaps, "COMPARED", 4)
    withdrawn = overlaps.read_withdrawn(_Store(), None, ["withdrawn0"])
    sums = [overlaps.Candidate(each, "spec", v2=True, common=True) for each in ("sum0", "sum1")]

    found = overlaps.compare(
        None,
        object(),
        withdrawn,
        sums,
        origins=overlaps.Origins(
            **{"alone": {*names}, "bases": {each.version: {*names} for each in sums}, **origins}
        ),
    )

    assert len(reads) == len({*reads})
    said = [
        (each.verdict if each.reason is None else each.reason, *(each.uncleared or (None, None)))
        for each in found
    ]
    # The first sum and its inputs use the limit up, so the second is not read at all.
    later = ("version_limit", None, None) if expected[0] == "version_limit" else expected
    assert said == [expected, later]


class _Store:
    def transaction(self):
        return contextlib.nullcontext()


def _compared(monkeypatch, tables, candidate, *, made_of_others=frozenset(), alone=True):
    """The withdrawn `tables`, one that is `None` with no file, and what a comparison with them says
    of `candidate`."""
    stored = {f"withdrawn{at}": rows for at, rows in enumerate(tables)}
    down = list(stored)
    stored["candidate"] = candidate

    _files(monkeypatch, stored, made_of_others=made_of_others)
    withdrawn = overlaps.read_withdrawn(_Store(), None, down)
    other = overlaps.Candidate("candidate", "spec", v2=True, common=True)
    [found] = overlaps.compare(
        None,
        object(),
        withdrawn,
        [other],
        origins=overlaps.Origins(alone={"candidate"} if alone else set()),
    )
    return withdrawn, found


def _files(monkeypatch, stored, *, made_of_others=frozenset()):
    """Serve the rows `stored` has for each version, one that is `None` with no file, and return the
    list that each read adds its version to."""
    reads = []

    def read(store, artifacts, version):
        reads.append(version)
        if stored[version] is None:
            raise ObjectMissing(bucket="pinned", object_name=version)
        return _stored(stored[version])

    monkeypatch.setattr(overlaps, "_v2_frame", read)
    monkeypatch.setattr(
        overlaps,
        "base_versions",
        lambda tx, versions: {each: each not in made_of_others for each in versions},
    )
    return reads
