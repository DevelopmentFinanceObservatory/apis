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


_MEASURED = {
    "unit": "dcid:Person",
    "measurementMethod": "dcid:Census",
    "provenance": "dcid:Source",
    "value": None,
}
_OTHER = {**_TOTAL, "value": 4.0}


def _stored(rows):
    """The stored frame of `rows`, which give a value and the places it is for."""
    places = [column for column in rows[0] if column not in _MEASURED]
    built = [
        {
            "stat_var": "dcid:Count_Person",
            "time_period": "2015",
            **{column: row.get(column, stated) for column, stated in _MEASURED.items()},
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
        pytest.param([[_TOTAL]], [_OTHER], ("none", 0, None), id="other-value"),
        pytest.param(
            [[_BY_SEX], [_TOTAL]],
            [{"recipient": "KEN", "value": 1.0}],
            ("may_overlap", 0, "different_columns"),
            id="columns-of-one-table-of-two",
        ),
        pytest.param([[_BY_SEX], [_TOTAL]], [_TOTAL], ("overlaps", 1, None), id="derived-rows"),
        pytest.param(
            [[_TOTAL]],
            [{"observationAbout": "KEN", "value": 3.0}],
            ("overlaps", 1, None),
            id="other-column-name",
        ),
        pytest.param([[_FLOW]], [_BACK], ("none", 0, None), id="donor-and-recipient-swapped"),
        *(
            pytest.param(
                [[_TOTAL, {**_TOTAL, "recipient": "UGA"}]],
                # Another row states all three, so the table as a whole has each of them.
                [{**_OTHER, column: stated}, {**_OTHER, "recipient": "UGA"}],
                ("may_overlap", 0, "unit_method_or_source"),
                id=f"{'other' if stated else 'no'}-{column}-on-one-row",
            )
            for column in ("unit", "measurementMethod", "provenance")
            for stated in (None, "dcid:Another")
        ),
        pytest.param(
            [[{**_TOTAL, "unit": None}]],
            [{**_OTHER, "unit": None}],
            ("may_overlap", 0, "unit_method_or_source"),
            id="no-unit-on-either",
        ),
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
    _, found = _compared(monkeypatch, tables, [_OTHER], made_of_others=made_of_others, alone=alone)

    assert (found.verdict, found.reason) == expected


class _Store:
    def transaction(self):
        return contextlib.nullcontext()


def _compared(monkeypatch, tables, candidate, *, made_of_others=frozenset(), alone=True):
    """The withdrawn `tables`, one that is `None` with no file, and what a comparison with them says
    of `candidate`."""
    stored = {f"withdrawn{at}": rows for at, rows in enumerate(tables)}
    down = list(stored)
    stored["candidate"] = candidate

    def read(store, artifacts, version):
        if stored[version] is None:
            raise ObjectMissing(version)
        return _stored(stored[version])

    monkeypatch.setattr(overlaps, "_v2_frame", read)
    monkeypatch.setattr(
        overlaps,
        "base_versions",
        lambda tx, versions: {each: each not in made_of_others for each in versions},
    )
    withdrawn = overlaps.read_withdrawn(_Store(), None, down)
    other = overlaps.Candidate("candidate", "spec", v2=True, common=True)
    [found] = overlaps.compare(
        None, object(), withdrawn, [other], alone={"candidate"} if alone else set()
    )
    return withdrawn, found
