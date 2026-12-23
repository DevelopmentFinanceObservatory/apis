"""How a takedown compares a public version's rows with the withdrawn ones."""

from __future__ import annotations

import io

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.maintenance import overlaps
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    write_canonical_frame,
)

_BY_SEX = {"recipient": "KEN", "sex": "Female", "value": 1.0}
_TOTAL = {"recipient": "KEN", "value": 3.0}
_FLOW = {"donor": "KEN", "recipient": "UGA", "value": 0.0}
_BACK = {"donor": "UGA", "recipient": "KEN", "value": 0.0}


def _stored(rows):
    """The stored frame of `rows`, which give a value and the places it is for."""
    places = [column for column in rows[0] if column not in ("value", "unit")]
    built = [
        {
            "stat_var": "dcid:Count_Person",
            "time_period": "2015",
            "unit": row.get("unit", "dcid:Person"),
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
        pytest.param([[_TOTAL]], [{**_TOTAL, "value": 4.0}], ("none", 0, None), id="other-value"),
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
        pytest.param(
            [[_TOTAL]],
            [{**_TOTAL, "unit": None}],
            ("may_overlap", 0, "different_columns"),
            id="old-table-with-no-unit",
        ),
        pytest.param([[_FLOW, _BACK]], [_FLOW, _BACK], ("overlaps", 2, None), id="both-ways"),
    ],
)
def test_a_version_is_cleared_only_against_every_withdrawn_table(
    monkeypatch, tables, candidate, expected
):
    frames = {f"withdrawn{at}": _stored(rows) for at, rows in enumerate(tables)}
    frames["candidate"] = _stored(candidate)
    monkeypatch.setattr(overlaps, "_v2_frame", lambda store, artifacts, version: frames[version])

    withdrawn = overlaps.read_withdrawn(None, None, [each for each in frames if "with" in each])
    other = overlaps.Candidate("candidate", "spec", v2=True, common=True)
    [found] = overlaps.compare(None, object(), withdrawn, [other])

    assert not withdrawn.unread
    assert withdrawn.count == sum(map(len, tables))
    assert (found.verdict, found.shared, found.reason) == expected
    assert found.rows == len(candidate)
