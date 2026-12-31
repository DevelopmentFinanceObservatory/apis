"""`encode_query_options` writes each option under its dotted key: lists comma-joined, code
systems and codes sorted."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.frames.query_options import encode_query_options
from dfo_apis.datasets.models.options import MintOptions

# (body options, the keys the encoder writes beside `format` and `bundle`)
_ENCODED: list[tuple[dict[str, object], dict[str, str]]] = [
    ({}, {}),
    ({"format": "parquet"}, {"format": "parquet"}),
    ({"format": "xlsx", "bundle": False}, {"format": "xlsx", "bundle": "false"}),
    (
        {"groupby": {"by": ["provider", "recipient"], "op": "sum"}},
        {"groupby.by": "provider,recipient", "groupby.op": "sum"},
    ),
    (
        {
            "groupby": {
                "by": ["time_period", "crsPurpose", "crsTypeOfFinance"],
                "op": "sum",
                "levels": {"crsTypeOfFinance": 1, "crsPurpose": 0},
            }
        },
        {
            "groupby.by": "time_period,crsPurpose,crsTypeOfFinance",
            "groupby.op": "sum",
            "groupby.levels": "crsPurpose:0,crsTypeOfFinance:1",
        },
    ),
    (
        {
            "groupby": {
                "by": ["time_period", "crsPurpose", "crsTypeOfFinance"],
                "op": "sum",
                "codes": {
                    "crsTypeOfFinance": ["dcid:CRSTypeOfFinanceCode421"],
                    "crsPurpose": ["CRSPurposeCode120", "CRSPurposeCode111"],
                },
            }
        },
        {
            "groupby.by": "time_period,crsPurpose,crsTypeOfFinance",
            "groupby.op": "sum",
            "groupby.codes": (
                "crsPurpose:CRSPurposeCode111|CRSPurposeCode120,"
                "crsTypeOfFinance:dcid:CRSTypeOfFinanceCode421"
            ),
        },
    ),
    (
        {
            "format": "parquet",
            "bundle": False,
            "groupby": {"by": ["recipient"], "op": "sum"},
            "pivot": {"index": "year", "columns": "recipient"},
            "columns": ["year", "recipient", "value", "unit"],
        },
        {
            "format": "parquet",
            "bundle": "false",
            "groupby.by": "recipient",
            "groupby.op": "sum",
            "pivot.index": "year",
            "pivot.columns": "recipient",
            "columns": "year,recipient,value,unit",
        },
    ),
    (
        {"format": "parquet", "bundle": False, "layout": "frame"},
        {"format": "parquet", "bundle": "false", "layout": "frame"},
    ),
    ({"without_party_totals": True}, {"without_party_totals": "true"}),
    ({"party_totals": False}, {"without_party_totals": "true"}),
    ({"party_totals": True}, {}),
]


@pytest.mark.parametrize(("body", "encoded"), _ENCODED, ids=[str(row[0])[:80] for row in _ENCODED])
def test_options_encode_under_their_dotted_keys(
    body: dict[str, object], encoded: dict[str, str]
) -> None:
    defaults = {"format": "csv", "bundle": "true"}

    assert encode_query_options(MintOptions.model_validate(body)) == defaults | encoded
