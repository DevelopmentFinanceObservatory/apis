"""Which rows an operator's entry matches (`datasets.frames.withheld`), and how the command reads
one (`maintenance.withhold_rows.named_rows`)."""

from __future__ import annotations

import argparse

import pytest

from dfo_apis.datasets.frames.withheld import refused_rows
from dfo_apis.maintenance.withhold_rows import named_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows
from tests.apis.datasets._frame_chunks import frame_of_rows

_VERSION = "cv_" + "a" * 32
_TRACE = {"facets": [{"axis": "provenance", "ref": "SRC"}]}


def _entry(value: str) -> WithheldRows:
    return named_rows(value).of(_VERSION)


def _refused(value: str, *, period: str = "2021", trace=None) -> bool:
    entry = _entry(value)
    table = frame_of_rows(
        ("stat_var", "financingProvider", "financingRecipient", "time_period", "value", "unit"),
        [
            ("dcid:SV", "country/FRA", "country/UGA", period, 1.0, "USD"),
            ("dcid:SV", "country/FRA", "country/KEN", period, 1.0, "EUR"),
        ],
    ).table
    return refused_rows([table], [entry], trace=trace or _TRACE, index=None) == entry


@pytest.mark.parametrize(
    ("value", "refused"),
    [
        ("variable=SV", True),
        ("variable=OTHER", False),
        ("variable=dcid:SV;nodes=country/FRA+country/KEN", True),
        ("variable=SV;nodes=country/UGA+country/KEN", False),
        ("variable=SV;nodes=country/KEN;periods=2021", True),
        ("variable=SV;periods=2019..2020", False),
        ("variable=SV;periods=2020..", True),
        ("variable=SV;periods=..2020", False),
    ],
)
def test_an_entry_matches_a_row_that_has_every_part_it_names(value, refused):
    assert _refused(value) is refused


@pytest.mark.parametrize(
    ("named", "period", "refused"),
    [
        ("2021-03", "2021", True),
        ("2021", "2021-03", True),
        ("2021-03", "2021-04", False),
        ("2021-03..2021-05", "2021-06-01", False),
        ("2020", "2019/2021", True),
        ("2022..", "2019/2021", False),
        ("2021..", "2020/2022", True),
        ("..2018", "2019/2021", False),
    ],
)
def test_a_period_matches_each_one_it_shares_time_with(named, period, refused):
    assert _refused(f"variable=SV;periods={named}", period=period) is refused


def test_a_source_counts_only_where_the_trace_names_sources():
    named = "variable=SV;source=OTHER"
    assert not _refused(named)
    assert _refused("variable=SV;source=SRC")
    assert _refused(named, trace={"resolved_stat_vars": []})


@pytest.mark.parametrize(
    "value",
    [
        "nodes=country/KEN",
        "variable=",
        "variable=SV;place=country/KEN",
        "variable=SV;variable=SV",
        "variable=SV;nodes=a++b",
        "variable=SV;periods=..",
        "variable=SV;periods=2021..2019",
        "variable=SV;periods=last year",
    ],
)
def test_a_value_the_command_cannot_read_is_refused(value):
    with pytest.raises(argparse.ArgumentTypeError):
        named_rows(value)
