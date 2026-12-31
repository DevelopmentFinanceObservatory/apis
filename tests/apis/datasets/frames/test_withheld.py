"""Which rows an operator's entry matches (`datasets.frames.withheld`), and how the command reads
one (`maintenance.takedown_command.named_rows`)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.frames.withheld import refused_rows
from dfo_apis.maintenance.takedown_command import named_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE, DAC1
from tests.apis.datasets._frame_chunks import frame_of_rows

_VERSION = "cv_" + "a" * 32
_TRACE = {"facets": [{"axis": "provenance", "ref": "SRC"}]}


def _entry(value: str) -> WithheldRows:
    return replace(named_rows(value), version_id=_VERSION)


def _refused(value: str, *, period: str = "2021", trace=None, index=None) -> bool:
    entry = _entry(value)
    table = frame_of_rows(
        ("stat_var", "financingProvider", "financingRecipient", "time_period", "value", "unit"),
        [
            ("dcid:SV", "country/FRA", "country/UGA", period, 1.0, "USD"),
            ("dcid:SV", "country/FRA", "country/KEN", period, 1.0, "EUR"),
        ],
    ).table
    return refused_rows([table], [entry], trace=trace or _TRACE, index=index) == entry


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


_COMPONENTS = [each.dataset for each in DECLARED_COMPOSITES[CRS_INCLUSIVE].components]


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (CRS_INCLUSIVE, True),
        *((component, True) for component in _COMPONENTS),
        ("a table of the CRS", True),
        (DAC1, False),
    ],
)
@pytest.mark.parametrize("composed", [True, False], ids=["composite", "component"])
def test_the_id_of_a_composite_stands_for_its_component_tables(source, refused, composed):
    trace = {"facets": [{"axis": "provenance", "ref": CRS_INCLUSIVE if composed else CRS}]}
    if composed:
        trace["components"] = [{"provenance": each} for each in _COMPONENTS]
    elif source in _COMPONENTS:
        refused = source == CRS
    index = SimpleNamespace(dataset_of=lambda ref: CRS if ref == "a table of the CRS" else ref)
    assert _refused(f"variable=SV;source={source}", trace=trace, index=index) is refused


def test_no_table_is_read_for_an_entry_of_another_variable():
    def unread():
        raise AssertionError("a table was read")
        yield

    entry = _entry("variable=SV")
    given = {"trace": _TRACE, "index": None}
    assert refused_rows(unread(), [entry], variables={"dcid:OTHER"}, **given) is None
    with pytest.raises(AssertionError):
        refused_rows(unread(), [entry], variables={"dcid:SV"}, **given)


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
