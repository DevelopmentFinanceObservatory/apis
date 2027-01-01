"""A replay of a stored recipe resolves the labels and synonyms its filters name against its code
index."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from dfo_apis.datasets.analysis.runner.planning import Engine
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

# The purpose labels fragility-finance filters `stat_var_crsPurpose` by (the website's
# fragility-finance `_data/live.json` `purposes`), and hiv-financing's loans filter.
_FRAGILITY_PURPOSES = (
    "emergency food assistance",
    "immediate post-emergency reconstruction and rehabilitation",
    "material relief assistance and service",
    "multi-hazard response preparedness",
    "relief co-ordination and support service",
    "anti-corruption organisations and institutions",
    "child soldier prevention and demobilisation",
    "civilian peace-building, conflict prevention and resolution",
    "decentralisation and support to subnational government",
    "facilitation of orderly, safe, regular and responsible migration and mobility",
    "human rights institutions and mechanisms",
    "legal and judicial development",
    "legislature and parliament strengthening",
    "participation in international peacekeeping operations",
    "public finance management",
    "public sector policy and administrative management",
    "reintegration and small arms and light weapons control",
    "removal of land mines and explosive remnants of war",
    "security system management and reform",
    "support for democratic participation and civil society",
    "support for media and free flow of information",
    "support to end violence against women and girls",
    "women's rights organisations, movements, and institutions",
)


def _sent(
    index: CodeIndex, column: str, values: list[str], *, held: Sequence[str] = ("TestAxisA",)
) -> list[str]:
    """The values that a stored filter of `column` by `values` is run with, over a frame whose
    cells are `held`."""
    frame = build_frame(
        role_keys=[] if column in ("stat_var", "time_period") else [column],
        rows=[
            {
                "stat_var": "dcid:X",
                "time_period": "2022",
                "value": 1.0,
                "unit": "USDollar",
                column: cell,
            }
            for cell in held
        ],
    )
    predicate = {"kind": "category_match", "column": column, "values": values}
    node = {
        "op_spec": {"verb": "filter", "parameters": {"predicates": [predicate]}},
        "inputs": {"frame_ref": {"root": 0}},
    }
    (sent,) = Engine(frames=[frame], codes=index).matched(node)["parameters"]["predicates"]
    return sent["values"]


_AXIS = "stat_var_testAxis"
# The cells of a column that is no breakdown.
_HELD = {"recipient": ("TestAxisA",), "stat_var": ("dcid:TestAxisA",), "time_period": ("2022",)}


def _sharing(index: CodeIndex, *, synonym: str | None = None, label: str | None = None):
    """`index` with both test-axis codes given `synonym` or the one `label`."""
    codes = tuple(
        replace(
            row,
            synonyms=(*row.synonyms, synonym) if synonym else row.synonyms,
            label=label or row.label,
        )
        for row in index.codes
    )
    return CodeIndex(
        stamp=index.stamp,
        declarations=tuple(index.declarations.values()),
        codes=codes,
        statvars=index.statvars,
    )


def test_a_label_matched_exactly_wins_over_a_synonym() -> None:
    """A text that is one code's label and another code's synonym names the labelled code."""
    index = _hierarchical_code_index()
    codes = tuple(
        replace(row, synonyms=("Axis value A",)) if row.dcid == "TestAxisB" else row
        for row in index.codes
    )
    index = CodeIndex(
        stamp=index.stamp,
        declarations=tuple(index.declarations.values()),
        codes=codes,
        statvars=index.statvars,
    )

    assert _sent(index, _AXIS, ["axis value a"]) == ["TestAxisA", "Axis value A"]


@pytest.mark.parametrize(
    ("values", "sent"),
    [
        # A value the frame has stays as given.
        (["TestAxisA"], ["TestAxisA"]),
        # The label goes beside the dcid, so a frame whose cells held labels still matches.
        (["B", "TestAxisB"], ["TestAxisB", "Axis value B"]),
        # A value naming no code of the axis stays as given.
        (["Z", "A"], ["Z", "TestAxisA", "Axis value A"]),
    ],
)
def test_a_value_naming_one_code_goes_as_its_dcid_and_label(
    values: list[str], sent: list[str]
) -> None:
    held = ("TestAxisA", "TestAxisB")

    assert _sent(_hierarchical_code_index(), _AXIS, values, held=held) == sent


def test_a_code_whose_label_another_code_shares_goes_as_its_dcid_alone() -> None:
    """Both codes hold one label, so the label would also match the other code's old cells."""
    index = _sharing(_hierarchical_code_index(), label="One label")

    assert _sent(index, _AXIS, ["A"]) == ["TestAxisA"]


@pytest.mark.parametrize("column", list(_HELD))
def test_a_value_on_another_column_stays_as_given(column: str) -> None:
    assert _sent(_hierarchical_code_index(), column, ["A"], held=_HELD[column]) == ["A"]


@pytest.mark.parametrize(
    ("column", "label"),
    [
        *(("stat_var_crsPurpose", label) for label in _FRAGILITY_PURPOSES),
        ("stat_var_crsTypeOfFinance", "standard loan"),
    ],
)
def test_the_website_filter_labels_each_name_one_code_of_the_recorded_index(
    column: str, label: str
) -> None:
    """Each label the website's pages filter by names one code of the code index recorded from
    dev, the index the suite's release serves, so it resolves to that code's dcid and its own
    label."""
    index = load_index(INDEX_FIXTURE)
    held = [row.dcid for row in index.codes if row.label.casefold() == label.casefold()]

    dcid, sent_label = _sent(index, column, [label], held=held)
    assert dcid.startswith(("CRSPurposeCode", "CRSTypeOfFinance"))
    assert sent_label.casefold() == label.casefold()
