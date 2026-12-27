"""The analysis planner resolves labels and synonyms against its code index."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.datasets.analysis.runner.planning import resolved_breakdown_values
from dfo_apis.datasets.analysis.runner.requests import StepNode
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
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


def _keep(data: dict, column: str, values: list[str]) -> dict:
    return {
        "verb": "filter",
        "arguments": {
            "predicates": [{"kind": "category_match", "column": column, "values": values}]
        },
        "inputs": {"data": data},
    }


def _step(column: str, values: list[str]) -> StepNode:
    root = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32}
    return StepNode.model_validate(_keep(root, column, values))


def _sent(step: StepNode) -> list[str]:
    (predicate,) = step.arguments["predicates"]  # ty: ignore[not-iterable]
    return predicate["values"]  # ty: ignore[invalid-argument-type, not-subscriptable]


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

    assert _sent(resolved_breakdown_values(_step("testAxis", ["axis value a"]), index)) == [
        "TestAxisA",
        "Axis value A",
    ]


@pytest.mark.parametrize(
    ("values", "sent"),
    [
        # The label goes beside the dcid, so a frame whose cells held labels still matches.
        (["TestAxisA"], ["TestAxisA", "Axis value A"]),
        (["B", "TestAxisB"], ["TestAxisB", "Axis value B"]),
        # A value naming no code of the axis stays as given.
        (["Z", "TestAxisA"], ["Z", "TestAxisA", "Axis value A"]),
    ],
)
def test_a_value_naming_one_code_goes_as_its_dcid_and_label(
    values: list[str], sent: list[str]
) -> None:
    step = resolved_breakdown_values(_step("stat_var_testAxis", values), _hierarchical_code_index())

    assert _sent(step) == sent


def test_a_code_whose_label_another_code_shares_goes_as_its_dcid_alone() -> None:
    """Both codes hold one label, so the label would also match the other code's old cells."""
    index = _sharing(_hierarchical_code_index(), label="One label")

    assert _sent(resolved_breakdown_values(_step("testAxis", ["A"]), index)) == ["TestAxisA"]


@pytest.mark.parametrize("column", ["recipient", "stat_var", "time_period"])
def test_a_value_on_another_column_stays_as_given(column: str) -> None:
    step = _step(column, ["TestAxisA", "A"])

    assert _sent(resolved_breakdown_values(step, _hierarchical_code_index())) == ["TestAxisA", "A"]


@pytest.mark.parametrize(
    ("column", "label"),
    [
        *(("stat_var_crsPurpose", label) for label in _FRAGILITY_PURPOSES),
        ("crsTypeOfFinance", "standard loan"),
    ],
)
def test_the_website_filter_labels_each_name_one_code_of_the_recorded_index(
    column: str, label: str
) -> None:
    """Each label the website's pages filter by names one code of the code index recorded from
    dev, the index the suite's release serves, so it resolves to that code's dcid and its own
    label."""
    step = resolved_breakdown_values(_step(column, [label]), load_index(INDEX_FIXTURE))

    dcid, sent_label = _sent(step)
    assert dcid.startswith(("CRSPurposeCode", "CRSTypeOfFinance"))
    assert sent_label.casefold() == label.casefold()
