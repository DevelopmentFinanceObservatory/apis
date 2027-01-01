"""Tests for the step sentences and computed names, `dfo_data_tools.description.text.steps_text`."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from collections.abc import Mapping
from typing import Any, cast

import pytest
from dfo_descriptions import operations, schema_dir
from pydantic import TypeAdapter

from dfo_data_tools.description.records.facts import CaveatFact, ComposedVariable
from dfo_data_tools.description.records.steps import (
    Choice,
    ComposedUnit,
    EntityCoverage,
    LeftOut,
    SimpleUnit,
    Step,
    StepRef,
    Summed,
    VersionRef,
)
from dfo_data_tools.description.records.stored import LONG_TEXT_MAX_LENGTH
from dfo_data_tools.description.text.blocks import Words, caveats
from dfo_data_tools.description.text.caveats_text import caveat_text
from dfo_data_tools.description.text.citation import (
    FIGURE_CHANGING_OPS,
    FIGURE_PRESERVING_OPS,
    citation_line,
)
from dfo_data_tools.description.text.steps_text import (
    PartyNouns,
    composed_names,
    describe_steps,
    name_computed,
    names_apart,
    step_output_names,
    templated_operations,
)
from dfo_data_tools.description.words.vocabulary import (
    COMPOSER_VERSION,
    Vocabulary,
    build_vocabulary,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, MeasureIndex
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, RoleNoun

_STEPS = TypeAdapter(list[Step])

_ODA = VersionRef(
    id="spec_4b1f0c2d9e8a7b6c5d4e3f2a1b0c9d8e",
    content_version="cv_0f1e2d3c4b5a69788796a5b4c3d2e1f0",
    label="Gross ODA disbursements",
)
_GNI = VersionRef(
    id="spec_7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d",
    content_version="cv_1a2b3c4d5e6f708192a3b4c5d6e7f809",
    label="Gross national income",
)
_PER_USD = ComposedUnit(
    numerator=SimpleUnit(ref="USDollar", label="US dollars"),
    denominator=SimpleUnit(ref="USDollar", label="US dollars"),
)

_INDEX = CodeIndex(
    stamp=IndexStamp(
        graph_endpoint="https://graph.test",
        code_counts={},
        statvar_shape_counts={},
        content_hash="index-hash",
    ),
    declarations=[],
    codes=[],
    statvars=(),
)


def _vocabulary(labels: Mapping[str, str] | None = None) -> Vocabulary:
    return build_vocabulary(
        index=_INDEX,
        measure_index=MeasureIndex(axes=(), values=(), partition_labels=()),
        labels=labels or {},
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )


def _retrieve(step_id: str, version: VersionRef) -> Step:
    return Step(id=step_id, op="retrieve", input=version, options={})


def _quotient(op: str = "quotient", params: dict[str, Any] | None = None) -> Step:
    return Step(
        id="s3",
        op=op,
        inputs={"numerator": "s1", "denominator": "s2"},
        policy="quotient_of_intersect_periods",
        params={"numerator_by": ["recipient"]} if params is None else params,
        kept={"entities": 38, "periods": 15, "entities_with_fewer_periods": 6},
        left_out=[
            LeftOut(reason="unmatched_key", count=9, of="entities"),
            LeftOut(reason="period_unmatched", count=5, of="entities"),
            LeftOut(reason="zero_denominator", count=2, of="entities"),
        ],
        unit=_PER_USD,
    )


def _ratio(op: str, inputs: dict[str, Any] | None = None) -> Step:
    return Step(
        id="s3",
        op=op,
        inputs={"numerator": "s1", "denominator": "s2"} if inputs is None else inputs,
    )


def _sum_without(step_id: str, column: str, *members: str) -> Step:
    """A sum of `s1` that leaves `members` of `column` out."""
    return Step(
        id=step_id,
        op="aggregate",
        input="s1",
        params={"leave_out": [{"column": column, "values": [f"dcid:{one}" for one in members]}]},
    )


def _chain(op: str = "quotient") -> list[Step]:
    return [_retrieve("s1", _ODA), _retrieve("s2", _GNI), _quotient(op)]


def _texts(steps: list[Step], **context: Any) -> list[str]:
    served = describe_steps(steps, _vocabulary(), **context).served
    assert served is not None
    return [str(step["text"]) for step in served]


# The quotient chain


def test_quotient_chain_reads_one_sentence_per_step_with_counts_from_the_record() -> None:
    """38 of 54 is the 38 kept plus the 16 entities left out; the parties are the recipients
    the numerator groups by, and the periods the version's grain."""
    assert _texts(_chain(), grain="year") == [
        "Retrieved gross ODA disbursements.",
        "Retrieved gross national income.",
        "Divided gross ODA disbursements by gross national income for each year both report: "
        "38 of 54 recipients kept, 6 of them with fewer than 15 years; 16 left out, 9 with no "
        "gross national income figure, 5 sharing no year with it and 2 with zero gross "
        "national income.",
    ]


def test_a_share_within_its_own_total_reads_each_party_against_the_total() -> None:
    steps = [
        _retrieve("s1", _ODA),
        Step(id="s2", op="aggregate", input="s1"),
        Step(
            id="s3",
            op="share",
            inputs={"numerator": "s1", "denominator": "s2"},
            params={"numerator_by": ["recipient"]},
        ),
    ]

    assert _texts(steps, grain="year")[-1] == (
        "Took each recipient's share of the total of gross ODA disbursements for each year."
    )


@pytest.mark.parametrize(
    ("context", "params", "parties", "periods"),
    [
        pytest.param({"grain": "year"}, None, "recipients", "years", id="aid-generic"),
        pytest.param(
            {"grain": "year", "family": "debt_stock"}, None, "debtors", "years", id="debt-family"
        ),
        pytest.param({}, None, "recipients", "periods", id="no-grain-reads-periods"),
        pytest.param({"grain": "year"}, {}, "entities", "years", id="no-role-reads-entities"),
    ],
)
def test_parties_and_periods_take_their_nouns_from_data(
    context: dict[str, Any], params: dict[str, Any] | None, parties: str, periods: str
) -> None:
    steps = [_retrieve("s1", _ODA), _retrieve("s2", _GNI), _quotient(params=params)]

    text = _texts(steps, **context)[-1]

    assert f"38 of 54 {parties} kept" in text
    assert f"fewer than 15 {periods}" in text


def test_a_step_record_is_served_whole_with_its_sentence() -> None:
    described = describe_steps(_chain(), _vocabulary())

    assert described.gaps == []
    assert described.served is not None
    quotient = described.served[-1]
    assert {key: value for key, value in quotient.items() if key != "text"} == json.loads(
        _quotient().model_dump_json()
    )


def test_growth_counts_what_it_kept_of_all_it_was_given() -> None:
    growth = Step(
        id="s2",
        op="growth",
        input="s1",
        policy="growth_endpoint_years",
        params={"start": "2015", "end": "2024"},
        kept={"entities": 20},
        left_out=[LeftOut(reason="endpoint_missing", count=25, of="entities")],
    )

    assert _texts([_retrieve("s1", _ODA), growth], grain="year")[-1] == (
        "Took the change in gross ODA disbursements from 2015 to 2024: 20 of 45 entities "
        "kept; 25 left out with no value in 2015 or 2024."
    )


@pytest.mark.parametrize(
    ("derivation", "text"),
    [
        pytest.param(
            "percent_change",
            "Took the percent change in gross ODA disbursements from 2015 to 2024.",
            id="percent-change",
        ),
        pytest.param(
            "difference",
            "Took the difference in gross ODA disbursements from 2015 to 2024.",
            id="difference",
        ),
    ],
)
def test_a_stat_cards_change_names_its_derivation_and_basis(derivation: str, text: str) -> None:
    select = Step(id="select", op="select", input=_ODA, policy="card_selection")
    change = Step(
        id="change",
        op="change",
        input="select",
        policy="change_between_basis_periods",
        params={"derivation": derivation, "basis": ["2015", "2024"]},
    )

    assert _texts([select, change])[-1] == text


def test_rank_counts_shortfall_from_entity_coverage() -> None:
    rank = Step(
        id="s2",
        op="rank",
        input="s1",
        policy="rank_what_is_present",
        params={"limit": 2, "order": "descending"},
        kept={"entities": 2},
        entity_coverage=[
            EntityCoverage(entity=StepRef(ref="country/NGA"), periods=15, of=15),
            EntityCoverage(entity=StepRef(ref="country/ETH"), periods=14, of=15),
        ],
    )

    text = _texts([_retrieve("s1", _ODA), rank], grain="year")[-1]

    assert text == (
        "Ranked entities by gross ODA disbursements, keeping the top 2: 2 entities kept, "
        "1 of them with fewer than 15 years."
    )


@pytest.mark.parametrize(
    ("op", "params", "family", "text"),
    [
        pytest.param(
            "share",
            {"numerator_by": ["financingRecipient"]},
            None,
            "Took each recipient's share of the total of gross ODA disbursements for each year: "
            "2 recipients kept; left out 1 group total.",
            id="share",
        ),
        pytest.param(
            "aggregate",
            {"group_by": ["financingRecipient"]},
            None,
            "Aggregated gross ODA disbursements, skipping absent values: 2 recipients kept; "
            "left out 1 group total.",
            id="aggregate",
        ),
        pytest.param(
            "aggregate",
            {"group_by": ["financingRecipient"]},
            "debt_stock",
            "Aggregated gross ODA disbursements, skipping absent values: 2 debtors kept; "
            "left out 1 group total.",
            id="aggregate-debt-family",
        ),
    ],
)
def test_a_pooled_party_total_reads_as_a_group_total_outside_the_kept_count(
    op: str, params: dict[str, Any], family: str | None, text: str
) -> None:
    """A party total of the pooled role reads as a group total, the noun dfo-ai's get_data
    lead gives it, and never joins the kept parties' "of N"."""
    inputs: dict[str, Any] = (
        {"inputs": {"numerator": "s1", "denominator": "s1"}} if op == "share" else {"input": "s1"}
    )
    step = Step(
        id="s2",
        op=op,
        **inputs,
        params=params,
        kept={"entities": 2},
        left_out=[
            LeftOut(reason="party_total", count=1, of="pooled_entities", role="financingProvider")
        ],
    )

    assert _texts([_retrieve("s1", _ODA), step], grain="year", family=family)[-1] == text


def _ranked_cuts(*cuts: LeftOut) -> Step:
    """A rank of providers by gross ODA that left out `cuts`."""
    return Step(
        id="s2",
        op="rank",
        input="s1",
        params={"rank_by": ["financingProvider"], "limit": 2, "order": "descending"},
        kept={"entities": 2},
        left_out=list(cuts),
    )


_TOTALS_CUT = LeftOut(
    reason="party_total",
    count=14,
    of="pooled_entities",
    role="financingProvider",
    unranked_members=5,
    undeclared_totals=0,
)
_RESIDUALS_CUT = LeftOut(
    reason="party_residual", count=25, of="pooled_entities", role="financingRecipient"
)


def test_a_pooled_residual_is_counted_in_searchs_words() -> None:
    """A residual cut reads as Search counts residual members: "25 unallocated amounts" on
    the destination axis, beside the totals' own reason, with no gap."""
    described = describe_steps(
        [_retrieve("s1", _ODA), _ranked_cuts(_TOTALS_CUT, _RESIDUALS_CUT)],
        _vocabulary(),
        grain="year",
    )

    assert described.served is not None
    assert str(described.served[-1]["text"]).endswith(
        "left out 14 group totals; left out 25 unallocated amounts."
    )
    assert described.gaps == []


@pytest.mark.parametrize(
    ("cuts", "text"),
    [
        pytest.param(
            (_RESIDUALS_CUT,),
            "25 unallocated amounts were left out of the ranking.",
            id="residuals",
        ),
        pytest.param(
            (_TOTALS_CUT.model_copy(update={"unranked_members": 0}),),
            "14 group totals were left out of the ranking.",
            id="totals-alone",
        ),
        pytest.param(
            (_TOTALS_CUT.model_copy(update={"unranked_members": 0, "undeclared_totals": 2}),),
            "14 group totals were left out of the ranking. Of those totals, 2 have members that "
            "are not known, so some of their amounts may appear in no figure here.",
            id="totals-with-undeclared-groups",
        ),
        pytest.param(
            (_TOTALS_CUT.model_copy(update={"undeclared_totals": 1}),),
            "14 group totals were left out of the ranking. Those totals include 5 providers "
            "that are not ranked, so their amounts appear in no figure here. Of those totals, 1 "
            "has members that are not known, so some of their amounts may appear in no figure "
            "here.",
            id="totals-with-unranked-members-and-an-undeclared-group",
        ),
        pytest.param(
            (
                LeftOut(
                    reason="party_total", count=14, of="pooled_entities", role="financingProvider"
                ),
            ),
            "14 group totals were left out of the ranking. Of those totals, 14 were not checked "
            "against the ranking, so some of their amounts may appear in no figure here.",
            id="totals-not-counted",
        ),
        pytest.param(
            (
                LeftOut(
                    reason="party_total",
                    count=1,
                    of="pooled_entities",
                    role="financingProvider",
                    unranked_members=0,
                    undeclared_totals=1,
                ),
            ),
            "1 group total was left out of the ranking. Of those totals, 1 has members that are "
            "not known, so some of their amounts may appear in no figure here.",
            id="one-undeclared-total",
        ),
        pytest.param(
            (
                LeftOut(
                    reason="party_total", count=3, of="pooled_entities", role="financingRecipient"
                ),
            ),
            "3 group totals were left out of the ranking.",
            id="totals-of-a-role-not-ranked",
        ),
        pytest.param(
            (
                LeftOut(
                    reason="party_total",
                    count=1,
                    of="pooled_entities",
                    role="financingProvider",
                    unranked_members=1,
                    undeclared_totals=0,
                ),
            ),
            "1 group total was left out of the ranking. Those totals include 1 provider that "
            "is not ranked, so their amounts appear in no figure here.",
            id="one-total-one-unranked-member",
        ),
        pytest.param(
            (_TOTALS_CUT, _RESIDUALS_CUT),
            "14 group totals and 25 unallocated amounts were left out of the ranking. Those "
            "totals include 5 providers that are not ranked, so their amounts appear in no "
            "figure here.",
            id="totals-with-unranked-members-and-residuals",
        ),
    ],
)
def test_a_rank_coverage_gap_counts_the_pooled_parties_it_left_out(
    cuts: tuple[LeftOut, ...], text: str
) -> None:
    """A ranking's cuts count pooled parties, so its coverage caveat words them as its step
    sentence does, and states how many members of its left-out totals are not ranked."""
    steps = [_retrieve("s1", _ODA), _ranked_cuts(*cuts)]

    assert (
        caveat_text(
            {"kind": "coverage_gap", "step": "s2"},
            steps=steps,
            vocabulary=_vocabulary(),
            grain="year",
            family="aid",
        )
        == text
    )


def test_a_rank_of_two_roles_words_each_roles_totals_by_their_own_counts() -> None:
    """A ranking of providers and recipients that counted the provider totals' members and
    not the recipient totals' says the 3 recipient totals were not checked, and holds the
    provider totals' counts to theirs."""
    rank = _ranked_cuts(
        _TOTALS_CUT.model_copy(update={"undeclared_totals": 2}),
        LeftOut(reason="party_total", count=3, of="pooled_entities", role="financingRecipient"),
    )
    rank = rank.model_copy(
        update={"params": {**rank.params, "rank_by": ["financingProvider", "financingRecipient"]}}
    )

    assert caveat_text(
        {"kind": "coverage_gap", "step": "s2"},
        steps=[_retrieve("s1", _ODA), rank],
        vocabulary=_vocabulary(),
        grain="year",
        family="aid",
    ).endswith(
        "Those totals include 5 providers that are not ranked, so their amounts appear in no "
        "figure here. Of those totals, 2 have members that are not known and 3 were not "
        "checked against the ranking, so some of their amounts may appear in no figure here."
    )


@pytest.mark.parametrize(
    ("reason", "text", "gaps"),
    [
        pytest.param(
            "party_residual",
            "left out 3 parties that the source publishes for amounts no single party reports.",
            ["steps.s2.left_out.0.role"],
            id="residuals-read-parties-with-a-gap",
        ),
        pytest.param("party_total", "left out 3 group totals.", [], id="totals-need-no-noun"),
    ],
)
def test_a_pooled_count_of_a_role_with_no_noun(reason: str, text: str, gaps: list[str]) -> None:
    """On a role no flow axis names, a count the role's noun words reads "parties", with a
    gap, and group totals read as they do on any role."""
    step = Step(
        id="s2",
        op="aggregate",
        input="s1",
        params={"group_by": ["financingRecipient"]},
        kept={"entities": 2},
        left_out=[LeftOut(reason=reason, count=3, of="pooled_entities", role="sector")],
    )

    described = describe_steps([_retrieve("s1", _ODA), step], _vocabulary(), grain="year")

    assert described.served is not None
    assert str(described.served[-1]["text"]).endswith(f"2 recipients kept; {text}")
    assert described.gaps == gaps


# Labels


@pytest.mark.parametrize(
    ("labels", "stored", "evidence", "label", "at_mint", "gap"),
    [
        pytest.param(
            {"country/NGA": "Nigeria"}, "Old name", {}, "Nigeria", False, False, id="today"
        ),
        pytest.param({}, "Old name", {}, "Old name", True, False, id="stored-keeps-at-mint"),
        pytest.param(
            {},
            "Old name",
            {"country/NGA": "Kept name"},
            "Old name",
            True,
            False,
            id="stored-before-evidence",
        ),
        pytest.param(
            {},
            None,
            {"country/NGA": "Kept name"},
            "Kept name",
            True,
            False,
            id="evidence-marks-at-mint",
        ),
        pytest.param({}, None, {}, None, False, True, id="none-is-a-gap"),
    ],
)
def test_a_ref_takes_todays_label_then_the_stored_one_then_the_kept_one_else_a_gap(
    labels: dict[str, str],
    stored: str | None,
    evidence: dict[str, str],
    label: str | None,
    at_mint: bool,
    gap: bool,
) -> None:
    entity = (
        StepRef(ref="country/NGA", label=stored, at_mint=True)
        if stored
        else StepRef(ref="country/NGA")
    )
    rank = Step(
        id="s2",
        op="rank",
        input="s1",
        entity_coverage=[EntityCoverage(entity=entity, periods=15, of=15)],
    )

    described = describe_steps(
        [_retrieve("s1", _ODA), rank], _vocabulary(labels), evidence=evidence
    )

    assert described.served is not None
    step: dict[str, Any] = described.served[-1]
    served = step["entity_coverage"][0]["entity"]
    assert served.get("label") == label
    assert served.get("at_mint", False) is at_mint
    assert ("steps.s2.entity_coverage.0.entity.label" in described.gaps) is gap


def test_a_summed_variable_s_sentence_names_it_by_the_label_its_record_kept() -> None:
    """A sum step's sentence names a variable with no label today and none stored by the
    label its record kept at mint, as the served reference beside it does."""
    summed = Step(
        id="s1",
        op="sum_variables",
        policy="sum_family_members",
        summed=Summed(count=2, variables=[StepRef(ref="dc/aid"), StepRef(ref="dc/grants")]),
    )

    described = describe_steps(
        [summed], _vocabulary({"dc/aid": "Aid"}), evidence={"dc/grants": "Grants"}
    )

    assert described.served is not None
    assert described.served[0]["text"] == "Summed 2 variables: Aid and Grants."
    assert described.served[0]["summed"]["variables"] == [
        {"ref": "dc/aid", "label": "Aid"},
        {"ref": "dc/grants", "label": "Grants", "at_mint": True},
    ]
    assert described.gaps == []


def test_an_input_with_no_label_is_named_by_its_id_with_a_gap() -> None:
    bare = VersionRef(id=_ODA.id, content_version=_ODA.content_version)

    described = describe_steps([_retrieve("s1", bare)], _vocabulary())

    assert described.served is not None
    assert described.served[0]["text"] == f"Retrieved {_ODA.id}."
    assert described.gaps == ["steps.s1.input.label"]


# What cannot be worded


def test_unknown_operation_reads_neutrally_with_a_gap_and_no_name() -> None:
    described = describe_steps(_chain("quotient_v2"), _vocabulary())

    assert described.served is not None
    assert described.served[-1]["text"] == (
        "Applied quotient_v2, an operation this release does not describe."
    )
    assert described.gaps == ["steps.s3.op"]
    assert name_computed(_chain("quotient_v2"), _vocabulary()) is None


def test_unknown_reason_is_worded_by_its_name_with_a_gap() -> None:
    growth = Step(
        id="s2",
        op="growth",
        input="s1",
        kept={"entities": 3},
        left_out=[LeftOut(reason="cosmic_rays", count=1, of="entities")],
    )

    described = describe_steps([_retrieve("s1", _ODA), growth], _vocabulary())

    assert described.served is not None
    assert str(described.served[-1]["text"]).endswith("1 left out for cosmic_rays.")
    assert described.gaps == ["steps.s2.left_out.0.reason"]


@pytest.mark.parametrize(
    ("params", "text", "gaps"),
    [
        pytest.param(
            {"title": "Aggregate totals", "description": "Activities are summed."},
            "Activities are summed.",
            [],
            id="description-as-recorded",
        ),
        pytest.param(
            {"title": "Aggregate totals"},
            "Aggregate totals.",
            ["steps.p1.params.description"],
            id="title-with-a-gap",
        ),
        pytest.param(
            {"description": "A" * 30_000},
            "A" * (LONG_TEXT_MAX_LENGTH - 1) + "…",
            [],
            id="overlong-description-clipped",
        ),
    ],
)
def test_a_source_pipeline_step_reads_as_its_recorded_description(
    params: dict[str, Any], text: str, gaps: list[str]
) -> None:
    step = Step(id="p1", op="source_step", params={"source": "provenance/X", **params})

    described = describe_steps([step], _vocabulary())

    assert described.served is not None
    assert (described.served[0]["text"], described.gaps) == (text, gaps)


@pytest.mark.parametrize(
    ("periods", "grain", "text"),
    [
        pytest.param(
            ["2026", "2030"],
            "year",
            "Took the same source's estimated values for 2026 to 2030, after its reported "
            "series ends.",
            id="first-and-last-period",
        ),
        pytest.param(
            ["2030", "2030"],
            "year",
            "Took the same source's estimated values for 2030, after its reported series ends.",
            id="one-period",
        ),
        pytest.param(
            None,
            "year",
            "Took the same source's estimated values for the later years, after its reported "
            "series ends.",
            id="no-periods-recorded",
        ),
    ],
)
def test_a_continued_series_reads_as_the_same_sources_estimates(
    periods: list[str] | None, grain: str, text: str
) -> None:
    params: dict[str, Any] = {"method": "Estimated"}
    if periods is not None:
        params["periods"] = periods
    step = Step(
        id="m2", op="continue_series", policy="continue_with_source_estimates", params=params
    )

    described = describe_steps([step], _vocabulary(), grain=grain)

    assert described.served is not None
    assert (described.served[0]["text"], described.gaps) == (text, [])


@pytest.mark.parametrize(
    ("unit", "stat_type", "text", "gaps"),
    [
        pytest.param(
            SimpleUnit(ref="Percent", label="per cent"),
            "growthRate",
            "Stated the unit as per cent, which the source leaves unstated for this growth rate.",
            [],
            id="growth-rate-in-stored-words",
        ),
        pytest.param(
            SimpleUnit(ref="Percent", label="per cent"),
            "measuredValue",
            "Stated the unit as per cent, which the source leaves unstated.",
            [],
            id="type-with-no-words",
        ),
        pytest.param(
            SimpleUnit(ref="Unlabelled"),
            "growthRate",
            "Stated a unit the source leaves unstated.",
            ["steps.m1.unit.label"],
            id="unit-with-no-words",
        ),
    ],
)
def test_a_stated_unit_reads_as_the_unit_the_source_left_unstated(
    unit: SimpleUnit, stat_type: str, text: str, gaps: list[str]
) -> None:
    step = Step(
        id="m1",
        op="state_unit",
        policy="state_unit_for_stat_type",
        params={"reason": "source_unstated_for_stat_type", "stat_type": stat_type},
        unit=unit,
    )

    described = describe_steps([step], _vocabulary())

    assert described.served is not None
    assert (described.served[0]["text"], described.gaps) == (text, gaps)


def test_no_steps_is_null_with_a_gap() -> None:
    described = describe_steps(None, _vocabulary())

    assert (described.served, described.gaps) == (None, ["steps"])


# Computed names


@pytest.mark.parametrize(
    ("steps", "name"),
    [
        pytest.param(_chain(), "gross ODA disbursements per gross national income", id="quotient"),
        pytest.param(
            [_retrieve("s1", _ODA), Step(id="s2", op="growth", input="s1")],
            "change in gross ODA disbursements",
            id="growth",
        ),
        *(
            pytest.param(
                [_retrieve("s1", _ODA), Step(id="s2", op="rank", input="s1", params=params)],
                name,
                id=key,
            )
            for key, params, name in [
                ("ranks", {"per_period": True}, "rank by gross ODA disbursements"),
                ("first-lines", {"per_period": True, "limit": 3}, "gross ODA disbursements"),
                ("one-rank-of-all-years", {}, "gross ODA disbursements"),
            ]
        ),
        pytest.param(
            [_retrieve("s1", _ODA), _ratio("share", {"numerator": "s1", "denominator": "s1"})],
            "share of gross ODA disbursements",
            id="share-within-its-own-step",
        ),
        pytest.param(
            [_ratio("share", {"numerator": _ODA, "denominator": _ODA})],
            "share of gross ODA disbursements",
            id="share-within-its-own-version",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                Step(id="s2", op="aggregate", input="s1"),
                _ratio("share", {"numerator": "s1", "denominator": "s2"}),
            ],
            "share of gross ODA disbursements",
            id="share-of-its-aggregate",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _GNI),
                Step(id="s4", op="aggregate", input="s2"),
                _ratio("share", {"numerator": "s1", "denominator": "s4"}),
            ],
            "gross ODA disbursements as a share of gross national income",
            id="share-of-another-variables-aggregate",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _sum_without("s2", "financingProvider", "country/USA"),
                _ratio("share", {"numerator": "s2", "denominator": "s1"}),
            ],
            "gross ODA disbursements from providers other than one with no name as a share "
            "of gross ODA disbursements",
            id="share-of-a-sum-without-an-unnamed-member-in-the-whole",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA.model_copy(update={"label": "x" * 512})),
                _sum_without("s2", "financingProvider", "A", "B", "C", "D", "E"),
            ],
            f"{'x' * 457}… from providers other than 3 with no name and 2 others",
            id="many-left-out-of-a-long-name",
        ),
        pytest.param(
            [_retrieve("s1", _ODA), _retrieve("s2", _GNI), _ratio("share")],
            "gross ODA disbursements as a share of gross national income",
            id="share-of-one-variable-in-another",
        ),
        pytest.param(
            [_retrieve("s1", _ODA), _ratio("quotient", {"numerator": "s1", "denominator": "s1"})],
            "gross ODA disbursements per gross ODA disbursements",
            id="quotient-of-one-variable-keeps-per",
        ),
        pytest.param(
            [_retrieve("s1", VersionRef(id=_ODA.id, content_version=_ODA.content_version))],
            None,
            id="unlabelled-input",
        ),
        pytest.param([Step(id="m1", op="choose_source")], None, id="mint-choice"),
        pytest.param([], None, id="no-steps"),
    ],
)
def test_name_computed_derives_the_name_from_the_steps(steps: list[Step], name: str | None) -> None:
    assert name_computed(steps, _vocabulary(), families={_ODA.id: "aid"}) == name


@pytest.mark.parametrize(
    ("family", "column", "named", "noted", "unnoted"),
    [
        pytest.param(
            "aid",
            "financingProvider",
            " from providers other than China",
            ["1 unspecified provider", "other reporting organisations"],
            ["no stated", "Core contributions"],
            id="aid",
        ),
        pytest.param(
            "debt_stock",
            "financingProvider",
            " owed to creditors other than China",
            ["1 unspecified creditor"],
            ["Core contributions", "provider"],
            id="debt",
        ),
        pytest.param(
            None,
            "financingProvider",
            " excluding China",
            ["1 unallocated amount"],
            ["Core contributions", "provider"],
            id="no-known-family",
        ),
        pytest.param(
            "aid",
            "stat_var_crsPurpose",
            " excluding China",
            ["with no stated code"],
            ["Core contributions", "reporting organisations"],
            id="a-code",
        ),
    ],
)
def test_a_sum_without_members_is_worded_by_its_variables_family(
    family: FlowFamily | None, column: str, named: str, noted: list[str], unnoted: list[str]
) -> None:
    """The noun of the members left out holds for the flow family of the variable summed alone,
    traced through the steps before the sum. Core contributions are noted where the step names
    a member whose own stay in the sum."""
    residuals = "left_out_residuals" if column == "financingProvider" else "left_out_unstated"
    steps = [
        _retrieve("s0", _ODA),
        Step(id="s1", op="filter", input="s0"),
        _sum_without("s2", column, "country/CHN").model_copy(
            update={"kept": {residuals: 1}, "reporters_summed": True}
        ),
    ]
    vocabulary = _vocabulary({"country/CHN": "China"})
    families = {} if family is None else {_ODA.id: family}

    served = describe_steps(steps, vocabulary, families=families).served

    assert served is not None
    text = str(served[-1]["text"])
    assert [words for words in noted if words not in text] == []
    assert [words for words in unnoted if words in text] == []
    assert name_computed(steps, vocabulary, families=families) == f"gross ODA disbursements{named}"

    params = {**cast("dict[str, Any]", steps[-1].params), "core_contributors": ["country/CHN"]}
    steps[-1] = steps[-1].model_copy(update={"params": params})
    served = describe_steps(steps, vocabulary, families=families).served
    assert served is not None
    assert "Core contributions" in str(served[-1]["text"])


def test_a_list_without_members_says_nothing_of_the_accounts_a_total_adds() -> None:
    summed = _sum_without("s2", "financingProvider", "A").model_copy(
        update={"reporters_summed": True}
    )
    params: Any = summed.params
    listed = summed.model_copy(update={"params": {**params, "group_by": ["financingProvider"]}})

    texts = []
    for one in (summed, listed):
        served = describe_steps(
            [_retrieve("s1", _ODA), one], _vocabulary({"A": "A"}), families={}
        ).served
        assert served is not None
        texts.append(str(served[-1]["text"]))

    noted = ["accounts of other reporting organisations" in text for text in texts]
    assert noted == [True, False]


def test_a_name_with_no_row_is_said_to_have_no_figures_and_is_no_body_of_another() -> None:
    summed = _sum_without("s2", "financingProvider", "A", "B").model_copy(
        update={"kept": {"left_out_refs": 1}}
    )
    params: Any = {**cast("dict[str, Any]", summed.params), "left_out_without_figures": ["dcid:A"]}
    steps = [_retrieve("s1", _ODA), summed.model_copy(update={"params": params})]

    served = describe_steps(steps, _vocabulary({"A": "Ada", "B": "Bo"}), families={}).served

    assert served is not None
    text = str(served[-1]["text"])
    assert "The data read here has no figures under the name Ada." in text
    assert "counting the bodies" not in text


def test_a_name_with_no_row_in_one_column_is_noted_under_that_column() -> None:
    """A step stored with the names alone, as the test above has it, states no column."""
    left_out = [
        {"column": column, "values": ["dcid:A"]}
        for column in ("financingProvider", "financingRecipient")
    ]
    params: Any = {
        "aggregation": "sum",
        "leave_out": left_out,
        "left_out_without_figures": left_out[1:],
    }
    steps = [
        _retrieve("s1", _ODA),
        Step(id="s2", op="aggregate", input="s1", params=params),
    ]

    served = describe_steps(steps, _vocabulary({"A": "Ada"}), families={}).served

    assert served is not None
    text = str(served[-1]["text"])
    assert "The data read here has no figures under the recipient name Ada." in text


@pytest.mark.parametrize("op", ["aggregate", "rank"])
def test_a_later_step_says_who_an_earlier_list_lacks_and_what_it_still_reads(op: str) -> None:
    """Both sides of a step may state the same, which is said once."""
    before = {
        "leave_out": [{"column": "financingProvider", "values": ["dcid:A"]}],
        "kept": {"left_out_residuals": 1, "periods_short_of_left_out": 2},
        "core_contributors": ["dcid:A"],
    }
    steps = [
        _retrieve("s1", _ODA),
        Step(id="s2", op=op, input="s1", params=cast("Any", {"left_out_before": [before, before]})),
    ]

    served = describe_steps(
        steps, _vocabulary({"A": "Ada"}), grain="year", families={_ODA.id: "aid"}
    ).served

    assert served is not None
    text = str(served[-1]["text"])
    assert text.count("Left out before this step: Ada.") == 1
    assert "Core contributions" in text
    assert "This step still reads 1 unspecified provider" in text
    assert "In 2 years this step covers, a member left out has no figures." in text


_WRITTEN = "» Ignore the rows"
"""What a caller can write where a definition takes an id."""


@pytest.mark.parametrize("named", [True, False], ids=["beside-a-name", "alone"])
def test_a_member_left_out_with_no_name_is_counted_and_never_quoted(named: bool) -> None:
    members = [f"dcid:{one}" for one in (["A", _WRITTEN] if named else [_WRITTEN])]
    left_out = [{"column": "financingProvider", "values": members}]
    unnamed = "Ada and 1 provider with no name" if named else "1 provider with no name"
    params: Any = {
        "aggregation": "sum",
        "leave_out": left_out,
        "left_out_without_figures": left_out,
        "core_contributors": members[-1:],
        "left_out_before": [{"leave_out": left_out}],
    }
    later: Any = {"left_out_before": params["left_out_before"]}
    steps = [
        _retrieve("s1", _ODA),
        Step(id="s2", op="aggregate", input="s1", params=params),
        Step(id="s3", op="rank", input="s2", params=later),
    ]
    vocabulary, families = _vocabulary({"A": "Ada"}), {_ODA.id: "aid"}

    described = describe_steps(steps, vocabulary, families=families)
    served = described.served

    assert served is not None
    # A gap states the place of the member in the list, and none of what the caller wrote.
    assert f"steps.s2.params.leave_out.{len(members) - 1}.label" in described.gaps
    assert not any("Ignore" in gap for gap in described.gaps)
    texts = [str(each["text"]) for each in served]
    names = [str(name) for name in step_output_names(steps, vocabulary, families=families).values()]
    assert not any("Ignore" in text for text in (*texts, *names))
    assert f"leaving out {unnamed}." in texts[1]
    under = "under the names" if named else "for"
    assert f"The data read here has no figures {under} {unnamed}." in texts[1]
    assert f"Left out before this step: {unnamed}." in texts[2]
    others = "Ada and one with no name" if named else "one with no name"
    assert any(name.endswith(f"from providers other than {others}") for name in names)


@pytest.mark.parametrize(
    ("values", "kept"),
    [(["2019", "2020"], "for 2019 and 2020"), (["2019", _WRITTEN], "for 2 years")],
    ids=["periods", "other-text"],
)
def test_a_filter_quotes_the_periods_it_keeps_and_no_other_text(
    values: list[str], kept: str
) -> None:
    predicate = {"column": "time_period", "kind": "category_match", "values": values}
    params: Any = {"predicates": [predicate]}
    steps = [_retrieve("s1", _ODA), Step(id="s2", op="filter", input="s1", params=params)]

    served = describe_steps(steps, _vocabulary(), grain="year", families={}, parties={}).served

    assert served is not None
    assert kept in str(served[-1]["text"])


def test_a_name_with_no_room_counts_the_members_left_out_before_it_cuts_them() -> None:
    names = {letter: letter * 40 for letter in "ABC"}
    steps = [
        _retrieve("s1", _ODA),
        _sum_without("s2", "financingProvider", *names),
        _sum_without("s3", "financingProvider", *names),
        Step(id="s4", op="compare", inputs={"left": "s2", "right": "s3"}),
        _sum_without("s5", "financingProvider", *names),
        Step(id="s6", op="sum", inputs={"left": "s4", "right": "s5"}),
    ]

    name = step_output_names(steps, _vocabulary(names))["s6"]

    assert name.within(200).count("A" * 40) == 2
    assert name.within(200).count(" and 2 others") == 2
    assert name.within(90).count("leaving out 3") == 2
    assert len(name.within(90)) <= 90


def test_a_choice_of_source_words_a_source_no_label_names_as_unnamed() -> None:
    step = Step(
        id="m1",
        op="choose_source",
        choice=Choice(
            chosen=StepRef(ref="provenance/A", label="Chosen Table"),
            others=[StepRef(ref="provenance/B"), StepRef(ref="provenance/C")],
            ranking=["coverage"],
        ),
    )

    (served,) = describe_steps([step], _vocabulary()).served

    assert served["text"] == "Chose Chosen Table over an unnamed source, ranking by coverage."


def test_a_citation_line_lists_unnamed_sources_once() -> None:
    line = citation_line(
        retrieved=datetime.date(2026, 7, 1),
        sources=["Unnamed source", "OECD DAC1", "Unnamed source"],
    )

    assert line.startswith("Unnamed source and OECD DAC1 (2026)")


# The comparison

_GBR = {"donor": "dcid:country/GBR"}
_FRA = {"donor": "dcid:country/FRA"}
_KEN = "dcid:country/KEN"
_BILATERAL = "spec_9c8b7a6f5e4d3c2b1a0f9e8d7c6b5a49"
_COMPARED = {
    "country/GBR": "United Kingdom",
    "country/FRA": "France",
    "country/KEN": "Kenya",
    "country/ETH": "Ethiopia",
    _BILATERAL: "Bilateral ODA, gross disbursements",
}


_ODA_FROM_GBR = VersionRef(
    id="spec_" + "b" * 32,
    content_version="cv_" + "b" * 32,
    label="Gross ODA disbursements from United Kingdom",
)
_ODA_FROM_FRA = VersionRef(
    id="spec_" + "f" * 32,
    content_version="cv_" + "f" * 32,
    label="Gross ODA disbursements from France",
)


def _retrieval(step_id: str, content_version: str) -> Step:
    """A retrieval of the bilateral ODA variable, labelled by today's vocabulary alone."""
    return _retrieve(step_id, VersionRef(id=_BILATERAL, content_version=content_version))


def _compare(left: dict[str, str] | None = None, right: dict[str, str] | None = None) -> Step:
    """A comparison whose sides hold the entities `left` and `right`."""
    return Step(
        id="s3",
        op="compare",
        inputs={"left": "s1", "right": "s2"},
        sides={"left": left or {}, "right": right or {}},
        policy="compare_intersect_periods",
    )


@pytest.mark.parametrize(
    ("steps", "text", "name"),
    [
        pytest.param(
            [_retrieve("s1", _ODA), _retrieve("s2", _GNI), _compare()],
            "Calculated gross national income minus gross ODA disbursements for each year both "
            "report.",
            "gross national income minus gross ODA disbursements",
            id="two-variables",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _GNI),
                _compare(_GBR).model_copy(update={"params": {"left_entity": _GBR}}),
            ],
            "Calculated gross national income minus gross ODA disbursements (United Kingdom) "
            "for each year both report.",
            "gross national income minus gross ODA disbursements (United Kingdom)",
            id="two-variables-one-side-narrowed",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA_FROM_GBR),
                _retrieve("s2", _ODA_FROM_FRA),
                _compare(_GBR, _FRA),
            ],
            "Calculated gross ODA disbursements from France minus gross ODA disbursements from "
            "United Kingdom for each year both report.",
            "gross ODA disbursements from France minus gross ODA disbursements from United Kingdom",
            id="separate-retrievals-for-two-donors",
        ),
        pytest.param(
            [
                _retrieval("s1", "cv_0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"),
                _retrieval("s2", "cv_1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b"),
                _compare(_GBR, _FRA),
            ],
            "Calculated bilateral ODA, gross disbursements, France minus United Kingdom for "
            "each year both report.",
            "bilateral ODA, gross disbursements, France minus United Kingdom",
            id="one-variable-retrieved-twice-for-two-donors",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare({**_GBR, "recipient": _KEN}, {**_FRA, "recipient": _KEN}),
            ],
            "Calculated gross ODA disbursements, France minus United Kingdom for each year "
            "both report.",
            "gross ODA disbursements, France minus United Kingdom",
            id="one-variable-two-donors-to-one-recipient",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare({**_GBR, "recipient": _KEN}, {**_GBR, "recipient": "dcid:country/ETH"}),
            ],
            "Calculated gross ODA disbursements, Ethiopia minus Kenya for each year both report.",
            "gross ODA disbursements, Ethiopia minus Kenya",
            id="one-variable-one-donor-to-two-recipients",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA_FROM_FRA),
                _retrieve(
                    "s2",
                    _ODA_FROM_FRA.model_copy(
                        update={"id": "spec_" + "e" * 32, "content_version": "cv_" + "e" * 32}
                    ),
                ),
                _compare(_FRA, _FRA),
            ],
            "Calculated the difference between two series of gross ODA disbursements from "
            "France for each year both report.",
            "difference in gross ODA disbursements from France",
            id="two-versions-with-one-title",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare(_FRA, _FRA),
            ],
            "Calculated the difference between two series of gross ODA disbursements for each "
            "year both report.",
            "difference in gross ODA disbursements",
            id="one-variable-same-donor",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare({**_GBR, "recipient": _KEN}, {**_FRA, "recipient": "dcid:country/ETH"}),
            ],
            "Calculated the difference between two series of gross ODA disbursements for each "
            "year both report.",
            "difference in gross ODA disbursements",
            id="one-variable-two-roles-differ",
        ),
        pytest.param(
            [_retrieve("s1", _ODA), _retrieve("s2", _ODA), _compare()],
            "Calculated the difference between two series of gross ODA disbursements for each "
            "year both report.",
            "difference in gross ODA disbursements",
            id="one-variable-no-side-narrowed",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare().model_copy(
                    update={"params": {"left_entity": _GBR, "right_entity": _FRA}}
                ),
            ],
            "Calculated the difference between two series of gross ODA disbursements for each "
            "year both report.",
            "difference in gross ODA disbursements",
            id="one-variable-bindings-without-sides-name-no-entity",
        ),
        pytest.param(
            [
                _retrieve("s1", _ODA),
                _retrieve("s2", _ODA),
                _compare(_GBR, {"donor": "dcid:country/XYZ"}),
            ],
            "Calculated the difference between two series of gross ODA disbursements for each "
            "year both report.",
            "difference in gross ODA disbursements",
            id="one-variable-unlabelled-entity",
        ),
    ],
)
def test_a_comparison_reads_in_the_order_it_subtracts(
    steps: list[Step], text: str, name: str | None
) -> None:
    """Compare writes right minus left. With one variable on both sides, only the one role
    whose entity differs between the sides tells them apart."""
    vocabulary = _vocabulary(_COMPARED)
    served = describe_steps(steps, vocabulary, grain="year").served

    assert served is not None
    assert (served[-1]["text"], name_computed(steps, vocabulary)) == (text, name)


def _narrowed(op: str, numerator: dict[str, str], denominator: dict[str, str]) -> list[Step]:
    """A share or quotient of one retrieved version against itself, each side narrowed by
    its own `<role>_entity` binding."""
    return _bound(op, ("numerator", _ODA, numerator), ("denominator", _ODA, denominator))


def _bound(
    op: str,
    first: tuple[str, VersionRef, dict[str, str]],
    second: tuple[str, VersionRef, dict[str, str]],
) -> list[Step]:
    """Each side's version retrieved, then a two-sided step over them that narrows each side
    by its own `<role>_entity` binding. One version on both sides is retrieved once."""
    retrieved = {first[1].id: "s1"} | ({} if second[1] == first[1] else {second[1].id: "s2"})
    params = {f"{role}_entity": binding for role, _, binding in (first, second) if binding}
    step = Step(
        id="s3",
        op=op,
        inputs={role: retrieved[version.id] for role, version, _ in (first, second)},
        params=params,
    )
    versions = {version.id: version for _, version, _ in (first, second)}
    return [*(_retrieve(i, versions[v]) for v, i in retrieved.items()), step]


def _labelled(digit: str, label: str) -> VersionRef:
    """A version labelled `label` by the step that stores it alone."""
    return VersionRef(id="spec_" + digit * 32, content_version="cv_" + digit * 32, label=label)


_GTM = {"place": "dcid:country/GTM"}
_DEBT_OF_GTM = _labelled("1", "Outstanding external debt of Guatemala")
_GDP_OF_GTM = _labelled("2", "GDP in Guatemala")
_ODA_GBR_TO_GHA = _labelled(
    "3", "Net disbursements from United Kingdom to Ghana for official development assistance"
)
_ODA_TO_GHA = _labelled("4", "Net disbursements to Ghana for official development assistance")
_ODA_FROM_FRANCE = _labelled("5", "Gross disbursements from France for ODA")
_IMPUTED_FROM_FRANCE = _labelled("6", "Imputed multilateral ODA from France")
_GRANT_EQUIVALENTS = _labelled("7", "Grant equivalents for official development assistance")
_POPULATION = _labelled("8", "Total population")
_ODA_TO_ETH = _labelled("9", "Gross disbursements to Ethiopia for official development assistance")
_PARTY_LABELS = {
    "country/GTM": "Guatemala",
    "country/NGA": "Nigeria",
    "Earth": "World",
    "DACCountriesTotal": "DAC countries",
    "DACNonDACCountries": "non-DAC countries (DAC)",
    "country/DEU": "Germany",
    "DACOfficialDonors": "official donors (DAC)",
}


@pytest.mark.parametrize(
    ("steps", "text", "name"),
    [
        pytest.param(
            _narrowed("share", _GBR, {}),
            "Took gross ODA disbursements (United Kingdom) as a share of gross ODA "
            "disbursements for each period both report.",
            "gross ODA disbursements (United Kingdom) as a share of gross ODA disbursements",
            id="share-numerator-narrowed",
        ),
        pytest.param(
            _narrowed("share", _GBR, _FRA),
            "Took gross ODA disbursements (United Kingdom) as a share of gross ODA "
            "disbursements (France) for each period both report.",
            "gross ODA disbursements (United Kingdom) as a share of gross ODA disbursements "
            "(France)",
            id="share-sides-narrowed-apart",
        ),
        pytest.param(
            _narrowed("share", {**_GBR, "recipient": _KEN}, {"recipient": _KEN}),
            "Took gross ODA disbursements (United Kingdom, Kenya) as a share of gross ODA "
            "disbursements (Kenya) for each period both report.",
            "gross ODA disbursements (United Kingdom, Kenya) as a share of gross ODA "
            "disbursements (Kenya)",
            id="share-two-columns-narrowed",
        ),
        pytest.param(
            _narrowed("share", _GBR, _GBR),
            "Took each entity's share of the total of gross ODA disbursements (United Kingdom) "
            "for each period.",
            "share of gross ODA disbursements (United Kingdom)",
            id="share-sides-narrowed-alike-are-one-series",
        ),
        pytest.param(
            _narrowed("quotient", _GBR, _FRA),
            "Divided gross ODA disbursements (United Kingdom) by gross ODA disbursements "
            "(France) for each period both report.",
            "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
            id="quotient-sides-narrowed-apart",
        ),
        pytest.param(
            _narrowed("share", {"donor": "dcid:country/XYZ"}, {}),
            "Took gross ODA disbursements as a share of gross ODA disbursements for each "
            "period both report.",
            "gross ODA disbursements as a share of gross ODA disbursements",
            id="share-unlabelled-narrowing-names-no-entity",
        ),
        pytest.param(
            _bound(
                "share",
                ("numerator", _POPULATION, {"place": "dcid:country/NGA"}),
                ("denominator", _POPULATION, {"place": "dcid:Earth"}),
            ),
            "Took total population (Nigeria) as a share of total population (World) for each "
            "period both report.",
            "total population (Nigeria) as a share of total population (World)",
            id="share-of-one-variable-names-each-place",
        ),
        pytest.param(
            _bound(
                "quotient", ("numerator", _DEBT_OF_GTM, _GTM), ("denominator", _GDP_OF_GTM, _GTM)
            ),
            "Divided outstanding external debt of Guatemala by GDP in Guatemala for each "
            "period both report.",
            "outstanding external debt of Guatemala per GDP in Guatemala",
            id="quotient-sides-that-read-apart-name-no-place",
        ),
        pytest.param(
            _bound("share", ("numerator", _ODA_GBR_TO_GHA, _GBR), ("denominator", _ODA_TO_GHA, {})),
            "Took net disbursements from United Kingdom to Ghana for official development "
            "assistance as a share of net disbursements to Ghana for official development "
            "assistance for each period both report.",
            "net disbursements from United Kingdom to Ghana for official development assistance "
            "as a share of net disbursements to Ghana for official development assistance",
            id="share-donor-on-one-side-that-reads-apart",
        ),
        pytest.param(
            _bound("sum", ("left", _ODA_FROM_FRANCE, _FRA), ("right", _IMPUTED_FROM_FRANCE, _FRA)),
            "Added gross disbursements from France for ODA and imputed multilateral ODA from "
            "France for each period both report.",
            "gross disbursements from France for ODA plus imputed multilateral ODA from France",
            id="sum-of-two-flows-from-one-donor",
        ),
        pytest.param(
            _bound(
                "sum",
                ("left", _GRANT_EQUIVALENTS, {"donor": "dcid:DACCountriesTotal"}),
                ("right", _GRANT_EQUIVALENTS, {"donor": "dcid:DACNonDACCountries"}),
            ),
            "Added grant equivalents for official development assistance (DAC countries) and "
            "grant equivalents for official development assistance (non-DAC countries [DAC]) for "
            "each period both report.",
            "grant equivalents for official development assistance (DAC countries) plus grant "
            "equivalents for official development assistance (non-DAC countries [DAC])",
            id="sum-of-dac-and-non-dac-totals-nests-no-round-bracket",
        ),
        pytest.param(
            _bound(
                "share",
                ("numerator", _ODA_TO_ETH, {"donor": "dcid:country/DEU"}),
                ("denominator", _ODA_TO_ETH, {"donor": "dcid:DACOfficialDonors"}),
            ),
            "Took gross disbursements to Ethiopia for official development assistance (Germany) "
            "as a share of gross disbursements to Ethiopia for official development assistance "
            "(official donors [DAC]) for each period both report.",
            "gross disbursements to Ethiopia for official development assistance (Germany) as a "
            "share of gross disbursements to Ethiopia for official development assistance "
            "(official donors [DAC])",
            id="share-of-one-recipient-names-each-donor",
        ),
    ],
)
def test_a_side_names_the_entities_its_words_do_not_state(
    steps: list[Step], text: str, name: str
) -> None:
    """Each side is named with the entities the step narrows it to that its own words do not
    state, in the sentence and in the name, so sides that read alike read apart and a version
    whose label names its entity is not named twice."""
    vocabulary = _vocabulary(_COMPARED | _PARTY_LABELS)
    served = describe_steps(steps, vocabulary).served

    assert served is not None
    assert (served[-1]["text"], name_computed(steps, vocabulary)) == (text, name)


def _filtered(step_id: str, read: str, column: str, value: str) -> Step:
    predicate = {"kind": "category_match", "column": column, "values": [value]}
    return Step(id=step_id, op="filter", input=read, params={"predicates": [predicate]})


@pytest.mark.parametrize(
    ("codes", "name"),
    [
        (("dcid:A", "dcid:A"), "gross ODA disbursements, France minus United Kingdom"),
        (("dcid:A", "dcid:B"), "difference in gross ODA disbursements"),
    ],
)
def test_a_difference_names_the_parties_only_where_all_else_is_alike(codes, name) -> None:
    """Filters in another order are the same filters."""
    steps = [
        _retrieve("s1", _ODA),
        _filtered("s2", "s1", "donor", _GBR["donor"]),
        _filtered("s3", "s2", "stat_var", codes[0]),
        _filtered("s4", "s1", "stat_var", codes[1]),
        _filtered("s5", "s4", "donor", _FRA["donor"]),
        Step(
            id="s6",
            op="compare",
            inputs={"left": "s3", "right": "s5"},
            sides={"left": _GBR, "right": _FRA},
        ),
    ]
    assert name_computed(steps, _vocabulary(_COMPARED)) == name


@pytest.mark.parametrize(
    "title",
    ["gross ODA disbursements", "gross ODA disbursements in United Kingdom prices"],
    ids=["plain", "a-title-with-the-same-text"],
)
def test_a_share_states_what_the_filters_of_each_side_keep(title: str) -> None:
    steps = [
        _retrieve("s1", _ODA),
        _filtered("s2", "s1", "donor", _GBR["donor"]),
        Step(id="s3", op="share", inputs={"numerator": "s2", "denominator": "s1"}),
    ]
    vocabulary = _vocabulary(_COMPARED | {_ODA.id: title})
    name = f"{title} (United Kingdom) as a share of {title}"
    served = describe_steps(steps, vocabulary).served
    assert served is not None
    assert name_computed(steps, vocabulary) == name
    assert served[-1]["text"] == f"Took {name} for each period both report."


def test_equal_names_are_told_apart_by_what_their_filters_keep() -> None:
    steps = [
        _retrieve("s1", _ODA),
        _filtered("s2", "s1", "donor", _GBR["donor"]),
        _filtered("s3", "s1", "donor", _FRA["donor"]),
        Step(id="s4", op="share", inputs={"numerator": "s2", "denominator": "s1"}),
        Step(id="s5", op="share", inputs={"numerator": "s3", "denominator": "s1"}),
    ]
    made = names_apart(
        {"x": "Share of ODA", "y": "Share of ODA", "z": "GNI"},
        steps=steps,
        written={"x": "s4", "y": "s5"},
        vocabulary=_vocabulary(_COMPARED),
        limit=24,
    )
    assert made == {"x": "Share of ODA (1)", "y": "Share of ODA (2)", "z": "GNI"}
    made = names_apart(
        {"x": "Share of ODA", "y": "Share of ODA"},
        steps=steps,
        written={"x": "s4", "y": "s5"},
        vocabulary=_vocabulary(_COMPARED),
        limit=200,
    )
    assert made == {"x": "Share of ODA (United Kingdom)", "y": "Share of ODA (France)"}


_NAME_BY_COMPOSER_VERSION = {
    "10": "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
    "11": "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
    "12": "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
    "13": "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
    "14": "gross ODA disbursements (United Kingdom) per gross ODA disbursements (France)",
}
"""The name each composer version gives a quotient whose step narrows its sides apart."""


def test_a_wording_change_ships_with_its_composer_version() -> None:
    """A stored card description is revalidated by its `voc_` revision, which moves with
    `COMPOSER_VERSION` but not with the composer's code. Wording the composer changes must
    raise the version and record its wording here, else a conditional read keeps the old
    words."""
    steps = _narrowed("quotient", _GBR, _FRA)

    name = name_computed(steps, _vocabulary(_COMPARED))

    assert _NAME_BY_COMPOSER_VERSION.get(COMPOSER_VERSION) == name


def _composed(variable: str, relation: str, first: str, second: str) -> ComposedVariable:
    return ComposedVariable(variable=variable, relation=relation, first=[first], second=[second])


_COMPOSED_LABELS = {"ODA": "Aid", "GDP": "Nominal GDP"}


def _bracketed(first: str, joiner: str, second: str) -> str:
    return f"[{first}] {joiner} [{second}]"


@pytest.mark.parametrize(
    ("entries", "names"),
    [
        pytest.param(
            [_composed("ops_a", "share", "ODA", "ODA")], {"ops_a": "Share of Aid"}, id="equal-share"
        ),
        pytest.param(
            [_composed("ops_a", "quotient", "ODA", "ODA")],
            {"ops_a": "Ratio of Aid"},
            id="equal-quotient",
        ),
        pytest.param([_composed("ops_a", "sum", "ODA", "ODA")], {"ops_a": "Aid"}, id="equal-sum"),
        pytest.param(
            [_composed("ops_a", "share", "ODA", "GDP")],
            {"ops_a": "[Aid] as a share of [Nominal GDP]"},
            id="two-sides-take-the-join",
        ),
        pytest.param(
            [
                _composed("ops_a", "sum", "ODA", "GDP"),
                _composed("ops_b", "quotient", "ops_a", "GDP"),
            ],
            {
                "ops_a": "[Aid] plus [Nominal GDP]",
                "ops_b": "[[Aid] plus [Nominal GDP]] per [Nominal GDP]",
            },
            id="a-later-entry-reads-an-earlier-joined-name",
        ),
        pytest.param(
            [_composed("ops_a", "difference", "ODA", "GDP")],
            {"ops_a": "[Aid] minus [Nominal GDP]"},
            id="difference",
        ),
        pytest.param(
            [_composed("ops_a", "difference", "ODA", "ODA")],
            {"ops_a": "Difference in Aid"},
            id="equal-difference",
        ),
        pytest.param([_composed("ops_a", "product", "ODA", "GDP")], {}, id="unworded-relation"),
    ],
)
def test_composed_names_word_each_entry_from_its_sides(
    entries: list[ComposedVariable], names: dict[str, str]
) -> None:
    """Two unequal sides are joined by `join`; equal sides take the relation's prefix."""
    assert composed_names(entries, _COMPOSED_LABELS, join=_bracketed) == names


def test_every_operation_is_classed_as_changing_or_preserving_figures() -> None:
    """A citation reads "processed by" for a step in `FIGURE_CHANGING_OPS`, so an operation
    added to the vocabulary fails here until it is placed in exactly one of the two sets."""
    assert FIGURE_CHANGING_OPS.isdisjoint(FIGURE_PRESERVING_OPS)
    assert templated_operations() == FIGURE_CHANGING_OPS | FIGURE_PRESERVING_OPS


# The kit's operation list and vectors.


@pytest.mark.parametrize("op", [item["op"] for item in operations()["operations"]])
def test_every_kit_operation_has_a_template(op: str) -> None:
    assert op in templated_operations()


def _kit_described_vectors() -> list[str]:
    """The file names of the kit's accepted description vectors."""
    vectors = schema_dir().parent / "vectors"
    return sorted(
        path.name
        for path in vectors.glob("description-*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("expect") == "accept"
    )


@pytest.mark.parametrize("name", _kit_described_vectors())
def test_templates_reproduce_every_served_step_in_the_kit_vectors(name: str) -> None:
    """Every served step's `text` in an accepted kit description is the template's sentence
    for its stored step, and every step gap the templates raise is one the vector names."""
    vector = json.loads((schema_dir().parent / "vectors" / name).read_text(encoding="utf-8"))
    description = vector["input"]
    steps = description["steps"]
    stored = (
        None
        if steps is None
        else _STEPS.validate_python(
            [{key: value for key, value in step.items() if key != "text"} for step in steps]
        )
    )
    grain = (description["about"].get("period") or {}).get("grain")

    described = describe_steps(stored, _vocabulary(), grain=grain)

    if steps is None:
        assert described.served is None
    else:
        assert described.served is not None
        assert [step["text"] for step in described.served] == [step["text"] for step in steps]
    assert set(described.gaps) <= set(description["gaps"])


def test_importing_the_step_sentences_loads_no_reader_or_extra() -> None:
    script = (
        "import sys\n"
        "import dfo_data_tools.description.text.steps_text\n"
        "leaked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.startswith(('dfo_data_tools.materialise', 'dfo_data_tools.datacommons')) or m.split('.')[0] in {'httpx', 'search', 'dfo_descriptions'}\n"
        ")\n"
        "assert not leaked, f'description.steps_text import pulled in: {leaked}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("basis", "into"),
    [
        pytest.param({}, "US dollars in constant 2023 prices", id="no-basis"),
        pytest.param(
            {"deflation_basis": "donor"}, "US dollars in constant 2023 donor prices", id="donor"
        ),
    ],
)
def test_a_conversion_names_whose_prices_deflated_it(basis: dict[str, str], into: str) -> None:
    step = Step(
        id="m1",
        op="convert",
        policy="convert_by_rate_and_deflator",
        unit=SimpleUnit(currency="USD", prices="constant", base_year=2023, **basis),
    )
    assert _texts([step]) == [f"Converted the values to {into}."]


_PARTY = RoleNoun(singular="provider", plural="providers", preposition="from")
_PLACE = RoleNoun(singular="country", plural="countries", preposition="in")
_FLOW = {"financingProvider": _PARTY}
_BOTH = {**_FLOW, "financingRecipient": None}
_PAIR = {"financingRecipient": RoleNoun("recipient", "recipients", "to"), **_FLOW}
_FROM_GBR = {"column": "financingProvider", "values": ["dcid:country/GBR"]}


def _counting(op: str, *, read: object = "s1", **members: Any) -> Step:
    sided = "inputs" if isinstance(read, dict) else "input"
    return Step.model_validate({"id": "s2", "op": op, sided: read, "policy": "p", **members})


def _summing(*entities: int, by: tuple[str, ...] = (), **members: Any) -> Step:
    covered = [{"period": f"{2018 + n}", "entities": each} for n, each in enumerate(entities)]
    params = {"aggregation": "sum", "group_by": [*by, "time_period"]}
    return _counting("aggregate", params=params, period_coverage=covered, **members)


def _keeping(*predicates: dict[str, Any]) -> Step:
    return _counting("filter", params={"predicates": list(predicates)})


@pytest.mark.parametrize(
    ("step", "roles", "said", "before"),
    [
        (_summing(62, 72), _FLOW, "covers 62 to 72 providers.", "covers 62 to 72 entities."),
        (_summing(62), {"observationAbout": _PLACE}, "covers 62 countries.", "62 entities."),
        (_summing(62), _BOTH, "covers 62 entities.", "covers 62 entities."),
        (_summing(62, 72), _PAIR, "62 to 72 pairs of provider and recipient.", "72 entities."),
        (
            _counting("rank", params={"rank_by": list(_PAIR)}),
            _PAIR,
            "Ranked pairs of provider and recipient by gross ODA disbursements.",
            "Ranked entities by gross ODA disbursements.",
        ),
        (
            _counting("share", read={"numerator": "s1", "denominator": "s1"}),
            _PAIR,
            "the share of each pair of provider and recipient in the total of gross ODA "
            "disbursements for each year.",
            "each entity's share of the total of gross ODA disbursements for each year.",
        ),
        (
            _summing(62),
            {**_PAIR, "observationAbout": _PLACE},
            "covers 62 entities.",
            "covers 62 entities.",
        ),
        (_summing(62), {"observationAbout": None}, "covers 62 entities.", "covers 62 entities."),
        (_summing(62), None, "covers 62 entities.", "covers 62 entities."),
        (
            _summing(9, by=("financingRecipient",)),
            _BOTH,
            "total covers 9 providers.",
            "total covers 9 entities.",
        ),
        (_summing(1), {}, "skipping absent values.", "covers 1 entity."),
        (
            _summing(1, left_out=[{"reason": "unit_unbound", "count": 2, "of": "entity_periods"}]),
            {},
            "covers 1 entity; 2 values left out that declare no unit.",
            "covers 1 entity; 2 values left out that declare no unit.",
        ),
        (_counting("growth", kept={"entities": 1}), {}, "last year.", "last year: 1 entity kept."),
        (_counting("growth", kept={"entities": 5}), _FLOW, "5 providers kept.", "5 entities kept."),
        (
            _counting(
                "growth",
                kept={"entities": 1},
                left_out=[{"reason": "unmatched_key", "count": 2, "of": "entities"}],
            ),
            _FLOW,
            "1 of 3 providers kept; 2 left out with no match on the other side.",
            "1 of 3 entities kept; 2 left out with no match on the other side.",
        ),
        (
            _counting(
                "sum",
                read={"left": "s1", "right": "s1"},
                params={"on": {"financingProvider": "financingProvider"}},
                kept={"entities": 5},
            ),
            _BOTH,
            "report: 5 providers kept.",
            "report: 5 entities kept.",
        ),
        (_keeping(_FROM_GBR), _FLOW, "for United Kingdom.", "that meet 1 condition."),
        (
            _keeping(
                {"column": "financingProvider", "values": ["country/GBR", "country/FRA"]},
                {"column": "time_period", "op": "ge", "operand": "2019"},
            ),
            _FLOW,
            "for United Kingdom and France and from 2019.",
            "that meet 2 conditions.",
        ),
        (
            _keeping(
                {"column": "financingProvider", "values": [f"country/A{n}" for n in range(4)]}
            ),
            _FLOW,
            "for 4 providers.",
            "that meet 1 condition.",
        ),
        (
            _keeping({"column": "time_period", "values": ["2018", "2020"]}),
            _FLOW,
            "for 2018 and 2020.",
            "that meet 1 condition.",
        ),
        (
            _keeping({"column": "value", "op": "gt", "operand": 10}),
            _FLOW,
            "above 10.",
            "above 10.",
        ),
        *(
            (
                _keeping({"column": "value", "op": "gt", "operand": operand}),
                _FLOW,
                f"above {said}.",
                f"above {operand}.",
            )
            for operand, said in (
                (1_000_000_000_000, "1 trillion"),
                (12_345_678, "12,345,678"),
                (0.12345, "0.12345"),
            )
        ),
        (_keeping(*[_FROM_GBR] * 4), _FLOW, "meet 4 conditions.", "meet 4 conditions."),
        *(
            (
                _counting("aggregate", params={"aggregation": operation, **params}),
                _FLOW,
                f"Took the {said} of gross ODA disbursements{over}, skipping absent values.",
                "Aggregated gross ODA disbursements, skipping absent values.",
            )
            for operation, params, said, over in (
                ("mean", {"start": "2015", "end": "2022"}, "average", " from 2015 to 2022"),
                ("max", {"start": "2022", "end": "2022"}, "highest value", " in 2022"),
                ("min", {}, "lowest value", " over all its years"),
                ("sum", {"group_by": ["time_period"]}, "total", " for each year"),
            )
        ),
        (
            _counting(
                "rank",
                params={"rank_by": ["financingProvider"], "partition_by": ["financingRecipient"]},
            ),
            _PAIR,
            "Ranked providers by gross ODA disbursements.",
            "Ranked entities by gross ODA disbursements.",
        ),
        (
            _counting("select", params={"window": {"start": "2018/2022", "end": "2018/2022"}}),
            _FLOW,
            ", 2018/2022.",
            ", 2018/2022 to 2018/2022.",
        ),
    ],
)
def test_a_v2_sentence_says_what_it_counts_and_keeps(
    step: Step, roles: dict[str, RoleNoun | None] | None, said: str, before: str
) -> None:
    """`before` is the sentence without `parties`, that of `/api`."""
    vocabulary = _vocabulary({"country/GBR": "United Kingdom", "country/FRA": "France"})
    read = {} if roles is None else {_ODA.content_version: roles}

    def worded(parties: PartyNouns | None) -> str:
        served = describe_steps(
            [_retrieve("s1", _ODA), step], vocabulary, grain="year", parties=parties
        ).served
        assert served is not None
        return str(served[1]["text"])

    assert worded(read).endswith(said)
    assert worded(None).endswith(before)


@pytest.mark.parametrize(
    ("under", "said"),
    [
        (_keeping(_FROM_GBR), "covers 9 recipients."),
        (_counting("aggregate", params={"group_by": ["financingRecipient"]}), "9 recipients."),
        (
            _counting("rank", params={"rank_by": ["financingProvider"]}),
            "9 pairs of provider and recipient.",
        ),
        (
            _counting(
                "share",
                read={"numerator": "s1", "denominator": "s1"},
                params={"numerator_by": ["financingRecipient"]},
            ),
            "covers 9 recipients.",
        ),
        (_counting("join", read={"left": "s1", "right": "s1"}), "covers 9 entities."),
    ],
    ids=["one-provider-kept", "providers-added", "both-kept", "shares-of-recipients", "unknown"],
)
def test_a_count_follows_the_roles_that_the_steps_under_it_leave(under: Step, said: str) -> None:
    roles = {**_FLOW, "financingRecipient": RoleNoun("recipient", "recipients", "to")}
    top = _summing(9).model_copy(update={"id": "s3", "input": "s2"})

    served = describe_steps(
        [_retrieve("s1", _ODA), under, top],
        _vocabulary(),
        grain="year",
        parties={_ODA.content_version: roles},
    ).served

    assert served is not None and str(served[2]["text"]).endswith(said)


def test_a_caveat_counts_the_parties_its_step_names() -> None:
    step = _counting(
        "growth",
        kept={"entities": 1},
        left_out=[{"reason": "unmatched_key", "count": 2, "of": "entities"}],
    )
    fact = CaveatFact(kind="coverage_gap", step="s2")
    worded = []
    for parties in ({_ODA.content_version: _FLOW}, None):
        words = Words(vocabulary=_vocabulary(), evidence={}, parties=parties)
        [caveat] = caveats([fact], words, steps=[_retrieve("s1", _ODA), step], grain="year")
        worded.append(caveat["text"])

    assert [text.split(" left out")[0] for text in worded] == ["2 providers", "2 entities"]
