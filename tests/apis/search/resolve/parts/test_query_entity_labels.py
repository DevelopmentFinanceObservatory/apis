"""Accepted query place text remains the presentation label after grounding."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import ENTITY_LABEL_UNRESOLVED
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.render.heading import heading_from_parts
from dfo_apis.search.render.plan import render_sentence, render_sentence_plan
from dfo_apis.search.render.tokens import plan_tokens, sentence_from_plan
from dfo_apis.search.resolve.grounding.ground import _build_entity, _ground_answer
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.resolve.records.spec.spec_build import build_shape_model
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.read_plan import plan_standard
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_WHERE_SLOT = SlotKeyDraft(axis="where", property_dcid=None, label="place")
_SHAPE = ShapeDraft(
    shape_id="person_count",
    label="Total population",
    pop_type_dcid="",
    meas_prop_dcid="",
    stat_type_dcid="",
    meas_qual_dcid=None,
    meas_denom_dcid=None,
    slot_keys=(_WHERE_SLOT,),
)


def _grounded_place(*, dcid: str, graph_label: str, query_text: str | None):
    graph = FakeGraph(nodes={dcid: {"label": graph_label, "type": "Country"}})
    grounded = _ground_answer(
        _SHAPE,
        [SlotBindingDraft(axis="where", property_dcid=None, kind="value", value_dcids=[dcid])],
        [],
        [(dcid, "observationAbout")],
        graph,
        query_entity_text_by_dcid={dcid: query_text} if query_text else None,
        open_axes=frozenset(),
    )
    entities = [_build_entity(*entity_data, grounded[1]) for entity_data in grounded[5]]
    shape = build_shape_model(_SHAPE, grounded[3], grounded[0], member_count=1, members=None)
    sentence = sentence_from_plan(
        plan_tokens(
            heading_from_parts(grounded[2], entities, shape, None, pinned_properties=frozenset())
        )
    )
    return grounded, sentence


@pytest.mark.parametrize(
    ("dcid", "graph_label", "query_text"),
    [
        ("country/SWZ", "Swaziland", "Eswatini"),
        ("country/TUR", "Turkey", "Turkiye"),
    ],
)
def test_accepted_place_alias_is_used_for_entity_and_sentence(
    dcid: str, graph_label: str, query_text: str
) -> None:
    grounded, sentence = _grounded_place(dcid=dcid, graph_label=graph_label, query_text=query_text)

    assert grounded[5][0][1].ref == dcid
    assert grounded[5][0][1].label == query_text
    assert sentence == f"{query_text}'s total population."


@pytest.mark.parametrize("query_text", [None, "Swaziland"])
def test_omitted_or_stored_place_name_keeps_graph_label(query_text: str | None) -> None:
    grounded, sentence = _grounded_place(
        dcid="country/SWZ", graph_label="Swaziland", query_text=query_text
    )

    assert grounded[5][0][1].label == "Swaziland"
    assert sentence == "Swaziland's total population."


def test_query_place_text_is_used_when_the_graph_label_is_missing() -> None:
    dcid = "country/SWZ"
    graph = FakeGraph(nodes={dcid: {"type": "Country"}})
    grounded = _ground_answer(
        _SHAPE,
        [SlotBindingDraft(axis="where", property_dcid=None, kind="value", value_dcids=[dcid])],
        [],
        [(dcid, "observationAbout")],
        graph,
        query_entity_text_by_dcid={dcid: "Eswatini"},
        open_axes=frozenset(),
    )
    entities = [_build_entity(*entity_data, grounded[1]) for entity_data in grounded[5]]
    shape = build_shape_model(_SHAPE, grounded[3], grounded[0], member_count=1, members=None)
    sentence = sentence_from_plan(
        plan_tokens(
            heading_from_parts(grounded[2], entities, shape, None, pinned_properties=frozenset())
        )
    )

    assert grounded[5][0][1].label == "Eswatini"
    assert sentence == "Eswatini's total population."
    assert [warning.code for warning in grounded[9]] == [ENTITY_LABEL_UNRESOLVED]


def test_query_entity_text_never_relabels_stat_vars_or_sources() -> None:
    graph = FakeGraph(
        nodes={
            "country/SWZ": {"label": "Swaziland", "type": "Country"},
            "Count_Person_Swaziland": {"label": "Swaziland population"},
            "dc/base/SwazilandData": {"label": "Swaziland statistical office"},
        }
    )

    grounded = _ground_answer(
        _SHAPE,
        [
            SlotBindingDraft(
                axis="where", property_dcid=None, kind="value", value_dcids=["country/SWZ"]
            )
        ],
        ["Count_Person_Swaziland"],
        [("country/SWZ", "observationAbout")],
        graph,
        plan=plan_standard(
            {
                ("Count_Person_Swaziland", "country/SWZ"): [
                    Facet(
                        earliest_date="2020",
                        latest_date="2020",
                        obs_count=1,
                        facet_id="f1",
                        provenance_id="dc/base/SwazilandData",
                    )
                ]
            },
            members=["Count_Person_Swaziland"],
            years=None,
            declared=NO_DECLARED_POLICIES,
        ),
        query_entity_text_by_dcid={
            "country/SWZ": "Eswatini",
            "Count_Person_Swaziland": "not an entity label",
            "dc/base/SwazilandData": "not a source label",
        },
        open_axes=frozenset(),
    )

    assert grounded[4][0].label == "Swaziland population"
    assert grounded[6][0].label == "Swaziland statistical office"


class _FixedBindLLM:
    async def generate_structured(self, *, prompt: str, system: str, schema: type):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert issubclass(schema, _UniversalBindOutput)
        return elected_reply(0), None


def test_pipeline_threads_accepted_place_text_to_resolved_entity_and_sentence() -> None:
    stat_var = "TestAliasPopulation"
    graph = FakeGraph(
        nodes={
            "country/SWZ": {"label": "Swaziland", "type": "Country"},
            stat_var: {
                "label": "Total population",
                "type": "StatisticalVariable",
                "arcs": {
                    "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                    "name": {"nodes": [{"value": "Total population"}]},
                    "populationType": {"nodes": [{"dcid": "Person"}]},
                    "measuredProperty": {"nodes": [{"dcid": "count"}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                },
            },
        },
        obs={
            f"{stat_var}|country/SWZ": [
                {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}
            ]
        },
        detect={"population": {"svs": [stat_var], "cosine_scores": [0.9]}},
        resolve={"Eswatini": "country/SWZ"},
    )

    events = []

    async def emit(event) -> None:
        events.append(event)

    result = asyncio.run(
        resolve_variable(
            "population",
            entities=["Eswatini"],
            date_request=None,
            detect_query="population",
            role_query="population in Eswatini",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            base_timing={},
            emit=emit,
            coverage=empty_coverage_snapshot(),
        )
    )

    spec = result.specs[0]
    assert spec.resolved.entities[0].label == "Eswatini"
    assert render_sentence(spec).startswith("Eswatini's ")
    assert sentence_from_plan(render_sentence_plan(spec)).startswith("Eswatini's ")
