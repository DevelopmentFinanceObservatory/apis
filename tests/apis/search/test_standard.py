from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.request import (
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    ResolveResponse,
)
from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.core import resolve_async
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._harness import EMPTY_SDMX, offline_resolve
from tests.apis.search.support._harness import make_request as _req
from tests.apis.search.support._reading import ReadingLLM, entity, target
from tests.fixtures import FakeGraph

_READER = ReadingLLM(
    {
        "total population India": target(measures=["total population"], entities=["India"]),
        "teacher count in Nauru": target(measures=["teacher count"], entities=["Nauru"]),
        "left-handedness rate in France": target(
            measures=["left-handedness rate"], entities=["France"]
        ),
    },
    per_query=True,
)


pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


class TestStd01TotalPopulationIndia:
    def test_status_is_definite(self):
        result = offline_resolve(_req("total population India"), llm=_READER)
        assert result.status == "definite"

    def test_shape_is_person_count(self):
        result = offline_resolve(_req("total population India"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        spec = inner.spec
        shape = spec.resolved.shape
        assert shape.population_type and shape.population_type.ref == "Person"
        assert shape.measured_property and shape.measured_property.ref == "count"
        assert shape.stat_type and shape.stat_type.ref == "measuredValue"

    def test_sv_is_count_person(self):
        result = offline_resolve(_req("total population India"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        sv_dcids = [sv.ref.ref for sv in inner.spec.resolved.members]
        assert "Count_Person" in sv_dcids

    def test_entity_is_india(self):
        result = offline_resolve(_req("total population India"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        entity_dcids = [e.ref for e in inner.spec.resolved.entities]
        assert "country/IND" in entity_dcids

    def test_entity_role_is_subject(self):
        result = offline_resolve(_req("total population India"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        for resolved in inner.spec.resolved.entities:
            if resolved.ref == "country/IND":
                assert resolved.role == "observationAbout"


class TestNd01TeacherCountNauru:
    def test_status_is_no_data(self):
        result = offline_resolve(_req("teacher count in Nauru"), llm=_READER)
        assert result.status == "no_data"

    def test_reason_is_no_observations(self):
        result = offline_resolve(_req("teacher count in Nauru"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, NoDataPart)
        assert inner.no_data.reason == "no_observations"

    def test_flagged_match_is_populated(self):
        result = offline_resolve(_req("teacher count in Nauru"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, NoDataPart)
        flagged = inner.no_data.flagged_match
        assert flagged is not None
        assert flagged.resolved.available_at_place is False
        assert flagged.resolved.confidence == "low"
        assert flagged.resolved.members, "flagged_match must carry the matched-but-unavailable SV"


class TestNd03LeftHandednessFrance:
    """Recall scores near 0.42 fall below the 0.5 threshold."""

    def test_status_is_no_data(self):
        result = offline_resolve(_req("left-handedness rate in France"), llm=_READER)
        assert result.status == "no_data"

    def test_reason_is_variable_not_resolved(self):
        result = offline_resolve(_req("left-handedness rate in France"), llm=_READER)
        inner = result.parts[0]
        assert isinstance(inner, NoDataPart)
        assert inner.no_data.reason == "variable_not_resolved"


class _ExtractOnlyLLM:
    def __init__(self, variable: str, entities: list[str]):
        self._extraction = Target.model_validate(
            target(measures=[variable], entities=[entity(e) for e in entities])
        )

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return self._extraction, None
        if schema.__name__ == "_UniversalBindOutput":
            return elected_reply(0, also_plausible=None), None
        raise AssertionError(f"unexpected schema {schema.__name__!r}")


# Custom DC records can omit `measuredProperty` or another tuple arc, so observations decide
# answerability.

_SPARSE_SV = "Amount_HealthFinancingScheme_Test"
_COMPLETE_SV = "Amount_Econ_Health_Test"
_OOP_QUERY = "out-of-pocket health spending Kenya"
_OOP_VARIABLE = "out-of-pocket health spending"


def _partial_tuple_graph(*, with_obs: bool, with_competitor: bool = False) -> FakeGraph:
    nodes: dict = {
        _SPARSE_SV: {
            "label": "Out-of-pocket health expenditure",
            "type": "StatisticalVariable",
            "arcs": {
                "populationType": {"nodes": [{"dcid": "currentHealthExpenditure"}]},
                "statType": {"nodes": [{"dcid": "measuredValue"}]},
                "constraintProperties": {"nodes": [{"dcid": "healthFinancingScheme"}]},
                "healthFinancingScheme": {"nodes": [{"dcid": "HF_3"}]},
                "name": {"nodes": [{"value": "Out-of-pocket health expenditure"}]},
            },
        },
        "country/KEN": {"label": "Kenya", "type": "Country"},
        "healthFinancingScheme": {"label": "health financing scheme"},
        "HF_3": {"label": "household out-of-pocket payments"},
    }
    svs = [_SPARSE_SV]
    scores = [0.86]
    if with_competitor:
        nodes[_COMPLETE_SV] = {
            "label": "Healthcare expenditure per person",
            "type": "StatisticalVariable",
            "arcs": {
                "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                "measuredProperty": {"nodes": [{"dcid": "amount"}]},
                "statType": {"nodes": [{"dcid": "measuredValue"}]},
                "name": {"nodes": [{"value": "Healthcare expenditure per person"}]},
            },
        }
        svs.append(_COMPLETE_SV)
        scores.append(0.78)
    detect = {
        _OOP_VARIABLE: {
            "svs": svs,
            "cosine_scores": scores,
            "types": dict.fromkeys(svs, "StatisticalVariable"),
            "entities": ["Kenya"],
        }
    }
    obs = {}
    if with_obs:
        obs = {
            f"{sv}|country/KEN": [{"earliestDate": "2000", "latestDate": "2023", "obsCount": 24}]
            for sv in svs
        }
    return FakeGraph(nodes=nodes, obs=obs, detect=detect, resolve={"Kenya": "country/KEN"})


def _resolve_oop(graph: FakeGraph) -> ResolveResponse:
    req = ResolveRequest(input=RawTextInput(query=_OOP_QUERY))
    llm = _ExtractOnlyLLM(variable=_OOP_VARIABLE, entities=["Kenya"])
    return asyncio.run(
        resolve_async(req, identity_version="spec1", graph=graph, llm=llm, sdmx=EMPTY_SDMX)
    )


class TestPartialFiveTupleResolves:
    def _run(self) -> ResolveResponse:
        return _resolve_oop(_partial_tuple_graph(with_obs=True))

    def test_status_is_definite(self):
        assert self._run().status == "definite"

    def test_sparse_sv_is_returned(self):
        inner = self._run().parts[0]
        assert isinstance(inner, DefinitePart)
        assert [sv.ref.ref for sv in inner.spec.resolved.members] == [_SPARSE_SV]

    def test_measured_property_is_none(self):
        inner = self._run().parts[0]
        assert isinstance(inner, DefinitePart)
        shape = inner.spec.resolved.shape
        assert shape.measured_property is None
        assert shape.population_type is not None  # populationType is grounded from its arc.
        assert shape.population_type.ref == "currentHealthExpenditure"


class TestPartialFiveTupleBeatsLowerScoredComplete:
    def _run(self) -> ResolveResponse:
        return _resolve_oop(_partial_tuple_graph(with_obs=True, with_competitor=True))

    def test_status_is_definite(self):
        assert self._run().status == "definite"

    def test_sparse_sv_wins_on_score(self):
        inner = self._run().parts[0]
        assert isinstance(inner, DefinitePart)
        assert [sv.ref.ref for sv in inner.spec.resolved.members] == [_SPARSE_SV]


class TestPartialFiveTupleNoObservations:
    def _run(self) -> ResolveResponse:
        return _resolve_oop(_partial_tuple_graph(with_obs=False))

    def test_status_is_no_data(self):
        assert self._run().status == "no_data"

    def test_reason_is_data_absence_not_resolution_failure(self):
        inner = self._run().parts[0]
        assert isinstance(inner, NoDataPart)
        assert inner.no_data.reason == "no_observations"


class TestStd01SlotValuesArcDerived:
    """`Count_Person` has no constraints, though its shape has observed constraint slots."""

    def _result(self):
        return offline_resolve(_req("total population India"), llm=_READER)

    def test_count_person_slot_values_is_empty(self):
        result = self._result()
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        for sv in inner.spec.resolved.members:
            if sv.ref == "Count_Person":
                assert sv.slot_values == [], (
                    f"Count_Person must carry no slot_values; got {sv.slot_values!r}"
                )

    def test_inapplicable_slots_is_non_empty_for_count_person(self):
        spec = self._result().parts[0].spec
        assert isinstance(spec.resolved.inapplicable_slots, list)
        assert spec.resolved.inapplicable_slots, (
            "expected at least one inapplicable constraint property for Count_Person"
        )

    def test_inapplicable_slots_not_in_stat_var_slot_values(self):
        result = self._result()
        inner = result.parts[0]
        assert isinstance(inner, DefinitePart)
        spec = inner.spec

        inapplicable_props = set(spec.resolved.inapplicable_slots)

        realised_props = {
            sv_val.key.property.ref
            for sv in spec.resolved.members
            for sv_val in sv.slot_values
            if sv_val.key.property is not None
        }

        overlap = inapplicable_props & realised_props
        assert not overlap, (
            f"Properties listed inapplicable on spec also appear in stat_var slot_values: {overlap}"
        )

    def test_inapplicable_slots_still_read_unbound_in_slots(self):
        spec = self._result().parts[0].spec
        inapplicable_props = set(spec.resolved.inapplicable_slots)
        assert inapplicable_props, "expected at least one inapplicable property"

        slot_by_property = {
            slot.key.property.ref: slot
            for slot in spec.resolved.slots
            if slot.key.property is not None
        }
        for prop_dcid in inapplicable_props:
            slot = slot_by_property.get(prop_dcid)
            assert slot is not None, f"expected a slot for inapplicable property {prop_dcid!r}"
            assert slot.binding.kind == "unbound", (
                f"inapplicable property {prop_dcid!r} slot must still read unbound; "
                f"got {slot.binding.kind!r}"
            )
