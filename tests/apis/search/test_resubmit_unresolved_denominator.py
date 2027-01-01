from __future__ import annotations

import pytest

from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from tests.apis.search.support._base_identity import make_identity, subject_entity
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph, _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_UNRESOLVED_SV_DCID = "Amount_EconomicActivity_GrossDomesticProduction_PerUnresolved"
_UNRESOLVED_SHAPE_ID = "economicactivity_amount_measuredvalue_per_unresolved"
# The resubmit requires this shape to match the posted `StatVar` arcs.
_UNRESOLVED_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "EconomicActivity",
    "measured_property": "amount",
    "stat_type": "measuredValue",
    "measurement_denominator": {"unresolved": True},
}
_GDP_ENTITY_DCID = "country/IND"

_UNRESOLVED_DENOM_ARCS = {
    "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
    "measuredProperty": {"nodes": [{"dcid": "amount"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
    "measurementDenominator": {
        "nodes": [{"types": ["ProvisionalNode"], "provenanceId": "dc/base/Schema"}]
    },
}


def _graph_with_unresolved_sv() -> FakeGraph:
    nodes = {
        **_load_json("graph_nodes.json"),
        _UNRESOLVED_SV_DCID: {
            "label": "unresolved-denominator GDP",
            "arcs": _UNRESOLVED_DENOM_ARCS,
        },
    }
    # A real GDP entry's facets give the synthetic `StatVar` coverage, so the promote reaches
    # "definite".
    real_gdp_key = f"Amount_EconomicActivity_GrossDomesticProduction_Nominal|{_GDP_ENTITY_DCID}"
    synthetic_key = f"{_UNRESOLVED_SV_DCID}|{_GDP_ENTITY_DCID}"
    default_obs = _load_json("graph_obs.json")
    obs = {**default_obs, synthetic_key: default_obs[real_gdp_key]}
    return FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})


class TestUnresolvedDenominatorPromote:
    def test_unresolved_denominator_promote_is_accepted(self):
        entities = [subject_entity(_GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=make_identity(_UNRESOLVED_SHAPE, entities=entities),
        )
        region = resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=_graph_with_unresolved_sv(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(_graph_with_unresolved_sv()),
        )
        assert region.status == "definite", (
            "an unresolved-denominator five-tuple's own minted shape_id must promote "
            f"cleanly, not degrade; got status={region.status!r}"
        )
        assert [sv.ref.ref for sv in region.specs[0].resolved.members] == [_UNRESOLVED_SV_DCID]
        assert region.specs[0].resolved.shape.shape_id == _UNRESOLVED_SHAPE_ID


class TestUnresolvedDenominatorShapeDraftFlag:
    def test_shape_draft_carries_meas_denom_unresolved(self, monkeypatch):
        import search.engine.region.definition_shape as definition_shape

        captured: dict[str, object] = {}
        real_shape_draft_from = definition_shape.shape_draft_from

        def _recording_shape_draft_from(*args, **kwargs):
            captured["meas_denom_unresolved"] = kwargs.get("meas_denom_unresolved")
            return real_shape_draft_from(*args, **kwargs)

        monkeypatch.setattr(definition_shape, "shape_draft_from", _recording_shape_draft_from)

        entities = [subject_entity(_GDP_ENTITY_DCID)]
        inp = DefinitionPayload(
            identity=make_identity(_UNRESOLVED_SHAPE, entities=entities),
        )
        resolve_definition(
            identity_version="spec1",
            inp=inp,
            graph=_graph_with_unresolved_sv(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(_graph_with_unresolved_sv()),
        )
        assert captured["meas_denom_unresolved"] is True
