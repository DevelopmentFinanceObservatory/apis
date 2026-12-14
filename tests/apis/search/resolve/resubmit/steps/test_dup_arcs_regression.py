"""Regression tests for duplicate graph arcs in ``LiveGraphClient.node_arcs_batch`` (#698).

Raw ``/v2/node`` responses exercise the real client method."""

from __future__ import annotations

import pytest

from dfo_apis.search.families.series.facts import read_declared_roles
from dfo_apis.search.resolve.places.decisions import detect_set_ref
from dfo_apis.search.resolve.resubmit.steps.reread import _family_measurement_qualifier
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_data_tools.datacommons.graph import transport
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis
from tests.data_tools.materialise._dup_arcs_fixtures import doubled_wire_arcs

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_dual_provenance_ispartof_still_yields_one_parent_for_set_ref(monkeypatch) -> None:
    # (#698) Duplicate provenance arcs must leave one parent for set-ref detection.
    def fake_post(self, path, payload, *, deadline=None):
        prop = payload["property"]
        if prop == "->*":
            return {
                "data": {
                    dcid: {"arcs": doubled_wire_arcs({"isPartOf": ("Agg",)})}
                    for dcid in payload["nodes"]
                }
            }
        if prop == "<-isPartOf":
            return {
                "data": {"Agg": {"arcs": {"isPartOf": {"nodes": [{"dcid": "c1"}, {"dcid": "c2"}]}}}}
            }
        assert prop == "->[name]"
        return {"data": {"Agg": {"arcs": {"name": {"nodes": [{"value": "Aggregate Label"}]}}}}}

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    client = LiveGraphClient(base="http://fake")

    result = detect_set_ref(value_dcids=["c1", "c2"], graph=client)

    assert result is not None
    assert result.ref == "Agg"
    assert result.label == "Aggregate Label"


def test_dual_provenance_observation_properties_resolves_role_axes_instead_of_raising(
    monkeypatch,
) -> None:
    # (#698) Duplicate role arcs must collapse before axis validation.
    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "sv/FLOW": {
                    "arcs": doubled_wire_arcs(
                        {"observationProperties": ("financingProvider", "financingRecipient")}
                    )
                }
            }
        }

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    client = LiveGraphClient(base="http://fake")

    arcs = client.node_arcs("sv/FLOW")
    roles = read_declared_roles(arcs)

    assert roles == ("financingProvider", "financingRecipient")
    assert roles_by_axis(roles) == {
        "origin": "financingProvider",
        "destination": "financingRecipient",
    }


def test_dual_provenance_genuinely_conflicting_roles_still_raise(monkeypatch) -> None:
    # Distinct role names remain a conflict after duplicate arcs collapse.
    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "sv/AMBIGUOUS": {
                    "arcs": {
                        "observationProperties": {
                            "nodes": [
                                {"dcid": "financingProvider", "provenanceId": "dc/base/A"},
                                {"dcid": "provider", "provenanceId": "dc/base/B"},
                                {"dcid": "financingRecipient", "provenanceId": "dc/base/A"},
                            ]
                        }
                    }
                }
            }
        }

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    client = LiveGraphClient(base="http://fake")

    arcs = client.node_arcs("sv/AMBIGUOUS")
    roles = read_declared_roles(arcs)

    with pytest.raises(ValueError, match="origin"):
        roles_by_axis(roles)


def test_dual_provenance_unresolvable_qualifier_still_reports_unresolved_node(monkeypatch) -> None:
    # A dcid-less qualifier target stays present after duplicate arcs collapse.
    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "sv/UNRESOLVABLE_QUAL": {
                    "arcs": {
                        "measurementQualifier": {
                            "nodes": [
                                {"provenanceId": "dc/base/India_LifeExpectancy"},
                                {"provenanceId": "dc/base/Schema"},
                            ]
                        }
                    }
                }
            }
        }

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    client = LiveGraphClient(base="http://fake")

    arcs = client.node_arcs("sv/UNRESOLVABLE_QUAL")

    assert _family_measurement_qualifier(arcs) == UNRESOLVED_NODE
