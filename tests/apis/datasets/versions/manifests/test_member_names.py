"""The names of members that the graph gives no name (`versions.manifests.member_names`)."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.datasets.versions.manifests.member_names import names_to_read, with_known_names
from dfo_apis.stores.specs import runtime
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

_GROUP = "groups/WB.IncomeGroup.Low"


def test_a_member_with_no_name_in_the_graph_has_that_of_the_index_or_the_policy() -> None:
    index = get_index()
    party = next(party for party in index.parties.values() if party.label)
    code = next(row for rows in index.codes_by_system.values() for row in rows)
    refs = [party.dcid, code.dcid, _GROUP, "written by a caller", "country/FRA"]
    graph = {"country/FRA": {"label": "France of the graph", "type": "Country"}, _GROUP: {}}

    named = with_known_names(graph, refs, index=index)

    assert {ref: named.get(ref, {}).get("label") for ref in refs} == {
        party.dcid: party.label,
        code.dcid: code.label,
        _GROUP: shared_membership_policy().get(_GROUP).label,
        "written by a caller": None,
        "country/FRA": "France of the graph",
    }
    assert named["country/FRA"]["type"] == "Country"


@pytest.mark.parametrize("asked", ["country/FIRST", "country/USA"], ids=["first", "later"])
def test_a_member_has_the_name_of_any_name_of_its_node(
    monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    rules = dataclasses.replace(runtime.enabled_rules(), aliases={"country/USA": "country/FIRST"})
    monkeypatch.setattr(runtime, "runtime_rules", lambda: rules)
    index = get_index()

    read = names_to_read([asked])

    assert sorted(read) == ["country/FIRST", "country/USA"]
    graph = {"country/USA": {"label": "In the graph"}}
    assert with_known_names(graph, [asked], index=index)[asked]["label"] == "In the graph"
    listed = index.parties["country/USA"].label
    assert with_known_names({}, [asked], index=index)[asked]["label"] == listed
