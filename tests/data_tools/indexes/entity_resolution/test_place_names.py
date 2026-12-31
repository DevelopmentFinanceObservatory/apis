"""One name for each place, whether the graph or the resolver labels it (`place_names`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.entity_resolution.types import Resolved
from dfo_data_tools.platform.vocabulary.place_names import PLACE_NAMES
from tests.data_tools.indexes.entity_resolution.test_resolver import FakeGraphLookup

# The names of each country and region of the membership policy on the graph.
_GRAPH_NAMES = json.loads(
    (Path(__file__).parent / "graph_place_names.json").read_text(encoding="utf-8")
)
# Resolvekit has no record of these three territories, so the graph alone finds them.
_GRAPH_ONLY = {"country/CCK", "country/FLK", "country/UMI"}
_COUNTRIES = {
    ref: name
    for ref, name in PLACE_NAMES.items()
    if ref.startswith("country/") and ref not in _GRAPH_ONLY
}


def test_the_graph_and_the_membership_policy_name_each_place_alike():
    policy = shared_membership_policy()
    labels = {ref: name for held in policy for ref, name in held.member_labels.items()}
    labels |= {held.ref: held.label for held in policy}

    differ = {
        ref: (shown, labels[ref])
        for ref, names in _GRAPH_NAMES.items()
        if ref in labels and (shown := display_name(names, ref)) not in (None, labels[ref])
    }

    assert not differ


def test_every_row_of_the_table_is_a_place_of_the_graph():
    assert PLACE_NAMES.keys() <= _GRAPH_NAMES.keys()


@pytest.mark.parametrize(
    ("text", "dcid"),
    [
        *((name, ref) for ref, name in _COUNTRIES.items()),
        ("Turkey", "country/TUR"),
        ("Swaziland", "country/SWZ"),
        ("Ivory Coast", "country/CIV"),
        ("Cape Verde", "country/CPV"),
        ("Czech Republic", "country/CZE"),
        ("East Timor", "country/TLS"),
        ("Palestinian Territories", "country/PSE"),
    ],
)
def test_a_place_is_found_by_its_name_and_by_its_former_one(shared_resolver, text: str, dcid: str):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": ("Country",), "name": ("another name",)}})

    (result,) = asyncio.run(EntityResolver(graph=graph, shared=shared_resolver).resolve([text]))

    assert isinstance(result, Resolved), result
    assert (result.entity.dcid, result.entity.name) == (dcid, PLACE_NAMES[dcid])
