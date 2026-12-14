"""Tests for fallback-ladder order, name checks, and rejected normalisations."""

from __future__ import annotations

import json
import sys
import unicodedata

import httpx
import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.indexes.entity_resolution.graph import DASHES, resolve_fallback, resolve_sharing
from tests.data_tools.indexes.entity_resolution.conftest import FakeGraphLookup


def _normalize(text: str) -> str:
    """Casefold and collapse whitespace while preserving punctuation."""
    return " ".join(text.split()).casefold()


def _geo_normalize(shared_resolver):
    """Return the composed resolver's geo-pack normaliser."""
    return shared_resolver.resolver.pack_normalizers["geo"].normalize


def _fallback(graph, texts):
    return resolve_fallback(graph, texts, normalize=_normalize)[0]


def test_ladder_tries_arcs_in_order_and_stops_at_first_hit():
    graph = FakeGraphLookup(
        nodes={"continent/AMB": {"typeOf": ("Continent",), "name": ("Ambigua",)}},
        arcs={
            ("<-description{typeOf:Continent}->dcid", "Ambigua"): ["continent/AMB"],
            ("<-description{typeOf:UNGeoRegion}->dcid", "Ambigua"): ["region/AMB"],
        },
    )

    result = _fallback(graph, {0: "Ambigua"})

    assert result == {0: ("continent/AMB",)}
    arcs_tried = [arc for _, arc in graph.resolve_by_arc_calls]
    assert arcs_tried == [
        "<-description{typeOf:Country}->dcid",
        "<-description{typeOf:Continent}->dcid",
    ]


def test_ladder_makes_no_calls_when_there_are_no_misses():
    graph = FakeGraphLookup()

    result = _fallback(graph, {})

    assert result == {}
    assert graph.resolve_by_arc_calls == []
    assert graph.node_names_many_calls == []


def test_ladder_batches_one_call_per_arc_across_every_miss():
    """Each of four rungs gets both misses in one call. Only the bare rung reads names."""
    graph = FakeGraphLookup(
        nodes={"dcid/nl": {"name": ("Never Land",)}},
        arcs={("<-description->dcid", "Neverland"): ["dcid/nl"]},
    )

    result = _fallback(graph, {0: "Nowhere", 1: "Neverland"})

    assert result == {}
    assert len(graph.resolve_by_arc_calls) == 4
    for names, _arc in graph.resolve_by_arc_calls:
        assert set(names) == {"Nowhere", "Neverland"}
    assert graph.node_names_many_calls == [("dcid/nl",)]


def test_ladder_carries_every_dcid_onward_for_a_multi_candidate_arc():
    """Both dcids list Manytown. Neither lists the one-edit match Manyton."""
    graph = FakeGraphLookup(
        nodes={
            "dcid/first": {"name": ("Manytown",)},
            "dcid/second": {"alternateName": ("Manytown",)},
        },
        arcs={
            ("<-description->dcid", "Manytown"): ["dcid/first", "dcid/second"],
            ("<-description->dcid", "Manyton"): ["dcid/first", "dcid/second"],
        },
    )

    result = _fallback(graph, {0: "Manytown", 1: "Manyton"})

    assert result == {0: ("dcid/first", "dcid/second")}


def test_ladder_does_not_retry_a_later_rung_after_a_multi_candidate_hit():
    graph = FakeGraphLookup(
        nodes={
            "country/AAA": {"name": ("Manytown",)},
            "country/BBB": {"name": ("Manytown",)},
        },
        arcs={
            ("<-description{typeOf:Country}->dcid", "Manytown"): ["country/AAA", "country/BBB"],
            ("<-description{typeOf:Continent}->dcid", "Manytown"): ["continent/CCC"],
        },
    )

    result = _fallback(graph, {0: "Manytown"})

    assert result == {0: ("country/AAA", "country/BBB")}
    arcs_tried = [arc for _, arc in graph.resolve_by_arc_calls]
    assert arcs_tried == ["<-description{typeOf:Country}->dcid"]


def test_ladder_dedupes_identical_texts_across_indices_in_one_call():
    graph = FakeGraphLookup(
        nodes={"country/XYZ": {"name": ("Twinsville",)}},
        arcs={("<-description{typeOf:Country}->dcid", "Twinsville"): ["country/XYZ"]},
    )

    result = _fallback(graph, {0: "Twinsville", 1: "Twinsville"})

    assert result == {0: ("country/XYZ",), 1: ("country/XYZ",)}
    assert len(graph.resolve_by_arc_calls) == 1
    names, _arc = graph.resolve_by_arc_calls[0]
    assert names == ("Twinsville",)


def test_ladder_admits_a_text_the_answering_node_lists_as_a_name_or_an_alternate_name():
    """Canonical and alternate names resolve. Canonical Cty is unlisted."""
    graph = FakeGraphLookup(
        nodes={
            "geoId/canonical": {"name": ("Canonical City",)},
            "geoId/alias": {"name": ("Elsewhere",), "alternateName": ("Alias City",)},
        },
        arcs={
            ("<-description->dcid", "Canonical City"): ["geoId/canonical"],
            ("<-description->dcid", "Alias City"): ["geoId/alias"],
            ("<-description->dcid", "Canonical Cty"): ["geoId/canonical"],
        },
    )

    result = _fallback(graph, {0: "Canonical City", 1: "Alias City", 2: "Canonical Cty"})

    assert result == {0: ("geoId/canonical",), 1: ("geoId/alias",)}


def test_ladder_drops_a_fuzzy_description_match_the_answering_node_does_not_list():
    """The description arc answers Nigria, but the node lists only Nigeria."""
    graph = FakeGraphLookup(
        nodes={"country/NGA": {"typeOf": ("Country",), "name": ("Nigeria",)}},
        arcs={("<-description->dcid", "Nigria"): ["country/NGA"]},
    )

    result = _fallback(graph, {0: "Nigria"})

    assert result == {}


def test_ladder_folds_a_hyphen_to_a_space_when_no_node_lists_the_text_exactly():
    graph = FakeGraphLookup(
        nodes={"country/GNB": {"typeOf": ("Country",), "name": ("Guinea-Bissau",)}},
        arcs={
            ("<-description{typeOf:Country}->dcid", "Guinea-Bissau"): ["country/GNB"],
            ("<-description{typeOf:Country}->dcid", "Guinea Bissau"): ["country/GNB"],
        },
    )

    result = _fallback(graph, {0: "Guinea Bissau", 1: "Guinea-Bissau"})

    assert result == {0: ("country/GNB",), 1: ("country/GNB",)}


@pytest.mark.parametrize(
    ("text", "listed", "listed_as", "matches"),
    [
        ("Taita-Taveta County", "Taita\u2013Taveta County", "name", True),
        ("Tharaka-Nithi County", "Tharaka Nithi County", "name", True),
        ("Trans Nzoia County", "Trans-Nzoia county", "name", True),
        ("Murang'a County", "Murang\u2019a County", "alternateName", True),
        ("Murang'a County", "Muranga County", "name", False),
        ("Murang'a", "Murang\u02bca", "name", True),
        ("Murang'a", "Murang\uff07a", "name", True),
        ("Murang'a", "Murang\u02bba", "name", False),
        ("Murang'a", "Murang`a", "name", False),
        ("Kaz\u2014Eli", "Kaz\u2212Eli", "name", True),
        ("Trans   Nzoia", "Trans\t\u00a0-Nzoia", "name", True),
        ("Taita-\u00adTaveta County", "Taita-Taveta County", "name", True),
        ("Guinea-", "Guinea", "name", False),
        ("Kenya \u2013", "Kenya -", "name", False),
    ],
)
def test_ladder_folds_dashes_whitespace_soft_hyphens_and_apostrophes(
    shared_resolver, text, listed, listed_as, matches
):
    """The first four rows are Kenyan county names as the graph lists them, and the fifth is a
    spelling the graph does not list. A dash at either end of a text stays as written."""
    graph = FakeGraphLookup(
        nodes={"wikidataId/Q1": {listed_as: (listed,)}},
        arcs={("<-description->dcid", text): ["wikidataId/Q1"]},
    )

    result, _ = resolve_fallback(graph, {0: text}, normalize=_geo_normalize(shared_resolver))

    assert result == ({0: ("wikidataId/Q1",)} if matches else {})


@pytest.mark.parametrize(
    ("text", "expected"), [("Saint-Martin", "country/MAF"), ("Saint Martin", "country/SXM")]
)
def test_a_rung_keeps_only_the_nodes_listing_the_text_exactly_when_one_does(text, expected):
    graph = FakeGraphLookup(
        nodes={
            "country/MAF": {"typeOf": ("Country",), "name": ("Saint-Martin",)},
            "country/SXM": {"typeOf": ("Country",), "name": ("Saint Martin",)},
        },
        arcs={("<-description{typeOf:Country}->dcid", text): ["country/SXM", "country/MAF"]},
    )

    assert _fallback(graph, {0: text}) == {0: (expected,)}


def test_an_exact_listing_on_a_later_rung_beats_a_folded_match_on_an_earlier_one():
    graph = FakeGraphLookup(
        nodes={
            "country/MAF": {"typeOf": ("Country",), "name": ("Saint-Martin",)},
            "place/SM": {"name": ("Saint Martin",)},
        },
        arcs={
            ("<-description{typeOf:Country}->dcid", "Saint Martin"): ["country/MAF"],
            ("<-description->dcid", "Saint Martin"): ["place/SM"],
        },
    )

    found, folded = resolve_fallback(graph, {0: "Saint Martin"}, normalize=_normalize)

    assert found == {0: ("place/SM",)}
    assert folded == frozenset()


def test_a_folded_match_stands_when_no_rung_lists_the_text_exactly():
    graph = FakeGraphLookup(
        nodes={"country/XY": {"typeOf": ("Country",), "name": ("X-Y",)}},
        arcs={("<-description{typeOf:Country}->dcid", "X Y"): ["country/XY"]},
    )

    found, folded = resolve_fallback(graph, {0: "X Y"}, normalize=_normalize)

    assert found == {0: ("country/XY",)}
    assert folded == {0}


def test_fallback_reports_the_indices_admitted_folded_and_not_the_exact_ones():
    graph = FakeGraphLookup(
        nodes={"country/XY": {"typeOf": ("Country",), "name": ("X-Y",)}},
        arcs={
            ("<-description{typeOf:Country}->dcid", "X Y"): ["country/XY"],
            ("<-description{typeOf:Country}->dcid", "X-Y"): ["country/XY"],
        },
    )

    found, folded = resolve_fallback(graph, {0: "X Y", 1: "X-Y"}, normalize=_normalize)

    assert found == {0: ("country/XY",), 1: ("country/XY",)}
    assert folded == {0}


def test_sharing_does_not_fold_a_near_spelling_into_a_share():
    graph = FakeGraphLookup(
        nodes={"place/SM": {"name": ("Saint-Martin",)}},
        arcs={("<-description->dcid", "Saint Martin"): ["place/SM"]},
    )

    result = resolve_sharing(graph, {0: "Saint Martin"}, known={}, normalize=_normalize)

    assert result == {}


# Dash characters newer than the Unicode version this Python ships.
_DASHES_AHEAD_OF_UNICODE = {"\U00010d6e"}


def test_the_dash_set_covers_every_dash_punctuation_character_this_python_knows():
    """`DASHES` holds the minus sign U+2212 and every category-Pd character this Python's Unicode
    data knows, and each member is category Pd, U+2212, or a character newer than that data."""
    pd = {chr(c) for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Pd"}
    assert pd | {"\u2212"} <= set(DASHES)
    strays = {
        char for char in DASHES if unicodedata.category(char) != "Pd" and char != "\u2212"
    } - _DASHES_AHEAD_OF_UNICODE
    assert not strays


def test_ladder_moves_a_filtered_text_to_a_later_rung_that_lists_it():
    graph = FakeGraphLookup(
        nodes={
            "country/X": {"typeOf": ("Country",), "name": ("Not The Text",)},
            "geoId/later": {"name": ("Late Town",)},
        },
        arcs={
            ("<-description{typeOf:Country}->dcid", "Late Town"): ["country/X"],
            ("<-description{typeOf:UNGeoRegion}->dcid", "Late Town"): ["geoId/later"],
        },
    )

    result = _fallback(graph, {0: "Late Town"})

    assert result == {0: ("geoId/later",)}
    arcs_tried = [arc for _, arc in graph.resolve_by_arc_calls]
    assert arcs_tried == [
        "<-description{typeOf:Country}->dcid",
        "<-description{typeOf:Continent}->dcid",
        "<-description{typeOf:UNGeoRegion}->dcid",
    ]


def test_ladder_drops_a_dcid_carrying_no_listed_names():
    graph = FakeGraphLookup(
        nodes={"dcid/nameless": {"typeOf": ("Country",)}},
        arcs={("<-description->dcid", "Nameless"): ["dcid/nameless"]},
    )

    result = _fallback(graph, {0: "Nameless"})

    assert result == {}


def test_ladder_reads_node_names_once_per_rung_that_answered_and_never_for_an_empty_rung():
    graph = FakeGraphLookup(
        nodes={"geoId/lagos": {"name": ("Lagos State",), "alternateName": ("Lagos",)}},
        arcs={
            ("<-description{typeOf:Continent}->dcid", "Lagos"): ["geoId/lagos"],
            ("<-description{typeOf:UNGeoRegion}->dcid", "Lagos"): ["geoId/lagos"],
        },
    )

    result = _fallback(graph, {0: "Lagos"})

    assert result == {0: ("geoId/lagos",)}
    assert graph.node_names_many_calls == [("geoId/lagos",)]


def test_ladder_refuses_a_text_it_cannot_normalise_and_answers_the_rest(shared_resolver):
    """The normaliser refuses ">" without raising or suppressing Nigeria's result."""
    graph = FakeGraphLookup(
        nodes={"country/NGA": {"typeOf": ("Country",), "name": ("Nigeria",)}},
        arcs={
            ("<-description->dcid", "Nigeria"): ["country/NGA"],
            ("<-description->dcid", ">"): ["country/NGA"],
        },
    )

    result, _ = resolve_fallback(
        graph, {0: "Nigeria", 1: ">"}, normalize=_geo_normalize(shared_resolver)
    )

    assert result == {0: ("country/NGA",)}


def test_ladder_refuses_a_listed_name_it_cannot_normalise_without_raising(shared_resolver):
    """Nigeria resolves when the normaliser rejects another listed name."""
    graph = FakeGraphLookup(
        nodes={"country/NGA": {"typeOf": ("Country",), "name": (">", "Nigeria")}},
        arcs={("<-description->dcid", "Nigeria"): ["country/NGA"]},
    )

    result, _ = resolve_fallback(graph, {0: "Nigeria"}, normalize=_geo_normalize(shared_resolver))

    assert result == {0: ("country/NGA",)}


def test_resolve_fallback_returns_distinct_dcids_per_name_against_a_dual_provenance_response():
    # (#698) GraphClient deduplicates the duplicate candidate before fallback sees it.
    resolve_body = json.dumps(
        {
            "entities": [
                {
                    "node": "Kenya",
                    "candidates": [{"dcid": "country/KEN"}, {"dcid": "country/KEN"}],
                }
            ]
        }
    )
    node_body = json.dumps(
        {"data": {"country/KEN": {"arcs": {"name": {"nodes": [{"value": "Kenya"}]}}}}}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        content = resolve_body if request.url.path.endswith("/v2/resolve") else node_body
        return httpx.Response(200, content=content, headers={"content-type": "application/json"})

    graph = GraphClient(
        base_url="https://graph.example.org/core/api",
        timeout=30.0,
        transport=httpx.MockTransport(handler),
    )

    result, _ = resolve_fallback(graph, {0: "Kenya"}, normalize=_normalize)

    assert result == {0: ("country/KEN",)}
