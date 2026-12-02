"""Tests `node_labels_batch` caching, input order, and error handling with a fake transport."""

import pytest

from dc_graph import GraphClient, GraphReadError
from dc_graph.presence import presence_checked
from graph_generation.stamp import UNKNOWN_KEY


def test_node_labels_batch_cache_hit_skips_post(monkeypatch) -> None:
    """When all requested dcids are already in _label_cache, no post is issued."""
    post_called = []

    def fake_post(self, path, payload, *, deadline=None):
        post_called.append(payload)
        return {}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    # Seed the cache directly.
    client._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"
    client._label_cache[(UNKNOWN_KEY, "country/ETH")] = "Ethiopia"

    result = client.node_labels_batch(["country/KEN", "country/ETH"])
    assert result == {"country/KEN": "Kenya", "country/ETH": "Ethiopia"}
    assert post_called == [], "No POST should be issued for fully cached inputs"


def test_node_labels_batch_partial_cache_posts_only_misses(monkeypatch) -> None:
    """Cached dcids are not re-fetched; only misses appear in the POST nodes list."""
    posted_nodes: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        posted_nodes.append(list(payload.get("nodes", [])))
        # Return a fake label for the one miss.
        return {"data": {"country/DEU": {"arcs": {"name": {"nodes": [{"value": "Germany"}]}}}}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    client._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"

    result = client.node_labels_batch(["country/KEN", "country/DEU"])
    assert result == {"country/KEN": "Kenya", "country/DEU": "Germany"}
    assert len(posted_nodes) == 1
    assert posted_nodes[0] == ["country/DEU"], "POST must include only the miss"
    # Miss result must be written to cache.
    assert client._label_cache.get((UNKNOWN_KEY, "country/DEU")) == "Germany"


def test_node_labels_batch_preserves_input_order_on_partial_cache(monkeypatch) -> None:
    """Result keys follow input order when cache hits and misses interleave."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                dcid: {"arcs": {"name": {"nodes": [{"value": f"Label-{dcid}"}]}}}
                for dcid in payload.get("nodes", [])
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    # Seed a cache hit that appears in the MIDDLE of the input order.
    client._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"

    dcids = ["country/AAA", "country/KEN", "country/ZZZ"]
    result = client.node_labels_batch(dcids)

    # Returned dict must follow the input order, not [hit, ...misses].
    assert list(result.keys()) == dcids
    assert result == {
        "country/AAA": "Label-country/AAA",
        "country/KEN": "Kenya",
        "country/ZZZ": "Label-country/ZZZ",
    }


def test_node_labels_batch_order_stable_across_cache_warm_state(monkeypatch) -> None:
    """The same input yields the same key order whether or not the cache is warm."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                dcid: {"arcs": {"name": {"nodes": [{"value": f"Label-{dcid}"}]}}}
                for dcid in payload.get("nodes", [])
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    dcids = ["a/1", "b/2", "c/3"]
    cold = client.node_labels_batch(dcids)  # all misses
    warm = client.node_labels_batch(dcids)  # all hits
    assert list(cold.keys()) == dcids
    assert list(warm.keys()) == dcids
    assert cold == warm


def test_node_labels_batch_writes_found_labels_to_cache(monkeypatch) -> None:
    """Found labels are written to _label_cache so subsequent calls skip the network."""
    call_count = [0]

    def fake_post(self, path, payload, *, deadline=None):
        call_count[0] += 1
        dcid = payload["nodes"][0]
        return {"data": {dcid: {"arcs": {"name": {"nodes": [{"value": f"Label-{dcid}"}]}}}}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    # First call issues a POST.
    result1 = client.node_labels_batch(["country/XYZ"])
    assert result1 == {"country/XYZ": "Label-country/XYZ"}
    assert call_count[0] == 1

    # Second call is a cache hit: no POST.
    result2 = client.node_labels_batch(["country/XYZ"])
    assert result2 == {"country/XYZ": "Label-country/XYZ"}
    assert call_count[0] == 1, "Cache hit must suppress the second POST"


def _name(dcid: str, value: str) -> dict:
    return {dcid: {"arcs": {"name": {"nodes": [{"value": value}]}}}}


def test_a_label_read_sends_the_bracketed_name_arc(monkeypatch) -> None:
    """The dev mixer answers `country/NGA` read alone with `->name` as `{}` and with
    `->[name]` as its name; the label read sends `->[name]` and gets the name in one POST."""
    calls: list[tuple[str, list[str]]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append((payload["property"], list(payload["nodes"])))
        if payload["property"] == "->[name]":
            return {"data": _name("country/NGA", "Nigeria")}
        return {"data": {"country/NGA": {}}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/NGA"]) == {"country/NGA": "Nigeria"}
    assert client.node_label("country/NGA") == "Nigeria"
    assert calls == [("->[name]", ["country/NGA"])]


def test_nameless_nodes_read_together_are_absent_and_cache(monkeypatch) -> None:
    """An empty entry to a bracketed read is an absent node, for each of several nameless
    nodes in one read, and both readers serve the cached absence."""
    calls: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(list(payload["nodes"]))
        return {
            "data": {
                dcid: _name(dcid, "B")[dcid] if dcid == "country/BBB" else {}
                for dcid in payload["nodes"]
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    dcids = ["country/ZZZ", "country/YYY", "country/BBB"]
    assert client.node_labels_batch(dcids) == {"country/BBB": "B"}
    assert client.node_labels_batch(["country/ZZZ", "country/YYY"]) == {}
    assert client.node_label("country/YYY") is None
    assert calls == [dcids]
    assert client._label_cache[(UNKNOWN_KEY, "country/ZZZ")] is None
    assert client._label_cache[(UNKNOWN_KEY, "country/YYY")] is None


def test_a_dcid_the_read_leaves_out_once_takes_its_label_from_the_retry(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(list(payload["nodes"]))
        if len(calls) == 1:
            return {"data": _name("country/KEN", "Kenya")}
        return {"data": _name("country/NGA", "Nigeria")}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/NGA", "country/KEN"]) == {
        "country/NGA": "Nigeria",
        "country/KEN": "Kenya",
    }
    assert calls == [["country/NGA", "country/KEN"], ["country/NGA"]]


def _drops_nga(self, path, payload, *, deadline=None):
    return {"data": {d: _name(d, "Kenya")[d] for d in payload["nodes"] if d != "country/NGA"}}


def test_a_display_read_omits_a_dcid_left_out_twice_and_caches_the_rest(monkeypatch) -> None:
    """Outside a presence check, a dcid the read and its retry leave out is omitted and left
    uncached, and the dcids read correctly are returned and cached."""
    monkeypatch.setattr(GraphClient, "post", _drops_nga)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/NGA", "country/KEN"]) == {"country/KEN": "Kenya"}
    assert client.node_label("country/NGA") is None
    assert (UNKNOWN_KEY, "country/NGA") not in client._label_cache
    assert client._label_cache[(UNKNOWN_KEY, "country/KEN")] == "Kenya"


@pytest.mark.parametrize("reader", ["node_labels_batch", "node_types_batch"])
def test_a_presence_check_raises_for_a_dcid_left_out_twice(monkeypatch, reader) -> None:
    """Inside `presence_checked()` the same omission raises the read error, which names the
    dropped dcid, after the dcids read correctly are cached."""
    monkeypatch.setattr(GraphClient, "post", _drops_nga)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100, type_cache_size=100)

    with presence_checked(), pytest.raises(GraphReadError) as raised:
        getattr(client, reader)(["country/NGA", "country/KEN"])

    assert raised.value.__cause__.dcids == ("country/NGA",)
    cache = client._label_cache if reader == "node_labels_batch" else client._type_cache
    assert (UNKNOWN_KEY, "country/NGA") not in cache
    assert (UNKNOWN_KEY, "country/KEN") in cache


def test_node_labels_batch_skips_valueless_name_node_beside_valued(monkeypatch) -> None:
    """A dcid whose `->name` nodes carry a value-less entry beside a valued
    one still returns the valued label, rather than raising `IndexError`.
    """

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "country/AAA": {"arcs": {"name": {"nodes": [{"dcid": "x"}]}}},
                "country/BBB": {"arcs": {"name": {"nodes": [{"value": "B"}]}}},
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api")

    result = client.node_labels_batch(["country/AAA", "country/BBB"])
    assert result == {"country/BBB": "B"}


@pytest.mark.parametrize(
    "names",
    [
        ["United States", "United States of America", "country/USA"],
        ["country/USA", "United States of America", "United States"],
    ],
)
def test_a_node_of_several_names_takes_one_label_whatever_their_order(monkeypatch, names) -> None:
    """The graph keys names on provenance and fixes no order among them, so the label is the
    `display_name`, and a name equal to the dcid is none."""

    def fake_post(self, path, payload, *, deadline=None):
        nodes = [{"value": name} for name in names]
        return {"data": {"country/USA": {"arcs": {"name": {"nodes": nodes}}}}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api")

    assert client.node_label("country/USA") == "United States of America"
    assert client.node_labels_batch(["country/USA"]) == {"country/USA": "United States of America"}


def test_node_labels_batch_error_before_cache_write(monkeypatch) -> None:
    """A GraphReadError from post propagates without any cache write."""

    def fake_post(self, path, payload, *, deadline=None):
        raise GraphReadError("simulated 503", upstream_status=503)

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    with pytest.raises(GraphReadError):
        client.node_labels_batch(["country/KEN"])

    assert (UNKNOWN_KEY, "country/KEN") not in client._label_cache
