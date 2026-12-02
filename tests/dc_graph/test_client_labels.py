"""Tests `node_labels_batch` caching, input order, and error handling with a fake transport."""

import pytest

from dc_graph import GraphClient, GraphReadError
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


def _nigeria(dcid: str) -> dict:
    return {dcid: {"arcs": {"name": {"nodes": [{"value": "Nigeria"}]}}}}


@pytest.mark.parametrize(
    "first_answer",
    [
        pytest.param({"country/NGA": {}}, id="empty-entry"),
        pytest.param({}, id="left-out"),
    ],
)
def test_a_named_node_the_first_read_leaves_empty_is_confirmed_by_a_bracketed_read(
    monkeypatch, first_answer
) -> None:
    """The dev mixer answers `country/NGA` read alone with `->name` as `{}` and answers
    `->[name]` with its name. The label comes from the confirmation and caches, so `node_label`
    then reads nothing."""
    calls: list[tuple[str, list[str]]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append((payload["property"], list(payload["nodes"])))
        if payload["property"] == "->[name]":
            return {"data": _nigeria("country/NGA")}
        return {"data": first_answer}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/NGA"]) == {"country/NGA": "Nigeria"}
    assert client.node_label("country/NGA") == "Nigeria"
    assert calls == [("->name", ["country/NGA"]), ("->[name]", ["country/NGA"])]


def test_a_confirmed_nameless_node_is_absent_and_caches(monkeypatch) -> None:
    """A node both reads answer without a name is absent, and both readers serve the cached
    absence. Only the empty entries go to the confirmation; the named neighbour caches."""
    calls: list[tuple[str, list[str]]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append((payload["property"], list(payload["nodes"])))
        return {
            "data": {
                dcid: {"arcs": {"name": {"nodes": [{"value": "B"}]}}}
                if dcid == "country/BBB"
                else {}
                for dcid in payload["nodes"]
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/ZZZ", "country/BBB"]) == {"country/BBB": "B"}
    assert client.node_labels_batch(["country/ZZZ"]) == {}
    assert client.node_label("country/ZZZ") is None
    assert calls == [
        ("->name", ["country/ZZZ", "country/BBB"]),
        ("->[name]", ["country/ZZZ"]),
    ]
    assert client._label_cache[(UNKNOWN_KEY, "country/ZZZ")] is None
    assert client._label_cache[(UNKNOWN_KEY, "country/BBB")] == "B"


@pytest.mark.parametrize("reader", ["node_labels_batch", "node_label"])
def test_a_dcid_both_reads_leave_out_raises_the_read_error_and_caches_nothing(
    monkeypatch, reader
) -> None:
    """A read that drops a requested node failed; it says nothing about the node, so it raises
    the configured read error (retryable upstream) and never reports the node absent."""

    def fake_post(self, path, payload, *, deadline=None):
        return {"data": {}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    read = getattr(client, reader)

    with pytest.raises(GraphReadError) as raised:
        read(["country/NGA"] if reader == "node_labels_batch" else "country/NGA")

    assert raised.value.__cause__.dcids == ("country/NGA",)
    assert (UNKNOWN_KEY, "country/NGA") not in client._label_cache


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
