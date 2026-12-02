"""Tests `node_labels_batch` caching, input order, and error handling with a fake transport."""

import logging
import time

import pytest

from dc_graph import NAME_ARC, GraphClient, GraphDeadlineExceededError, GraphReadError
from graph_generation.stamp import UNKNOWN_KEY
from tests.dc_graph.lone_name_mixer import lone_name_client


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


def test_node_labels_batch_none_not_cached(monkeypatch) -> None:
    """Absent nodes (None result) are not cached; a second call re-issues the POST."""
    call_count = [0]

    def fake_post(self, path, payload, *, deadline=None):
        call_count[0] += 1
        return {"data": {}}  # node absent

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    result1 = client.node_labels_batch(["absent/NODE"])
    result2 = client.node_labels_batch(["absent/NODE"])

    assert result1 == {}
    assert result2 == {}
    assert call_count[0] == 2, "Absent nodes must not be cached; each call should POST"


@pytest.mark.parametrize(
    ("first", "then"),
    [
        ("label", "label"),
        ("labels_batch", "labels_batch"),
        ("type", "type"),
        ("types_batch", "types_batch"),
        ("labels_batch", "label"),
        ("types_batch", "type"),
    ],
)
def test_a_node_read_alone_caches_its_empty_answer(first, then) -> None:
    """A `NAME_ARC` or `->typeOf` read naming one dcid answers it whole, so its empty answer
    caches as `None`, which the batch and single readers share: an unnamed, untyped node read
    alone twice costs one request."""
    requests: list[dict] = []
    client = lone_name_client({}, requests)
    readers = {
        "label": lambda: client.node_label("nameless/NODE"),
        "labels_batch": lambda: client.node_labels_batch(["nameless/NODE"]).get("nameless/NODE"),
        "type": lambda: client.node_type("nameless/NODE"),
        "types_batch": lambda: client.node_types_batch(["nameless/NODE"]).get("nameless/NODE"),
    }

    assert readers[first]() is None
    assert readers[then]() is None
    assert len(requests) == 1


@pytest.mark.parametrize("dcid", ["country/JPN", "country/UKR", "country/SWE"])
def test_a_node_read_alone_is_named_where_a_bare_name_read_answers_it_empty(dcid) -> None:
    """`node_label` and `node_labels_batch` name a node read alone in the shape the mixer
    answers, and keep the name."""
    names = {"country/JPN": "Japan", "country/UKR": "Ukraine", "country/SWE": "Sweden"}
    requests: list[dict] = []
    client = lone_name_client(names, requests)

    assert client.node_labels_batch([dcid]) == {dcid: names[dcid]}
    assert client.node_label(dcid) == names[dcid]
    assert len(requests) == 1, "the name read once is served from the cache"


def test_the_one_uncached_dcid_of_a_batch_is_named() -> None:
    """A batch whose other dcids the cache holds reads its one miss alone; that read names it."""
    client = lone_name_client({"country/JPN": "Japan", "country/KEN": "Kenya"})
    assert client.node_labels_batch(["country/KEN"]) == {"country/KEN": "Kenya"}

    assert client.node_labels_batch(["country/JPN", "country/KEN"]) == {
        "country/JPN": "Japan",
        "country/KEN": "Kenya",
    }


@pytest.mark.parametrize("probe_budget", [None, 1])
def test_node_arcs_many_names_a_node_read_or_probed_alone(probe_budget) -> None:
    """A `name` read of one dcid, and the probe of a dcid a batch answered empty, name it."""
    client = lone_name_client({"country/JPN": "Japan"})

    alone = client.node_arcs_many(
        ["country/JPN"], properties=("name",), individual_probe_budget=probe_budget
    )
    probed = client.node_arcs_many(
        ["country/JPN", "nameless/NODE"],
        properties=("name",),
        individual_probe_budget=probe_budget,
    )

    assert alone == {"country/JPN": {"name": ("Japan",)}}
    assert probed == {"country/JPN": {"name": ("Japan",)}, "nameless/NODE": None}


def test_node_labels_batch_nameless_node_in_multi_dcid_chunk_not_cached(monkeypatch) -> None:
    """A nameless entry from a chunk holding several dcids is omitted but not cached, since the
    empty answer may depend on the chunk's composition; the named neighbour caches."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "nameless/NODE": {"arcs": {}},
                "country/BBB": {"arcs": {"name": {"nodes": [{"value": "B"}]}}},
            }
        }

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["nameless/NODE", "country/BBB"]) == {"country/BBB": "B"}
    assert (UNKNOWN_KEY, "nameless/NODE") not in client._label_cache
    assert client._label_cache[(UNKNOWN_KEY, "country/BBB")] == "B"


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


def test_node_arcs_names_a_node_whose_lone_every_arc_read_leaves_its_name_out() -> None:
    """A `->*` read of one dcid leaves out the name of some named nodes; `node_arcs` and
    `node_arcs_batch` still carry it, and the arc set they cache holds it."""
    requests: list[dict] = []
    client = lone_name_client({"country/JPN": "Japan"}, requests)

    arcs = client.node_arcs("country/JPN")
    again = client.node_arcs_batch(["country/JPN"])

    assert arcs is not None
    assert [entry["value"] for entry in arcs["name"]["nodes"]] == ["Japan"]
    assert again == {"country/JPN": arcs}
    assert [request["property"] for request in requests] == ["->*", "->[name]"]


def test_node_all_arc_targets_many_names_a_node_read_alone() -> None:
    """`node_all_arc_targets_many` of one dcid carries the name a lone `->*` read leaves out."""
    client = lone_name_client({"country/JPN": "Japan"})

    targets = client.node_all_arc_targets_many(["country/JPN"])

    assert [target.value for target in targets["country/JPN"]["name"]] == ["Japan"]


def test_a_batched_every_arc_read_of_nameless_nodes_reads_no_name() -> None:
    """A `->*` read naming several dcids carries their names, so a nameless node in it gets no
    name read."""
    requests: list[dict] = []
    client = lone_name_client({}, requests, unnamed=("thing/A", "thing/B"))

    arcs = client.node_arcs_batch(["thing/A", "thing/B"])

    assert set(arcs) == {"thing/A", "thing/B"}
    assert all("name" not in node_arcs for node_arcs in arcs.values() if node_arcs)
    assert [request["property"] for request in requests] == ["->*"]


def test_each_name_read_names_one_dcid_and_its_arcs_cache_named() -> None:
    """Dcids read alone in `->*` chunks of one each take their name from a read naming that
    dcid alone, so no read answering several can leave one nameless in the cache."""
    requests: list[dict] = []
    client = lone_name_client(
        {"country/JPN": "Japan", "country/UKR": "Ukraine"}, requests, node_arc_batch_chunk_size=1
    )

    client.node_arcs_batch(["country/JPN", "country/UKR"])

    name_reads = [request["nodes"] for request in requests if request["property"] == NAME_ARC]
    assert sorted(name_reads) == [["country/JPN"], ["country/UKR"]]
    cached = {key[1]: arcs for key, arcs in client._arcs_cache.items()}
    assert [entry["value"] for entry in cached["country/JPN"]["name"]["nodes"]] == ["Japan"]
    assert [entry["value"] for entry in cached["country/UKR"]["name"]["nodes"]] == ["Ukraine"]


def test_a_failed_name_read_returns_the_arcs_uncached_and_warns(caplog) -> None:
    """A name read that fails leaves the `->*` answer without a name, out of the cache, with
    one warning."""
    requests: list[dict] = []
    client = lone_name_client({"country/JPN": "Japan"}, requests, name_status=400)

    with caplog.at_level(logging.WARNING, logger="dc_graph.client"):
        arcs = client.node_arcs("country/JPN")

    assert arcs is not None
    assert "typeOf" in arcs
    assert "name" not in arcs
    assert (UNKNOWN_KEY, "country/JPN") not in client._arcs_cache
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    client.node_arcs("country/JPN")
    assert [request["property"] for request in requests] == ["->*", NAME_ARC] * 2


def test_a_name_read_past_the_deadline_raises_the_deadline_error() -> None:
    """A deadline that passes during the `->*` read stops the name read after it with the
    deadline error, which the caller's deadline handling expects."""
    client = lone_name_client({"country/JPN": "Japan"}, every_delay=0.3)

    with pytest.raises(GraphDeadlineExceededError):
        client.node_arcs_batch(["country/JPN"], deadline=time.monotonic() + 0.1)

    assert (UNKNOWN_KEY, "country/JPN") not in client._arcs_cache


def test_a_rate_limited_name_read_raises_for_the_retry_path() -> None:
    """A 429 on the name read reaches the caller as the read error with `upstream_status`
    429, which the node view's `_paced` waits on and sends again."""
    client = lone_name_client({"country/JPN": "Japan"}, name_status=429)

    with pytest.raises(GraphReadError) as raised:
        client.node_arcs("country/JPN")

    assert raised.value.upstream_status == 429
    assert (UNKNOWN_KEY, "country/JPN") not in client._arcs_cache


def test_exists_batch_reads_no_name_after_its_label_batch() -> None:
    """`exists_batch` probes each dcid its label batch left unnamed with a `->*` read; the
    label batch already found it nameless, so the probe reads no name."""
    requests: list[dict] = []
    client = lone_name_client({}, requests, unnamed=("thing/A", "thing/B"))

    assert client.exists_batch(["thing/A", "thing/B"]) == {"thing/A", "thing/B"}
    assert [request["property"] for request in requests] == [NAME_ARC, "->*", "->*"]
