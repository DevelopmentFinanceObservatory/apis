"""Tests `node_labels_batch` caching, input order, and error handling with a fake transport."""

import json

import httpx
import pytest

from dc_graph import GraphClient, GraphReadError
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


def test_node_labels_batch_nameless_present_node_cached_as_missing(monkeypatch) -> None:
    """A node the graph answered with no name arc is omitted from the result and
    cached as missing, so the batch and single readers both skip the network next time."""
    call_count = [0]

    def fake_post(self, path, payload, *, deadline=None):
        call_count[0] += 1
        return {"data": {dcid: {"arcs": {}} for dcid in payload["nodes"]}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["nameless/NODE"]) == {}
    assert client.node_labels_batch(["nameless/NODE"]) == {}
    assert client.node_label("nameless/NODE") is None
    assert call_count[0] == 1, "the confirmed-missing name is served from the cache"
    assert client._label_cache[(UNKNOWN_KEY, "nameless/NODE")] is None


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


def test_node_label_nameless_present_node_cached_as_missing(monkeypatch) -> None:
    """`node_label` caches a present node without a name and still re-reads an omitted one."""
    call_count = [0]

    def fake_post(self, path, payload, *, deadline=None):
        call_count[0] += 1
        return {"data": {"nameless/NODE": {"arcs": {}}}}

    monkeypatch.setattr(GraphClient, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_label("nameless/NODE") is None
    assert client.node_label("nameless/NODE") is None
    assert call_count[0] == 1
    assert client.node_label("omitted/NODE") is None
    assert client.node_label("omitted/NODE") is None
    assert call_count[0] == 3, "an omitted dcid is never cached"
    assert (UNKNOWN_KEY, "omitted/NODE") not in client._label_cache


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


_NAMES = {"country/JPN": "Japan", "country/UKR": "Ukraine", "country/SWE": "Sweden"}


@pytest.mark.parametrize("dcid", list(_NAMES))
def test_a_node_read_alone_is_named_where_a_lone_read_answers_it_empty(dcid) -> None:
    """Each reader names a node read alone in one request, which names the dcid twice."""
    requests: list[dict] = []
    client = lone_name_client(_NAMES, requests)

    assert client.node_labels_batch([dcid]) == {dcid: _NAMES[dcid]}
    assert client.node_label(dcid) == _NAMES[dcid]
    assert client.node_arcs_many([dcid], properties=("name",)) == {dcid: {"name": (_NAMES[dcid],)}}
    assert client.node_names_many([dcid]) == {dcid: (_NAMES[dcid],)}
    arcs = client.node_arcs(dcid)
    targets = client.node_all_arc_targets_many([dcid])[dcid]
    assert client.exists_batch([dcid]) == {dcid}

    assert arcs is not None
    assert [entry["value"] for entry in arcs["name"]["nodes"]] == [_NAMES[dcid]]
    assert [target.value for target in targets["name"]] == [_NAMES[dcid]]
    assert [request["nodes"] for request in requests] == [[dcid, dcid]] * 5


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


def test_a_read_naming_several_dcids_is_sent_as_given_and_the_repeat_never_shows() -> None:
    """Only a read naming one dcid names it twice; no answer or cache holds a second entry or
    any other dcid."""
    requests: list[dict] = []
    client = lone_name_client({"country/JPN": "Japan", "country/KEN": "Kenya"}, requests)

    batched = client.node_arcs_batch(["country/JPN", "country/KEN"])
    alone = client.node_arcs_batch(["country/UKR"])

    assert [request["nodes"] for request in requests] == [
        ["country/JPN", "country/KEN"],
        ["country/UKR", "country/UKR"],
    ]
    assert list(batched) == ["country/JPN", "country/KEN"]
    assert list(alone) == ["country/UKR"]
    assert sorted(key[1] for key in client._arcs_cache) == [
        "country/JPN",
        "country/KEN",
        "country/UKR",
    ]


@pytest.mark.parametrize(
    ("first", "then"),
    [("labels_batch", "label"), ("types_batch", "type"), ("label", "label"), ("type", "type")],
)
def test_a_node_read_alone_caches_its_empty_answer_for_both_readers(first, then) -> None:
    """A read naming one dcid answers it whole, so its empty answer caches as `None`, which the
    batch and single readers share: an unnamed, untyped node read twice costs one request."""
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


def test_exists_batch_probes_a_nameless_node_with_one_arc_read() -> None:
    """A node its label batch leaves unnamed is probed with one `->*` read and no other."""
    requests: list[dict] = []
    client = lone_name_client({}, requests, unnamed=("thing/A",))

    assert client.exists_batch(["thing/A"]) == {"thing/A"}
    assert [request["property"] for request in requests] == ["->[name]", "->*"]


def test_a_batched_walk_sends_its_token_with_the_list_it_was_issued_for() -> None:
    """A paged read naming several dcids goes out as given on every page, and a reverse read
    naming one dcid goes out as given."""
    requests: list[dict] = []
    pages = [
        {"data": {"a": {"arcs": {"typeOf": {"nodes": [{"dcid": "T1"}]}}}}, "nextToken": "tok1"},
        {"data": {"b": {"arcs": {"typeOf": {"nodes": [{"dcid": "T2"}]}}}}},
        {"data": {"lead": {"arcs": {"typeOf": {"nodes": [{"dcid": "child"}]}}}}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=pages[len(requests) - 1])

    client = GraphClient(base_url="http://fake/core/api", transport=httpx.MockTransport(handler))

    arcs = client.node_arcs_many(["a", "b"], properties=("typeOf",))
    client.node_subjects("lead", property="typeOf", max_results=10)

    assert arcs == {"a": {"typeOf": ("T1",)}, "b": {"typeOf": ("T2",)}}
    assert [(request["nodes"], request.get("nextToken")) for request in requests] == [
        (["a", "b"], None),
        (["a", "b"], "tok1"),
        (["lead"], None),
    ]


@pytest.mark.parametrize(
    ("spec", "doubled"),
    [
        ("->*", True),
        ("->name", True),
        ("->typeOf", True),
        ("->[name]", True),
        ("->[name,alternateName]", True),
        ("->containedInPlace+", False),
        ("->[containedInPlace]+", False),
        ("->typeOf{name:Country}", False),
        ("<-typeOf", False),
        ("<-containedInPlace+{typeOf:Country}", False),
    ],
)
def test_only_a_plain_outgoing_read_of_one_dcid_names_it_twice(spec: str, doubled: bool) -> None:
    """A lone read with a plain outgoing spec goes out naming the dcid twice; a transitive,
    filtered or reverse spec, and any read naming two dcids, go out as given."""
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["nodes"])
        return httpx.Response(200, json={"data": {}})

    client = GraphClient(base_url="http://fake/core/api", transport=httpx.MockTransport(handler))

    client.post("/v2/node", {"nodes": ["a"], "property": spec})
    client.post("/v2/node", {"nodes": ["a", "b"], "property": spec})

    assert sent == [["a", "a"] if doubled else ["a"], ["a", "b"]]
