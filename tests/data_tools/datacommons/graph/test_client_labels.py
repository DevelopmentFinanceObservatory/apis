"""Tests `node_labels_batch` caching, input order, and error handling with a fake transport."""

import json

import httpx
import pytest

from dfo_data_tools.datacommons.graph import client as client_module
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.presence import presence_checked
from dfo_data_tools.datacommons.graph.transport import GraphTransport
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY
from tests.data_tools.datacommons.graph.lone_name_mixer import lone_name_client, paging_mixer


def test_node_labels_batch_cache_hit_skips_post(monkeypatch) -> None:
    """When all requested dcids are already in _label_cache, no post is issued."""
    post_called = []

    def fake_post(self, path, payload, *, deadline=None):
        post_called.append(payload)
        return {}

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    # Seed the cache directly.
    client._nodes._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"
    client._nodes._label_cache[(UNKNOWN_KEY, "country/ETH")] = "Ethiopia"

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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    client._nodes._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"

    result = client.node_labels_batch(["country/KEN", "country/DEU"])
    assert result == {"country/KEN": "Kenya", "country/DEU": "Germany"}
    assert len(posted_nodes) == 1
    assert posted_nodes[0] == ["country/DEU"], "POST must include only the miss"
    # Miss result must be written to cache.
    assert client._nodes._label_cache.get((UNKNOWN_KEY, "country/DEU")) == "Germany"


def test_node_labels_batch_preserves_input_order_on_partial_cache(monkeypatch) -> None:
    """Result keys follow input order when cache hits and misses interleave."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                dcid: {"arcs": {"name": {"nodes": [{"value": f"Label-{dcid}"}]}}}
                for dcid in payload.get("nodes", [])
            }
        }

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)
    # Seed a cache hit that appears in the MIDDLE of the input order.
    client._nodes._label_cache[(UNKNOWN_KEY, "country/KEN")] = "Kenya"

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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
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
    `->[name]` as its name. The label read sends `->[name]` and gets the name in one POST."""
    calls: list[tuple[str, list[str]]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append((payload["property"], list(payload["nodes"])))
        if payload["property"] == "->[name]":
            return {"data": _name("country/NGA", "Nigeria")}
        return {"data": {"country/NGA": {}}}

    monkeypatch.setattr(GraphTransport, "post", fake_post)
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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    dcids = ["country/ZZZ", "country/YYY", "country/BBB"]
    assert client.node_labels_batch(dcids) == {"country/BBB": "B"}
    assert client.node_labels_batch(["country/ZZZ", "country/YYY"]) == {}
    assert client.node_label("country/YYY") is None
    assert calls == [dcids]
    assert client._nodes._label_cache[(UNKNOWN_KEY, "country/ZZZ")] is None
    assert client._nodes._label_cache[(UNKNOWN_KEY, "country/YYY")] is None


def test_a_dcid_the_read_leaves_out_once_takes_its_label_from_the_retry(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(list(payload["nodes"]))
        if len(calls) == 1:
            return {"data": _name("country/KEN", "Kenya")}
        return {"data": _name("country/NGA", "Nigeria")}

    monkeypatch.setattr(GraphTransport, "post", fake_post)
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
    monkeypatch.setattr(GraphTransport, "post", _drops_nga)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    assert client.node_labels_batch(["country/NGA", "country/KEN"]) == {"country/KEN": "Kenya"}
    assert client.node_label("country/NGA") is None
    assert (UNKNOWN_KEY, "country/NGA") not in client._nodes._label_cache
    assert client._nodes._label_cache[(UNKNOWN_KEY, "country/KEN")] == "Kenya"


@pytest.mark.parametrize("reader", ["node_labels_batch", "node_types_batch"])
def test_a_presence_check_raises_for_a_dcid_left_out_twice(monkeypatch, reader) -> None:
    """Inside `presence_checked()` the same omission raises the read error, which names the
    dropped dcid, after the dcids read correctly are cached."""
    monkeypatch.setattr(GraphTransport, "post", _drops_nga)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100, type_cache_size=100)

    with presence_checked(), pytest.raises(GraphReadError) as raised:
        getattr(client, reader)(["country/NGA", "country/KEN"])

    assert raised.value.__cause__.dcids == ("country/NGA",)
    cache = (
        client._nodes._label_cache if reader == "node_labels_batch" else client._nodes._type_cache
    )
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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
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

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api")

    assert client.node_label("country/USA") == "United States of America"
    assert client.node_labels_batch(["country/USA"]) == {"country/USA": "United States of America"}


def test_node_labels_batch_error_before_cache_write(monkeypatch) -> None:
    """A GraphReadError from post propagates without any cache write."""

    def fake_post(self, path, payload, *, deadline=None):
        raise GraphReadError("simulated 503", upstream_status=503)

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    client = GraphClient(base_url="http://fake/core/api", label_cache_size=100)

    with pytest.raises(GraphReadError):
        client.node_labels_batch(["country/KEN"])

    assert (UNKNOWN_KEY, "country/KEN") not in client._nodes._label_cache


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
    assert sorted(key[1] for key in client._nodes._arcs_cache) == [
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
        ("->specializationOf->name", False),
        ("->[specializationOf]->[name]", False),
        ("->specializationOf<-typeOf", False),
        ("<-typeOf", False),
        ("<-containedInPlace+{typeOf:Country}", False),
    ],
)
def test_only_a_plain_one_hop_outgoing_read_of_one_dcid_names_it_twice(
    spec: str, doubled: bool
) -> None:
    """With `duplicate_lone_node_reads`, a lone read with a one-hop outgoing spec and no `limit`
    or `nextToken` goes out naming the dcid twice. A transitive, filtered, chained or reverse
    spec, a paged or limited read, a read naming two dcids, and any read of a client without
    the setting go out as given."""
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["nodes"])
        return httpx.Response(200, json={"data": {}})

    def client(duplicate: bool) -> GraphClient:
        return GraphClient(
            base_url="http://fake/core/api",
            transport=httpx.MockTransport(handler),
            duplicate_lone_node_reads=duplicate,
        )

    on, off = client(True), client(False)
    on.post("/v2/node", {"nodes": ["a"], "property": spec})
    on.post("/v2/node", {"nodes": ["a", "b"], "property": spec})
    on.post("/v2/node", {"nodes": ["a"], "property": spec, "limit": 5})
    on.post("/v2/node", {"nodes": ["a"], "property": spec, "nextToken": "tok"})
    off.post("/v2/node", {"nodes": ["a"], "property": spec})

    assert sent == [["a", "a"] if doubled else ["a"], ["a", "b"], ["a"], ["a"], ["a"]]


_EDGES = {"a": [(f"p{i}", f"t{i}") for i in range(5)]}


def _walk(client: GraphClient, payload: dict) -> list[str]:
    """Every target dcid a paged `post` read of `payload` returns, page after page."""
    targets: list[str] = []
    token = None
    for _ in range(20):
        body = client.post("/v2/node", payload | ({"nextToken": token} if token else {}))
        for entry in body["data"].values():
            for arc in entry.get("arcs", {}).values():
                targets += [node["dcid"] for node in arc["nodes"]]
        token = body.get("nextToken")
        if not token:
            return targets
    raise AssertionError("the walk did not end")


@pytest.mark.parametrize(("edges", "limit"), [(1, 1), (2, 3), (5, 3)])
def test_a_paged_read_of_one_dcid_returns_every_edge(edges: int, limit: int) -> None:
    """A mixer that counts a doubled dcid's edges twice drops an edge from a paged doubled
    read; a read carrying `limit` or `nextToken` goes as given, so the walk returns each edge
    once."""
    client = GraphClient(
        base_url="http://fake/core/api",
        transport=paging_mixer({"a": _EDGES["a"][:edges]}, page_size=limit),
        duplicate_lone_node_reads=True,
    )

    assert _walk(client, {"nodes": ["a"], "property": "->*", "limit": limit}) == [
        target for _, target in _EDGES["a"][:edges]
    ]


@pytest.mark.parametrize("capped", [False, True], ids=["buffered", "streamed"])
def test_a_doubled_read_answered_with_a_token_is_read_again_as_given(capped: bool) -> None:
    """A doubled lone read whose answer names a further page is discarded and read again
    naming the dcid once, and the walk pages that read, returning each edge once."""
    requests: list[dict] = []
    client = GraphClient(
        base_url="http://fake/core/api",
        transport=paging_mixer(_EDGES, page_size=3, requests=requests),
        duplicate_lone_node_reads=True,
    )

    if capped:
        arcs = client.node_all_arc_targets_many(["a"], max_bytes=1_000_000)["a"]
        assert arcs is not None
        targets = [target.value for prop in sorted(arcs) for target in arcs[prop]]
    else:
        targets = _walk(client, {"nodes": ["a"], "property": "->*"})

    assert targets == [target for _, target in _EDGES["a"]]
    assert [(request["nodes"], request.get("nextToken")) for request in requests] == [
        (["a", "a"], None),
        (["a"], None),
        (["a"], "3"),
    ]


def test_a_doubled_read_complete_in_one_page_is_kept() -> None:
    requests: list[dict] = []
    client = GraphClient(
        base_url="http://fake/core/api",
        transport=paging_mixer({"a": _EDGES["a"][:2]}, page_size=10, requests=requests),
        duplicate_lone_node_reads=True,
    )

    assert _walk(client, {"nodes": ["a"], "property": "->*"}) == ["t0", "t1"]
    assert [request["nodes"] for request in requests] == [["a", "a"]]


@pytest.mark.parametrize("duplicate", [False, True], ids=["off", "on"])
def test_a_capped_paged_read_of_one_dcid_counts_only_the_pages_it_keeps(duplicate: bool) -> None:
    """Three pages of about 1 KB fit a 3,300-byte cap with the setting off, and still fit with
    it on: the doubled first answer, discarded for its token, counts toward no cap."""
    edges = {"a": [(f"p{i}", f"t{i}" + "x" * 1_000) for i in range(3)]}
    client = GraphClient(
        base_url="http://fake/core/api",
        transport=paging_mixer(edges, page_size=1),
        duplicate_lone_node_reads=duplicate,
    )

    arcs = client.node_all_arc_targets_many(["a"], max_bytes=3_300)["a"]

    assert arcs is not None
    assert [target.value for prop in sorted(arcs) for target in arcs[prop]] == [
        target for _, target in edges["a"]
    ]


@pytest.mark.parametrize(
    ("max_attempts", "reread_fails", "requests"),
    [(3, True, 3), (2, True, 2), (1, True, 2), (1, False, 2)],
)
def test_a_doubled_read_and_its_reread_share_one_attempt_budget(
    monkeypatch, max_attempts: int, reread_fails: bool, requests: int
) -> None:
    """A doubled read answered with a token counts as an attempt, so a failing reread is
    retried only while `max_attempts` allows; the reread itself always runs once."""
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        sent.append(nodes)
        if nodes == ["a", "a"]:
            return httpx.Response(200, json={"data": {"a": {}}, "nextToken": "1"})
        if reread_fails:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": {"a": {}}, "nextToken": "lone"})

    client = GraphClient(
        base_url="http://fake/core/api",
        transport=httpx.MockTransport(handler),
        max_attempts=max_attempts,
        duplicate_lone_node_reads=True,
    )

    if reread_fails:
        with pytest.raises(GraphReadError):
            client.post("/v2/node", {"nodes": ["a"], "property": "->*"})
    else:
        assert client.post("/v2/node", {"nodes": ["a"], "property": "->*"})["nextToken"] == "lone"
    assert sent == [["a", "a"]] + [["a"]] * (requests - 1)
