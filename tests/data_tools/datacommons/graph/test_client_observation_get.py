"""`/v2/observation` reads by GET under a URL budget, and the observation-facet cache."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.reads import observations
from dfo_data_tools.datacommons.graph.request_facets import (
    FacetBudget,
    RequestFacets,
    keeping_request_facets,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
)
from dfo_data_tools.platform.generation.fake import FakeGeneration

_BASE_URL = "https://graph.example.org/core/api"
_OBSERVATION_PATH = "/core/api/v2/observation"


def _answer(variables: list[str], entities: list[str], select: list[str]) -> dict:
    """Answer an observation read over a synthetic graph where every pair holds one facet."""
    dated = "date" in select
    by_variable: dict[str, dict] = {}
    facets: dict[str, dict] = {}
    for variable in variables:
        facet_id = f"f-{variable}"
        facets[facet_id] = {"provenanceId": f"prov/{variable}", "unit": "USD"}
        block = {"facetId": facet_id, "obsCount": 2, "earliestDate": "2020", "latestDate": "2021"}
        if dated:
            block["observations"] = [
                {"date": "2020", "value": 1.0},
                {"date": "2021", "value": 2.0},
            ]
        by_variable[variable] = {
            "byEntity": {entity: {"orderedFacets": [block]} for entity in entities}
        }
    return {"byVariable": by_variable, "facets": facets if "facet" in select else {}}


class _ObservationServer:
    """Answer GET and POST observation reads and record what each request asked for."""

    def __init__(self, *, get_only: bool) -> None:
        self.get_only = get_only
        self.requests: list[httpx.Request] = []
        self.observation_body_sizes: list[int] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path != _OBSERVATION_PATH:
            nodes = json.loads(request.content).get("nodes", [])
            named = {"arcs": {"name": {"nodes": [{"value": "Named"}]}}}
            return httpx.Response(200, json={"data": dict.fromkeys(nodes, named)})
        if request.method == "POST":
            if self.get_only:
                return httpx.Response(403, json={"error": "POST is not allowed"})
            payload = json.loads(request.content)
            variables = payload["variable"]["dcids"]
            entities = payload["entity"]["dcids"]
            select = payload["select"]
        else:
            variables = request.url.params.get_list("variable.dcids")
            entities = request.url.params.get_list("entity.dcids")
            select = request.url.params.get_list("select")
        response = httpx.Response(200, json=_answer(variables, entities, select))
        self.observation_body_sizes.append(len(response.content))
        return response

    def observation_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == _OBSERVATION_PATH]


def _client(
    server: _ObservationServer, *, budget: int | None, obs_cache_size: int = 0
) -> GraphClient:
    return GraphClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(server.handler),
        observation_get_url_budget_bytes=budget,
        obs_cache_size=obs_cache_size,
        generation=FakeGeneration(token="rev-1"),
    )


def _long_dcids(prefix: str, count: int) -> list[str]:
    return [f"{prefix}/{'x' * 100}_{i:03d}" for i in range(count)]


def test_get_read_sends_the_select_date_and_dcids_as_query_params():
    server = _ObservationServer(get_only=True)
    client = _client(server, budget=7_800)

    result = client.observation_facets_batch(["sv/A"], ["country/KEN"], needs_dates=True)

    [request] = server.observation_requests()
    assert request.method == "GET"
    assert request.content == b""
    params = request.url.params
    assert params.get_list("select") == ["variable", "entity", "date", "value", "facet"]
    assert params.get_list("date") == [""]
    assert params.get_list("variable.dcids") == ["sv/A"]
    assert params.get_list("entity.dcids") == ["country/KEN"]
    assert result["sv/A"]["country/KEN"] == [
        Facet(
            obs_count=2,
            earliest_date="2020",
            latest_date="2021",
            facet_id="f-sv/A",
            provenance_id="prov/sv/A",
            unit="USD",
            dates=("2020", "2021"),
            values=(1.0, 2.0),
        )
    ]


def test_undated_get_read_sends_no_date_param():
    server = _ObservationServer(get_only=True)
    client = _client(server, budget=7_800)

    client.observation_facets_batch_many(stat_vars=["sv/A"], entities=["country/KEN"])

    [request] = server.observation_requests()
    assert request.url.params.get_list("select") == ["variable", "entity", "facet"]
    assert "date" not in request.url.params


@pytest.mark.parametrize(
    ("variable_count", "entity_count", "budget"),
    [
        (60, 1, 2_000),  # one cheap entity stays whole, variables split
        (1, 60, 2_000),  # one cheap variable stays whole, entities split
        (40, 30, 2_000),  # both lists split, every group meets every group
        (3, 2, 7_800),  # everything fits one request
    ],
)
def test_get_groups_fit_the_budget_and_cover_every_pair_once(
    variable_count: int, entity_count: int, budget: int
):
    variables = _long_dcids("sv", variable_count)
    entities = _long_dcids("place", entity_count)
    server = _ObservationServer(get_only=True)
    client = _client(server, budget=budget)

    groups = client.observation_read_groups(variables, entities)
    assert server.requests == []
    result = client.observation_facets_batch(variables, entities)

    requests = server.observation_requests()
    assert all(len(request.url.query) <= budget for request in requests)
    # The plan names the variable groups the read sends, in order, without a request.
    assert groups == [
        list(group)
        for group in dict.fromkeys(
            tuple(request.url.params.get_list("variable.dcids")) for request in requests
        )
    ]
    pairs = Counter(
        (variable, entity)
        for request in requests
        for variable in request.url.params.get_list("variable.dcids")
        for entity in request.url.params.get_list("entity.dcids")
    )
    assert set(pairs) == {(v, e) for v in variables for e in entities}
    assert set(pairs.values()) == {1}
    assert all(len(result[v][e]) == 1 for v in variables for e in entities)
    if variable_count * entity_count > 6:
        assert len(requests) > 1


def test_get_and_post_reads_return_the_same_facets():
    variables = _long_dcids("sv", 40)
    entities = _long_dcids("place", 30)
    by_get = _client(_ObservationServer(get_only=True), budget=2_000)
    by_post = _client(_ObservationServer(get_only=False), budget=None)

    assert by_get.observation_facets_batch(
        variables, entities, needs_dates=True
    ) == by_post.observation_facets_batch(variables, entities, needs_dates=True)
    assert by_get.entities_with_data(variables, entities) == by_post.entities_with_data(
        variables, entities
    )


def test_post_mode_never_sends_a_get():
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None)

    client.observation_facets_batch(["sv/A"], ["country/KEN"])
    client.entities_with_data(["sv/A"], ["country/KEN"])

    assert {request.method for request in server.observation_requests()} == {"POST"}
    variables = _long_dcids("sv", 200)
    assert client.observation_read_groups(variables, ["country/KEN"]) == [variables]


def test_node_reads_stay_post_under_the_get_option():
    server = _ObservationServer(get_only=True)
    client = _client(server, budget=7_800)

    client.node_labels_batch(["country/KEN"])

    [request] = server.requests
    assert request.method == "POST"
    assert request.url.path == "/core/api/v2/node"


def test_a_dcid_longer_than_the_budget_refuses_before_any_request():
    server = _ObservationServer(get_only=True)
    client = _client(server, budget=300)

    with pytest.raises(ValueError, match="alone exceeds the observation GET URL budget"):
        client.observation_facets_batch(["sv/" + "x" * 400], ["country/KEN"])

    assert server.requests == []


def test_byte_cap_counts_every_get_request_together():
    """A cap each response fits under alone still trips once the responses add up past it."""
    variables = _long_dcids("sv", 40)
    uncapped = _ObservationServer(get_only=True)
    _client(uncapped, budget=2_000).observation_facets_batch(variables, ["country/KEN"])
    sizes = uncapped.observation_body_sizes
    assert len(sizes) > 2
    cap = sizes[0] + sizes[1] // 2
    assert max(sizes) < cap

    server = _ObservationServer(get_only=True)
    with pytest.raises(GraphCapExceededError) as exc_info:
        _client(server, budget=2_000).observation_facets_batch(
            variables, ["country/KEN"], max_bytes=cap
        )

    assert len(server.observation_requests()) == 2
    assert exc_info.value.cap == cap
    assert exc_info.value.observed > cap


def test_get_retries_a_5xx_like_post():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=_answer(["sv/A"], ["country/KEN"], ["entity", "variable"]))

    client = GraphClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(handler),
        observation_get_url_budget_bytes=7_800,
    )
    client._transport._await_retry = lambda attempt, deadline: attempt < 3  # no backoff sleep

    assert client.entities_with_data(["sv/A"], ["country/KEN"]) == ["country/KEN"]
    assert calls == ["GET", "GET"]


def test_observation_cache_serves_a_repeat_pair_and_keys_on_needs_dates():
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=16)

    first = client.observation_facets_batch(["sv/A"], ["country/KEN"])
    second = client.observation_facets(stat_var="sv/A", entity="country/KEN")
    dated = client.observation_facets_batch(["sv/A"], ["country/KEN"], needs_dates=True)

    assert second == first["sv/A"]["country/KEN"]
    assert dated["sv/A"]["country/KEN"][0].dates == ("2020", "2021")
    assert len(server.observation_requests()) == 2
    stats = client.stats()
    assert (stats["obs_hits"], stats["obs_misses"], stats["obs_entries"]) == (1, 2, 2)

    client.clear()
    assert client.stats()["obs_entries"] == 0


def test_observation_cache_reads_only_the_missed_pairs():
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=16)

    client.observation_facets_batch(["sv/A"], ["country/KEN"])
    client.observation_facets_batch(["sv/A", "sv/B"], ["country/KEN"])

    last = json.loads(server.observation_requests()[-1].content)
    assert last["variable"]["dcids"] == ["sv/B"]
    assert last["entity"]["dcids"] == ["country/KEN"]


def test_observation_facets_batch_many_stays_uncached():
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=16)

    client.observation_facets_batch_many(stat_vars=["sv/A"], entities=["country/KEN"])
    client.observation_facets_batch_many(stat_vars=["sv/A"], entities=["country/KEN"])

    assert len(server.observation_requests()) == 2
    assert client.stats()["obs_entries"] == 0


def test_undated_read_marks_dates_complete_and_dated_read_flags_missing_dates():
    """`dates_complete` is `False` only when a dated read returned fewer dates than obsCount."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        block = {"facetId": "f1", "obsCount": 3, "earliestDate": "2019", "latestDate": "2021"}
        if "date" in payload["select"]:
            block["observations"] = [{"date": "2020", "value": 1.0}, {"value": 2.0}]
        body = {"byVariable": {"sv/A": {"byEntity": {"country/KEN": {"orderedFacets": [block]}}}}}
        return httpx.Response(200, json=body)

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))

    [undated] = client.observation_facets(stat_var="sv/A", entity="country/KEN")
    [dated] = client.observation_facets(stat_var="sv/A", entity="country/KEN", needs_dates=True)

    assert (undated.dates, undated.dates_complete) == ((), True)
    assert (dated.dates, dated.values, dated.dates_complete) == (("2020",), (1.0,), False)


@pytest.mark.parametrize("budget", [None, 7_800])
def test_facet_reads_send_domains_as_the_filter(budget: int | None):
    server = _ObservationServer(get_only=budget is not None)
    client = _client(server, budget=budget)

    client.observation_facets_batch_many(
        stat_vars=["sv/A"], entities=["country/KEN"], domains=("oecd.org", "worldbank.org")
    )

    [request] = server.observation_requests()
    if budget is None:
        assert json.loads(request.content)["filter"] == {"domains": ["oecd.org", "worldbank.org"]}
    else:
        assert request.url.params.get_list("filter.domains") == ["oecd.org", "worldbank.org"]


def test_the_observation_cache_keys_on_the_domain_filter():
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=16)

    for domains in (None, ("oecd.org",), ("oecd.org",), None):
        client.observation_facets_batch(["sv/A"], ["country/KEN"], domains=domains)

    sent = [json.loads(r.content).get("filter") for r in server.observation_requests()]
    assert sent == [None, {"domains": ["oecd.org"]}]


def test_a_request_reads_a_pair_once_and_the_next_request_reads_it_again():
    """The cache holds one pair, so it evicts the first read's pairs before the second asks."""
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=1)
    places = ["country/KEN", "country/GHA"]

    with keeping_request_facets():
        first = client.observation_facets_batch(["sv/A", "sv/B"], places, needs_dates=True)
        again = client.observation_facets_batch(["sv/A"], places, needs_dates=True)
        assert again["sv/A"] == first["sv/A"]
        assert len(server.observation_requests()) == 1

        # Each of these changes the reply, so it is another read.
        client.observation_facets_batch(["sv/A"], places)
        client.observation_facets_batch(["sv/A"], places, needs_dates=True, domains=("oecd.org",))
        other = _client(server, budget=None, obs_cache_size=1)
        other.observation_facets_batch(["sv/A"], places, needs_dates=True)
        assert len(server.observation_requests()) == 4

    with keeping_request_facets():
        client.observation_facets_batch(["sv/A"], places, needs_dates=True)
    assert len(server.observation_requests()) == 5


def test_a_request_keeps_a_pair_the_cache_served_and_then_evicted():
    """A pair an earlier request cached is a hit of this request's first read, whose other
    pairs evict it before the second read."""
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=1)
    client.observation_facets_batch(["sv/A"], ["country/KEN"])

    with keeping_request_facets():
        client.observation_facets_batch(["sv/A", "sv/B"], ["country/KEN"])
        client.observation_facets_batch(["sv/A"], ["country/KEN"])

    named = [json.loads(r.content)["variable"]["dcids"] for r in server.observation_requests()]
    assert named == [["sv/A"], ["sv/B"]]


def test_a_request_reads_again_after_a_failed_read_and_under_a_byte_cap():
    server = _ObservationServer(get_only=False)
    down = [True]

    def handler(request: httpx.Request) -> httpx.Response:
        if down[0]:
            return httpx.Response(503, json={})
        return server.handler(request)

    client = GraphClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(handler),
        max_attempts=1,
        obs_cache_size=1,
    )
    with keeping_request_facets() as kept:
        with pytest.raises(GraphReadError):
            client.observation_facets_batch(["sv/A"], ["country/KEN"])
        assert kept.held_bytes == 0

        down[0] = False
        read = client.observation_facets_batch(["sv/A", "sv/B"], ["country/KEN"])
        assert read["sv/A"]["country/KEN"][0].obs_count == 2

        # The cache holds `sv/B` alone, so only the record has `sv/A`.
        with pytest.raises(GraphCapExceededError):
            client.observation_facets_batch(["sv/A"], ["country/KEN"], max_bytes=1)


def test_a_kept_pair_evicts_no_cache_hit_of_the_same_read():
    """The cache holds two pairs. The request kept `sv/A` and `sv/B`, which later reads
    evicted. Serving them must leave `sv/Z`, which the same read asks for last, in the cache."""
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=2)

    with keeping_request_facets():
        client.observation_facets_batch(["sv/A", "sv/B"], ["country/KEN"])
        # Another request, outside this one's record, caches two pairs.
        with keeping_request_facets():
            client.observation_facets_batch(["sv/Y", "sv/Z"], ["country/KEN"])
        sent = len(server.observation_requests())
        client.observation_facets_batch(["sv/A", "sv/B", "sv/Z"], ["country/KEN"])

    assert len(server.observation_requests()) == sent


def test_a_client_without_its_cache_sends_whole_batches_within_a_request():
    """The eval bank turns the observation cache off so that a batch is recorded and replayed
    whole."""
    server = _ObservationServer(get_only=False)
    client = _client(server, budget=None, obs_cache_size=0)

    with keeping_request_facets() as kept:
        client.observation_facets_batch(["sv/A"], ["country/KEN"])
        client.observation_facets_batch(["sv/A", "sv/B"], ["country/KEN"])

    named = [json.loads(r.content)["variable"]["dcids"] for r in server.observation_requests()]
    assert named == [["sv/A"], ["sv/A", "sv/B"]]
    assert kept.held_bytes == 0


def test_open_requests_share_one_byte_budget_and_give_it_back_once():
    facet = Facet(obs_count=1, earliest_date="2020", latest_date="2020")
    pairs = {("sv/A", place): [facet] for place in ("country/KEN", "country/GHA")}
    probe = RequestFacets(budget=FacetBudget())
    probe.keep("scope", pairs)
    size = probe.held_bytes // 2

    budget = FacetBudget(max_bytes=3 * size)
    first, second = RequestFacets(budget=budget), RequestFacets(budget=budget)
    first.keep("scope", pairs)
    second.keep("scope", pairs)
    assert (first.held_bytes, second.held_bytes, budget.held) == (2 * size, size, 3 * size)

    first.close()
    first.close()
    first.keep("scope", pairs)
    assert budget.held == size
    second.keep("scope", pairs)
    assert (second.held_bytes, budget.held) == (2 * size, 2 * size)
    second.close()
    assert budget.held == 0


def test_a_request_keeps_facets_up_to_its_byte_bound():
    facet = Facet(obs_count=1, earliest_date="2020", latest_date="2020")
    probe = RequestFacets(budget=FacetBudget())
    probe.keep("scope", {("sv/A", "country/KEN"): [facet]})
    size = probe.held_bytes
    assert size > 0

    kept = RequestFacets(max_bytes=2 * size, budget=FacetBudget())
    for place in ("country/KEN", "country/GHA", "country/UGA"):
        kept.keep("scope", {("sv/A", place): [facet]})
    assert kept.held_bytes == 2 * size
    assert kept.get("scope", ("sv/A", "country/GHA")) == [facet]
    assert kept.get("scope", ("sv/A", "country/UGA")) is None


# The UN front door's refusal page, as served for a GET naming `country/GRC`.
_FRONT_DOOR_PAGE = (
    '<!doctype html><meta charset="utf-8"><meta name=viewport '
    'content="width=device-width, initial-scale=1"><title>403</title>403 Forbidden'
)


class _Refusing(_ObservationServer):
    """Refuses any GET naming a place in `refused` with `status` and `page`, by default the UN
    front door's refusal."""

    def __init__(
        self,
        refused: set[str],
        *,
        status: int = 403,
        page: str = _FRONT_DOOR_PAGE,
        content_type: str = "text/html; charset=UTF-8",
    ) -> None:
        super().__init__(get_only=True)
        self.refused = refused
        self.status = status
        self.page = page
        self.content_type = content_type

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.refused & set(request.url.params.get_list("entity.dcids")):
            self.requests.append(request)
            return httpx.Response(
                self.status, text=self.page, headers={"content-type": self.content_type}
            )
        return super().handler(request)


def _places(count: int) -> list[str]:
    return [f"country/P{i:02d}" for i in range(count)]


@pytest.mark.parametrize("max_bytes", [None, 10_000_000])
def test_a_front_door_refusal_isolates_the_refused_places_and_serves_the_rest(
    max_bytes: int | None,
):
    places = _places(16)
    server = _Refusing({places[3], places[12]})
    client = _client(server, budget=7_800)

    result = client.observation_facets_batch_many(
        stat_vars=["sv/A"], entities=places, max_bytes=max_bytes
    )

    served = [place for place, facets in result["sv/A"].items() if facets]
    assert served == [p for p in places if p not in {places[3], places[12]}]
    assert client.blocked_observation_entities() == {places[3], places[12]}


def test_blocked_places_are_left_out_up_front_until_the_generation_changes():
    places = _places(8)
    server = _Refusing({places[5]})
    generation = FakeGeneration(token="rev-1")
    client = GraphClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(server.handler),
        observation_get_url_budget_bytes=7_800,
        generation=generation,
    )
    client.entities_with_data(["sv/A"], places)
    first = len(server.observation_requests())

    assert client.entities_with_data(["sv/A"], places) == [p for p in places if p != places[5]]
    [again] = server.observation_requests()[first:]
    assert places[5] not in again.url.params.get_list("entity.dcids")

    generation.advance("rev-2")
    assert client.blocked_observation_entities() == frozenset()
    client.entities_with_data(["sv/A"], places)
    assert len(server.observation_requests()) > first + 2


def test_seeded_places_are_never_named_and_cost_no_refusal():
    places = _places(8)
    server = _Refusing({places[2], places[6]})
    client = _client(server, budget=7_800)

    client.seed_blocked_observation_entities(frozenset({places[2], places[6]}))
    served = client.entities_with_data(["sv/A"], places)

    assert served == [p for p in places if p not in {places[2], places[6]}]
    [request] = server.observation_requests()
    assert set(request.url.params.get_list("entity.dcids")) == set(served)
    assert client.blocked_observation_entities() == {places[2], places[6]}


@pytest.mark.parametrize("status", [401, 404])
def test_statuses_other_than_403_still_fail_the_read(status: int):
    places = _places(4)
    server = _Refusing({places[0]}, status=status)
    client = _client(server, budget=7_800)

    with pytest.raises(GraphReadError):
        client.observation_facets_batch_many(stat_vars=["sv/A"], entities=places)
    assert client.blocked_observation_entities() == frozenset()


@pytest.mark.parametrize(
    ("page", "content_type"),
    [
        ('{"error": "forbidden"}', "application/json"),
        ("<html><title>403</title>Rate limit exceeded</html>", "text/html"),
        (_FRONT_DOOR_PAGE, "text/plain"),
    ],
)
@pytest.mark.parametrize("max_bytes", [None, 10_000_000])
def test_a_403_in_any_other_shape_fails_the_read_and_blocks_nothing(
    page: str, content_type: str, max_bytes: int | None
):
    places = _places(4)
    server = _Refusing({places[0]}, page=page, content_type=content_type)
    client = _client(server, budget=7_800)

    with pytest.raises(GraphReadError) as excinfo:
        client.observation_facets_batch_many(
            stat_vars=["sv/A"], entities=places, max_bytes=max_bytes
        )
    assert excinfo.value.upstream_status == 403
    assert client.blocked_observation_entities() == frozenset()
    assert len(server.observation_requests()) == 1


def _block(facet_id: str, *dates: str) -> dict:
    return {
        "facetId": facet_id,
        "obsCount": len(dates) + (facet_id == "undercounted"),
        "earliestDate": dates[0],
        "latestDate": dates[-1],
        "observations": [{"date": date, "value": float(n)} for n, date in enumerate(dates)],
    }


def _mixed_blocks(place: int) -> list[dict]:
    """Two facets in an order that varies by place, one of them in two blocks, a facet only the
    last places hold, and every seventh place with none."""
    if place % 7 == 0:
        return []
    blocks = [
        _block("shared", f"{1990 + place % 9}", "2020"),
        _block("undercounted", "2001-03", f"20{10 + place % 9}-01"),
        _block("shared", "1985"),
    ]
    if place % 2:
        blocks.reverse()
    return [*blocks, _block("late", "2022")] if place >= 1_900 else blocks


class _PlacesServer:
    """Answer dated POST reads of `place/<n>` from `_mixed_blocks`. A reply's `facets` map
    names the ids it holds. With `two_provenances`, "shared" takes a second provenance in any
    reply holding a place past 1,900, as an id two provenances share does."""

    def __init__(self, *, two_provenances: bool = False) -> None:
        self.two_provenances = two_provenances
        self.sizes: list[int] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        self.sizes.append(len(entities))
        blocks = {entity: _mixed_blocks(int(entity.split("/")[1])) for entity in entities}
        held = {block["facetId"] for entry in blocks.values() for block in entry}
        facets = {facet_id: {"provenanceId": f"prov/{facet_id}"} for facet_id in held}
        if self.two_provenances and "late" in held:
            facets["shared"] = {"provenanceId": "prov/other"}
        return httpx.Response(
            200,
            json={
                "byVariable": {
                    variable: {"byEntity": {e: {"orderedFacets": b} for e, b in blocks.items()}}
                    for variable in payload["variable"]["dcids"]
                },
                "facets": facets,
            },
        )


def test_a_cut_dated_read_equals_the_whole_read(monkeypatch: pytest.MonkeyPatch):
    """The cut read gives each place the facets, order, counts, dates and metadata one request
    gives."""
    places = [f"place/{n}" for n in range(2_000)]

    def read(server: _PlacesServer) -> dict:
        client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(server.handler))
        return client.observation_facets_batch(["A", "B"], places, needs_dates=True)

    cut_server = _PlacesServer()
    cut = read(cut_server)
    monkeypatch.setattr(observations, "_DATED_PART_ENTITIES", len(places))
    whole_server = _PlacesServer()
    whole = read(whole_server)

    assert cut_server.sizes == [500, 500, 500, 500]
    assert whole_server.sizes == [2_000]
    assert cut == whole
    assert list(cut["A"]) == places
    assert whole["A"]["place/7"] == []
    assert [facet.facet_id for facet in whole["B"]["place/1999"]] == [
        "shared",
        "undercounted",
        "late",
    ]


def test_an_id_two_provenances_share_has_one_of_them_in_every_part_of_a_cut_read():
    """As in one whole reply, whose `facets` map holds an id once."""
    server = _PlacesServer(two_provenances=True)
    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(server.handler))

    read = client.observation_facets_batch(
        ["A"], [f"place/{n}" for n in range(2_000)], needs_dates=True
    )

    shared = {f.provenance_id for fs in read["A"].values() for f in fs if f.facet_id == "shared"}
    assert (len(shared), server.sizes) == (1, [500] * 4)


@pytest.mark.parametrize(
    ("count", "options", "sizes"),
    [
        pytest.param(500, {"needs_dates": True}, [500], id="at-the-bound"),
        pytest.param(501, {"needs_dates": True}, [251, 250], id="past-the-bound"),
        pytest.param(2_647, {"needs_dates": True}, [662, 662, 662, 661], id="four-at-most"),
        pytest.param(2_647, {}, [2_647], id="undated"),
        pytest.param(
            2_647, {"needs_dates": True, "max_bytes": 10_000_000}, [2_647], id="one-byte-cap"
        ),
    ],
)
def test_a_large_dated_read_goes_as_up_to_four_requests_at_once(
    count: int, options: dict, sizes: list[int]
):
    """The barrier releases only when every expected request is in flight together."""
    places = [f"place/{n}" for n in range(count)]
    together = threading.Barrier(len(sizes), timeout=5)
    named: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        named.append(entities)
        together.wait()
        return httpx.Response(200, json=_answer(["A"], entities, payload["select"]))

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))
    read = client.observation_facets_batch(["A"], places, **options)

    assert sorted(map(len, named), reverse=True) == sizes
    assert Counter(place for part in named for place in part) == Counter(places)
    assert all(read["A"][place] for place in places)


def test_a_batch_many_read_of_many_dated_places_is_one_request():
    """Its callers limit their requests by their reads."""
    places = [f"place/{n}" for n in range(2_647)]
    server = _PlacesServer()
    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(server.handler))

    read = client.observation_facets_batch_many(stat_vars=["A"], entities=places, needs_dates=True)

    assert server.sizes == [2_647]
    assert list(read["A"]) == places


@pytest.mark.parametrize("late", [False, True], ids=["refused", "past-the-deadline"])
def test_a_failed_part_fails_the_dated_read(late: bool):
    """The third part fails while the other three are answered."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        if "place/1000" in entities:
            if late:
                raise httpx.ReadTimeout("late", request=request)
            return httpx.Response(400)
        return httpx.Response(200, json=_answer(["A"], entities, payload["select"]))

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))

    with pytest.raises(GraphReadError) as failed:
        client.observation_facets_batch(
            ["A"],
            [f"place/{n}" for n in range(2_000)],
            needs_dates=True,
            deadline=time.monotonic() + 5,
        )

    assert isinstance(failed.value, GraphDeadlineExceededError) is late
    assert failed.value.upstream_status == (None if late else 400)


def test_a_refused_part_fails_the_dated_read_before_the_others_answer():
    answered = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        if "place/1000" in entities:
            return httpx.Response(400)
        answered.wait(5)
        return httpx.Response(200, json=_answer(["A"], entities, payload["select"]))

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))
    began = time.monotonic()

    with pytest.raises(GraphReadError) as failed:
        client.observation_facets_batch(
            ["A"], [f"place/{n}" for n in range(2_000)], needs_dates=True
        )
    took = time.monotonic() - began
    answered.set()

    assert (failed.value.upstream_status, took < 4) == (400, True)


def _until_every_request_is_free() -> None:
    """A failed read leaves its other parts running, and each holds a request until it ends."""
    until = time.monotonic() + 5
    while observations._free_requests._count < 16 and time.monotonic() < until:
        time.sleep(0.01)
    assert observations._free_requests._count == 16


@pytest.mark.parametrize(
    ("fault", "faults", "reads"),
    [
        (httpx.RemoteProtocolError("closed"), 1, 2),
        (httpx.RemoteProtocolError("closed"), 2, 2),
        (httpx.ReadTimeout("slow"), 1, 1),
        (429, 1, 1),
        (503, 1, 1),
    ],
    ids=["dropped-once", "dropped-twice", "timeout", "too-many", "unavailable"],
)
def test_a_part_is_read_once_more_only_after_a_dropped_connection(
    fault: httpx.TransportError | int, faults: int, reads: int
):
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        sent.append(entities[0])
        if entities[0] == "place/500" and sent.count("place/500") <= faults:
            if isinstance(fault, int):
                return httpx.Response(fault)
            raise fault
        return httpx.Response(200, json=_answer(["A"], entities, payload["select"]))

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler), max_attempts=1)
    places = [f"place/{n}" for n in range(2_000)]

    if reads == faults:
        with pytest.raises(GraphReadError):
            client.observation_facets_batch(["A"], places, needs_dates=True)
    else:
        read = client.observation_facets_batch(["A"], places, needs_dates=True)
        assert list(read["A"]) == places
    _until_every_request_is_free()
    assert Counter(sent) == {"place/0": 1, "place/500": reads, "place/1000": 1, "place/1500": 1}


def test_a_part_that_cannot_start_gives_back_its_requests(monkeypatch):
    _until_every_request_is_free()
    started = iter([True, False])
    submit = observations.submit_with_context

    def failing(*args):
        if not next(started):
            raise RuntimeError("can't start new thread")
        return submit(*args)

    monkeypatch.setattr(observations, "submit_with_context", failing)
    client = GraphClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(lambda _request: httpx.Response(400)),
    )

    with pytest.raises(RuntimeError):
        client.observation_facets_batch(
            ["A"], [f"place/{n}" for n in range(2_000)], needs_dates=True
        )

    _until_every_request_is_free()


def test_a_read_goes_whole_while_sixteen_requests_of_cut_reads_are_in_flight():
    """Four cut reads take every free request. The next read is one request, sent at once, and is
    cut again when the four have ended, one of them by a failure."""
    _until_every_request_is_free()
    lock = threading.Lock()
    sizes: list[int] = []
    full, release = threading.Event(), threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        entities = payload["entity"]["dcids"]
        with lock:
            sizes.append(len(entities))
            if len(sizes) == 16:
                full.set()
        if len(entities) == 500:
            assert release.wait(5)
        if "refused/0" in entities:
            return httpx.Response(400)
        return httpx.Response(200, json=_answer(["A"], entities, payload["select"]))

    client = GraphClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))

    def read(prefix: str = "place") -> dict:
        places = [f"{prefix}/{n}" for n in range(2_000)]
        return client.observation_facets_batch(["A"], places, needs_dates=True)

    with ThreadPoolExecutor(max_workers=4) as callers:
        filling = [callers.submit(read, prefix) for prefix in ("a", "b", "c", "refused")]
        assert full.wait(5)
        assert len(read()["A"]) == 2_000
        assert sizes == [500] * 16 + [2_000]
        release.set()
        assert isinstance(filling.pop().exception(), GraphReadError)
        assert all(len(each.result()["A"]) == 2_000 for each in filling)

    _until_every_request_is_free()
    read("later")
    assert sizes[17:] == [500] * 4
