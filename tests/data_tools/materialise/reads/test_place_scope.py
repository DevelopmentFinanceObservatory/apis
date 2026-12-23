"""The default place scope Search and the datasets mint share (`dfo_data_tools.materialise.reads.place_scope`): every
place a StatVar's availability lists that the graph knows, settled once per graph generation,
else its countries with data.

Each branch of the rule runs against fakes whose reads the test releases, so no assertion depends
on how long a read takes: the request's wait (`EVERY_PLACE_SECONDS`) is as long as a read may run
(`SETTLE_DEADLINE_SECONDS`) unless a test sets it to zero to cut a read, and background reads are
drained before the memo is checked."""

from __future__ import annotations

import contextvars
import json
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext

import httpx
import pytest

from dfo_apis.search.retrieval.clients import sdmx as sdmx_clients
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.presence import note_presence
from dfo_data_tools.datacommons.sdmx.client import (
    SdmxClient,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxHttpError,
    SdmxTransportError,
)
from dfo_data_tools.datacommons.sdmx.query import (
    EntityFilter,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.materialise.reads.default_presence import (
    MAX_EVERY_PLACE,
    MAX_EVERY_PLACE_BYTES,
    SETTLE_DEADLINE_SECONDS,
    default_place_scope,
    read_default_presence,
)
from dfo_data_tools.materialise.reads.place_scope import (
    AVAILABILITY_WORKERS,
    NO_DEFAULT_SCOPE,
    SETTLE_SECONDS,
    AvailabilityReader,
    DefaultPlaceScope,
    DefaultPresence,
    DefaultScopeUnknownError,
    PlaceScopeDeadlineError,
    PlaceScopeReadError,
    SeriesList,
    clear_memo,
    is_worldwide,
    memo_stats,
    scope_of_places,
    scope_places,
    use_passed_caps,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.data_tools.materialise._scope_availability import ScopeAvailability

_KEN, _TGO, _UGA = "country/KEN", "country/TGO", "country/UGA"
_NAIROBI, _AFRICA = "wikidataId/Q3870", "africa"
_COUNTRIES = (_UGA, _KEN, _TGO)
_UN_VARIABLE = "undata/who/MORT_U5_RATE"
_QUEUE_BOUND = default_presence.MAX_QUEUED_SETTLES
_CALLER: contextvars.ContextVar[str | None] = contextvars.ContextVar("caller", default=None)


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch) -> Iterator[None]:
    # A request waits for its read to end, so a read slowed past the production window by a
    # loaded machine still answers. A test that cuts a read sets the window to zero.
    monkeypatch.setattr(
        default_presence,
        "EVERY_PLACE_SECONDS",
        SETTLE_DEADLINE_SECONDS,
    )
    _drain()
    clear_memo()
    yield
    _drain()
    clear_memo()


def _drain() -> None:
    """Wait for every availability read in flight, including those a read queued. A flight
    leaves `_flights` before it resolves, so a finished flight still listed is a leak."""
    deadline = time.monotonic() + 10
    while flights := list(place_scope.flights.values()):
        pending = [flight for flight in flights if not flight.done()]
        assert pending, f"finished flights left in _flights: {flights}"
        assert time.monotonic() < deadline, "availability reads in flight never ended"
        wait(pending, timeout=1)


class _Availability:
    """Answers each unfiltered read with the places `data` lists for the StatVar, raising
    `SdmxCapExceededError` past `max_values`. A StatVar in `errors` raises its error; one in
    `blocked` waits for its event first. `source` names its backend. `reads` records each
    read's StatVars and keywords."""

    def __init__(
        self,
        *,
        data: Collection[tuple[str, str]] = (),
        errors: Mapping[str, Exception] | None = None,
        blocked: Mapping[str, threading.Event] | None = None,
        source: str = "fake-availability",
    ) -> None:
        self._source = source
        self._data = tuple(data)
        self._errors = dict(errors or {})
        self._blocked = dict(blocked or {})
        self._lock = threading.Lock()
        self.reads: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def source_key(self) -> str:
        return self._source

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]:
        assert component == "observationAbout"
        assert filters is None
        with self._lock:
            self.reads.append(
                (
                    tuple(variables),
                    {
                        "max_values": max_values,
                        "max_bytes": max_bytes,
                        "deadline": deadline,
                        "read_seconds": read_seconds,
                    },
                )
            )
        (stat_var,) = variables
        if (event := self._blocked.get(stat_var)) is not None:
            assert event.wait(timeout=30)
        if (error := self._errors.get(stat_var)) is not None:
            raise error
        places = [place for sv, place in self._data if sv == stat_var]
        if max_values is not None and len(places) > max_values:
            raise SdmxCapExceededError(
                "too many places", cap_kind="values", cap=max_values, observed=len(places)
            )
        return places

    def read_stat_vars(self) -> list[str]:
        with self._lock:
            return [sv for variables, _ in self.reads for sv in variables]


class _Graph:
    """`admitted` holds the `(StatVar, place)` pairs the countries fallback finds admitted data at,
    and `countries` Earth's countries. `nodes` names the places the graph holds a node for, every
    place by default. `node_error` makes the node check raise it, and each read kind in `expire`
    waits out its deadline and raises `GraphDeadlineExceededError`. `source` names its backend.
    `reads` records each read's kind: `"countries"`, `"presence"` with its StatVars, or `"nodes"`
    with its places. `deadlines` records the deadline each countries-fallback read receives."""

    def __init__(
        self,
        *,
        admitted: Collection[tuple[str, str]] = (),
        countries: Sequence[str] = _COUNTRIES,
        nodes: Collection[str] | None = None,
        node_error: Exception | None = None,
        un_availability: AvailabilityReader | None = None,
        generation: FakeGeneration | None = None,
        expire: Collection[str] = (),
        source: str = "fake-graph",
    ) -> None:
        self._source = source
        self._admitted = frozenset(admitted)
        self._countries = list(countries)
        self._nodes = None if nodes is None else frozenset(nodes)
        self.node_error = node_error
        self._un_availability = un_availability
        self.generation = generation if generation is not None else FakeGeneration(token="r1")
        self.reads: list[tuple[str, tuple[str, ...]]] = []
        self._expire = frozenset(expire)
        self.deadlines: dict[str, float | None] = {}

    def _fallback_read(self, kind: str, deadline: float | None) -> None:
        self.deadlines[kind] = deadline
        if kind in self._expire:
            assert deadline is not None
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise GraphDeadlineExceededError(f"the {kind} read ran past its deadline")

    def source_key(self) -> str:
        return self._source

    def generation_stamp(self) -> GenerationStamp:
        return self.generation.stamp()

    def un_availability(self) -> AvailabilityReader | None:
        return self._un_availability

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> Mapping[str, Mapping[str, tuple[str, ...]] | None]:
        assert tuple(properties) == ("typeOf",)
        self.reads.append(("nodes", tuple(dcids)))
        if self.node_error is not None:
            raise self.node_error
        return {
            dcid: {"typeOf": ("Place",)} if self._nodes is None or dcid in self._nodes else None
            for dcid in dcids
        }

    def child_places_batch(
        self, parent_dcids: list[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        assert (parent_dcids, child_type) == (["Earth"], "Country")
        self.reads.append(("countries", ()))
        self._fallback_read("countries", deadline)
        return {"Earth": list(self._countries)}

    def entities_with_data_by_variable(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        assert entity_dcids == [*self._countries, "Earth"]
        self.reads.append(("presence", tuple(variable_dcids)))
        self._fallback_read("presence", deadline)
        return {
            sv: [entity for entity in entity_dcids if (sv, entity) in self._admitted]
            for sv in variable_dcids
        }

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.reads]


_EVERY = [("A", _TGO), ("A", "Earth"), ("A", _AFRICA), ("A", _NAIROBI), ("A", _KEN)]
_ADMITTED = [("A", _KEN), ("A", "Earth"), ("D", _UGA), ("D", _KEN), ("W", "Earth")]


def _countries_of_d() -> DefaultPlaceScope:
    return DefaultPlaceScope(places=(_KEN, _UGA), every_place=False)


def _fell_back_events(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    """The fields of each `FELL_BACK_EVENT` line."""
    return [
        fields
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event")
        == place_scope.FELL_BACK_EVENT
    ]


def _fallback_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[object, object]]:
    """The StatVar and outcome of each countries fallback an availability read logged."""
    return [
        (record.args[0], record.args[1])
        for record in caplog.records
        if record.name == place_scope.__name__
        and record.levelname == "WARNING"
        and isinstance(record.args, tuple)
    ]


# -- every place --


def test_the_scope_is_every_place_availability_lists_by_dcid_with_earth_last():
    availability, graph = _Availability(data=_EVERY), _Graph()
    submitted = time.monotonic()

    presence = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["A"]
    )

    returned = time.monotonic()
    assert presence.scope("A") == DefaultPlaceScope(
        places=(_AFRICA, _KEN, _TGO, _NAIROBI, "Earth"), every_place=True
    )
    assert presence.unsettled == frozenset()
    assert presence.cold_reads == 1
    # No countries read: nothing fell back.
    assert presence.countries == ()
    assert graph.reads == [("nodes", (_AFRICA, _KEN, _TGO, _NAIROBI, "Earth"))]
    ((variables, keywords),) = availability.reads
    deadline = keywords.pop("deadline")
    assert variables == ("A",)
    assert keywords == {
        "max_values": MAX_EVERY_PLACE,
        "max_bytes": MAX_EVERY_PLACE_BYTES,
        "read_seconds": SETTLE_SECONDS,
    }
    # The read's absolute bound runs from its submission, inside the request.
    assert isinstance(deadline, float)
    assert submitted + SETTLE_DEADLINE_SECONDS <= deadline <= returned + SETTLE_DEADLINE_SECONDS


def test_one_node_check_covers_every_list_and_drops_places_the_graph_does_not_know():
    availability = _Availability(
        data=[*_EVERY, ("B", "country/SouthAfrica"), ("B", "country/ZAF"), ("B", _KEN)]
    )
    graph = _Graph(nodes={_AFRICA, _KEN, _TGO, "country/ZAF", "Earth"})

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["A", "B"], consulted=["A", "B"]
    )

    assert presence.scope("A").places == (_AFRICA, _KEN, _TGO, "Earth")
    assert presence.scope("B").places == (_KEN, "country/ZAF")
    assert graph.kinds() == ["nodes"]
    assert sorted(graph.reads[0][1]) == sorted(
        {_AFRICA, _KEN, _TGO, _NAIROBI, "Earth", "country/SouthAfrica", "country/ZAF"}
    )


def test_a_stat_var_availability_lists_nowhere_has_an_empty_every_place_scope():
    availability, graph = _Availability(), _Graph()

    scope = default_place_scope("X", graph=graph, availability=availability)

    assert scope == NO_DEFAULT_SCOPE
    assert graph.reads == []


# -- the memo --


def test_a_settled_scope_is_read_once_per_generation():
    availability, graph = _Availability(data=_EVERY), _Graph()
    first = read_default_presence(
        graph=graph, availability=availability, stat_vars=["A"], consulted=["A"]
    )

    again = read_default_presence(
        graph=graph, availability=availability, stat_vars=["A"], consulted=["A"]
    )

    assert again.scopes == first.scopes
    assert again.cold_reads == 0
    assert availability.read_stat_vars() == ["A"]
    assert graph.kinds() == ["nodes"]


def test_the_memo_is_shared_by_every_graph_client_on_one_generation():
    availability = _Availability(data=_EVERY)
    read_default_presence(
        graph=_Graph(), availability=availability, stat_vars=["A"], consulted=["A"]
    )

    other = _Graph()
    read_default_presence(graph=other, availability=availability, stat_vars=["A"], consulted=["A"])

    assert availability.read_stat_vars() == ["A"]
    assert other.reads == []


@pytest.mark.parametrize(
    ("availability_source", "graph_source", "shared"),
    [
        pytest.param("mixer-a", "graph-a", True, id="same-backends"),
        pytest.param("mixer-b", "graph-a", False, id="other-availability"),
        pytest.param("mixer-a", "graph-b", False, id="other-graph"),
    ],
)
def test_the_memo_is_shared_only_by_readers_of_the_same_backends(
    availability_source: str, graph_source: str, shared: bool
):
    read_default_presence(
        graph=_Graph(source="graph-a"),
        availability=_Availability(data=[("A", _KEN)], source="mixer-a"),
        stat_vars=["A"],
        consulted=["A"],
    )
    availability = _Availability(data=[("A", _UGA)], source=availability_source)

    scope = default_place_scope("A", graph=_Graph(source=graph_source), availability=availability)

    assert scope.places == ((_KEN,) if shared else (_UGA,))
    assert availability.read_stat_vars() == ([] if shared else ["A"])


def test_a_source_scope_reads_and_memoises_apart_from_the_unscoped_request():
    """The countries fallback counts admitted facets, which a source scope narrows, so a
    fallback memoised under one scope never answers a request under another."""
    availability = _Availability(errors={"D": SdmxHttpError("server error", upstream_status=500)})
    graph = _Graph(admitted=_ADMITTED)
    with bound_catalogue(current_catalogue().scoped(frozenset({"provenance/X"}))):
        read_default_presence(
            graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
        )

    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])

    assert availability.read_stat_vars() == ["D", "D"]


def test_a_unit_hold_is_lifted_for_the_scope_read_and_shares_its_memo():
    """A Datasets mint reads a default scope with no unit hold, so a Search read under one
    (`dfo_data_tools.indexes.binding.catalogue.unit_held_reads`) counts every unit too: the countries fallback reads
    with the hold lifted, and the scope it memoises answers the unheld request."""
    from dfo_data_tools.indexes.binding.catalogue import current_unit_hold, unit_held_reads
    from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitRefHold

    holds = []

    class _Recording(_Graph):
        def entities_with_data_by_variable(self, *args, **kwargs):
            holds.append(current_unit_hold())
            return super().entities_with_data_by_variable(*args, **kwargs)

    availability = _Availability(errors={"D": SdmxHttpError("server error", upstream_status=500)})
    graph = _Recording(admitted=_ADMITTED)
    hold = UnitRefHold(units=frozenset({"CurrencyUSD"}), stat_vars=frozenset({"D"}))
    with unit_held_reads(hold):
        held = read_default_presence(
            graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
        )
    unheld = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert holds == [None]
    assert held.scope("D") == unheld.scope("D") == _countries_of_d()
    assert availability.read_stat_vars() == ["D"]


def test_a_generation_change_clears_the_memo_and_reads_the_scope_again():
    availability, graph = _Availability(data=_EVERY), _Graph()
    graph.generation.register("default_place_scope", stats=memo_stats, clear=clear_memo)
    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    assert memo_stats()["entries"] == 1

    graph.generation.advance("r2")

    assert memo_stats()["entries"] == 0
    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    assert availability.read_stat_vars() == ["A", "A"]


def test_a_new_stamp_misses_the_memo_without_a_clear():
    availability = _Availability(data=_EVERY)
    read_default_presence(
        graph=_Graph(), availability=availability, stat_vars=["A"], consulted=["A"]
    )

    read_default_presence(
        graph=_Graph(generation=FakeGeneration(token="r2")),
        availability=availability,
        stat_vars=["A"],
        consulted=["A"],
    )

    assert availability.read_stat_vars() == ["A", "A"]


# -- the countries fallback --


@pytest.mark.parametrize(
    ("error", "logged"),
    [
        (
            SdmxCapExceededError("values", cap_kind="values", cap=MAX_EVERY_PLACE, observed=9_000),
            "over cap",
        ),
        (
            SdmxCapExceededError(
                "bytes", cap_kind="bytes", cap=MAX_EVERY_PLACE_BYTES, observed=1, list_open=True
            ),
            "over cap",
        ),
        (
            SdmxCapExceededError("bytes", cap_kind="bytes", cap=MAX_EVERY_PLACE_BYTES, observed=1),
            "definite",
        ),
        (SdmxHttpError("server error", upstream_status=500), "definite"),
    ],
    ids=["value-cap", "byte-cap", "byte-cap-no-list", "http-500"],
)
def test_a_cap_or_server_error_falls_back_to_countries_and_is_memoised(error, logged, caplog):
    availability = _Availability(errors={"D": error})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert _fallback_logs(caplog) == [("D", logged)]

    assert presence.scope("D") == _countries_of_d()
    assert presence.countries == _COUNTRIES
    assert presence.unsettled == frozenset()
    assert graph.reads == [("countries", ()), ("presence", ("D",))]

    again = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert again.scope("D") == _countries_of_d()
    assert availability.read_stat_vars() == ["D"]
    assert graph.kinds() == ["countries", "presence"]


def test_the_value_cap_is_counted_on_the_list():
    availability = _Availability(data=[("D", f"geoId/{n:05}") for n in range(MAX_EVERY_PLACE + 1)])

    scope = default_place_scope("D", graph=_Graph(admitted=_ADMITTED), availability=availability)

    assert scope == _countries_of_d()


@pytest.mark.parametrize(
    "error",
    [
        SdmxHttpError("bad gateway", upstream_status=502),
        SdmxHttpError("unavailable", upstream_status=503),
        SdmxHttpError("gateway timeout", upstream_status=504),
        TimeoutError("past the settle bound"),
    ],
    ids=["502", "503", "504", "settle-bound"],
)
def test_a_gateway_status_or_the_settle_bound_falls_back_for_the_request_only(error, caplog):
    availability = _Availability(errors={"D": error})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert _fallback_logs(caplog) == [("D", "transient")]

    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])

    assert availability.read_stat_vars() == ["D", "D"]
    assert graph.kinds() == ["countries", "presence", "countries", "presence"]


def test_stat_vars_falling_back_together_share_one_presence_read():
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)
    availability = _Availability(errors={"D": cap, "W": cap, "X": cap})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D", "W", "X"], consulted=["D", "W", "X"]
    )

    assert presence.scope("D") == _countries_of_d()
    # Earth alone when no country holds admitted data, else nothing.
    assert presence.scope("W") == DefaultPlaceScope(places=("Earth",), every_place=False)
    assert is_worldwide(presence.scope("W").places)
    assert presence.scope("X") == DefaultPlaceScope(places=(), every_place=False)
    assert graph.reads == [("countries", ()), ("presence", ("D", "W", "X"))]


def test_a_known_presence_lends_its_countries_to_the_fallback():
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)
    availability = _Availability(errors={"D": cap})
    graph = _Graph(admitted=_ADMITTED)
    known = DefaultPresence(countries=_COUNTRIES, scopes={})

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"], known=known
    )

    assert presence.scope("D") == _countries_of_d()
    assert graph.kinds() == ["presence"]


def test_an_earth_listing_naming_no_country_refuses():
    """Earth holds every country, so a listing naming none failed. Taken as "no country", it
    would leave Earth's worldwide total in place of every country's data."""
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)
    graph = _Graph(admitted=_ADMITTED, countries=())

    with pytest.raises(DefaultScopeUnknownError, match="'Earth' named no 'Country'"):
        read_default_presence(
            graph=graph,
            availability=_Availability(errors={"D": cap}),
            stat_vars=["D"],
            consulted=["D"],
        )

    assert graph.kinds() == ["countries"]


_READ_ERRORS = pytest.mark.parametrize(
    ("error", "status"),
    [
        (SdmxHttpError("bad query", upstream_status=400), 400),
        (SdmxTransportError("connection reset"), None),
        (ValueError("malformed body"), None),
    ],
    ids=["http-400", "transport", "malformed"],
)


@_READ_ERRORS
@pytest.mark.parametrize(
    "reading",
    [
        {"stat_vars": [], "consulted": ["A"]},
        {"stat_vars": ["A"], "consulted": [], "settle": True},
    ],
    ids=["consulted", "settling"],
)
def test_any_other_availability_error_raises_one_place_scope_read_error(
    error, status, reading, caplog
):
    """Reads are single-flight across doors, so the error a joiner gets carries no reader's
    own type: each door refuses `PlaceScopeReadError`, a `GraphReadError`. It raises for a
    StatVar the call consults, and for any StatVar a settling call reads."""
    availability = _Availability(errors={"A": error})

    with pytest.raises(PlaceScopeReadError) as raised:
        read_default_presence(graph=_Graph(), availability=availability, **reading)

    assert isinstance(raised.value, GraphReadError)
    assert raised.value.upstream_status == status
    assert raised.value.__cause__ is error
    assert memo_stats()["entries"] == 0
    (record,) = [r for r in caplog.records if r.name == place_scope.__name__]
    assert (record.levelname, record.args[0]) == ("WARNING", "A")


@_READ_ERRORS
def test_a_probe_whose_availability_read_fails_takes_its_countries(error, status, caplog):
    """A non-settling call probes `A`, whose read fails. The call answers, `A` takes its
    countries for the request, and the failed read logs its one warning."""
    availability = _Availability(errors={"A": error})

    presence = read_default_presence(
        consulted=(), graph=_Graph(admitted=_ADMITTED), availability=availability, stat_vars=["A"]
    )

    assert presence.scope("A") == DefaultPlaceScope(places=(_KEN,), every_place=False)
    assert presence.unsettled == {"A"}
    assert memo_stats()["entries"] == 0
    (record,) = [r for r in caplog.records if r.name == place_scope.__name__]
    assert (record.levelname, record.args[0]) == ("WARNING", "A")


@pytest.mark.parametrize(
    "error", [TypeError("bad argument"), AssertionError("broken invariant")], ids=["type", "assert"]
)
def test_a_defect_in_the_availability_read_propagates_as_itself(error):
    availability = _Availability(errors={"A": error})

    with pytest.raises(type(error)) as raised:
        read_default_presence(
            graph=_Graph(), availability=availability, stat_vars=["A"], consulted=["A"]
        )

    assert raised.value is error
    assert memo_stats()["entries"] == 0


def test_a_server_error_through_the_sdmx_client_is_memoised():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, json={"message": "internal"})

    client = SdmxClient(
        base_url="https://sdmx.example.org/core/api", transport=httpx.MockTransport(handler)
    )
    graph = _Graph(admitted=_ADMITTED)

    assert default_place_scope("D", graph=graph, availability=client) == _countries_of_d()
    sent = len(requests)
    assert default_place_scope("D", graph=graph, availability=client) == _countries_of_d()

    assert sent >= 1
    assert len(requests) == sent
    assert requests[0].url.params["c[variableMeasured]"] == "D"


@pytest.mark.parametrize(
    ("second_root", "shared"),
    [
        pytest.param("https://a.example.org/core/api", True, id="same-root"),
        pytest.param("https://b.example.org/core/api", False, id="other-root"),
    ],
)
def test_sdmx_clients_share_a_scope_only_on_the_same_api_root(second_root: str, shared: bool):
    def client(root: str, availability: ScopeAvailability) -> SdmxClient:
        transport = httpx.MockTransport(lambda request: availability.respond(request))
        return SdmxClient(base_url=root, transport=transport)

    graph = _Graph()
    default_place_scope(
        "A",
        graph=graph,
        availability=client(
            "https://a.example.org/core/api", ScopeAvailability(data=[("A", _KEN)])
        ),
    )
    second = ScopeAvailability(data=[("A", _UGA)])

    scope = default_place_scope("A", graph=graph, availability=client(second_root, second))

    assert scope.places == ((_KEN,) if shared else (_UGA,))
    assert second.reads == ([] if shared else [("A",)])


# -- the store of passed caps --


class _PassedCaps:
    """A store holding `rows`. `asked` is each lookup."""

    def __init__(self, *rows: SeriesList) -> None:
        self.rows = set(rows)
        self.asked: list[set[SeriesList]] = []

    def listed(self, series: Collection[SeriesList]) -> set[SeriesList]:
        self.asked.append(set(series))
        return self.rows & set(series)

    def record(self, series: SeriesList) -> None:
        self.rows.add(series)


_D_LIST = SeriesList("D", "fake-availability")


def test_a_listed_series_takes_the_scope_of_a_known_passed_cap_without_a_read():
    cap = SdmxCapExceededError("values", cap_kind="values", cap=MAX_EVERY_PLACE, observed=9_000)
    graph = _Graph(admitted=_ADMITTED)
    read = _Availability(errors={"D": cap})
    default_place_scope("D", graph=graph, availability=read)
    known = default_place_scope("D", graph=graph, availability=read)
    clear_memo()

    store = _PassedCaps(_D_LIST)
    unread = _Availability(data=_EVERY)
    with use_passed_caps(store):
        presence, again = (
            read_default_presence(
                graph=graph, availability=unread, stat_vars=["A", "D"], consulted=["A", "D"]
            )
            for _ in range(2)
        )

    assert presence.scope("D") == known == _countries_of_d()
    assert presence.scope("D").settled
    assert presence.unsettled == frozenset()
    assert unread.read_stat_vars() == ["A"]
    # One lookup covers the call, and the memo answers the next call.
    assert store.asked == [{SeriesList("A", "fake-availability"), _D_LIST}]
    assert again.scopes == presence.scopes


def test_a_row_another_process_added_is_found_at_the_next_need():
    store = _PassedCaps()
    availability = _Availability(data=_EVERY)
    graph = _Graph(admitted=_ADMITTED)
    with use_passed_caps(store):
        default_place_scope("A", graph=graph, availability=availability)
        store.rows.add(_D_LIST)
        scope = default_place_scope("D", graph=graph, availability=availability)

    assert scope == _countries_of_d()
    assert availability.read_stat_vars() == ["A"]


_LONG = MAX_EVERY_PLACE_BYTES + 1
_STRUCTURE = "application/vnd.sdmx.structure+json;version=2.0.0"
_PLACES = [f"geoId/{n:09}" for n in range(MAX_EVERY_PLACE_BYTES // 16)]


def _sorted_answer(places: Sequence[str]) -> bytes:
    """An answer whose members are in name order and whose places are strings, as the mixer's
    recorded answers are (`sdmx/fixtures/availability_observation_about.json`)."""
    values = {"id": "observationAbout", "include": True, "values": list(places)}
    region = {"include": True, "keyValues": [values]}
    constraint = {"agencyID": "DC", "cubeRegions": [region], "id": "DF_OBS_AVAILABILITY"}
    schema = "https://json.sdmx.org/2.0.0/sdmx-json-structure-schema.json"
    return json.dumps({"$schema": schema, "data": {"dataConstraints": [constraint]}}).encode()


def _long_units_answer() -> bytes:
    """An answer that lists five places and stops in a long list of units."""
    places = {"id": "observationAbout", "include": True, "values": _PLACES[:5]}
    units = {"id": "unit", "include": True, "values": _PLACES}
    region = {"include": True, "keyValues": [places, units]}
    return json.dumps({"data": {"dataConstraints": [{"cubeRegions": [region]}]}}).encode()


def _object_answer(places: Sequence[str]) -> bytes:
    """An answer in the order of the mixer's formatter (`availability_formatter.go`), which
    leads with `meta` and sends each place as an object, without spaces."""
    values = [{"value": place} for place in places]
    region = {
        "include": True,
        "keyValues": [{"id": "observationAbout", "include": True, "values": values}],
    }
    constraint = {"id": "DF_OBS_AVAILABILITY", "agencyID": "DC", "cubeRegions": [region]}
    body = {"meta": {"sender": {"id": "DC"}}, "data": {"dataConstraints": [constraint]}}
    return json.dumps(body, separators=(",", ":")).encode()


def _answer(status: int, content: bytes, content_type: str = _STRUCTURE) -> httpx.Response:
    return httpx.Response(status, content=content, headers={"content-type": content_type})


@pytest.mark.parametrize(
    ("response", "recorded"),
    [
        pytest.param(_answer(200, _sorted_answer(_PLACES)), True, id="long-list-of-strings"),
        pytest.param(_answer(200, _object_answer(_PLACES)), True, id="long-list-of-objects"),
        pytest.param(
            _answer(200, b"<html>" + b"<p>[1, 2]</p>" * _LONG, "text/html"), False, id="html-page"
        ),
        pytest.param(
            _answer(200, _sorted_answer(_PLACES), "text/html"), False, id="a-list-sent-as-html"
        ),
        pytest.param(
            _answer(200, json.dumps({"code": 14, "message": "a, b" * _LONG}).encode()),
            False,
            id="json-error",
        ),
        pytest.param(
            _answer(200, _sorted_answer(_PLACES[:5]) + b" " * _LONG), False, id="short-list-padded"
        ),
        pytest.param(
            _answer(200, _sorted_answer(_PLACES)[:1_000] + b"<p>" * _LONG),
            False,
            id="a-list-that-breaks-off",
        ),
        pytest.param(_answer(200, _long_units_answer()), False, id="another-component-s-list"),
        # Closed as it stands, this body would exhaust the JSON parser's stack.
        pytest.param(_answer(200, b"[1, " * _LONG), False, id="nested-too-deep"),
        pytest.param(httpx.Response(500, json={"message": "internal"}), False, id="http-500"),
        pytest.param(_answer(500, _sorted_answer(_PLACES)), False, id="long-error-body"),
    ],
)
def test_only_a_list_past_the_cap_is_recorded(response: httpx.Response, recorded: bool):
    client = SdmxClient(
        base_url="https://sdmx.example.org/core/api",
        transport=httpx.MockTransport(lambda _: response),
    )
    store = _PassedCaps()
    with use_passed_caps(store):
        scope = default_place_scope("D", graph=_Graph(admitted=_ADMITTED), availability=client)
        # The settle pool runs a write after the read's waiters have their outcome.
        _settle_pool_idle()

    assert scope == _countries_of_d()
    assert store.rows == ({SeriesList("D", client.source_key())} if recorded else set())


def _settle_pool_idle() -> None:
    """Wait until every task the settle pool has is done."""
    barrier = threading.Barrier(place_scope.SETTLE_THREADS)
    wait(
        [default_presence.pool.submit(barrier.wait, 10) for _ in range(place_scope.SETTLE_THREADS)]
    )


# -- the node check --


@pytest.mark.parametrize(
    "error",
    [GraphDeadlineExceededError("node check window"), GraphReadError("down", upstream_status=503)],
    ids=["window", "server-error"],
)
def test_a_node_check_past_its_window_or_failing_falls_back_for_the_request_only(error, caplog):
    availability = _Availability(data=[("D", _KEN), ("D", _AFRICA)])
    graph = _Graph(admitted=_ADMITTED, node_error=error)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    (event,) = _fell_back_events(caplog)
    assert (event["limit"], event["stat_vars"], event["stat_var_ids"]) == ("node_check", 1, ["D"])

    # The list stays memoised, so the next request checks its places again and reads no
    # availability.
    graph.node_error = None
    again = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert again.scope("D") == DefaultPlaceScope(places=(_AFRICA, _KEN), every_place=True)
    assert again.unsettled == frozenset()
    assert availability.read_stat_vars() == ["D"]
    checks = 2 if isinstance(error, GraphDeadlineExceededError) else 1
    assert graph.kinds() == ["nodes"] * checks + ["countries", "presence", "nodes"]


class _HeldExecutor(Executor):
    """Queues each job and runs none, as a pool with every thread busy does."""

    def __init__(self) -> None:
        self.jobs: list[Future[object]] = []

    def submit(self, fn, /, *args, **kwargs):
        future: Future[object] = Future()
        self.jobs.append(future)
        return future


def test_a_probe_check_queued_past_its_window_fails_alone(monkeypatch):
    """The probe check never gets a thread. The call stops waiting for it when the window
    ends and cancels it: `C`, consulted, settles on its own batch, and `P` falls back."""
    monkeypatch.setattr(place_scope, "PLACE_CHECK_SECONDS", 0.2)
    held = _HeldExecutor()
    monkeypatch.setattr(place_scope, "check_pool", held)
    availability = _Availability(data=[("C", _KEN), ("P", _AFRICA)])
    graph = _Graph(admitted=[("P", _KEN)])
    answer: list[DefaultPresence] = []

    def call() -> None:
        answer.append(
            read_default_presence(
                graph=graph, availability=availability, stat_vars=["P"], consulted=["C"]
            )
        )

    caller = threading.Thread(target=call)
    caller.start()
    caller.join(timeout=5)

    assert not caller.is_alive()
    (presence,) = answer
    assert presence.scope("C") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.unsettled == {"P"}
    assert [places for kind, places in graph.reads if kind == "nodes"] == [(_KEN,)]
    assert [job.cancelled() for job in held.jobs] == [True]


def test_a_node_check_starting_past_its_window_reads_nothing():
    graph = _Graph()
    key = place_scope.ChecksKey(graph.generation_stamp().key, graph.source_key())

    known = place_scope.graph_places(
        {"P": [_AFRICA]},
        graph=graph,
        key=key,
        deadline=None,
        window=time.monotonic() - 1,
        consulted=False,
    )

    assert known is None
    assert graph.reads == []


def test_a_consulted_check_reads_a_place_another_calls_probe_check_is_reading(monkeypatch):
    """Another call's probe check holds Kenya's node read and never ends. A consulted check
    of Kenya reads it itself, and `C` settles."""
    monkeypatch.setattr(place_scope, "PLACE_CHECK_SECONDS", 0.5)
    availability = _Availability(data=[("C", _KEN)])
    graph = _Graph()
    key = place_scope.ChecksKey(graph.generation_stamp().key, graph.source_key())
    _held, _waiting, unread = place_scope.claim_places(key, [_KEN], consulted=False)
    assert unread is not None

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=[], consulted=["C"]
    )

    assert presence.scope("C") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.unsettled == frozenset()
    assert [places for kind, places in graph.reads if kind == "nodes"] == [(_KEN,)]
    unread[1].set_result(frozenset())


def test_a_probe_left_unsettled_is_read_again_when_a_later_call_consults_it(monkeypatch):
    """`D`'s read outlasts the first call's window, so `D` is a countries fallback there. A
    later call that consults `D` reads it again, from the memo its read settled, and holds
    it settled."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)
    first = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )
    release.set()
    _drain()

    later = read_default_presence(
        graph=graph, availability=availability, stat_vars=[], consulted=["D"], known=first
    )

    assert first.unsettled == {"D"}
    assert later.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert later.unsettled == frozenset()
    assert availability.read_stat_vars() == ["D"]


@pytest.mark.parametrize(
    ("error", "warm"),
    [
        (GraphReadError("down", upstream_status=503), False),
        (GraphReadError("bad", upstream_status=400), False),
        (GraphReadError("bad", upstream_status=400), True),
    ],
    ids=["server-error", "client-error", "client-error-probes-only"],
)
def test_a_failing_probe_node_check_leaves_the_consulted_stat_vars_settled(error, warm):
    """`C` is consulted and lists Kenya; `P` is probed and lists Africa, whose node read fails.
    Kenya is checked in its own batch, so only `P` falls back, whatever the probe's error.
    With `C` read by an earlier call, the call checks `P`'s list alone, and falls back the
    same way."""

    class _FailingAfrica(_Graph):
        def node_arcs_many(self, dcids, *, properties, deadline=None):
            result = super().node_arcs_many(dcids, properties=properties, deadline=deadline)
            if _AFRICA in dcids:
                raise error
            return result

    availability = _Availability(data=[("C", _KEN), ("P", _AFRICA)])
    graph = _FailingAfrica(admitted=[("P", _KEN)])
    if warm:
        read_default_presence(graph=graph, availability=availability, stat_vars=[], consulted=["C"])

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["P"], consulted=["C"]
    )

    assert presence.scope("C") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.unsettled == {"P"}
    assert sorted(places for kind, places in graph.reads if kind == "nodes") == [
        (_AFRICA,),
        (_KEN,),
    ]


class _FailingAfricaNodes(_Graph):
    """A graph whose node read of any batch holding Africa raises `error`."""

    def __init__(self, error: Exception, **kwargs) -> None:
        super().__init__(**kwargs)
        self._africa_error = error

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        result = super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        if _AFRICA in dcids:
            raise self._africa_error
        return result


@pytest.mark.parametrize(
    ("error", "warm", "settle"),
    [
        (GraphReadError("bad", upstream_status=400), False, True),
        (RuntimeError("defect"), False, False),
        (RuntimeError("defect"), True, False),
    ],
    ids=["settling-client-error", "defect", "defect-probes-only"],
)
def test_a_probe_node_check_error_the_call_does_not_tolerate_propagates(error, warm, settle):
    """`C` is consulted and lists Kenya; `P` is probed and lists Africa, whose node read
    raises. A settling call tolerates no probe check failure, and no call tolerates a defect,
    whether the probe batch runs beside the consulted batch or alone."""
    availability = _Availability(data=[("C", _KEN), ("P", _AFRICA)])
    graph = _FailingAfricaNodes(error, admitted=[("P", _KEN)])
    if warm:
        read_default_presence(graph=graph, availability=availability, stat_vars=[], consulted=["C"])

    with pytest.raises(type(error)):
        read_default_presence(
            graph=graph, availability=availability, stat_vars=["P"], consulted=["C"], settle=settle
        )


def test_the_consulted_and_probe_node_checks_run_at_once_and_read_a_shared_place_once():
    """Each node read waits at a barrier for the other, so the call finishes only when the
    two batches run at once. Kenya, which both `C` and `P` list, is read by the consulted
    batch alone, and `P` takes its answer from there."""
    both = threading.Barrier(2, timeout=5)

    class _MeetingGraph(_Graph):
        def node_arcs_many(self, dcids, *, properties, deadline=None):
            both.wait()
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)

    availability = _Availability(data=[("C", _KEN), ("P", _KEN), ("P", _AFRICA)])
    graph = _MeetingGraph()

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["P"], consulted=["C"]
    )

    assert presence.scope("C") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.scope("P") == DefaultPlaceScope(places=(_AFRICA, _KEN), every_place=True)
    assert presence.unsettled == frozenset()
    assert sorted(places for kind, places in graph.reads if kind == "nodes") == [
        (_AFRICA,),
        (_KEN,),
    ]


def test_a_node_check_failing_on_the_client_side_propagates():
    graph = _Graph(node_error=GraphReadError("bad request", upstream_status=400))

    with pytest.raises(GraphReadError, match="bad request"):
        read_default_presence(
            graph=graph, availability=_Availability(data=_EVERY), stat_vars=["A"], consulted=["A"]
        )


def test_a_later_check_reads_only_the_places_no_earlier_check_answered():
    """A place's answer, held or not, is memoised, so a variable whose list overlaps an earlier
    one's reads only its new places."""
    availability = _Availability(data=[*_EVERY, ("B", _KEN), ("B", _NAIROBI), ("B", "country/ZAF")])
    graph = _Graph(nodes={_AFRICA, _KEN, _TGO, "country/ZAF", "Earth"})

    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    later = read_default_presence(
        graph=graph, availability=availability, stat_vars=["B"], consulted=["B"]
    )

    assert later.scope("B").places == (_KEN, "country/ZAF")
    assert [places for kind, places in graph.reads if kind == "nodes"][1:] == [("country/ZAF",)]


class _ChunkedGraph(_Graph):
    """Reads nodes through a `GraphClient` that asks for two places a request. Each request
    holding a place in `failing` fails once every other batch request has been answered."""

    def __init__(
        self, *, failing: Collection[str], batches: int, null_node: bool = False, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.failing = set(failing)
        self._null_node = null_node
        self.requests: list[tuple[str, ...]] = []
        self._answered = threading.Semaphore(0)
        self._batches = batches
        self._client = GraphClient(
            base_url="https://graph.invalid",
            transport=httpx.MockTransport(self._answer),
            max_attempts=1,
            node_arc_chunk_size=2,
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        self.requests.append(tuple(nodes))
        if self.failing.intersection(nodes):
            for _ in range(self._batches - 1):
                assert self._answered.acquire(timeout=5)
            if self._null_node:
                return httpx.Response(200, json={"data": dict.fromkeys(nodes)})
            return httpx.Response(503)
        self._answered.release()
        arcs = {"typeOf": {"nodes": [{"dcid": "Place"}]}}
        known = self._nodes
        return httpx.Response(
            200,
            json={
                "data": {n: {"arcs": arcs} if known is None or n in known else {} for n in nodes}
            },
        )

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        return self._client.node_arcs_many(dcids, properties=properties, deadline=deadline)


@pytest.mark.parametrize("null_node", [False, True], ids=["refused", "null-node"])
def test_a_failed_check_keeps_the_answers_of_the_requests_that_finished(null_node):
    """The second of three requests fails. One the graph refuses leaves the call the countries,
    and one it answers with a null node refuses the call. Either way the next call asks for the
    places of that request, and for the place the graph answered with no arcs beside others,
    which the failure left unconfirmed. Neither was remembered as absent."""
    places = [f"place/{n}" for n in range(6)]
    graph = _ChunkedGraph(
        failing={"place/2"}, batches=3, null_node=null_node, nodes=set(places) - {"place/5"}
    )
    availability = _Availability(data=[("A", place) for place in places])

    if null_node:
        with pytest.raises(GraphReadError):
            read_default_presence(
                graph=graph, availability=availability, stat_vars=[], consulted=["A"]
            )
    else:
        first = read_default_presence(
            graph=graph, availability=availability, stat_vars=[], consulted=["A"]
        )
        assert first.unsettled == {"A"}
    graph.failing.clear()
    graph.requests.clear()
    second = read_default_presence(
        graph=graph, availability=availability, stat_vars=[], consulted=["A"]
    )

    assert second.unsettled == frozenset()
    assert second.scope("A").places == tuple(places[:5])
    assert {place for request in graph.requests for place in request} == {
        "place/2",
        "place/3",
        "place/5",
    }


class _LateNodesGraph(_Graph):
    """Its first `late_checks` node checks answer every place but `_AFRICA`, whose request runs
    past the window."""

    def __init__(self, *, late_checks: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._late_checks = late_checks

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        arcs = super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        if self._late_checks:
            self._late_checks -= 1
            note_presence([dcid for dcid in dcids if dcid != _AFRICA], held=True)
            raise GraphDeadlineExceededError("node check window")
        return arcs

    def checks(self) -> list[set[str]]:
        return [set(places) for kind, places in self.reads if kind == "nodes"]


_ROOM = place_scope.PLACE_CHECK_SECONDS + place_scope.CHECK_AGAIN_RESERVE_SECONDS


@pytest.mark.parametrize("settle", [False, True], ids=["search", "mint"])
@pytest.mark.parametrize("remaining", [None, _ROOM + 30], ids=["no-deadline", "time-left"])
def test_a_consulted_check_past_its_window_reads_the_places_left_once_more(settle, remaining):
    graph = _LateNodesGraph(late_checks=1, admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph,
        availability=_Availability(data=[("D", _KEN), ("D", _AFRICA)]),
        stat_vars=["D"],
        consulted=["D"],
        deadline=None if remaining is None else time.monotonic() + remaining,
        settle=settle,
    )

    assert presence.scope("D") == DefaultPlaceScope(places=(_AFRICA, _KEN), every_place=True)
    assert presence.unsettled == frozenset()
    assert graph.checks() == [{_AFRICA, _KEN}, {_AFRICA}]


@pytest.mark.parametrize(
    ("late_checks", "consulted", "remaining", "ambient", "checks"),
    [
        pytest.param(2, True, None, None, 2, id="late-twice"),
        pytest.param(1, True, _ROOM - 1, None, 1, id="no-time-left"),
        pytest.param(1, True, None, _ROOM - 1, 1, id="no-time-left-in-the-request"),
        pytest.param(1, False, None, None, 1, id="probe"),
    ],
)
def test_a_check_takes_the_countries_when_it_may_not_check_again(
    late_checks, consulted, remaining, ambient, checks
):
    graph = _LateNodesGraph(late_checks=late_checks, admitted=_ADMITTED)
    now = time.monotonic()

    with nullcontext() if ambient is None else request_deadline(now + ambient):
        presence = read_default_presence(
            graph=graph,
            availability=_Availability(data=[("D", _KEN), ("D", _AFRICA)]),
            stat_vars=["D"],
            consulted=["D"] if consulted else [],
            deadline=None if remaining is None else now + remaining,
        )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert len(graph.checks()) == checks


class _HeldNodesGraph(_Graph):
    """Holds the first node check until `release` is set, then answers it or raises
    `first_error`, and signals `started` when it begins. With `first_error` set to
    `"deadline"`, it raises `GraphDeadlineExceededError` as a read its deadline ended does."""

    def __init__(self, *, first_error: Exception | str | None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.started, self.release = threading.Event(), threading.Event()
        self._first_error = first_error
        self._held = True

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if not self._held:
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        self._held = False
        self.started.set()
        assert self.release.wait(timeout=5)
        if self._first_error is None:
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        self.reads.append(("nodes", tuple(dcids)))
        if self._first_error == "deadline":
            assert deadline is not None and time.monotonic() >= deadline
            raise GraphDeadlineExceededError("the node check ran past its deadline")
        raise self._first_error

    def node_reads(self) -> list[tuple[str, ...]]:
        return [places for kind, places in self.reads if kind == "nodes"]


_FIRST_PLACES = sorted({_TGO, "Earth", _AFRICA, _NAIROBI, _KEN})


@pytest.mark.parametrize(
    ("first_error", "reads"),
    [
        pytest.param(None, [_FIRST_PLACES, ["country/ZAF"]], id="answers"),
        pytest.param(
            GraphReadError("down", upstream_status=503),
            [_FIRST_PLACES, ["country/ZAF"]],
            id="fails",
        ),
        # The first check's own deadline ends the read it shares; the second, with time left,
        # reads the shared place itself.
        pytest.param(
            "deadline",
            [_FIRST_PLACES, ["country/KEN"], ["country/ZAF"]],
            id="owner-deadline",
        ),
    ],
)
def test_a_check_waits_for_the_places_another_check_is_reading(first_error, reads):
    """Concurrent checks read each place once: the second reads only the places the first is
    not reading and takes the first's answers. When that read fails it falls back for the
    request, as the first does, unless the first's own deadline ended it: then it reads those
    places once under its own deadline and answers."""
    availability = _Availability(data=[*_EVERY, ("D", _KEN), ("D", "country/ZAF")])
    graph = _HeldNodesGraph(admitted=_ADMITTED, first_error=first_error)
    found: dict[str, DefaultPresence | Exception] = {}
    first_deadline = time.monotonic() + 0.5 if first_error == "deadline" else None

    def presence(stat_var: str, deadline: float | None) -> None:
        try:
            found[stat_var] = read_default_presence(
                graph=graph,
                availability=availability,
                stat_vars=[stat_var],
                consulted=[stat_var],
                deadline=deadline,
            )
        except Exception as exc:
            found[stat_var] = exc

    first = threading.Thread(target=presence, args=("A", first_deadline))
    first.start()
    assert graph.started.wait(timeout=5)
    second = threading.Thread(target=presence, args=("D", time.monotonic() + 8))
    second.start()
    # The second check's own read lands while the first is held, so it has claimed its places.
    wait_until = time.monotonic() + 5
    while not graph.node_reads() and time.monotonic() < wait_until:
        time.sleep(0.01)
    if first_deadline is not None:
        time.sleep(max(0.0, first_deadline - time.monotonic()))
    graph.release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert sorted(sorted(places) for places in graph.node_reads()) == reads
    second_found = found["D"]
    assert isinstance(second_found, DefaultPresence), second_found
    if isinstance(first_error, Exception):
        assert second_found.unsettled == {"D"}
        assert second_found.scope("D") == _countries_of_d()
    else:
        assert second_found.unsettled == frozenset()
        assert second_found.scope("D") == DefaultPlaceScope(
            places=(_KEN, "country/ZAF"), every_place=True
        )


# -- settling in the background --


def test_a_read_past_the_requests_wait_settles_in_the_background(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA), ("D", _KEN)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)

    cut = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert cut.scope("D") == _countries_of_d()
    assert cut.unsettled == {"D"}
    assert memo_stats()["in_flight"] == 1

    release.set()
    _drain()
    settled = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert settled.scope("D") == DefaultPlaceScope(places=(_AFRICA, _KEN), every_place=True)
    assert settled.unsettled == frozenset()
    assert settled.cold_reads == 0
    assert availability.read_stat_vars() == ["D"]
    # The first request's countries, then the settled list's node check, then nothing.
    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])
    assert graph.kinds() == ["countries", "presence", "nodes"]


def test_a_request_logs_one_missed_wait_with_the_reads_in_progress(monkeypatch, caplog):
    """An earlier request left one read running. The next misses its wait for seven more, logs
    how many and five of them, and counts the leftover as the one read no call waits for. Its
    second missed wait logs nothing, and a later request whose reads have ended logs nothing."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    wanted = [f"S{n}" for n in range(7)]
    svs = ["LEFT", *wanted, "LATE"]
    availability = _Availability(
        data=[(sv, _KEN) for sv in svs], blocked=dict.fromkeys(svs, release)
    )
    graph = _Graph(admitted=[(sv, _KEN) for sv in svs])

    def read(*stat_vars: str) -> DefaultPresence:
        return read_default_presence(
            graph=graph, availability=availability, stat_vars=stat_vars, consulted=stat_vars
        )

    read("LEFT")
    caplog.clear()
    with place_scope.waiting_once():
        assert read(*wanted).unsettled == set(wanted)
        assert read("LATE").unsettled == {"LATE"}

    (event,) = _fell_back_events(caplog)
    assert (event["limit"], event["stat_vars"], event["stat_var_ids"]) == ("wait", 7, wanted[:5])
    assert (event["reads_running"], event["reads_queued"], event["reads_unwaited"]) == (8, 0, 1)

    release.set()
    _drain()
    caplog.clear()
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", SETTLE_DEADLINE_SECONDS)
    with place_scope.waiting_once():
        assert not read(*svs).unsettled
    assert _fell_back_events(caplog) == []


def test_a_cut_read_that_ends_in_a_gateway_status_memoises_nothing(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(
        errors={"D": SdmxHttpError("unavailable", upstream_status=503)}, blocked={"D": release}
    )
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])

    release.set()
    _drain()

    assert memo_stats()["entries"] == 0


def test_requests_for_a_stat_var_in_flight_share_its_one_read(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _KEN)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)

    first = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["D"]
    )
    second = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["D"]
    )

    assert first.unsettled == second.unsettled == {"D"}
    # The second request joined the flight: it is no cold read of its own.
    assert (first.cold_reads, second.cold_reads) == (1, 0)
    release.set()
    _drain()
    assert availability.read_stat_vars() == ["D"]


def test_a_request_on_another_backend_starts_its_own_read(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    graph = _Graph(admitted=_ADMITTED)
    first = _Availability(data=[("D", _KEN)], blocked={"D": release}, source="mixer-a")
    second = _Availability(data=[("D", _UGA)], source="mixer-b")
    read_default_presence(consulted=(), graph=graph, availability=first, stat_vars=["D"])

    presence = read_default_presence(
        consulted=(), graph=graph, availability=second, stat_vars=["D"]
    )

    release.set()
    _drain()
    assert presence.cold_reads == 1
    assert second.read_stat_vars() == ["D"]


def test_a_read_that_ends_inside_the_requests_wait_answers_it():
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})
    threading.Timer(0.05, release.set).start()

    scope = default_place_scope("D", graph=_Graph(), availability=availability)

    assert scope == DefaultPlaceScope(places=(_AFRICA,), every_place=True)


def test_a_queued_read_past_its_settle_deadline_ends_unread_and_unmemoised(monkeypatch):
    """A read that waited past `SETTLE_DEADLINE_SECONDS` for a settle thread frees it at once."""
    pool = _one_settle_thread(monkeypatch)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"A": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    # `D` is queued behind `A` with a bound already past.
    monkeypatch.setattr(default_presence, "SETTLE_DEADLINE_SECONDS", 0.0)
    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])

    release.set()
    _drain()

    assert availability.read_stat_vars() == ["A"]
    # Only `A`'s empty list is memoised; `D` ended unsettled.
    assert memo_stats()["entries"] == 1
    pool.shutdown()


def test_a_read_past_its_settle_deadline_is_not_memoised():
    availability = _Availability(errors={"D": TimeoutError("absolute caller deadline")})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert presence.unsettled == {"D"}
    assert memo_stats()["entries"] == 0


def _one_settle_thread(monkeypatch) -> ThreadPoolExecutor:
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="place-scope-test")
    monkeypatch.setattr(default_presence, "pool", pool)
    monkeypatch.setattr(place_scope, "AVAILABILITY_WORKERS", 1)
    monkeypatch.setattr(place_scope, "AWAITED_RESERVE", 0)
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    return pool


def test_a_call_arriving_at_a_busy_pool_waits_its_window_for_its_read(monkeypatch):
    """Every settle thread runs a read when `D` arrives. The call queues `D`, waits, and
    takes its every-place scope once `A` frees the thread inside the window."""
    pool = _one_settle_thread(monkeypatch)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"A": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(consulted=(), graph=graph, availability=availability, stat_vars=["A"])
    monkeypatch.setattr(
        default_presence,
        "EVERY_PLACE_SECONDS",
        SETTLE_DEADLINE_SECONDS,
    )
    threading.Timer(0.2, release.set).start()

    presence = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["D"]
    )

    assert presence.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert (presence.unsettled, presence.cold_reads) == (frozenset(), 1)
    assert availability.read_stat_vars() == ["A", "D"]
    pool.shutdown()


def test_reads_no_call_waits_for_leave_threads_for_reads_a_call_waits_for(monkeypatch):
    """`U1` and `U2` pass the per-request cap, so no call waits for them, and they may hold
    one of the two settle threads. `U2` waits while `U1` runs, and a later call's `B` takes
    the free thread at once."""
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="place-scope-test")
    monkeypatch.setattr(default_presence, "pool", pool)
    monkeypatch.setattr(place_scope, "AVAILABILITY_WORKERS", 2)
    monkeypatch.setattr(place_scope, "AWAITED_RESERVE", 1)
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 1)
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 2.0)
    release = threading.Event()
    availability = _Availability(
        data=[("A", _KEN), ("B", _AFRICA)], blocked={"U1": release, "U2": release}
    )
    graph = _Graph(admitted=_ADMITTED)
    first = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["A", "U1", "U2"]
    )

    second = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["B"]
    )

    assert first.unsettled == {"U1", "U2"}
    assert second.scope("B") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert second.unsettled == frozenset()
    assert "U2" not in availability.read_stat_vars()
    release.set()
    _drain()
    assert sorted(availability.read_stat_vars()) == ["A", "B", "U1", "U2"]
    pool.shutdown()


def test_a_queued_read_runs_in_the_context_of_the_call_that_queued_it(monkeypatch):
    """A read is submitted by whichever thread frees, often one running another request's
    read, yet it runs in its own call's context, which carries that request's trace id and
    timings."""
    pool = _one_settle_thread(monkeypatch)
    release = threading.Event()
    callers: dict[str, str | None] = {}

    class _RecordingAvailability(_Availability):
        def availability_values(self, **kwargs) -> list[str]:  # type: ignore[override]
            (stat_var,) = kwargs["variables"]
            callers[stat_var] = _CALLER.get()
            return super().availability_values(**kwargs)

    availability = _RecordingAvailability(data=[("Z", _KEN)], blocked={"W0": release})
    graph = _Graph(admitted=_ADMITTED)

    def call(caller: str, stat_vars: list[str]) -> None:
        _CALLER.set(caller)
        read_default_presence(
            graph=graph, availability=availability, stat_vars=stat_vars, consulted=stat_vars
        )

    contextvars.Context().run(call, "A", ["W0", "W1"])
    contextvars.Context().run(call, "B", ["Z"])
    release.set()
    _drain()

    # `W0`'s thread submits `Z`, and `Z`'s thread submits `W1`.
    assert callers == {"W0": "A", "Z": "B", "W1": "A"}
    pool.shutdown()


def test_a_read_two_lanes_hold_runs_once(monkeypatch):
    """A joined flight sits in two lanes. Once one lane's read has ended the flight, the other
    lane's entry is skipped even before the flight resolves."""
    pool = _one_settle_thread(monkeypatch)
    release = threading.Event()
    availability = _Availability(data=[("W1", _KEN)], blocked={"W0": release})
    graph = _Graph(admitted=_ADMITTED)
    ended, resolve = threading.Event(), threading.Event()
    end_flight = default_presence.end_flight

    def end_and_hold(key, flight, *, outcome=None):
        end_flight(key, flight, outcome=outcome)
        if key.stat_var == "W1" and outcome is not None:
            ended.set()
            assert resolve.wait(timeout=5)

    monkeypatch.setattr(default_presence, "end_flight", end_and_hold)
    read_default_presence(
        graph=graph, availability=availability, stat_vars=["W0", "W1"], consulted=["W0", "W1"]
    )
    read_default_presence(
        graph=graph, availability=availability, stat_vars=["W1"], consulted=["W1"]
    )
    release.set()
    assert ended.wait(timeout=5)

    # `W1` has ended its flight and not yet resolved it; a call arriving now dispatches.
    default_presence.dispatch()
    resolve.set()
    pool.shutdown(wait=True)

    assert availability.read_stat_vars() == ["W0", "W1"]


def test_reads_a_call_stopped_waiting_for_leave_threads_for_a_later_consulted_read(
    monkeypatch,
):
    """Two settle threads, one of them for reads no call waits on. The first call stops
    waiting at once, so `U1` and `U2` run with no waiter and `U3` and `U4` stay queued. As
    `U1` ends, `U2` still fills that share and `U3` waits. As `U2` ends, `U3` takes a thread
    and `U4` waits, so the later call's consulted `B` takes the free thread inside its
    window."""
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="place-scope-test")
    monkeypatch.setattr(default_presence, "pool", pool)
    monkeypatch.setattr(place_scope, "AVAILABILITY_WORKERS", 2)
    monkeypatch.setattr(place_scope, "AWAITED_RESERVE", 1)
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    released = {sv: threading.Event() for sv in ("U1", "U2", "U3", "U4")}
    availability = _Availability(data=[("B", _AFRICA)], blocked=released)
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(
        graph=graph, availability=availability, stat_vars=list(released), consulted=list(released)
    )
    flights = {key.stat_var: f for key, f in list(place_scope.flights.items())}
    released["U1"].set()
    flights["U1"].result(timeout=5)
    assert "U3" not in availability.read_stat_vars()
    released["U2"].set()
    flights["U2"].result(timeout=5)
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 2.0)

    later = read_default_presence(
        graph=graph, availability=availability, stat_vars=[], consulted=["B"]
    )

    assert later.scope("B") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert later.unsettled == frozenset()
    assert "U4" not in availability.read_stat_vars()
    for event in released.values():
        event.set()
    _drain()
    pool.shutdown()


def test_reads_every_caller_left_leave_a_thread_and_a_get_slot_for_a_later_consulted_read():
    """Every settle thread runs a read some call waited for when it started, each holding one
    of Search's GET slots (`SDMX_TOTAL_SEMAPHORE`) through `SdmxClient`, and each call has
    stopped waiting. A later call's consulted `B` still takes a thread and a slot and settles
    inside its window."""
    total = sdmx_clients.SDMX_TOTAL_SEMAPHORE
    held = [f"H{i}" for i in range(total.value)]
    release = threading.Event()
    data = ScopeAvailability(data=[("B", _AFRICA)])

    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.params["c[variableMeasured]"])
        if sent[-1] in held:
            assert release.wait(timeout=30)
        response = data.respond(request)
        assert response is not None
        return response

    client = SdmxClient(
        base_url="https://sdmx.example.org/core/api",
        transport=httpx.MockTransport(handler),
        total_concurrency=total,
    )
    graph = _Graph(admitted=_ADMITTED)
    try:
        with pytest.MonkeyPatch.context() as patch:
            # Each call waits while its GET takes a slot, then its window ends.
            patch.setattr(default_presence, "EVERY_PLACE_SECONDS", 2.0)
            with ThreadPoolExecutor(max_workers=len(held)) as calls:
                presences = list(
                    calls.map(
                        lambda sv: read_default_presence(
                            graph=graph, availability=client, stat_vars=[sv], consulted=[sv]
                        ),
                        held,
                    )
                )
            assert all(presence.unsettled for presence in presences)
            assert sorted(sent) == sorted(held)
            assert not place_scope.waiters

            later = read_default_presence(
                graph=graph, availability=client, stat_vars=[], consulted=["B"]
            )
    finally:
        release.set()

    assert later.scope("B") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert later.unsettled == frozenset()


def test_reads_no_call_waits_for_past_the_queue_bound_are_dropped(monkeypatch):
    """One settle thread and a bound of one queued read no call waits on. The call stops
    waiting at once with `B` and `C` queued, so `C`, queued last, is dropped unread and
    unmemoised, and `B` runs once `A` ends."""
    pool = _one_settle_thread(monkeypatch)
    monkeypatch.setattr(default_presence, "MAX_QUEUED_SETTLES", 1)
    release = threading.Event()
    availability = _Availability(data=[("B", _KEN), ("C", _KEN)], blocked={"A": release})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["A", "B", "C"], consulted=["A", "B", "C"]
    )

    assert presence.unsettled == {"A", "B", "C"}
    assert memo_stats()["in_flight"] == 2
    release.set()
    _drain()
    assert availability.read_stat_vars() == ["A", "B"]
    assert memo_stats()["entries"] == 2
    pool.shutdown()


def test_a_read_no_call_waits_for_arriving_at_a_full_queue_is_dropped(monkeypatch):
    pool = _one_settle_thread(monkeypatch)
    monkeypatch.setattr(default_presence, "MAX_QUEUED_SETTLES", 0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"A": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 0)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert presence.unsettled == {"D"}
    assert memo_stats()["in_flight"] == 1
    release.set()
    _drain()
    assert availability.read_stat_vars() == ["A"]
    pool.shutdown()


def test_a_lone_request_reads_on_every_settle_thread(monkeypatch):
    """A request queueing more reads than the pool has threads runs one on each thread, in
    `stat_vars` order, and the rest as threads free. It waits for every one of them."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    wide = [f"W{i:02}" for i in range(40)]
    availability = _Availability(data=[], blocked=dict.fromkeys(wide, release))

    presence = read_default_presence(
        consulted=(), graph=_Graph(admitted=_ADMITTED), availability=availability, stat_vars=wide
    )
    deadline = time.monotonic() + 5
    while len(availability.reads) < AVAILABILITY_WORKERS and time.monotonic() < deadline:
        time.sleep(0.01)

    assert presence.cold_reads == len(wide)
    assert availability.read_stat_vars() == wide[:AVAILABILITY_WORKERS]
    release.set()
    _drain()
    assert sorted(availability.read_stat_vars()) == wide


def test_a_request_arriving_beside_a_queue_takes_the_next_free_thread(monkeypatch):
    """One request queues 60 reads past the pool's threads. Another request's cold StatVar
    is queued too, as every thread runs a read, and the first thread to free reads it ahead
    of the first request's queue, so it settles while that queue still waits."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    # The first request leaves its reads, so without this a later read a call waits on
    # starts at once on a reserved thread rather than queueing.
    monkeypatch.setattr(place_scope, "AWAITED_RESERVE", 0)
    wide = [f"W{i:02}" for i in range(60)]
    released = {sv: threading.Event() for sv in wide}
    availability = _Availability(data=[("Z", _KEN)], blocked=released)
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=wide, consulted=wide)

    second = read_default_presence(
        graph=graph, availability=availability, stat_vars=["Z"], consulted=["Z"]
    )
    (z_flight,) = (f for key, f in place_scope.flights.items() if key.stat_var == "Z")
    released[wide[0]].set()
    z_flight.result(timeout=5)

    assert second.unsettled == {"Z"}
    # `Z` took the freed thread; the thread `Z` then frees reads the first request's next.
    assert availability.read_stat_vars()[: AVAILABILITY_WORKERS + 1] == [
        *wide[:AVAILABILITY_WORKERS],
        "Z",
    ]
    settled = read_default_presence(
        graph=graph, availability=availability, stat_vars=["Z"], consulted=["Z"]
    )
    assert settled.scope("Z") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert settled.cold_reads == 0
    for event in released.values():
        event.set()
    _drain()
    assert sorted(availability.read_stat_vars()) == sorted([*wide, "Z"])


def test_a_request_joining_a_read_deep_in_another_queue_runs_it_in_its_own_turn(monkeypatch):
    """One request queues 60 reads past the pool's threads. Another request wants one of
    them, deep in that queue: it joins the flight and puts it in its own lane, so the first
    thread to free reads it ahead of the queue, and the first request's lane drops it."""
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    # The first request leaves its reads, so without this a later read a call waits on
    # starts at once on a reserved thread rather than queueing.
    monkeypatch.setattr(place_scope, "AWAITED_RESERVE", 0)
    wide = [f"W{i:02}" for i in range(60)]
    released = {sv: threading.Event() for sv in wide}
    availability = _Availability(data=[("W40", _KEN)], blocked=released)
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(consulted=(), graph=graph, availability=availability, stat_vars=wide)
    released["W40"].set()

    second = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["W40"]
    )
    (flight,) = (f for key, f in place_scope.flights.items() if key.stat_var == "W40")
    released[wide[0]].set()
    flight.result(timeout=5)

    # The joined read waits off the pool, so it counts against the probe cap.
    assert (second.unsettled, second.cold_reads) == ({"W40"}, 1)
    assert availability.read_stat_vars()[: AVAILABILITY_WORKERS + 1] == [
        *wide[:AVAILABILITY_WORKERS],
        "W40",
    ]
    settled = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["W40"]
    )
    assert settled.scope("W40") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    for event in released.values():
        event.set()
    _drain()
    assert sorted(availability.read_stat_vars()) == wide


def test_stat_vars_past_the_cold_read_cap_take_countries_and_settle(monkeypatch):
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 1)
    availability = _Availability(data=[("A", _KEN), ("D", _AFRICA)])
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["A", "D"]
    )

    assert presence.scope("A") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert presence.cold_reads == 1

    _drain()
    settled = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["D"]
    )

    assert settled.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert sorted(availability.read_stat_vars()) == ["A", "D"]


@pytest.mark.parametrize(
    ("consulted", "unsettled"),
    [
        pytest.param((), {"D"}, id="probed-past-the-cap"),
        pytest.param(("D",), frozenset(), id="consulted-outside-the-cap"),
    ],
)
def test_the_cold_read_cap_counts_probes_across_a_requests_known_presence(
    monkeypatch, consulted, unsettled
):
    """`A`'s probe spends the request's cap. A top-up probing `D` takes its countries, and
    one consulting `D` waits for its read."""
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 1)
    availability = _Availability(data=[("A", _KEN), ("D", _AFRICA)])
    graph = _Graph(admitted=_ADMITTED)
    known = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["A"]
    )

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=consulted, known=known
    )

    assert presence.unsettled == unsettled
    assert presence.cold_reads == 1


class _InlineExecutor(Executor):
    """Runs each submitted call on the submitting thread before `submit` returns, as the
    engine's virtual clock does."""

    def submit(self, fn, /, *args, **kwargs):
        future: Future[object] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future


def test_an_inline_executor_runs_the_read_without_deadlocking(monkeypatch):
    """The read is submitted after the memo lock is released, so a pool that runs it at once,
    on the requesting thread, takes the lock freely."""
    monkeypatch.setattr(default_presence, "pool", _InlineExecutor())
    availability = _Availability(data=[("D", _AFRICA)])
    result: list[DefaultPlaceScope] = []
    worker = threading.Thread(
        target=lambda: result.append(
            default_place_scope("D", graph=_Graph(), availability=availability)
        ),
        daemon=True,
    )

    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive(), "the read deadlocked on the memo lock"
    assert result == [DefaultPlaceScope(places=(_AFRICA,), every_place=True)]
    assert memo_stats()["in_flight"] == 0


def test_a_failed_submission_ends_the_flight_with_its_error(monkeypatch):
    class _ShutDown(Executor):
        def submit(self, fn, /, *args, **kwargs):
            raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(default_presence, "pool", _ShutDown())

    with pytest.raises(RuntimeError, match="after shutdown"):
        default_place_scope("D", graph=_Graph(), availability=_Availability(data=[("D", _KEN)]))

    assert memo_stats()["in_flight"] == 0


def test_a_pool_task_cancelled_before_it_runs_ends_its_flight(monkeypatch):
    """A pool shutdown cancels queued tasks. Their flights leave `_flights`, and the request
    waiting on one takes its countries for the request."""

    class _Cancelling(Executor):
        def submit(self, fn, /, *args, **kwargs):
            task: Future[object] = Future()
            task.cancel()
            return task

    monkeypatch.setattr(default_presence, "pool", _Cancelling())
    availability = _Availability(data=[("D", _AFRICA)])
    result: list[DefaultPresence] = []
    # A settling read waits up to `SETTLE_DEADLINE_SECONDS`; it sees the cancellation at once.
    worker = threading.Thread(
        target=lambda: result.append(
            read_default_presence(
                graph=_Graph(admitted=_ADMITTED),
                availability=availability,
                stat_vars=["D"],
                consulted=["D"],
                settle=True,
            )
        ),
        daemon=True,
    )

    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive(), "the wait missed the cancelled flight"
    (presence,) = result
    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert memo_stats()["in_flight"] == 0
    assert availability.reads == []


def test_a_cancelled_flight_leaves_at_once_and_its_read_still_memoises(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=["D"], consulted=["D"])
    (flight,) = place_scope.flights.values()
    # The pool task still holds the read; the flight is cancelled from outside, as a caller
    # cancelling the futures it waits on would.

    assert flight.cancel()

    assert memo_stats()["in_flight"] == 0
    release.set()
    # The cancelled flight no longer shows in `_flights`, so poll the memo for its read.
    deadline = time.monotonic() + 5
    while memo_stats()["entries"] == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert memo_stats()["entries"] == 1
    settled = default_place_scope("D", graph=graph, availability=availability)
    assert settled == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert availability.read_stat_vars() == ["D"]


# -- settling reads --


def test_a_flight_started_inside_a_request_runs_detached_from_its_deadline():
    """The settle flight is shared with other requests and the mint, so the starting
    request's deadline must not narrow its read."""
    request_bounds: list[float | None] = []

    class _RecordingAvailability(_Availability):
        def availability_values(self, **kwargs) -> list[str]:  # type: ignore[override]
            request_bounds.append(bounded_deadline(None))
            return super().availability_values(**kwargs)

    with request_deadline(time.monotonic() + 1):
        read_default_presence(
            graph=_Graph(),
            availability=_RecordingAvailability(data=_EVERY),
            stat_vars=["A"],
            consulted=["A"],
        )

    assert request_bounds == [None]


def test_a_settling_read_waits_past_the_requests_window(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})
    threading.Timer(0.05, release.set).start()

    presence = read_default_presence(
        graph=_Graph(admitted=_ADMITTED),
        availability=availability,
        stat_vars=["D"],
        consulted=["D"],
        settle=True,
    )

    assert presence.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert presence.unsettled == frozenset()


def test_a_settling_read_joins_a_flight_another_request_cut(monkeypatch):
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.0)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)
    assert read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    ).unsettled
    threading.Timer(0.05, release.set).start()

    settled = default_place_scope("D", graph=graph, availability=availability, settle=True)

    assert settled == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert availability.read_stat_vars() == ["D"]


@pytest.mark.parametrize("queue", [_QUEUE_BOUND, 0], ids=["queue", "full-queue"])
def test_a_settling_read_waits_out_a_saturated_pool(monkeypatch, queue):
    pool = _one_settle_thread(monkeypatch)
    monkeypatch.setattr(default_presence, "MAX_QUEUED_SETTLES", queue)
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"A": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=["A"], consulted=["A"])
    threading.Timer(0.05, release.set).start()

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"], settle=True
    )

    assert presence.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert presence.unsettled == frozenset()
    pool.shutdown()


def test_a_settling_read_takes_no_per_request_cap(monkeypatch):
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 0)
    availability = _Availability(data=[("A", _KEN), ("D", _AFRICA)])

    presence = read_default_presence(
        consulted=(), graph=_Graph(), availability=availability, stat_vars=["A", "D"], settle=True
    )

    assert presence.scope("A") == DefaultPlaceScope(places=(_KEN,), every_place=True)
    assert presence.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert presence.unsettled == frozenset()
    assert presence.cold_reads == 2


def test_a_settling_read_memoises_as_a_request_does():
    availability = _Availability(data=[("D", _AFRICA)])
    graph = _Graph()
    default_place_scope("D", graph=graph, availability=availability, settle=True)

    again = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"]
    )

    assert again.scope("D") == DefaultPlaceScope(places=(_AFRICA,), every_place=True)
    assert availability.read_stat_vars() == ["D"]


def test_a_settling_read_takes_countries_on_a_definite_fallback_and_memoises_it():
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)
    availability = _Availability(errors={"D": cap})
    graph = _Graph(admitted=_ADMITTED)

    presence = read_default_presence(
        graph=graph, availability=availability, stat_vars=["D"], consulted=["D"], settle=True
    )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == frozenset()
    default_place_scope("D", graph=graph, availability=availability, settle=True)
    assert availability.read_stat_vars() == ["D"]
    assert graph.kinds() == ["countries", "presence"]


@pytest.mark.parametrize(
    "error",
    [SdmxHttpError("unavailable", upstream_status=503), TimeoutError("settle bound")],
    ids=["503", "settle-bound"],
)
def test_a_settling_read_takes_countries_on_a_transient_outcome_and_marks_it(error):
    availability = _Availability(errors={"D": error})

    presence = read_default_presence(
        graph=_Graph(admitted=_ADMITTED),
        availability=availability,
        stat_vars=["D"],
        consulted=["D"],
        settle=True,
    )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert memo_stats()["entries"] == 0


def test_a_settling_read_past_its_settle_deadline_is_transient(monkeypatch):
    monkeypatch.setattr(default_presence, "SETTLE_DEADLINE_SECONDS", 0.0)
    availability = _Availability(data=[("D", _AFRICA)])

    presence = read_default_presence(
        graph=_Graph(admitted=_ADMITTED),
        availability=availability,
        stat_vars=["D"],
        consulted=["D"],
        settle=True,
    )

    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    _drain()
    assert availability.reads == []


def test_a_settling_read_refuses_when_the_requests_deadline_ends_its_wait():
    release = threading.Event()
    availability = _Availability(data=[("D", _AFRICA)], blocked={"D": release})

    with pytest.raises(PlaceScopeDeadlineError):
        read_default_presence(
            graph=_Graph(),
            availability=availability,
            stat_vars=["D"],
            consulted=["D"],
            deadline=time.monotonic() + 0.05,
            settle=True,
        )

    release.set()


# -- the request's deadline --


def test_a_deadline_already_past_refuses_before_any_read():
    availability, graph = _Availability(data=_EVERY), _Graph()

    with pytest.raises(PlaceScopeDeadlineError) as raised:
        read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=["A", "D"],
            consulted=["A", "D"],
            deadline=time.monotonic() - 1,
        )

    assert raised.value.stat_vars == ("A", "D")
    assert availability.reads == []
    assert graph.reads == []


@pytest.mark.parametrize("probed", [False, True], ids=["consulted", "probe"])
def test_a_deadline_that_ends_the_wait_refuses_for_a_consulted_read_and_the_read_settles(probed):
    """`D`'s read outlasts the request's deadline. A call that consults `D` refuses; one that
    probes it answers with `D` unsettled at its countries and `C`, read by an earlier call,
    settled."""
    release = threading.Event()
    availability = _Availability(data=[("C", _KEN), ("D", _AFRICA)], blocked={"D": release})
    graph = _Graph(admitted=_ADMITTED)
    read_default_presence(graph=graph, availability=availability, stat_vars=[], consulted=["C"])

    def read() -> DefaultPresence:
        return read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=["D"] if probed else [],
            consulted=["C"] if probed else ["C", "D"],
            deadline=time.monotonic() + 0.2,
        )

    if probed:
        presence = read()
        assert presence.scope("C") == DefaultPlaceScope(places=(_KEN,), every_place=True)
        assert presence.scope("D") == _countries_of_d()
        assert presence.unsettled == {"D"}
    else:
        with pytest.raises(PlaceScopeDeadlineError) as raised:
            read()
        assert raised.value.stat_vars == ("D",)
    release.set()
    _drain()
    assert default_place_scope("D", graph=graph, availability=availability).every_place
    assert sorted(availability.read_stat_vars()) == ["C", "D"]


def test_a_node_check_the_deadline_ends_refuses():
    class _ExpiringGraph(_Graph):
        def node_arcs_many(
            self,
            dcids: Sequence[str],
            *,
            properties: Sequence[str],
            deadline: float | None = None,
        ) -> Mapping[str, Mapping[str, tuple[str, ...]] | None]:
            assert deadline is not None
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise GraphDeadlineExceededError("deadline")

    with pytest.raises(PlaceScopeDeadlineError):
        read_default_presence(
            graph=_ExpiringGraph(),
            availability=_Availability(data=_EVERY),
            stat_vars=["A"],
            consulted=["A"],
            deadline=time.monotonic() + 0.05,
        )


def test_the_countries_fallback_reads_take_the_requests_deadline():
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)
    graph = _Graph(admitted=_ADMITTED)
    deadline = time.monotonic() + 30.0

    read_default_presence(
        graph=graph,
        availability=_Availability(errors={"D": cap}),
        stat_vars=["D"],
        consulted=["D"],
        deadline=deadline,
    )

    assert graph.deadlines == {"countries": deadline, "presence": deadline}


@pytest.mark.parametrize("read", ["countries", "presence"])
def test_a_countries_fallback_read_the_deadline_ends_refuses(read):
    cap = SdmxCapExceededError("values", cap_kind="values", cap=1, observed=2)

    with pytest.raises(PlaceScopeDeadlineError) as raised:
        read_default_presence(
            graph=_Graph(admitted=_ADMITTED, expire=[read]),
            availability=_Availability(errors={"D": cap}),
            stat_vars=["D"],
            consulted=["D"],
            deadline=time.monotonic() + 0.5,
        )

    assert raised.value.stat_vars == ("D",)


# -- UN variables --


def test_a_un_variable_reads_the_un_deployments_availability():
    ours = _Availability(data=[(_UN_VARIABLE, _KEN)])
    un = _Availability(data=[(_UN_VARIABLE, "undata-geo/G00134000"), (_UN_VARIABLE, _TGO)])

    scope = default_place_scope(_UN_VARIABLE, graph=_Graph(un_availability=un), availability=ours)

    assert scope == DefaultPlaceScope(places=(_TGO, "undata-geo/G00134000"), every_place=True)
    assert ours.reads == []
    assert un.read_stat_vars() == [_UN_VARIABLE]


def test_a_un_variable_without_a_un_deployment_refuses_before_any_read():
    availability, graph = _Availability(data=_EVERY), _Graph()

    with pytest.raises(MaterialisationUsageError, match="reaches none"):
        read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=["A", _UN_VARIABLE],
            consulted=["A", _UN_VARIABLE],
        )

    assert availability.reads == []
    assert graph.reads == []


# -- the presence --


def test_no_stat_var_makes_no_read():
    availability, graph = _Availability(data=_EVERY), _Graph()

    assert read_default_presence(
        graph=graph, availability=availability, stat_vars=[], consulted=[]
    ) == (DefaultPresence(countries=(), scopes={}))
    assert availability.reads == []
    assert graph.reads == []


def test_a_known_presence_covering_every_stat_var_is_returned_as_it_is():
    availability, graph = _Availability(data=_EVERY), _Graph()
    known = read_default_presence(
        graph=graph, availability=availability, stat_vars=["A"], consulted=["A"]
    )

    assert (
        read_default_presence(
            graph=graph, availability=availability, stat_vars=["A"], consulted=["A"], known=known
        )
        is known
    )


def test_a_known_presence_is_topped_up_and_keeps_its_unsettled_stat_vars():
    known = DefaultPresence(
        countries=_COUNTRIES,
        scopes={"D": _countries_of_d()},
        unsettled=frozenset({"D"}),
        cold_read=frozenset({"X", "Y", "Z"}),
    )

    presence = read_default_presence(
        consulted=(),
        graph=_Graph(),
        availability=_Availability(data=_EVERY),
        stat_vars=["A", "D"],
        known=known,
    )

    assert presence.scopes.keys() == {"A", "D"}
    assert presence.scope("D") == _countries_of_d()
    assert presence.unsettled == {"D"}
    assert (presence.scope("A").settled, presence.scope("D").settled) == (True, False)
    assert presence.cold_reads == 4
    assert presence.countries == _COUNTRIES


def test_the_scope_of_a_stat_var_the_read_did_not_cover_raises():
    presence = DefaultPresence(countries=(), scopes={})

    with pytest.raises(AssertionError, match="no default-scope presence was read for 'B'"):
        presence.scope("B")


def test_stat_vars_read_together_are_read_at_the_union_of_their_own_scopes():
    presence = DefaultPresence(
        countries=_COUNTRIES,
        scopes={
            "A": DefaultPlaceScope(places=(_AFRICA, _KEN), every_place=True),
            "D": _countries_of_d(),
            "W": DefaultPlaceScope(places=("Earth",), every_place=True),
        },
    )

    assert presence.facet_entities(["W", "A", "W"]) == [_AFRICA, _KEN, "Earth"]
    assert presence.union_scope(["A", "W"]) == DefaultPlaceScope(
        places=(_AFRICA, _KEN, "Earth"), every_place=True
    )
    # A union holding a countries fallback is not every place.
    assert presence.union_scope(["A", "D"]) == DefaultPlaceScope(
        places=(_AFRICA, _KEN, _UGA), every_place=False
    )
    assert presence.facet_entities([]) == []
    assert presence.union_scope([]) == NO_DEFAULT_SCOPE


def test_merged_keeps_this_presences_scopes_and_adds_the_others():
    mine = DefaultPresence(
        countries=(),
        scopes={"A": DefaultPlaceScope(places=(_KEN,), every_place=True)},
        cold_read=frozenset({"A", "B"}),
    )
    other = DefaultPresence(
        countries=_COUNTRIES,
        scopes={"A": _countries_of_d(), "D": _countries_of_d()},
        unsettled=frozenset({"A", "D"}),
        cold_read=frozenset({"D"}),
    )

    merged = mine.merged(other)

    assert merged.scope("A") == mine.scope("A")
    assert merged.scope("D") == _countries_of_d()
    assert merged.unsettled == {"D"}
    assert merged.countries == _COUNTRIES
    assert merged.cold_reads == 3


def test_merging_a_presence_read_over_this_one_counts_each_cold_read_once():
    graph, availability = _Graph(), _Availability(data=_EVERY)
    known = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["A"]
    )

    presence = read_default_presence(
        consulted=(), graph=graph, availability=availability, stat_vars=["W"], known=known
    )

    assert (known.cold_reads, presence.cold_reads, known.merged(presence).cold_reads) == (1, 2, 2)


def test_scope_places_orders_by_dcid_with_earth_last():
    assert scope_places(["Earth", _TGO, _AFRICA, _TGO]) == (_AFRICA, _TGO, "Earth")
    assert scope_of_places((), every_place=True) == NO_DEFAULT_SCOPE
    assert scope_of_places(["Earth", _KEN], every_place=False) == DefaultPlaceScope(
        places=(_KEN, "Earth"), every_place=False
    )
    assert not is_worldwide([_KEN, "Earth"])
    assert is_worldwide(["Earth"])


def test_an_empty_scope_keeps_whether_it_is_a_countries_fallback():
    """A countries fallback that finds no country and no Earth is empty, and still reads as a
    fallback, alone and in a union."""
    assert scope_of_places((), every_place=False) == DefaultPlaceScope(places=(), every_place=False)
    presence = DefaultPresence(
        countries=_COUNTRIES,
        scopes={
            "X": DefaultPlaceScope(places=(), every_place=False),
            "Y": DefaultPlaceScope(places=(), every_place=True),
        },
    )

    assert presence.union_scope(["X"]) == DefaultPlaceScope(places=(), every_place=False)
    assert presence.union_scope(["X", "Y"]) == DefaultPlaceScope(places=(), every_place=False)
    assert presence.union_scope(["Y"]) == NO_DEFAULT_SCOPE
