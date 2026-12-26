"""`build_usage` over a small code index, coverage and Provenance nodes, and the route that
serves it."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from dfo_apis.graph import app as app_module
from dfo_apis.graph.operations import schema as schema_door
from dfo_apis.graph.reader import NodeArcsByDcid
from dfo_apis.graph.schema.dataset_usage import SHAPE_FIELDS, ProvenanceNodes, build_usage
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import DatasetDeclaration, IndexStamp, StatVarRow
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.graph.conftest import FakeGraphNodeReader, make_client, wait_until
from tests.data_tools.materialise._ledger import (
    LEDGER,
    MEMBERS,
    NORTH,
    SOLO,
    SOLO_MEMBER,
    SOUTH,
    ledger_index,
)

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

_CRS = "provenance/CRS"
_DAC = "provenance/DAC1"
_ROUTE = "/api/graph/schema/usage"
_IDENTITY = {"Accept-Encoding": "identity"}

_STAMP = IndexStamp(
    graph_endpoint="test",
    code_counts={},
    statvar_shape_counts={},
    content_hash="test",
)


def _row(
    dcid: str,
    constraints: Mapping[str, str],
    *,
    provenances: tuple[str, ...] = (_CRS,),
    observation_properties: tuple[str, ...] = ("financingRecipient",),
) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=observation_properties,
        constraint_properties=constraints,
        datasets=provenances,
    )


_ROWS = (
    _row("Amount_B", {"crsPurpose": "CRSPurposeCode120", "flowType": "ODA"}),
    _row("Amount_A", {"flowType": "ODA", "crsPurpose": "CRSPurposeCode12220"}),
    _row(
        "Amount_C",
        {"crsPurpose": "CRSPurposeCode120", "flowType": "OOF"},
        observation_properties=("financingRecipient", "financingProvider"),
    ),
    _row("Amount_Shared", {"flowType": "ODA"}, provenances=(_CRS, _DAC)),
)

_DECLARATION = DatasetDeclaration(
    id=_CRS,
    label="Creditor Reporting System",
    description="Aid by project.",
    opt_in=False,
    absent_observation="zero",
    account="provider",
    rank=0,
)


def _index(*rows: StatVarRow) -> CodeIndex:
    return CodeIndex(
        stamp=_STAMP, declarations=(), codes=(), statvars=rows, datasets=(_DECLARATION,)
    )


@dataclass
class _FakeCoverageIndex:
    facet_metadata: Mapping[str, FacetMetadata] = field(default_factory=dict)
    provenance_currencies: Mapping[str, frozenset[str]] = field(default_factory=dict)


_COVERAGE = _FakeCoverageIndex(
    facet_metadata={
        "f2": FacetMetadata(
            provenance_id=_CRS,
            unit="CurrencyUSD",
            scaling_factor="1000000",
            observation_period="P1Y",
        ),
        "f1": FacetMetadata(
            provenance_id=_CRS, unit="CurrencyEUR", measurement_method="Commitment"
        ),
        "f3": FacetMetadata(provenance_id=_CRS, unit="CurrencyUSD", observation_period="P1Y"),
        "f4": FacetMetadata(provenance_id="provenance/Other", unit="Percent"),
        "f5": FacetMetadata(unit="Count"),
    },
    provenance_currencies={_CRS: frozenset({"USD", "EUR"}), "provenance/Other": frozenset()},
)


_NODES: ProvenanceNodes = {
    _CRS: {"name": ("CRS (graph)",), "description": ("Aid by project, as the graph says.",)},
    _DAC: {"name": ("DAC1",), "description": ("Totals by donor.",)},
}


def _built(
    index: CodeIndex | None = None, coverage=_COVERAGE, nodes: ProvenanceNodes = _NODES
) -> dict[str, dict]:
    if index is None:
        index = _index(*_ROWS)
    built = build_usage(code_index=index, coverage=coverage, nodes=nodes).model_dump(mode="json")
    return {entry["ref"]: entry for entry in built["provenances"]}


def test_each_provenance_takes_its_graph_node_name_and_description() -> None:
    """`_DAC` has no declaration, and `_CRS`'s declaration names it otherwise."""
    built = _built()

    assert list(built) == [_CRS, _DAC]
    assert (built[_DAC]["label"], built[_DAC]["description"]) == ("DAC1", "Totals by donor.")
    assert (built[_CRS]["label"], built[_CRS]["description"]) == (
        "CRS (graph)",
        "Aid by project, as the graph says.",
    )


@pytest.mark.parametrize(
    "node",
    [
        pytest.param(None, id="no-node"),
        pytest.param({"name": (), "description": ()}, id="no-arcs"),
        pytest.param({"name": (_CRS,), "description": ()}, id="named-by-its-dcid"),
    ],
)
def test_a_provenance_the_graph_names_nothing_for_gets_null(node) -> None:
    built = _built(nodes={**_NODES, _CRS: node})

    assert (built[_CRS]["label"], built[_CRS]["description"]) == (None, None)


def test_a_statvar_with_two_provenances_counts_under_both() -> None:
    built = _built()

    assert built[_CRS]["stat_var_count"] == 4
    assert built[_DAC]["stat_var_count"] == 1
    assert [p["examples"] for p in built[_DAC]["patterns"]] == [["Amount_Shared"]]


def test_patterns_group_rows_and_split_on_observation_properties() -> None:
    patterns = _built()[_CRS]["patterns"]

    assert [
        (
            p["constraint_properties"],
            p["observation_properties"],
            p["stat_var_count"],
            p["examples"],
        )
        for p in patterns
    ] == [
        (["crsPurpose", "flowType"], ["financingRecipient"], 2, ["Amount_A", "Amount_B"]),
        (
            ["crsPurpose", "flowType"],
            ["financingProvider", "financingRecipient"],
            1,
            ["Amount_C"],
        ),
        (["flowType"], ["financingRecipient"], 1, ["Amount_Shared"]),
    ]
    assert patterns[0]["population_type"] == "FinancialFlow"
    assert patterns[0]["measured_property"] == "amount"
    assert patterns[0]["stat_type"] == "measuredValue"
    assert patterns[0]["measurement_qualifier"] is None


def test_examples_are_the_first_three_dcids_in_sorted_order() -> None:
    rows = [_row(f"Amount_{n}", {"flowType": "ODA"}) for n in "edcba"]

    (pattern,) = _built(_index(*rows))[_CRS]["patterns"]

    assert pattern["stat_var_count"] == 5
    assert pattern["examples"] == ["Amount_a", "Amount_b", "Amount_c"]


def test_constraint_values_count_statvars_per_value() -> None:
    assert _built()[_CRS]["constraint_values"] == [
        {
            "property": "crsPurpose",
            "values": [
                {"value": "CRSPurposeCode120", "stat_var_count": 2},
                {"value": "CRSPurposeCode12220", "stat_var_count": 1},
            ],
        },
        {
            "property": "flowType",
            "values": [
                {"value": "ODA", "stat_var_count": 3},
                {"value": "OOF", "stat_var_count": 1},
            ],
        },
    ]


def test_facets_hold_only_the_provenances_own_facets() -> None:
    assert _built()[_CRS]["facets"] == {
        "units": ["CurrencyEUR", "CurrencyUSD"],
        "scaling_factors": ["1000000"],
        "measurement_methods": ["Commitment"],
        "observation_periods": ["P1Y"],
        "currencies": ["EUR", "USD"],
    }


def test_a_provenance_with_no_coverage_gets_empty_facets() -> None:
    assert _built()[_DAC]["facets"] == {
        "units": [],
        "scaling_factors": [],
        "measurement_methods": [],
        "observation_periods": [],
        "currencies": [],
    }


def test_reordered_inputs_give_the_same_body() -> None:
    reordered = _FakeCoverageIndex(
        facet_metadata=dict(reversed(list(_COVERAGE.facet_metadata.items()))),
        provenance_currencies=_COVERAGE.provenance_currencies,
    )

    assert _built(_index(*reversed(_ROWS)), reordered) == _built()


# The route


@dataclass
class _Manifest:
    build_id: str


@dataclass
class _Snapshot:
    index: _FakeCoverageIndex
    manifest: _Manifest


class _FakeCoverage:
    """Stands in for `ServedCoverage`; the route reads `snapshot()`. Set `build` to swap it."""

    def __init__(self, build: _Snapshot) -> None:
        self.build = build

    def snapshot(self) -> _Snapshot:
        return self.build


def _coverage_of(unit: str) -> _Snapshot:
    """A coverage build of its own id, since the route's memo outlives one test."""
    provenance = next(iter(get_index().variables_by_provenance))
    return _Snapshot(
        index=_FakeCoverageIndex(
            facet_metadata={"f1": FacetMetadata(provenance_id=provenance, unit=unit)}
        ),
        manifest=_Manifest(build_id=str(uuid.uuid4())),
    )


def _units(response) -> list[list[str]]:
    return [entry["facets"]["units"] for entry in response.json()["provenances"]]


class _LabelledReader(FakeGraphNodeReader):
    """Holds a name and description for one Provenance of the bound index and records the
    `node_arcs_many` reads."""

    def __init__(self, provenance: str) -> None:
        super().__init__(
            nodes={provenance: {"name": ("Graph name",), "description": ("Graph prose.",)}}
        )
        self.reads: list[tuple[tuple[str, ...], tuple[str, ...], int | None]] = []

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> NodeArcsByDcid:
        self.reads.append((tuple(dcids), tuple(properties), individual_probe_budget))
        return super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )


def test_the_route_labels_each_provenance_from_one_confirmed_node_read() -> None:
    provenances = sorted(get_index().variables_by_provenance)
    graph = _LabelledReader(provenances[0])

    with make_client(graph=graph, coverage=_FakeCoverage(_coverage_of("Percent"))) as client:
        response = client.get(_ROUTE, headers=_IDENTITY)

    assert response.status_code == 200, response.text
    entries = response.json()["provenances"]
    assert (entries[0]["label"], entries[0]["description"]) == ("Graph name", "Graph prose.")
    assert all(entry["label"] is None for entry in entries[1:])
    assert graph.reads == [(tuple(provenances), ("name", "description"), None)]


class _FailingReader(FakeGraphNodeReader):
    def __init__(self, error: GraphReadError) -> None:
        super().__init__()
        self.error = error

    def node_arcs_many(self, *_args, **_kwargs) -> NodeArcsByDcid:
        self.calls["node_arcs_many"] += 1
        raise self.error


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        pytest.param(
            GraphReadError("unavailable", upstream_status=503),
            503,
            "service_unavailable",
            id="read-error",
        ),
        pytest.param(
            GraphReadError("bad request", upstream_status=400),
            502,
            "upstream_error",
            id="upstream-4xx",
        ),
    ],
)
def test_a_failed_node_read_answers_the_read_problem_and_is_not_kept(
    error: GraphReadError, status: int, code: str
) -> None:
    graph = _FailingReader(error)

    with make_client(graph=graph, coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        responses = [client.get(_ROUTE, headers=_IDENTITY) for _ in range(2)]

    for response in responses:
        assert response.status_code == status, response.text
        assert response.json()["code"] == code
        assert response.json()["retryable"] is True
    assert graph.calls["node_arcs_many"] == 2


def test_the_route_answers_from_the_indexes_with_an_etag() -> None:
    graph = FakeGraphNodeReader()
    coverage = _FakeCoverage(_coverage_of("CurrencyUSD"))

    with make_client(graph=graph, coverage=coverage) as client:
        first = client.get(_ROUTE, headers=_IDENTITY)
        etag = first.headers["ETag"]
        again = client.get(_ROUTE, headers={**_IDENTITY, "If-None-Match": etag})
        gzipped = client.get(_ROUTE, headers={"Accept-Encoding": "gzip"})

    assert first.status_code == 200, first.text
    assert first.headers["Cache-Control"].startswith("public, max-age=")
    assert again.status_code == 304
    assert again.headers["ETag"] == etag
    assert gzipped.headers["Content-Encoding"] == "gzip"
    assert gzipped.json() == first.json()
    assert ["CurrencyUSD"] in _units(first)
    assert graph.calls["node_arcs_many"] == 1


def test_the_body_is_built_once_per_coverage_build(monkeypatch: pytest.MonkeyPatch) -> None:
    builds: list[object] = []
    real = schema_door.build_usage

    def counted(**kwargs):
        builds.append(kwargs["coverage"])
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", counted)
    coverage = _FakeCoverage(_coverage_of("CurrencyUSD"))

    with make_client(coverage=coverage) as client:
        first = client.get(_ROUTE, headers=_IDENTITY)
        repeat = client.get(_ROUTE, headers=_IDENTITY)
        coverage.build = _coverage_of("CurrencyEUR")
        changed = client.get(_ROUTE, headers=_IDENTITY)

    assert len(builds) == 2
    assert repeat.content == first.content
    assert ["CurrencyUSD"] in _units(first)
    assert ["CurrencyEUR"] in _units(changed)
    assert changed.headers["ETag"] != first.headers["ETag"]


def test_a_request_refreshes_a_stale_generation_before_it_reads_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generation change only a refresh discovers clears the entry before the request
    looks it up, so the second request builds again."""

    class _Stale(FakeGeneration):
        pending: str | None = None

        async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
            if self.pending is not None:
                self.advance(self.pending)
                self.pending = None

    generation = _Stale(token="gen-a")
    monkeypatch.setattr(app_module, "acquire_shared_generation", lambda **_kwargs: generation)
    monkeypatch.setattr(app_module, "release_shared_generation", lambda _shared: None)
    builds: list[object] = []
    real = schema_door.build_usage

    def counted(**kwargs):
        builds.append(kwargs["coverage"])
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", counted)

    with make_client(coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        first = client.get(_ROUTE, headers=_IDENTITY)
        generation.pending = "gen-b"
        second = client.get(_ROUTE, headers=_IDENTITY)

    assert [first.status_code, second.status_code] == [200, 200]
    assert len(builds) == 2


def test_a_miss_builds_the_body_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    on_loop: list[bool] = []
    real = schema_door.build_usage

    def recorded(**kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", recorded)

    with make_client(coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        response = client.get(_ROUTE, headers=_IDENTITY)

    assert response.status_code == 200, response.text
    assert on_loop == [False]


def test_concurrent_first_requests_share_one_build(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()
    builds: list[object] = []
    real = schema_door.build_usage

    def blocked(**kwargs):
        builds.append(kwargs["coverage"])
        started.set()
        release.wait(timeout=5.0)
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", blocked)
    responses: list[int] = []

    with make_client(coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        cache = client.app.state.graph_deps.dataset_usage

        def send() -> None:
            responses.append(client.get(_ROUTE, headers=_IDENTITY).status_code)

        first = threading.Thread(target=send)
        first.start()
        assert started.wait(timeout=5.0), "the build never started"
        second = threading.Thread(target=send)
        second.start()
        wait_until(lambda: dict(cache.stats())["misses"] == 2)
        release.set()
        first.join(timeout=5.0)
        second.join(timeout=5.0)

    assert responses == [200, 200]
    assert len(builds) == 1


def test_a_build_slower_than_the_request_answers_503_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    real = schema_door.build_usage

    def blocked(**kwargs):
        release.wait(timeout=5.0)
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", blocked)
    monkeypatch.setattr(schema_door, "GRAPH_NODE_TIMEOUT_SECONDS", 0.2)

    with make_client(coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        pending = client.get(_ROUTE, headers=_IDENTITY)
        release.set()
        cache = client.app.state.graph_deps.dataset_usage
        wait_until(lambda: dict(cache.stats())["entries"] == 1)
        landed = client.get(_ROUTE, headers=_IDENTITY)

    assert pending.status_code == 503, pending.text
    assert pending.json()["code"] == "service_unavailable"
    assert pending.json()["retryable"] is True
    assert pending.headers["Retry-After"] == "5"
    assert landed.status_code == 200, landed.text


def test_shape_fields_are_five_tuple_fields_and_statvar_row_attributes() -> None:
    five_tuple = {field.name for field in dataclasses.fields(FiveTuple)}
    row_fields = {field.name for field in dataclasses.fields(StatVarRow)}

    assert set(SHAPE_FIELDS) <= five_tuple
    assert set(SHAPE_FIELDS) <= row_fields


def _ledger_usage_index() -> CodeIndex:
    """The Ledger index (`tests.data_tools.materialise._ledger`) with a row under each declared dataset."""
    index = ledger_index()
    return CodeIndex(
        stamp=index.stamp,
        declarations=(),
        codes=(),
        statvars=(
            _row("Amount_Ledger", {"flowType": "ODA"}, provenances=(LEDGER,)),
            _row("Amount_Solo", {"flowType": "OOF"}, provenances=(SOLO,)),
        ),
        datasets=tuple(index.datasets.values()),
        dataset_members={dataset: index.provenances_of(dataset) for dataset in index.datasets},
    )


def test_a_declared_dataset_lists_once_with_its_members_facets_and_no_member_dcid() -> None:
    coverage = _FakeCoverageIndex(
        facet_metadata={
            "north": FacetMetadata(provenance_id=NORTH, unit="CurrencyUSD"),
            "south": FacetMetadata(provenance_id=SOUTH, unit="CurrencyEUR"),
            "solo": FacetMetadata(provenance_id=SOLO_MEMBER, unit="Count"),
        },
        provenance_currencies={NORTH: frozenset({"USD"}), SOUTH: frozenset({"EUR"})},
    )

    usage = build_usage(code_index=_ledger_usage_index(), coverage=coverage, nodes={})
    built = {entry["ref"]: entry for entry in usage.model_dump(mode="json")["provenances"]}

    assert list(built) == [LEDGER, SOLO]
    assert built[LEDGER]["facets"]["units"] == ["CurrencyEUR", "CurrencyUSD"]
    assert built[LEDGER]["facets"]["currencies"] == ["EUR", "USD"]
    assert built[SOLO]["facets"]["units"] == ["Count"]
    body = usage.model_dump_json()
    assert not [member for member in MEMBERS if member in body]
