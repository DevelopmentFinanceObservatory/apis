"""Shared fixtures for the `graph_api` test suite."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Literal

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.reader import NodeArcsByDcid
from dfo_apis.graph.reads.code_lookup import CodeIndexCodes
from dfo_apis.graph.reads.deps import GraphDepsCell
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    SubjectPage,
    SubjectsCoverageFlag,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.shared import SharedResolver
from dfo_data_tools.platform.web.app import create_app
from tests.service_accounts import (
    accepting_test_tokens,
    granting,
    principal_environment,
    service_headers,
)


@pytest.fixture(scope="session")
def _register_dfo_graph_pack(_shared_resolvekit_pack: SharedResolver) -> SharedResolver:
    """Register the `dfo_graph` resolvekit pack before the app lifespan runs.

    Returns the shared resolver so tests can build an `EntityResolver` without
    acquiring the process-wide resolver again.
    """
    return _shared_resolvekit_pack


@pytest.fixture(scope="session")
def shared_resolver(_register_dfo_graph_pack: SharedResolver) -> SharedResolver:
    """Expose the session resolver under the fixture name used by tests."""
    return _register_dfo_graph_pack


class FakeGraphNodeReader:
    """Fake graph reads shared by the graph API and entity resolver tests.

    `nodes` maps dcids to arcs; absent dcids return `None` and absent properties return `()`, so
    `node_arcs_many` answers a held node holding none of the properties it names with `()` for
    each, as the served `OriginGraphClient` answers a node its catalogue tables hold. `arcs`, `contained`, and `subjects` map lookup keys to results,
    with empty results for missing keys. `arc_subjects` maps `(dcid, property)`
    to every subject `node_arc_subjects` and `node_arc_subjects_many` serve,
    capped at `max_results` with `truncated` or `"capped"` set past it. `arc_targets` maps dcids to
    `{property: targets}` for `node_arc_targets_many`, with absent dcids and
    properties as in `nodes`, and `node_all_arc_targets_many` answers every property of that
    map with a target, `None` for a dcid with none. Names combine `name` then `alternateName`,
    deduplicated. `calls` counts calls by method, and `arc_target_reads` records the
    `(individual_probe_budget, cached)` of each `node_arc_targets_many` call.
    """

    def __init__(
        self,
        *,
        nodes: Mapping[str, Mapping[str, tuple[str, ...]]] | None = None,
        arcs: Mapping[tuple[str, str], list[str]] | None = None,
        contained: Mapping[tuple[str, str], list[str]] | None = None,
        subjects: Mapping[tuple[str, str], SubjectPage] | None = None,
        arc_subjects: Mapping[tuple[str, str], Sequence[ArcSubject]] | None = None,
        arc_targets: Mapping[str, Mapping[str, Sequence[ArcTarget]]] | None = None,
    ) -> None:
        self._nodes = nodes or {}
        self._arcs = arcs or {}
        self._contained = contained or {}
        self._subjects = subjects or {}
        self._arc_subjects = arc_subjects or {}
        self._arc_targets = arc_targets or {}
        self.arc_target_reads: list[tuple[int | None, bool]] = []
        self.calls: dict[str, int] = {
            "node_arcs_many": 0,
            "node_names_many": 0,
            "resolve_by_arc": 0,
            "child_places_batch": 0,
            "node_subjects": 0,
            "node_arc_subjects": 0,
            "node_arc_subjects_many": 0,
            "node_arc_targets_many": 0,
            "node_all_arc_targets_many": 0,
        }

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> NodeArcsByDcid:
        self.calls["node_arcs_many"] += 1
        result: NodeArcsByDcid = {}
        for dcid in dcids:
            entry = self._nodes.get(dcid)
            result[dcid] = (
                None
                if entry is None
                else {prop: tuple(dict.fromkeys(entry.get(prop, ()))) for prop in properties}
            )
        return result

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        self.calls["resolve_by_arc"] += 1
        return {name: list(dict.fromkeys(self._arcs.get((arc, name), []))) for name in names}

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        self.calls["node_names_many"] += 1
        return {
            dcid: tuple(
                dict.fromkeys(
                    value
                    for prop in ("name", "alternateName")
                    for value in self._nodes.get(dcid, {}).get(prop, ())
                )
            )
            for dcid in dict.fromkeys(dcids)
        }

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        self.calls["node_subjects"] += 1
        return self._subjects.get((dcid, property), SubjectPage(dcids=(), truncated=False))

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        self.calls["node_arc_subjects"] += 1
        subjects = tuple(self._arc_subjects.get((dcid, property), ()))
        return ArcSubjectPage(
            subjects=subjects[:max_results], truncated=len(subjects) > max_results
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        self.calls["node_arc_subjects_many"] += 1
        result: dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]] = {}
        for dcid in dict.fromkeys(dcids):
            subjects = tuple(self._arc_subjects.get((dcid, property), ()))
            if len(subjects) > max_results:
                result[dcid] = (subjects[:max_results], "capped")
            else:
                result[dcid] = (subjects, "complete")
        return result

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        cached: bool = True,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        self.calls["node_arc_targets_many"] += 1
        self.arc_target_reads.append((individual_probe_budget, cached))
        result: dict[str, dict[str, tuple[ArcTarget, ...]] | None] = {}
        for dcid in dict.fromkeys(dcids):
            entry = self._arc_targets.get(dcid)
            result[dcid] = (
                None if entry is None else {prop: tuple(entry.get(prop, ())) for prop in properties}
            )
        return result

    def node_all_arc_targets_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        self.calls["node_all_arc_targets_many"] += 1
        return {
            dcid: {
                prop: tuple(targets)
                for prop, targets in self._arc_targets.get(dcid, {}).items()
                if targets
            }
            or None
            for dcid in dict.fromkeys(dcids)
        }

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        *,
        child_type: str,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        self.calls["child_places_batch"] += 1
        return {
            parent: list(dict.fromkeys(self._contained.get((parent, child_type), [])))
            for parent in parent_dcids
        }


def make_resolver(shared: SharedResolver, *, graph: FakeGraphNodeReader) -> EntityResolver:
    """Build an `EntityResolver` with the shared resolver and test graph."""
    return EntityResolver(
        graph=graph, shared=shared, codes=CodeIndexCodes(get_index), code_index=get_index
    )


type UnFault = Exception | Literal["repeat"]


class FakeUnGraph:
    """The UN deployment's `/v2/node` POST over `<-typeOf` listings. `listings` maps a kind to
    its pages of subjects, each subject answered as one wire entry per provenance (one with no
    `provenanceId` for a subject with none), and page `i` carries the token `"{kind}-{i + 1}"`
    unless it is the last. `faults` maps the index of a request to what it answers in place of
    its page: an exception to raise, or `"repeat"` for the kind's first page, whose token the
    listing has been given by then. `requests` records each request as `(kind, nextToken)`."""

    def __init__(
        self,
        listings: Mapping[str, Sequence[Sequence[ArcSubject]]],
        *,
        faults: Mapping[int, UnFault] | None = None,
    ) -> None:
        self._listings = listings
        self._faults = dict(faults or {})
        self.requests: list[tuple[str, str | None]] = []

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        assert path == "/v2/node"
        assert payload["property"] == "<-typeOf"
        (kind,) = payload["nodes"]
        token = payload.get("nextToken")
        index = len(self.requests)
        self.requests.append((kind, token))
        fault = self._faults.get(index)
        if isinstance(fault, Exception):
            raise fault
        pages = self._listings.get(kind, ((),))
        page = 0 if token is None or fault == "repeat" else int(token.rsplit("-", 1)[1])
        body: dict = {"data": {kind: {"arcs": {"typeOf": {"nodes": _wire_entries(pages[page])}}}}}
        if page + 1 < len(pages):
            body["nextToken"] = f"{kind}-{page + 1}"
        return body


def _wire_entries(subjects: Iterable[ArcSubject]) -> list[dict]:
    entries: list[dict] = []
    for subject in subjects:
        name = {"name": subject.names[0]} if subject.names else {}
        provenances: Iterable[str | None] = subject.provenances or (None,)
        for provenance in provenances:
            entry = {"dcid": subject.dcid, **name}
            if provenance is not None:
                entry["provenanceId"] = provenance
            entries.append(entry)
    return entries


GRAPH_REFRESH_PRINCIPAL = "graph-fixture-refresh"
GRAPH_REFRESH_HEADERS = service_headers(GRAPH_REFRESH_PRINCIPAL)


def native_graph_app(**surface_options: object) -> FastAPI:
    """Use the production Graph lifecycle and mount the native routes on its cell."""
    cell = GraphDepsCell()
    outer = create_app([graph_surface(deps_cell=cell, **surface_options)])
    mount_v2(
        outer,
        build_v2_app(
            [RouteGroup.GRAPH],
            graph_deps=cell,
            read_principals=granting({GRAPH_REFRESH_PRINCIPAL: Grant.refresh}),
        ),
    )
    return outer


def native_graph_client(**surface_options: object) -> TestClient:
    """Use a fake reader unless a test has supplied one, with real first-party admission."""
    surface_options.setdefault("graph", FakeGraphNodeReader())
    return TestClient(
        native_graph_app(**surface_options),
        headers=GRAPH_REFRESH_HEADERS,
        raise_server_exceptions=False,
    )


@pytest.fixture
def mount_native_graph(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Select authenticated Graph reads for tests of the composed factory."""
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    held = {GRAPH_REFRESH_PRINCIPAL: Grant.refresh}
    for name, value in principal_environment(held).items():
        monkeypatch.setenv(name, value)
    with accepting_test_tokens():
        yield


def wait_until(condition: Callable[[], bool], *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition still false after the timeout"
        time.sleep(0.01)
