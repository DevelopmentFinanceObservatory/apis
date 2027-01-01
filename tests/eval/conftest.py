from __future__ import annotations

import pytest

from dfo_apis.search.runtime.errors import GraphReadFailure
from dfo_data_tools.datacommons.graph.wire.facets import Facet


class StubGraphClient:
    def __init__(
        self,
        known_dcids: set[str] | None = None,
        facets: dict[tuple[str, str], list[Facet]] | None = None,
    ):
        self.known_dcids: set[str] = known_dcids or set()
        self.facets: dict[tuple[str, str], list[Facet]] = facets or {}
        self.exists_batch_calls: list[list[str]] = []

    def exists_batch(self, dcids: list[str]) -> set[str]:
        self.exists_batch_calls.append(dcids)
        return {dcid for dcid in dcids if dcid in self.known_dcids}

    def observation_facets_batch(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> dict[str, dict[str, list[Facet]]]:
        return {
            sv: {e: self.facets[sv, e] for e in entities if (sv, e) in self.facets}
            for sv in stat_vars
        }


class RaisingGraphClient:
    """`error` defaults to the read failure the live client raises."""

    def __init__(self, error: Exception | None = None):
        self.error = error or GraphReadFailure("graph error: network unavailable")

    def exists_batch(self, dcids: list[str]) -> set[str]:
        raise self.error

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False):
        raise self.error


@pytest.fixture
def stub_graph():
    return StubGraphClient()


@pytest.fixture
def raising_graph():
    return RaisingGraphClient()


def make_worked_example_response() -> dict:
    from tests.conftest import _build_worked_example_response

    return _build_worked_example_response()


@pytest.fixture
def worked_example_response() -> dict:
    return make_worked_example_response()
