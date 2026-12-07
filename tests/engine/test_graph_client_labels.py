"""Tests code-index label overrides across single and batch graph lookups."""

from dataclasses import dataclass

import pytest

import dfo_data_tools.datacommons.graph.transport
import search.engine.clients.graph_client as graph_client_module
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY
from search.engine.clients.graph_client import LiveGraphClient
from search.engine.errors import EngineInputError, GraphInfraError
from search.engine.region.refs import confirm_dcids_present


@dataclass(frozen=True)
class _FakeCodeRow:
    label: str


class _FakeCodeIndex:
    """Implements the `code_by_dcid` method used by the label override."""

    def __init__(self, rows: dict[str, str]):
        self._rows = rows

    def code_by_dcid(self, dcid: str) -> _FakeCodeRow | None:
        label = self._rows.get(dcid)
        return _FakeCodeRow(label=label) if label is not None else None


def test_node_labels_batch_prefers_code_index_label_over_raw_graph_name(monkeypatch) -> None:
    """A code-index label replaces the graph label with its code-system suffix removed."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "CRSTypeOfFinance110": {
                    "arcs": {"name": {"nodes": [{"value": "standard grant (CRS Finance)"}]}}
                }
            }
        }

    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", fake_post
    )
    monkeypatch.setattr(
        graph_client_module,
        "get_index",
        lambda: _FakeCodeIndex({"CRSTypeOfFinance110": "standard grant"}),
    )
    client = LiveGraphClient(base="http://fake")

    result = client.node_labels_batch(["CRSTypeOfFinance110"])

    assert result == {"CRSTypeOfFinance110": "standard grant"}


def test_node_labels_batch_leaves_non_code_dcid_label_unchanged(monkeypatch) -> None:
    """Dcids absent from the code index keep the graph label."""

    def fake_post(self, path, payload, *, deadline=None):
        return {
            "data": {
                "country/KEN": {"arcs": {"name": {"nodes": [{"value": "Kenya"}]}}},
            }
        }

    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", fake_post
    )
    monkeypatch.setattr(
        graph_client_module,
        "get_index",
        lambda: _FakeCodeIndex({"CRSTypeOfFinance110": "standard grant"}),
    )
    client = LiveGraphClient(base="http://fake")

    result = client.node_labels_batch(["country/KEN"])

    assert result == {"country/KEN": "Kenya"}


def test_node_label_and_node_labels_batch_agree_when_label_populates_cache(monkeypatch) -> None:
    """Single and batch lookups share the cache and code-index label."""
    post_called = []

    def fake_post(self, path, payload, *, deadline=None):
        post_called.append(payload)
        return {
            "data": {
                "CRSTypeOfFinance110": {
                    "arcs": {"name": {"nodes": [{"value": "standard grant (CRS Finance)"}]}}
                }
            }
        }

    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", fake_post
    )
    monkeypatch.setattr(
        graph_client_module,
        "get_index",
        lambda: _FakeCodeIndex({"CRSTypeOfFinance110": "standard grant"}),
    )
    client = LiveGraphClient(base="http://fake")

    single = client.node_label("CRSTypeOfFinance110")
    assert single == "standard grant"
    assert len(post_called) == 1

    batch = client.node_labels_batch(["CRSTypeOfFinance110"])
    assert batch == {"CRSTypeOfFinance110": "standard grant"}
    assert len(post_called) == 1, "the cache node_label populated must serve node_labels_batch"
    assert single == batch["CRSTypeOfFinance110"]


def test_node_label_and_node_labels_batch_agree_when_batch_populates_cache(monkeypatch) -> None:
    """Batch and single lookups share the cache and code-index label."""
    post_called = []

    def fake_post(self, path, payload, *, deadline=None):
        post_called.append(payload)
        return {
            "data": {
                "CRSTypeOfFinance110": {
                    "arcs": {"name": {"nodes": [{"value": "standard grant (CRS Finance)"}]}}
                }
            }
        }

    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", fake_post
    )
    monkeypatch.setattr(
        graph_client_module,
        "get_index",
        lambda: _FakeCodeIndex({"CRSTypeOfFinance110": "standard grant"}),
    )
    client = LiveGraphClient(base="http://fake")

    batch = client.node_labels_batch(["CRSTypeOfFinance110"])
    assert batch == {"CRSTypeOfFinance110": "standard grant"}
    assert len(post_called) == 1

    single = client.node_label("CRSTypeOfFinance110")
    assert single == "standard grant"
    assert len(post_called) == 1, "the cache node_labels_batch populated must serve node_label"
    assert single == batch["CRSTypeOfFinance110"]


def test_node_labels_batch_index_override_applies_to_cached_labels_too(monkeypatch) -> None:
    """The code-index override also corrects labels already in cache."""

    def fake_post(self, path, payload, *, deadline=None):
        raise AssertionError("no POST expected: dcid is already cached")

    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", fake_post
    )
    monkeypatch.setattr(
        graph_client_module,
        "get_index",
        lambda: _FakeCodeIndex({"CRSTypeOfFinance110": "standard grant"}),
    )
    client = LiveGraphClient(base="http://fake")
    client._client._ours._nodes._label_cache[(UNKNOWN_KEY, "CRSTypeOfFinance110")] = (
        "standard grant (CRS Finance)"
    )

    result = client.node_labels_batch(["CRSTypeOfFinance110"])

    assert result == {"CRSTypeOfFinance110": "standard grant"}


def _nigeria_answers(*answers: dict):
    """A `post` answering the n-th request with `answers[n]` (the last one repeating)."""
    calls: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(list(payload["nodes"]))
        return {"data": answers[min(len(calls), len(answers)) - 1]}

    return fake_post


_NIGERIA = {"country/NGA": {"arcs": {"name": {"nodes": [{"value": "Nigeria"}]}}}}


def _confirm(client: LiveGraphClient) -> dict[str, str]:
    return confirm_dcids_present(
        {"destination": ["country/NGA"]},
        read=client.node_labels_batch,
        pointer_for=lambda group, _absent: f"/entities/{group}",
    )


def test_a_posted_place_the_read_drops_once_is_confirmed(monkeypatch) -> None:
    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport,
        "post",
        _nigeria_answers({}, _NIGERIA),
    )
    monkeypatch.setattr(graph_client_module, "get_index", lambda: _FakeCodeIndex({}))

    assert _confirm(LiveGraphClient(base="http://fake")) == {"country/NGA": "Nigeria"}


def test_a_posted_place_the_read_drops_twice_is_a_retryable_infra_error(monkeypatch) -> None:
    """A read that leaves a posted place out, and leaves it out of the retry too, failed, so
    `confirm_dcids_present` raises `GraphInfraError` (a retryable 503)."""
    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport, "post", _nigeria_answers({})
    )
    monkeypatch.setattr(graph_client_module, "get_index", lambda: _FakeCodeIndex({}))

    with pytest.raises(GraphInfraError):
        _confirm(LiveGraphClient(base="http://fake"))


def test_a_posted_place_the_graph_answers_empty_is_an_invalid_role_ref(monkeypatch) -> None:
    monkeypatch.setattr(
        dfo_data_tools.datacommons.graph.transport.GraphTransport,
        "post",
        _nigeria_answers({"country/NGA": {}}),
    )
    monkeypatch.setattr(graph_client_module, "get_index", lambda: _FakeCodeIndex({}))

    with pytest.raises(EngineInputError) as raised:
        _confirm(LiveGraphClient(base="http://fake"))

    assert (raised.value.code, raised.value.status) == ("invalid_role_ref", 422)
