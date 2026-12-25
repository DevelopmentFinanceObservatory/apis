"""The block that refuses a build of a content under any id of it (`dataset_ids.build_block`), over
stored definitions held in memory."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.datasets.identities import dataset_ids
from dfo_apis.datasets.serving.builds.keeping import import_refusal
from dfo_apis.datasets.serving.builds.publication import blocked_build_problem
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.database.v2_versions import KnownDataset
from dfo_apis.stores.specs.runtime import import_search_query, registry_bytes
from dfo_data_tools.indexes.binding.release import ReleaseNotBound

_WDI, _CENSUS = "dc/base/WorldDevelopmentIndicators", "dc/base/Kenya_Census"
_BLOCKED = "cv_" + "a" * 32


def _growth(source: str | None = None) -> bytes:
    """GDP growth, which several datasets publish and the code index elects none for."""
    query = import_search_query(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "EconomicActivity",
                "measured_property": "amount",
                "stat_type": "growthRate",
            },
            "slots": [
                {
                    "property": "activitySource",
                    "binding": {"state": "value", "ref": "GrossDomesticProduction"},
                }
            ],
            "entities": {"observationAbout": ["country/KEN"]},
            "requested_window": {"kind": "all"},
        }
    )
    facets = {} if source is None else {"provenance": {"state": "value", "ref": source}}
    return registry_bytes({**query, "facets": facets})


_DEFINITIONS = {
    "plain": _growth(),
    "wdi": _growth(_WDI),
    "census": _growth(_CENSUS),
    "from_wdi": json.dumps({"inputs": {"a": "wdi"}}).encode(),
}


class _Transaction:
    """Answers the reads of `build_block` and `import_blocks`: the datasets `blocked`, the sources
    each latest version `read` and each version taken down `withdrawn` did, and one derived dataset.
    It counts the statements."""

    def __init__(
        self,
        blocked: Collection[str],
        read: Mapping[str, str],
        withdrawn: Mapping[str, str] | None = None,
    ) -> None:
        self.blocked, self.read, self.statements = blocked, read, 0
        self.withdrawn = read if withdrawn is None else withdrawn

    def fetch_all(self, sql: str, params: Any = ()) -> list[dict[str, Any]]:
        self.statements += 1
        if sql.startswith("SELECT dataset_id, version_id FROM datasets.dataset_block"):
            return [{"dataset_id": each, "version_id": _BLOCKED} for each in self.blocked]
        if "ORDER BY b.lifted_at IS NOT NULL" in sql:
            return [self._block(each) for each in params[0] if each in self.blocked]
        if sql.endswith("SELECT DISTINCT dataset_id FROM tree"):
            below = [{"dataset_id": "wdi"}] if params[0] == ["from_wdi"] else []
            return [{"dataset_id": params[0][0]}, *below]
        if sql.startswith("WITH read_as("):
            read = self.withdrawn if "unnest" in sql else self.read
            return [
                {
                    "dataset_id": each,
                    "trace": {"facets": [{"axis": "provenance", "ref": read[each]}]},
                }
                for each in params[0]
                if each in read
            ]
        assert "SELECT named, dataset_id FROM own" in sql
        return []

    def fetch_one(self, sql: str, params: Any = ()) -> dict[str, Any] | None:
        self.statements += 1
        for each in params[0]:
            if each in self.blocked:
                return self._block(each)
        return None

    def _block(self, dataset: str) -> dict[str, Any]:
        return vars(DatasetBlock(dataset, _BLOCKED, "version_withdrawn", "ops", datetime.now(UTC)))


@pytest.fixture(autouse=True)
def _stored(monkeypatch: pytest.MonkeyPatch) -> None:
    def known(_tx: object, ids: Mapping[str, Collection[str]]) -> list[KnownDataset]:
        return [
            KnownDataset(id=each, ids=frozenset({each}), definitions=(("2", _DEFINITIONS[each]),))
            for each in ids
        ]

    monkeypatch.setattr(
        dataset_ids,
        "v2_versions",
        SimpleNamespace(
            known_datasets=known,
            latest_traces=dataset_ids.v2_versions.latest_traces,
            recorded_traces=dataset_ids.v2_versions.recorded_traces,
        ),
    )


@pytest.mark.parametrize(
    ("dataset", "blocked", "sources", "refused"),
    [
        ("wdi", "plain", None, True),
        ("plain", "wdi", [_WDI], True),
        ("plain", "wdi", [_CENSUS], False),
        ("plain", "census", [_WDI], False),
        ("census", "plain", None, False),
        ("from_wdi", "plain", None, True),
    ],
)
def test_a_build_is_refused_by_a_block_on_the_same_content_from_the_same_source(
    dataset: str, blocked: str, sources: list[str] | None, refused: bool
) -> None:
    """`plain` names no source, and its latest version read the World Development Indicators."""
    tx = _Transaction([blocked], {"plain": _WDI})

    problem = blocked_build_problem(tx, dataset, read_at=None, sources=sources)

    assert (problem is not None) is refused
    if problem is not None:
        assert (problem["status"], problem["code"]) == (410, "version_withdrawn")
        assert _BLOCKED in str(problem["detail"])


@pytest.mark.parametrize(("dataset", "refused"), [("wdi", True), ("census", False)])
def test_a_block_covers_the_source_of_the_version_taken_down(dataset: str, refused: bool) -> None:
    """The latest version of `plain` read another source than the one taken down."""
    tx = _Transaction(["plain"], {"plain": _CENSUS}, {"plain": _WDI})

    assert (dataset_ids.build_block(tx, dataset) is not None) is refused


@pytest.mark.parametrize(
    ("source", "refused"), [(_WDI, True), (_CENSUS, False)], ids=["same", "other"]
)
def test_an_old_frame_of_the_same_content_is_no_import(source: str, refused: bool) -> None:
    tx = _Transaction(["wdi"], {})

    refusal = import_refusal(tx, "plain", sources=[source])

    assert (refusal is not None) is refused
    if refusal is not None:
        assert refusal.pairs == {("wdi", _BLOCKED)}
        assert import_refusal(tx, "plain", sources=[source], accepted=refusal.pairs) is None


def test_a_definition_that_cannot_be_read_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(_DEFINITIONS, "unread", b"{}")
    for source in (_WDI, _CENSUS):
        dataset_ids.build_block(_Transaction(["unread"], {}), "plain", sources=[source])
        dataset_ids.build_block(_Transaction(["wdi"], {}), "unread", sources=[source])

    lines = [
        vars(record)
        for record in caplog.records
        if "dataset_definition_unread" in str(vars(record))
    ]
    assert len(lines) == 1
    assert lines[0]["levelname"] == "ERROR"
    assert all(word in str(lines[0]) for word in ("unread", "reason"))


def test_a_build_asks_one_question_while_nothing_is_blocked() -> None:
    tx = _Transaction([], {})
    assert blocked_build_problem(tx, "plain", read_at=None) is None
    assert tx.statements == 1


@pytest.mark.unbound_release
def test_a_build_that_cannot_compare_contents_is_no_build_that_nothing_refuses() -> None:
    with pytest.raises(ReleaseNotBound):
        blocked_build_problem(_Transaction(["wdi"], {}), "plain", read_at=None)
