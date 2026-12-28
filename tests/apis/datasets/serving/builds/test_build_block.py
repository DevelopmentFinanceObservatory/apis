"""The block that refuses a build of a content under any id of it (`dataset_ids.build_block`), over
stored definitions held in memory."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from dfo_apis.datasets.identities import dataset_ids
from dfo_apis.datasets.serving.builds.admission import build_refusal
from dfo_apis.datasets.serving.builds.keeping import import_refusal
from dfo_apis.search.families.dataset_content import stored_names
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.specs.runtime import import_search_query, registry_bytes
from dfo_data_tools.indexes.binding.release import ReleaseNotBound

_WDI, _CENSUS = "dc/base/WorldDevelopmentIndicators", "dc/base/Kenya_Census"
_BLOCKED, _LIFTED = "cv_" + "a" * 32, "cv_" + "b" * 32


def _growth(source: str | None = None, *, unit: Mapping[str, object] | None = None) -> bytes:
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
    if unit is not None:
        facets["unit"] = {"state": "value", "request": unit}
    return registry_bytes({**query, "facets": facets})


_DEFINITIONS = {
    "plain": _growth(),
    "wdi": _growth(_WDI),
    "census": _growth(_CENSUS),
    "wdi_current": _growth(_WDI, unit={"currency": "USD", "prices": "current"}),
    "wdi_constant": _growth(
        _WDI, unit={"currency": "EUR", "prices": "constant", "base_year": 2022}
    ),
    "from_wdi": json.dumps({"inputs": {"a": "wdi"}}).encode(),
}


class _Transaction:
    """Answers the reads of `build_block` and `import_blocks`: the datasets `blocked`, the sources
    each latest version `read` and each version taken down `withdrawn` did, one derived dataset,
    and the names of the World Development Indicators that a `lifted` block of `plain` keeps. It
    counts the statements."""

    def __init__(
        self,
        blocked: Collection[str],
        read: Mapping[str, str],
        withdrawn: Mapping[str, str] | None = None,
        *,
        lifted: bool = False,
    ) -> None:
        self.lifted = lifted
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
        if sql.startswith("SELECT b.dataset_id, to_jsonb(b) "):
            asked = (
                params[0]
                if len(params) == 1
                else [d for d, v in zip(*params[1:], strict=True) if v == _LIFTED]
            )
            if not self.lifted or "plain" not in asked:
                return []
            names = stored_names(_DEFINITIONS["plain"], "2", sources=[_WDI])
            return [{"dataset_id": "plain", "names": sorted(names)}]
        if sql.startswith("SELECT spec_id, identity_version, identity_bytes "):
            return [
                {"spec_id": each, "identity_version": "2", "identity_bytes": _DEFINITIONS[each]}
                for each in params[0]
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


@pytest.mark.parametrize(
    ("dataset", "blocked", "sources", "refused"),
    [
        ("wdi", "plain", None, True),
        ("plain", "wdi", [_WDI], True),
        ("plain", "wdi", [_CENSUS], False),
        ("plain", "census", [_WDI], False),
        ("census", "plain", None, False),
        ("from_wdi", "plain", None, True),
        ("wdi", "wdi_current", None, True),
        ("plain", "wdi_current", [_WDI], True),
        ("wdi_constant", "wdi_current", None, True),
        ("wdi_constant", "census", None, False),
    ],
)
def test_a_build_is_refused_by_a_block_on_the_same_content_from_the_same_source(
    dataset: str, blocked: str, sources: list[str] | None, refused: bool
) -> None:
    """`plain` names no source, and its latest version read the World Development Indicators."""
    tx = _Transaction([blocked], {"plain": _WDI})

    refusal = build_refusal(tx, dataset, sources=sources)

    assert (refusal is not None) is refused
    if refusal is not None:
        assert (refusal.problem["status"], refusal.problem["code"]) == (410, "version_withdrawn")
        assert _BLOCKED in str(refusal.problem["detail"])


@pytest.mark.parametrize(("dataset", "refused"), [("wdi", True), ("census", False)])
def test_a_block_covers_the_source_of_the_version_taken_down(dataset: str, refused: bool) -> None:
    """The latest version of `plain` read another source than the one taken down."""
    tx = _Transaction(["plain"], {"plain": _CENSUS}, {"plain": _WDI})

    assert (dataset_ids.build_block(tx, dataset) is not None) is refused


@pytest.mark.parametrize(("dataset", "blocked"), [("wdi", "plain"), ("plain", "wdi")])
def test_the_names_of_a_lifted_block_refuse_no_build(dataset: str, blocked: str) -> None:
    """`plain` reads the census now, and its block for the other source was lifted."""
    tx = _Transaction([blocked], {"plain": _CENSUS}, lifted=True)

    assert dataset_ids.build_block(tx, dataset) is None


@pytest.mark.parametrize(
    ("source", "refused"), [(_WDI, True), (_CENSUS, False)], ids=["same", "other"]
)
@pytest.mark.parametrize("blocked", ["wdi", "wdi_constant"])
def test_an_old_frame_of_the_same_content_is_no_import(
    blocked: str, source: str, refused: bool
) -> None:
    tx = _Transaction([blocked], {})

    refusal = import_refusal(tx, "plain", sources=[source])

    assert (refusal is not None) is refused
    if refusal is not None:
        assert refusal.pairs == {(blocked, _BLOCKED)}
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
    assert build_refusal(tx, "plain") is None
    assert tx.statements == 1


@pytest.mark.unbound_release
def test_a_build_that_cannot_compare_contents_is_no_build_that_nothing_refuses() -> None:
    with pytest.raises(ReleaseNotBound):
        build_refusal(_Transaction(["wdi"], {}), "plain")
