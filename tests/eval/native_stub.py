"""A stand-in for the app the eval drivers score: `/v2` answers that name one recipient, and
the dataset and member reads the checks make of them."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

OPENAPI: dict[str, Any] = json.loads(
    (Path(__file__).parents[2] / "src/dfo_apis/v2/openapi.json").read_text(encoding="utf-8")
)
RECIPIENTS = {f"spec_{n:032x}": place for n, place in enumerate(("country/ETH", "country/KEN"), 1)}
"""The recipient each stub dataset's definition binds."""
OTHER_ETHIOPIA = f"spec_{3:032x}"
"""A second dataset whose definition binds Ethiopia."""
RECIPIENTS[OTHER_ETHIOPIA] = "country/ETH"


def _answer(release: str, status: str, part: dict[str, Any]) -> dict[str, Any]:
    return {
        "release": release,
        "question": "health ODA",
        "status": status,
        "parts": [{"index": 0, "status": status, "sentence": "Health ODA.", **part}],
        "as_of": "2026-01-01",
    }


def ethiopia(release: str = "") -> dict[str, Any]:
    """A definite answer naming Ethiopia as the recipient."""
    return _definite(release, f"spec_{1:032x}")


def kenya(release: str = "") -> dict[str, Any]:
    """A definite answer naming Kenya as the recipient."""
    return _definite(release, f"spec_{2:032x}")


def other_ethiopia(release: str = "") -> dict[str, Any]:
    """`ethiopia` from another dataset."""
    return _definite(release, OTHER_ETHIOPIA)


def _definite(release: str, dataset: str) -> dict[str, Any]:
    place = RECIPIENTS[dataset]
    part = {
        "dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"},
        "names": [{"kind": "recipient", "node": place, "label": place, "origin": "asked"}],
        "members": {"count": 1, "served": 1},
        "coverage": {"kind": "breadth", "rows": 2, "rows_exact": True, "series": 1},
    }
    return _answer(release, "definite", part)


def no_data(release: str = "") -> dict[str, Any]:
    refusal = {"code": "no_observations", "action": "stop"}
    return _answer(release, "no_data", {"refusal": refusal, "tokens": [], "names": []})


def degraded(body: dict[str, Any]) -> dict[str, Any]:
    """`body` with its part marked partial, as an answer cut by its deadline is."""
    return {**body, "parts": [{**part, "partial": True} for part in body["parts"]]}


def problem(status: int, code: str) -> dict[str, Any]:
    return {
        "type": f"https://problems.example/{code}",
        "title": code,
        "status": status,
        "detail": code,
        "code": code,
        "action": "stop",
    }


def read_dataset(dataset_id: str) -> Mapping[str, Any]:
    """The stub dataset's record, whose definition binds its recipient."""
    definition = {
        "identity_version": 2,
        "shape": {"measure": "amount", "population_type": "FinancialFlow"},
        "roles": {"recipient": [RECIPIENTS[dataset_id]]},
    }
    return {"id": dataset_id, "kind": "base", "definition": definition}


def read_members(dataset_id: str, definition: Mapping[str, Any]) -> list[str]:
    """The one statistical variable every stub dataset serves."""
    return ["Amount_FinancialFlow"]


def stub_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the stub datasets' definitions and members to `ScoreContext.for_case`."""
    monkeypatch.setattr("search.eval.v2_datasets.dataset_reader", lambda _url: read_dataset)
    monkeypatch.setattr(
        "search.eval.v2_members.members_reader", lambda _url, *, principal: read_members
    )
