"""Every edit route 4 offers is one route 5 stores.

Route 4 describes a stored dataset (`{"base": id}`), and each `set` and `clear` edit its part
carries, on an alternative, a departure or an assumption, posts to route 5, which answers
`2xx`. Route 4 then describes the dataset route 5 stored, and the alternative whose edit it
was is active there. Route 7's entity picks post the same way. The datasets are route 7's CRS aid to Guatemala
(`test_v2_dataset_options`), stored at identity version 1 and as the open-donor dataset's
import at identity version 2 (`test_describe_routes`).
"""

# The tests take route 7's `rig` and the route 4 tests' fixtures by name, which F811 reads as a
# redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admitted
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.search.test_v2_dataset_options import (
    ANY_DONOR_TO_GUATEMALA,
    OPEN_DONOR_TO_GUATEMALA,
    Rig,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    rig,  # noqa: F401  (fixture)
)
from tests.apis.search.v2_identity.test_describe_routes import (
    _crs_family,  # noqa: F401  (autouse fixture: one family over the CRS five-tuple)
    open_donor_v2,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import Definitions, Ledger, _services, call
from tests.apis.v2.options_support import StoredDatasets, edit_of
from tests.apis.v2.support import fake_graph_checks


class _Admitted:
    """An admission that admits every request, with a full per-minute window."""

    async def admit(self, request: object, kind: object) -> Admitted:
        return Admitted(
            caller=V2Caller(tier=Tier.ANONYMOUS, key="unresolved"),
            window=Window(limit=20, used=1, reset_seconds=3),
        )


def _app(rig: Rig, store: StoredDatasets) -> Any:
    """Routes 4, 5 and 7 over `store` and the rig's engine."""
    # Route 5 checks role members and facet values against the graph the engine reads.
    deps = SimpleNamespace(graph=rig.graph, code_index=get_index())
    runtime = SimpleNamespace(
        store=store,
        admission=_Admitted(),
        request_scope=nullcontext,
        definition_deps=lambda: deps,
    )
    return build_v2_app(
        [RouteGroup.SEARCH, RouteGroup.DATASETS],
        datasets=runtime,  # type: ignore[arg-type]
        search_deps=rig.cell,
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(rig.graph),
    )


def _described(app: Any, dataset_id: str) -> dict[str, Any]:
    """Route 4's one part for `{"base": dataset_id}`."""
    reply = asyncio.run(call(app, {"base": dataset_id}))
    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    assert part["status"] == "definite", part
    return part


def _offered(part: dict[str, Any]) -> Iterator[tuple[dict[str, Any] | None, dict[str, Any]]]:
    """Each edit `part` offers, with the alternative that carries it, or `None` for the edit of
    a departure or an assumption."""
    for alternative in part.get("alternatives") or []:
        if "edit" in alternative:
            yield alternative, alternative["edit"]
    for member in ("departures", "assumptions"):
        for item in part.get(member) or []:
            if "edit" in item:
                yield None, item["edit"]


def _same(alternative: dict[str, Any]) -> tuple[Any, ...]:
    """What names `alternative` across answers: its relation and axis, and its option id,
    node or label."""
    name = alternative.get("id") or alternative.get("node") or alternative.get("label")
    return alternative["relation"], alternative.get("axis"), name


@pytest.mark.parametrize("version", [1, 2])
def test_every_set_and_clear_routes_4_and_7_offer_stores_and_describes_its_choice(
    rig: Rig, open_donor_v2: StoredDefinition, version: int
):
    """Route 4's `set` and `clear` edits, and route 7's entity picks, on a base at either
    identity version. Route 4 describes each stored dataset with the alternative active, or
    with the picked donor named as its provider."""
    bases = [ANY_DONOR_TO_GUATEMALA, OPEN_DONOR_TO_GUATEMALA] if version == 1 else [open_donor_v2]
    store = StoredDatasets({s.spec_id: s for s in [*rig.datasets.stored.values(), open_donor_v2]})
    app = _app(rig, store)
    client = TestClient(app)
    picks = 0
    for base in bases:
        for alternative, edit in _offered(_described(app, base.spec_id)):
            if "set" not in edit and "clear" not in edit:
                continue
            assert edit["base"] == base.spec_id
            reply = client.post("/v2/datasets", json=edit)
            assert reply.status_code in (200, 201), (edit, reply.text)
            part = _described(app, reply.json()["id"])
            if alternative is not None:
                (again,) = [a for a in part["alternatives"] if _same(a) == _same(alternative)]
                assert again["active"] is True, (edit, again)
        with rig.v2() as v2:
            donors = _page(_options(v2, base, "provider"))
        for donor in donors:
            reply = client.post("/v2/datasets", json=edit_of(donor))
            assert reply.status_code in (200, 201), (donor, reply.text)
            edited = reply.json()
            assert edited["definition"]["identity_version"] == 2
            assert edited["definition"]["roles"]["provider"] == [donor["id"]]
            names = _described(app, edited["id"])["names"]
            assert {"provider", donor["id"]} <= {
                v for n in names if n.get("kind") == "provider" for v in (n["kind"], n["node"])
            }
            picks += 1
    assert picks == 2 * len(bases)
