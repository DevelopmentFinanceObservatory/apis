from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from dfo_apis import contract
from dfo_apis.search.models.response import DefinitePart, Resolution
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.named import named_dataset
from dfo_apis.v2.answer.projection import project, project_named
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.naming import write_named
from tests.apis.search.v2_identity.test_offered_edits import _Admitted, _offered
from tests.apis.v2.answer.conftest import CONTEXT
from tests.apis.v2.answer.test_projection import _recorded_responses
from tests.apis.v2.options_support import StoredDatasets


def _recorded() -> tuple[dict[str, StoredDefinition], list[dict[str, Any]]]:
    stored: dict[str, StoredDefinition] = {}
    offered: list[dict[str, Any]] = []
    for case, response in _recorded_responses():
        if "/" not in case or not isinstance(response, Resolution):
            continue
        for part_v1 in response.parts:
            if not isinstance(part_v1, DefinitePart):
                continue
            dataset_id, document = named_dataset(part_v1.spec)
            recomputed = recompute_identity(document)
            if recomputed.spec_id != dataset_id:
                # A placeholder id, which no store has.
                continue
            stored[dataset_id] = StoredDefinition(
                spec_id=dataset_id,
                schema_version=1,
                identity=recomputed.identity,
                identity_bytes=recomputed.identity_bytes,
                identity_digest=recomputed.identity_digest,
                identity_version="spec1",
            )
        with edit_checks.unchecked():
            answer = project(response, context=CONTEXT)
        for part in answer.get("parts") or []:
            offered += [edit for _, edit in _offered(part)]
    return stored, offered


def _client(store: StoredDatasets) -> TestClient:
    runtime = SimpleNamespace(**vars(store.runtime()), admission=_Admitted())
    return TestClient(build_v2_app([RouteGroup.DATASETS], datasets=runtime))  # type: ignore[arg-type]


def test_every_edit_a_recorded_answer_offers_stores_on_route_5():
    stored, offered = _recorded()
    client = _client(StoredDatasets(stored))
    refused = []
    for edit in offered:
        assert edit["base"] in stored
        reply = client.post("/v2/datasets", json=edit)
        if reply.status_code not in (200, 201):
            refused.append((edit, reply.json()))
        else:
            assert reply.json()["definition"]["identity_version"] == 2
    assert sum("options" in edit for edit in offered) >= 15
    assert sum("set" in edit or "clear" in edit for edit in offered) >= 15
    assert refused == []


def test_every_source_a_recorded_answer_offers_is_an_edit_route_5_stores_or_a_stored_dataset():
    stored, _ = _recorded()
    store = StoredDatasets(stored)
    client = _client(store)
    actions = {"edit": 0, "dataset": 0}
    failed = []
    for case, response in _recorded_responses():
        if "/" not in case or not isinstance(response, Resolution):
            continue
        with edit_checks.unchecked():
            projected = project_named(response, context=CONTEXT)
        write_named(store, projected.named.unwritten(projected.answer))
        for part in projected.answer.get("parts") or []:
            for alternative in part.get("alternatives") or []:
                if alternative.get("axis") != "source" or alternative.get("active"):
                    continue
                if not alternative.get("available"):
                    assert "edit" not in alternative and "dataset" not in alternative
                    continue
                assert ("edit" in alternative) != ("dataset" in alternative), (case, alternative)
                if "edit" in alternative:
                    actions["edit"] += 1
                    reply = client.post("/v2/datasets", json=alternative["edit"])
                    ok = reply.status_code in (200, 201)
                else:
                    actions["dataset"] += 1
                    dataset_id = alternative["dataset"]["id"]
                    reply = client.get(f"/v2/datasets/{dataset_id}")
                    ok = reply.status_code == 200 and reply.json()["id"] == dataset_id
                if not ok:
                    failed.append((case, alternative["label"], reply.json()))
    assert failed == []
    assert actions["dataset"] >= 10, actions


def _example_actions() -> list[tuple[str, dict[str, Any]]]:
    """A POST `next` without a body is left out, since the caller writes it (`NextRequest.body`)."""
    found: list[tuple[str, dict[str, Any]]] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            if "method" in node and "href" in node and (node["method"] == "GET" or "body" in node):
                found.append((path, node))
            for key, value in node.items():
                if key == "edit":
                    found.append((path, {"method": "POST", "href": "/v2/datasets", "body": value}))
                else:
                    walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}/{i}")

    walk(contract.document()["components"]["examples"], "#/components/examples")
    return found


def test_every_example_action_in_the_contract_executes_on_routes_5_and_6():
    recorded, _ = _recorded()
    actions = _example_actions()
    named = sorted({i for _, a in actions for i in re.findall(r"spec_[0-9a-f]{32}", json.dumps(a))})
    stored = dict(zip(named, sorted(recorded), strict=False))
    assert len(actions) >= 3 and len(stored) == len(named)
    client = _client(StoredDatasets(recorded))
    refused = []
    for path, example in actions:
        action = json.loads(
            re.sub(r"spec_[0-9a-f]{32}", lambda m: stored[m[0]], json.dumps(example))
        )
        reply = client.request(action["method"], action["href"], json=action.get("body"))
        if reply.status_code == 400 and reply.json().get("code") == "request_invalid":
            refused.append((path, action, reply.json()))
    assert refused == []
