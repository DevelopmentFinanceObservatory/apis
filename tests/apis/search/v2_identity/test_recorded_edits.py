"""Every edit a recorded answer offers is one route 5 stores.

Each answer of the contract's recorded client scenarios is projected as route 4 projects it,
and each edit its parts offer posts to route 5 over a store holding the recorded bases, all
spec1, under the packaged taxonomy. A `set` and `clear` edit applies to the base's import,
and a scope option edit (`options`) compiles over the coverage of the release the tests
bind, the release route 4 checked it against.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.response import DefinitePart, Resolution
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.named import named_dataset
from dfo_apis.v2.answer.projection import project
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from tests.apis.search.v2_identity.test_offered_edits import _Admitted, _offered
from tests.apis.v2.answer.conftest import CONTEXT
from tests.apis.v2.answer.test_projection import _recorded_responses
from tests.apis.v2.options_support import StoredDatasets


def _recorded() -> tuple[dict[str, StoredDefinition], list[dict[str, Any]]]:
    """The spec1 bases of the recorded scenario answers, as the registry stores them, and the
    edits their projected answers offer."""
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
                # A scenario with a placeholder id, which no store holds.
                continue
            stored[dataset_id] = StoredDefinition(
                spec_id=dataset_id,
                schema_version=1,
                identity=recomputed.identity,
                identity_bytes=recomputed.identity_bytes,
                identity_digest=recomputed.identity_digest,
                identity_version="spec1",
            )
        for part in project(response, context=CONTEXT).get("parts") or []:
            offered += [edit for _, edit in _offered(part)]
    return stored, offered


def test_every_edit_a_recorded_answer_offers_stores_on_route_5():
    stored, offered = _recorded()
    runtime = SimpleNamespace(
        store=StoredDatasets(stored), admission=_Admitted(), request_scope=nullcontext
    )
    client = TestClient(build_v2_app([RouteGroup.DATASETS], datasets=runtime))  # type: ignore[arg-type]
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
