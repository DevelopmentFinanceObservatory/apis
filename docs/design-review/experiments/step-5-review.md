# Step 5 offline regression probes

Run from the root of `apis` at `16076a037fcc119809f1778ed1e7410e5fbc6c04` with its test environment installed. This uses the checked-in ambiguous-name scenario, the real schema and comparison, and the in-process HTTP app. The search cell, ledger, and definition store use the route tests' doubles. The app has all four route groups mounted. These requests need no live model, database, or graph. The route 5 probe tests registration only.

```sh
SEARCH_GRAPH_BASE=https://graph.offline.invalid .venv/bin/python - <<'PY'
import asyncio
import logging

import httpx

from dfo_apis.v2.mount import RouteGroup, build_v2_app
from scripts.replay_v1_v2 import failures, judge, load_approved, report
from tests.apis.v2.answer.test_route import (
    Definitions, Ledger, _cell, _services, _validator, call,
)
from tests.scripts.test_replay_v1_v2 import _readings_pair

logging.disable(logging.CRITICAL)
entries = load_approved()
for change in ("original", "dataset", "sentence", "partial"):
    v1, v2 = _readings_pair()
    part = v2["parts"][0]
    candidate = part["candidates"][0]
    if change == "dataset":
        new_id = "spec_" + "a" * 32
        assert new_id != candidate["dataset"]["id"]
        candidate["dataset"].update(id=new_id, href=f"/v2/datasets/{new_id}")
    elif change == "sentence":
        candidate["sentence"] = "A different country"
    elif change == "partial":
        assert part.pop("partial") is True
    _validator("Answer").validate(v2)
    result = report({"sample": {"status": 200, "v1": v1, "v2": v2}}, entries)
    errors = failures(
        result, allow_unreplayable=[], required=["name_readings_as_candidates"]
    )
    print(change, judge(v1, v2, entries).verdict, errors)


async def probe():
    ledger = Ledger()
    app = build_v2_app(
        list(RouteGroup),
        search_deps=_cell(),
        search_answers=_services(Definitions(), ledger),
        release_id=lambda: "a" * 64,
    )
    body = {"parts": [{"text": "aid", "steps": [{}]}]}
    _validator("AnswerRequest").validate(body)
    for sse in (False, True):
        reply = await call(app, body, sse=sse)
        print("stream" if sse else "buffer", reply.status, reply.json()["code"])
    print("counts", ledger.counted)
    edit = {"base": "spec_" + "a" * 32, "set": {"roles": {"provider": ["country/FRA"]}}}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v2/datasets", json=edit)
        print("edit", response.status_code, response.json()["code"])


asyncio.run(probe())
PY
```

Observed on 15 December 2026.

```text
original approved []
dataset approved []
sentence approved []
partial approved []
buffer 500 internal_error
stream 500 internal_error
counts [1, 1]
edit 404 not_found
```

The empty lists mean the required ambiguity check reported no failures. The changed dataset, sentence, and missing partial flag should each fail independently. The invalid operation should fail validation with a 400 response before any count. Once step 4 serves route 5, use a real stored base for the successful edit journey. The synthetic ID here only distinguishes a missing handler from a dataset lookup.
