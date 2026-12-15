# Step 5 offline regression probes

Run from the root of `apis` at `95021b288c25b479a8b90f61ab16bdb5e5520571` with its test environment installed. This uses the checked-in ambiguous-name scenario and the re-asks the replay records for it (`_readings_pair` in `tests/scripts/test_replay_v1_v2.py`), the real schema and comparison, and the in-process HTTP app. The search cell, ledger, and definition store use the route tests' doubles. The app has all four route groups mounted. These requests need no live model, database, or graph. The route 5 probe tests registration only.

```sh
PYTHONPATH=. SEARCH_GRAPH_BASE=https://graph.offline.invalid .venv/bin/python - <<'PY'
import asyncio
import logging

import httpx

from dfo_apis.v2.mount import RouteGroup, build_v2_app
from scripts.replay_v1_v2 import failures, judge, load_approved, report
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.test_route import _cell, _services, _validator, call
from tests.scripts.test_replay_v1_v2 import _changed_reading

logging.disable(logging.CRITICAL)
entries = load_approved()
for change in ("original", "dataset", "sentence", "partial"):
    v1, v2, reasks = _changed_reading(change)
    _validator("Answer").validate(v2)
    pair = {"status": 200, "v1": v1, "v2": v2, "reasks": reasks}
    result = report({"sample": pair}, entries)
    errors = failures(
        result, allow_unreplayable=[], required=["name_readings_as_candidates"]
    )
    print(change, judge(v1, v2, entries, reasks=reasks).verdict, errors)


async def probe():
    ledger = Ledger()
    app = build_v2_app(
        list(RouteGroup),
        search_deps=_cell(),
        search_answers=_services(Definitions(), ledger),
        release_id=lambda: "a" * 64,
    )
    body = {"parts": [{"text": "aid", "steps": [{}]}]}
    try:
        _validator("AnswerRequest").validate(body)
        print("schema accepts")
    except Exception as exc:
        print("schema refuses", type(exc).__name__)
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

Observed at that commit.

```text
original approved []
dataset unapproved ['1 unapproved', 'name_readings_as_candidates judged no pair']
sentence unapproved ['1 unapproved', 'name_readings_as_candidates judged no pair']
partial unapproved ['1 unapproved', 'name_readings_as_candidates judged no pair']
schema refuses ValidationError
buffer 400 request_invalid
stream 400 request_invalid
counts []
edit 404 not_found
```

The recorded pair passes. The changed dataset, sentence and missing partial flag each fail on their own, through the reading they change; `test_each_candidate_of_an_ambiguous_name_is_v1s_own_answer_to_its_reading` pins the same three and two more. The step with no operation fails schema validation and answers `400 request_invalid` on both forms before any count. The synthetic base is unknown to the definition store, so the edit answers `404`; a successful edit journey needs a stored base.
