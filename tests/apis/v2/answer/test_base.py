"""Route 4's `base` body without `text`: the described part of a stored dataset, buffered and
streamed, over the offline engine, a fake dataset store and a model that fails when called."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from dfo_apis.v2.contract import document
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from tests.apis.search.test_v2_dataset_options import (
    _PURPOSE,
    GERMANY_TO_GUATEMALA,
    UNKNOWN,
    VERSION_2,
    Rig,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    rig,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import (
    SPEC_ID,
    Ledger,
    Namer,
    Reply,
    _assert_contract,
    _assert_stream_equals_buffer,
    _both,
    _drained,
    _services,
    call,
)


def _app(rig: Rig, namer: Namer, ledger: Ledger):
    return build_v2_app(
        [RouteGroup.SEARCH],
        datasets=rig.datasets.runtime(),
        search_deps=rig.cell,
        search_answers=_services(namer, ledger),
    )


def _base(dataset_id: str) -> dict[str, Any]:
    return {"base": dataset_id}


def test_a_base_alone_is_its_described_part_on_both_transports(rig: Rig):
    namer, ledger = Namer(), Ledger()
    buffered, streamed = _both(_app(rig, namer, ledger), _base(GERMANY_TO_GUATEMALA.spec_id))

    assert (buffered.status, streamed.status) == (200, 200)
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    assert [kind for kind, _ in streamed.events()] == [
        "accepted",
        "interpretation",
        "part",
        "result",
    ]
    (part,) = buffered.json()["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == GERMANY_TO_GUATEMALA.spec_id
    assert "edit" not in part
    # The second request is served from the kept part: one describe, without coverage.
    assert rig.describes == [False]


def test_a_base_alone_calls_no_model_reserves_no_spend_and_meters_read_heavy(rig: Rig):
    ledger = Ledger()
    reply = asyncio.run(call(_app(rig, Namer(), ledger), _base(GERMANY_TO_GUATEMALA.spec_id)))

    assert reply.status == 200, reply.body
    assert rig.llm.calls == []
    assert ledger.reserved == 0
    assert ledger.counted == []
    limit = document()["x-limits"]["anonymous"]["read-heavy"]["minute"]
    assert reply.headers["x-ratelimit-limit"] == str(limit)


def test_the_rows_written_are_the_ids_the_base_answer_names(rig: Rig):
    namer = Namer()
    _, streamed = _both(_app(rig, namer, Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))

    result = streamed.events()[-1][1]
    named = set(SPEC_ID.findall(json.dumps(result)))
    assert GERMANY_TO_GUATEMALA.spec_id in named
    assert namer.written == named


def test_a_base_alone_reads_the_part_route_7_kept(rig: Rig):
    """A coverage part route 7 kept serves the base body, and the answer is the one a
    describe without coverage gives."""
    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
    after_route_7 = asyncio.run(
        call(_app(rig, Namer(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))
    )
    assert rig.describes == [True]

    rig.generation.advance("g2")
    alone = asyncio.run(call(_app(rig, Namer(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id)))
    assert rig.describes == [True, False]
    assert after_route_7.json() == alone.json()


@pytest.mark.parametrize(
    ("dataset_id", "status", "code"),
    [
        pytest.param(UNKNOWN, 404, "dataset_unknown", id="unregistered"),
        pytest.param("ops_" + "0" * 32, 404, "dataset_unknown", id="old-id-unmapped"),
        pytest.param(VERSION_2.spec_id, 404, "not_found", id="not-describable"),
    ],
)
def test_a_base_route_4_cannot_describe_is_a_problem_on_both_transports(
    rig: Rig, dataset_id: str, status: int, code: str
):
    namer = Namer()
    buffered, streamed = _both(_app(rig, namer, Ledger()), _base(dataset_id))

    assert (buffered.status, buffered.json()["code"]) == (status, code)
    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "error"]
    assert (events[-1][1]["status"], events[-1][1]["code"]) == (status, code)
    _assert_contract(streamed)
    assert namer.calls == []
    assert rig.llm.calls == []


def test_a_quarantined_base_answers_identity_quarantined(rig: Rig):
    rig.datasets.quarantined.add(GERMANY_TO_GUATEMALA.spec_id)
    reply = asyncio.run(call(_app(rig, Namer(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id)))
    assert (reply.status, reply.json()["code"]) == (409, "identity_quarantined")
    assert rig.describes == []


def test_a_base_without_the_datasets_surface_answers_service_unavailable(rig: Rig):
    app = build_v2_app(
        [RouteGroup.SEARCH], search_deps=rig.cell, search_answers=_services(Namer(), Ledger())
    )

    async def run() -> Reply:
        reply = await call(app, _base(GERMANY_TO_GUATEMALA.spec_id))
        await _drained()
        return reply

    reply = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
