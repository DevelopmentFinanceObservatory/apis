"""Route 4's `base` body without `text`: the described part of a stored dataset, buffered and
streamed, over the offline engine, a fake dataset store and a model that fails when called."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.v2.contract import document
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.naming import write_named
from tests.apis.search.test_v2_dataset_options import (
    _GTM,
    _PURPOSE,
    ANY_DONOR_TO_GUATEMALA,
    GERMANY_TO_GUATEMALA,
    UNKNOWN,
    Rig,
    _aid_identity,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    rig,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import (
    SPEC_ID,
    Definitions,
    Ledger,
    Reply,
    _assert_contract,
    _assert_stream_equals_buffer,
    _both,
    _drained,
    _services,
    call,
)


def _app(rig: Rig, definitions: Definitions, ledger: Ledger):
    return build_v2_app(
        [RouteGroup.SEARCH],
        datasets=rig.datasets.runtime(),
        search_deps=rig.cell,
        search_answers=_services(definitions, ledger),
    )


def _base(dataset_id: str) -> dict[str, Any]:
    return {"base": dataset_id}


def test_a_base_alone_is_its_described_part_on_both_transports(rig: Rig):
    definitions, ledger = Definitions(), Ledger()
    buffered, streamed = _both(_app(rig, definitions, ledger), _base(GERMANY_TO_GUATEMALA.spec_id))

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
    reply = asyncio.run(call(_app(rig, Definitions(), ledger), _base(GERMANY_TO_GUATEMALA.spec_id)))

    assert reply.status == 200, reply.body
    assert rig.llm.calls == []
    assert ledger.reserved == 0
    assert ledger.counted == []
    limit = document()["x-limits"]["anonymous"]["read-heavy"]["minute"]
    assert reply.headers["x-ratelimit-limit"] == str(limit)


def test_the_rows_written_are_the_ids_the_base_answer_names(rig: Rig):
    definitions = Definitions()
    _, streamed = _both(_app(rig, definitions, Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))

    result = streamed.events()[-1][1]
    named = set(SPEC_ID.findall(json.dumps(result)))
    assert GERMANY_TO_GUATEMALA.spec_id in named
    assert definitions.written == named


def test_a_base_alone_reads_the_part_route_7_kept(rig: Rig):
    """A coverage part route 7 kept serves the base body, and the answer is the one a
    describe without coverage gives."""
    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
    after_route_7 = asyncio.run(
        call(_app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))
    )
    assert rig.describes == [True]

    rig.generation.advance("g2")
    alone = asyncio.run(
        call(_app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))
    )
    assert rig.describes == [True, False]
    assert after_route_7.json() == alone.json()


def test_an_id_an_answer_named_and_nobody_built_opens_on_route_4_and_route_7(rig: Rig):
    """An alternative an answer named has a definition row and no registry row until a route
    looks it up and promotes the row."""
    alternative = ANY_DONOR_TO_GUATEMALA.spec_id
    del rig.datasets.stored[alternative]
    document = _aid_identity({"destination": [_GTM]})
    write_named(
        rig.datasets,
        {alternative: DefinitionRow(identity_version="spec1", definition=document)},
    )

    reply = asyncio.run(call(_app(rig, Definitions(), Ledger()), _base(alternative)))

    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    assert part["dataset"]["id"] == alternative
    assert rig.datasets.stored[alternative].identity_version == "spec1"
    with rig.v2() as v2:
        assert _page(_options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE))


def test_route_7_promotes_a_definition_row_on_its_first_lookup(rig: Rig):
    alternative = ANY_DONOR_TO_GUATEMALA.spec_id
    del rig.datasets.stored[alternative]
    document = _aid_identity({"destination": [_GTM]})
    write_named(
        rig.datasets,
        {alternative: DefinitionRow(identity_version="spec1", definition=document)},
    )

    with rig.v2() as v2:
        assert _page(_options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE))
    assert alternative in rig.datasets.stored


@pytest.mark.parametrize(
    ("dataset_id", "status", "code"),
    [
        pytest.param(UNKNOWN, 404, "dataset_unknown", id="unregistered"),
        pytest.param("ops_" + "0" * 32, 404, "dataset_unknown", id="old-id-unmapped"),
    ],
)
def test_a_base_route_4_cannot_describe_is_a_problem_on_both_transports(
    rig: Rig, dataset_id: str, status: int, code: str
):
    definitions = Definitions()
    buffered, streamed = _both(_app(rig, definitions, Ledger()), _base(dataset_id))

    assert (buffered.status, buffered.json()["code"]) == (status, code)
    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "error"]
    assert (events[-1][1]["status"], events[-1][1]["code"]) == (status, code)
    _assert_contract(streamed)
    assert definitions.calls == []
    assert rig.llm.calls == []


def test_a_quarantined_base_answers_identity_quarantined(rig: Rig):
    rig.datasets.quarantined.add(GERMANY_TO_GUATEMALA.spec_id)
    reply = asyncio.run(
        call(_app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))
    )
    assert (reply.status, reply.json()["code"]) == (409, "identity_quarantined")
    assert rig.describes == []


def test_a_base_without_the_datasets_surface_answers_service_unavailable(rig: Rig):
    app = build_v2_app(
        [RouteGroup.SEARCH], search_deps=rig.cell, search_answers=_services(Definitions(), Ledger())
    )

    async def run() -> Reply:
        reply = await call(app, _base(GERMANY_TO_GUATEMALA.spec_id))
        await _drained()
        return reply

    reply = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")


def test_a_base_with_an_old_id_the_map_holds_answers_the_new_ids_part_without_a_redirect(rig: Rig):
    rig.datasets.id_map[GERMANY_TO_GUATEMALA.spec_id] = ANY_DONOR_TO_GUATEMALA.spec_id
    buffered, streamed = _both(
        _app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id)
    )

    assert (buffered.status, streamed.status) == (200, 200)
    _assert_stream_equals_buffer(buffered, streamed)
    (part,) = buffered.json()["parts"]
    assert part["dataset"]["id"] == ANY_DONOR_TO_GUATEMALA.spec_id


def test_route_7_keeps_its_308_for_an_old_id_the_map_holds(rig: Rig):
    rig.datasets.id_map[GERMANY_TO_GUATEMALA.spec_id] = ANY_DONOR_TO_GUATEMALA.spec_id
    with rig.v2() as v2:
        moved = v2.get(
            f"/v2/datasets/{GERMANY_TO_GUATEMALA.spec_id}/options",
            params={"role": "provider"},
            follow_redirects=False,
        )
    assert moved.status_code == 308
    assert moved.headers["location"].startswith(
        f"/v2/datasets/{ANY_DONOR_TO_GUATEMALA.spec_id}/options?"
    )
