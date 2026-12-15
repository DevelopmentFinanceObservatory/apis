"""Route 4's `base` body without `text`: the described part of a stored dataset, buffered and
streamed, over the offline engine, a fake dataset store and a model that fails when called."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import json
import time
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
    VERSION_2,
    Rig,
    _aid_identity,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    identity_version_2,  # noqa: F401  (fixture)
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
    assert ledger.daily == {"read-heavy": 1}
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


def test_route_6_and_route_7_serve_a_definition_row_and_register_nothing(rig: Rig):
    alternative = ANY_DONOR_TO_GUATEMALA.spec_id
    del rig.datasets.stored[alternative]
    document = _aid_identity({"destination": [_GTM]})
    write_named(
        rig.datasets,
        {alternative: DefinitionRow(identity_version="spec1", definition=document)},
    )

    with rig.v2(groups=(RouteGroup.SEARCH, RouteGroup.DATASETS)) as v2:
        assert _page(_options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE))
        dataset = v2.get(f"/v2/datasets/{alternative}")

    assert dataset.status_code == 200, dataset.text
    assert dataset.json() == {
        "id": alternative,
        "kind": "base",
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{alternative}/versions"},
    }
    assert alternative not in rig.datasets.stored
    assert rig.datasets.registered == {}


def test_a_refusal_naming_its_base_writes_the_bases_row(rig: Rig, identity_version_2):
    definitions = Definitions()
    buffered, streamed = _both(_app(rig, definitions, Ledger()), _base(VERSION_2.spec_id))

    assert (buffered.status, streamed.status) == (200, 200)
    (part,) = buffered.json()["parts"]
    assert part["refusal"]["code"] == "description_unavailable"
    assert set(SPEC_ID.findall(json.dumps(part["refusal"]))) == {VERSION_2.spec_id}
    assert definitions.written == {VERSION_2.spec_id}
    row = definitions.rows[VERSION_2.spec_id]
    assert (row["identity_version"], row["definition"]) == (2, json.loads(VERSION_2.identity_bytes))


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


_CV = "cv_" + "0" * 32


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", ""),
        ("GET", "/options?role=provider"),
        ("POST", "/versions"),
        ("GET", "/versions"),
        ("GET", f"/versions/{_CV}"),
        ("GET", f"/versions/{_CV}/data"),
    ],
    ids=["route-6", "route-7", "route-8", "route-9", "route-10", "route-11"],
)
@pytest.mark.parametrize(
    "old_id",
    [GERMANY_TO_GUATEMALA.spec_id, "ops_" + "0" * 32],
    ids=["spec-v1", "ops"],
)
def test_routes_6_to_11_keep_their_308_for_an_old_id_the_map_holds(
    rig: Rig, old_id: str, method: str, path: str
):
    rig.datasets.id_map[old_id] = ANY_DONOR_TO_GUATEMALA.spec_id
    with rig.v2(groups=(RouteGroup.SEARCH, RouteGroup.DATASETS)) as v2:
        moved = v2.request(
            method,
            f"/v2/datasets/{old_id}{path}",
            content="{}",
            follow_redirects=False,
            headers={"Content-Type": "application/json"},
        )
    assert moved.status_code == 308
    assert moved.headers["location"] == f"/v2/datasets/{ANY_DONOR_TO_GUATEMALA.spec_id}{path}"


def test_route_6_answers_not_found_for_an_unmapped_id_outside_the_grammar(rig: Rig):
    with rig.v2(groups=(RouteGroup.SEARCH, RouteGroup.DATASETS)) as v2:
        refused = v2.get(f"/v2/datasets/ops_{'0' * 32}")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


def test_a_describe_past_the_hard_deadline_ends_the_base_answer_there(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The describe runs under route 4's one budget and ends at its hard deadline."""
    from dfo_apis.v2.answer import described as described_module
    from tests.apis.v2.answer.test_route import short_budget

    built = short_budget(monkeypatch, soft=0.2, hard=0.5)
    budgets: list[object] = []

    async def slow(definition, *, context, option_coverage=False, budget=None):
        budgets.append(budget)
        await asyncio.sleep(30)
        raise AssertionError("the describe outlived its deadline")

    monkeypatch.setattr(described_module, "describe_resolution", slow)

    async def run() -> tuple[Reply, float]:
        started = time.monotonic()
        reply = await call(_app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id))
        await _drained()
        return reply, time.monotonic() - started

    reply, took = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert took < 1.5
    assert budgets == built
    assert len(built) == 1
