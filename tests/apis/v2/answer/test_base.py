"""Route 4's `base` body without `text`: the described part of a stored dataset, buffered and
streamed, over the offline engine, a fake dataset store and a model that fails when called."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import json
import time
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_apis.contract import document
from dfo_apis.search.models.response import DefinitePart
from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_apis.v2.answer import base as base_module
from dfo_apis.v2.answer.described import PARTS
from dfo_apis.v2.answer.identity_entry import base_definition
from dfo_apis.v2.answer.projection import Projected
from dfo_apis.v2.edits import edited_definition
from dfo_apis.v2.limits.ledger import CallerSpendExhausted, Share
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.naming import write_named
from tests.apis.search import test_whole_total_bind_e2e as whole_totals
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.test_v2_dataset_options import (
    _GTM,
    _PURPOSE,
    ANY_DONOR_TO_GUATEMALA,
    DERIVED,
    GERMANY_TO_GUATEMALA,
    PINNED,
    UNKNOWN,
    Rig,
    _aid_identity,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    no_families,  # noqa: F401  (fixture)
    rig,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import (
    PRINCIPAL_HEADER,
    PUBLISH,
    SPEC_ID,
    Definitions,
    Ledger,
    Reply,
    Withdrawn,
    _assert_contract,
    _assert_stream_equals_buffer,
    _both,
    _drained,
    _services,
    call,
)
from tests.apis.v2.options_support import stored_definition
from tests.apis.v2.support import fake_graph_checks
from tests.fixtures import make_resolver


def _app(rig: Rig, definitions: Definitions, ledger: Ledger):
    return build_v2_app(
        [RouteGroup.SEARCH],
        datasets=rig.datasets.runtime(graph=rig.graph),
        search_deps=rig.cell,
        search_answers=_services(definitions, ledger),
        edit_checks=fake_graph_checks(rig.graph),
    )


def _base(dataset_id: str) -> dict[str, Any]:
    return {"base": dataset_id}


def test_a_base_alone_is_its_described_part_on_both_transports(rig: Rig):
    """It needs no model, so it is answered with the caller's model spend used."""
    definitions = Definitions()
    ledger = Ledger(
        refusal=CallerSpendExhausted(share=Share.ANONYMOUS, reset_seconds=60, in_flight=False)
    )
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
    answer = buffered.json()
    (part,) = answer["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == GERMANY_TO_GUATEMALA.spec_id
    assert "edit" not in part
    # The describe posts no words: the question is the base id, and no departure is a
    # closest match to a question.
    assert answer["question"] == part["question"] == GERMANY_TO_GUATEMALA.spec_id
    assert "closest_match" not in {d["code"] for d in part.get("departures", [])}
    # The second request is served from the kept part: one describe, without coverage.
    assert rig.describes == [False]


def test_a_total_of_every_donor_says_how_the_answers_own_edit_lists_each(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    whole_totals.coverage(monkeypatch)
    asked = {"entities": [whole_totals.TO_ETHIOPIA], "variable": whole_totals.VARIABLE}
    with admitting("spec1"):
        identity = whole_totals._part(whole_totals._resolve(asked)).spec.definition.identity
    total = stored_definition(identity.model_dump(mode="json", exclude_none=True))
    rig.datasets.stored[total.spec_id] = total
    graph = whole_totals.whole_total_graph()
    rig.cell.set(
        replace(
            rig.cell.get(),
            graph=graph,
            resolver=make_resolver(graph),
            materialise_graph=member_walk_reader(graph),
        ),
        request_scope=nullcontext,
    )

    app = _app(rig, Definitions(), Ledger())
    reply = asyncio.run(call(app, _base(total.spec_id)))

    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    (departure,) = [d for d in part["departures"] if d["code"] == "whole_total_read"]
    assert departure["edit"] == {
        "base": total.spec_id,
        "set": {"open_roles": ["provider"]},
        "clear": ["roles.provider"],
    }
    assert departure["detail"].endswith("To list each donor, use the edit offered with this note.")
    assert departure["detail"] in part["sentence"]
    assert "open_roles" not in reply.json()["sentence"] + part["sentence"] + departure["detail"]

    by_donor = identity.model_dump(mode="json", exclude_none=True)
    del by_donor["entities"]["origin"]
    listed = stored_definition(by_donor | {"open_roles": ["origin"]})
    rig.datasets.stored[listed.spec_id] = listed
    _, edited = edited_definition(
        base_definition(total), departure["edit"], base_id=total.spec_id, rules=runtime_rules()
    )
    # A side opened now leaves group totals out of its list.
    assert json.loads(edited) == {**base_definition(listed), "party_totals": "left_out"}
    (each,) = asyncio.run(call(app, _base(listed.spec_id))).json()["parts"]
    assert each["coverage"]["series"] > 1
    assert "whole_total_read" not in {d["code"] for d in each["departures"]}


def test_a_base_whose_dataset_is_withdrawn_shows_no_figure_from_a_kept_part(rig: Rig):
    """The describe is kept from before the takedown or the naming of a row, and serves the answer
    that follows it."""
    dataset_id = GERMANY_TO_GUATEMALA.spec_id
    app = _app(rig, Definitions(), Ledger())
    before = asyncio.run(call(app, _base(dataset_id))).json()
    deps = replace(rig.cell.get(), withdrawn_datasets=Withdrawn(dataset_id))
    rig.cell.set(deps, request_scope=nullcontext)

    after = asyncio.run(call(app, _base(dataset_id))).json()

    assert rig.describes == [False]
    codes = [{w["code"] for w in body["parts"][0].get("warnings", [])} for body in (before, after)]
    assert ["observations_withdrawn" in found for found in codes] == [False, True]
    assert after["parts"][0]["dataset"] == before["parts"][0]["dataset"]

    (kept,) = PARTS._entries.values()
    assert isinstance(kept.part, DefinitePart)
    rows = frozenset(
        WithheldRows(version_id="cv_other", stat_var=member.ref.ref.removeprefix("dcid:"))
        for member in kept.part.spec.resolved.members
    )
    deps = replace(deps, withdrawn_datasets=Withdrawn(rows=rows))
    rig.cell.set(deps, request_scope=nullcontext)
    named = asyncio.run(call(app, _base(dataset_id))).json()
    assert rig.describes == [False]
    assert "observations_withdrawn" in {w["code"] for w in named["parts"][0]["warnings"]}


def test_with_identity_version_2_off_route_4_answers_a_base_alone(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The base and route 7 only read what is stored. A question would store the definitions it
    names, so it is refused before it is charged, and so is an alternative of the base's answer
    that names another dataset. No route takes an edit then, so neither answer offers one."""
    other = "spec_" + "b" * 32
    checked = base_module.project_checked

    async def with_alternatives(*args: Any, **kwargs: Any) -> Projected:
        projected = await checked(*args, **kwargs)
        for part in projected.answer["parts"]:
            part["alternatives"] = [
                {"relation": "source", "label": "A", "dataset": {"id": other}},
                {"relation": "ask", "label": "B", "ask": {"question": "ODA to Kenya"}},
                *part.get("alternatives", []),
            ]
        return projected

    dataset_id = GERMANY_TO_GUATEMALA.spec_id
    on = _app(rig, Definitions(), Ledger())
    offered = asyncio.run(call(on, _base(dataset_id))).json()["parts"][0]["alternatives"]
    listed = _page(_options(TestClient(on), GERMANY_TO_GUATEMALA, "recipient"))
    assert any("edit" in each for each in offered) and any(each["edits"] for each in listed)
    monkeypatch.setattr(base_module, "project_checked", with_alternatives)
    monkeypatch.setattr(runtime, "opens_new_definitions", lambda: False)
    definitions, ledger = Definitions(), Ledger()
    app = _app(rig, definitions, ledger)

    base = asyncio.run(call(app, _base(dataset_id)))
    asked = [
        asyncio.run(call(app, body, sse=sse))
        for body in ({"question": "ODA to Kenya"}, {"parts": [{"variable_text": "ODA"}]})
        for sse in (False, True)
    ]
    options = _options(TestClient(app), GERMANY_TO_GUATEMALA, "recipient")

    assert base.status == 200, base.body
    (part,) = base.json()["parts"]
    assert part["dataset"]["id"] == dataset_id
    first, *rest = part["alternatives"]
    assert first["label"] == "B"
    assert rest and not any("edit" in each for each in rest)
    refused = [each for each in rest if each.get("available") is False]
    assert {each["reason"] for each in refused} >= {"service_unavailable"}
    assert definitions.written == {dataset_id}
    assert [(r.status, r.json()["code"]) for r in asked] == [(503, "service_unavailable")] * 4
    assert {r.headers["retry-after"] for r in asked} == {"3600"}
    assert (rig.llm.calls, ledger.counted) == ([], [])
    assert [each["id"] for each in _page(options)] == [each["id"] for each in listed]
    assert not any(each["edits"] for each in _page(options))


def test_a_base_with_skip_cache_describes_again_past_a_kept_part(rig: Rig):
    """The first base keeps its described part; the same base with `skip_cache`, from the
    publish principal, neither reads nor keeps it and describes again."""
    app = _app(rig, Definitions(), Ledger())
    body = _base(GERMANY_TO_GUATEMALA.spec_id)

    async def run() -> list[Reply]:
        return [
            await call(app, body),
            await call(app, body | {"skip_cache": True}, headers={PRINCIPAL_HEADER: PUBLISH}),
        ]

    kept, skipped = asyncio.run(run())
    assert (kept.status, skipped.status) == (200, 200)
    assert rig.describes == [False, False]
    assert skipped.json()["parts"] == kept.json()["parts"]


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


def test_a_base_alone_describes_with_the_reads_an_answer_shows(rig: Rig):
    """A coverage part route 7 kept has no observations or skills, which a base answer reads,
    so the base body describes again and keeps its own part for the next base body."""
    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
    first, again = (
        asyncio.run(call(_app(rig, Definitions(), Ledger()), _base(GERMANY_TO_GUATEMALA.spec_id)))
        for _ in range(2)
    )
    assert rig.describes == [True, False]
    assert first.json() == again.json()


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
        "as_input": {
            "columns": [
                {"name": "crsPurpose", "state": "summed"},
                {"name": "crsTypeOfFinance", "state": "summed"},
                {"name": "crsTypeOfFlow", "state": "summed"},
                {"name": "provider", "state": "unstated"},
                {"name": "recipient", "state": "single"},
            ],
            "kind": "points",
            "spans": False,
            "one_period": False,
            "values": "figures",
            "depth": 0,
        },
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{alternative}/versions"},
    }
    assert alternative not in rig.datasets.stored
    assert rig.datasets.registered == {}


def test_a_derived_base_is_refused_and_its_refusal_writes_the_bases_row(rig: Rig, no_families):
    definitions = Definitions()
    buffered, streamed = _both(_app(rig, definitions, Ledger()), _base(DERIVED.spec_id))

    assert (buffered.status, streamed.status) == (200, 200)
    (part,) = buffered.json()["parts"]
    assert part["refusal"]["code"] == "description_unavailable"
    assert "derived" in part["refusal"]["detail"]
    assert part["refusal"]["next"][0] == {
        "method": "GET",
        "href": f"/v2/datasets/{DERIVED.spec_id}",
    }
    assert set(SPEC_ID.findall(json.dumps(part["refusal"]))) == {DERIVED.spec_id}
    assert definitions.written == {DERIVED.spec_id}
    row = definitions.rows[DERIVED.spec_id]
    assert (row["identity_version"], row["definition"]) == (2, json.loads(DERIVED.identity_bytes))
    assert rig.describes == []


def test_a_base_of_one_named_variable_is_refused_as_a_part(rig: Rig, no_families):
    rig.datasets.stored[PINNED.spec_id] = PINNED
    buffered, streamed = _both(_app(rig, Definitions(), Ledger()), _base(PINNED.spec_id))

    assert (buffered.status, streamed.status) == (200, 200)
    (part,) = buffered.json()["parts"]
    assert part["refusal"]["code"] == "description_unavailable"
    assert rig.describes == []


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
        [RouteGroup.SEARCH],
        search_deps=rig.cell,
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(rig.graph),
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
        ("GET", "/options?axis=provider"),
        ("POST", "/versions"),
        ("GET", "/versions"),
    ],
    ids=["route-6", "route-7", "route-8", "route-9"],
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


@pytest.mark.parametrize("path", [f"/versions/{_CV}", f"/versions/{_CV}/data"])
@pytest.mark.parametrize(
    "old_id",
    [GERMANY_TO_GUATEMALA.spec_id, "ops_" + "0" * 32],
    ids=["spec-v1", "ops"],
)
def test_routes_10_and_11_name_the_moved_to_dataset_for_a_version_of_an_old_id_with_no_row(
    rig: Rig, old_id: str, path: str
):
    """A version is read by its own row (`known.resolve_version`), so a version of a mapped
    old id with no row answers `404 version_unknown` with `next` naming the moved-to dataset."""
    rig.datasets.id_map[old_id] = ANY_DONOR_TO_GUATEMALA.spec_id
    with rig.v2(groups=(RouteGroup.SEARCH, RouteGroup.DATASETS)) as v2:
        refused = v2.get(f"/v2/datasets/{old_id}{path}", follow_redirects=False)
    assert (refused.status_code, refused.json()["code"]) == (404, "version_unknown")
    assert refused.json()["next"] == [
        {"method": "GET", "href": f"/v2/datasets/{ANY_DONOR_TO_GUATEMALA.spec_id}"}
    ]


def test_route_6_answers_not_found_for_an_unmapped_id_outside_the_grammar(rig: Rig):
    with rig.v2(groups=(RouteGroup.SEARCH, RouteGroup.DATASETS)) as v2:
        refused = v2.get(f"/v2/datasets/ops_{'0' * 32}")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


def test_a_describe_past_the_hard_deadline_ends_the_base_answer_there(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The describe runs under route 4's one budget and ends at its hard deadline.

    The describe sleeps 30 s, so a run that waits it out takes at least 30 s; the 15 s bound
    tells the two apart however loaded the runner is.
    """
    from dfo_apis.v2.answer import described as described_module
    from tests.apis.v2.answer.test_route import short_budget

    built = short_budget(monkeypatch, soft=0.2, hard=0.5)
    budgets: list[object] = []

    async def slow(definition, *, budget=None, **_asked):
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
    assert took < 15
    assert budgets == built
    assert len(built) == 1
