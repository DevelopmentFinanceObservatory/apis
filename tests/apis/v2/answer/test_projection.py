"""The v2 answer projection over recorded and offline engine answers.

Every projected answer is validated against the packaged contract's `Answer` schema, so a
drift between the projection and the contract fails here.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import logging
from functools import cache
from pathlib import Path
from typing import Any, get_args

import pytest
from dfo_spec_kit import identity
from pydantic import ValidationError

from dfo_apis.contract import code_rules
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.response import (
    RESOLVE_RESPONSE_ADAPTER,
    CandidatesPart,
    CatalogueAnswer,
    DeclinedAnswer,
    DefinitePart,
    Resolution,
    ResolveResponse,
    StudioRoute,
)
from dfo_apis.search.models.spec.resolved_facts import ResolvedScope
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import DeclinedReason, NoDataGate, NoDataReason
from dfo_apis.search.reading.words.unit_text import (
    BoundUnitRequest,
    UnitDefaultPolicy,
    bind_unit_text,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.parts.departures import departures_from_facts
from dfo_apis.search.retrieval.units.departures import conversion_period_fact, stale_trailing_fact
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.v2.answer import edits, projection, request_map, served_warnings
from dfo_apis.v2.answer.candidates import Mark, Reading, distinct_sentences
from dfo_apis.v2.answer.named import named_dataset
from dfo_apis.v2.answer.projection import (
    ALTERNATIVE_CAPS,
    QUALIFIER_DEPARTURES,
    project,
    project_named,
    refusal_code,
)
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_edit import public_v2
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from scripts.sentence_golden import golden_parts
from search.engine.events import ResponseEvent
from search.eval.cases import load_cases
from search.eval.runner import build_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import build_materialise_double, offline_events
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors
from tests.apis.v2.answer.recorded import (
    RECORDED_DIR,
    engine_answer,
    exchange_answers,
    restore_base_years,
)
from tests.apis.v2.answer.recorded_questions import (
    RECORDED_QUESTIONS,
    QuestionLLM,
    recorded_request,
)
from tests.apis.v2.support import contract

pytestmark = pytest.mark.usefixtures("unchecked_edits")

CONGO_CASE = "ent-congo-ambiguous"
PANEL_DIR = Path(__file__).parents[3] / "fixtures" / "sentence_panel"
_ENVELOPE = {"engine_build": "panel", "trace_id": "panel", "warnings": []}
_TAXONOMY = Path(__file__).parents[4] / "contract" / "identity-v2" / "taxonomy.fixture.json"
# A base of the fixture taxonomy's `flow` family, which publishes two datasets.
_FLOW_BASE: dict[str, Any] = {
    "identity_version": 2,
    "family": "flow",
    "shape": {"measure": "developmentFinanceFlow"},
    "roles": {"provider": ["country/DEU"], "recipient": ["country/KEN"]},
    "facets": {"provenance": "OECD_DAC2A"},
    "window": {"kind": "all"},
}


def _use_fixture_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contract's fixture taxonomy as the packaged rules an offered edit is checked by."""
    taxonomy = runtime.Taxonomy.model_validate_json(_TAXONOMY.read_bytes())
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    monkeypatch.setattr(runtime, "runtime_rules", lambda: rules)


@pytest.fixture
def fixture_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_fixture_rules(monkeypatch)


def _unstated(node: object) -> set[str]:
    """The code of every warning anywhere in `node` that has no sentence for a reader."""
    if isinstance(node, list):
        return set().union(*map(_unstated, node))
    if not isinstance(node, dict):
        return set()
    own = {w["code"] for w in node.get("warnings") or [] if not w.get("detail")}
    return own.union(*map(_unstated, node.values()))


def _panel() -> list[tuple[str, Resolution]]:
    out = []
    for path in sorted(PANEL_DIR.glob("*.jsonl.gz")):
        for text in gzip.decompress(path.read_bytes()).splitlines():
            line = json.loads(text)
            resolution = Resolution.model_validate(
                {
                    "query_echo": {
                        "entry_path": "raw_text",
                        "raw_query": line["query"],
                        "extract_skipped": False,
                    },
                    "diagnostics": _ENVELOPE,
                    "kind": "resolution",
                    "parts": [p.model_dump(mode="json") for p in golden_parts(line["parts"])],
                    "rendered_sentence": line["rendered_sentence"],
                    "sentence_plan": line["sentence_plan"],
                }
            )
            out.append((line["id"], resolution))
    return out


PANEL = _panel()


def test_the_panel_has_every_recorded_answer() -> None:
    assert len(PANEL) == 182


@pytest.mark.parametrize(("case", "response"), PANEL, ids=[case for case, _ in PANEL])
def test_a_panel_answer_projects_onto_the_contract(case: str, response: Resolution) -> None:
    answer = project(response, context=CONTEXT)
    assert _unstated(answer) == set()
    assert schema_errors(answer) == []
    assert [p["index"] for p in answer["parts"]] == list(range(len(response.parts)))
    refusals = [answer.get("refusal"), *(p.get("refusal") for p in answer["parts"])]
    assert {r["code"] for r in refusals if r} <= _ROUTE_REFUSAL_CODES


def _route_refusal_codes() -> frozenset[str]:
    return frozenset(contract()["paths"]["/v2/search/resolve"]["post"]["x-refusal-codes"])


_ROUTE_REFUSAL_CODES = _route_refusal_codes()


def test_every_code_the_engine_can_refuse_with_is_a_route_refusal_code() -> None:
    """Each declined reason, each no-data reason and each gate the projection can make a
    refusal code is listed on the answer route and registered."""
    codes = {
        *get_args(DeclinedReason),
        *(refusal_code({"reason": reason}) for reason in get_args(NoDataReason)),
        *(refusal_code({"reason": "no_observations", "gate": g}) for g in get_args(NoDataGate)),
    }
    assert codes - _ROUTE_REFUSAL_CODES == set()
    assert codes - contract()["x-problem-registry"].keys() == set()


def test_every_definition_row_of_the_panel_hashes_to_its_id() -> None:
    """A row that does not hash to its id never promotes, so a route answers 404 for an id
    an answer gave the client."""
    checked = 0
    for _, response in PANEL:
        projected = project_named(response, context=CONTEXT)
        for dataset_id, row in projected.named.rows_of(projected.answer).items():
            assert row.definition, dataset_id
            assert recompute_identity(row.definition).spec_id == dataset_id
            assert row.identity_version == row.definition.get(
                "identity_version", identity.IDENTITY_VERSION
            )
            checked += 1
    assert checked


PARSED_BODIES = {
    "debt-unknown-creditor": {
        "input": {
            "kind": "parsed",
            "parts": [
                {
                    "variable_text": "debt",
                    "entities": [
                        {"text": "Zambia"},
                        {"text": "Bondholders", "role_text": "creditor"},
                    ],
                }
            ],
        }
    }
}


@cache
def _offline(case_id: str) -> ResolveResponse | None:
    if case_id in PARSED_BODIES:
        body = PARSED_BODIES[case_id]
    elif case_id in RECORDED_QUESTIONS:
        body = recorded_request(case_id)
    else:
        (case,) = [c for c in load_cases() if c.id == case_id]
        body = build_request(case)
    return _resolved(ResolveRequest.model_validate(body))


def _resolved(request: ResolveRequest) -> ResolveResponse | None:
    materialise_graph, materialise_sdmx, _ = build_materialise_double({})
    try:
        with admitting(2):
            events = offline_events(
                request,
                identity_version=2,
                llm=QuestionLLM(),
                sdmx=FakeSdmxClient(),
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=RateTableCache(),
            )
    except EngineInputError:
        return None
    (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
    return response


OFFLINE_CASES = [
    "cand-r3",
    "agricultural-land-kenya",
    "ent-congo-ambiguous",
    "dq-ext-040",
    "dq-ext-041",
    "oos-temperature-guatemala-city",
    "nd-06",
]


@pytest.mark.parametrize("case_id", OFFLINE_CASES)
def test_an_offline_answer_projects_onto_the_contract(case_id: str) -> None:
    response = _offline(case_id)
    assert response is not None
    answer = project(response, context=CONTEXT)
    assert _unstated(answer) == set()
    assert schema_errors(answer) == []
    assert "observations" not in _keys(answer)


def _keys(node: object) -> set[str]:
    """Every member name anywhere in `node`."""
    if isinstance(node, dict):
        return set(node).union(*(_keys(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_keys(v) for v in node))
    return set()


def test_a_catalogue_question_names_the_read_that_answers_it() -> None:
    by_place = _offline("dq-ext-040")
    unscoped = _offline("dq-ext-041")
    assert isinstance(by_place, CatalogueAnswer)
    assert isinstance(unscoped, CatalogueAnswer)
    refusal = project(by_place, context=CONTEXT)["refusal"]
    assert (refusal["code"], refusal["action"]) == ("catalogue_question", "fix")
    assert refusal["next"] == [
        {"method": "GET", "href": "/v2/graph/node/members?id=country%2FMWI&relation=variable"}
    ]
    assert project(unscoped, context=CONTEXT)["refusal"]["next"] == [
        {"method": "GET", "href": "/v2/graph/node?kind=source"}
    ]


def test_an_out_of_scope_question_is_declined_with_stop() -> None:
    response = _offline("oos-temperature-guatemala-city")
    assert isinstance(response, DeclinedAnswer)
    answer = project(response, context=CONTEXT)
    assert (answer["status"], answer["parts"]) == ("declined", [])
    assert answer["refusal"]["action"] == "stop"
    assert answer["refusal"]["detail"]


def test_a_recorded_declined_answer_carries_its_detail_and_the_engine_route_mode() -> None:
    """A route the first parse sets, with no probability, keeps the engine's mode."""
    (response,) = _scenario("answer-declined")
    routed = response.model_copy(update={"route": StudioRoute(mode="auto", probability=None)})
    answer = project(routed, context=CONTEXT)
    refusal = answer["refusal"]
    assert (refusal["code"], refusal["action"]) == ("requires_analysis", "fix")
    assert refusal["detail"]
    assert answer["route"] == {"mode": "auto"}
    assert schema_errors(answer) == []


def test_a_no_data_refusal_states_the_readings_dfo_elected() -> None:
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    (part_v1,) = response.parts
    assert part_v1.status == "no_data"
    count = part_v1.no_data.elected_count
    assert count is not None
    (part,) = project(response, context=CONTEXT)["parts"]
    assert part["refusal"]["detail"].startswith(f"DFO elected {count} reading")
    assert part["refusal"]["params"] == {"elected_count": count}


def test_a_no_data_refusal_is_coded_by_the_gate_its_reading_failed() -> None:
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    (part_v1,) = response.parts
    assert (part_v1.no_data.reason, part_v1.no_data.gate) == (
        "no_observations",
        "no_member_has_data_at_place",
    )
    (part,) = project(response, context=CONTEXT)["parts"]
    assert part["refusal"]["code"] == "no_member_has_data_at_place"


def test_a_gate_beside_another_reason_leaves_the_reason_the_code() -> None:
    """A gate is the code only where it refines `no_observations`."""
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json")
    wire["parts"][0]["no_data"] |= {
        "reason": "no_matching_slice",
        "gate": "no_member_asserts_bound_properties",
    }
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert part["refusal"]["code"] == "no_matching_slice"


@pytest.mark.parametrize(
    ("reason", "gate"),
    [
        *((reason, None) for reason in get_args(NoDataReason) if reason != "no_observations"),
        *(("no_observations", gate) for gate in (None, *get_args(NoDataGate))),
    ],
)
def test_a_no_data_refusal_carries_the_registry_action_of_its_code(
    reason: str, gate: str | None
) -> None:
    """A refusal never names an action of its own: with or without alternatives, the action
    is the one the contract's code registry prescribes for the code."""
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    no_data = wire["parts"][0]["no_data"]
    no_data["reason"] = reason
    if gate is None:
        no_data.pop("gate", None)
        no_data.pop("flagged_match", None)
    else:
        no_data["gate"] = gate
        if gate == "only_alternate_has_data":
            no_data["alternate_match"] = no_data.pop("flagged_match")
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    refusal = part["refusal"]
    assert refusal["action"] == code_rules()[refusal["code"]].action


@pytest.mark.parametrize("reason", get_args(DeclinedReason))
def test_a_declined_answer_carries_the_registry_action_of_its_reason(reason: str) -> None:
    (response,) = _scenario("answer-declined")
    declined = response.model_copy(update={"reason": reason, "rendered_sentence": None})
    refusal = project(declined, context=CONTEXT)["refusal"]
    assert (refusal["code"], refusal["action"]) == (reason, code_rules()[reason].action)


def test_a_reading_with_data_is_the_parts_alternative_and_the_refusals_next() -> None:
    """The alternate reading sits on the part; the refusal keeps the edits, is fixed by
    choosing the reading, and names its dataset in `next`."""
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    no_data = wire["parts"][0]["no_data"]
    no_data |= {"gate": "only_alternate_has_data", "alternate_match": no_data.pop("flagged_match")}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    (alternate,) = [a for a in part["alternatives"] if a["relation"] == "alternate"]
    refusal = part["refusal"]
    assert "alternatives" not in refusal
    assert (refusal["code"], refusal["action"]) == ("only_alternate_has_data", "fix")
    assert refusal["next"] == [{"method": "GET", "href": alternate["dataset"]["href"]}]


@pytest.mark.parametrize("sums_one", [False, True])
def test_a_flagged_no_data_part_warns_that_its_reading_sums_components(sums_one: bool) -> None:
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    wire["parts"][0]["no_data"]["flagged_match"]["resolved"]["stat_vars"] |= {
        "sums_components": True,
        "sums_one_component": sums_one,
        "splices_components": True,
    }
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    codes = {w["code"] for w in part["warnings"]}
    assert "splices_components" in codes
    # A sum of one component adds nothing.
    assert ("sums_components" in codes) is not sums_one
    assert _unstated(part) == set()


@pytest.mark.parametrize(
    ("case_id", "named"),
    [
        ("debt-unknown-creditor", [("place", "Zambia"), ("creditor", "Bondholders")]),
        (
            "dataset-parsed-oda-kenya-unknown-source",
            [("recipient", "Kenya"), ("source", "XYZ statistics")],
        ),
    ],
)
def test_a_part_that_elected_no_reading_names_each_name_it_parsed(
    case_id: str, named: list[tuple[str, str]]
) -> None:
    """The resolved names beside the one DFO could not resolve."""
    response = _offline(case_id)
    assert isinstance(response, Resolution)
    answer = project(response, context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    assert part["status"] == "no_data"
    assert [(n["kind"], n["label"]) for n in part["names"]] == named


def test_a_parsed_name_with_an_unknown_role_word_is_a_place_name() -> None:
    response = _offline("debt-unknown-creditor")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    entities = wire["parts"][0]["form"]["entities"]
    assert entities[0]["text"] == "Zambia"
    entities[0]["role_text"] = "alongside"
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    named = [(n["kind"], n["label"]) for n in part["names"]]
    assert named == [("place", "Zambia"), ("creditor", "Bondholders")]


def test_a_re_ask_no_route_4_body_states_is_left_out() -> None:
    response = _offline(CONGO_CASE)
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    options = wire["parts"][0]["no_data"]["options"]
    assert len(options) > 1
    options[0]["data_query"]["parts"][0]["open_roles"] = ["partner"]
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    refusal = answer["parts"][0]["refusal"]
    asks = [a["label"] for a in refusal["alternatives"] if "ask" in a]
    assert asks == [o["label"] for o in options[1:]]
    # The refusal names the choice it has no request for, and claims nothing of other data.
    assert options[0]["label"] in refusal["detail"]
    assert "No other dataset serves this." not in refusal["detail"]


@pytest.mark.parametrize(
    ("terms", "said"), [(["donors"], False), (["all creditors"], False), (["Kenya"], True)]
)
def test_a_set_named_by_a_role_word_claims_nothing_of_other_data(terms, said) -> None:
    """Its refusal says which places to name, so another question may be answered."""
    response = _offline(CONGO_CASE)
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    refused = {"reason": "entity_role_not_admitted", "message": "m", "entity_terms": terms}
    wire["parts"][0]["no_data"] = refused
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    detail = answer["parts"][0]["refusal"]["detail"]
    assert ("No other dataset serves this." in detail) is said


@pytest.mark.parametrize("reason", ["entity_not_resolved", "entity_role_not_admitted"])
def test_a_refused_name_with_places_to_ask_for_names_them(reason) -> None:
    response = _offline(CONGO_CASE)
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    option = wire["parts"][0]["no_data"]["options"][0]
    refused = {"reason": reason, "message": "m", "entity_terms": ["Gaza"], "options": [option]}
    wire["parts"][0]["no_data"] = refused
    refusal = project(Resolution.model_validate(wire), context=CONTEXT)["parts"][0]["refusal"]
    assert [a["label"] for a in refusal["alternatives"]] == [option["label"]]
    assert refusal["detail"] == f"m You can ask for {option['label']} instead."


def test_a_re_ask_keeps_the_qualifiers_of_the_question() -> None:
    response = _offline(CONGO_CASE)
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    options = wire["parts"][0]["no_data"]["options"]
    for option in options:
        option["data_query"]["parts"][0] |= {"variable_text": "ODA grants", "qualifiers": ["total"]}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    asks = [a for a in answer["parts"][0]["refusal"]["alternatives"] if "ask" in a]
    assert [a["label"] for a in asks] == [option["label"] for option in options]
    for ask in asks:
        (part,) = ask["ask"]["parts"]
        assert (part["text"], part["qualifiers"]) == ("ODA grants", ["total"])
        # The search reads the qualifier as the part's member and in its query.
        request = request_map.to_resolve_request(ask["ask"])
        assert isinstance(request.input, ParsedInput)
        assert request.input.parts[0].qualifiers == ["total"]
        assert request.input.raw_query == "ODA grants total"


def test_unit_words_dfo_could_not_resolve_are_a_unit_name_with_no_node() -> None:
    """dq-crs-040 asks for aid "in local currency": the refusal is about those words, so the
    part states them as the unit asked, the words its options and its form hold."""
    wire = json.loads((RECORDED_DIR / "dq-crs-040.json").read_text())
    response = RESOLVE_RESPONSE_ADAPTER.validate_python(engine_answer(wire))
    answer = project(response, context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    assert part["refusal"]["code"] == "unit_not_resolved"
    units = [n for n in part["names"] if n["kind"] == "unit"]
    assert units == [{"kind": "unit", "label": "local currency", "origin": "asked"}]
    (part_v1,) = wire["parts"]
    assert part_v1["entry"]["form"]["unit_text"] == "local currency"
    mentions = [m for option in part_v1["no_data"]["options"] for m in option["mentions"]]
    assert set(mentions) == {"local currency"}


def test_a_candidates_part_beside_another_part_names_its_asked_measure() -> None:
    """The answer's sentence heads the candidates part with its measure ("Mortality has 2
    readings."), and the part's own sentence starts at its readings, so the measure is a
    name of the part and its tokens start at the readings."""
    response = _scenario("choose-candidate-two-parts")[0]
    answer = project(response, context=CONTEXT)
    assert schema_errors(answer) == []
    candidates, definite = answer["parts"]
    assert candidates["status"] == "candidates"
    assert {"kind": "measure", "label": "Mortality", "origin": "asked"} in candidates["names"]
    assert candidates["tokens"][0]["text"].startswith("2 readings.")
    assert [n["kind"] for n in definite["names"]].count("measure") == 1


@pytest.mark.parametrize(
    ("code", "param", "fitting", "truncated", "total"),
    [
        ("exchange_rate_currency_unsettled", "currencies", 7, True, 7),
        ("exchange_rate_direction", "to_currencies", 7, True, 7),
        ("exchange_rate_currency_unsettled", "currencies", 7, False, 2),
        ("place_scope_defaulted", "currencies", 7, True, 2),
        ("exchange_rate_currency_unsettled", "currencies", 1, True, 2),
    ],
)
def test_the_total_counts_the_currencies_the_cap_left_out(
    code, param, fitting, truncated, total
) -> None:
    response = _scenario("choose-candidate-two-parts")[0]
    assert isinstance(response, Resolution)
    part = response.parts[0]
    assert isinstance(part, CandidatesPart)
    stated = Warning(
        code=code, severity="warn", message="m", params={param: [f"C{n}" for n in range(fitting)]}
    )
    cut = part.model_copy(
        update={
            "warnings": [stated],
            "candidates": part.candidates.model_copy(update={"truncated": truncated}),
        }
    )
    changed = response.model_copy(update={"parts": [cut, *response.parts[1:]]})
    projected = project(changed, context=CONTEXT)["parts"][0]
    assert (len(projected["candidates"]), projected["candidates_total"]) == (2, total)


def _fell_back(spec: Any) -> Any:
    """`spec` over a default place scope whose check did not settle."""
    scope = ResolvedScope(axis="observationAbout", members=[], unsettled=True)
    return spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"scope": scope})})


def test_a_definite_part_whose_place_check_did_not_settle_is_partial() -> None:
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    cut = part.model_copy(update={"spec": _fell_back(part.spec)})
    whole, partial = (
        project(response.model_copy(update={"parts": [p]}), context=CONTEXT)["parts"][0]
        for p in (part, cut)
    )
    assert "partial" not in whole
    assert partial.pop("partial") is True
    assert "unsettled" not in json.dumps(partial)


def _entity(role: str, *refs: str) -> list[dict[str, str]]:
    return [{"role": role, "ref": ref} for ref in refs]


_KENYA = _entity("destination", "country/KEN")
_GROUP = {"entity_groups": {"destination": {"ref": "africa"}}}
_DONORS = {"entity_groups": {"origin": {"total": "OfficialDonors"}}}


@pytest.mark.parametrize(
    ("res", "places"),
    [
        ({"entities": _KENYA}, 1),
        ({"entities": [*_KENYA, *_entity("origin", "country/DEU", "country/FRA")]}, 1),
        ({"entities": _entity("observationAbout", "country/KEN")}, 1),
        ({"entities": _entity("observationAbout", "country/KEN", "country/UGA")}, None),
        ({"entities": _entity("origin", "country/DEU")}, None),
        ({"entities": _KENYA} | _GROUP, None),
        ({"entities": [*_KENYA, *_entity("origin", "OfficialDonors")]} | _DONORS, 1),
        ({}, None),
    ],
    ids=[
        "recipient",
        "and-providers",
        "place",
        "places",
        "provider-alone",
        "group",
        "provider-group",
        "open",
    ],
)
def test_a_part_states_the_places_of_its_rows_only_where_a_build_counts_the_same(
    res: dict[str, Any], places: int | None
) -> None:
    """The headline counts one year's parties, 36 providers beside Kenya, and a version counts
    the places of its rows, Kenya alone."""
    counts = {"financingProvider": 36, "financingRecipient": 1}
    coverage = projection._coverage(res | {"headline": {"role_counts": counts}}) or {}
    assert coverage.get("places") == places


def test_a_part_whose_place_check_did_not_settle_counts_no_places_and_no_rows_of_a_pick() -> None:
    """Its scope lists the countries alone. An option keeps the edit that picks it."""
    res = {
        "scope": {"axis": "observationAbout", "members": [{"ref": "country/KEN"}]},
        "alternative_measures": [
            {
                "label": "Deaths",
                "axis": "what",
                "definition": {"spec_id": "spec_1", "identity": {}},
                "served_rows": 4,
                "served_rows_exact": True,
            }
        ],
    }
    fell_back = res | {"scope": res["scope"] | {"unsettled": True}}

    def counts(res: dict[str, Any]) -> tuple[Any, Any]:
        (axis,) = projection._entity_axes(res)
        (alternative,), _ = projection._alternatives(0, {}, res, None, None, None)
        return axis["members"], alternative.get("rows")

    assert counts(res) == (1, 4)
    assert counts(fell_back) == (None, None)
    named = fell_back | {"entities": _entity("observationAbout", "country/KEN")}
    assert "places" not in (projection._coverage(named) or {})


@pytest.mark.parametrize(
    ("stated", "years"),
    [
        ({}, (None, None)),
        ({"coverage": {"window": {"start_year": "2018", "end_year": "2019"}}}, (2018, 2019)),
        ({"download": {"window": {"start_year": "2018", "end_year": "2019"}}}, (2018, 2019)),
    ],
)
def test_a_part_whose_place_check_did_not_settle_states_no_years_of_its_members(
    stated: dict[str, Any], years: tuple[int | None, int | None]
) -> None:
    """The members' dates are the countries' alone. A stated window is still given."""
    res = {
        "scope": {"axis": "observationAbout", "members": [], "unsettled": True},
        "stat_vars": {"data_date_range": {"start": "2020", "end": "2021"}},
        **stated,
    }
    coverage = projection._coverage(res) or {}
    assert (coverage.get("from"), coverage.get("to")) == years


def test_a_member_count_is_a_floor_where_the_place_check_did_not_settle() -> None:
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    whole, cut = (
        project(
            response.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]}),
            context=CONTEXT,
        )["parts"][0]["members"]
        for spec in (part.spec, _fell_back(part.spec))
    )
    assert whole["exact"] is True
    assert cut == whole | {"exact": False}


def test_a_part_with_no_download_facts_counts_no_rows_where_its_place_check_did_not_settle() -> (
    None
):
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    resolved = part.spec.resolved.model_copy(update={"download": None})
    counted = part.spec.model_copy(update={"resolved": resolved})
    whole, partial = (
        project(
            response.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]}),
            context=CONTEXT,
        )["parts"][0]["coverage"]
        for spec in (counted, _fell_back(counted))
    )
    assert whole["rows_exact"] is True and whole["rows"] > 0
    assert partial["rows_exact"] is False and "rows" not in partial


@pytest.mark.parametrize(("cap", "partial"), [(1, False), (2, True)])
def test_a_candidates_part_is_partial_when_a_reading_it_shows_did_not_settle(
    monkeypatch: pytest.MonkeyPatch, cap: int, partial: bool
) -> None:
    """The second reading fell back, and the cap decides whether the part shows it."""
    response = _scenario("choose-candidate-two-parts")[0]
    assert isinstance(response, Resolution)
    part = response.parts[0]
    assert isinstance(part, CandidatesPart)
    first, second = part.candidates.specs
    candidates = part.candidates.model_copy(update={"specs": [first, _fell_back(second)]})
    cut = part.model_copy(update={"candidates": candidates})
    monkeypatch.setattr(projection, "MAX_CANDIDATES", cap)

    changed = response.model_copy(update={"parts": [cut, *response.parts[1:]]})
    projected = project(changed, context=CONTEXT)["parts"]

    assert len(projected[0]["candidates"]) == cap
    assert projected[0].get("partial", False) is partial
    assert "partial" not in projected[1]


def test_a_unit_alternative_replaces_only_the_currency_of_the_elected_unit() -> None:
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    (elected,) = [r for case, r in PANEL if case == "crs-038"]
    spec = elected.parts[0].spec
    wire["parts"][0]["no_data"] |= {
        "reason": "unit_not_resolved",
        "gate": "no_member_has_data_at_place",
        "flagged_match": spec.model_dump(mode="json", exclude_none=True),
        "unbound_qualifiers": [],
        "unit_alternatives": [{"currency": "EUR", "label": "Euro"}],
    }
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    (unit,) = [a for a in part["refusal"]["alternatives"] if a["label"] == "Euro"]
    assert unit["edit"] == {
        "base": spec.spec_id,
        "set": {"unit": {"currency": "EUR", "prices": "constant", "base_year": 2022}},
    }


def test_a_flagged_no_data_part_states_its_elected_reading() -> None:
    """The part's sentence and tokens are the elected reading's; the refusal says why it
    serves nothing."""
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    (part_v1,) = response.parts
    assert part_v1.status == "no_data"
    flagged = part_v1.no_data.flagged_match
    assert flagged is not None
    (part,) = project(response, context=CONTEXT)["parts"]
    assert part["sentence"] == flagged.resolved.rendered_sentence
    assert part["sentence"] != part_v1.rendered_sentence
    assert "measure" in {t["kind"] for t in part["tokens"]}
    assert part["refusal"]["code"] == "qualifier_not_bound"


_CRS_PURPOSE = {
    "axis": "how",
    "property": {"ref": "crsPurpose", "label": "CRS purpose"},
    "label": "sector",
}
_WHEN = {"axis": "when", "label": "time window"}
_YEARS = {"kind": "value", "value": {"ref": None, "value_kind": "literal", "literal": "2015/2020"}}
_RANGE = {"kind": "range", "from": 2015, "to": 2020}


@pytest.mark.parametrize(
    ("provenance", "window", "warned", "origin"),
    [
        ("binder", {"kind": "all"}, True, "assumed"),
        ("text_recognized", _RANGE, False, "asked"),
        ("declared_grouping", _RANGE, False, "asked"),
    ],
)
def test_a_flagged_no_data_part_marks_what_its_question_did_not_name_as_assumed(
    provenance: str, window: dict[str, Any], warned: bool, origin: str
) -> None:
    """ "Aid for schools to Kenya" reads social infrastructure from every provider in every
    year. A refused part lists no assumptions, so its tokens and names alone say which of
    these the question named. A composite's when slot has the years it serves, asked or not."""
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    part_v1 = wire["parts"][0]
    flagged = part_v1["no_data"]["flagged_match"]
    definition = flagged["definition"]["identity"] | {"window": window}
    flagged["definition"]["identity"] = definition
    flagged["spec_id"] = identity.mint_spec_id(identity.canonicalize(definition))
    resolved = flagged["resolved"]
    sector = {"ref": "CRSPurposeCode100", "label": "social infrastructure and services"}
    resolved["trace"]["slot_filters"] = [
        {"key": _CRS_PURPOSE, "binding_kind": "value", "refs": [sector]}
        | {"provenance": provenance}
    ]
    resolved["slots"] = [{"key": _WHEN, "binding": _YEARS}]
    resolved["sentence_plan"] = [
        {"kind": "slot", "text": "Kenya", "axis": "where", "binding_ref": "where:"}
        | {"role": "destination", "entity_refs": ["country/KEN"]},
        {"kind": "slot", "text": "75 providers", "role": "origin", "binding_ref": "origin:"},
        {"kind": "slot", "text": sector["label"], "axis": "how"}
        | {"property_dcid": "crsPurpose", "binding_ref": "how:crsPurpose"},
        {"kind": "slot", "text": "1975 to 2025", "axis": "when", "binding_ref": "when:"},
    ]
    part_v1["warnings"] = [
        {"code": "role_scope_defaulted", "severity": "info", "message": "Every provider."}
        | {"params": {"axis": "origin"}}
    ] * warned
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    stated = {"where:": "asked", "origin:": origin, "how:crsPurpose": origin, "when:": origin}
    assert {t["about"]: t["origin"] for t in part["tokens"] if "about" in t} == stated
    assert {n["about"]: n["origin"] for n in part["names"] if "about" in n} == stated


@pytest.mark.parametrize(
    ("case", "period", "unit"),
    [
        ("crs-001", "assumed", "assumed"),  # aid from Germany to Kenya
        ("crs-004", "asked", "assumed"),  # ... was given worldwide in 2022
        ("crs-038", "assumed", "asked"),  # ... in constant 2022 dollars
    ],
)
def test_a_period_and_a_unit_the_question_leaves_open_are_assumed(
    case: str, period: str, unit: str
) -> None:
    (response,) = [r for name, r in PANEL if name == case]
    (part,) = project(response, context=CONTEXT)["parts"]
    stated = {"when:": period, "unit:": unit}
    for rows in (part["tokens"], part["names"]):
        origins = {r["about"]: r["origin"] for r in rows if r.get("about") in stated}
        assert origins == stated


@pytest.mark.parametrize(
    ("facet", "origin"),
    [
        ({"chosen_by_engine": True}, "assumed"),
        ({"chosen_by_engine": False}, "asked"),
        ({"basis": "fallback"}, "assumed"),
        ({"basis": "fallback", "asked_as_declared": True}, "asked"),
    ],
)
def test_a_unit_the_question_did_not_ask_for_is_assumed(facet: dict, origin: str) -> None:
    """ "global GDP" names no unit, and the engine binds the currency its series share. With no
    sentence to state it, the unit's name alone has the origin. A series read in the unit it is
    declared in binds none, asked for or not."""
    (response,) = [r for name, r in PANEL if name == "weo-022"]
    wire = response.model_dump(mode="json", exclude_none=True)
    wire["parts"][0]["spec"]["resolved"]["facets"]["unit"] |= facet
    (stated,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    for rows in (stated["tokens"], stated["names"]):
        assert {r["origin"] for r in rows if r["kind"] == "unit"} == {origin}


def test_a_part_that_elected_nothing_states_its_refusal() -> None:
    """A reading flagged as the nearest one, with none elected, is not the part's: the
    sentence is the refusal's and the part names no dataset."""
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    del wire["parts"][0]["no_data"]["elected_count"]
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert part["sentence"] == wire["parts"][0]["rendered_sentence"]
    assert "dataset" not in part


def test_a_flagged_no_data_part_names_the_measure_its_reading_stands_in_for() -> None:
    """The answer's heading names the asked measure before the elected reading ("No series
    for aid per person is in the form it asks for. The closest series is ..."), as a
    quotient question's denominator refusal does. The part's tokens state the reading, so
    the asked words are a measure name with no node, and the heading's slot has its home."""
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    lead = [
        {"kind": "text", "text": "No series for "},
        {"kind": "slot", "text": "aid per person", "axis": "what"},
        {"kind": "text", "text": " is in the form it asks for. The closest series is "},
    ]
    wire["sentence_plan"] = [t | {"part_index": 0, "segment": "heading"} for t in lead] + (
        wire.get("sentence_plan") or []
    )
    v1 = Resolution.model_validate(wire)
    answer = project(v1, context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    assert {"kind": "measure", "label": "aid per person", "origin": "asked"} in part["names"]
    assert "aid per person" not in "".join(t["text"] for t in part["tokens"])
    stated = {t["text"] for t in part["tokens"]} | {name["label"] for name in part["names"]}
    plan = [*wire["sentence_plan"], *(wire["parts"][0].get("sentence_plan") or [])]
    headings = [t for t in plan if t["kind"] == "slot" and t.get("segment") == "heading"]
    assert [t["text"] for t in headings if t["text"].strip() not in stated] == []


def test_an_unbound_qualifier_is_a_departure_asked_and_not_served() -> None:
    response = _offline("nd-06")
    assert isinstance(response, Resolution)
    (part_v1,) = response.parts
    unbound = part_v1.no_data.unbound_qualifiers
    assert unbound
    (part,) = project(response, context=CONTEXT)["parts"]
    departures = [d for d in part["departures"] if d["code"] in QUALIFIER_DEPARTURES.values()]
    assert [(d["code"], d["asked"]) for d in departures] == [
        (QUALIFIER_DEPARTURES[q.disposition], q.text) for q in unbound
    ]
    assert all("served" not in d for d in departures)


def test_an_ambiguous_name_offers_each_reading_as_a_new_question() -> None:
    response = _offline("ent-congo-ambiguous")
    assert isinstance(response, Resolution)
    (part,) = project(response, context=CONTEXT)["parts"]
    asks = [a["ask"] for a in part["refusal"]["alternatives"] if a["relation"] == "edit"]
    assert len(asks) >= 2
    assert all("parts" in ask or "question" in ask for ask in asks)


def test_candidates_never_share_a_sentence_across_the_panel_and_corpus() -> None:
    responses = [r for _, r in PANEL] + [_offline("cand-r3")]
    checked = 0
    for response in responses:
        if not isinstance(response, Resolution):
            continue
        for part in project(response, context=CONTEXT)["parts"]:
            sentences = [c.get("sentence") for c in part.get("candidates") or []]
            ids = [c["dataset"]["id"] for c in part.get("candidates") or []]
            assert len(set(ids)) == len(ids)
            assert len(set(sentences)) == len(sentences), sentences
            assert not any("spec_" in sentence for sentence in sentences), sentences
            checked += bool(sentences)
    assert checked >= 10


def test_the_cand_r3_pair_reads_apart() -> None:
    response = _offline("cand-r3")
    assert isinstance(response, Resolution)
    raw = [
        s.resolved.rendered_sentence
        for p in response.parts
        if p.status == "candidates"
        for s in p.candidates.specs
    ]
    assert len(raw) != len(set(raw)), "the recorded pair no longer shares a sentence"
    (part,) = project(response, context=CONTEXT)["parts"]
    assert [c["sentence"] for c in part["candidates"]] == [
        "Ethiopia's GDP, 1960 to 2024 (Nominal gross domestic product per capita).",
        "Ethiopia's GDP, 1960 to 2024 (Nominal gross domestic product).",
    ]


def test_candidates_apart_by_a_breakdown_alone_state_it() -> None:
    wire = _offline("cand-r3").model_dump(mode="json", exclude_none=True)
    for spec, prop in zip(
        wire["parts"][0]["candidates"]["specs"], ("activitySource", "economicSector"), strict=True
    ):
        resolved = spec["resolved"]
        resolved["shape"] |= {"label": "GDP"}
        resolved["open_axis_facts"] = [
            {"property": prop, "varies": True, "distinct_count": 3, "undeclared_count": 0}
        ]
        resolved["sentence_plan"] += [
            {"kind": "text", "text": " World Bank.", "segment": "byline"},
        ]
        resolved["rendered_sentence"] += " World Bank."
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert [c["sentence"] for c in part["candidates"]] == [
        "Ethiopia's GDP, 1960 to 2024 (by activity source). World Bank.",
        "Ethiopia's GDP, 1960 to 2024 (by economic sector). World Bank.",
    ]


# ---------------------------------------------------------------- distinct sentences


def _reading(dataset: str, sentence: str, *marks: Mark) -> Reading:
    return Reading(candidate={"dataset": {"id": dataset}, "sentence": sentence}, marks=marks)


def test_equal_dataset_ids_collapse_to_one_candidate() -> None:
    readings = [_reading("spec_a", "GDP of Georgia."), _reading("spec_a", "GDP of Georgia.")]
    assert [c["dataset"]["id"] for c in distinct_sentences(readings)] == ["spec_a"]


def test_an_equal_name_is_qualified_by_its_kind() -> None:
    readings = [
        _reading("spec_a", "GDP of Georgia.", Mark("Georgia", "country/GEO", "country")),
        _reading("spec_b", "GDP of Georgia.", Mark("Georgia", "geoId/13", "state")),
    ]
    assert [c["sentence"] for c in distinct_sentences(readings)] == [
        "GDP of Georgia (country).",
        "GDP of Georgia (state).",
    ]


def test_a_name_inside_a_longer_word_is_qualified_where_it_stands_alone() -> None:
    readings = [
        _reading("spec_a", "Aid to Nigeria and Niger.", Mark("Niger", "country/NER", "country")),
        _reading("spec_b", "Aid to Nigeria and Niger.", Mark("Niger", "geoId/NE", "river")),
        _reading("spec_c", "Aid to Nigeria.", Mark("Niger", "country/NER", "country")),
        _reading("spec_d", "Aid to Nigeria.", Mark("Niger", "geoId/NE", "river")),
    ]
    assert [c["sentence"] for c in distinct_sentences(readings)] == [
        "Aid to Nigeria and Niger (country).",
        "Aid to Nigeria and Niger (river).",
        "Aid to Nigeria (country).",
        "Aid to Nigeria (river).",
    ]


def test_readings_the_first_qualifier_leaves_equal_state_the_next() -> None:
    readings = [
        _reading("spec_a", "GDP.", Mark("GDP", "Nominal", "nominal"), Mark("", "sex", "by sex")),
        _reading("spec_b", "GDP.", Mark("GDP", "Nominal", "nominal"), Mark("", "age", "by age")),
        _reading("spec_c", "GDP.", Mark("GDP", "Real", "real")),
        _reading("spec_d", "GDP."),
    ]
    assert [c["sentence"] for c in distinct_sentences(readings)] == [
        "GDP (nominal) (by sex).",
        "GDP (nominal) (by age).",
        "GDP (real).",
        "GDP.",
    ]


def test_readings_no_words_tell_apart_state_their_dataset() -> None:
    twins = [_reading("spec_a", "GDP."), _reading("spec_b", "GDP.")]
    assert [c["sentence"] for c in distinct_sentences(twins)] == ["GDP (spec_a).", "GDP (spec_b)."]


# ---------------------------------------------------------------- caps, warnings, preview


def _definite_wire() -> tuple[str, Resolution]:
    for case, response in PANEL:
        if [p.status for p in response.parts] == ["definite"]:
            return case, response
    raise AssertionError("the panel has no one-part definite answer")


def _with_resolved(response: Resolution, **resolved: Any) -> Resolution:
    wire = response.model_dump(mode="json", exclude_none=True)
    wire["parts"][0]["spec"]["resolved"].update(resolved)
    return Resolution.model_validate(wire)


def _other_definition(spec_id: str) -> dict[str, Any]:
    """The definition of a one-part definite panel answer other than `spec_id`'s."""
    for _, response in PANEL:
        (part, *more) = response.parts
        if not more and part.status == "definite" and part.spec.spec_id != spec_id:
            return part.spec.definition.model_dump(mode="json", exclude_none=True)
    raise AssertionError("the panel has one definite dataset")


@pytest.mark.parametrize("relation", ["measure", "related"])
def test_each_relation_is_capped_and_marks_the_cut(relation: str) -> None:
    """Each alternative names its own dataset, whose row holds the identity it hashes from."""
    _, response = _definite_wire()
    spec = response.parts[0].spec
    definition = _other_definition(spec.spec_id)
    count = ALTERNATIVE_CAPS[relation] + 2
    if relation == "measure":
        resolved = {
            "alternative_measures": [
                {
                    "definition": definition,
                    "label": f"m{i}",
                    "axis": "what",
                    "measure_axis_values": [],
                }
                for i in range(count)
            ]
        }
    else:
        resolved = {
            "related_group": {"ref": "g", "label": "Group"},
            "related_measures": [
                {"stat_var": {"ref": f"sv{i}", "label": f"r{i}"}, "definition": definition}
                for i in range(count)
            ],
        }
    (part,) = project(_with_resolved(response, **resolved), context=CONTEXT)["parts"]
    listed = [a for a in part["alternatives"] if a["relation"] == relation]
    assert len(listed) == ALTERNATIVE_CAPS[relation]
    assert part["alternatives_truncated"] is True
    assert {a["dataset"]["id"] for a in listed} == {definition["spec_id"]}
    projected = project_named(_with_resolved(response, **resolved), context=CONTEXT)
    assert schema_errors(projected.answer) == []
    (part,) = projected.answer["parts"]
    row = projected.named.rows_of(part)[definition["spec_id"]]
    assert recompute_identity(row.definition).spec_id == definition["spec_id"]


_FLOW = {"populationType": "FinancialFlow", "measuredProperty": "amount"}
_GROSS = _FLOW | {"financialFlowType": "Disbursement", "nettingBasis": "Gross"}
_NET = _GROSS | {"nettingBasis": "Net"}
_COMMITMENTS = {
    "populationType": "FinancialObligation",
    "measuredProperty": "amount",
    "financialObligationType": "Commitment",
}


@pytest.mark.parametrize(
    ("ours", "named", "others", "role"),
    [
        (_COMMITMENTS, {"populationType", "financialObligationType"}, [_GROSS], "asked"),
        (_GROSS, {"financialFlowType", "nettingBasis"}, [_COMMITMENTS], "asked"),
        (_GROSS, {"financialFlowType"}, [_COMMITMENTS], "asked"),
        (_GROSS, {"financialFlowType"}, [_COMMITMENTS, _NET], "assumed"),
        (_GROSS, set(), [_NET], "assumed"),
        (_GROSS, {"nettingBasis"}, [_NET, _COMMITMENTS], "asked"),
        (_GROSS, set(), [], "asked"),
        (_GROSS, {"financialFlowType", "nettingBasis"}, [{}], "assumed"),
    ],
    ids=[
        "climate-finance-commitments",
        "climate-finance-gross-disbursements",
        "adaptation-disbursements",
        "disbursements-against-net",
        "headline-elected",
        "gross-against-net-and-commitments",
        "no-other-count",
        "other-count-without-values",
    ],
)
def test_the_measure_is_asked_only_when_named_values_set_it_apart_from_every_other_count(
    ours: dict[str, str], named: set[str], others: list[dict[str, str]], role: str
) -> None:
    """ "climate finance commitments" names FinancialObligation and Commitment, which set it
    apart from gross disbursements; "adaptation disbursements" names Disbursement, which
    sets it apart from commitments but not from net disbursements. A measure whose every
    value the engine elected is a value DFO chose, on its token and its name, and one with
    no other count is asked. A count with no axis values is set apart by no word."""
    _, response = _definite_wire()
    definition = _other_definition(response.parts[0].spec.spec_id)

    def values(axes: dict[str, str]) -> list[dict[str, Any]]:
        return [{"axis": a, "value": {"ref": v, "label": v}} for a, v in axes.items()]

    alternatives = [
        {"definition": definition, "label": f"count {i}", "axis": "what"}
        | {"measure_axis_values": values(other)}
        for i, other in enumerate(others)
    ]
    wire = _with_resolved(
        response, measure_axis_values=values(ours), alternative_measures=alternatives
    ).model_dump(mode="json", exclude_none=True)
    measure = [
        {"axis": a, "value": v, "kind": "named" if a in named else "elected"}
        for a, v in ours.items()
    ]
    wire["parts"][0]["asked"] = {"measure": measure, "window": "all"} | {
        "excluded_datasets": [],
    }
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    (token,) = [t for t in part["tokens"] if t["kind"] == "measure"]
    assert token["origin"] == role
    assert {n["origin"] for n in part["names"] if n["kind"] == "measure"} == {role}


@pytest.mark.parametrize(
    ("confidence", "available", "expected"),
    [("medium", None, True), ("low", True, True), ("high", None, False), ("low", False, False)],
)
def test_loose_match_follows_the_weak_score_grade(
    confidence: str, available: bool | None, expected: bool
) -> None:
    _, response = _definite_wire()
    edited = _with_resolved(response, confidence=confidence, available_at_place=available)
    answer = project(edited, context=CONTEXT)
    loose = [w for w in answer["parts"][0].get("warnings") or [] if w["code"] == "loose_match"]
    assert bool(loose) is expected
    if loose:
        assert loose[0]["severity"] == "info"
        assert loose[0]["params"]["label"]
    assert _unstated(answer) == set()
    assert schema_errors(answer) == []


def test_a_warning_about_a_dataset_names_it() -> None:
    """v1's spec_id on a warning is the v2 warning's dataset; a warning about no dataset
    names none."""
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    spec_id = wire["parts"][0]["spec"]["spec_id"]
    wire["parts"][0]["warnings"] = [
        {"code": "date_coverage_partial", "severity": "warn", "message": "m", "spec_id": spec_id},
        {"code": "variables_clamped", "severity": "warn", "message": "m"},
    ]
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    datasets = {w["code"]: w.get("dataset") for w in answer["parts"][0]["warnings"]}
    assert datasets["date_coverage_partial"] == answer["parts"][0]["dataset"]
    assert datasets["variables_clamped"] is None
    assert schema_errors(answer) == []


def test_an_answer_serves_only_the_warning_codes_the_contract_declares(caplog) -> None:
    """An engine warning the contract does not declare is left out: one `DROPPED` names
    quietly, any other with one log line naming its code."""
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    warnings = [
        {"code": code, "severity": "warn", "message": "m"}
        for code in ("date_coverage_partial", "skills_not_matchable", "engine_code_unknown")
    ]
    wire["parts"][0]["warnings"] = warnings
    wire.setdefault("diagnostics", {})["warnings"] = warnings
    with caplog.at_level(logging.WARNING, logger=served_warnings.__name__):
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert [w["code"] for w in answer["warnings"]] == ["date_coverage_partial"]
    part_codes = [w["code"] for w in answer["parts"][0]["warnings"]]
    assert "date_coverage_partial" in part_codes
    assert not {"skills_not_matchable", "engine_code_unknown"} & set(part_codes)
    assert [r.args for r in caplog.records] == [("engine_code_unknown",)] * 2
    assert schema_errors(answer) == []


@pytest.mark.parametrize("code", sorted(served_warnings.PUBLIC_DETAIL))
def test_a_warning_about_dfos_own_indexes_keeps_their_ids_in_the_log(code: str, caplog) -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    message = "The build '20261012T084113Z-21663d22' read ingestion 'run-7f3a'."
    wire.setdefault("diagnostics", {})["warnings"] = [
        {"code": code, "severity": "warn", "message": message}
    ]
    with caplog.at_level(logging.INFO, logger=served_warnings.__name__):
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
    (warning,) = answer["warnings"]
    assert (warning["code"], warning["severity"]) == (code, "warn")
    assert warning["detail"]
    assert "20261012T084113Z" not in json.dumps(answer) and "run-7f3a" not in json.dumps(answer)
    assert [r.args for r in caplog.records] == [(code, message)]


def test_a_warning_has_only_the_params_the_contract_declares(caplog) -> None:
    """The others are left out with one log line naming them, and no empty params are sent."""
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    wire["parts"][0]["warnings"] = [
        {"code": code, "severity": "warn", "message": "m", "params": params}
        for code, params in (
            ("deflator_projected", {"count": 2, "examples": ["country/KEN@2024"], "build": "b"}),
            ("date_coverage_partial", {"build": "b"}),
        )
    ]
    with caplog.at_level(logging.WARNING, logger=served_warnings.__name__):
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
    found = {w["code"]: w.get("params") for w in answer["parts"][0]["warnings"]}
    assert found["deflator_projected"] == {"count": 2, "examples": ["country/KEN@2024"]}
    assert found["date_coverage_partial"] is None
    assert [r.args for r in caplog.records] == [
        (["build"], "deflator_projected"),
        (["build"], "date_coverage_partial"),
    ]


def _embedded(stat_var: str = "sv", **roles: str) -> dict[str, Any]:
    """An embedded series of `stat_var` for the entity each role names."""
    return {
        "stat_var": {"ref": stat_var, "label": stat_var},
        "entities": [{"role": role, "ref": ref, "label": ref} for role, ref in roles.items()],
        "points": [{"date": "2021", "value": 1.5}, {"date": "2022", "value": 2.5}],
        "total_obs": 2,
    }


_ONE_SERIES = [_embedded(observationAbout="country/POL")]
_TWO_PLACES = [*_ONE_SERIES, _embedded(observationAbout="country/GHA")]
_TWO_PROVIDERS = [
    _embedded(origin=provider, destination="country/SEN")
    for provider in ("country/FRA", "country/DEU")
]
_TWO_VARIABLES = [_embedded(sv, observationAbout="country/POL") for sv in ("sv_a", "sv_b")]


@pytest.mark.parametrize(
    ("series", "served", "order", "shown"),
    [
        (_ONE_SERIES, 1, None, True),
        (_TWO_PLACES, 2, None, False),
        (_TWO_PROVIDERS, 2, None, False),
        (_TWO_VARIABLES, 2, None, False),
        (_ONE_SERIES, 2, None, False),
        (_TWO_PLACES, 1, None, False),
        (_ONE_SERIES, 1, "ranked", False),
        (_ONE_SERIES, None, None, False),
        (_ONE_SERIES, "no download", None, False),
    ],
    ids=[
        "one-series",
        "two-places",
        "two-providers",
        "two-variables",
        "one-embedded-of-two",
        "two-embedded-of-one",
        "embedded-list-cut",
        "count-unknown",
        "no-download-facts",
    ],
)
def test_a_part_previews_the_latest_reading_of_its_one_series(
    series: list[dict[str, Any]], served: int | str | None, order: str | None, shown: bool
) -> None:
    """`stat_vars.served_count` is 1 throughout, as it is for one variable at two places, so a
    preview read from it would name one place's value as the part's."""
    _, response = _definite_wire()
    observations = {"series": series, "total_obs": 2 * len(series), "truncated": True}
    counted = {"rows": 4, "rows_exact": True, "series": served}
    stat_vars = response.parts[0].spec.resolved.stat_vars.model_dump(mode="json", exclude_none=True)
    resolved = _with_resolved(
        response,
        observations=observations | ({"order": order} if order else {}),
        download=None if served == "no download" else counted,
        stat_vars=stat_vars | {"served_count": 1},
    )
    answer = project(resolved, context=CONTEXT)
    (part,) = answer["parts"]
    preview = part.get("preview")
    assert (preview and (preview["period"], preview["value"])) == (("2022", 2.5) if shown else None)
    assert schema_errors(answer) == []


def _scenario(name: str) -> list[ResolveResponse]:
    """The resolve responses the recording `name` holds, in exchange order."""
    document = json.loads((RECORDED_DIR / f"{name}.json").read_text())
    out = []
    for exchange in document["exchanges"]:
        body = (exchange.get("response") or {}).get("json") or {}
        if body.get("kind") in ("resolution", "declined", "catalogue"):
            out.append(RESOLVE_RESPONSE_ADAPTER.validate_python(engine_answer(body)))
    return out


def test_a_dropped_scope_entry_is_a_departure_asked_and_not_served() -> None:
    (response,) = _scenario("answer-folded-parts-unnamed")
    assert isinstance(response, Resolution)
    answer = project(response, context=CONTEXT)
    assert schema_errors(answer) == []
    checked = 0
    for part_v1, part in zip(response.parts, answer["parts"], strict=True):
        scope = part_v1.spec.resolved.scope_choices if part_v1.status == "definite" else None
        for dropped in scope.dropped_entries if scope else []:
            (choice,) = [c for c in scope.choices if c.axis == dropped.entry.axis]
            labels = {o.option_id: o.label for o in choice.options}
            asked = {"id": dropped.entry.option_id}
            if dropped.entry.option_id in labels:
                asked["label"] = labels[dropped.entry.option_id]
            departure = {
                "code": dropped.code,
                "about": f"{dropped.entry.axis}:",
                "asked": asked,
                "served": {"id": choice.active, "label": labels[choice.active]},
            }
            assert departure in part["departures"]
            checked += 1
    assert checked == 2


def _range_parts() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Every definite part of the panel and the offline cases whose request states a
    range of years: its case, its requested window and its v2 part."""
    responses = [*PANEL, *((c, _offline(c)) for c in OFFLINE_CASES)]
    out = []
    for case, response in responses:
        if not isinstance(response, Resolution):
            continue
        answer = project(response, context=CONTEXT)
        for part_v1, part in zip(response.parts, answer["parts"], strict=True):
            if part_v1.status != "definite":
                continue
            identity = part_v1.spec.definition.model_dump(mode="json")["identity"]
            window = identity.get("requested_window") or {}
            if window.get("kind") == "range":
                out.append((case, window, part))
    return out


def test_a_window_departure_exists_exactly_where_the_served_years_differ() -> None:
    """A part states `year_unavailable` exactly when a year its request's range states is
    not a year it serves; an open bound states nothing."""
    parts = _range_parts()
    assert len(parts) >= 30
    for case, window, part in parts:
        coverage = part.get("coverage") or {}
        if coverage.get("from") is None or coverage.get("to") is None:
            continue
        start, end = window.get("start_year"), window.get("end_year")
        differs = (start is not None and start != coverage["from"]) or (
            end is not None and end != coverage["to"]
        )
        departed = any(d["code"] == "year_unavailable" for d in part.get("departures") or [])
        assert departed == differs, case


def test_a_window_departure_is_added_where_the_engine_states_none() -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    resolved = wire["parts"][0]["spec"]["resolved"]
    resolved.pop("download", None)
    resolved["coverage"]["window"] = {"start_year": 2015, "end_year": 2020}
    identity = wire["parts"][0]["spec"]["definition"]["identity"]
    identity["requested_window"] = {"kind": "range", "start_year": 2010, "end_year": 2020}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    (departure,) = [d for d in answer["parts"][0]["departures"] if d["code"] == "year_unavailable"]
    assert (departure["about"], departure["asked"], departure["served"]) == (
        "when:",
        "2010 to 2020",
        "2015 to 2020",
    )
    assert schema_errors(answer) == []


@pytest.mark.parametrize(
    ("fact", "clears"),
    [
        (
            conversion_period_fact(
                served=(2000, 2024),
                converted=(2016, 2023),
                limited_by="exchange_rates",
                requested=None,
                shown=(2016, 2023),
            ),
            False,
        ),
        (
            stale_trailing_fact(asked=(2020, 2024), data_years=(2000, 2017), shown=(2013, 2017)),
            True,
        ),
    ],
    ids=["conversion", "stale-trailing"],
)
def test_a_year_departure_has_an_edit_unless_the_conversion_causes_it(
    fact: DepartureFact, clears: bool
) -> None:
    """Every year of a dataset whose unit lacks a rate in some is a build that refuses. The
    departure of a trailing window on stale data raises the same warning and keeps the edit
    that returns the window to every year."""
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    definition = wire["parts"][0]["spec"]["definition"]["identity"]
    definition["requested_window"] = {"kind": "range", "start_year": 2013, "end_year": 2017}
    (departure,) = departures_from_facts([fact], family=None, shows_data=True)
    wire["parts"][0]["departures"] = [
        departure.model_dump(mode="json", exclude_none=True, context=ROW_IDENTITY_CONTEXT)
    ]
    wire["parts"][0]["warnings"] = [
        {"code": "date_coverage_partial", "severity": "warn", "message": "Fewer years."}
    ]
    answer: dict[str, Any] = {}
    projection._resolution(answer, wire, {})
    (stated,) = answer["parts"][0]["departures"]
    assert stated["code"] == "year_unavailable"
    assert ("edit" in stated) is clears


@pytest.mark.parametrize("kind", ["exact", "breadth", "bare"])
def test_coverage_states_how_its_footprint_was_counted(kind: str) -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    resolved = wire["parts"][0]["spec"]["resolved"]
    if kind != "exact":
        kept = {k: v for k, v in resolved["coverage"].items() if k in {"has_data", "window"}}
        resolved["coverage"] = kept | {"kind": kind}
    if kind == "breadth":
        resolved["coverage"]["dimensions"] = [{"label": "places", "count": 3}]
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert answer["parts"][0]["coverage"]["kind"] == kind
    assert schema_errors(answer) == []


def test_held_back_runs_and_missing_latest_years_are_listed_in_coverage() -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    resolved = wire["parts"][0]["spec"]["resolved"]
    run = {
        "source": "provenance/OECDCreditorReportingSystem",
        "source_name": None,
        "reported_share": None,
        "start_year": 2025,
    }
    resolved["coverage"]["held_back"] = [
        run | {"kind": "partial", "served": False, "end_year": 2025},
        run | {"kind": "projected", "served": True, "end_year": 2027},
    ]
    if resolved.get("headline"):
        resolved["headline"]["missing_year"] = {"series": 3, "start_year": 1992, "end_year": 2023}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    held = answer["parts"][0]["coverage"]["held_back"]
    assert held[:2] == ["2025 (partial)", "2025 to 2027 (projected, served)"]
    if resolved.get("headline"):
        assert held[2] == "1992 to 2023 (latest year of 3 series)"
    assert schema_errors(answer) == []


def test_members_left_out_name_each_residual_by_its_id_and_label() -> None:
    index = get_index()
    group, total = next(
        (group, total) for group, total in index.totals_by_group.items() if total.residuals
    )
    rows = [index.parties[dcid] for dcid in total.residuals if dcid in index.parties]
    _, response = _definite_wire()
    edited = _with_resolved(
        response,
        entity_groups={
            "destination": {
                "label": "the group",
                "ref": group,
                "left_out": [row.label or row.dcid for row in rows],
            }
        },
    )
    answer = project(edited, context=CONTEXT)
    (warning,) = [w for w in answer["parts"][0]["warnings"] if w["code"] == "members_left_out"]
    assert warning["params"]["members"] == [
        {"id": row.dcid, "label": row.label or row.dcid} for row in rows
    ]
    assert _unstated(answer) == set()
    assert schema_errors(answer) == []


def test_a_group_whose_total_differs_names_the_members_its_role_binds() -> None:
    _, response = _definite_wire()
    entities = response.parts[0].spec.resolved.entities
    assert entities
    role = entities[0].role
    group = {"label": "the group", "sum_differs": True}
    edited = _with_resolved(response, entity_groups={role: group})
    answer = project(edited, context=CONTEXT)
    (warning,) = [w for w in answer["parts"][0]["warnings"] if w["code"] == "group_total_differs"]
    assert warning["params"]["members"] == [
        {"id": e.ref, "label": e.label or e.ref} for e in entities if e.role == role
    ]
    assert _unstated(answer) == set()
    assert schema_errors(answer) == []


def test_the_route_states_the_engines_mode_and_any_probability() -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    for stated in ({"mode": "offer"}, {"mode": "auto"}, {"mode": "offer", "probability": 0.5}):
        wire["route"] = {"target": "studio", "probability": None, **stated}
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
        assert answer["route"] == stated
        assert schema_errors(answer) == []


# ---------------------------------------------------------------- named dataset and edits


@pytest.mark.parametrize(("case", "response"), PANEL[:40], ids=[c for c, _ in PANEL[:40]])
def test_the_named_identity_hashes_to_the_named_id(case: str, response: Resolution) -> None:
    for part in response.parts:
        if part.status != "definite":
            continue
        dataset_id, document = named_dataset(part.spec)
        projection = identity.build_projection(document)
        assert identity.spec_id_from_value(projection) == dataset_id


def test_an_open_role_assumption_clears_the_open_role_it_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An open role read member by member clears with `open_roles.<role>`. An open role
    read as the total over its members states no role, so no edit clears it."""
    listed = total = 0
    for _, response in PANEL:
        answer = project(response, context=CONTEXT)
        for part, projected in zip(response.parts, answer["parts"], strict=True):
            if part.status != "definite":
                continue
            base = edits.public_of(named_dataset(part.spec)[1])
            assert base is not None
            for assumption in projected.get("assumptions") or []:
                if assumption["code"] != "open_role":
                    continue
                if base.get("open_roles"):
                    listed += 1
                    assert assumption["edit"]["base"] == part.spec.spec_id
                    assert assumption["edit"]["clear"][0].startswith("open_roles.")
                else:
                    total += 1
                    assert "edit" not in assumption
    assert total
    assert listed == 0, "a recorded open role is listed: assert its edit here"
    _use_fixture_rules(monkeypatch)
    listed_base = {key: value for key, value in _FLOW_BASE.items() if key != "roles"}
    listed_base["open_roles"] = ["provider"]
    assert edits.clearing_edit("spec_x", listed_base, "origin:") == {
        "base": "spec_x",
        "clear": ["open_roles.provider"],
    }


_OTHER_FAMILY = {
    "identity_version": 2,
    "family": "test-flow",
    "shape": {"population_type": "FinancialFlow", "measured_property": "amount"},
    "window": {"kind": "all"},
}


@pytest.mark.usefixtures("fixture_rules")
@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (
            _FLOW_BASE | {"facets": {"provenance": "test/CaféFixture"}},
            {"active": False, "available": True}
            | {"edit": {"base": "spec_x", "set": {"facets": {"provenance": "test/CaféFixture"}}}},
        ),
        (
            _FLOW_BASE | {"window": {"kind": "range", "from": 2020, "to": 2010}},
            {"active": False, "available": False, "reason": "request_invalid"},
        ),
        (_OTHER_FAMILY, {"active": False, "available": True, "dataset": {"id": "minted"}}),
    ],
    ids=["same-family-edit", "refused-edit", "another-family"],
)
def test_a_source_mints_a_dataset_only_where_it_changes_the_family_or_measure(
    monkeypatch: pytest.MonkeyPatch, identity: dict[str, Any], expected: dict[str, Any]
) -> None:
    """An offered source row whose identity keeps the part's family and measure is its
    edit, or unavailable with route 5's reason where route 5 refuses the edit; only a row of
    another family or measure carries the dataset its identity mints."""
    monkeypatch.setattr(
        projection, "_source_dataset", lambda _identity: {"dataset": {"id": "minted"}}
    )
    # The rows' identities are public definitions already.
    monkeypatch.setattr(edits, "public_of", dict)
    monkeypatch.setattr(edits, "public_base", lambda document, *, rules: dict(document))
    source = {"label": "DAC2a", "key": "OECD_DAC2A", "status": "offered", "identity": identity}
    alternative = projection._source_alternative(source, "spec_x", _FLOW_BASE, active_listed=True)
    assert alternative is not None
    assert {k: alternative.get(k) for k in expected} == expected
    if "reason" in expected:
        refused = edits.edit_to("spec_x", _FLOW_BASE, identity)
        assert isinstance(refused, edits.EditRefused)
        cause = {"cause": refused.cause} if refused.cause else None
        assert (alternative["reason"], alternative.get("params")) == (refused.code, cause)
    assert {"edit", "dataset", "reason"} & alternative.keys() == {
        "edit",
        "dataset",
        "reason",
    } & expected.keys()


def _crs_commitments(*extra: str) -> dict[str, Any]:
    """The spec1 identity of CRS commitments to Kenya a recorded v1 part states, with each
    of `extra` as one more unbound slot, as a v1 source row adds its dataset's properties."""
    unbound = ["crsCooperationModality", "crsPurpose", "crsTypeOfFinance", "crsTypeOfFlow"]
    slots: list[dict[str, Any]] = [
        {"binding": {"state": "unbound"}, "property": prop} for prop in [*unbound, *extra]
    ]
    slots.append(
        {"binding": {"ref": "Commitment", "state": "value"}, "property": "financialObligationType"}
    )
    shape = {
        "kind": "statvar_schema",
        "measured_property": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialObligation",
        "stat_type": "measuredValue",
    }
    return {
        "entities": {"destination": ["country/KEN"]},
        "identity_version": "spec1",
        "requested_window": {"kind": "all"},
        "shape": shape,
        "slots": slots,
    }


@pytest.mark.parametrize(
    ("extra", "listed"), [(("iatiTransactionType",), True), ((), False)], ids=["iati", "crs"]
)
def test_a_source_row_whose_slots_name_another_family_reads_its_own_dataset(
    extra: tuple[str, ...], listed: bool
) -> None:
    """A v1 IATI source row beside a CRS part states IATI's transaction type, unbound, which
    only the IATI family's schema holds: under the packaged rules it imports to that family,
    so the row is available with the dataset it mints. The same row with no such slot reads
    the part's own definition and folds into the active row."""
    base = edits.public_of(_crs_commitments())
    assert base is not None
    iati = "dataset/InternationalAidTransparencyInitiative"
    document = _crs_commitments(*extra)
    source = {"label": "IATI", "key": iati, "status": "offered", "identity": document}

    alternative = projection._source_alternative(source, "spec_x", base, active_listed=True)

    if not listed:
        assert alternative is None
        return
    assert alternative is not None
    assert (alternative["available"], alternative.get("edit")) == (True, None)
    assert alternative["dataset"]["id"] == recompute_identity(document).spec_id
    assert (edits.public_of(document) or {})["family"].startswith(iati + "@")


@pytest.mark.usefixtures("fixture_rules")
@pytest.mark.parametrize("current", [True, False], ids=["beside-the-current-row", "alone"])
def test_a_source_row_reading_the_part_s_own_definition_is_the_one_active_row(
    monkeypatch: pytest.MonkeyPatch, current: bool
) -> None:
    """Two source rows whose public definitions are equal are one dataset: a row reading the
    part's own definition folds into the current row, or is the active row where none is
    current, so the source axis lists one active row and no unavailable twin."""
    monkeypatch.setattr(edits, "public_of", dict)
    same = {"label": "DAC2a", "key": "OECD_DAC2A", "status": "offered", "identity": _FLOW_BASE}
    sources = [same, same | {"key": "OECD_DAC2A_COPY"}]
    if current:
        sources.insert(0, {"label": "CRS", "key": "OECD_CRS", "status": "offered", "current": True})
    alternatives, _ = projection._alternatives(
        0, {"sources": sources}, {}, "spec_x", _FLOW_BASE, _FLOW_BASE
    )
    rows = [a for a in alternatives if a["axis"] == "source"]
    assert [(r["node"], r["active"], r["available"]) for r in rows] == [
        ("OECD_CRS" if current else "OECD_DAC2A", True, True)
    ]
    assert not {"edit", "reason", "dataset"} & rows[0].keys()


@pytest.mark.usefixtures("fixture_rules")
@pytest.mark.parametrize(
    ("window", "held", "years"),
    [
        ({"kind": "all"}, (1990, 2024), [[1990, 2024]]),
        ({"kind": "all"}, (1960, 2023), [[1960, 2023]]),
        ({"kind": "all"}, (1960, 2024), None),
        ({"kind": "range", "from": 2000}, (1990, 2024), None),
        ({"kind": "latest"}, (2025, 2025), None),
        ({"kind": "latest"}, (2023, 2023), [[2023, 2023]]),
        ({"kind": "range", "from": 1950, "to": 2010}, (1960, 2010), [[1960, 2010]]),
    ],
)
def test_a_source_without_a_year_asked_states_its_years(
    monkeypatch: pytest.MonkeyPatch, window: dict, held: tuple[int, int], years: object
) -> None:
    monkeypatch.setattr(edits, "public_of", dict)
    base = _FLOW_BASE | {"window": window}
    span = {"first": held[0], "last": held[1]}
    sources = [
        {"label": "CRS", "key": "OECD_CRS", "status": "offered", "current": True, "years": span},
        {"label": "IATI", "key": "IATI", "status": "offered", "years": span},
        {"label": "DAC1", "key": "OECD_DAC1", "status": "greyed", "reason": "no_data"},
    ]
    res = {"coverage": {"window": {"start_year": 1960, "end_year": 2024}}}
    alternatives, _ = projection._alternatives(0, {"sources": sources}, res, "spec_x", base, base)
    stated = {a["node"]: a.get("years") for a in alternatives if a["axis"] == "source"}
    assert stated == {"OECD_CRS": None, "IATI": years, "OECD_DAC1": None}


@pytest.mark.usefixtures("fixture_rules")
def test_a_refused_switch_states_the_code_and_cause_route_5_refuses_it_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An option route 5 refuses is unavailable with `edits.edit_to`'s code and cause: an
    edit that drops the unit, which no `clear` removes, answers `request_invalid`."""
    monkeypatch.setattr(edits, "public_base", lambda document, *, rules: dict(document))
    base = _FLOW_BASE | {"unit": {"currency": "EUR", "prices": "current"}}
    refused = edits.edit_to("spec_x", base, _FLOW_BASE)
    assert refused == edits.EditRefused("request_invalid", "unit_not_clearable")
    assert projection._switch("spec_x", base, _FLOW_BASE) == {
        "available": False,
        "reason": refused.code,
        "params": {"cause": refused.cause},
    }


def test_a_switch_of_a_base_route_5_cannot_import_states_route_5_s_refusal_of_that_base() -> None:
    """A part whose own definition the importer holds offers no edit: each switch is
    unavailable with the refusal route 5 answers any edit of that base with
    (`scope_edit.public_v2`), whatever the switch's target."""
    (response,) = _scenario("answer-definite-fetch")
    spec = response.model_dump(mode="json", exclude_none=True)["parts"][0]["spec"]
    euros, held = (a["definition"]["identity"] for a in _unit_alternatives(spec))
    with pytest.raises(ProblemError) as route_5:
        public_v2(BaseIdentity.model_validate(held))
    expected: dict[str, Any] = {"available": False, "reason": route_5.value.code}
    if route_5.value.cause is not None:
        expected["params"] = {"cause": route_5.value.cause}

    base = projection._edit_base(edits.public_of(held), held, None)

    assert projection._switch("spec_x", base, euros) == expected


@pytest.mark.usefixtures("fixture_rules")
def test_a_source_option_becomes_the_difference_of_the_two_definitions() -> None:
    base = _FLOW_BASE
    target = base | {
        "facets": {"provenance": "test/CaféFixture"},
        "roles": {"recipient": ["country/KEN"]},
    }
    assert edits.edit_between("spec_x", base, target) == {
        "base": "spec_x",
        "set": {"facets": {"provenance": "test/CaféFixture"}},
        "clear": ["roles.provider"],
    }
    assert edits.edit_between("spec_x", base, base | {"shape": {"measure": "other"}}) is None
    unset = base | {"facets": {"provenance": "OECD_DAC2A", "measurement_method": None}}
    assert edits.edit_between("spec_x", base, unset) == {
        "base": "spec_x",
        "set": {"facets": {"measurement_method": None}},
    }
    # An edit route 5 would refuse, here a window that ends before it starts, is not offered.
    backwards = base | {"window": {"kind": "range", "from": 2020, "to": 2010}}
    assert edits.edit_between("spec_x", base, backwards) is None


@pytest.mark.parametrize(
    ("scope", "members"),
    [
        pytest.param({"axis": "observationAbout"}, None, id="members-not-listed"),
        pytest.param({"axis": "observationAbout", "members": []}, 0, id="members-listed-empty"),
        pytest.param(
            {"axis": "observationAbout", "members": [{"ref": "Earth"}, {"ref": "africa"}]},
            2,
            id="members-listed",
        ),
    ],
)
def test_an_entity_axis_counts_only_the_members_its_scope_lists(
    scope: dict[str, Any], members: int | None
) -> None:
    """A role whose defaulted scope lists no members has an unknown count, null; a listed
    empty member list counts 0."""
    assert projection._entity_axes({"scope": scope}) == [{"role": "place", "members": members}]


def test_a_part_whose_served_variables_are_unsettled_leaves_out_only_their_count() -> None:
    (response,) = _scenario("answer-definite-fetch")
    wire = response.model_dump(mode="json", exclude_none=True)
    settled = project(response, context=CONTEXT)["parts"][0]["members"]
    del wire["parts"][0]["spec"]["resolved"]["stat_vars"]["served_count"]
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert "served" in settled
    assert part["members"] == {k: v for k, v in settled.items() if k != "served"}


def test_a_definite_part_states_its_served_variables_summable_axes_and_open_roles() -> None:
    """`members.served` is the stat_vars served count; each open axis is summable as the
    slot on its property is; each role named by no entity states its member count, a flow
    side's from its role axis fact and the place's from the defaulted scope, and a bound
    role is left out."""
    (response,) = _scenario("answer-definite-fetch")
    wire = response.model_dump(mode="json", exclude_none=True)
    resolved = wire["parts"][0]["spec"]["resolved"]
    resolved["stat_vars"]["served_count"] = 17
    (open_axis,) = [f for f in resolved["open_axis_facts"] if f.get("varies")]
    (slot,) = [
        s
        for s in resolved["slots"]
        if (s["key"].get("property") or {}).get("ref") == open_axis["property"]
    ]
    slot["summable"] = False
    resolved["role_axis_facts"] = [
        {"role": "origin", "member_count": 32, "members_available": True},
        {"role": "destination", "member_count": None, "members_available": False},
    ]
    world = {"ref": "Earth", "role": "observationAbout"}
    resolved["scope"] = {"axis": "observationAbout", "members": [world]}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    assert part["members"]["served"] == 17
    (axis,) = [a for a in part["open_axes"] if a["axis"] == open_axis["property"]]
    assert axis["summable"] is False
    bound = {e["role"] for e in resolved.get("entities") or []}
    expected = {"provider": 32, "recipient": None, "place": 1}
    assert part["entity_axes"] == [
        {"role": role, "members": count}
        for role, count in sorted(expected.items())
        if {"provider": "origin", "recipient": "destination"}.get(role, role) not in bound
    ]
    slot["summable"] = True
    (again,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert [a["summable"] for a in again["open_axes"] if a["axis"] == axis["axis"]] == [True]


def test_a_partial_scope_option_states_the_years_it_covers() -> None:
    (response,) = _scenario("answer-definite-fetch")
    assert isinstance(response, Resolution)
    wire = response.model_dump(mode="json", exclude_none=True)
    choice = wire["parts"][0]["spec"]["resolved"]["scope_choices"]["choices"][0]
    option = choice["options"][0]
    option["availability"] = {"status": "partial", "years": [[2010, 2014], [2018, 2020]]}
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    (scope,) = [
        a
        for a in answer["parts"][0]["alternatives"]
        if a["relation"] == "scope"
        and a["axis"] == choice["axis"]
        and a["label"] == option["label"]
    ]
    assert scope["years"] == [[2010, 2014], [2018, 2020]]
    assert scope["available"] is True


@pytest.mark.parametrize("described", [False, True])
def test_a_rule_axis_lists_every_option_with_its_id_settlement_and_ready_edit(
    described: bool,
) -> None:
    """Every option of a scope rule's axis is listed past the per-axis cap, under its option
    id. The active option states what settled it and the concept of a carried entry, and
    an option that cannot serve states its reason's parameters. An
    available option no set or clear states is switched on by its id where route 5 compiles
    and stores it, and one route 5 refuses, here an option id no rule declares, is
    unavailable with the compile's reason and has no edit."""
    (response,) = _scenario("answer-definite-fetch")
    wire = response.model_dump(mode="json", exclude_none=True)
    spec = wire["parts"][0]["spec"]
    scope = spec["resolved"]["scope_choices"]
    (basis,) = [c for c in scope["choices"] if c["axis"] == "measure_basis"]
    template = basis["options"][1]
    basis["options"] += [
        template | {"option_id": f"measure_basis:extra{i}", "label": f"extra {i}"}
        for i in range(ALTERNATIVE_CAPS["scope"])
    ]
    basis["options"][2]["availability"] = {
        "status": "unavailable",
        "code": "basis_not_published",
        "detail": {"dataset": "provenance/OECDDAC2A"},
    }
    (provider,) = [c for c in scope["choices"] if c["axis"] == "provider"]
    provider["provenance"] = "carried"
    scope["entries"].append(
        {
            "axis": "provider",
            "option_id": provider["active"],
            "provenance": "carried",
            "concept": "health",
            "origin": {"kind": "choice", "choice_id": "/context/carried_entries/0"},
        }
    )
    context = dataclasses.replace(CONTEXT, described=described)
    answer = project(Resolution.model_validate(wire), context=context)
    assert schema_errors(answer) == []
    (part,) = answer["parts"]
    listed = {
        a["id"]: a
        for a in part["alternatives"]
        if a["relation"] == "scope" and a["axis"] == "measure_basis"
    }
    assert list(listed) == [basis["active"]] + [
        o["option_id"] for o in basis["options"] if o["option_id"] != basis["active"]
    ]
    assert part["alternatives_truncated"] is False
    active = listed[basis["active"]]
    assert active["settled_by"] == ("held" if described else "assumed")
    unavailable = listed[basis["options"][2]["option_id"]]
    assert unavailable["params"] == {"dataset": "provenance/OECDDAC2A"}
    assert "edit" not in unavailable
    net = listed["measure_basis:net"]
    assert net["edit"] == {"base": spec["spec_id"], "options": ["measure_basis:net"]}
    assert "settled_by" not in net
    extra = listed["measure_basis:extra0"]
    assert (extra["available"], extra["reason"]) == (False, "option_unknown")
    assert "edit" not in extra
    (carried,) = [
        a
        for a in part["alternatives"]
        if a["relation"] == "scope" and a["axis"] == "flow_scope" and a.get("active")
    ]
    assert carried["id"].startswith("flow_scope:")
    assert (carried["settled_by"], carried["concept"]) == ("carried", "health")


def test_the_narrower_region_option_edits_the_residuals_out() -> None:
    """With the wider region option active, the members option's edit states the member
    recipients alone."""
    (response,) = _scenario("answer-definite-fetch")
    wire = response.model_dump(mode="json", exclude_none=True)
    spec = wire["parts"][0]["spec"]
    members = ["country/GHA", "country/KEN"]
    residual = "DACAfricaUnallocated"
    spec["definition"]["identity"]["entities"]["destination"] = [*members, residual]
    scope = spec["resolved"]["scope_choices"]
    template = scope["choices"][0]["options"][0]
    options = [
        template
        | {
            "option_id": f"region:{name}",
            "label": name,
            "binding": {"kind": "entities", "role": "destination", "add": adds},
            "availability": {"status": "available"},
        }
        for name, adds in (
            ("members_and_residuals", [residual]),
            ("members_only", []),
        )
    ]
    scope["choices"] = [
        scope["choices"][0]
        | {
            "axis": "region",
            "active": options[0]["option_id"],
            "options": options,
        }
    ]
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    (narrower,) = [a for a in part["alternatives"] if a.get("id") == "region:members_only"]
    assert narrower["edit"]["set"] == {"roles": {"recipient": members}}


def test_every_recorded_scope_option_has_its_edit_or_its_reason() -> None:
    """Over every recorded answer projected now: an unavailable scope alternative states its
    reason, and an available rule option that is not active has its edit, so an option route
    5 refuses over the release in hand is unavailable. Source rows are left out of the edit
    check: the recorded answers carry no row identity, which a source edit comes from."""
    edited = unavailable = 0
    missing = []
    for case, response in _recorded_responses():
        for part in project(response, context=CONTEXT)["parts"]:
            for alternative in part.get("alternatives") or []:
                if alternative["relation"] != "scope" or alternative.get("active"):
                    continue
                if not alternative.get("available"):
                    unavailable += 1
                    if "reason" not in alternative:
                        missing.append((case, alternative))
                elif "id" in alternative:
                    edited += 1
                    if "edit" not in alternative:
                        missing.append((case, alternative))
    assert missing == []
    assert edited >= 30
    assert unavailable >= 30


def test_a_source_row_edits_its_own_part_and_names_a_differing_measure() -> None:
    """A later part's source edit comes from that row's minted identity
    (`PartSource.identity`); a source whose measure differs names the measure in
    `about`. The recorded part reads the composite `ONEDAC2aBilateral`, which the cutover
    import places in the family of its anchor table, DAC2a, so its row's identity gives the
    edit."""
    response = _scenario("choose-beside-followed-source")[0]
    wire = response.model_dump(mode="json", exclude_none=True)
    part = wire["parts"][1]
    identity = part["spec"]["definition"]["identity"]
    (crs,) = [s for s in part["sources"] if s["key"] == "provenance/OECDCreditorReportingSystem"]
    crs["identity"] = identity | {"requested_window": {"kind": "all"}}

    def sources() -> dict[str, dict[str, Any]]:
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
        assert schema_errors(answer) == []
        return {
            a["node"]: a
            for a in answer["parts"][1]["alternatives"]
            if a["relation"] == "scope" and a["axis"] == "source"
        }

    rows = sources()
    assert identity["facets"]["provenance"]["ref"] == "provenance/ONEDAC2aBilateral"
    assert rows["provenance/OECDCreditorReportingSystem"]["edit"]["set"] == {
        "window": {"kind": "all"}
    }
    assert "about" not in rows["provenance/OECDCreditorReportingSystem"]
    assert rows["dataset/InternationalAidTransparencyInitiative"]["about"] == "disbursements"


def test_what_the_sentence_leaves_out_is_a_name() -> None:
    """With no words naming them, the part's entities, facets and measure are each a name,
    so every node the part resolved has a home."""
    (response,) = _scenario("answer-definite-fetch")
    wire = response.model_dump(mode="json", exclude_none=True)
    text = {"kind": "text", "text": "A sentence.", "segment": "heading"}
    wire["sentence_plan"] = [text]
    wire["parts"][0]["spec"]["resolved"]["sentence_plan"] = [text]
    wire["parts"][0]["spec"]["resolved"]["stat_vars"]["sums_components"] = True
    (part,) = project(Resolution.model_validate(wire), context=CONTEXT)["parts"]
    assert part["tokens"] == [text]
    unstated = {(n["kind"], n["node"]) for n in part["names"]}
    assert unstated >= {
        ("recipient", "country/NGA"),
        ("provider", "country/DEU"),
        ("source", "provenance/OECDCreditorReportingSystem"),
        ("unit", "CurrencyUSD"),
        ("measure", "amount"),
    }
    assert "sums_components" in {w["code"] for w in part["warnings"]}


@pytest.mark.parametrize(
    ("case", "group"), [("mls-011", "GroupOfSeven"), ("crs-005", "groups/OECD.DAC")]
)
def test_words_naming_a_groups_members_name_the_group(case: str, group: str) -> None:
    """Words naming "the 7 Group of Seven members" are a token for the group, its graph node
    or, where the graph has none, its registry id ("the 32 DAC members"), and each member is a
    name of its own."""
    response = dict(PANEL)[case]
    (token,) = [t for t in response.sentence_plan or [] if len(t.entity_refs) > 1]
    (part,) = project(response, context=CONTEXT)["parts"]
    (heading,) = [t for t in part["tokens"] if t["text"] == token.text]
    assert heading.get("node") == group
    members = [n["node"] for n in part["names"] if n["kind"] == "provider" and "node" in n]
    assert [m for m in members if m in token.entity_refs] == token.entity_refs


def test_each_member_of_a_set_the_words_name_is_labelled_by_its_entity() -> None:
    """A token naming a set ("Kenya and Nigeria") holds its first member, and that member's
    name is labelled by the entity, as the later member's is, so no member is labelled by
    the set's words."""
    wire, resolved = _recorded_wire("answer-definite-fetch")
    kenya = {"ref": "country/KEN", "label": "Kenya", "entity_type": "Country"}
    resolved["entities"].append(kenya | {"role": "destination", "party_kind": "party"})
    for plan in (wire["sentence_plan"], resolved["sentence_plan"]):
        for token in plan:
            if token.get("entity_refs") == ["country/NGA"]:
                token |= {"text": "Kenya and Nigeria", "entity_refs": ["country/KEN", _NGA]}
    part = _first_definite(wire)
    assert {"text": "Kenya and Nigeria", "node": "country/KEN"}.items() <= next(
        t for t in part["tokens"] if t["text"] == "Kenya and Nigeria"
    ).items()
    recipients = {n["node"]: n["label"] for n in part["names"] if n["kind"] == "recipient"}
    assert recipients == {"country/KEN": "Kenya", _NGA: "Nigeria"}


@pytest.mark.parametrize("named", [False, True], ids=["defaulted", "named"])
def test_a_total_of_a_side_the_question_named_nothing_on_is_assumed(named: bool) -> None:
    """The total DFO reads on a side the question named nothing on ("No donor was named,
    so this shows official donors (DAC)") is an assumed token and name, and an asked one
    where the question named the side."""
    wire, _ = _recorded_wire("choose-beside-followed-source")
    asked = next(p for p in wire["parts"] if p["status"] == "definite")["asked"]
    assert asked["whole_sides"] == [{"axis": "origin", "entities": ["DACOfficialDonors"]}]
    if named:
        asked["whole_sides"].clear()
    part = _first_definite(wire)
    role = "asked" if named else "assumed"
    (token,) = [t for t in part["tokens"] if t.get("node") == "DACOfficialDonors"]
    (name,) = [n for n in part["names"] if n.get("node") == "DACOfficialDonors"]
    assert (token["origin"], name["origin"]) == (role, role)
    (kenya,) = [n for n in part["names"] if n.get("node") == "country/KEN"]
    assert kenya["origin"] == "asked"


_NGA = "country/NGA"
_CRS = "provenance/OECDCreditorReportingSystem"


@pytest.mark.parametrize(
    ("exchange", "mention", "name"),
    [
        (
            0,
            {"text": "OECD DAC2a", "ref": "provenance/OECDDAC2A", "polarity": "include"},
            {
                "kind": "source",
                "node": "provenance/OECDDAC2A",
                "label": "OECD DAC2a",
                "origin": "asked",
            },
        ),
        (2, None, {"kind": "source", "node": _CRS, "label": "CRS", "origin": "asked"}),
        (
            2,
            {"text": "CRS", "ref": _CRS, "polarity": "exclude"},
            {"kind": "source", "node": _CRS, "label": "CRS", "origin": "excluded"},
        ),
    ],
    ids=["asked-differs-from-served", "asked-is-served", "excluded"],
)
def test_each_source_the_question_names_is_a_name_beside_the_served_one(
    exchange: int, mention: dict[str, str] | None, name: dict[str, str]
) -> None:
    """Each source the parse names is a name holding the node its words name, `asked` or
    `excluded` by its polarity; the served provenance is a name of its own beside it, even
    where both are one node, and no token of the sentence carries either role."""
    wire = _scenario("search-sources-offered")[exchange].model_dump(mode="json", exclude_none=True)
    first = wire["parts"][0]
    if mention is not None:
        first["restatement"]["sources"] = [mention]
    served = first["spec"]["resolved"]["facets"]["provenance"]["ref"]
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    part = answer["parts"][0]
    sources = [n for n in part["names"] if n["kind"] == "source"]
    assert name in sources
    assert any(
        n["node"] == served and n["origin"] in ("served", "provider_reported") for n in sources
    )
    assert {t.get("origin") for t in part["tokens"]} <= {
        None,
        "asked",
        "assumed",
        "provider_reported",
    }


def _recorded_responses() -> list[tuple[str, ResolveResponse]]:
    """Every recorded answer: each response of the recorded client exchanges that
    validates as an engine answer, and the sentence panel. A recording states the range of
    base years, so each currency accepts every year of it
    (`restore_base_years`)."""
    out: list[tuple[str, ResolveResponse]] = []
    for path in sorted(RECORDED_DIR.glob("*.json")):
        for number, body in exchange_answers(path):
            try:
                response = RESOLVE_RESPONSE_ADAPTER.validate_python(engine_answer(body))
            except ValidationError:
                continue
            out.append((f"{path.stem}/{number}", response))
    out.extend(PANEL)
    for _, response in out:
        restore_base_years(response)
    return out


def _unit_alternatives(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Two unit alternative measures of the dumped Spec `spec`: its definition counted in
    euros, and its gross disbursements counted as grant equivalents, a definition the
    importer cannot place."""
    out = []
    for label, change in [
        (
            "Euros",
            {
                "facets": {
                    "unit": {"state": "value", "request": {"currency": "EUR", "prices": "current"}}
                }
            },
        ),
        ("Grant equivalents", {"shape": {"measured_property": "grantEquivalent"}}),
    ]:
        document = json.loads(json.dumps(spec["definition"]["identity"]))
        for member, value in change.items():
            document[member] = {**(document.get(member) or {}), **value}
        spec_id = identity.spec_id_from_value(identity.build_projection(document))
        definition = {"schema_version": 1, "spec_id": spec_id, "identity": document}
        out.append(
            {"definition": definition, "label": label, "axis": "unit"} | {"measure_axis_values": []}
        )
    return out


def test_every_available_unit_alternative_of_a_recorded_part_carries_an_edit_route_5_stores() -> (
    None
):
    """Each recorded definite part offered a unit alternative in euros and one of another
    measure: the euro alternative is available with its edit, which route 5 stores over the
    part's public definition (`v2.edits.edited_definition`), and the other measure is
    unavailable with the importer's reason and no edit."""
    from dfo_apis.v2.edits import edited_definition

    offered = 0
    for name in ("answer-definite-fetch", "search-sources-offered", "fetch-null-member"):
        for response in _scenario(name):
            if not isinstance(response, Resolution):
                continue
            wire = response.model_dump(mode="json", exclude_none=True)
            other_identity = {}
            for part in wire["parts"]:
                if part["status"] == "definite":
                    resolved = part["spec"]["resolved"]
                    added = _unit_alternatives(part["spec"])
                    other_identity[part["spec"]["spec_id"]] = added[1]["definition"]["identity"]
                    resolved["alternative_measures"] = [
                        *(resolved.get("alternative_measures") or []),
                        *added,
                    ]
            answer = project(Resolution.model_validate(wire), context=CONTEXT)
            assert schema_errors(answer) == []
            for part_v1, part in zip(wire["parts"], answer["parts"], strict=True):
                units = {
                    a["label"]: a
                    for a in part.get("alternatives") or []
                    if a["relation"] == "scope" and a["axis"] == "unit" and not a["active"]
                }
                if part_v1["status"] != "definite":
                    continue
                euros, other = units["Euros"], units["Grant equivalents"]
                refused = edits.edit_to(
                    part_v1["spec"]["spec_id"],
                    edits.public_of(part_v1["spec"]["definition"]["identity"]),
                    other_identity[part_v1["spec"]["spec_id"]],
                )
                assert isinstance(refused, edits.EditRefused)
                assert refused.code == "placement_error"
                assert (other["available"], other["reason"]) == (False, refused.code)
                assert other.get("params") == ({"cause": refused.cause} if refused.cause else None)
                assert "edit" not in other
                assert euros["available"] is True
                base = edits.public_of(part_v1["spec"]["definition"]["identity"])
                assert base is not None
                edit = euros["edit"]
                assert edit["set"]["unit"]["currency"] == "EUR"
                edited_definition(base, edit, base_id=edit["base"], rules=runtime.runtime_rules())
                offered += 1
    assert offered >= 3


def test_a_recorded_part_offers_each_price_basis_it_serves_as_a_unit_row_route_5_stores() -> None:
    """Each recorded part whose Spec lists price bases offers them on the unit axis: its
    served unit is the one active row, listed first, and each basis a unit request reaches
    in the served currency is an available row whose edit sets that basis and route 5
    stores over the part's public definition (`v2.edits.edited_definition`), as is every
    other available unit row. Every row states its unit as `params.unit`, whose noun and
    unit member build its label, the active row's in the served currency and every other
    row's the unit its edit sets. A part whose Spec states no conversion lists no unit row."""
    from dfo_apis.v2.edits import edited_definition

    checked = 0
    for name, response in _recorded_responses():
        if not isinstance(response, Resolution):
            continue
        wire = response.model_dump(mode="json", exclude_none=True)
        answer = project(response, context=CONTEXT)
        for part_v1, part in zip(wire["parts"], answer["parts"], strict=True):
            spec = part_v1.get("spec") or {}
            routes = (spec.get("resolved") or {}).get("price_bases")
            requested = [r["prices"] for r in routes or [] if r["via"] == "unit_request"]
            if not requested:
                continue
            units = [a for a in part.get("alternatives") or [] if a.get("axis") == "unit"]
            if spec["resolved"].get("unit_conversion") is None:
                # No conversion states the basis's years, so no row offers it.
                assert units == [], name
                continue
            assert [a["active"] for a in units][:2] == [True, False], name
            assert sum(a["active"] for a in units) == 1, name
            base = edits.public_of(spec["definition"]["identity"])
            assert base is not None, name
            served = spec["resolved"]["facets"]["unit"]["currency"]
            offered = {
                (a["edit"]["set"]["unit"]["currency"], a["edit"]["set"]["unit"]["prices"])
                for a in units
                if a.get("available") and not a["active"]
            }
            assert {(served, prices) for prices in requested} <= offered, name
            for row in units:
                stated = dict(row["params"]["unit"])
                noun = stated.pop("noun")
                prices = "Current" if stated["prices"] == "current" else "Constant"
                year = f" {stated['base_year']}" if prices == "Constant" else ""
                assert row["label"] == f"{prices}{year} {noun}", (name, row)
                if row["active"]:
                    assert stated["currency"] == served, (name, row)
                else:
                    assert stated == row["edit"]["set"]["unit"], (name, row)
            for row in units[1:]:
                assert row["available"], (name, row)
                edited_definition(
                    base, row["edit"], base_id=spec["spec_id"], rules=runtime.runtime_rules()
                )
            checked += 1
    assert checked == 46


_USD = {"code": "USD", "noun": "US dollars", "base_years": list(range(2000, 2024))}
_WINDOW = {"start_year": 2000, "end_year": 2024}


@pytest.mark.parametrize(
    ("usd", "edit_base", "expected"),
    [
        (
            _USD | {"current_years": _WINDOW, "constant_years": _WINDOW},
            _FLOW_BASE,
            {"label": "Constant 2023 US dollars", "available": True},
        ),
        (
            _USD | {"current_years": _WINDOW, "constant_years": {**_WINDOW, "end_year": 2023}},
            _FLOW_BASE,
            {"label": "Constant 2023 US dollars", "available": True, "years": [[2000, 2023]]},
        ),
        (
            _USD | {"current_years": _WINDOW, "constant_years": _WINDOW},
            edits.EditRefused("no_family"),
            {"label": "Constant 2023 US dollars", "available": False, "reason": "no_family"},
        ),
        (_USD | {"current_years": _WINDOW, "constant_years": None}, _FLOW_BASE, None),
    ],
    ids=["served-over-the-window", "fewer-years", "base-refused", "not-converted"],
)
@pytest.mark.usefixtures("fixture_rules")
def test_a_constant_price_row_is_the_basis_the_conversion_serves(
    usd: dict[str, Any], edit_base: Any, expected: dict[str, Any] | None
) -> None:
    """A part served in current US dollars offers constant prices at the conversion's
    default base year held to the currency's base years, available with the edit route 5
    stores, unavailable with the code route 5 refuses every edit of its base with, and
    absent where the conversion serves no constant year."""
    res = {
        "facets": {"unit": {"ref": "CurrencyUSD", "label": "US Dollar", "currency": "USD"}},
        "price_bases": [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
        "unit_conversion": {"currencies": [usd], "default_base_year": 2024},
        "download": {"window": _WINDOW},
    }
    rows = projection._unit_alternatives(res, "spec_x", _FLOW_BASE, edit_base)
    if expected is None:
        assert rows == []
        return
    active, constant = rows
    assert (active["label"], active["active"]) == ("Current US dollars", True)
    assert {k: constant.get(k) for k in ("label", "available", "reason", "years")} == {
        "reason": None,
        "years": None,
    } | expected
    unit = {"currency": "USD", "prices": "constant", "base_year": 2023}
    assert constant.get("edit") == (
        {"base": "spec_x", "set": {"unit": unit}} if expected["available"] else None
    )


@pytest.mark.parametrize("kind", ["all", "latest"])
@pytest.mark.usefixtures("fixture_rules")
def test_a_price_row_without_every_rate_offers_only_an_edit_a_build_accepts(kind: str) -> None:
    """Kenyan shillings have no rate in 2010. The row's edit states the years that convert, and
    a dataset of the latest year, which no range states, has none."""
    base = _FLOW_BASE | {"window": {"kind": kind}}
    shown = {"start_year": 2011, "end_year": 2024}
    shillings = _KES | {"current_years": shown, "constant_years": _WINDOW}
    res = {
        "facets": {"unit": {"ref": "CurrencyUSD", "currency": "USD"}},
        "price_bases": [{"prices": "current", "via": "served"}],
        "unit_conversion": {
            "currencies": [
                _USD | {"current_years": _WINDOW, "constant_years": _WINDOW},
                shillings | {"current_unrated": [2010]},
            ],
            "default_base_year": 2024,
            "role_currencies": {"destination": "KES"},
        },
        "download": {"window": _WINDOW},
    }
    _, current, constant = projection._unit_alternatives(res, "spec_x", base, base)
    assert (current["years"], current["years_without_rate"]) == ([[2011, 2024]], [[2010, 2010]])
    if kind == "latest":
        assert (current["available"], current["reason"]) == (False, "rate_coverage_gap")
        assert "edit" not in current
    else:
        assert current["edit"]["set"] == {
            "unit": {"currency": "KES", "prices": "current"},
            "window": {"kind": "range", "from": 2011, "to": 2024},
        }
    assert set(constant["edit"]["set"]) == {"unit"}
    assert "years_without_rate" not in constant


@pytest.mark.parametrize(
    ("cause", "entities", "years", "said"),
    [
        (
            "rate_missing",
            ["CurrencySAR@2024"],
            [*range(2000, 2024), 2025],
            "There is no exchange rate for Saudi riyals in 2024. "
            "Constant prices in this currency work with base year 2023 or 2025.",
        ),
        (
            "rate_missing",
            ["CurrencySAR@2021", "CurrencySAR@2022", "CurrencySAR@2024"],
            None,
            "There is no exchange rate for Saudi riyals in 2021 to 2022 and 2024.",
        ),
        (
            "deflator_missing",
            ["country/DEU@2024"],
            [],
            "No deflator covers these figures at this base year. "
            "No base year converts these figures in this currency.",
        ),
    ],
    ids=["base-year", "current-prices", "nothing-works"],
)
@pytest.mark.usefixtures("fixture_rules")
def test_a_refused_conversion_says_what_it_lacks_and_which_base_years_work(
    cause: str, entities: list[str], years: list[int] | None, said: str
) -> None:
    """The same rows serve in another unit, so the refusal does not say that no dataset
    does. Its part, tokens and answer state one sentence."""
    general = "No data is available for this query."
    token = {"kind": "text", "text": general, "segment": "heading", "entity_refs": []}
    refused = {
        "reason": "rate_coverage_gap",
        "message": general,
        "elected_count": 4,
        "cause": {"code": cause, "entities": entities, "truncated": False},
    }
    if years is not None:
        refused["rate_gap"] = {"unrated": {}, "asked": 2024, "accepted": years}
    part = {"status": "no_data", "no_data": refused, "rendered_sentence": general}
    wire = {
        "parts": [part | {"sentence_plan": [token]}],
        "rendered_sentence": general,
        "sentence_plan": [token | {"part_index": 0}],
    }
    answer: dict[str, Any] = {}
    projection._resolution(answer, wire, {})
    (stated,) = answer["parts"]
    refusal = stated["refusal"]
    assert refusal["detail"] == f"DFO elected 4 readings. {said}"
    spans = [{"from": 2000, "to": 2023}, {"from": 2025, "to": 2025}] if years else []
    assert refusal["params"] == {"elected_count": 4, "cause": cause} | (
        {} if years is None else {"base_years": spans}
    )
    tokens = "".join(t["text"] for t in stated["tokens"])
    assert (stated["sentence"], tokens, answer["sentence"]) == (said, said, said)


@pytest.mark.parametrize(
    ("gap", "said"),
    [
        (
            {"unrated": {"KES": [*range(1960, 1980)]}, "window": [1980, 2025]},
            "There is no exchange rate for Kenyan shillings in 1960 to 1979. "
            "The years 1980 to 2025 convert.",
        ),
        (
            {"unrated": {}},
            "There is no exchange rate for Kenyan shillings in 1960 to 1969 and other years.",
        ),
        (
            {
                "unrated": {"KES": [*range(1960, 1980)], "SAR": [2024]},
                "asked": 2024,
                "accepted": [],
                "window": [1980, 2025],
                "window_base_year": 2023,
            },
            "There is no exchange rate for Kenyan shillings in 1960 to 1979 and Saudi riyals in "
            "2024. No base year converts these figures in this currency. "
            "The years 1980 to 2025 convert, with base year 2023.",
        ),
    ],
    ids=["whole-gap", "cut-short", "no-base-year"],
)
def test_a_long_gap_is_stated_whole_with_the_years_that_convert(
    gap: dict[str, Any], said: str
) -> None:
    """The cause names ten years at most, and the tables say the rest."""
    cause = {
        "code": "rate_missing",
        "entities": [f"CurrencyKES@{year}" for year in range(1960, 1970)],
        "truncated": True,
    }
    facts = projection.rate_gap_facts(
        {"reason": "rate_coverage_gap", "cause": cause, "rate_gap": gap}
    )
    assert facts is not None
    assert facts[0] == said
    assert facts[1].get("base_years") == ([] if "accepted" in gap else None)


_KES = {"code": "KES", "noun": "Kenyan shillings", "base_years": [*range(2000, 2024), 2025]}


@pytest.mark.parametrize(
    ("unit", "facet", "expected"),
    [
        (
            {"currency": {"role": "recipient"}, "prices": "current"},
            None,
            [("Current Kenyan shillings", True), ("Constant 2023 Kenyan shillings", False)],
        ),
        (
            {"currency": {"role": "recipient"}, "prices": "current"},
            "USD",
            [("Current Kenyan shillings", True), ("Constant 2023 Kenyan shillings", False)],
        ),
        (
            None,
            "USD",
            [
                ("Current US dollars", True),
                ("Constant 2023 US dollars", False),
                ("Current Kenyan shillings", False),
                ("Constant 2023 Kenyan shillings", False),
            ],
        ),
    ],
    ids=["role-currency", "role-currency-over-the-facet", "served-facet"],
)
@pytest.mark.usefixtures("fixture_rules")
def test_the_active_unit_row_is_the_unit_in_force(
    unit: dict[str, Any] | None, facet: str | None, expected: list[tuple[str, bool]]
) -> None:
    """A definition that states its unit in a role's currency serves the currency the
    conversion gives that role, whatever currency the unit facet carries, and offers that
    currency's other price basis; one that states no unit serves the unit facet's currency."""
    base = _FLOW_BASE | ({"unit": unit} if unit else {})
    res = {
        "facets": {"unit": {"ref": f"Currency{facet}", "currency": facet}} if facet else {},
        "price_bases": [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
        "unit_conversion": {
            "currencies": [
                _USD | {"current_years": _WINDOW, "constant_years": _WINDOW},
                _KES | {"current_years": _WINDOW, "constant_years": _WINDOW},
            ],
            "default_base_year": 2024,
            "role_currencies": {"destination": "KES"},
        },
        "download": {"window": _WINDOW},
    }
    rows = projection._unit_alternatives(res, "spec_x", base, base)
    assert [(row["label"], row["active"]) for row in rows] == expected
    assert rows[0]["params"]["unit"]["currency"] == ("KES" if unit else "USD")


@pytest.mark.parametrize("described", [False, True], ids=["answered", "described"])
@pytest.mark.parametrize(
    ("phrase", "asked"),
    [
        ("in constant 2015 dollars", True),
        ("in current prices", True),
        ("in euros", False),
        (None, False),
    ],
    ids=["constant-dollars", "current-prices", "currency-only", "no-unit"],
)
@pytest.mark.usefixtures("fixture_rules")
def test_the_active_unit_row_is_asked_where_the_question_fixed_the_price_basis(
    phrase: str | None, asked: bool, described: bool
) -> None:
    """The served unit row states `settled_by: asked` where the question's unit words bound
    the price basis, and otherwise the default a rule axis states, `held` on a described
    dataset; a currency alone leaves the price basis open. Only the active row states it."""
    facet: dict[str, Any] = {"ref": "CurrencyUSD", "label": "US Dollar", "currency": "USD"}
    if phrase is not None:
        outcome = bind_unit_text(
            phrase, policy=UnitDefaultPolicy(currency="USD", base_year=lambda: 2023)
        )
        assert isinstance(outcome, BoundUnitRequest)
        facet["request_basis"] = outcome.request_basis
    res = {
        "facets": {"unit": facet},
        "price_bases": [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
        "unit_conversion": {
            "currencies": [_USD | {"current_years": _WINDOW, "constant_years": _WINDOW}],
            "default_base_year": 2024,
        },
        "download": {"window": _WINDOW},
    }
    token = projection._DESCRIBED.set(described)
    try:
        active, other = projection._unit_alternatives(res, "spec_x", _FLOW_BASE, _FLOW_BASE)
    finally:
        projection._DESCRIBED.reset(token)
    expected = "asked" if asked else "held" if described else "assumed"
    assert (active["active"], active["settled_by"]) == (True, expected)
    assert "settled_by" not in other


def _clause_texts(part: dict[str, Any], segment: str) -> str:
    return "".join(t["text"] for t in part.get("tokens") or [] if t["segment"] == segment)


def test_every_recorded_parts_tokens_are_its_sentence_and_its_names_hold_their_nodes() -> None:
    """Over every recorded answer projected now: a part's token texts concatenate to its
    sentence, every node a token holds is a node of its names, a definite part's sentence
    closes with its own departures and assumptions, and a lone definite part's sentence is
    the v1 answer's sentence."""
    recorded = _recorded_responses()
    tokened = lone = 0
    broken = []
    for case, response in recorded:
        answer = project(response, context=CONTEXT)
        parts_v1 = response.parts if isinstance(response, Resolution) else []
        for part_v1, part in zip(parts_v1, answer.get("parts") or [], strict=True):
            tokens = part.get("tokens") or []
            if not tokens:
                continue
            tokened += 1
            named = {n.get("node") for n in part.get("names") or []}
            if (
                "".join(t["text"] for t in tokens) != part.get("sentence")
                or not {t["node"] for t in tokens if "node" in t} <= named
            ):
                broken.append((case, part["index"], "join"))
            if part_v1.status == "definite" and (
                _clause_texts(part, "departure")
                != "".join(f" {text}" for text in dict.fromkeys(d.text for d in part_v1.departures))
                or not all(a.text in _clause_texts(part, "assumption") for a in part_v1.assumptions)
            ):
                broken.append((case, part["index"], "clauses"))
        if len(parts_v1) == 1 and parts_v1[0].status == "definite" and response.rendered_sentence:
            lone += 1
            if answer["parts"][0].get("sentence") != response.rendered_sentence:
                broken.append((case, 0, "lone"))
    assert len(recorded) > 250
    assert tokened > 200
    assert lone > 100
    assert broken == []


def _parts_of(name: str, exchange: int) -> tuple[Resolution, list[dict[str, Any]]]:
    response = _scenario(name)[exchange]
    assert isinstance(response, Resolution)
    answer = project(response, context=CONTEXT)
    assert schema_errors(answer) == []
    return response, answer["parts"]


def test_a_definite_parts_sentence_closes_with_its_departures() -> None:
    response, (part,) = _parts_of("fetch-spec-group-narrowed", 0)
    (part_v1,) = response.parts
    assert len(part_v1.departures) == 3
    departures = [t for t in part["tokens"] if t["segment"] == "departure"]
    assert "".join(t["text"] for t in departures) == "".join(
        f" {d.text}" for d in part_v1.departures
    )
    assert part["sentence"] == response.rendered_sentence
    assert part["sentence"] == "".join(t["text"] for t in part["tokens"])


def test_a_definite_parts_sentence_closes_with_its_assumptions_clause() -> None:
    response, (part,) = _parts_of("fetch-spec-entity-dropped", 0)
    (part_v1,) = response.parts
    (assumption,) = part_v1.assumptions
    assert part["tokens"][-1] == {
        "kind": "text",
        "text": f" Assumed: {assumption.text}.",
        "segment": "assumption",
    }
    assert part["sentence"] == response.rendered_sentence


def test_each_of_several_parts_states_its_own_clauses_and_not_its_siblings() -> None:
    response, parts = _parts_of("choose-candidate-echoes-assumptions", 1)
    assert [p.status for p in response.parts] == ["definite", "definite"]
    for part_v1, part in zip(response.parts, parts, strict=True):
        assumptions = [a.text for a in part_v1.assumptions]
        clause = f" Assumed: {'; '.join(assumptions)}." if assumptions else ""
        assert _clause_texts(part, "departure") == "".join(f" {d.text}" for d in part_v1.departures)
        assert _clause_texts(part, "assumption") == clause
        heading = "".join(t["text"] for t in part["tokens"] if t["segment"] != "departure")
        assert heading.startswith(part_v1.spec.resolved.rendered_sentence)
    assert parts[0]["sentence"] != parts[1]["sentence"]


def test_a_part_whose_spec_states_no_plan_has_no_tokens_and_its_specs_sentence() -> None:
    """Two definite parts whose answer plan joins them ("Germany's X and Y to Kenya") and
    whose Specs state no plan: each part's sentence is its Spec's, never a stretch of the
    joined plan with its connectors lost."""
    (response,) = _scenario("search-sources-offered")[3:4]
    wire = response.model_dump(mode="json", exclude_none=True)
    assert wire["sentence_plan"]
    for p in wire["parts"]:
        del p["spec"]["resolved"]["sentence_plan"]
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    for p, part in zip(wire["parts"], answer["parts"], strict=True):
        assert "tokens" not in part
        assert part["sentence"] == p["spec"]["resolved"]["rendered_sentence"]


@pytest.mark.parametrize("exact", [True, False])
def test_a_code_name_carries_whether_the_code_is_exact(exact: bool) -> None:
    (response,) = _scenario("answer-timed-out")
    wire = response.model_dump(mode="json", exclude_none=True)
    (code,) = wire["parts"][0]["spec"]["resolved"]["stat_vars"]["source_codes"]
    code["exact"] = exact
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    codes = [n for n in answer["parts"][0]["names"] if n["kind"] == "code"]
    assert codes == [{"kind": "code", "text": code["code"], "exact": exact}]


def _recorded_wire(name: str, exchange: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """A recorded answer as its wire form and its first definite part's resolved Spec."""
    response = _scenario(name)[exchange]
    wire = response.model_dump(mode="json", exclude_none=True)
    part = next(p for p in wire["parts"] if p["status"] == "definite")
    return wire, part["spec"]["resolved"]


def _first_definite(wire: dict[str, Any]) -> dict[str, Any]:
    answer = project(Resolution.model_validate(wire), context=CONTEXT)
    assert schema_errors(answer) == []
    return next(p for p in answer["parts"] if p["status"] == "definite")


@pytest.mark.parametrize("skills", [["oda-dac2a", "oda-channels"], None])
def test_a_parts_guides_are_the_guides_its_spec_names(skills: list[str] | None) -> None:
    wire, resolved = _recorded_wire("answer-timed-out")
    if skills is None:
        resolved.pop("skills", None)
    else:
        resolved["skills"] = skills
    assert _first_definite(wire).get("guides") == skills


def test_each_held_back_run_is_stated_by_its_years_kind_and_source() -> None:
    """Each v1 held-back run is one structured run beside its phrase; the phrase for the
    series a latest answer's year leaves out is no run."""
    wire, resolved = _recorded_wire("answer-timed-out")
    (run,) = resolved["coverage"]["held_back"]
    resolved["coverage"]["held_back"].append(run | {"kind": "partial", "served": True})
    resolved["headline"]["missing_year"] = {"series": 3, "start_year": 2019, "end_year": 2023}
    coverage = _first_definite(wire)["coverage"]
    assert len(coverage["held_back"]) == 3
    assert coverage["held_back_runs"] == [
        {
            "start_year": run["start_year"],
            "end_year": run["end_year"],
            "partial": partial,
            "served": served,
            "source": run["source"],
            "source_name": run["source_name"],
        }
        for partial, served in [(False, False), (True, True)]
    ]


@pytest.mark.parametrize(
    ("years", "scope", "stated"),
    [
        (
            {"start_year": 1960, "end_year": 2024, "gap_years": [1991], "gaps_known": True},
            {},
            {"from": 1960, "to": 2024, "gap_years": [1991]},
        ),
        (
            {"start_year": 1960, "end_year": 2024, "gaps_known": True},
            {},
            {"from": 1960, "to": 2024, "gap_years": []},
        ),
        (
            {"start_year": 1960, "end_year": 2024, "gaps_known": False},
            {},
            {"from": 1960, "to": 2024},
        ),
        ({"start_year": 1960, "end_year": 2024, "gaps_known": True}, {"unsettled": "limit"}, None),
        (None, {}, None),
    ],
    ids=["gaps", "no-gaps", "gaps-unknown", "places-unsettled", "years-unknown"],
)
def test_a_part_of_one_year_states_the_years_its_series_hold(
    years: dict[str, Any] | None, scope: dict[str, Any], stated: dict[str, Any] | None
) -> None:
    window = {"start_year": 2020, "end_year": 2020}
    coverage = _projected(
        {
            "coverage": _EXACT_COVERAGE | {"window": window},
            "years_with_data": years,
            "scope": scope,
        }
    )["coverage"]
    assert (coverage["from"], coverage["to"]) == (2020, 2020)
    assert coverage.get("years_with_data") == stated


@pytest.mark.parametrize("unsettled", [False, True])
def test_a_part_of_one_year_counts_the_providers_of_the_years_beside_it(unsettled: bool) -> None:
    counts = {
        "2025": {"origin": 55, "destination": 1},
        "2024": {"origin": 64, "destination": 1},
        "2023": {"destination": 1},
    }
    coverage = _projected(
        {
            "coverage": _EXACT_COVERAGE,
            "headline": {"recent_parties": counts},
            "role_axis_facts": [{"role": "origin", "member_count": 81}],
            "scope": {"unsettled": "limit"} if unsettled else {},
        }
    )["coverage"]
    assert coverage.get("recent_years") == (
        None
        if unsettled
        else [
            {"year": 2025, "providers": 55},
            {"year": 2024, "providers": 64},
        ]
    )


def test_a_part_open_on_both_sides_counts_both_beside_its_year() -> None:
    counts = {"2025": {"origin": 3, "destination": 9}}
    part = _projected(
        {
            "coverage": _EXACT_COVERAGE,
            "headline": {"recent_parties": counts},
            "role_axis_facts": [{"role": role} for role in ("origin", "destination")],
        }
    )
    assert part["coverage"]["recent_years"] == [{"year": 2025, "providers": 3, "recipients": 9}]


def test_a_recorded_answer_states_no_recent_years() -> None:
    """The v1 wire leaves `recent_parties` out, and its `role_counts` count the totals."""
    counts = [{"year": 2025, "role_counts": {"financingProvider": 69}}]
    part = _projected(
        {
            "coverage": _EXACT_COVERAGE,
            "headline": {"recent_years": counts},
            "role_axis_facts": [{"role": "origin", "member_count": 81}],
        }
    )
    assert "recent_years" not in part["coverage"]


def test_a_part_that_names_every_side_counts_none_beside_its_year() -> None:
    counts = {"2025": {"origin": 1, "destination": 1}}
    part = _projected({"coverage": _EXACT_COVERAGE, "headline": {"recent_parties": counts}})
    assert "recent_years" not in part["coverage"]


def _registry_group(group: dict[str, Any], registry: bool) -> str:
    """The node that names `group`: its graph node, or with `registry` the membership
    registry id it holds in place of one."""
    if registry:
        del group["ref"]
        group["group_id"] = "groups/OECD.DAC"
    return group.get("ref") or group["group_id"]


@pytest.mark.parametrize("registry", [False, True], ids=["graph-node", "registry-id"])
def test_a_member_of_an_expanded_group_names_the_group_and_a_named_set_does_not(
    registry: bool,
) -> None:
    """A group the graph has no node for is named by its registry id, on its own name and
    on each member's `member_of`."""
    wire, resolved = _recorded_wire("choose-candidate-two-parts")
    ((role, group),) = resolved["entity_groups"].items()
    node = _registry_group(group, registry)
    members = {e["ref"] for e in resolved["entities"] if e["role"] == role}
    assert len(members) > 1
    part_names = _first_definite(wire)["names"]
    assert node in {n.get("node") for n in part_names}
    names = {n["node"]: n for n in part_names if n.get("node") in members}
    assert names.keys() == members
    assert {n.get("member_of") for n in names.values()} == {node}
    del resolved["entity_groups"]
    as_set = [n for n in _first_definite(wire)["names"] if n.get("node") in members]
    assert as_set
    assert all("member_of" not in n for n in as_set)


@pytest.mark.parametrize(
    ("own_node", "registry"),
    [(False, False), (True, False), (False, True)],
    ids=["total-node", "group-node", "registry-id"],
)
def test_the_total_a_role_binds_names_its_group_as_total_of(own_node: bool, registry: bool) -> None:
    """A role that binds the total its dataset publishes for a group names the total with
    the group as `total_of`, so a reader counting the parties the part serves can leave the
    total out. A total published under the group's own node (the Group of Seven) is one
    name with that node as `total_of`. A group the graph has no node for is named by its
    registry id."""
    wire, resolved = _recorded_wire("choose-candidate-two-parts")
    ((role, group),) = resolved["entity_groups"].items()
    node = _registry_group(group, registry)
    total = node if own_node else "DACTotal"
    group["total"] = total
    first = next(e for e in resolved["entities"] if e["role"] == role)
    others = [e for e in resolved["entities"] if e["role"] != role]
    resolved["entities"] = [first | {"ref": total, "label": "Sub-Saharan Africa, total"}, *others]
    names = {n.get("node"): n for n in _first_definite(wire)["names"]}
    assert names[total].get("total_of") == node
    assert "member_of" not in names[total]
    assert [n for n in names.values() if n.get("total_of")] == [names[total]]
    assert node in names


def test_a_whole_populations_total_names_its_own_node_as_total_of() -> None:
    """A resolved entity that is a total no group names ("Official Donors, Total") is named
    with its own node as `total_of`, so a reader counting the parties leaves it out."""
    wire, resolved = _recorded_wire("choose-candidate-two-parts")
    ((role, _),) = resolved["entity_groups"].items()
    del resolved["entity_groups"]
    first = next(e for e in resolved["entities"] if e["role"] == role)
    others = [e for e in resolved["entities"] if e["role"] != role]
    whole = {"ref": "DACOfficialDonors", "label": "Official Donors, Total", "party_kind": "total"}
    resolved["entities"] = [first | whole, *others]
    names = {n.get("node"): n for n in _first_definite(wire)["names"]}
    assert names["DACOfficialDonors"].get("total_of") == "DACOfficialDonors"
    assert [n for n in names.values() if n.get("total_of")] == [names["DACOfficialDonors"]]


_EXACT_COVERAGE = {"kind": "exact", "observation_count": 12}


def _projected(resolved: dict[str, Any]) -> dict[str, Any]:
    part = {"status": "definite", "spec": {"resolved": resolved}}
    base = projection._part_base(part, None)
    return projection._part(0, part, base, None, alone=True, partial=False)


@pytest.mark.parametrize(
    ("download", "counts"),
    [
        (
            {"rows": 0, "rows_exact": True, "series": 0},
            {"rows": 0, "rows_exact": True, "series": 0},
        ),
        ({"rows": None, "rows_exact": False, "series": None}, {"rows_exact": False}),
        (
            {"rows": 24, "rows_exact": True, "series": 2},
            {"rows": 24, "rows_exact": True, "series": 2},
        ),
        (None, {"rows": 12, "rows_exact": True}),
    ],
    ids=["zero-rows", "unknown-rows", "two-places", "no-download"],
)
@pytest.mark.parametrize(
    "other_counts",
    [
        {"stat_vars": {"served_count": 1}},
        {"headline": {"series": 1, "role_counts": {"observationAbout": 2}}},
    ],
    ids=["one-variable", "one-series-in-the-headline-year"],
)
def test_coverage_counts_series_from_the_download_alone(
    other_counts: dict[str, Any], download: dict[str, Any] | None, counts: dict[str, Any]
) -> None:
    """One variable for two places is two series, which a count of variables or of one
    year's series does not say, so a part with no download facts states no count."""
    resolved: dict[str, Any] = {"coverage": _EXACT_COVERAGE, **other_counts}
    if download is not None:
        resolved["download"] = download
    coverage = _projected(resolved)["coverage"]
    assert {k: coverage[k] for k in ("rows", "rows_exact", "series") if k in coverage} == counts


@pytest.mark.parametrize(("count", "total"), [(20, {}), (21, {"total": 21})])
def test_a_unit_per_series_warning_names_twenty_variables_and_counts_more(
    count: int, total: dict[str, int]
) -> None:
    members = [{"ref": f"dc/{i}", "label": f"Variable {i}"} for i in range(count)]
    resolved = {
        "facets": {"unit": {"selection": "per_series"}},
        "stat_vars": {"per_series_members": members},
    }
    (warning,) = [w for w in _projected(resolved)["warnings"] if w["code"] == "unit_per_series"]
    named = [{"id": m["ref"], "label": m["label"]} for m in members[:20]]
    assert warning["params"] == {"members": named, **total}
    assert _unstated({"warnings": [warning]}) == set()


@pytest.mark.parametrize(("series", "total"), [(44, {"total": 22}), (45, {})])
def test_a_preview_names_each_variable_once_and_counts_them_only_when_it_is_whole(
    series: int, total: dict[str, int]
) -> None:
    """A composite's preview of 22 variables at two places, of `series` series."""
    shown = [{"stat_var": {"ref": f"dc/{i}"}} for i in range(22) for _ in range(2)]
    resolved = {
        "facets": {"unit": {"selection": "per_series"}},
        "observations": {"series": shown},
        "download": {"series": series},
    }
    (warning,) = [
        w for w in projection._member_warnings(resolved) if w["code"] == "unit_per_series"
    ]
    named = [{"id": f"dc/{i}", "label": f"dc/{i}"} for i in range(20)]
    assert warning["params"] == {"members": named, **total}


def test_a_part_with_no_provenance_facet_names_every_source_it_serves() -> None:
    resolved = {
        "facets": {"provenance": {"basis": "per_series"}},
        "trace": {
            "resolved_sources": [
                {"ref": "dc/p/crs", "label": "CRS"},
                {"ref": "dc/p/iati", "label": "IATI"},
            ]
        },
    }
    names = _projected(resolved)["names"]
    assert [(n["node"], n["origin"]) for n in names if n["kind"] == "source"] == [
        ("dc/p/crs", "served"),
        ("dc/p/iati", "served"),
    ]


def test_the_recordings_hold_every_recorded_answer() -> None:
    assert len(_recorded_responses()) - len(PANEL) == 86


@pytest.mark.parametrize(
    ("base_code", "measure", "about"),
    [
        ("DAC1AidType1010", None, "bilateral flows only"),
        ("DAC1AidType1010", "gross disbursements", "gross disbursements; bilateral flows only"),
        ("DAC1AidType1015", None, None),
    ],
)
def test_a_source_that_counts_less_of_a_providers_aid_says_so(
    monkeypatch: pytest.MonkeyPatch, base_code: str, measure: str | None, about: str | None
) -> None:
    def flow(table: str, **slots: str) -> dict[str, Any]:
        return {
            "family": f"provenance/{table}@FinancialFlow|amount|measuredValue|Nominal|",
            "shape": {"measure": "amount", "slots": slots},
        }

    monkeypatch.setattr(edits, "public_of", dict)
    source = {"measure_label": measure, "measure_differs": measure is not None}

    assert (
        projection._source_about(
            source,
            flow("OECDDAC1", dac1AidType=base_code),
            flow("OECDCreditorReportingSystem"),
        )
        == about
    )
