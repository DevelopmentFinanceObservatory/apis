"""The v2 answer projection over recorded and offline engine answers.

Every projected answer is validated against the packaged contract's `Answer` schema, so a
drift between the projection and the contract fails here.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from dfo_spec_kit import identity

from dfo_apis.search.models.doors.request import ResolveRequest
from dfo_apis.search.models.doors.response import (
    CatalogueAnswer,
    DeclinedAnswer,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.candidates import Mark, Reading, distinct_sentences
from dfo_apis.v2.answer.named import named_dataset
from dfo_apis.v2.answer.projection import ALTERNATIVE_CAPS, project
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from scripts.sentence_golden import golden_parts
from search.engine.events import ResponseEvent
from search.eval.cases import load_cases
from search.eval.runner import build_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import build_materialise_double, offline_events
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors

PANEL_DIR = Path(__file__).parents[3] / "fixtures" / "sentence_panel"
_ENVELOPE = {"engine_build": "panel", "trace_id": "panel", "warnings": []}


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
    assert schema_errors(answer) == []
    assert [p["index"] for p in answer["parts"]] == list(range(len(response.parts)))


@cache
def _offline(case_id: str) -> ResolveResponse | None:
    (case,) = [c for c in load_cases() if c.id == case_id]
    request = ResolveRequest.model_validate(build_request(case))
    materialise_graph, materialise_sdmx, _ = build_materialise_double({})
    try:
        events = offline_events(
            request,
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
]


@pytest.mark.parametrize("case_id", OFFLINE_CASES)
def test_an_offline_answer_projects_onto_the_contract(case_id: str) -> None:
    response = _offline(case_id)
    assert response is not None
    answer = project(response, context=CONTEXT)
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
        {"method": "GET", "href": "/v2"}
    ]


def test_an_out_of_scope_question_is_declined_with_stop() -> None:
    response = _offline("oos-temperature-guatemala-city")
    assert isinstance(response, DeclinedAnswer)
    answer = project(response, context=CONTEXT)
    assert (answer["status"], answer["parts"]) == ("declined", [])
    assert answer["refusal"]["action"] == "stop"


def test_a_no_data_refusal_states_the_readings_dfo_elected() -> None:
    response = _offline("agricultural-land-kenya")
    assert isinstance(response, Resolution)
    (part_v1,) = response.parts
    assert part_v1.status == "no_data"
    count = part_v1.no_data.elected_count
    assert count is not None
    (part,) = project(response, context=CONTEXT)["parts"]
    assert part["refusal"]["detail"].startswith(f"DFO elected {count} reading")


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
    for part in project(response, context=CONTEXT)["parts"]:
        sentences = [c["sentence"] for c in part.get("candidates") or []]
        assert len(sentences) == len(set(sentences))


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


def test_an_equal_qualifier_falls_back_to_the_node_then_the_dataset() -> None:
    readings = [
        _reading("spec_a", "GDP.", Mark("GDP", "Nominal", "Price basis")),
        _reading("spec_b", "GDP.", Mark("GDP", "Real", "Price basis")),
        _reading("spec_c", "GDP."),
    ]
    assert [c["sentence"] for c in distinct_sentences(readings)] == [
        "GDP (Price basis) (Nominal).",
        "GDP (Price basis) (Real).",
        "GDP.",
    ]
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


@pytest.mark.parametrize("relation", ["measure", "related"])
def test_each_relation_is_capped_and_marks_the_cut(relation: str) -> None:
    _, response = _definite_wire()
    spec = response.parts[0].spec
    definition = spec.definition.model_dump(mode="json", exclude_none=True)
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
    assert schema_errors(project(_with_resolved(response, **resolved), context=CONTEXT)) == []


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
    assert schema_errors(answer) == []


def test_the_preview_is_the_latest_embedded_reading() -> None:
    _, response = _definite_wire()
    observations = {
        "series": [
            {
                "stat_var": {"ref": "sv", "label": "GDP"},
                "entities": [],
                "points": [{"date": "2021", "value": 1.5}, {"date": "2022", "value": 2.5}],
                "total_obs": 2,
            }
        ],
        "total_obs": 2,
        "truncated": False,
    }
    (part,) = project(_with_resolved(response, observations=observations), context=CONTEXT)["parts"]
    assert part["preview"]["period"] == "2022"
    assert part["preview"]["value"] == 2.5


def test_the_route_mode_follows_the_thresholds() -> None:
    _, response = _definite_wire()
    wire = response.model_dump(mode="json", exclude_none=True)
    for probability, mode in [(0.9, "auto"), (0.4, "offer"), (0.1, None)]:
        wire["route"] = {"target": "studio", "mode": "offer", "probability": probability}
        answer = project(Resolution.model_validate(wire), context=CONTEXT)
        assert (answer.get("route") or {}).get("mode") == mode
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


def test_an_open_role_assumption_clears_the_open_role_it_lists() -> None:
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
    listed_base = {"shape": {"measure": "amount"}, "open_roles": ["provider"]}
    assert edits.clearing_edit("spec_x", listed_base, "origin:") == {
        "base": "spec_x",
        "clear": ["open_roles.provider"],
    }


def test_a_source_option_becomes_the_difference_of_the_two_definitions() -> None:
    base = {
        "identity_version": 1,
        "shape": {"measure": "amount"},
        "roles": {"provider": ["country/DEU"], "recipient": ["country/KEN"]},
        "facets": {"provenance": "dc/s/OECD_CRS"},
        "window": {"kind": "all"},
    }
    target = base | {
        "facets": {"provenance": "dc/s/OECD_DAC2a"},
        "roles": {"recipient": ["country/KEN"]},
    }
    assert edits.edit_between("spec_x", base, target) == {
        "base": "spec_x",
        "set": {"facets": {"provenance": "dc/s/OECD_DAC2a"}},
        "clear": ["roles.provider"],
    }
    assert edits.edit_between("spec_x", base, base | {"shape": {"measure": "other"}}) is None
