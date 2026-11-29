"""A stored recipe computed again in one call under `selection`, which narrows the populations
of a rolling recipe replayed under `rolling: "tree"`, and the verdict gate it goes through.

The rolling recipe is `_replay_cases`'. The roots come from a double source
(`_analysis_doubles.FakeRootSource`); the frames, versions and recipes go through the store
SQL."""

from __future__ import annotations

import hashlib
import unicodedata
from typing import Any

import pytest
import rfc8785

from datasets_api.analysis import (
    AnalysisRequest,
    AnchorRequest,
    prepare_analysis,
    run_analysis,
    run_anchor,
)
from dfo_analysis_engine.execution_identity import current_execution_identity
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.recipe import derived_nodes
from dfo_analysis_engine.rolling import anchor_populations

from ._analysis_doubles import (
    AID,
    AID_V1,
    POPULATION,
    POPULATION_V1,
    Stores,
    dataset,
    step,
)
from ._replay_cases import (
    JOINED,
    KENYA,
    SELECTION,
    narrowed_request,
    pair_of,
    replay_twice_at_once,
    rolling_frame,
    rolling_roots,
)
from ._verdict_cases import CASES, VerdictCase, hold
from .test_analysis_door import _client

_PATH = "/api/datasets/analysis"


def _recipe(stores: Stores, frame: FrameRef) -> dict[str, Any]:
    record = stores.recipe_store.read_recipe(
        spec_id=frame.spec_id, content_version=frame.content_version
    )
    assert record is not None
    return dict(record.body)


def _rolling_populations(recipe: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [
        node["op_spec"]["parameters"]["rolling"]["population"]
        for node in derived_nodes(recipe["tree"])
        if "rolling" in node["op_spec"]["parameters"]
    ]


def test_a_narrowed_replay_counts_the_populations_and_period_the_client_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card drawing Kenya alone replays the frame's recipe in one call. Its populations are
    those dfo-ai's card rules computed from the stored recipe and its root frames' columns
    (`dfo_analysis_engine.rolling.anchor_populations` with the selection), recorded here as
    dfo-ai's rolling card test records them for a keyed join, and its period is the one the
    anchor route takes over them, 2023 where the frame's own is 2022."""
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    source_recipe = _recipe(stores, frame)
    kenya = {"spec_id": AID, "bindings": {"financingRecipient": [KENYA]}}
    recorded = [
        {
            "pair": [[kenya], [{**kenya, "spec_id": POPULATION}]],
            "keys": {"financingRecipient": "financingRecipient"},
        }
    ]
    client_side = anchor_populations(
        source_recipe["tree"],
        source_recipe["roots"],
        root_columns=[
            roots.frames[(root["dataset"]["spec_id"], root["dataset"]["content_version"])].columns
            for root in source_recipe["roots"]
        ],
        selection=SELECTION,
    )
    anchor, _ = run_anchor(
        AnchorRequest.model_validate(
            {
                "roots": [dataset(AID, AID_V1), dataset(POPULATION, POPULATION_V1)],
                "populations": recorded,
            }
        ),
        source=roots,
    )

    with _client(stores, roots, monkeypatch) as client:
        narrowed = client.post(_PATH, json=narrowed_request(frame))

    assert narrowed.status_code == 200, narrowed.text
    body = narrowed.json()
    assert "summary" not in body
    member = body["ref"]["members"][0]
    replayed = FrameRef(
        spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
    )
    assert replayed != frame
    assert client_side == recorded
    assert _rolling_populations(_recipe(stores, replayed)) == [recorded, recorded]
    assert _rolling_populations(source_recipe) != [recorded, recorded]
    assert anchor.period == "2023"
    assert [(period["offset"], period["period"]) for period in body["resolved_periods"]] == [
        (0, anchor.period)
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"tree": JOINED},
        {"rolling": None},
        {"verify": True},
        {"selection": {}},
        {"selection": {"financingRecipient": []}},
    ],
    ids=["step-tree", "no-rolling-tree", "verify", "no-column", "no-value"],
)
def test_a_selection_outside_a_narrowed_rolling_replay_refuses_as_invalid(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]
) -> None:
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    request = {
        key: value for key, value in narrowed_request(frame, **fields).items() if value is not None
    }
    if fields.get("verify"):
        request.pop("include")

    with _client(stores, roots, monkeypatch) as client:
        refused = client.post(_PATH, json=request)

    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "request_invalid"


def test_a_selection_column_no_rolling_path_carries_refuses_op_spec_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A misspelt column narrows no series, so the replay refuses it in place of counting
    every series."""
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)

    with _client(stores, roots, monkeypatch) as client:
        refused = client.post(
            _PATH, json=narrowed_request(frame, selection={"financingRecipeint": [KENYA]})
        )

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "op_spec_invalid"
    assert "financingRecipeint" in refused.json()["detail"]


def test_a_selection_over_a_recipe_that_does_not_roll_refuses_op_spec_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = rolling_roots(stores)
    fixed = run_analysis(
        AnalysisRequest.model_validate(
            {"tree": step("aggregate", dataset(AID, AID_V1), aggregation="sum")}
        ),
        source=roots,
        stores=stores.analysis(),
    ).evaluation.ref

    with _client(stores, roots, monkeypatch) as client:
        refused = client.post(_PATH, json=narrowed_request(fixed))

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "op_spec_invalid"


def test_a_request_without_selection_is_keyed_by_its_other_members() -> None:
    """The key's preimage holds `selection` only when a request states one."""
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    plain = prepare_analysis(
        AnalysisRequest.model_validate({"tree": pair_of(frame), "rolling": "tree"}), source=roots
    )
    narrowed = prepare_analysis(
        AnalysisRequest.model_validate(narrowed_request(frame)), source=roots
    )
    preimage = {
        "answer_format": "analysis_answer/5",
        "tree": plain.working,
        "roots": [dict(root.record) for root in plain.resolved],
        "versions": [root.version() for root in plain.resolved],
        "latest": False,
        "execution_identity": current_execution_identity().canonical_string(),
    }

    assert plain.key == hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()
    assert narrowed.working == plain.working
    assert narrowed.key != plain.key


# One value and one column, each spelled with a precomposed letter (NFC) and with a combining
# mark (NFD).
_COMPOSED = "C\u00f4te d'Ivoire"
_DECOMPOSED = "Co\u0302te d'Ivoire"
_REGION = "r\u00e9gion"


@pytest.mark.parametrize(
    ("sent", "spelled"),
    [
        (
            {"financingRecipient": [_DECOMPOSED, KENYA]},
            {"financingRecipient": [_COMPOSED, KENYA]},
        ),
        (
            {_REGION: ["b"], unicodedata.normalize("NFD", _REGION): ["a", "b"]},
            {_REGION: ["a", "b"]},
        ),
    ],
    ids=["value", "column"],
)
def test_one_selection_in_two_spellings_keys_one_run(
    sent: dict[str, list[str]], spelled: dict[str, list[str]]
) -> None:
    """`selection` is read in NFC, as the engine names a bound column and value, and columns
    that normalise to one name are merged, so one selection keys one run however it is
    spelled."""
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    request = AnalysisRequest.model_validate(narrowed_request(frame, selection=sent))
    canonical = AnalysisRequest.model_validate(narrowed_request(frame, selection=spelled))

    assert request.selection == spelled
    assert (
        prepare_analysis(request, source=roots).key == prepare_analysis(canonical, source=roots).key
    )


# `root-index-past-roots` points the tree at root 1, past the one root of the table's own tree; the
# rolling recipe holds two roots, so its body is no case of that verdict here.
_NARROWED_CASES = [case for case in CASES if case.id != "root-index-past-roots"]


@pytest.mark.parametrize("case", _NARROWED_CASES, ids=lambda case: case.id)
def test_a_narrowed_replay_answers_by_its_recipes_verdict(
    monkeypatch: pytest.MonkeyPatch, case: VerdictCase
) -> None:
    """A narrowed replay expands its bare derived root through the gate every run that stores
    its answer holds an expansion to (`analysis._recipe_roots`), so a recipe whose verdict is
    not `Replayable` refuses with the code a bare replay of it answers."""
    stores = Stores()
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    hold(stores, frame, case.change(_recipe(stores, frame)))

    with _client(stores, roots, monkeypatch) as client:
        replayed = client.post(_PATH, json=narrowed_request(frame))

    if case.code is None:
        assert replayed.status_code == 200, replayed.text
        return
    assert replayed.json()["code"] == case.code, replayed.text


def test_two_instances_replaying_one_narrowed_card_at_once_store_one_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replay_twice_at_once(Stores(), monkeypatch)
