"""The rolling recipe the one-call replay tests compute again: two rolling filters, one on each
of two datasets, joined by recipient. Kenya alone holds 2023 on both sides, so the latest year
over every recipient is 2022 and over Kenya alone 2023. Kept apart from the door tests so the
live replay test imports no app."""

from __future__ import annotations

import threading
from typing import Any

import pytest

import datasets_api.analysis as analysis
from datasets_api.analysis import AnalysisRequest, prepare_analysis, run_analysis, run_prepared
from dfo_analysis_engine.frame_ref import FrameRef

from ._analysis_doubles import (
    AID,
    AID_V1,
    POPULATION,
    POPULATION_V1,
    FakeRootSource,
    Stores,
    aid_frame,
    dataset,
    source,
    step,
)

KENYA = "country/KEN"
_TO_2022 = ("2021", "2022")
_TO_2023 = ("2021", "2022", "2023")
_YEARS = {KENYA: _TO_2023, "country/GHA": _TO_2022, "country/NGA": _TO_2022}
_LATEST = {"anchor": "latest", "offset": 0}


def rolling_roots(stores: Stores) -> FakeRootSource:
    """The two datasets, each holding Kenya to 2023 and the others to 2022."""
    return source(
        stores,
        frames={
            (AID, AID_V1): aid_frame(recipient_years=_YEARS),
            (POPULATION, POPULATION_V1): aid_frame(stat_var="dcid:Other", recipient_years=_YEARS),
        },
        newest={AID: AID_V1, POPULATION: POPULATION_V1},
    )


def _since_latest(root: dict[str, Any]) -> dict[str, Any]:
    return step(
        "filter",
        root,
        predicates=[
            {"kind": "ordered_threshold", "column": "time_period", "op": "gte", "value": _LATEST}
        ],
    )


JOINED = step(
    "join",
    _since_latest(dataset(AID, AID_V1)),
    _since_latest(dataset(POPULATION, POPULATION_V1)),
    on={"destination": "destination"},
)


def rolling_frame(stores: Stores, roots: FakeRootSource) -> FrameRef:
    """The joined rolling filters computed and stored, each filter over the pairing of both
    sides by recipient."""
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": JOINED, "rolling": "tree"}),
        source=roots,
        stores=stores.analysis(),
    )
    assert [period["period"] for period in result.resolved_periods] == ["2022"]
    ref = result.evaluation.ref
    return ref


def pair_of(frame: FrameRef) -> dict[str, str]:
    return {"spec_id": frame.spec_id, "content_version": frame.content_version}


SELECTION = {"financingRecipient": [KENYA]}


def narrowed_request(frame: FrameRef, **fields: Any) -> dict[str, Any]:
    return {
        "tree": pair_of(frame),
        "latest": False,
        "rolling": "tree",
        "selection": SELECTION,
        "include": [],
        **fields,
    }


def replay_twice_at_once(stores: Stores, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two instances, each with its own `RunningAnalyses`, compute one narrowed replay at once
    over `stores`, both reaching the frame's store together. The pair is minted from the run's
    inputs, so both publish and answer the same frame and one recipe row, and neither reads the
    other's publish as a divergence."""
    roots = rolling_roots(stores)
    frame = rolling_frame(stores, roots)
    request = AnalysisRequest.model_validate(narrowed_request(frame))
    prepared = [prepare_analysis(request, source=roots) for _ in range(2)]
    assert prepared[0].key == prepared[1].key
    store = analysis._store
    both_computed = threading.Barrier(2, timeout=5)

    def stored_together(*args: Any, **kwargs: Any) -> Any:
        both_computed.wait()
        return store(*args, **kwargs)

    monkeypatch.setattr(analysis, "_store", stored_together)
    answers: list[Any] = []
    failures: list[BaseException] = []

    def replay(one: Any) -> None:
        try:
            answers.append(run_prepared(one, source=roots, stores=stores.analysis()).body())
        except BaseException as raised:
            failures.append(raised)

    threads = [threading.Thread(target=replay, args=(one,)) for one in prepared]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert failures == []
    first, second = answers
    assert first["ref"] == second["ref"]
    member = first["ref"]["members"][0]
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id FROM datasets.frame_recipe WHERE subject_id = %s",
            (member["spec"]["spec_id"],),
        )
    assert len(rows) == 1
    assert [period["period"] for period in first["resolved_periods"]] == ["2023"]
