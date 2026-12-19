"""An answer no dataset family holds (`FamilyUnplaced`) is the registry's `facet_not_available`
on every input: a question's part answers no_data, a merge of two parts leaves them apart, and
a resubmit refuses with a 422."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from dfo_apis.stores.specs.v2 import FamilyUnplaced
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeLLM, PinnedDatetime, make_resolver

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _unplaced(*_args: object, **_kwargs: object) -> None:
    raise FamilyUnplaced("No family serves every source of the read")


def _post(seam: str, body: dict) -> tuple[int, dict]:
    graph = resubmit.gender_fold_graph()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=member_walk_reader(graph),
    )
    with (
        patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime),
        patch(f"{seam}.answer_identity", _unplaced),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        reply = client.post("/api/search/resolve", json={"input": body})
    return reply.status_code, reply.json()


def _entries(*genders: tuple[str, str]) -> dict:
    return {
        "kind": "dataset_resubmit",
        "entries": [
            resubmit.gender_entry(gender, sv, window=None).model_dump(
                mode="json", exclude_none=True
            )
            for gender, sv in genders
        ],
    }


def test_a_question_answers_no_data():
    question = {"kind": "raw_text", "query": "total population India"}
    status, body = _post("search.engine.region.phase_answer", question)
    assert status == 200
    (part,) = body["parts"]
    assert (part["status"], part["no_data"]["reason"]) == ("no_data", "facet_not_available")


def test_a_resubmit_refuses():
    entries = _entries(("Female", resubmit.FEMALE_SV))
    status, body = _post("search.engine.spec_build", entries)
    assert (status, body["code"]) == (422, "facet_not_available")
    assert body["detail"] == FamilyUnplaced.detail


def test_a_merge_leaves_its_parts_apart():
    entries = _entries(("Female", resubmit.FEMALE_SV), ("Male", resubmit.MALE_SV))
    status, body = _post("search.engine.same_shape", entries)
    assert status == 200
    assert [part["status"] for part in body["parts"]] == ["definite", "definite"]
    assert len({part["spec"]["spec_id"] for part in body["parts"]}) == 2
