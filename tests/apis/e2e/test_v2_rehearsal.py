"""Rehearse a question, one version and its line chart on isolated v1 fixtures.

The reported times cover in-process HTTP requests through the chart payload.
The values are synthetic. No external graph, model, database or bucket is used.
"""

import hashlib
import io
import json
from contextlib import closing
from time import perf_counter

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.live_refresh import composed_app as storage
from tests.apis.search.conftest import _pin_extract_date as _pin_extract_date
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs, with_member_arcs
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

_QUESTION = "population of Kenya"
# Match the recorded Search fixture's source, coverage and granularity.
_YEARS = [str(year) for year in range(1960, 2025)]
_VALUES = list(range(1, len(_YEARS) + 1))
_OBSERVATIONS = {
    "Count_Person|country/KEN": [
        {
            "provenanceId": "dc/base/WorldDevelopmentIndicators",
            "earliestDate": _YEARS[0],
            "latestDate": _YEARS[-1],
            "obsCount": len(_YEARS),
            "dates": _YEARS,
            "values": _VALUES,
        }
    ]
}


@pytest.mark.usefixtures("_pin_extract_date")
def test_v2_rehearsal(monkeypatch: pytest.MonkeyPatch):
    for name, value in storage.STARTUP_ENV.items():
        monkeypatch.setenv(name, value)

    graph = FakeGraph()
    facets, sdmx = materialise_double_from_obs(_OBSERVATIONS)
    reader = with_member_arcs(facets, graph)
    search = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=reader,
        materialise_sdmx=sdmx,
    )
    # Give the composed stores the same sources as Search in place of
    # their usual two aid datasets. Each run gets a fresh in-memory store.
    monkeypatch.setattr(storage, "_graph", lambda _: reader)
    monkeypatch.setattr(storage, "_sdmx_client", lambda _: sdmx)
    monkeypatch.setattr(storage, "_code_index", get_index)
    composed = storage.compose()

    with sdmx, closing(TestClient(search)) as questions, TestClient(composed.app) as client:
        start = perf_counter()
        response = questions.post(
            "/api/search/resolve", json={"input": {"kind": "raw_text", "query": _QUESTION}}
        )
        answered = perf_counter()
        assert response.status_code == 200, response.text
        (part,) = response.json()["parts"]
        assert part["status"] == "definite"
        spec = part["spec"]
        assert spec["spec_id"] == "spec_567bf6828e3cc23c7d70e121cc36f2f9"
        assert spec["resolved"]["download"]["rows"] == len(_YEARS)

        mint = client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {
                    "kind": "spec_id",
                    "spec_id": spec["spec_id"],
                    "definition": spec["definition"],
                },
                "options": storage.FRAME_OPTIONS,
            },
        )
        minted = perf_counter()
        assert mint.status_code == 200, mint.text
        manifest = mint.json()
        assert manifest["definition"] == spec["definition"]
        frame = {"spec_id": spec["spec_id"], "content_version": manifest["content_version"]}
        assert frame["content_version"].startswith("cv_")
        (artifact,) = [a for a in manifest["artifacts"] if a["rendering"] == storage.FRAME_OPTIONS]
        download = client.get(artifact["url"], follow_redirects=True)
        assert download.status_code == 200
        assert (
            artifact["artifact_digest"] == "sha256:" + hashlib.sha256(download.content).hexdigest()
        )
        rows = pq.read_table(io.BytesIO(download.content)).to_pylist()
        assert len(rows) == manifest["coverage"]["rows"] == len(_YEARS)
        assert {row["time_period"]: row["value"] for row in rows} == dict(
            zip(_YEARS, _VALUES, strict=True)
        )
        ((stat_var, place),) = {(row["stat_var"], row["observationAbout"]) for row in rows}
        assert (stat_var, place) == ("dcid:Count_Person", "country/KEN")
        fetched = perf_counter()

        intent = {
            "type": "line_chart",
            "frame_ref": frame,
            "select": {"stat_var": stat_var, "observationAbout": place},
        }
        created = client.post(
            "/api/presentation/components", json={"intent": intent}, headers=storage.PUBLISH
        )
        assert created.status_code == 201, created.text
        card = client.get(f"/api/presentation/components/{created.json()['component_id']}")
        ready = perf_counter()
        assert card.status_code == 200, card.text
        payload = card.json()["resolved_payload"]
        assert payload["provenance"]["inputs"] == [frame]
        assert payload["component"]["type"] == "line_chart"
        (series,) = payload["component"]["series"]
        assert series["points"] == [
            {"period": year, "value": value} for year, value in zip(_YEARS, _VALUES, strict=True)
        ]

    print(
        json.dumps(
            {
                "question": _QUESTION,
                "points": len(series["points"]),
                "search_ms": round((answered - start) * 1000, 1),
                "version_ms": round((minted - answered) * 1000, 1),
                "frame_ms": round((fetched - minted) * 1000, 1),
                "chart_ms": round((ready - fetched) * 1000, 1),
                "journey_ms": round((ready - start) * 1000, 1),
            }
        )
    )
