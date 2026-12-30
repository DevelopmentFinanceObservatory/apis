"""Each recorded engine answer projects to the `/v2` answer committed for it.

`tests/fixtures/recorded_answers/v2` holds one answer for each recorded engine answer, named
for its recording and exchange. Every answer is projected under one fixed context: the
committed origin catalogue build, the committed coverage (`projection_coverage`), the session's
graph release, and edits as the projection builds them. After a deliberate change to an answer,
run this file with `RECORD_V2_ANSWERS=1` and read the diff. It writes the copy that the client
contract ships too (`contract/client/scenarios-v2`), and
`python contract/tools/check_package_data.py --write` the one of the package.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
from collections.abc import Iterator
from datetime import date
from time import monotonic
from typing import Any

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.request import ParsedInput
from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER, ResolveResponse
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.expand import expand_candidates
from dfo_apis.v2.answer.projection import ProjectionContext, project
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.series_coverage.shared import bound_coverage
from scripts.stage_origin_catalogue_fixture import stage_fixture
from tests.apis.v2.answer.conftest import schema_errors
from tests.apis.v2.answer.recorded import (
    FIXTURES,
    RECORDED_DIR,
    exchange_answers,
    projection_coverage,
    restore_base_years,
    restore_source_identities,
)

CONTEXT = ProjectionContext(
    release="5d3c1f0e9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d",
    as_of=date(2026, 12, 14),
)
V2_DIR = RECORDED_DIR / "v2"
SHIPPED_DIR = pathlib.Path(__file__).parents[4] / "contract/client/scenarios-v2"
RECORDING = bool(os.environ.get("RECORD_V2_ANSWERS"))


def _load(body: Any) -> ResolveResponse:
    response = RESOLVE_RESPONSE_ADAPTER.validate_python(body)
    restore_source_identities(response)
    restore_base_years(response)
    return response


def _answers() -> dict[str, tuple[Any, list[Any] | None]]:
    """Each recorded answer the engine's models read, by name, with its recorded re-asks and
    their replies where the recording holds them."""
    found: dict[str, tuple[Any, list[Any] | None]] = {}
    for path in sorted(RECORDED_DIR.glob("*.json")):
        for number, body in exchange_answers(path):
            try:
                RESOLVE_RESPONSE_ADAPTER.validate_python(body)
            except ValidationError:
                continue
            found[f"{path.stem}.{number}"] = (body, None)
    for path in sorted((FIXTURES / "consumer_surface_recordings").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        found[path.stem] = (document["v1"], document["reasks"])
    return found


ANSWERS = _answers()


@pytest.fixture(scope="module")
def _tables(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    build = stage_fixture(FIXTURES / "origin_catalogue_eval", tmp_path_factory.mktemp("eval"))
    return load_catalogue(build), projection_coverage()


@pytest.fixture(autouse=True)
def _fixed_context(_tables: tuple[Any, Any]) -> Iterator[None]:
    catalogue, coverage = _tables
    with (
        bound_catalogue(catalogue),
        bound_coverage(coverage),
        admitting(2),
        edit_checks.unchecked(),
    ):
        yield


def _key(query: ParsedInput) -> str:
    return json.dumps(query.model_dump(mode="json", exclude_none=True), sort_keys=True)


def _expanded(response: ResolveResponse, reasks: list[Any]) -> Any:
    """`response` with its candidates expanded over the recorded replies, each read."""
    replies = {_key(ParsedInput.model_validate(r["input"])): _load(r["v1"]) for r in reasks}
    asked: set[str] = set()

    async def recorded(request: ParsedInput) -> ResolveResponse:
        asked.add(_key(request))
        return replies[_key(request)]

    expanded = asyncio.run(expand_candidates(response, run=recorded, deadline=monotonic() + 10))
    assert asked == replies.keys()
    return expanded


def _shipped(name: str) -> pathlib.Path:
    """The file of the answer `name` in the client contract."""
    recording, _, exchange = name.partition(".")
    at = f"exchanges_{exchange}_response_json" if exchange else "v1"
    return SHIPPED_DIR / f"{recording}.{at}.json"


def test_every_recorded_answer_has_a_committed_answer() -> None:
    assert len(ANSWERS) == 89
    assert {path.stem for path in V2_DIR.glob("*.json")} == ANSWERS.keys()
    shipped = {path.name for path in SHIPPED_DIR.glob("*.json")}
    assert shipped - {"manifest.json", "equality.json"} == {_shipped(name).name for name in ANSWERS}


@pytest.mark.parametrize("name", ANSWERS)
def test_a_recorded_answer_projects_to_its_committed_answer(name: str) -> None:
    body, reasks = ANSWERS[name]
    response = _load(body)
    answer = project(response if reasks is None else _expanded(response, reasks), context=CONTEXT)
    assert schema_errors(answer) == []
    path = V2_DIR / f"{name}.json"
    if RECORDING:
        text = json.dumps(answer, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")
        shipped = json.dumps(answer, sort_keys=True, indent=1, ensure_ascii=False)
        _shipped(name).write_text(shipped + "\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(answer))
    assert json.loads(_shipped(name).read_text(encoding="utf-8")) == json.loads(
        path.read_text("utf-8")
    )
