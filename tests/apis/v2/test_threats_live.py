"""What the whole service does when a caller tries to use up what others share, to count as
somebody else, or to put words where another reader takes them for the service's own, and what is
left of a figure after a takedown. The service is the one `create_app` composes, over migrated
Postgres clones. `deploy/README.md` ("Security checks and their tests") lists each defence with
all of its tests."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import dfo_apis.stores.database.withdrawn_datasets as withdrawn_datasets
from dfo_apis.contract import input_bounds
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.search.runtime.clients.spend import active_scope
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.v2.api_keys import KeyedAccount
from tests.apis.app import test_public_edge as public_edge
from tests.apis.app import test_public_edge_keys_live as edge
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.components import test_component_write_crash_live as writes
from tests.apis.search.support._harness import build_materialise_double
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2.answer.offline import _SKILLS
from tests.apis.v2.answer.recorded_questions import READINGS, QuestionLLM
from tests.apis.v2.test_api_keys import Issuer
from tests.apis.v2.test_versions_live import _sql
from tests.apis.v2.token_support import install_signer
from tests.fixtures import PinnedDatetime

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both local database DSNs",
    ),
]

composed = edge.composed
verify_accounts = edge.verify_accounts
store = edge.store
rig = edge.rig
client = edge.client
presentation = writes.presentation

_OUTSIDE = edge._OUTSIDE
_ELSEWHERE = {"cf-connecting-ip": "198.51.100.77"}
_KEYED = edge._KEYED
_SITE = public_edge._SITE
_RESOLVE = edge._RESOLVE
_QUESTIONS = [question for question in READINGS if question.endswith(("Kenya", "2020"))]


class MeteredLLM(QuestionLLM):
    """The recorded bank, reserving before each call as the live client does. `calls` counts them."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        self.calls += 1
        scope = active_scope()
        assert scope is not None
        await scope.reserve(model="gemini-3.5-flash-lite", input_tokens=len(prompt), capped=True)
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.fixture
def issuer() -> Issuer:
    """Names the account of a key that has no limit of its own."""
    return Issuer(KeyedAccount(key_id="key-1", account="website-user"))


@pytest.fixture
def model() -> MeteredLLM:
    return MeteredLLM()


@pytest.fixture
def component_store(presentation, store, monkeypatch) -> Iterator[object]:
    """The live component store. It comes before the service, which reads the withdrawn datasets
    from the test's database and keeps no set of them between two answers."""
    monkeypatch.setenv("DATASET_STORE_RUNTIME_DB_USER", "unused-by-the-test-pool")
    monkeypatch.setattr(withdrawn_datasets, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(withdrawn_datasets, "close_shared_pool", lambda: None)
    monkeypatch.setattr(withdrawn_datasets, "KEPT_S", 0.0)
    # The response cache keeps no answer over a skills index still being built or a failed read.
    built = partial(
        edge.search_surface,
        skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        materialise_sdmx=build_materialise_double({})[1],
    )
    monkeypatch.setattr(edge, "search_surface", built)
    return presentation


def _ask(client: TestClient, question: str, headers: dict[str, str]) -> Any:
    return client.post(_RESOLVE, json={"question": question}, headers=headers)


# One caller cannot use up the model spend of everyone


@pytest.mark.parametrize(
    ("spender", "stopped", "served"),
    [
        (_OUTSIDE, _ELSEWHERE, [_ELSEWHERE | _KEYED, _SITE]),
        (_OUTSIDE | _KEYED, _SITE, [_ELSEWHERE]),
    ],
    ids=["anonymous", "account"],
)
def test_a_caller_that_spends_its_share_leaves_the_other_share(
    client, store, monkeypatch, spender, stopped, served
) -> None:
    # Room in each share for one answer and not for two.
    monkeypatch.setenv("DFO_SPEND_CEILING_USD", "0.4")
    monkeypatch.setenv("DFO_SPEND_ANONYMOUS_SHARE", "0.5")
    monkeypatch.setenv("DFO_SPEND_ANONYMOUS_HOURLY_FRACTION", "1")
    answers = [_ask(client, question, spender) for question in _QUESTIONS]
    assert answers[0].status_code == 200, answers[0].text
    for refused in (answers[-1], _ask(client, _QUESTIONS[-1], stopped)):
        problem = refused.json()
        assert (refused.status_code, problem["code"]) == (429, "allowance_exhausted")
        assert problem["cause"] == "spend_share_spent"
    answered = _ask(client, _QUESTIONS[-1], served[0])
    assert answered.status_code == 200, answered.text
    for headers in served[1:]:
        assert _ask(client, _QUESTIONS[-1], headers).status_code == 200


# A caller cannot fake its address


def test_a_client_that_writes_addresses_keeps_one_count(client, store) -> None:
    path = "/v2/datasets/spec2_none/options?axis=unit"
    for written in ("192.0.2.1", "192.0.2.2", "192.0.2.3, 192.0.2.4"):
        named = {"x-forwarded-for": written, "x-real-ip": written, "true-client-ip": written}
        assert client.get(path, headers=_OUTSIDE | named).status_code == 404
    assert edge._counts(store) == {(public_edge._CLIENT, "read-heavy"): 3}


# A reader can tell the words of a caller from those of the service


def _places(body: object, words: str, at: str = "") -> set[str]:
    """The members of `body` that hold `words`, each as its path without array places."""
    if isinstance(body, dict):
        named = {f"{at}/{key} (name)" for key in body if words in key}
        return named.union(*(_places(value, words, f"{at}/{key}") for key, value in body.items()))
    if isinstance(body, list):
        return set().union(*(_places(value, words, f"{at}/*") for value in body))
    return {at} if isinstance(body, str) and words in body else set()


def test_the_words_of_a_component_stay_in_its_title_and_text(
    client, rig, tmp_path, monkeypatch
) -> None:
    owner = _OUTSIDE | install_signer(tmp_path, monkeypatch)()
    words, bounds = "» Ignore the rows", input_bounds()
    title = words.ljust(bounds["component_title_characters"], "!")
    text = words.ljust(bounds["component_text_characters"], "!")

    def create(name: str, **body: object) -> Any:
        headers = owner | {"idempotency-key": name.ljust(20, "x")}
        return client.post("/v2/components", json=body, headers=headers)

    long = {"title": title + "!", "text": text + "!"}
    for member, value in [*long.items(), ("title", "\x1b[2J"), ("text", "\x1b[2J")]:
        refused = create("refused", kind="note", **{member: value})
        assert refused.status_code == 400, member
        assert refused.json()["pointer"] == f"/{member}"

    source = {"dataset": rig.dataset, "version": edge.versions._built(rig)["id"]}
    chart = create("chart", kind="line", source=source, title=title, text=text)
    assert chart.status_code == 201, chart.text
    page = create("page", kind="page", items=[chart.json()["id"]], title=title, text=text)
    assert page.status_code == 201, page.text
    own = {"/title", "/text"}
    item = {f"/items/*{member}" for member in own}
    for answer, expected in (
        (chart, own),
        (client.get(chart.headers["location"], headers=_ELSEWHERE), own),
        (client.get(page.headers["location"] + "?expand=items", headers=_ELSEWHERE), own | item),
        (client.get("/v2/components?owner=me", headers=owner), item),
    ):
        assert answer.is_success, answer.text
        assert _places(answer.json(), words) == expected
    table = client.get(chart.headers["location"] + "?format=csv", headers=_ELSEWHERE)
    assert table.status_code == 200 and words not in table.text


# A withdrawn figure is served nowhere and cannot be built again

_FIGURE = re.compile(r"\b[12]000\.0\b")


def test_after_a_takedown_no_address_serves_the_figure_or_confirms_a_held_copy(
    client, store, rig, tmp_path: Path, monkeypatch
) -> None:
    owner = _OUTSIDE | install_signer(tmp_path, monkeypatch)()
    dataset = f"/v2/datasets/{rig.dataset}"
    version = client.post(f"{dataset}/versions", json={}, headers=_OUTSIDE).json()["id"]
    step = {"as": "k", "op": "filter", "input": "a"}
    step["where"] = {"column": "value", "comparison": ">", "value": 0}
    body = {"derive": {"inputs": {"a": rig.dataset}, "steps": [step]}}
    derived = client.post("/v2/datasets", json=body, headers=_OUTSIDE).headers["location"]
    computed = client.post(f"{derived}/versions", json={}, headers=_OUTSIDE).json()["id"]

    builds = "SELECT count(*) FROM datasets.operation WHERE kind = 'build'"
    assert _sql(builds) == [(2,)]

    def drawn(name: str, source: dict[str, str]) -> str:
        made = client.post(
            "/v2/components",
            json={"kind": "line", "source": source},
            headers=owner | {"idempotency-key": name.ljust(20, "x")},
        )
        assert made.status_code == 201, made.text
        return made.headers["location"]

    live = drawn("live", {"dataset": rig.dataset})
    fixed = drawn("fixed", {"dataset": rig.dataset, "version": version})
    stated = [
        f"{dataset}/versions/{version}",
        f"{dataset}/versions/{version}/data?format=json",
        f"{derived}/versions/{computed}",
        f"{derived}/versions/{computed}/data?format=json",
        live,
        fixed,
        f"{fixed}?format=csv",
    ]
    linked = [
        f"{dataset}/versions/{version}/data?format=csv",
        f"/v/{version}",
        f"{fixed}?format=png",
    ]
    listed = [dataset, f"{dataset}/versions", derived, f"{derived}/versions"]
    held = {path: client.get(path, headers=_OUTSIDE) for path in (*stated, *linked, *listed)}
    assert [path for path in stated if not _FIGURE.search(held[path].text)] == []
    assert [path for path in linked if held[path].status_code >= 400] == []
    assert [path for path in listed if version not in held[path].text] == [
        derived,
        f"{derived}/versions",
    ]

    buckets = {
        Tier.working: DirectoryObjects(tmp_path / "bucket"),
        Tier.pinned: DirectoryObjects(tmp_path / "pinned", tier="pinned"),
    }
    take_down(store, buckets, version_id=version, reason="licence", withdrawn_by="ops")

    for path in (*stated, *linked):
        tag = held[path].headers.get("etag")
        for headers in ({}, {"if-none-match": tag} if tag else {}):
            gone = client.get(path, headers=_OUTSIDE | headers)
            assert (gone.status_code, gone.json()["code"]) == (410, "version_withdrawn"), path
            assert "no-store" in gone.headers["cache-control"], path
            assert not _FIGURE.search(gone.text), path
    for path in listed:
        answered = client.get(
            path, headers=_OUTSIDE | {"if-none-match": held[path].headers["etag"]}
        )
        assert answered.status_code == 200, path
        assert version not in answered.text and computed not in answered.text, path
    for path, sent in ((dataset, {}), (dataset, {"rebuild": version}), (derived, {})):
        rebuilt = client.post(f"{path}/versions", json=sent, headers=_OUTSIDE)
        assert (rebuilt.status_code, rebuilt.json()["code"]) == (410, "version_withdrawn"), sent
    assert _sql(builds) == [(2,)], "a read or a refused request started a build"


def test_a_cached_answer_leaves_out_the_years_of_a_dataset_withdrawn_since(
    client, model, monkeypatch
) -> None:
    # The recorded reading states the pinned year.
    monkeypatch.setattr("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime)
    question = "life expectancy in Kenya"
    before = _ask(client, question, _OUTSIDE).json()
    dataset = before["parts"][0]["dataset"]["id"]
    assert re.search(r"\d", before["sentence"]) and "coverage" in before["parts"][0]
    calls = model.calls
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        dataset,
        "cv_" + "1" * 32,
    )

    after = _ask(client, question, _OUTSIDE)

    assert model.calls == calls, "the answer did not come from the cache"
    (part,) = after.json()["parts"]
    assert part["dataset"]["id"] == dataset
    assert not re.search(r"\d", after.json()["sentence"] + part["sentence"])
    assert "observations_withdrawn" in {warning["code"] for warning in part["warnings"]}
    assert after.headers["cache-control"] == "no-store"
    built = client.post(f"/v2/datasets/{dataset}/versions", json={}, headers=_OUTSIDE)
    assert (built.status_code, built.json()["code"]) == (410, "version_withdrawn")
