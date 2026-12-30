"""An answer bank names one API and compares the complete cold and warm responses."""

import asyncio
from collections.abc import Iterator
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from search.eval import bank_cli
from search.eval.bank import Bank, BankError
from search.eval.bank_memo import ReplayStore
from search.eval.native_replay import _CaseStore


def test_a_native_bank_refuses_an_unversioned_recording_before_any_reads():
    with pytest.raises(BankError, match="API version"):
        bank_cli.check_version({"scope": "full"}, 2)


@pytest.mark.parametrize("recorded", [1, True, "2", 3, 2.0])
def test_a_native_bank_requires_the_exact_version(recorded):
    with pytest.raises(BankError, match="API version"):
        bank_cli.check_version({"api_version": recorded}, 2)


def test_native_bank_keeps_a_separate_baseline_and_the_original_bank_still_opens():
    bank_cli.check_version({}, 1)
    bank_cli.check_version({"api_version": 2}, 2)
    with pytest.raises(BankError, match="API version"):
        bank_cli.check_version({"api_version": 2}, 1)


def test_an_unmapped_dataset_edit_cannot_disappear_from_a_native_bank(monkeypatch):
    monkeypatch.setattr("search.eval.v2_requests.route_4_body", lambda _: None)
    with pytest.raises(BankError, match="edited-case"):
        bank_cli.native_requests({"edited-case": {}})


def test_a_native_hit_requires_the_whole_answer_and_a_read_from_the_stored_key():
    memo = ReplayStore()
    memo.begin()
    answer: dict = {"status": 200, "answer": {"parts": [{"status": "definite"}]}}
    with pytest.raises(BankError, match="memo"):
        memo.verify("case", answer, answer, api_version=2)
    asyncio.run(memo.put("stored", b"entry"))
    asyncio.run(memo.candidates(("stored",)))
    changed = deepcopy(answer)
    changed["answer"]["parts"][0]["status"] = "no_data"
    with pytest.raises(BankError, match="memo"):
        memo.verify("case", answer, changed, api_version=2)
    memo.verify("case", answer, answer, api_version=2)
    assert memo.hits == 1


@pytest.fixture
def identity_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`DFO_V2_IDENTITY` on. The process reads it once, so the value an earlier test left is
    dropped before the test and this one's after it."""
    from dfo_apis.stores.specs.runtime import opens_new_definitions

    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    opens_new_definitions.cache_clear()
    yield
    opens_new_definitions.cache_clear()


@pytest.mark.usefixtures("identity_on")
def test_the_native_bank_replays_a_real_answer_from_the_durable_memo(tmp_path):
    from search.eval.native_replay import native_app
    from tests.apis.v2.answer.test_route import (
        QUERY_A,
        PinnedReader,
        Rows,
        SpendingLLM,
        _cell,
        _pinned_date,
    )

    async def exercise():
        memo = ReplayStore()
        cell = _cell(llm=SpendingLLM(PinnedReader()), durable=Rows())
        cache = cell.get().response_cache
        assert cache is not None and cache.durable is not None
        cache.durable.store = memo
        app = native_app(cell)

        async def check_response(response):
            assert response.status_code == 200, await response.aread()

        bank = Bank(tmp_path / "events.gz", recording=True)
        request = {"input": {"kind": "raw_text", "query": QUERY_A}}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            event_hooks={"response": [check_response]},
            base_url="http://eval",
        ) as client:
            response = await bank_cli.post_cases(
                bank, client, {"one": request}, concurrency=1, memo=memo, api_version=2
            )
        assert response["one"]["status"] == 200
        assert response["one"]["answer"]["parts"]
        assert memo.hits == 1

    with _pinned_date():
        asyncio.run(exercise())


def test_a_posted_base_reads_the_stored_dataset_of_its_case() -> None:
    """Route 4 opens the store with the request's deadline to describe a posted `base`."""
    from dfo_apis.stores.specs.reader import StoredDefinition
    from dfo_apis.v2.builds import stored_dataset
    from tests.apis.v2.options_support import StoredDatasets

    held = StoredDefinition(
        spec_id="spec_x",
        schema_version=1,
        identity={},
        identity_bytes=b"{}",
        identity_digest="sha256:replay",
        identity_version="2",
    )
    case = SimpleNamespace(stored=StoredDatasets({"spec_x": held}))

    assert stored_dataset(_CaseStore(lambda: case), "spec_x").id == "spec_x"
