"""The XDR resubmission returns a scored refusal, even though its status is 501."""

import asyncio

import httpx
import pytest

from search.eval.bank import Bank, BankError
from search.eval.bank_cli import post_cases

_QUESTION = {"input": {"kind": "raw_text", "query": "debt in SDR"}}


def test_capability_refusal_is_an_answer_but_service_outage_is_not(tmp_path):
    async def run():
        bank = Bank(tmp_path / "reads", recording=True)
        problem = {"code": "facet_binding_unsupported", "trace_id": "per-request"}
        responses = iter([httpx.Response(501, json=problem), httpx.Response(503, json={})])
        async with httpx.AsyncClient(
            base_url="http://eval", transport=httpx.MockTransport(lambda _: next(responses))
        ) as client:
            answers = await post_cases(bank, client, {"refusal": _QUESTION}, concurrency=1)
            assert answers["refusal"] == {
                "status": 501,
                "degraded": False,
                "answer": {"code": "facet_binding_unsupported"},
            }
            with pytest.raises(ExceptionGroup) as exc:
                await post_cases(bank, client, {"outage": _QUESTION}, concurrency=1)
            assert isinstance(exc.value.exceptions[0], BankError)

    asyncio.run(run())
