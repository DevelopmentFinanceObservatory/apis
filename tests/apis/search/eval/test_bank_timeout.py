"""A judged second sample belongs to the recording even when its deadline expires."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dfo_apis.search.eval.run.bank import Bank, BankError
from dfo_apis.search.eval.run.bank_model import finish_samples
from dfo_apis.search.runtime.clients.llm import Sampled, SecondSamples


def test_timed_out_second_sample_blocks_publication(tmp_path):
    bank = Bank(tmp_path / "reads.gz", recording=True)

    async def run():
        holder = SecondSamples()

        async def stalled():
            await asyncio.Event().wait()

        async def sample():
            return Sampled(await bank.sample("second", stalled), None, None)

        pair = holder.start(sample, stage="extraction")
        holder.count(pair)
        pair.read_first(lambda _: True, delay_s=30)
        with pytest.raises(BankError, match="incomplete second sample"):
            await asyncio.wait_for(holder.aclose(), 2)
        assert pair.ending().outcome == "cut"

    with (
        finish_samples(bank),
        patch(
            "dfo_apis.search.runtime.clients.llm.config.settings",
            return_value=SimpleNamespace(llm_timeout_s=0.02),
        ),
    ):
        asyncio.run(run())
    with pytest.raises(BankError, match="incomplete second sample"):
        bank.save()
    assert not bank.path.exists()
