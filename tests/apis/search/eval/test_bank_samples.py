"""Bank cleanup must preserve late samples without changing normal request cleanup."""

import asyncio
from pathlib import Path

from dfo_apis.search.eval.run.bank import Bank
from dfo_apis.search.eval.run.bank_model import finish_samples
from dfo_apis.search.runtime.clients.llm import Sampled, SecondSamples
from dfo_apis.search.service.entry import raw_text


def test_recording_joins_a_late_second_and_replays_its_key(tmp_path: Path) -> None:
    path = tmp_path / "reads.gz"
    bank = Bank(path, recording=True)

    async def run() -> None:
        holder = SecondSamples()

        async def late():
            await asyncio.sleep(0)
            return "second"

        async def sample():
            return Sampled(await bank.sample("second-seed", late), {"input_tokens": 3}, None)

        pair = holder.start(sample, stage="extraction")
        holder.count(pair)
        pair.read_first(lambda answer: answer == "second", delay_s=30)
        await holder.aclose()
        assert pair.ending().outcome == "agreed"

    original = SecondSamples.aclose
    with finish_samples():
        asyncio.run(run())
    assert SecondSamples.aclose is original
    bank.save()
    assert Bank(path, recording=False).lookup("second-seed") == "second"


def test_abandoned_pair_never_waits_for_a_missing_judge() -> None:
    async def run():
        holder = SecondSamples()

        async def sample():
            return Sampled("answer", None, None)

        pair = holder.start(sample, stage="extraction")
        await asyncio.sleep(0)
        await asyncio.wait_for(holder.aclose(), 2)
        assert pair.task.cancelled()

    with finish_samples():
        asyncio.run(run())


def test_discarded_speculative_parse_finishes_before_usage_is_counted() -> None:
    async def run():
        async def parse():
            await asyncio.sleep(0)
            return None, {"input_tokens": 7}, 0

        task = asyncio.create_task(parse())
        usage = await raw_text._discarded_usage(task, SecondSamples())
        assert usage is not None and usage["input_tokens"] == 7
        assert not task.cancelled()

    with finish_samples():
        asyncio.run(run())
