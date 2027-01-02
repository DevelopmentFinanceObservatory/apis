from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from contextlib import aclosing
from typing import Any

import pytest

from dfo_apis.search.runtime import answer_profile
from search.engine import core
from tests.version_2 import no_admission_policy


@pytest.fixture(scope="package", autouse=True)
def _no_admission_policy() -> Generator[None]:
    with no_admission_policy():
        yield


@pytest.fixture(scope="package", autouse=True)
def _engine_states_its_profile() -> Generator[None]:
    run = core.resolve_events

    async def stated(*args: Any, **options: Any) -> AsyncIterator[Any]:
        if options["identity_version"] == 2:
            assert answer_profile.current() != answer_profile.API, "a v2 run with no v2 profile"
        async with aclosing(run(*args, **options)) as events:
            async for event in events:
                yield event

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(core, "resolve_events", stated)
        yield
