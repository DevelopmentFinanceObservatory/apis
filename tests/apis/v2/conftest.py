"""Run `/v2` tests with version 2 enabled and no wire admission policy set.

A request sets its own policy (`issued.IdentityAdmission`). A test validating a wire
identity outside a request can set the policy with `admitting`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from contextlib import aclosing
from typing import Any

import pytest

from dfo_apis.search.runtime import answer_profile
from search.engine import core
from tests.version_2 import no_admission_policy, version_2_on


@pytest.fixture(scope="package", autouse=True)
def _version_2_on() -> Generator[None]:
    with version_2_on(), no_admission_policy():
        yield


@pytest.fixture(scope="package", autouse=True)
def _engine_states_its_profile() -> Generator[None]:
    """Fail a `/v2` test that runs the engine at identity version 2 with version 1's profile, whose names and
    limits would reach a `/v2` answer."""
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
