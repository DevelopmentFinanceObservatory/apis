"""Run `/v2` tests with version 2 enabled and no wire admission policy set.

A request sets its own policy (`issued.IdentityAdmission`). A test validating a wire
identity outside a request can set the policy with `admitting`.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from tests.version_2 import no_admission_policy, version_2_on


@pytest.fixture(scope="package", autouse=True)
def _version_2_on() -> Generator[None]:
    with version_2_on(), no_admission_policy():
        yield
