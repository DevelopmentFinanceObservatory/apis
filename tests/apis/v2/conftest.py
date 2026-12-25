"""The `/v2` tests run with identity version 2 on and no version to issue stated, as a `/v2`
process runs. A request states its own (`issued.Issuing`), and a worker's delivery states none.
A test that issues an identity outside a request states the version with `issuing`."""

from __future__ import annotations

from collections.abc import Generator

import pytest

from tests.version_2 import no_version_stated, version_2_on


@pytest.fixture(scope="package", autouse=True)
def _version_2_on() -> Generator[None]:
    with version_2_on(), no_version_stated():
        yield
