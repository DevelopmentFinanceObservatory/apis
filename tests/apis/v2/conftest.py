"""The `/v2` tests run at identity version 2: the search group mounts at no other."""

from __future__ import annotations

from collections.abc import Generator

import pytest

from tests.version_2 import version_2


@pytest.fixture(scope="package", autouse=True)
def _version_2() -> Generator[None]:
    with version_2():
        yield
