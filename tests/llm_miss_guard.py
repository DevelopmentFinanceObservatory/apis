"""Fails a passing test whose run missed a recorded FakeLLM fixture, since the engine degrades such
failures and a stale bank can leave a test green.

The report hook runs inside every other report wrapper, so the harvest plugin records the converted
failure. Imports only pytest, so it loads without engine extras or settings.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

HARVEST_MISS_PATH_ENV = "SEARCH_LLM_HARVEST_PATH"
_MISSED_KEYS: list[str] = []


def note_miss(key: str) -> None:
    _MISSED_KEYS.append(key)


def take_missed_keys() -> list[str]:
    missed = list(_MISSED_KEYS)
    _MISSED_KEYS.clear()
    return missed


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    take_missed_keys()


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    report = yield
    if call.when != "call":
        return report
    missed = take_missed_keys()
    if missed and report.passed and item.get_closest_marker("llm_misses_expected") is None:
        report.outcome = "failed"
        report.longrepr = (
            "FakeLLM missed recorded fixtures and the engine degraded instead of raising; "
            "record these keys in tests/fixtures/llm_responses.json:\n  "
            + "\n  ".join(dict.fromkeys(missed))
        )
    return report
