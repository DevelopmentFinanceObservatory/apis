"""The shard hook in conftest.py: the N shards of a collected list keep every
test exactly once, and a malformed `TOOLS_TESTS_SHARD` stops the run."""

from typing import Any

import conftest
import pytest


class _Hooks:
    def __init__(self) -> None:
        self.deselected: list[Any] = []

    def pytest_deselected(self, items: list[Any]) -> None:
        self.deselected.extend(items)


class _Config:
    def __init__(self) -> None:
        self.hook = _Hooks()


def _shard(value: str, items: list[Any], monkeypatch: pytest.MonkeyPatch) -> _Config:
    monkeypatch.setenv("TOOLS_TESTS_SHARD", value)
    config = _Config()
    conftest.pytest_collection_modifyitems(config, items)
    return config


@pytest.mark.parametrize("count", range(1, 10))
def test_the_shards_keep_every_test_once(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    collected = list(range(23))
    kept: list[int] = []
    for index in range(1, count + 1):
        items = list(collected)
        config = _shard(f"{index}/{count}", items, monkeypatch)
        assert sorted(items + config.hook.deselected) == collected
        kept.extend(items)
    assert sorted(kept) == collected


def test_no_shard_keeps_the_whole_list(monkeypatch: pytest.MonkeyPatch) -> None:
    items = list(range(5))
    config = _shard("", items, monkeypatch)
    assert items == list(range(5))
    assert config.hook.deselected == []


@pytest.mark.parametrize("value", ["0/8", "9/8", "1/0", "x", "1-8", "1/8/2", " 1/8"])
def test_a_malformed_shard_is_refused(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(pytest.UsageError, match="TOOLS_TESTS_SHARD"):
        _shard(value, [1, 2], monkeypatch)
