"""Checks how `endpoint_refusals` scopes a refusal code to the doors it applies on."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from dfo_platform import codes


def _entry(code: str, *mappings: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(code=code, lifecycle="active", mappings=mappings)


def _mapping(channel: str, doors: tuple[str, ...] | None, status: int | None) -> SimpleNamespace:
    return SimpleNamespace(endpoint="probe.read", channel=channel, doors=doors, http_status=status)


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[SimpleNamespace]]:
    entries: list[SimpleNamespace] = []
    monkeypatch.setattr(codes, "REGISTRY", SimpleNamespace(entries=entries))
    codes.endpoint_refusals.cache_clear()
    yield entries
    codes.endpoint_refusals.cache_clear()


@pytest.mark.parametrize(
    ("refused_on", "expected"),
    [
        pytest.param(("first", "second"), None, id="every door"),
        pytest.param(("first",), ("first",), id="a door the endpoint names only in a warning"),
    ],
)
def test_a_refusal_is_scoped_against_every_door_the_endpoint_names(
    registry: list[SimpleNamespace],
    refused_on: tuple[str, ...],
    expected: tuple[str, ...] | None,
):
    registry.append(_entry("zz_refused", _mapping("problem_details", refused_on, 422)))
    registry.append(_entry("zz_warned", _mapping("warning", ("first", "second"), None)))
    assert codes.endpoint_refusals("probe.read")[422]["zz_refused"] == expected
