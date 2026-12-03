"""Checks how `endpoint_refusals` scopes a refusal code to the operations and doors it applies
on."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from dfo_platform import codes


def _entry(code: str, *mappings: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(code=code, lifecycle="active", mappings=mappings)


_READ = "GET /probe"


def _mapping(
    channel: str,
    doors: tuple[str, ...] | None,
    status: int | None,
    operations: tuple[str, ...] = (_READ,),
) -> SimpleNamespace:
    return SimpleNamespace(
        endpoint="probe.read",
        channel=channel,
        doors=doors,
        http_status=status,
        operations=operations,
    )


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
    assert codes.endpoint_refusals("probe.read", operation=_READ)[422]["zz_refused"] == expected


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        pytest.param(_READ, {"zz_read"}, id="one operation"),
        pytest.param(None, {"zz_read", "zz_written"}, id="every operation"),
    ],
)
def test_a_refusal_is_kept_to_the_operations_its_mapping_lists(
    registry: list[SimpleNamespace], operation: str | None, expected: set[str]
):
    registry.append(_entry("zz_read", _mapping("problem_details", None, 422)))
    registry.append(
        _entry("zz_written", _mapping("problem_details", None, 422, operations=("PUT /probe",)))
    )
    assert set(codes.endpoint_refusals("probe.read", operation=operation)[422]) == expected
