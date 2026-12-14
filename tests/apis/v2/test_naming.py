"""`name_definitions` maps registry failures to the `/v2` problems of the contract registry."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.registry import NamedDefinition
from dfo_apis.v2.naming import name_definitions
from dfo_apis.v2.problems import ProblemError, problem_body

_ID = "spec_" + "a" * 32
_DEFINITIONS = [NamedDefinition(spec_id=_ID, identity_definition={})]


class _Namer:
    """Records each call and raises `exc` when one is given."""

    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls: list[tuple[list[str], int, str | None]] = []

    def name_definitions(
        self,
        definitions: Sequence[NamedDefinition],
        *,
        schema_version: int,
        trace_id: str | None = None,
    ) -> None:
        self.calls.append(([d.spec_id for d in definitions], schema_version, trace_id))
        if self.exc is not None:
            raise self.exc


def test_a_written_part_raises_nothing_and_passes_every_id_once():
    namer = _Namer()
    name_definitions(namer, _DEFINITIONS, schema_version=3, trace_id="t1")
    assert namer.calls == [([_ID], 3, "t1")]


@pytest.mark.parametrize(
    ("exc", "code", "status", "action"),
    [
        (SpecRegistryUnavailable("pool timed out"), "upstream_unavailable", 503, "retry"),
        (SpecRegistryStoreError("write failed"), "upstream_unavailable", 503, "retry"),
        (IdentityCollision(subject_id=_ID), "identity_quarantined", 409, "stop"),
        (IdentityQuarantined(subject_id=_ID, id_kind="spec"), "identity_quarantined", 409, "stop"),
    ],
)
def test_registry_failures_map_to_contract_problems(exc, code, status, action):
    with pytest.raises(ProblemError) as raised:
        name_definitions(_Namer(exc), _DEFINITIONS, schema_version=3)
    assert raised.value.code == code
    assert raised.value.__cause__ is exc
    body = problem_body(raised.value.code)
    assert (body["status"], body["action"]) == (status, action)


def test_an_id_its_identity_does_not_mint_is_not_a_problem():
    exc = SpecIdMismatch(supplied=_ID, computed="spec_" + "b" * 32)
    with pytest.raises(SpecIdMismatch):
        name_definitions(_Namer(exc), _DEFINITIONS, schema_version=3)
