"""A grant check reveals no secret."""

from __future__ import annotations

import pytest
from fastapi import Request

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_data_tools.platform.wire.problem import Refusal

_HEADER = "x-dfo-principal"
_SECRETS = {"publish": "publish-secret", "pin": "pin-secret", "refresh": "refresh-secret"}


@pytest.mark.parametrize("grant", [Grant.publish, Grant.refresh])
def test_a_refused_principal_carries_no_secret_in_its_repr_or_refusal(grant: Grant) -> None:
    """A caller presenting another grant's secret leaves that secret on no repr or refusal a
    later log line could print."""
    held = next(other for other in Grant if other != grant)
    principals = Principals(header=_HEADER, secrets=((_SECRETS[held], held),))
    request = Request({"type": "http", "headers": [(_HEADER.encode(), _SECRETS[held].encode())]})
    principal = principals.parse(request)

    with pytest.raises(Refusal) as excinfo:
        principals.require(grant)(request)

    refusal = excinfo.value
    assert principal.grants == frozenset({held})
    assert getattr(refusal, "presented", None) is True
    for text in (repr(principal), repr(refusal), str(refusal), repr(vars(refusal))):
        assert _SECRETS[held] not in text
