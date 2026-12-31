"""A grant check reveals no token."""

from __future__ import annotations

import pytest
from fastapi import Request

from dfo_apis.datasets.admission.principals import SERVICE_TOKEN_HEADER, Grant
from dfo_apis.v2.callers import admit_operation
from dfo_apis.v2.problems import ProblemError
from tests.service_accounts import granting, service_headers


@pytest.mark.parametrize("grant", [Grant.publish, Grant.refresh])
def test_a_refused_principal_carries_no_token_in_its_repr_or_refusal(grant: Grant) -> None:
    """A caller whose account holds another grant leaves its token on no repr or refusal a later
    log line could print."""
    held = next(other for other in Grant if other != grant)
    principals = granting({"caller": held})
    headers = service_headers("caller")
    request = Request(
        {"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
    )
    principal = principals.parse(request)

    with pytest.raises(ProblemError) as excinfo:
        admit_operation(request, principals=principals, grant=grant)

    refusal = excinfo.value
    assert refusal.code == "forbidden"
    assert principal.grants == frozenset({held})
    for text in (repr(principal), repr(refusal), str(refusal), repr(vars(refusal))):
        assert headers[SERVICE_TOKEN_HEADER] not in text
