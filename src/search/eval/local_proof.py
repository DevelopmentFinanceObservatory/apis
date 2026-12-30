"""The test service account an eval asks a local app as."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

from search.eval.apis_auth import apis_auth

_REPO = Path(__file__).resolve().parents[3]


def local_proof(url: str, grant: str) -> dict[str, str]:
    """The headers that prove ``grant`` to the app at ``url``: the unsigned token of the test
    account an app on this machine admits (``tests/service_accounts.py``). Empty where
    ``apis_auth`` sends a real token, since a deployed service refuses an unsigned one."""
    if apis_auth().audience(httpx.URL(url)) is not None:
        return {}
    if str(_REPO) not in sys.path:
        sys.path.append(str(_REPO))
    from tests.service_accounts import service_headers

    return service_headers(grant)
