"""The test service accounts an eval asks a test app as."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]


def local_proof(grant: str) -> dict[str, str]:
    """The headers that prove ``grant`` to a test app: the unsigned token of the test account it
    admits (``tests/service_accounts.py``). Any other service refuses that token, and a URL does
    not show which one it reaches, so an eval sends it only under ``--test-accounts``."""
    if str(_REPO) not in sys.path:
        sys.path.append(str(_REPO))
    from tests.service_accounts import service_headers

    return service_headers(grant)
