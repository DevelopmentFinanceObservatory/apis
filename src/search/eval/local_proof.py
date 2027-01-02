from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]


def local_proof(grant: str) -> dict[str, str]:
    """Send only under `--test-accounts`: any other service refuses the unsigned token, and a URL
    does not show which it reaches.
    """
    if str(_REPO) not in sys.path:
        sys.path.append(str(_REPO))
    from tests.service_accounts import service_headers

    return service_headers(grant)
