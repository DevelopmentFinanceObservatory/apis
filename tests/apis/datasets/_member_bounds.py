from __future__ import annotations

from dfo_apis.datasets.identities.adapter import MemberReadBounds, member_read_bounds
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings


def mint_bounds() -> MemberReadBounds:
    return member_read_bounds(DatasetsBuildSettings(), request_deadline=None)
