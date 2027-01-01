from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

import rfc8785


def member_digest(dcids: Iterable[str]) -> str:
    """Lower-case SHA-256 hex of the canonical JSON of the sorted dcids, which callers pass without
    `dcid:`.
    """
    canonical = rfc8785.dumps(sorted(dcids))
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class MemberFamily:
    """The population before antichain reduction. `resolved_stat_vars` omits members a broader one
    dominates.
    """

    digest: str
    count: int


def member_family_of(dcids: Iterable[str]) -> MemberFamily:
    members = frozenset(dcids)
    return MemberFamily(digest=member_digest(members), count=len(members))
