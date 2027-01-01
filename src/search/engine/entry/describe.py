"""The describe entry: a stored dataset stated as stored, with no words.

Only the service builds a `DescribeRequest`. No containing total, bilateral line or latest window is
chosen as a fresh search would, and an answer whose member query differs from the definition's is an
internal error (`MintedQueryMismatch`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.request import ResolveOptions
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity


@dataclass(frozen=True, slots=True)
class DescribeEntry:
    """Raises `ValueError` when `dataset_id` is not the id `identity` hashes to."""

    dataset_id: str
    identity: BaseIdentity

    def __post_init__(self) -> None:
        if (minted := identity_spec_id(self.identity)) != self.dataset_id:
            raise ValueError(f"Dataset {self.dataset_id} is stored under a definition of {minted}")


@dataclass(frozen=True, slots=True)
class DescribeInput:
    entry: DescribeEntry
    kind: Literal["dataset_resubmit"] = "dataset_resubmit"
    raw_query: None = None


@dataclass(frozen=True, slots=True)
class DescribeRequest:
    input: DescribeInput
    response_options: ResolveOptions | None = None
