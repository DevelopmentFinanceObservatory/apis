"""The describe entry: a stored dataset stated as stored, with no words.

A `DescribeRequest` enters `core.resolve_events` beside the public `ResolveRequest` and runs
the `dataset_resubmit` door's promote over one `DescribeEntry`
(`dataset_resubmit.handle`). The public request schema has no member for it. Only the
service builds one, from a definition its registry stores.

The entry differs from a resubmitted identity in three ways. It posts no words, so the part
echoes no variable text and states no departure from a question. It reads the stored
definition as stored: no containing total, bilateral line or latest window is chosen for
it as a fresh search would choose (`dataset_resubmit._served_entry`). And its Spec is minted
as the stored definition, under its id (`ResubmitIdentityPayload.minted_as`). An answer
whose member query differs from the definition's is an internal error naming the dataset
(`dfo_apis.search.runtime.errors.MintedQueryMismatch`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.doors.request import ResolveOptions
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity


@dataclass(frozen=True, slots=True)
class DescribeEntry:
    """One stored dataset: its id and the definition it is stored under, at either identity
    version.

    Raises:
        ValueError: `dataset_id` is not the id `identity` hashes to.
    """

    dataset_id: str
    identity: BaseIdentity

    def __post_init__(self) -> None:
        if (minted := identity_spec_id(self.identity)) != self.dataset_id:
            raise ValueError(f"Dataset {self.dataset_id} is stored under a definition of {minted}")


@dataclass(frozen=True, slots=True)
class DescribeInput:
    """The input of a `DescribeRequest`: one entry, answered by the `dataset_resubmit` door
    under its budget, with no query to echo."""

    entry: DescribeEntry
    kind: Literal["dataset_resubmit"] = "dataset_resubmit"
    raw_query: None = None


@dataclass(frozen=True, slots=True)
class DescribeRequest:
    """A request to describe one stored dataset, with the response options of a
    `ResolveRequest`."""

    input: DescribeInput
    response_options: ResolveOptions | None = None
