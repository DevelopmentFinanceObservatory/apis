"""The datasets `/v2` routes serve: a dataset is known once `spec_registry` records its
definition.

`known_dataset` is the one lookup the routes that take a dataset id make before reading it, and
`dataset_unknown` the `404` they answer for an id the registry does not record.
"""

from __future__ import annotations

from dataclasses import dataclass

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.v2.problems import ProblemError


@dataclass(frozen=True, slots=True)
class KnownDataset:
    """A dataset whose definition `spec_registry` records, with that definition's identity
    version."""

    id: str
    identity_version: str


def dataset_unknown(dataset_id: str) -> ProblemError:
    """The `404 dataset_unknown` problem for `dataset_id`, with `next` naming the definition
    post."""
    return ProblemError(
        "dataset_unknown",
        detail=f"No dataset {dataset_id} is stored. Post its definition to store it.",
        next_requests=[{"method": "POST", "href": "/v2/datasets"}],
    )


def known_dataset(tx: Transaction, dataset_id: str) -> KnownDataset:
    """The registered dataset `dataset_id`.

    Raises:
        ProblemError: `dataset_unknown` when `spec_registry` does not record the dataset's
            definition.
    """
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version is None:
        raise dataset_unknown(dataset_id)
    return KnownDataset(id=dataset_id, identity_version=identity_version)
