"""The definition rows an answer writes before it names a dataset id.

`name_definitions` registers every dataset id one answer part names, candidates and
alternatives included, through `DefinitionNamer` in one transaction, and maps the registry's
failures to `/v2` problems:

- `SpecRegistryUnavailable` and `SpecRegistryStoreError` answer `upstream_unavailable`.
- `IdentityCollision` and `IdentityQuarantined` answer `identity_quarantined`.
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.registry import DefinitionNamer, NamedDefinition
from dfo_apis.v2.problems import ProblemError


def name_definitions(
    namer: DefinitionNamer,
    definitions: Sequence[NamedDefinition],
    *,
    schema_version: int,
    trace_id: str | None = None,
) -> None:
    """Write the definition rows of `definitions`, every id or none.

    Synchronous. Async callers run it in a worker thread.

    Raises:
        ProblemError: `upstream_unavailable` when the registry cannot be written, and
            `identity_quarantined` when an id collides or is quarantined.
    """
    try:
        namer.name_definitions(definitions, schema_version=schema_version, trace_id=trace_id)
    except (SpecRegistryUnavailable, SpecRegistryStoreError) as exc:
        raise ProblemError(
            "upstream_unavailable", detail="The dataset definitions could not be stored."
        ) from exc
    except (IdentityCollision, IdentityQuarantined) as exc:
        raise ProblemError(
            "identity_quarantined",
            detail=f"Dataset {exc.subject_id} is quarantined after an identity collision.",
        ) from exc
