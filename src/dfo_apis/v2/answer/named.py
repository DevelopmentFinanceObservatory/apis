"""The dataset id an answer names for an engine Spec.

`named_dataset` is the one function that turns a Spec into the id the v2 answer names and
the identity document its definition row stores. Search mints identity version 1 ids
(`spec1`), so the id is the Spec's `spec_id` and the document its `definition.identity`,
which hashes back to that id.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.spec.spec import Spec

DATASETS_HREF = "/v2/datasets/"


def named_dataset(spec: Spec | Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The dataset id the answer names for `spec`, and the identity document it was minted
    from. `spec` is an engine `Spec` or its wire form."""
    if isinstance(spec, Spec):
        return spec.spec_id, spec.definition.identity.model_dump(mode="json", exclude_none=True)
    definition = spec.get("definition") or {}
    return str(spec["spec_id"]), dict(definition.get("identity") or {})


def dataset_ref(dataset_id: str) -> dict[str, str]:
    """The `dataset` member that names `dataset_id`, as `{id, href}`."""
    return {"id": dataset_id, "href": f"{DATASETS_HREF}{dataset_id}"}
