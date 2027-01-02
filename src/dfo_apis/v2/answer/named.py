"""The dataset id an answer names for an engine Spec.

Search mints identity version 1 ids (`spec1`): the Spec's `spec_id`, which its `definition.identity`
hashes back to.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.spec.spec import Spec

DATASETS_HREF = "/v2/datasets/"


def named_dataset(spec: Spec | Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, Spec):
        return spec.spec_id, spec.definition.identity.model_dump(mode="json", exclude_none=True)
    definition = spec.get("definition") or {}
    return str(spec["spec_id"]), dict(definition.get("identity") or {})


def dataset_ref(dataset_id: str) -> dict[str, str]:
    return {"id": dataset_id, "href": f"{DATASETS_HREF}{dataset_id}"}
