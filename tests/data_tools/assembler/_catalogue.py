"""Build catalogue variants for assembly tests."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from dfo_data_tools.assembler.catalogue import CatalogueRelease


def with_line_chart_cap(release: CatalogueRelease, cap: int) -> CatalogueRelease:
    """`release` with its `line_chart` select array capped at `cap` in both intent schemas,
    as an earlier release with another cap holds it, so `line_chart_max_series` is `cap`."""

    def capped(schema: Mapping[str, Any]) -> dict[str, Any]:
        select = schema["properties"]["select"]
        values = select["additionalProperties"]
        branches = [
            {**branch, "maxItems": cap} if branch.get("type") == "array" else branch
            for branch in values["anyOf"]
        ]
        return {
            **schema,
            "properties": {
                **schema["properties"],
                "select": {**select, "additionalProperties": {**values, "anyOf": branches}},
            },
        }

    return dataclasses.replace(
        release,
        intent_schemas={
            **release.intent_schemas,
            "line_chart": capped(release.intent_schemas["line_chart"]),
        },
        intent_schemas_tolerant={
            **release.intent_schemas_tolerant,
            "line_chart": capped(release.intent_schemas_tolerant["line_chart"]),
        },
    )
