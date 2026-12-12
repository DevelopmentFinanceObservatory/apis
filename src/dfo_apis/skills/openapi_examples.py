"""The request examples the Skills routes publish in the OpenAPI document: the `oda-concepts`
skill and its core ODA reference."""

from __future__ import annotations

from typing import Annotated

from fastapi import Path

from dfo_data_tools.platform.web.examples import openapi_example

SkillIdPath = Annotated[
    str, Path(openapi_examples=openapi_example("Core ODA definitions", "oda-concepts"))
]
ResourcePath = Annotated[
    str,
    Path(
        openapi_examples=openapi_example("The skill's core ODA reference", "references/core-oda.md")
    ),
]
