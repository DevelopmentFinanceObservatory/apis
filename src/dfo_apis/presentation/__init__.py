"""Presentation API routes adapt `dfo_data_tools.assembler.pipeline` and its refusal types to HTTP.

`dfo_apis.presentation.app.presentation_surface` composes the doors at `/api/presentation` and
wires them to `presentation_store` implementations and the baked release registry.
"""

from __future__ import annotations
