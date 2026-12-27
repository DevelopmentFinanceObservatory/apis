"""Tests the mounted `/api/search/options` route, including responses, refusals, deadlines, and wire shape."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from search.engine import role_options as options_module
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._options_fixtures import (
    KENYA_DCID,
    options_request,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_option_reads_finished_while_the_loop_was_held_are_kept(
    monkeypatch: pytest.MonkeyPatch, held_loop: HeldLoop
):
    """Other work holds the loop past the deadline's timer and each of the door's two reads
    finishes inside the hold, so the options are served instead of a timeout."""
    computed = object()
    monkeypatch.setattr(options_module, "resolve_options_target", lambda *_a, **_k: object())
    monkeypatch.setattr(options_module, "compute_options", lambda *_a, **_k: computed)
    monkeypatch.setattr(
        options_module, "get_coverage_service", lambda: SimpleNamespace(snapshot=lambda: None)
    )
    monkeypatch.setattr(options_module, "current_catalogue", lambda: None)
    deps = SimpleNamespace(
        graph=object(),
        materialise_graph=object(),
        materialise_sdmx=None,
        population_memo=None,
        options_response_cache=None,
    )
    body = options_request(entities={"observationAbout": [KENYA_DCID]})

    served = asyncio.run(options_module.role_options(body, deps))  # type: ignore[arg-type]

    assert served is computed
    assert len(held_loop.loops) == 2


# ---------------------------------------------------------------------------
# The mounted route: POST /api/search/options.
# ---------------------------------------------------------------------------


_V1_ORIGIN_WITH_COVERAGE = (
    Path(__file__).parents[2] / "fixtures" / "options_v1" / "ids_origin_with_coverage.json"
)
"""The version 1 options door's `for` and `options` for `_ids_origin_options` with coverage,
recorded on the base release."""


def _nulls(payload, path: str = "") -> list[str]:
    """Every JSON path in `payload` whose value is null."""
    if payload is None:
        return [path or "<root>"]
    if isinstance(payload, dict):
        return [p for k, v in payload.items() for p in _nulls(v, f"{path}/{k}")]
    if isinstance(payload, list):
        return [p for i, v in enumerate(payload) for p in _nulls(v, f"{path}/{i}")]
    return []
