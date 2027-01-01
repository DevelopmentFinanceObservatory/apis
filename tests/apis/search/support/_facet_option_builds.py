"""Wraps `_maybe_build_facet_options`, so a latency test can tell the requests facet options make,
which it grants, from the rest.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pytest

from search.engine.region import option_coverage

type Build = Callable[..., Any]


def wrap_facet_option_builds(
    monkeypatch: pytest.MonkeyPatch, wrap: Callable[[Build], Build]
) -> None:
    original = option_coverage._maybe_build_facet_options
    wrapped = wrap(original)
    modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith("search.engine")
        and getattr(module, "_maybe_build_facet_options", None) is original
    ]
    assert modules, "no engine module binds _maybe_build_facet_options"
    for module in modules:
        monkeypatch.setattr(module, "_maybe_build_facet_options", wrapped)
