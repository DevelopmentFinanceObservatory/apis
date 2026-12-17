"""Wrap every binding of `option_coverage.maybe_build_facet_options`, so a latency test can
tell the requests a Spec's facet options make from the rest of its answer's.

Facet options are built for every definite Spec and candidate whose coverage is not
streamed. Their facets read and label batch are a cost the latency tests grant, and only
those requests are granted.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.search.resolve.options import coverage as option_coverage

type Build = Callable[..., Any]


def wrap_facet_option_builds(
    monkeypatch: pytest.MonkeyPatch, wrap: Callable[[Build], Build]
) -> None:
    """Replace `maybe_build_facet_options` with `wrap(it)` in every engine module that binds
    it, the module that defines it included."""
    original = option_coverage.maybe_build_facet_options
    wrapped = wrap(original)
    modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith("dfo_apis.search")
        and getattr(module, "maybe_build_facet_options", None) is original
    ]
    assert modules, "no engine module binds maybe_build_facet_options"
    for module in modules:
        monkeypatch.setattr(module, "maybe_build_facet_options", wrapped)
