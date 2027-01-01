"""A source's `usage` entries are null, since a runnable sample needs a `StatVar`."""

from __future__ import annotations

from dfo_apis.graph.nodes.source_models import Usage


def usage_document() -> Usage:
    return Usage()
