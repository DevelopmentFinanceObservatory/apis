"""Tests for `dfo_apis.graph.nodes.usage.usage_document`."""

from __future__ import annotations

import pytest

from dfo_apis.graph.nodes.source_models import Usage
from dfo_apis.graph.nodes.usage import usage_document

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def test_both_entries_are_null():
    assert usage_document() == Usage(api_access=None, python=None)


def test_takes_no_dcid_and_is_stable_across_calls():
    """Usage data is static and independent of request inputs."""
    assert usage_document() == usage_document()
