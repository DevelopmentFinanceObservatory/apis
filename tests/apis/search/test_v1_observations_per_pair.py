"""Standalone v1 app construction."""

from search.engine.app import create_app
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import sdmx_double
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM


def test_create_app_accepts_materialise_graph_and_sdmx_injection():
    """Same construction/injection check, one layer up at create_app()."""
    app = create_app(
        graph=FakeGraph(),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=FakeGraphReader(),
        materialise_sdmx=sdmx_double(),
    )
    assert app is not None
