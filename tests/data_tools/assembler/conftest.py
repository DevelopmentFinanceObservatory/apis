"""Fixtures for the bundled presentation catalogue."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_data_tools.assembler.catalogue import CatalogueRelease, load_release
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from tests.spec_kit_bundle import require_catalogue_dir


@pytest.fixture(scope="session")
def catalogue_dir() -> Path:
    return require_catalogue_dir()


@pytest.fixture(scope="session")
def release(catalogue_dir: Path) -> CatalogueRelease:
    """Load the resolved bundle once for read-only tests."""
    return load_release(catalogue_dir=catalogue_dir)


@pytest.fixture
def frame_store():
    return FakeFrameStore()


@pytest.fixture
def revision_store():
    return FakeRevisionStore()


@pytest.fixture
def release_registry(release):
    return FakeReleaseRegistry(release=release)
