"""398 CRS rows captured from dev, and synthetic StatVar rows with fixture-only dcids."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from tests.data_tools.indexes.code_index.support import load_index

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "index.json"


@pytest.fixture
def code_index() -> CodeIndex:
    return load_index(FIXTURE_PATH)
