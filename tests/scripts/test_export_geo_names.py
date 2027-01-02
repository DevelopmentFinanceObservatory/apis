"""The committed `geo_names.json` must match the installed resolvekit, so an upgrade that changes a
name fails until regenerated.
"""

from __future__ import annotations

import json

import pytest

from dfo_data_tools.indexes.entity_resolution.pack import pack
from scripts.export_geo_names import export_geo_names


def test_committed_geo_names_match_the_bundled_store(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RESOLVEKIT_OFFLINE", "1")
    committed = json.loads(pack.geo_names_path().read_text(encoding="utf-8"))

    assert export_geo_names() == committed
