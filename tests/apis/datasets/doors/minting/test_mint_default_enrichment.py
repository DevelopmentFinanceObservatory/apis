"""`options.enrichment = "default"` mints the version's default enrichment columns, chosen from
the roles its frame holds once it is built (`dfo_apis.datasets.frames.default_enrichment`), and answers as a
mint naming those columns does. The rigs are the export tests' fetched datasets."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import artifact_rendering
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

_SITE = DatasetsBuildSettings().site


@pytest.fixture(autouse=True)
def _caller_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", "test-caller-key")


def test_an_unresolved_enrichment_keys_no_rendering() -> None:
    with pytest.raises(ValueError, match="unresolved"):
        artifact_rendering(MintOptions(format="parquet", enrichment="default"), site=_SITE)
