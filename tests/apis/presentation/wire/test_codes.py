"""Checks retry-mode consistency with the baked catalogue and door classifiers."""

from __future__ import annotations

from pathlib import Path

from dfo_apis.presentation.wire.codes import (
    CODE_RETRY_MODE,
)
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry


def test_retry_mode_mirrors_the_baked_catalogue_manifest(catalogue_dir: Path):
    release = BakedReleaseRegistry(catalogue_dir=catalogue_dir).pinned()
    assert release.retry_modes == CODE_RETRY_MODE
