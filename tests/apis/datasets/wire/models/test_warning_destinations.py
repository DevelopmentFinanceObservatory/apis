"""Where a new mint reports the six warning codes the description reroutes. All six stay registered
while a stored manifest can serve them.
"""

from __future__ import annotations

import pytest
from dfo_spec_kit.registry import REGISTRY

from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE
from dfo_data_tools.assembler.mint.provenance import WARNING_KIND_BY_CODE
from dfo_data_tools.materialise.download.bundle import BUNDLE_CODE_CATALOGUE

REROUTED = (
    "revision_unavailable",
    "processing_level_undeclared",
    "origin_catalogue_stale",
    "stat_vars_summed",
    "facet_default_selected",
    "deflator_projected",
)


def _require_diagnostics() -> None:
    from dfo_apis.datasets.models.manifest import DiagnosticModel  # noqa: F401


def _codes(manifest: dict, member: str) -> set[str]:
    return {entry["code"] for entry in manifest[member]}


def test_the_manifest_schema_declares_a_diagnostics_member() -> None:
    _require_diagnostics()
    from dfo_apis.datasets.models.manifest import Manifest

    assert "diagnostics" in Manifest.model_json_schema()["properties"]


@pytest.mark.parametrize("code", REROUTED)
def test_a_rerouted_code_stays_registered_while_stored_manifests_serve_it(code: str) -> None:
    _require_diagnostics()
    assert code in DATASETS_WARNING_CATALOGUE or code in BUNDLE_CODE_CATALOGUE
    assert code in WARNING_KIND_BY_CODE
    (entry,) = [entry for entry in REGISTRY.entries if entry.code == code]
    assert entry.classification == "warning"
