"""Where a new mint reports the six warning codes the description reroutes.

`processing_level_undeclared` and `origin_catalogue_stale` move to the manifest's
`diagnostics`. `stat_vars_summed` and `facet_default_selected` become steps of the version's
description record, and `deflator_projected` an `estimated` caveat, so none of them is a
manifest warning on a new mint. `revision_unavailable` has no emitter and survives only in stored
manifests. All six stay registered while a stored manifest can serve them: in their Datasets
catalogue, in the card envelope's `WARNING_KIND_BY_CODE`, and active in the kit registry.
`accept-datasets.md` holds the table of all fifteen Datasets warning codes.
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
    """`processing_level_undeclared` is catalogued with the bundle's codes, the rest with the
    Datasets warnings."""
    _require_diagnostics()
    assert code in DATASETS_WARNING_CATALOGUE or code in BUNDLE_CODE_CATALOGUE
    assert code in WARNING_KIND_BY_CODE
    (entry,) = [entry for entry in REGISTRY.entries if entry.code == code]
    assert entry.lifecycle == "active"
    assert ("datasets.snapshot", "manifest_warning") in {
        (mapping.endpoint, mapping.channel) for mapping in entry.mappings
    }
