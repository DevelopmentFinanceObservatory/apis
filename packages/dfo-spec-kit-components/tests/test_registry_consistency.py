"""Every retry-mode code the code registry (`contract/registries/codes.json`) holds is a refusal
there."""

from __future__ import annotations

import json
from pathlib import Path

from dfo_spec_kit_components import bundle_dir

_REPO_ROOT = Path(__file__).resolve().parents[3]
# A published copy of these packages keeps the registry at its own root.
if (_REPO_ROOT / "contract" / "registries").is_dir():
    _REPO_ROOT = _REPO_ROOT / "contract"
_REGISTRY_PATH = _REPO_ROOT / "registries" / "codes.json"


def test_a_registered_retry_mode_code_is_a_refusal() -> None:
    manifest = json.loads((bundle_dir() / "manifest.json").read_text(encoding="utf-8"))
    registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    classifications = {
        entry["code"]: entry["classification"]
        for entry in registry["entries"]
        if entry["code"] in manifest["retry_modes"]
    }
    assert classifications
    assert set(classifications.values()) == {"refusal"}
