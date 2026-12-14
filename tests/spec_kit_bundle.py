"""Locate contract fixtures shared by the API and data tools tests."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DIR = REPO_ROOT / "contract"


def resolved_catalogue_dir() -> Path:
    return REPO_ROOT / "packages/dfo-spec-kit-components/src/dfo_spec_kit_components/catalogue"


def require_catalogue_dir() -> Path:
    directory = resolved_catalogue_dir()
    if not (directory / "manifest.json").is_file():
        raise RuntimeError(f"Presentation catalogue manifest missing under {directory}")
    return directory
