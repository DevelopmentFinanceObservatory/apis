"""The JSON form of a dataset root that pins no file (`DatasetRoot.artifact_digest`)."""

from __future__ import annotations

from dfo_apis.datasets.analysis.runner.requests import DatasetRoot


def test_an_unpinned_root_states_no_artifact_digest() -> None:
    """A root's JSON form tells a recipe's roots apart, so an unpinned root's form holds no
    `artifact_digest` member."""
    root = DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)

    assert "artifact_digest" not in root.model_dump()
    assert "artifact_digest" not in root.model_dump_json()
