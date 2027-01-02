"""Linked artifact names match the frame pairs dfo-ai recorded. `rendering_name_vectors.json` has
names that dfo-ai's data-mcp gave.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.datasets.frames.frame_name import frame_version_for

_VECTORS = json.loads(Path(__file__).with_name("rendering_name_vectors.json").read_text())[
    "vectors"
]


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_the_artifact_data_mcp_reads_is_named_as_data_mcp_names_its_frame(vector: dict):
    (selected,) = [
        artifact
        for artifact in vector["artifacts"]
        if artifact["artifact_digest"] == vector["selected_artifact_digest"]
    ]

    rendering = selected["rendering"]

    assert vector["frame"]["spec_id"] == vector["spec_id"]
    assert (
        frame_version_for(
            content_version=vector["content_version"],
            columns=rendering.get("columns", []),
            groupby=rendering.get("groupby"),
            without_party_totals=rendering.get("without_party_totals") is True,
            enrichment_stamp=selected.get("enrichment_stamp"),
            artifact_digest=selected["artifact_digest"],
        )
        == vector["frame"]["content_version"]
    )
