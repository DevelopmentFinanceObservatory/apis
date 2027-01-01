"""Linked artifact names match the frame pairs dfo-ai recorded.

`rendering_name_vectors.json` holds names dfo-ai's data-mcp gave (`frame_materialisation
._ref_or_refusal`, `common.materialisation.frame_name.frame_ref_for`): each vector lists a
manifest's artifacts, the options data-mcp minted with, the artifact it selected and the frame
pair it named. Its artifacts cover two recorded mint manifests, a served-from-store entry built
by `render.stored_artifact_entry`, an incomplete twin, a stamped and an unstamped kinds
rendering, a cut, a groupby with an unsorted `by`, and the version's own pair.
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
