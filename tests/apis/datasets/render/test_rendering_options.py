"""Only files the renderer can rebuild have rendering options."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.render.renditions import (
    DATA_LAYOUT_VERSION,
    artifact_rendering,
    incomplete_rendering,
    rendering_options,
    rendition_token,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

_SITE = DatasetsBuildSettings().site


@pytest.mark.parametrize(
    ("rendering", "renders"),
    [
        pytest.param(
            {"format": "csv", "bundle": False, "layout": DATA_LAYOUT_VERSION},
            True,
            id="bare-long",
        ),
        pytest.param(
            {"format": "csv", "bundle": False, "layout": 2}, False, id="superseded-bare-long"
        ),
        pytest.param(
            {"format": "parquet", "bundle": False, "layout": "frame"}, True, id="bare-frame"
        ),
        pytest.param(
            {"format": "csv", "bundle": True, "rendition": rendition_token(_SITE)},
            True,
            id="current-bundle",
        ),
        pytest.param(
            {"format": "csv", "bundle": True, "rendition": "v1-000000000000"},
            False,
            id="superseded-bundle",
        ),
        pytest.param({"format": "csv", "bundle": False}, False, id="old-bare-layout"),
        pytest.param(
            incomplete_rendering(
                {"format": "csv", "bundle": True, "rendition": rendition_token(_SITE)}
            ),
            False,
            id="incomplete-bundle",
        ),
        pytest.param({"format": "frame"}, False, id="canonical-frame"),
        pytest.param({"format": "frame1"}, False, id="frame1"),
        pytest.param({"statistics": "series"}, False, id="statistics"),
    ],
)
def test_only_a_rendering_this_build_renders_has_options_to_render_it_again(
    rendering: dict[str, object], renders: bool
):
    options = rendering_options(rendering, site=_SITE)

    assert (options is not None) is renders
    if options is not None:
        assert artifact_rendering(options, site=_SITE) == rendering
