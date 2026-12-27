"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import _post, _rig


def test_a_root_with_a_label_its_render_left_empty_is_read() -> None:
    """The render writes the rig's label and ISO cells empty."""
    client, _, root = _rig()
    rendering = {"columns": ["recipient_label", "recipient_iso3"]}

    response = _post(
        client, _aggregate({**root, "rendering": rendering}, group_by=["recipient", "stat_var"])
    )

    assert response.status_code == 200, response.text
