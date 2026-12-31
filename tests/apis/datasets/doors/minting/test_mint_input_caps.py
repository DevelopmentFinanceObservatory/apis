"""The capability document states the member walk's ceiling as the settings give it."""

from __future__ import annotations

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index


class TestPublishedSubjectCeilingMatchesSettings:
    def test_capability_document_states_the_member_walk_ceiling(self):
        settings = DatasetsBuildSettings(member_subject_ceiling=12_345)
        caps = build_capabilities(
            capability_version="dset_test",
            build="test-build",
            code_index_stamp=get_index().stamp,
            exported_at=current_release().exported_at,
            declarations=get_index().declarations,
            settings=settings,
        ).caps
        assert caps.definition_subject_ceiling == settings.member_subject_ceiling
