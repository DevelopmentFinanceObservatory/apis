"""Tests request limits for `statvar_set` and the member walk's published ceiling.
Schema and capability limits must match the enforced model and settings constraints.
"""

from __future__ import annotations

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.models.mint import StatVarSetInput
from dfo_apis.datasets.wire.schema import build_schema_document
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index


def _field_max_length(model: type, field_name: str) -> int | None:
    for constraint in model.model_fields[field_name].metadata:
        max_length = getattr(constraint, "max_length", None)
        if max_length is not None:
            return max_length
    return None


class TestStatVarSetNamesOneStatVar:
    def test_published_json_schema_max_items_matches_the_model(self):
        document = build_schema_document()
        statvars = document["mint_request"]["$defs"]["StatVarSetInput"]["properties"]["statvars"]
        assert statvars["maxItems"] == _field_max_length(StatVarSetInput, "statvars") == 1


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
