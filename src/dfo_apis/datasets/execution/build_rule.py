"""The revision that groups requests for the same v2 build."""

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_data_tools.platform.runtime.config import PublicSiteSettings

# Builds with the standard limits already use this key. A change to a public
# request schema alone must never start another build.
_DEFAULT_RULE = "dset_e9b13290142c8b50"
_LIMITS = (
    "member_subject_ceiling",
    "sync_budget_rows",
    "sync_budget_requests",
    "async_max_rows",
    "async_max_requests",
    "pivot_max_output_cells",
    "groupby_fold_max_rows",
)


def _build_rule() -> str:
    settings = DatasetsBuildSettings(
        site=PublicSiteSettings(public_site_url="https://exemplar.invalid")
    )
    defaults = DatasetsBuildSettings.model_fields
    if all(getattr(settings, name) == defaults[name].default for name in _LIMITS):
        return _DEFAULT_RULE

    # Keep the key for custom limits until all jobs that use it finish.
    from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION

    return DATASETS_CAPABILITY_VERSION


V2_BUILD_RULE = _build_rule()
