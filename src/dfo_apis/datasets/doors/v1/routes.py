"""Build the version 1 Datasets routes and classify their refusals."""

from __future__ import annotations

from dfo_apis.datasets.analysis.runner.runtime import RunningAnalyses
from dfo_apis.datasets.doors.computed.analysis import (
    classify_analysis_exception,
)
from dfo_apis.datasets.doors.computed.analysis_routes import (
    build_analysis_door,
)
from dfo_apis.datasets.doors.computed.derived import build_derived_door, build_derived_files_door
from dfo_apis.datasets.doors.computed.exports import build_export_link_door, build_exports_door
from dfo_apis.datasets.doors.computed.publish import build_publish_door, classify_publish_exception
from dfo_apis.datasets.doors.computed.recipe import build_recipe_door, classify_recipe_exception
from dfo_apis.datasets.doors.meta import build_meta_door, classify_meta_exception
from dfo_apis.datasets.doors.minting.definition import (
    build_definition_door,
    classify_definition_exception,
)
from dfo_apis.datasets.doors.minting.heads import build_heads_door
from dfo_apis.datasets.doors.minting.mint import build_mint_door
from dfo_apis.datasets.doors.minting.refresh import build_refresh_door, classify_refresh_exception
from dfo_apis.datasets.doors.minting.register import (
    RegistryBackpressure as RegistryBackpressure,  # Tests import this exception from this module.
)
from dfo_apis.datasets.doors.minting.register import (
    build_register_door,
    classify_register_exception,
)
from dfo_apis.datasets.doors.stored.description import build_description_door
from dfo_apis.datasets.doors.stored.files import build_files_door, classify_files_exception
from dfo_apis.datasets.doors.stored.observations import (
    build_observations_door,
    classify_observations_exception,
)
from dfo_apis.datasets.doors.stored.pin import build_pin_door, classify_pin_exception
from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.doors.stored.versions import build_versions_door
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import (
    classify_operation_store_exception,
)
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.web.doors import (
    DoorContribution,
    combine_classifiers,
)

# Classifiers depend only on exception types, so the module-level combination does not need any Surface.
# Store and operation-store exceptions span multiple doors and join the door classifiers here.
classify_datasets_exception = combine_classifiers(
    classify_meta_exception,
    classify_register_exception,
    classify_mint_exception,
    classify_definition_exception,
    classify_files_exception,
    classify_observations_exception,
    classify_pin_exception,
    classify_publish_exception,
    classify_recipe_exception,
    classify_refresh_exception,
    classify_analysis_exception,
    classify_store_exception,
    classify_operation_store_exception,
)


def datasets_doors(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    code_index: CodeIndex | None = None,
    running_analyses: RunningAnalyses | None = None,
    pin_allowed_principals: frozenset[str] | None = None,
    publish_allowed_principals: frozenset[str] | None = None,
) -> tuple[DoorContribution, ...]:
    """Every Datasets door over `deps`, in route order, as `datasets_surface` composes them.
    `dfo_data_tools.indexes.code_index` is the index every request reads, `None` for `get_index()` per request. The
    doors read the code index as they are built, so call this under a bound release."""
    return (
        build_meta_door(deps=deps, settings=settings, code_index=code_index),
        build_register_door(deps=deps),
        build_mint_door(deps=deps),
        build_heads_door(deps=deps),
        build_definition_door(deps=deps),
        build_refresh_door(deps=deps, settings=settings),
        build_analysis_door(
            deps=deps,
            running=running_analyses if running_analyses is not None else RunningAnalyses(),
        ),
        build_derived_door(deps=deps),
        build_derived_files_door(deps=deps),
        build_recipe_door(
            deps=deps, settings=settings, allowed_principals=publish_allowed_principals
        ),
        build_versions_door(deps=deps),
        build_snapshot_door(deps=deps),
        build_description_door(deps=deps),
        build_files_door(deps=deps),
        build_observations_door(deps=deps),
        build_pin_door(deps=deps, settings=settings, allowed_principals=pin_allowed_principals),
        build_publish_door(
            deps=deps, settings=settings, allowed_principals=publish_allowed_principals
        ),
        build_exports_door(deps=deps, settings=settings, allowed_principals=pin_allowed_principals),
        build_export_link_door(deps=deps),
    )
