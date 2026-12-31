from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.serving.reads.serve import MaterialisedDefinition
from dfo_data_tools.indexes.binding.catalogue import UnBlockedPlaces, UnReadFailure


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_a_failed_un_read_leaves_the_frame_for_a_later_run_and_a_refused_place_does_not(
    composite: bool, failed: bool
) -> None:
    record = UnBlockedPlaces()
    record.add(["country/XKX"])
    if failed:
        record.add_failure(UnReadFailure(variables=("v",), places=("country/KEN",), detail="503"))
    runs = (cast(Any, SimpleNamespace(un_blocked=record)),) if composite else None
    dependencies = SimpleNamespace(scope_unsettled=False)
    made = MaterialisedDefinition(
        result=cast(Any, SimpleNamespace(dependencies=dependencies)),
        un_blocked=None if composite else record,
        component_runs=runs,
    )

    assert made.unsettled is failed
