"""Check the v1 classifiers against the v2 code table while both APIs ship."""

from dfo_apis.contract import document
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.definition_inventory import ROUTE_EXCEPTION_EXEMPLARS
from dfo_apis.datasets.execution.mint_inventory import MINT_EXCEPTION_EXEMPLARS
from dfo_apis.v2.codes import RETIRED_BUILD_CODES, V1_TO_V2, stored_problem
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from tests.apis.v2.test_codes import RETIRED_V1_CODES


def _build_path_codes() -> set[str]:
    codes: set[str] = set()
    exemplars = (*MINT_EXCEPTION_EXEMPLARS, *ROUTE_EXCEPTION_EXEMPLARS["datasets.definition"])
    with bound_registry_endpoint("datasets.mint"):
        for exc in exemplars:
            spec = classify_definition_exception(exc)
            if spec is not None:
                codes.add(spec.code)
    return codes


def test_every_code_the_build_path_classifies_has_a_fate_in_the_table() -> None:
    assert _build_path_codes() - V1_TO_V2.keys() - RETIRED_V1_CODES == set()
    assert _build_path_codes() & RETIRED_V1_CODES == RETIRED_BUILD_CODES.keys()


def test_v2_lists_the_refusals_of_the_v1_build_classifier() -> None:
    answered = {stored_problem({"code": code}).code for code in _build_path_codes()}
    listed = document()["paths"]["/v2/datasets/{id}/versions"]["post"]["x-problem-codes"]
    assert answered <= set(listed)
