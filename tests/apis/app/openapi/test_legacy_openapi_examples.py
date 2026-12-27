"""Conformance of the rollback wire contract."""

from __future__ import annotations

from typing import Any

from tests.apis.app.openapi.test_openapi_examples import (
    _NO_EXAMPLE_PARAMETERS,
    _body_examples,
    _example_parameters,
    _operations,
    _the_example,
)
from tests.apis.app.openapi.test_openapi_examples import (
    app as app,
)
from tests.apis.app.openapi.test_openapi_examples import (
    schema as schema,
)
from tests.apis.app.openapi.test_openapi_examples import (
    surfaces as surfaces,
)


def test_every_exemption_names_a_served_parameter(schema: dict[str, Any]):
    served = {
        (operation["operationId"], parameter["name"])
        for _, _, operation in _operations(schema)
        for parameter in _example_parameters(operation)
    }
    assert set(_NO_EXAMPLE_PARAMETERS) <= served


def _zero_ids(schema: dict[str, Any]) -> set[str]:
    """The all-zero ids the document's path and query parameter examples name, the ids of
    things no environment holds."""
    found: set[str] = set()
    for _, _, operation in _operations(schema):
        for parameter in _example_parameters(operation):
            if not parameter.get("examples"):
                continue
            value = _the_example(parameter["examples"])
            prefix, _, digits = str(value).partition("_")
            if prefix and digits and set(digits) == {"0"}:
                found.add(str(value))
    return found


def test_the_publish_example_writes_a_pair_the_recipe_put_names_and_no_404_example_does(
    schema: dict[str, Any],
):
    """A submitted publish example creates its pair, so the pair is its own: the 404 examples
    keep naming nothing, and the recipe PUT example names the frame the publish writes."""
    publish = schema["paths"]["/api/datasets/frames/publish"]["post"]
    body = _the_example(_body_examples(publish) or {})
    pair = (body["spec_id"], body["content_version"])
    put = schema["paths"]["/api/datasets/frames/{spec_id}/{content_version}/recipe"]["put"]
    put_path = {
        parameter["name"]: _the_example(parameter["examples"])
        for parameter in _example_parameters(put)
    }

    zero_ids = _zero_ids(schema)
    assert {"ops_" + "0" * 32, "ocv_" + "0" * 32} <= zero_ids
    assert not zero_ids & set(pair)
    assert (put_path["spec_id"], put_path["content_version"]) == pair
