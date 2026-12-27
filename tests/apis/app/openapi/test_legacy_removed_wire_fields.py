"""The v1 OpenAPI document carries the current Search model fields."""

from tests.apis.app.openapi.test_removed_wire_fields import _assert_search_model_fields
from tests.apis.app.openapi.test_removed_wire_fields import documents as documents


def test_openapi_search_models_drop_their_removed_fields(documents):
    _assert_search_model_fields(documents["openapi"])
