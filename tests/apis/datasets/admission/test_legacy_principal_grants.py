"""Grant admission for the rollback recipe and refresh HTTP routes."""

import pytest

from tests.apis.datasets.admission.test_principal_grants import (
    _call,
    _cases,
)
from tests.apis.datasets.admission.test_principal_grants import (
    app as app,
)

# The rollback routes, with their grants and refusal codes. The pin route
# admits every caller and reads the pin grant only to choose its budget (`test_pin_door`).
_LEGACY_ROUTES = (
    ("PUT", "/api/datasets/frames/ops_a/ocv_a/recipe", "publish", "publish_not_permitted"),
    ("GET", "/api/datasets/frames/ops_a/ocv_a/recipe", "publish", "publish_not_permitted"),
    ("GET", "/api/datasets/recipes/replays/rk_a", "publish", "publish_not_permitted"),
    ("POST", "/api/datasets/frames/refresh", "refresh", "refresh_not_permitted"),
)


@pytest.mark.parametrize(
    ("method", "path", "code", "grant", "principal"),
    _cases(_LEGACY_ROUTES),
    ids=[f"{m} {p} {g} as {s or 'none'}" for m, p, _c, g, s in _cases(_LEGACY_ROUTES)],
)
def test_a_principal_lacking_the_grant_is_refused_before_the_body_is_read(
    app, method: str, path: str, code: str, grant: str, principal: str | None
) -> None:
    status, body, reads = _call(app, method=method, path=path, principal=principal)

    assert (status, body["code"]) == (403, code)
    assert reads == 0


def test_the_table_names_every_gated_route(app) -> None:
    """A gated door gaining a route fails here until the table lists it."""
    gated_templates = {
        ("POST", "/api/datasets/frames/publish"),
        ("PUT", "/api/datasets/frames/{spec_id}/{content_version}/recipe"),
        ("GET", "/api/datasets/frames/{spec_id}/{content_version}/recipe"),
        ("GET", "/api/datasets/recipes/replays/{replay_key}"),
        ("POST", "/api/datasets/frames/refresh"),
    }
    markers = ("/recipe", "/replays/", "/frames/publish", "/frames/refresh")
    served = {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        if any(marker in path for marker in markers)
        for method in operations
    }
    assert served == gated_templates
    assert len(_LEGACY_ROUTES) + 1 == len(gated_templates)
