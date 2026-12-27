"""Checks CORS when the legacy Search capabilities route fails unexpectedly."""

from __future__ import annotations

from fastapi.testclient import TestClient

from dfo_apis.app import create_app
from tests.apis.search.support._search_app import with_fake_search_deps


def test_deployed_app_carries_cors_headers_on_a_bare_exception_500(monkeypatch):
    """The same guarantee as `test_unclassified_error_response_carries_cors_headers`
    in `tests/data_tools/platform/web/test_classify_dispatch.py`, but through the actually-
    deployed composition (`dfo_apis.app.create_app`) rather than a dummy
    surface -- the real call site every other CORS test in this module
    covers for the happy and preflight paths. `FrozenJSON.respond` is
    patched to raise a plain `RuntimeError`, a type absent from
    `classify_search_exception`'s own recognized types and from Search's
    declared `exception_types`, so `GET /api/search/capabilities` takes the
    true bare-Exception path dispatched by `ServerErrorMiddleware`.
    """
    import dfo_data_tools.platform.web.static_response

    def _raise(*_args: object, **_kwargs: object):
        raise RuntimeError("boom")

    monkeypatch.setattr(dfo_data_tools.platform.web.static_response.FrozenJSON, "respond", _raise)
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://app.example.com")
    app = with_fake_search_deps(create_app())
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get("/api/search/capabilities", headers={"Origin": "https://app.example.com"})

    assert resp.status_code == 500
    assert resp.headers.get_list("access-control-allow-origin") == ["https://app.example.com"]


def test_deployed_app_with_no_cors_origins_configured_adds_no_cors_headers(monkeypatch):
    """`dfo_apis.app.create_app` passes `cors_origins=parse_cors_origins()`
    straight through to `dfo_data_tools.platform.web.app.create_app` -- an unset
    `DFO_CORS_ORIGINS` yields an empty list there, and an empty
    `cors_origins` must add no CORS headers at all, with no wildcard
    fallback, on the bare-Exception 500 path just as on any other. Same
    guarantee as `test_no_cors_origins_configured_adds_no_cors_headers_and_no_wildcard`
    in `tests/data_tools/platform/web/test_classify_dispatch.py`, but through the actually-
    deployed composition rather than a hand-built `Surface`. `FrozenJSON.respond`
    is patched to raise a plain `RuntimeError`, mirroring
    `test_deployed_app_carries_cors_headers_on_a_bare_exception_500` above, so
    `GET /api/search/capabilities` takes the same bare-Exception path.
    """
    monkeypatch.delenv("DFO_CORS_ORIGINS", raising=False)
    import dfo_data_tools.platform.web.static_response

    def _raise(*_args: object, **_kwargs: object):
        raise RuntimeError("boom")

    monkeypatch.setattr(dfo_data_tools.platform.web.static_response.FrozenJSON, "respond", _raise)
    app = with_fake_search_deps(create_app())
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get("/api/search/capabilities", headers={"Origin": "https://app.example.com"})

    assert resp.status_code == 500
    assert "access-control-allow-origin" not in resp.headers
