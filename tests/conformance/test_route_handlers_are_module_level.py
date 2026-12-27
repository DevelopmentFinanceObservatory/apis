"""The retained share importer has a module-level handler."""

from fastapi.routing import APIRoute

from dfo_apis.presentation.app import presentation_surface


def test_the_share_import_handler_is_a_module_level_function() -> None:
    surface = presentation_surface()
    (route,) = [
        route
        for route in surface.router.routes
        if isinstance(route, APIRoute)
        and route.path == "/api/presentation/shares/{share_id}/import"
        and route.methods == {"PUT"}
    ]
    assert "<locals>" not in route.endpoint.__qualname__
