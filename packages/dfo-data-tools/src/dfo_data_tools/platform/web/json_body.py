"""Parse the JSON body of a route that declares a model, refusing text the store cannot
hold."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException

from dfo_data_tools.platform.wire.json_text import UnstorableTextError, loads


class _CheckedRequest(Request):
    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            self._json = loads(await self.body())
        return self._json


class CheckedBodyRoute(APIRoute):
    """A route whose JSON body, parsed by FastAPI for a declared model, is refused as a
    `RequestValidationError` naming the member that holds text the store cannot hold
    (`json_text.loads`)."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(_CheckedRequest(request.scope, request.receive))
            except HTTPException as exc:
                # FastAPI raises any error of `Request.json` but a syntax error as a bare 400.
                bad = exc.__cause__
                if not isinstance(bad, UnstorableTextError):
                    raise
                raise RequestValidationError(
                    [{"type": "string_unstorable", "loc": ("body", *bad.path), "msg": str(bad)}],
                    body=bad.value,
                ) from bad

        return handle


__all__ = ["CheckedBodyRoute"]
