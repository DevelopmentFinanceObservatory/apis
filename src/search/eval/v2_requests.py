"""Translate eval requests to the public v2 Search entry points."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.identity import BaseIdentity

_ENTRY_MEMBERS = frozenset({"entry_kind", "variable_text", "identity"})
"""An entry setting any other member asks for a change of the definition."""


def described_identity(request: Mapping[str, Any]) -> BaseIdentity | None:
    from pydantic import TypeAdapter

    from dfo_apis.search.models.terms.identity import WireIdentity

    asked = request["input"]
    entries = asked.get("entries") or []
    if asked["kind"] != "dataset_resubmit" or len(entries) != 1:
        return None
    (entry,) = entries
    if any(value for name, value in entry.items() if name not in _ENTRY_MEMBERS):
        return None
    if entry.get("entry_kind", "identity") != "identity":
        return None
    return TypeAdapter(WireIdentity).validate_python(entry["identity"])


def unchanged_base(request: Mapping[str, Any]) -> str | None:
    """None for a change, which route 5 answers."""
    from dfo_apis.search.models.spec.spec_id import identity_spec_id

    identity = described_identity(request)
    return None if identity is None else identity_spec_id(identity)


def route_4_body(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """Raises:
    NotAskable: no route 4 body states the request.
    """
    from dfo_apis.search.models.request import RawTextInput, ResolveRequest
    from dfo_apis.v2.answer.request_map import ask_body

    if request["input"]["kind"] == "dataset_resubmit":
        base = unchanged_base(request)
        return None if base is None else {"base": base}
    v1 = ResolveRequest.model_validate(request)
    body = ask_body(v1.input)
    if isinstance(v1.input, RawTextInput) and v1.input.studio_routing:
        body["route"] = True
    if v1.response_options is not None and v1.response_options.skip_cache:
        body["skip_cache"] = True
    return body


def check_native_routes(document: object) -> None:
    paths = document.get("paths") if isinstance(document, dict) else None
    if not isinstance(paths, dict):
        raise RuntimeError("Native eval could not read the public OpenAPI paths")
    for path, method in (("/v2/search/resolve", "post"), ("/v2/datasets/{id}", "get")):
        methods = paths.get(path)
        if not isinstance(methods, dict) or not isinstance(methods.get(method), dict):
            raise RuntimeError(f"Native eval requires {method.upper()} {path}")
