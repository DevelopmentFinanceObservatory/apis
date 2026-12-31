"""Translate eval requests to the public v2 Search entry points."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.identity import BaseIdentity

_ENTRY_MEMBERS = frozenset({"entry_kind", "variable_text", "identity"})
"""The members of a case's entry that state its definition alone. A request setting any other
member asks a change of it."""


def described_identity(request: Mapping[str, Any]) -> BaseIdentity | None:
    """The identity of the dataset a dataset_resubmit case's `request` states
    (`runner.build_request`), else `None`: one identity entry with no member set besides its
    identity and text."""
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
    """The id of the dataset `request` states as stored (`described_identity`), else `None`:
    route 4 describes that definition for a `base` body. Any other dataset_resubmit request is
    a change, which route 5 answers."""
    from dfo_apis.search.models.spec.spec_id import identity_spec_id

    identity = described_identity(request)
    return None if identity is None else identity_spec_id(identity)


def route_4_body(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 4 body that asks what a case's `request` asks: `{"base"}` for a dataset
    it states as stored (`unchanged_base`), `None` for a change of one, else the body that states the request (`request_map.ask_body`, with `route` and `skip_cache`).

    Raises:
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
