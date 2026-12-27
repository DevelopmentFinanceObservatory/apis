"""Translate eval requests to the public v2 Search entry points."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_ENTRY_MEMBERS = frozenset({"entry_kind", "variable_text", "identity"})
"""The members of an identity entry that state the definition alone: a resubmit setting any
other member asks a change of it."""


def unchanged_base(request: Mapping[str, Any]) -> str | None:
    """The dataset id a dataset resubmit `request` posts back unchanged, else `None`: one
    identity entry with no member set besides its identity and text echo, so the definition
    route 4 describes for a `base` body is the one v1 resolves again. Any other resubmit is a
    change, which route 5 answers."""
    from dfo_apis.search.models.request import ResolveRequest, ResubmitIdentityEntry
    from dfo_apis.search.models.spec.spec_id import identity_spec_id

    v1 = ResolveRequest.model_validate(request)
    if v1.input.kind != "dataset_resubmit" or len(v1.input.entries) != 1:
        return None
    (entry,) = v1.input.entries
    if not isinstance(entry, ResubmitIdentityEntry):
        return None
    for name, info in ResubmitIdentityEntry.model_fields.items():
        if name not in _ENTRY_MEMBERS and getattr(entry, name) != info.get_default(
            call_default_factory=True
        ):
            return None
    return identity_spec_id(entry.identity)


def route_4_body(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 4 body that asks what the v1 `request` asks: `{"base"}` for a resubmit
    posted back unchanged (`unchanged_base`), `None` for any other resubmit, else the body
    that states the request (`request_map.ask_body`, with `route` and `skip_cache`).

    Raises:
        NotAskable: no route 4 body states the request.
    """
    from dfo_apis.search.models.request import RawTextInput, ResolveRequest
    from dfo_apis.v2.answer.request_map import ask_body

    v1 = ResolveRequest.model_validate(request)
    if v1.input.kind == "dataset_resubmit":
        base = unchanged_base(request)
        return None if base is None else {"base": base}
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
