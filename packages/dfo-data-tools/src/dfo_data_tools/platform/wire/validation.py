"""Map request validation errors to problem details with body-aware JSON Pointers."""

from __future__ import annotations

import contextvars
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, LiteralString

from pydantic import BaseModel, Discriminator, Tag
from pydantic.fields import FieldInfo
from pydantic_core import PydanticCustomError

from dfo_data_tools.platform.wire.named import MAX_VALUE_CHARS, cut
from dfo_data_tools.platform.wire.problem import Alternative, ProblemIssue, ProblemSpec

if TYPE_CHECKING:
    from fastapi.exceptions import RequestValidationError


request_body_model: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "dfo_request_body_model", default=None
)
"""The body model a validation error is being classified against.

A context variable, because FastAPI's exception handlers run outside the endpoint and have no model
argument. A `BodyParams` picks the parameter when `loc` names one.
"""


def set_request_body_model(model: Any) -> contextvars.Token[Any]:
    return request_body_model.set(model)


def reset_request_body_model(token: contextvars.Token[Any]) -> None:
    request_body_model.reset(token)


def walkable_body_annotation(state: Any) -> bool:
    if state is None:
        return False
    annotation = _state_annotation(state)
    if annotation is Any:
        return False
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return True
    origin = typing.get_origin(annotation)
    if origin is list:
        args = typing.get_args(annotation)
        return bool(args) and walkable_body_annotation(args[0])
    if origin in (types.UnionType, typing.Union):
        members = [a for a in typing.get_args(annotation) if a is not type(None)]
        return bool(members) and all(walkable_body_annotation(a) for a in members)
    if origin is Annotated:
        return walkable_body_annotation(typing.get_args(annotation)[0])
    return False


def _unwrap_annotation(annotation: Any) -> Any:
    """Keeps dict and list wrappers and multi-member unions, whose metadata `_annotation_step`
    reads.
    """
    current = annotation
    while True:
        if typing.get_origin(current) is Annotated:
            current = typing.get_args(current)[0]
            continue
        if typing.get_origin(current) in (types.UnionType, typing.Union):
            args = tuple(a for a in typing.get_args(current) if a is not type(None))
        else:
            break
        if len(args) != 1:
            break
        current = args[0]
    return current


def _strip_optional(annotation: Any) -> Any:
    """Leaves other layers in place, such as `Annotated` with a `Discriminator`."""
    current = annotation
    while True:
        if typing.get_origin(current) not in (types.UnionType, typing.Union):
            return current
        args = tuple(a for a in typing.get_args(current) if a is not type(None))
        if len(args) != 1:
            return current
        current = args[0]


def _arm_tag(arm: Any) -> str | None:
    if typing.get_origin(arm) is Annotated:
        for meta in typing.get_args(arm)[1:]:
            if isinstance(meta, Tag):
                return meta.tag
    return None


def _state_annotation(state: Any) -> Any:
    return state.annotation if isinstance(state, FieldInfo) else state


def _state_discriminator(state: Any) -> Any:
    return state.discriminator if isinstance(state, FieldInfo) else None


def _literal_values(model: Any, field_name: str) -> tuple[Any, ...]:
    fields = getattr(model, "model_fields", None)
    if not isinstance(fields, dict) or field_name not in fields:
        return ()
    annotation = _unwrap_annotation(fields[field_name].annotation)
    if typing.get_origin(annotation) is not typing.Literal:
        return ()
    return typing.get_args(annotation)


def _discriminated_arms(annotation: Any, hoisted: Any) -> tuple[Any, tuple[Any, ...]] | None:
    raw = _strip_optional(annotation)
    if typing.get_origin(raw) is dict:
        args = typing.get_args(raw)
        if len(args) == 2:
            raw = args[1]
    if typing.get_origin(raw) is Annotated:
        members = typing.get_args(raw)
        metadata = next(
            (m for m in members[1:] if isinstance(m, (Discriminator, FieldInfo))),
            None,
        )
        discriminator = metadata.discriminator if isinstance(metadata, FieldInfo) else metadata
        inner = _unwrap_annotation(members[0])
    else:
        discriminator = hoisted
        inner = _unwrap_annotation(raw)
    if typing.get_origin(inner) not in (types.UnionType, typing.Union):
        return None
    arms = typing.get_args(inner)
    # A FastAPI body `FieldInfo` keeps arm `Tag` metadata and drops the enclosing `Discriminator`.
    if not isinstance(discriminator, (str, Discriminator)) and not any(
        _arm_tag(arm) is not None for arm in arms
    ):
        return None
    return discriminator, arms


def _union_tag(state: Any, seg: Any) -> tuple[str, Any] | None:
    """Pydantic inserts `Literal` or callable `Tag` values into `loc`."""
    resolved = _discriminated_arms(_state_annotation(state), _state_discriminator(state))
    if resolved is None:
        return None
    discriminator, arms = resolved
    for arm in arms:
        model = _unwrap_annotation(arm)
        if isinstance(discriminator, str):
            if seg in _literal_values(model, discriminator):
                return str(seg), model
            continue
        tag = _arm_tag(arm)
        if tag is not None and tag == seg:
            return tag, model
    return None


def error_field_loc(error: dict[str, Any]) -> list[str]:
    return [str(p) for p in error.get("loc", ()) if p != "body"]


def pointer_segment(segment: object) -> str:
    return str(segment).replace("~", "~0").replace("/", "~1")


def _resolves_at(node: object, seg: object) -> bool:
    if isinstance(node, dict):
        return seg in node
    if isinstance(node, list) and isinstance(seg, int):
        return 0 <= seg < len(node)
    return False


@dataclass(frozen=True)
class BodyParams:
    """Embedded or multiple bodies put the parameter name first in `loc`. A single unembedded body
    starts at its field and uses `fallback`.
    """

    by_name: Mapping[str, Any]
    embedded: bool
    fallback: Any = None


def _annotation_step(state: Any, seg: object) -> tuple[bool, Any]:
    """`known=False` ends annotation tracking."""
    unwrapped = _unwrap_annotation(_state_annotation(state))
    if isinstance(unwrapped, type) and issubclass(unwrapped, BaseModel):
        fields = unwrapped.model_fields
        if isinstance(seg, str) and seg in fields:
            return True, fields[seg]
        return False, None
    origin = typing.get_origin(unwrapped)
    if origin is dict and isinstance(seg, str):
        args = typing.get_args(unwrapped)
        return (True, args[1]) if len(args) == 2 else (False, None)
    if origin is list and isinstance(seg, int):
        args = typing.get_args(unwrapped)
        return (True, args[0]) if args else (False, None)
    return False, None


def pointer_for_error(
    exc: RequestValidationError,
    error: dict[str, Any],
    *,
    model: type[BaseModel] | Any | None = None,
) -> str | None:
    """JSON Pointer for a body error, or `None` when no faithful pointer exists.

    Pydantic inserts union tags into `loc`, which have no segment in the body. A key longer than
    `MAX_VALUE_CHARS` ends the pointer at its object. Without a model, a tag matching a real key may
    give a pointer one level too deep.
    """
    loc = error.get("loc", ())
    if not loc or loc[0] != "body":
        return None
    body = exc.body
    if not isinstance(body, (dict, list)):
        return None

    segments = loc[1:]
    if not segments:
        return None

    bound = model if model is not None else request_body_model.get()
    state: Any = bound
    tracking = bound is not None

    kept: list[str] = []
    current: object = body
    last = len(segments) - 1
    for i, seg in enumerate(segments):
        if isinstance(seg, str) and len(seg) > MAX_VALUE_CHARS:
            break
        consumed = False
        if isinstance(state, BodyParams):
            if state.embedded:
                state = state.by_name.get(seg) if isinstance(seg, str) else None
                consumed = state is not None
            else:
                state = state.fallback
            tracking = state is not None
        tag_match = _union_tag(state, seg) if tracking and not consumed else None
        if i != last and tag_match is not None:
            doubled = _resolves_at(current, segments[i + 1])
            if doubled or not _resolves_at(current, seg):
                state = tag_match[1]
                continue
        resolved = _resolves_at(current, seg)
        if resolved:
            current = current[seg]
        if tracking and not consumed:
            known, next_state = _annotation_step(state, seg)
            tracking = known
            state = next_state if known else None
        if resolved or (i == last and error.get("type") == "missing"):
            kept.append(pointer_segment(seg))
    return "/" + "/".join(kept) if kept else None


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "array"
    return "object"


def _error_detail(error: dict[str, Any]) -> str | None:
    """`union_tag_invalid` is the one pydantic message that quotes input, so a posted tag is cut
    short or named by type.
    """
    message = error.get("msg")
    ctx = error.get("ctx") or {}
    tag = ctx.get("tag")
    if error.get("type") != "union_tag_invalid" or not isinstance(tag, str) or not message:
        return message
    posted = error.get("input")
    name = str(ctx.get("discriminator", "")).strip("'")
    if isinstance(posted, dict) and name in posted and not isinstance(posted[name], str):
        return message.replace(f"'{tag}'", f"of JSON type {_json_type(posted[name])}", 1)
    return message.replace(tag, cut(tag), 1)


_ALTERNATIVES_CTX = "alternatives"
_AXIS_CTX = "axis"
_DETAIL_CTX = "detail"


def refusal_with_alternatives(
    error_type: LiteralString, detail: str, *, alternatives: list[str], axis: str | None = None
) -> PydanticCustomError:
    """A validator error that `validation_problem` maps to one issue listing `alternatives`."""
    context: dict[str, object] = {_ALTERNATIVES_CTX: alternatives}
    if axis is not None:
        context[_AXIS_CTX] = axis
    # The detail goes last, so a `{...}` the caller posted in it is never substituted.
    context[_DETAIL_CTX] = detail
    return PydanticCustomError(error_type, "{detail}", context)


def _alternatives_issue(error: dict[str, Any], pointer: str | None) -> ProblemIssue | None:
    ctx = error.get("ctx") or {}
    alternatives = ctx.get(_ALTERNATIVES_CTX)
    if not isinstance(alternatives, list):
        return None
    return ProblemIssue(
        pointer=pointer,
        axis=ctx.get(_AXIS_CTX),
        alternatives=[Alternative(ref=ref, label=ref) for ref in alternatives],
        truncated=False,
    )


def validation_problem(
    exc: RequestValidationError, *, model: type[BaseModel] | Any | None = None
) -> ProblemSpec:
    """A first `refusal_with_alternatives` error adds an issue. A top-level `schema_version` error
    maps to `unsupported_schema_version` (422).
    """
    errors = exc.errors()
    pointer: str | None = None
    code = "request_invalid"
    status = 400
    detail: str | None = None
    issues: list[ProblemIssue] | None = None
    if errors:
        pointer = pointer_for_error(exc, errors[0], model=model)
        detail = _error_detail(errors[0])
        issue = _alternatives_issue(errors[0], pointer)
        issues = [issue] if issue is not None else None

    version_error = next(
        (e for e in errors if error_field_loc(e) == ["schema_version"]),
        None,
    )
    if version_error is not None:
        code = "unsupported_schema_version"
        status = 422
        pointer = pointer_for_error(exc, version_error, model=model)
        detail = None
        issues = None

    return ProblemSpec(
        status=status,
        code=code,
        detail=detail,
        pointer=pointer,
        issues=issues,
        retryable=False,
    )
