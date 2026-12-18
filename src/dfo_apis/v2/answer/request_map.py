"""Map a route 4 body onto the engine's `ResolveRequest`, and an engine re-ask back onto a
route 4 body.

A `question` body is the raw-text door. A `parts` body is the parsed door, one v2 part to
one `ParsedPart`, field by field (`PART_FIELDS`), and its `context` to the `ParsedInput`
fields v1's parsed door reads the conversation from (`INPUT_FIELDS`). A `base` body names a
stored definition, which route 4 serves itself (`BaseRequest`).

`ask_body` is the inverse: a v1 re-ask, the one-part `ParsedInput` of a `NoDataOption` or
a raw-text query, becomes the body of `POST /v2/search/resolve` that asks the same
question. A re-ask the v2 part cannot state raises `NotAskable`, so no pin is dropped.

`skip_cache` maps through as given. Route 4 refuses it from a caller that is not first
party (`403 forbidden`) before the mapper runs.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PARTS,
    Operation,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.reading.words.role_text import party_for_text
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text

MAX_QUESTION_CHARS = 2000
"""The longest `question` a body may carry."""

PART_TEXT_SEPARATOR = "; "
"""What joins the part texts of a `parts` body into the answer's `question`."""

PART_FIELDS: Mapping[str, str] = {
    "variable_text": "text",
    "entities": "entities: one row per v1 entity (ENTITY_FIELDS)",
    "time_text": "time",
    "unit_text": "unit",
    "sources": "sources: text to text, ref to node, polarity exclude to exclude true",
    "source_text": "sources: folded by ParsedPart into one included mention with text",
    "provenance": "sources: folded by ParsedPart into one included mention with node",
    "source_code": "code",
    "operations": "steps: verb, phrase, over as given, target_year to period",
    "open_roles": "open_roles: provider to origin, recipient to destination (_AXIS_OF_ROLE)",
    "separate": "separate",
}
"""Every `ParsedPart` field and the v2 part member that carries it. Each maps both ways."""

ENTITY_FIELDS: Mapping[str, str] = {
    "text": "text",
    "name": "name",
    "dcid": "node",
    "members": "members",
    "role_text": (
        "role: from and its synonyms to provider, to and its synonyms to recipient, "
        "creditor and lender to creditor, debtor and borrower to debtor, none to place or "
        "no role; an unrecognised word has no v2 role and raises NotAskable"
    ),
}
"""Every `ParsedEntity` field and the v2 entity row member that carries it."""

INPUT_FIELDS: Mapping[str, str] = {
    "raw_query": "set from the part texts joined (question_text); echo only",
    "user_message": "context.user_message",
    "carried_entries": (
        "context.carried_entries, each entry as v1's scope Entry; an entry that omits its "
        "origin is stated as switched on the choice its body member names (`_carried`)"
    ),
}
"""The `ParsedInput` fields outside the parts, and the v2 member that carries each."""

_ROLE_TEXT: Mapping[str, str | None] = {
    "provider": "from",
    "recipient": "to",
    "creditor": "creditor",
    "debtor": "debtor",
    "place": None,
}
_ROLE_OF_AXIS: Mapping[RoleAxis, str] = {"origin": "provider", "destination": "recipient"}
_AXIS_OF_ROLE: Mapping[str, RoleAxis] = {role: axis for axis, role in _ROLE_OF_AXIS.items()}


@dataclass(frozen=True, slots=True)
class BaseRequest:
    """A body naming a stored definition, which asks for its full part. Route 4 serves it
    without the parsed or raw-text door."""

    base: str
    skip_cache: bool


class RequestInvalid(ValueError):
    """A body the engine's request models refuse, as `400 request_invalid` at `pointer`."""

    def __init__(self, detail: str, *, pointer: str) -> None:
        super().__init__(detail)
        self.pointer = pointer


class NotAskable(ValueError):
    """A v1 re-ask that a route 4 body cannot state without dropping a pin."""


def to_resolve_request(body: Mapping[str, Any]) -> ResolveRequest | BaseRequest:
    """The engine request a route 4 `body` asks, or a `BaseRequest` for a `base` body.

    `body` has passed the contract's `AnswerRequest` schema. Every request sets
    `include_observations`, which the answer's previews read, and `include_skills`, which
    its `guides` read.

    Raises:
        RequestInvalid: the body breaks a bound of the engine's request models that the
            schema does not state, such as an entity text past 128 characters.
    """
    skip_cache = bool(body.get("skip_cache", False))
    if "base" in body:
        return BaseRequest(base=body["base"], skip_cache=skip_cache)
    options = ResolveOptions(include_observations=True, include_skills=True, skip_cache=skip_cache)
    if "question" in body:
        question = body["question"]
        if len(question) > MAX_QUESTION_CHARS:
            raise RequestInvalid(
                f"a question holds at most {MAX_QUESTION_CHARS} characters", pointer="/question"
            )
        raw = _validated(
            RawTextInput,
            {"query": question, "studio_routing": bool(body.get("route", False))},
            pointer="/question",
        )
        return ResolveRequest(input=raw, response_options=options)
    parts = body["parts"]
    if len(parts) > PARSED_MAX_PARTS:
        raise RequestInvalid(f"a request holds at most {PARSED_MAX_PARTS} parts", pointer="/parts")
    context = dict(body.get("context", {}))
    if "carried_entries" in context:
        context["carried_entries"] = [
            _carried(entry, index=i) for i, entry in enumerate(context["carried_entries"])
        ]
    data = {
        "parts": [_parsed_part(part, pointer=f"/parts/{i}") for i, part in enumerate(parts)],
        "raw_query": question_text(parts),
        **context,
    }
    parsed = _validated(ParsedInput, data, pointer="/context")
    return ResolveRequest(input=parsed, response_options=options)


def _carried(entry: Mapping[str, Any], *, index: int) -> Mapping[str, Any]:
    """The v1 scope `Entry` of the route 4 `CarriedEntry` `entry`, `context.carried_entries`'s
    `index`th. v1's `Entry` states an origin, which route 4's `CarriedEntry` may omit, and
    compile weighs a `CarriedEntry` by its axis, option and concept alone. An entry that
    omits it is stated as switched on the choice its body member names."""
    if "origin" in entry:
        return entry
    return {**entry, "origin": {"kind": "choice", "choice_id": f"/context/carried_entries/{index}"}}


def question_text(parts: Sequence[Mapping[str, Any]]) -> str:
    """The question a `parts` body asks, as the answer states it, the part texts joined."""
    return PART_TEXT_SEPARATOR.join(part["text"] for part in parts)


def ask_body(request: ParsedInput | RawTextInput) -> dict[str, Any]:
    """The route 4 body that asks `request`, a v1 re-ask.

    Raises:
        NotAskable: the re-ask states something no v2 member states (`ENTITY_FIELDS`).
    """
    if isinstance(request, RawTextInput):
        return {"question": request.query}
    body: dict[str, Any] = {"parts": [_v2_part(part) for part in request.parts]}
    context = request.model_dump(
        mode="json", include={"user_message", "carried_entries"}, exclude_none=True
    )
    if context:
        body["context"] = context
    return body


def _validated[M: (RawTextInput, ParsedPart, ParsedInput)](
    model: type[M], data: Mapping[str, Any], *, pointer: str
) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        steps = (_BODY_MEMBER.get(step, step) for step in error["loc"])
        location = "".join(f"/{step}" for step in steps if step is not None)
        raise RequestInvalid(error["msg"], pointer=f"{pointer}{location}") from exc


_BODY_MEMBER: Mapping[str | int, str | None] = {
    "variable_text": "text",
    "operations": "steps",
    "target_year": "period",
    "time_text": "time",
    "unit_text": "unit",
    "source_code": "code",
    "dcid": "node",
    "ref": "node",
    "role_text": "role",
    "query": None,
}
"""The body member each engine field a refusal locates is stated by (`PART_FIELDS`,
`ENTITY_FIELDS`), so the pointer names the member the caller sent. `None` marks the field the
pointer already names, a question's `query`."""


def _parsed_part(part: Mapping[str, Any], *, pointer: str) -> ParsedPart:
    """The `ParsedPart` a v2 part states (`PART_FIELDS`)."""
    data: dict[str, Any] = {"variable_text": part["text"]}
    if part.get("separate"):
        data["separate"] = True
    if (open_roles := part.get("open_roles")) is not None:
        data["open_roles"] = [_AXIS_OF_ROLE[role] for role in open_roles]
    if (entities := part.get("entities")) is not None:
        data["entities"] = [_parsed_entity(row) for row in entities]
    if (time := part.get("time")) is not None:
        data["time_text"] = time
    if (unit := part.get("unit")) is not None:
        data["unit_text"] = unit
    if (sources := part.get("sources")) is not None:
        data["sources"] = [_source_mention(row) for row in sources]
    if (code := part.get("code")) is not None:
        data["source_code"] = code
    if (steps := part.get("steps")) is not None:
        data["operations"] = [_operation(step) for step in steps]
    return _validated(ParsedPart, data, pointer=pointer)


def _parsed_entity(row: Mapping[str, Any]) -> dict[str, Any]:
    entity: dict[str, Any] = {"text": row["text"]}
    if (node := row.get("node")) is not None:
        entity["dcid"] = node
    if (name := row.get("name")) is not None:
        entity["name"] = name
    if (role_text := _ROLE_TEXT.get(row.get("role", "place"))) is not None:
        entity["role_text"] = role_text
    if row.get("members"):
        entity["members"] = True
    return entity


def _source_mention(row: Mapping[str, Any]) -> dict[str, Any]:
    mention: dict[str, Any] = {"polarity": "exclude" if row.get("exclude") else "include"}
    if (text := row.get("text")) is not None:
        mention["text"] = text
    if (node := row.get("node")) is not None:
        mention["ref"] = node
    return mention


def _operation(step: Mapping[str, Any]) -> dict[str, Any]:
    operation: dict[str, Any] = {"verb": step["verb"], "phrase": step["phrase"]}
    if (over := step.get("over")) is not None:
        operation["over"] = over
    if (period := step.get("period")) is not None:
        operation["target_year"] = period
    return operation


def _v2_part(part: ParsedPart) -> dict[str, Any]:
    """The v2 part that states `part` (`PART_FIELDS`), the inverse of `_parsed_part`."""
    body: dict[str, Any] = {"text": part.variable_text}
    if part.separate:
        body["separate"] = True
    if part.open_roles:
        body["open_roles"] = [_v2_open_role(word) for word in part.open_roles]
    if part.entities:
        body["entities"] = [_v2_entity(entity) for entity in part.entities]
    if part.time_text is not None:
        body["time"] = part.time_text
    if part.unit_text is not None:
        body["unit"] = part.unit_text
    if part.sources:
        body["sources"] = [_v2_source(mention) for mention in part.sources]
    if part.source_code is not None:
        body["code"] = part.source_code
    if part.operations:
        body["steps"] = [_v2_step(operation) for operation in part.operations]
    return body


def _v2_entity(entity: ParsedEntity) -> dict[str, Any]:
    row: dict[str, Any] = {"text": entity.text}
    if entity.dcid is not None:
        row["node"] = entity.dcid
    if entity.name is not None:
        row["name"] = entity.name
    if entity.role_text is not None:
        row["role"] = _v2_role(entity.role_text)
    if entity.members:
        row["members"] = True
    return row


def _v2_role(role_text: str) -> str:
    """The v2 role a v1 role word states: a debt party as itself, since the engine reads no
    contradiction from the wording for it (`role_text.contradicts`), else its flow axis."""
    axis = role_axis_for_text(role_text)
    if axis is None:
        raise NotAskable(f"the role word {role_text!r} names no flow axis")
    if (party := party_for_text(role_text)) in ("creditor", "debtor"):
        return party
    return _ROLE_OF_AXIS[axis]


def _v2_open_role(word: str) -> str:
    """The v2 open role a v1 open-role word states: the role of its flow axis, so `creditor`
    and `donor` are `provider`.

    Raises:
        NotAskable: `word` names no flow axis.
    """
    if (axis := role_axis_for_text(word)) is None:
        raise NotAskable(f"the open role {word!r} names no flow axis")
    return _ROLE_OF_AXIS[axis]


def _v2_source(mention: SourceMention) -> dict[str, Any]:
    row: dict[str, Any] = {}
    if mention.text is not None:
        row["text"] = mention.text
    if mention.ref is not None:
        row["node"] = mention.ref
    if mention.polarity == "exclude":
        row["exclude"] = True
    return row


def _v2_step(operation: Operation) -> dict[str, Any]:
    step: dict[str, Any] = {"verb": operation.verb, "phrase": operation.phrase}
    if operation.over is not None:
        step["over"] = operation.over
    if operation.target_year is not None:
        step["period"] = operation.target_year
    return step


__all__ = [
    "ENTITY_FIELDS",
    "INPUT_FIELDS",
    "MAX_QUESTION_CHARS",
    "PART_FIELDS",
    "PART_TEXT_SEPARATOR",
    "BaseRequest",
    "NotAskable",
    "RequestInvalid",
    "ask_body",
    "question_text",
    "to_resolve_request",
]
