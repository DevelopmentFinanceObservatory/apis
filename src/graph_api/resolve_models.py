"""Request and response models for `POST /api/graph/resolve`.

`results` is index-aligned with `texts`, and every result has one shape whatever its status.
The four statuses are outcomes in HTTP 200 responses: `resolved` names one entity, `ambiguous`
lists the candidates the text names, `not_found` means no candidate of the requested kinds
matched, and `not_held` means the resolver named a real entity this graph holds no node for.
Infrastructure failures raise refusals.

A group or a region resolves like any entity, with its kind (`group`, `continent` or
`subregion`), the projection its count follows, `member_count` and a `members` link to the
node route's list. `expand: ["members"]` puts the members inline in place of the link.
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from dfo_platform.wire import ResponseModel
from entity_resolution import DEFAULT_KINDS, EntityKind, MatchedAs, Reading
from entity_resolution.membership import Projection
from graph_api.kinds import Kind
from graph_api.refs import NodeRef

RESOLVE_TEXT_MAX_LENGTH = 200
"""The most characters one resolve text holds once stripped."""
_MAX_TEXTS = 25

MAX_INLINE_MEMBERS = 256
"""The most members `expand: ["members"]` puts inline in one result."""

_ResolveText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=RESOLVE_TEXT_MAX_LENGTH)
]

RESOLVE_KINDS: tuple[EntityKind, ...] = get_args(EntityKind)
"""The kinds a request may name: the resolver's kinds, a subset of `graph_api.kinds.KINDS`."""

DEFAULT_RESOLVE_KINDS: tuple[EntityKind, ...] = tuple(
    k for k in RESOLVE_KINDS if k in DEFAULT_KINDS
)
"""The kinds a request that names none admits: every place and organisation kind and `group`."""

Status = Literal["resolved", "ambiguous", "not_found", "not_held"]


class ResolveRequest(BaseModel):
    """The texts to resolve as one batch, and how to read them. `kinds` admits only candidates
    of those kinds; `code` searches the code index's labels and synonyms, and `code_system`
    narrows that search to one system. Naming `code_system` without `code` in `kinds` is refused
    with `400` at `/code_system`."""

    model_config = ConfigDict(extra="forbid", title="GraphResolveRequest")

    texts: list[_ResolveText] = Field(
        min_length=1,
        max_length=_MAX_TEXTS,
        description="the names, codes or phrases to resolve, 1 to 25, each 1 to 200 characters once stripped of surrounding whitespace",
    )
    kinds: list[EntityKind] = Field(
        default=list(DEFAULT_RESOLVE_KINDS),
        min_length=1,
        description="the kinds of entity to admit, from `country`, `continent`, `subregion`, `continental_union`, `place_other`, `organisation`, `aggregate`, `group`, `code` and `other`. Left out, every kind but `code` and `other` is admitted. Add `code` to search the code index",
    )
    code_system: str | None = Field(
        default=None,
        min_length=1,
        max_length=RESOLVE_TEXT_MAX_LENGTH,
        description="the dcid of one code system, such as `CRSPurposeCodeEnum`, to which a `code` search is narrowed. It needs `code` in `kinds`, and every system is searched when left out",
    )
    expand: list[Literal["members"]] = Field(
        default=[],
        description="`[\"members\"]` to put a group's or region's members inline in place of the link to the members list. Nothing is expanded when left out",
    )

    @field_validator("code_system")
    @classmethod
    def _code_system_needs_code(cls, value: str | None, info: ValidationInfo) -> str | None:
        # `kinds` is absent from `info.data` when it failed its own validation, which already
        # reports the request; this check then stays silent.
        kinds = info.data.get("kinds")
        if value is not None and kinds is not None and "code" not in kinds:
            raise ValueError("code_system narrows the code kind, which kinds does not include")
        return value


class Matched(ResponseModel):
    """What the input matched, and whether it is the entity's name, an alias, or a code.

    `text` is the input as written for resolvekit and fallback matches, and the listed label
    or synonym for code matches. A fallback match on a folded spelling still carries the
    input as written. It matches a listed name once dashes, whitespace, soft hyphens, and
    apostrophes are folded. A phrase naming a group's members ("EU countries") matches as
    `alias`."""

    model_config = ConfigDict(
        title="GraphResolveMatched", validate_by_name=True, serialize_by_alias=True
    )

    text: str = Field(description="the listed name, alias or code the input matched")
    as_: MatchedAs = Field(
        alias="as",
        description="whether the matched text is the entity's `name`, an `alias` or a `code`",
    )


class EntityRef(ResponseModel):
    """A reference with its kind. `kind` is `null` only for a `not_held` entity, which the
    graph holds no node to classify."""

    model_config = ConfigDict(title="GraphResolveEntity")

    ref: str = Field(description="the entity's dcid")
    label: str = Field(description="the entity's name")
    kind: Kind | None = Field(
        description="the entity's kind, null for a `not_held` entity, which the graph holds no node to classify"
    )


class ResolveResult(ResponseModel):
    """One text's outcome. `input` echoes the text; fields a status does not use are `null`.

    - `resolved`: `entity`, `matched` and `reading`. A group or region adds `projection`,
      `member_count` and `members`: the list route's link, or the members inline (at most
      256) when the request expanded them. The three are `null` for a region the membership
      policy does not hold. `near_matches` lists up to 3 other places or organisations of the
      requested kinds that share the name ("Georgia" resolves to the country, with the US
      state `geoId/13` here), else `null`. When `kinds` removed the first match, a node of a
      requested kind sharing the name resolves in its place and `near_matches` lists the
      removed match ("Georgia" with `kinds: ["place_other"]` resolves to `geoId/13`, with
      the country here).
    - `ambiguous`: `candidates`, in the resolver's order. When `kinds` removed the first
      match and up to 3 nodes of a requested kind share the name, `near_matches` lists the
      removed match, else `null`.
    - `not_found`: `near_matches`, hints for a person; a program should pick none by id.
    - `not_held`: `entity`, the id the resolver named, which does not open on the node route.

    `reading` is `members` when the text names a group's members ("EU countries"), else
    `entity`.
    """

    model_config = ConfigDict(title="GraphResolveResult")

    input: str = Field(description="the text as sent, stripped of surrounding whitespace")
    status: Status = Field(
        description="`resolved` for one entity, `ambiguous` for several candidates, `not_found` when no candidate of the requested kinds matched, `not_held` for an entity the graph holds no node for"
    )
    entity: EntityRef | None = Field(
        default=None,
        description="the entity for `resolved`, the id the resolver named for `not_held`, null otherwise",
    )
    matched: Matched | None = Field(
        default=None, description="the listed text the input matched, null unless `resolved`"
    )
    reading: Reading | None = Field(
        default=None,
        description='`members` when the text names a group\'s members, such as "EU countries", else `entity`, null unless `resolved`',
    )
    projection: Projection | None = Field(
        default=None,
        description="the cut of members `member_count` counts, for a group or region, null otherwise",
    )
    member_count: int | None = Field(
        default=None,
        description="how many members the group or region has under `projection`, null for anything else and for a region the membership policy does not hold",
    )
    members: str | list[NodeRef] | None = Field(
        default=None,
        description='the path of the members list, or the members themselves (at most 256) when the request sent `expand: ["members"]`, null for anything else',
    )
    candidates: list[EntityRef] | None = Field(
        default=None,
        description="the entities the text could mean, in the resolver's order, null unless `ambiguous`",
    )
    near_matches: list[EntityRef] | None = Field(
        default=None,
        description="up to 3 other entities of the requested kinds that share the name, or hints for a person when `not_found`, null when there are none",
    )


class ResolveResponse(ResponseModel):
    """`results` is index-aligned with the request's `texts`."""

    model_config = ConfigDict(title="GraphResolveResponse")

    results: list[ResolveResult] = Field(
        description="one result per text, in the order of the request's `texts`"
    )
