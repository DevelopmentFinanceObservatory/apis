from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from dfo_apis.presentation.store.shares import MAX_SHARE_CARDS, MAX_SHARE_PAYLOAD_BYTES, ShareKind
from dfo_data_tools.assembler.core.write_token import request_digest

__all__ = [
    "MAX_ANSWER_PARTS",
    "MAX_LIVE_SHARE_DATA_CARDS",
    "MAX_SHARE_CARDS",
    "SearchAnswerBody",
    "SearchAnswerPart",
]


MAX_LIVE_SHARE_DATA_CARDS = 20
"""The most data cards, those that draw a frame, a live share holds. It matches the website's
`LIVE_SHARE_MAX_DATA_CARDS`, since each one's slot checks for newer data on read."""


_MAX_TITLE_LENGTH = 300


MAX_ANSWER_PARTS = 6
"""The most parts a v2 answer's share names, the most an answer has (the website's
`SEARCH_SHARE_MAX_PARTS`)."""


_MAX_ANSWER_TEXT_LENGTH = 500


# How many cards each kind takes, on create and on replace.
_KIND_CARDS: Mapping[str, tuple[int, int]] = {
    "card": (1, 1),
    "canvas": (0, MAX_SHARE_CARDS),
    "search": (0, 0),
    "conversation": (0, MAX_SHARE_CARDS),
}


def card_count_refusal(kind: str, count: int) -> str | None:
    """Why a share of `kind` cannot show `count` cards, or `None` when it can. The create
    body and a replace both ask it."""
    least, most = _KIND_CARDS[kind]
    if least <= count <= most:
        return None
    if most == 0:
        wanted = "no cards"
    elif least == most:
        wanted = f"exactly {least} card" + ("" if least == 1 else "s")
    else:
        wanted = f"{least} to {most} cards"
    return f"a {kind} share takes {wanted}, not {count}"


def _holds_non_finite(value: JsonValue) -> bool:
    """Whether `value` has a NaN or an infinite number anywhere."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_holds_non_finite(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_non_finite(item) for item in value.values())
    return False


class ShareCardBody(BaseModel):
    """One card revision a share shows."""

    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(description="the card's cmp_ id")
    revision: StrictInt = Field(ge=1, description="the card revision the slot shows")


class SearchAnswerPart(BaseModel):
    """One part of a v2 answer a search share stores."""

    model_config = ConfigDict(extra="forbid")

    part_index: StrictInt = Field(ge=0, description="the part's position in the answer")
    dataset: str = Field(
        pattern=r"^spec_[0-9a-f]{32}$",
        description="the identity version 2 dataset id the part answers with",
    )
    question: str | None = Field(
        default=None,
        max_length=_MAX_ANSWER_TEXT_LENGTH,
        description="the part's question, stored as its variable_text",
    )
    version: str | None = Field(
        default=None,
        pattern=r"^cv_[0-9a-f]{32}$",
        description="the version of the dataset the part was drawn from. A snapshot keeps it "
        "and needs one per part; a live share opens each dataset at its latest version and "
        "reads none",
    )


class SearchAnswerBody(BaseModel):
    """The v2 answer a search share stores, with its query and its parts. The door reads every
    dataset's definition and latest version and writes the share's payload from them."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1, max_length=_MAX_ANSWER_TEXT_LENGTH, description="the question asked"
    )
    parts: list[SearchAnswerPart] = Field(
        min_length=1,
        max_length=MAX_ANSWER_PARTS,
        description="the answer's parts; two parts may name the same dataset",
    )

    @field_validator("parts")
    @classmethod
    def _distinct_positions(cls, parts: list[SearchAnswerPart]) -> list[SearchAnswerPart]:
        if len({part.part_index for part in parts}) != len(parts):
            raise ValueError("two parts name the same part_index")
        return parts


class ShareCardsBody(BaseModel):
    """A replace's body: the cards the share's next revision shows, slot 1 first. The share's
    kind sets how many it takes, as on create, and several cards make a card share a canvas."""

    model_config = ConfigDict(extra="forbid")

    cards: list[ShareCardBody] = Field(
        max_length=MAX_SHARE_CARDS,
        description="the cards in slot order. Two entries may name the same revision. A card "
        "share takes one, and several make it a canvas share for good. A canvas share takes any "
        "number, a search share none",
    )


class CreateShareBody(BaseModel):
    """A create's body. `latest` has no default, because a live link and a fixed one answer
    different questions under a public URL."""

    model_config = ConfigDict(extra="forbid")

    cards: list[ShareCardBody] = Field(
        default_factory=list,
        max_length=MAX_SHARE_CARDS,
        description="the cards in slot order. Two entries may name the same revision. A card "
        "share takes exactly one, a canvas or conversation share any number, a search share none",
    )
    latest: StrictBool = Field(
        description="true for a live share that follows new data and takes replacements, "
        "false for a snapshot that keeps the versions its cards draw now, for good"
    )
    title: str | None = Field(
        default=None, min_length=1, max_length=_MAX_TITLE_LENGTH, description="the share's title"
    )
    kind: Literal["card", "canvas", "search", "conversation"] | None = Field(
        default=None,
        description="what the share publishes. Left out, one card makes a card share and "
        "several a canvas share. A card share takes exactly one card, so kind card with several "
        "is refused, except the exact retry of an earlier create stored with several. A replace "
        "giving a live card share several cards makes it a canvas share, which it stays. The "
        "website renders a canvas, search or conversation share "
        "from its payload, drawing a slotted card from its slot. A conversation share is a "
        "snapshot",
    )
    payload: JsonValue = Field(
        default=None,
        description="website-owned JSON stored with the share as given and read back on GET "
        "without what shows a withdrawn version, "
        f"at most {MAX_SHARE_PAYLOAD_BYTES} bytes as compact UTF-8, each number counted as "
        "a plain decimal",
    )
    write_token: str | None = Field(
        default=None,
        description='a shw_ token this client minted for the new share: "shw_" + '
        "secrets.token_urlsafe(16) or an equivalent CSPRNG, 22 url-safe base64 characters "
        "after the prefix. It becomes the share's write token and keys the create. A retry "
        "with the same write_token and body answers the first share, spending no allowance, "
        "and a different body with it is refused as request_invalid. Mint a new one for each "
        "create.",
    )

    @field_validator("payload")
    @classmethod
    def _finite(cls, payload: JsonValue) -> JsonValue:
        # Python's JSON parser reads NaN and Infinity, which JSON and Postgres's jsonb lack.
        if _holds_non_finite(payload):
            raise ValueError("the payload holds NaN or Infinity, which JSON cannot carry")
        return payload

    @model_validator(mode="after")
    def _snapshot_conversation(self) -> Self:
        if self.kind == "conversation" and self.latest:
            raise ValueError("a conversation share is a snapshot: send latest=false")
        return self

    @property
    def share_kind(self) -> ShareKind:
        """The kind the share is made as: `kind`, or with none a canvas for several cards and
        a card otherwise."""
        if self.kind is not None:
            return self.kind
        return "canvas" if len(self.cards) > 1 else "card"

    def card_count_refusal(self) -> str | None:
        """Why the share's kind cannot show these cards, or `None` when it can. The create
        asks after it answers an exact retry, so the retry of a card share stored with several
        cards answers that share."""
        return card_count_refusal(self.share_kind, len(self.cards))

    def request_digest(self) -> bytes:
        """The digest a client's write token keys: the body as sent, less the token, with its
        defaults filled. An absent `kind` enters as `card`, so the retry of a create that named
        no kind matches the digest its share was stored with, whatever kind it was made as.

        Raises:
            CreateRequestInvalid: The payload has a value RFC 8785 cannot represent.
        """
        body = self.model_dump(mode="json", exclude={"write_token"})
        # A body without an answer digests as `CreateShareBody`'s does.
        if "answer" in body and body["answer"] is None:
            del body["answer"]
        if body["kind"] is None:
            body["kind"] = "card"
        return request_digest(body, pointer="/payload")


class CreateAnswerShareBody(CreateShareBody):
    """A create's body on a door that stores shares of a v2 answer (`DFO_V2_ANSWER_SHARES`):
    `CreateShareBody` with `answer`."""

    answer: SearchAnswerBody | None = Field(
        default=None,
        description="a v2 answer to share, with kind search and no payload: the door reads "
        "each part's dataset definition, keeps the version each part names for a snapshot "
        "(latest=false), and writes the payload itself. A live share keeps nothing and opens "
        "each dataset at its latest version",
    )

    @model_validator(mode="after")
    def _answer_of_a_search(self) -> Self:
        if self.answer is not None and (self.kind != "search" or self.payload is not None):
            raise ValueError("an answer is shared as kind search with no payload")
        return self
