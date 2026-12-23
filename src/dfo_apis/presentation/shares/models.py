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

from dfo_apis.presentation.store.shares import MAX_SHARE_PAYLOAD_BYTES, ShareKind
from dfo_data_tools.assembler.core.write_token import request_digest

__all__ = [
    "MAX_LIVE_SHARE_DATA_CARDS",
    "MAX_SHARE_CARDS",
]


MAX_SHARE_CARDS = 24
"""The most cards one create or replace takes, and so the most slots a write adds."""


MAX_LIVE_SHARE_DATA_CARDS = 20
"""The most data cards, those that draw a frame, a live share holds. It matches the website's
`LIVE_SHARE_MAX_DATA_CARDS`, since each one's slot checks for newer data on read."""


_MAX_TITLE_LENGTH = 300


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
        description="website-owned JSON stored with the share as given and read back on GET, "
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
        if body["kind"] is None:
            body["kind"] = "card"
        return request_digest(body, pointer="/payload")
