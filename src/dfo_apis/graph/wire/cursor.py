"""The opaque cursor of the paged Graph lists, bound by a digest to its walk.

The digest is not a signature: a client that forges one only reaches a position in a list it may
already read.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass
from datetime import date

from dfo_data_tools.platform.wire import json_text

_DIGEST_CHARS = 16

# Bump it when a relation's sort keys change, so an older cursor refuses and does not resume at a
# shifted position.
ORDER_REVISION = 2


class CursorInvalid(ValueError):
    """The cursor does not decode, or belongs to another walk."""


@dataclass(frozen=True, slots=True)
class Binding:
    """What a cursor is bound to. `projection` and `as_of` are `None` where the relation takes
    neither; `order` names the sort key (`code` or `dcid`). `listing` names the build a list was
    served from, and is `None` where a cursor outlives builds, which leaves the digest as it was
    without one."""

    node: str
    relation: str
    projection: str | None
    as_of: date | None
    order: str
    listing: str | None = None

    def digest(self) -> str:
        fields = [
            ORDER_REVISION,
            self.node,
            self.relation,
            self.projection,
            self.as_of.isoformat() if self.as_of is not None else None,
            self.order,
        ]
        if self.listing is not None:
            fields.append({"listing": self.listing})
        encoded = json.dumps(fields, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:_DIGEST_CHARS]


@dataclass(frozen=True, slots=True)
class Position:
    key: str
    dcid: str


def encode(binding: Binding, position: Position) -> str:
    payload = {"b": binding.digest(), "k": position.key, "d": position.dcid}
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(cursor: str, binding: Binding) -> Position:
    """Raises:
    CursorInvalid: `cursor` does not decode, or was issued for another binding.
    """
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        payload = json_text.loads(raw)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise CursorInvalid("the cursor does not decode") from None
    if not isinstance(payload, dict):
        raise CursorInvalid("the cursor does not decode")
    digest, key, dcid = payload.get("b"), payload.get("k"), payload.get("d")
    if not (isinstance(digest, str) and isinstance(key, str) and isinstance(dcid, str)):
        raise CursorInvalid("the cursor does not decode")
    if digest != binding.digest():
        raise CursorInvalid(
            "the cursor belongs to another node, relation, projection, as_of date, order, filter,"
            " listing or sort-key revision"
        )
    return Position(key=key, dcid=dcid)
