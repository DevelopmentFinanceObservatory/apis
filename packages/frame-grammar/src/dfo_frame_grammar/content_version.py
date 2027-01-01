"""`content_version` minting and recompute, and `FrameTrace`, per
`contract/docs/frame-grammar-v1.md`.

A `content_version` hashes the frame's digest alone. Lineage and request fields never move it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from dfo_spec_kit.identity import canonicalize

from dfo_frame_grammar.frame import (
    Frame,
    stream_canonical_frame_bytes,
)

__all__ = [
    "ContentVersionError",
    "FrameTrace",
    "frame_sha256",
    "mint_content_version",
    "recompute_content_version",
    "stream_frame_sha256",
]

# The domain separator of the preimage. `cv1`, which also hashed lineage, is retired.
IDENTITY_VERSION = "cv2"

_FRAME_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ContentVersionError(ValueError):
    """`category` is `invalid_digest`, stable so callers can match on it."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


def _build_preimage(*, frame_sha256: str) -> dict[str, object]:
    if not isinstance(frame_sha256, str) or not _FRAME_SHA256_RE.fullmatch(
        frame_sha256
    ):
        raise ContentVersionError(
            "invalid_digest",
            f"frame_sha256 must be 64 lowercase hex characters, got {frame_sha256!r}",
        )
    return {"identity_version": IDENTITY_VERSION, "frame_sha256": frame_sha256}


def frame_sha256(frame: Frame) -> str:
    """The SHA-256 of `frame`'s canonical bytes, streamed.

    A wrong digest mints a well-formed but permanently wrong `content_version`, so this is the one
    way to compute it.

    Raises `FrameError` `row_key_not_increasing` for unsorted rows.
    """
    return stream_frame_sha256([frame])


def stream_frame_sha256(chunks: Iterable[Frame]) -> str:
    """`frame_sha256` over validated chunks, holding one chunk at a time.

    Raises `FrameError` as `stream_canonical_frame_bytes` does.
    """
    hasher = hashlib.sha256()
    for piece in stream_canonical_frame_bytes(chunks):
        hasher.update(piece)
    return hasher.hexdigest()


def mint_content_version(*, frame_sha256: str) -> str:
    """`cv_` plus 32 hex digits of SHA-256 over the canonical preimage.

    Raises:
        ContentVersionError: `frame_sha256` is not 64 lowercase hex characters.
    """
    canonical = canonicalize(_build_preimage(frame_sha256=frame_sha256))
    digest = hashlib.sha256(canonical).hexdigest()
    return f"cv_{digest[:32]}"


@dataclass(frozen=True)
class FrameTrace:
    """The lineage of one materialised frame. None of it reaches the preimage."""

    graph_revision: str
    source_revisions: tuple[Mapping[str, object], ...]
    facets: tuple[Mapping[str, object], ...]
    frame_grammar_version: str
    conversion: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None


def recompute_content_version(canonical_bytes: bytes) -> str:
    """The token stored canonical bytes mint, as an integrity check.

    The bytes are hashed as given, so callers must persist the canonical bytes or a lossless form of
    them.
    """
    return mint_content_version(
        frame_sha256=hashlib.sha256(canonical_bytes).hexdigest()
    )
